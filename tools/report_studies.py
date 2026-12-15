"""Reproduce the AI2210 report's validation ablations and event sequence study."""

import argparse
from collections import Counter
from contextlib import closing
import json

import numpy as np
import pandas as pd

from tools.compare_forecasts import DOCS, OUTPUTS, bootstrap_accuracy, match_results, write_json
from tools.forecast_data import TEST_PATH, TRAIN_PATH, VAL_PATH, ZONES, read_only


SEED = 7
SUFFIX_LENGTH = 5
DRAWS = 20
RESULTS = DOCS / 'report_studies.json'


def study_accuracy(day_ids, correct):
    rows = pd.DataFrame({'day_id': day_ids, 'correct': correct})
    return bootstrap_accuracy(rows, {'overall': rows.day_id.notna()})['overall']


def catboost_study():
    from catboost import CatBoostClassifier
    from Shallow_baseline import helpers as shallow

    train, val = [shallow.load_examples(path) for path in (TRAIN_PATH, VAL_PATH)]
    variants = [
        ('full', 5, []),
        ('depth_4', 4, []),
        ('depth_6', 6, []),
        ('without_clock', 5, ['hour']),
        ('without_entry_slots', 5, [
            f'entry_{field}_{lag}' for lag in shallow.RECENT_ENTRIES for field in ('zone', 'age')
        ]),
        ('without_activity_counts', 5, [
            f'{event}_{window}' for event in shallow.LOG_EVENTS for window in shallow.WINDOW_MINUTES
        ]),
    ]
    result = {}
    targets = val.target_zone.to_numpy()
    for name, depth, removed in variants:
        columns = [column for column in shallow.FEATURE_COLUMNS if column not in removed]
        categories = [column for column in shallow.CATEGORICAL_FEATURES if column in columns]
        settings = shallow.model_settings(depth=depth, seed=SEED)
        model = CatBoostClassifier(**settings)
        model.fit(train[columns], train.target_zone, cat_features=categories)
        probabilities = model.predict_proba(val[columns])
        truth = np.array([list(model.classes_).index(zone) for zone in targets])
        score = study_accuracy(val.day_id.to_numpy(), probabilities.argmax(1) == truth)
        score['log_loss'] = float(-np.log(probabilities[np.arange(len(truth)), truth]).mean())
        result[name] = dict(depth=depth, removed=removed, **score)
        print(name, score, flush=True)

    test = match_results(shallow.evaluate_pipeline(shallow.load_checkpoint(), TEST_PATH)[0], TEST_PATH)
    examples = []
    for clock in ('17:00', '02:00'):
        errors = test.loc[test.checkpoint.eq(clock) & ~test.correct].sort_values(
            ['loss', 'day_id'], ascending=[False, True])
        row = errors.iloc[0]
        examples.append({**row[['checkpoint', 'target_time', 'current_zone', 'predicted_zone',
                                 'target_zone']].to_dict(), 'day_id': int(row.day_id),
                         'true_probability': float(np.exp(-row.loss))})
    return dict(seed=SEED, iterations=350, learning_rate=.05, variants=result,
                test_errors=examples)


def gru_study(device_name):
    import torch
    import torch.nn.functional as F
    from GRU_model import helpers as gru
    from SimpleCNN import helpers as cnn

    torch.set_num_threads(3)
    model = gru.load_checkpoint(device=device_name).eval()
    device = next(model.parameters()).device
    ids = cnn.get_day_ids(VAL_PATH)
    names = ('full', 'reset_each_report', 'coarse_route')
    totals = {name: dict(correct=[], loss=0.0) for name in names}
    day_ids = []
    with torch.inference_mode():
        for days in gru._day_batches(model, VAL_PATH, ids, 8):
            image, logs, mask, clock = [gru._stack(days, key, device) for key in gru.INPUT_KEYS]
            truth = gru._stack(days, 'target', device).flatten()
            day_ids.extend(step['day_id'] for day in days for step in day)
            batch, steps, channels, height, width = image.shape
            flat_image = image.reshape(batch * steps, channels, height, width)
            context = torch.cat((model.standard(logs.flatten(0, 1)), mask.flatten(0, 1),
                                 clock.flatten(0, 1)), dim=1)
            coarse = F.interpolate(F.max_pool2d(flat_image, 4), scale_factor=4, mode='nearest')
            for name in names:
                route = model.cnn(coarse if name == 'coarse_route' else flat_image)
                joined = torch.cat((route, context), dim=1)
                sequence = (joined.unsqueeze(1) if name == 'reset_each_report'
                            else joined.reshape(batch, steps, -1))
                recurrent, _ = model.temporal(sequence)
                scores = model.head(recurrent).reshape(-1, len(ZONES))
                totals[name]['loss'] += F.cross_entropy(scores, truth, reduction='sum').item()
                totals[name]['correct'].extend(scores.argmax(1).eq(truth).tolist())
    variants = {name: dict(study_accuracy(day_ids, values['correct']),
                           log_loss=values['loss'] / len(day_ids))
                for name, values in totals.items()}
    for name, score in variants.items():
        print(name, score, flush=True)
    return dict(device=device.type, coarse_route_pixels=32,
                recurrent_parameters=sum(p.numel() for p in model.temporal.parameters()),
                variants=variants)


def event_days(path):
    """Read public events in chronological order and mark the visible 14:00 prefix."""
    with closing(read_only(path)) as db:
        rows = db.execute("""
            SELECT l.day_index, l.event_name, l.zone, l.weather,
                   (l.date,l.time_of_day) <= (i.date,i.time_of_day)
            FROM logs l JOIN images i ON i.day_index=l.day_index AND i.report_index=3
            ORDER BY l.day_index, l.date, l.time_of_day, l.id
        """).fetchall()
    days = {}
    for day, event, _, _, visible in rows:
        tokens, prefix = days.setdefault(day, ([], []))
        tokens.append(event)
        if visible:
            prefix.append(event)
    counts = [len(tokens) for tokens, _ in days.values()]
    stats = dict(days=len(days), events=len(rows), events_per_day_min=min(counts),
                 events_per_day_max=max(counts), missing_zone=sum(row[2] is None for row in rows),
                 missing_weather=sum(row[3] is None for row in rows),
                 event_counts=dict(sorted(Counter(row[1] for row in rows).items())))
    return days, stats


def divergence(samples, real, width, order):
    """Jensen-Shannon divergence in bits for contiguous event patterns."""
    def distribution(sequences):
        windows = np.lib.stride_tricks.sliding_window_view(sequences, order, axis=1)
        tokens = windows @ (width ** np.arange(order - 1, -1, -1))
        counts = np.bincount(tokens.ravel(), minlength=width ** order)
        return counts / counts.sum()

    a, b = distribution(samples), distribution(real)
    midpoint = (a + b) / 2

    def kl(values):
        support = values > 0
        return float(np.sum(values[support] * np.log2(values[support] / midpoint[support])))

    return (kl(a) + kl(b)) / 2


def diagnostics(samples, real, training, vocabulary):
    flattened = samples.reshape(-1, SUFFIX_LENGTH)
    training_set = set(map(tuple, training.tolist()))
    token_id = {token: index for index, token in enumerate(vocabulary)}

    def sequence_overlap(sequences):
        return float(np.mean([tuple(row) in training_set for row in sequences.tolist()]))

    def pair_frequency(sequences, first, second):
        a, b = token_id[first], token_id[second]
        return float(np.mean((sequences[:, :-1] == a) & (sequences[:, 1:] == b)))

    return dict(
        marginal_jsd_bits=divergence(flattened, real, len(vocabulary), 1),
        bigram_jsd_bits=divergence(flattened, real, len(vocabulary), 2),
        trigram_jsd_bits=divergence(flattened, real, len(vocabulary), 3),
        duplicate_rate=float(np.mean([1 - len(set(map(tuple, group.tolist()))) / DRAWS
                                      for group in samples])),
        exact_training_suffix_overlap=sequence_overlap(flattened),
        real_training_suffix_overlap=sequence_overlap(real),
        motifs={f'{a} → {b}': dict(generated=pair_frequency(flattened, a, b),
                                   real=pair_frequency(real, a, b))
                for a, b in [('CHASE_START', 'FAIL'), ('FELL_ASLEEP', 'WOKE_UP')]},
    )


def event_study():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.rnn import pad_sequence

    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    datasets, statistics = {}, {}
    for split, path in [('train', TRAIN_PATH), ('val', VAL_PATH), ('test', TEST_PATH)]:
        datasets[split], statistics[split] = event_days(path)
    vocabulary = list(statistics['train']['event_counts'])
    token_id = {token: index for index, token in enumerate(vocabulary)}
    pad = len(vocabulary)

    def tensor(tokens):
        return torch.tensor([token_id[token] for token in tokens], dtype=torch.long)

    def sequences(split):
        return [tensor(tokens) for tokens, _ in datasets[split].values()]

    def continuations(split):
        return [(day, tensor(prefix), tensor(tokens[len(prefix):len(prefix) + SUFFIX_LENGTH]))
                for day, (tokens, prefix) in datasets[split].items()
                if prefix and len(tokens) - len(prefix) >= SUFFIX_LENGTH]

    class EventGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(pad + 1, 16, padding_idx=pad)
            self.recurrent = nn.GRU(16, 32, batch_first=True)
            self.head = nn.Linear(32, pad)

        def forward(self, tokens, state=None):
            encoded, state = self.recurrent(self.embedding(tokens), state)
            return self.head(encoded), encoded, state

    def batches(items, indices):
        for start in range(0, len(indices), 64):
            batch = [items[i] for i in indices[start:start + 64]]
            yield pad_sequence(batch, batch_first=True, padding_value=pad)

    def teacher_forced_loss(items, temperature=1.0, training=False):
        order = torch.randperm(len(items)).tolist() if training else list(range(len(items)))
        total, count = 0.0, 0
        for batch in batches(items, order):
            scores, _, _ = model(batch[:, :-1])
            truth = batch[:, 1:]
            loss = F.cross_entropy(scores.flatten(0, 1) / temperature, truth.flatten(),
                                   ignore_index=pad, reduction='sum')
            valid = int(truth.ne(pad).sum())
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss / valid).backward()
                optimizer.step()
            total += loss.item()
            count += valid
        return total / count

    model = EventGRU()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    train, val = sequences('train'), sequences('val')
    history, best_loss, best_epoch, best_weights = [], float('inf'), 0, None
    for epoch in range(1, 51):
        train_loss = teacher_forced_loss(train, training=True)
        with torch.no_grad():
            validation_loss = teacher_forced_loss(val)
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=validation_loss))
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= 5:
            break
    model.load_state_dict(best_weights)
    model.eval()
    held_out = continuations('test')
    draws = torch.Generator().manual_seed(SEED)
    with torch.inference_mode():
        temperature_losses = {t: teacher_forced_loss(val, t) for t in (0.7, 1.0, 1.3)}
        temperature = min(temperature_losses, key=temperature_losses.get)
        prefixes = [prefix for _, prefix, _ in held_out]
        prefix_tensor = pad_sequence(prefixes, batch_first=True, padding_value=pad)
        last = torch.tensor([len(prefix) - 1 for prefix in prefixes])
        _, encoded, _ = model(prefix_tensor)
        state = encoded[torch.arange(len(prefixes)), last].repeat_interleave(DRAWS, dim=0)
        logits = model.head(state)
        samples = []
        for _ in range(SUFFIX_LENGTH):
            token = torch.multinomial((logits / temperature).softmax(-1), 1, generator=draws)
            samples.append(token)
            next_logits, _, state = model(token, state.unsqueeze(0))
            state, logits = state.squeeze(0), next_logits[:, 0]
    generated = torch.cat(samples, dim=1).reshape(len(held_out), DRAWS, SUFFIX_LENGTH).numpy()
    real = torch.stack([truth for _, _, truth in held_out]).numpy()
    training = torch.stack([truth for _, _, truth in continuations('train')]).numpy()
    counts = np.bincount(training.ravel(), minlength=pad)
    independent = np.random.default_rng(SEED).choice(pad, size=generated.shape, p=counts/counts.sum())

    def decode(ids):
        return [vocabulary[int(i)] for i in ids]

    examples = [
        dict(day_id=held_out[index][0], prefix_tail=decode(held_out[index][1][-3:]),
             observed=decode(real[index]), sampled=[decode(x) for x in generated[index, :2]])
        for index in (len(real) // 4, 3 * len(real) // 4)
    ]
    result = dict(seed=SEED, draws_per_prefix=DRAWS, suffix_length=SUFFIX_LENGTH, cutoff='14:00',
                  best_epoch=best_epoch, patience=5, batch_size=64, learning_rate=.001,
                  parameters=sum(p.numel() for p in model.parameters()), history=history,
                  temperature=temperature, temperature_validation_loss=temperature_losses,
                  train_eligible=len(training), test_eligible=len(real), vocabulary=vocabulary,
                  generated_count=len(real) * DRAWS, data=statistics, examples=examples,
                  generator=diagnostics(generated, real, training, vocabulary),
                  independent_frequency=diagnostics(independent, real, training, vocabulary))
    print('Event GRU:', best_epoch, temperature, result['generator'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('catboost', 'gru', 'events', 'collect'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    args = parser.parse_args()
    if args.study == 'collect':
        result = {name: json.loads((OUTPUTS / f'study_{name}.json').read_text())
                  for name in ('catboost', 'gru', 'events')}
        write_json(RESULTS, result)
        return
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    if args.study == 'catboost':
        result = catboost_study()
    elif args.study == 'gru':
        result = gru_study(args.device)
    else:
        result = event_study()
    write_json(OUTPUTS / f'study_{args.study}.json', result)


if __name__ == '__main__':
    main()
