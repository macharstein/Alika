"""Use SimpleCNN's report encoders in a causal next-zone GRU."""

from math import isfinite
from pathlib import Path
import random

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from SimpleCNN import helpers as cnn
from tools.forecast_data import ROOT, TEST_PATH, TRAIN_PATH, VAL_PATH, atomic_output


CHECKPOINT_PATH = ROOT / 'GRU_model/checkpoints/gru.pt'
CHECKPOINT_FORMAT = 'alika-report-gru-v1'
INPUT_KEYS = ('image', 'logs', 'report_mask', 'checkpoint_time')
RESULT_KEYS = ('day_id', 'checkpoint', 'checkpoint_minutes', 'target_time',
               'target_minutes', 'target_zone', 'current_zone')


class NextZoneGRU(nn.Module):
    """Encode each report prefix, then remember earlier prefixes within a day."""

    def __init__(self):
        super().__init__()
        self.settings = cnn.model_settings()
        width = self.settings['embedding_dim']
        self.cnn = cnn.CNN(width)
        self.standard = cnn.SimpleNN(
            self.settings['max_events'] * self.settings['log_features'], 128, width)
        self.temporal = nn.GRU(2 * width + self.settings['report_slots'] + 1,
                               hidden_size=64, batch_first=True)
        self.head = nn.Linear(self.temporal.hidden_size, len(self.settings['zones']))

    def forward(self, image, logs, report_mask, checkpoint_time):
        """Return eight logits per step from tensors with leading (day, step) dimensions."""
        batch, steps = image.shape[:2]
        joined = torch.cat([
            self.cnn(image.flatten(0, 1)),
            self.standard(logs.flatten(0, 1)),
            report_mask.flatten(0, 1),
            checkpoint_time.flatten(0, 1),
        ], dim=1)
        # PyTorch initializes a separate zero state for each day in the batch.
        sequence, _ = self.temporal(joined.reshape(batch, steps, -1))
        return self.head(sequence)


def _stack(sequences, key, device):
    return torch.stack([torch.stack([step[key] for step in day])
                        for day in sequences]).to(device)


def _forward(model, sequences):
    device = next(model.parameters()).device
    return model(*[_stack(sequences, key, device) for key in INPUT_KEYS])


def _day_batches(model, source_path, day_ids, batch_size):
    for offset in range(0, len(day_ids), batch_size):
        days = cnn.load_day_batch(day_ids[offset:offset + batch_size], source_path)
        yield [cnn.make_day_examples(day, model.settings) for day in days]


def _day_selection(source_path, day_ids):
    ids = cnn.get_day_ids(source_path) if day_ids is None else [int(day) for day in day_ids]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Supply a nonempty selection of distinct day IDs')
    return ids


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')


@torch.no_grad()
def evaluate_pipeline(model, source_path, *, day_ids=None, batch_size=8):
    """Return one result per report, plus overall and per-checkpoint metrics."""
    _positive_integer(batch_size, 'batch_size')
    ids = _day_selection(source_path, day_ids)
    zones = model.settings['zones']
    rows = []
    was_training = model.training
    model.eval()
    try:
        for days in _day_batches(model, source_path, ids, batch_size):
            scores = _forward(model, days)
            targets = _stack(days, 'target', scores.device)
            losses = F.cross_entropy(scores.flatten(0, 1), targets.flatten(),
                                     reduction='none').tolist()
            predictions = scores.argmax(dim=-1).flatten().tolist()
            steps = (step for day in days for step in day)
            for step, index, loss in zip(steps, predictions, losses):
                row = {key: step[key] for key in RESULT_KEYS}
                zone = zones[index]
                row.update(predicted_zone=zone, loss=loss, correct=zone == step['target_zone'])
                rows.append(row)
    finally:
        model.train(was_training)
    results = pd.DataFrame(rows)
    return results, *cnn.summarize_results(results)


def validate_pipeline(model, source_path=VAL_PATH, *, day_ids=None, batch_size=8):
    return evaluate_pipeline(model, source_path, day_ids=day_ids, batch_size=batch_size)


def test_pipeline(model, source_path=TEST_PATH, *, day_ids=None, batch_size=8):
    return evaluate_pipeline(model, source_path, day_ids=day_ids, batch_size=batch_size)


@torch.no_grad()
def predict_pipeline(model, day, checkpoint):
    """Forecast from the report and log history through the requested checkpoint."""
    cutoff = cnn._checkpoint_minutes(checkpoint)
    sequence = [cnn._examples(day, model.settings, checkpoint=time)[0]
                for time in cnn.CHECKPOINT_MINUTES if time <= cutoff]
    was_training = model.training
    model.eval()
    try:
        probabilities = _forward(model, [sequence])[0, -1].softmax(dim=-1)
        zone_probabilities = dict(zip(model.settings['zones'], probabilities.tolist()))
    finally:
        model.train(was_training)
    return max(zone_probabilities, key=zone_probabilities.get), zone_probabilities


def _save(path, kind, **payload):
    with atomic_output(path) as temporary:
        torch.save(dict(format=CHECKPOINT_FORMAT, kind=kind, **payload), temporary)


def _read(path, kind):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('format') != CHECKPOINT_FORMAT or saved.get('kind') != kind:
        raise ValueError(f'{path} does not match the current GRU {kind} checkpoint format')
    return saved


def load_checkpoint(path=CHECKPOINT_PATH, device='auto'):
    """Load the selected weights for evaluation or forecasting."""
    saved = _read(path, 'best')
    model = NextZoneGRU()
    model.load_state_dict(saved['model'])
    return model.to(cnn.select_device(device)).eval()


def train_pipeline(source_path=TRAIN_PATH, val_path=VAL_PATH, checkpoint_path=CHECKPOINT_PATH,
                   *, day_ids=None, val_day_ids=None, epochs=30, batch_size=8, seed=7,
                   learning_rate=0.0003, patience=5, device='auto', resume='auto'):
    """Fit whole-day sequences and select the checkpoint with the lowest validation loss.

    Resume from the last completed epoch. An interrupted epoch is repeated and
    the total epoch limit can be increased on resume.
    """
    for name, value in (('epochs', epochs), ('batch_size', batch_size), ('patience', patience)):
        _positive_integer(value, name)
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError('learning_rate must be positive and finite')
    if resume not in ('auto', True, False):
        raise ValueError('resume must be auto, True, or False')
    source_path, val_path = (Path(path).expanduser().resolve() for path in (source_path, val_path))
    if source_path == val_path:
        raise ValueError('Use separate training and validation databases')
    ids = _day_selection(source_path, day_ids)
    validation_ids = _day_selection(val_path, val_day_ids)
    path = Path(checkpoint_path)
    last_path = path.with_name(f'{path.stem}.last{path.suffix}')
    run = dict(source_path=str(source_path), val_path=str(val_path), day_ids=ids,
               val_day_ids=validation_ids, batch_size=batch_size, seed=seed,
               learning_rate=learning_rate, patience=patience)
    torch.manual_seed(seed)
    model = NextZoneGRU().to(cnn.select_device(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = []
    best_loss, best_epoch, best_weights = float('inf'), 0, None
    continuing = last_path.exists() if resume == 'auto' else resume
    if continuing:
        saved = _read(last_path, 'last')
        if saved['run'] != run:
            raise ValueError('Resume requires the original training and validation selections and settings')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        best_loss = saved['best_loss']
        best_epoch = saved['best_epoch']
        best_weights = saved['best_weights']
        # Repair publication if the previous run stopped between the two saves.
        _save(path, 'best', model=best_weights, epoch=best_epoch, validation_loss=best_loss)
    elif path.exists() or last_path.exists():
        raise FileExistsError('Use the resume checkpoint or choose a new checkpoint path')

    for epoch in range(len(history) + 1, epochs + 1):
        if len(history) - best_epoch >= patience:
            break
        shuffled = ids.copy()
        random.Random(seed + epoch).shuffle(shuffled)
        model.train()
        train_loss, count = 0.0, 0
        for days in _day_batches(model, source_path, shuffled, batch_size):
            optimizer.zero_grad(set_to_none=True)
            scores = _forward(model, days)
            targets = _stack(days, 'target', scores.device)
            loss = F.cross_entropy(scores.flatten(0, 1), targets.flatten())
            loss.backward()
            optimizer.step()
            count += targets.numel()
            train_loss += loss.item() * targets.numel()

        _, summary, _ = validate_pipeline(model, val_path, day_ids=validation_ids,
                                          batch_size=batch_size)
        validation_loss = float(summary.at[0, 'loss'])
        if not isfinite(validation_loss):
            raise ValueError('Validation produced non-finite log loss')
        history.append(dict(epoch=epoch, train_loss=train_loss / count,
                            validation_loss=validation_loss,
                            validation_accuracy=float(summary.at[0, 'accuracy'])))
        improved = validation_loss < best_loss
        if improved:
            best_loss, best_epoch = validation_loss, epoch
            best_weights = {key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()}
        _save(last_path, 'last', model=model.state_dict(), optimizer=optimizer.state_dict(),
              run=run, history=history, best_loss=best_loss, best_epoch=best_epoch,
              best_weights=best_weights)
        if improved:
            _save(path, 'best', model=best_weights, epoch=epoch, validation_loss=best_loss)
        print(f'Epoch {epoch} | train loss {train_loss / count:.4f} | '
              f'validation loss {validation_loss:.4f} | best epoch {best_epoch}', flush=True)

    model.load_state_dict(best_weights)
    return model.eval(), pd.DataFrame(history)
