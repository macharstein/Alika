"""Fit a linear next-zone ensemble over the frozen GRU and CatBoost scores."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from archive.Guram_improved import helpers as gru
from lionsim.io_utils import atomic_output
from archive.Shallow_baseline import helpers as catboost
from archive.tools.forecast_data import (
    CHECKPOINTS_PER_DAY, ROOT, ZONES, get_ai_input, get_target_zone,
)


CHECKPOINT_PATH = ROOT / 'archive/GRU_CatBoost_Ensemble/checkpoints/ensemble.pt'
HEAD_KINDS = ('flat', 'structured')
L2_VALUES = (0.0001, 0.001, 0.01, 0.1)
KEYS = ['day_id', 'checkpoint']
FIELDS = [*KEYS, 'target_time', 'current_zone', 'target_zone']
GRU_SCORES = [f'gru:{zone}' for zone in ZONES]
CATBOOST_SCORES = [f'catboost:{zone}' for zone in ZONES]
FEATURE_COUNT = 3 * len(ZONES) + 2
EPSILON = 1e-8
FORMAT_VERSION = 1


@dataclass(frozen=True)
class BaseModels:
    gru: gru.NextZoneGRU
    catboost: catboost.CatBoostClassifier
    hashes: dict[str, str]


def load_base_models(gru_path=gru.CHECKPOINT_PATH, catboost_path=catboost.CHECKPOINT_PATH, device='cpu'):
    hashes = {
        'gru': hashlib.sha256(Path(gru_path).read_bytes()).hexdigest(),
        'catboost': hashlib.sha256(Path(catboost_path).read_bytes()).hexdigest(),
    }
    return BaseModels(gru.load_checkpoint(gru_path, device).requires_grad_(False),
                      catboost.load_checkpoint(catboost_path), hashes)


def check_probabilities(probabilities, expected_rows):
    values = np.asarray(probabilities, dtype=np.float64)
    if (values.shape != (expected_rows, len(ZONES))
            or not np.isfinite(values).all() or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError('Expected one normalized eight-zone distribution per report')
    return values / values.sum(axis=1, keepdims=True)


def pair_scores(gru_rows, catboost_rows):
    """Align the models by report and check both agree on the forecast target."""
    paired = gru_rows.merge(catboost_rows, on=KEYS, how='outer', validate='one_to_one',
                            indicator=True, suffixes=('', '_catboost'))
    if paired.empty or not paired['_merge'].eq('both').all():
        raise ValueError('GRU and CatBoost must score the same reports')
    for field in ('target_time', 'current_zone', 'target_zone'):
        if not paired[field].eq(paired[f'{field}_catboost']).all():
            raise ValueError(f'GRU and CatBoost disagree on {field}')
    paired[GRU_SCORES] = check_probabilities(paired[GRU_SCORES], len(paired))
    paired[CATBOOST_SCORES] = check_probabilities(paired[CATBOOST_SCORES], len(paired))
    return paired[FIELDS + GRU_SCORES + CATBOOST_SCORES].sort_values(KEYS, ignore_index=True)


@torch.no_grad()
def collect_base_scores(base, source_path, fixes=None, *, day_ids=None, batch_size=16):
    """Read both full score vectors through the existing base-model pipelines."""
    store = gru.DayStore(source_path, fixes, day_ids=day_ids)
    records, scores = [], []
    base.gru.eval()
    for batch in gru.batch_days(store, store.day_ids, batch_size):
        forecasts = base.gru([day.inputs for day in batch])
        for day, log_probabilities in zip(batch, forecasts, strict=True):
            records.extend(zip([day.inputs.day_id] * len(day.targets), day.inputs.checkpoints,
                               day.target_times, day.inputs.current_zones, day.targets, strict=True))
            scores.extend(log_probabilities.exp().cpu().numpy())
    gru_rows = pd.DataFrame(records, columns=FIELDS)
    gru_rows[GRU_SCORES] = np.asarray(scores)

    tree_examples = catboost.load_examples(source_path, fixes, day_ids=store.day_ids)
    tree_rows = tree_examples.rename(columns={'current': 'current_zone'})[FIELDS].copy()
    tree_rows[CATBOOST_SCORES] = catboost.zone_probabilities(base.catboost, tree_examples)
    return pair_scores(gru_rows, tree_rows)


def encode_scores(gru_probabilities, catboost_probabilities, current_zones):
    """Make the two log-probability vectors, zone indicator, and change log-odds."""
    count = len(current_zones)
    current = np.asarray([ZONES.index(zone) for zone in current_zones], dtype=np.int64)
    neural = check_probabilities(gru_probabilities, count)
    trees = check_probabilities(catboost_probabilities, count)
    stay = np.column_stack((neural[np.arange(count), current], trees[np.arange(count), current]))
    stay = np.clip(stay, EPSILON, 1 - EPSILON)
    change_log_odds = np.log1p(-stay) - np.log(stay)
    values = np.column_stack((np.log(np.clip(neural, EPSILON, 1)),
                              np.log(np.clip(trees, EPSILON, 1)),
                              np.eye(len(ZONES))[current], change_log_odds))
    return torch.from_numpy(values), torch.from_numpy(current)


class LinearEnsemble(nn.Module):
    """Turn both specialists' scores into one normalized zone distribution."""

    def __init__(self, kind):
        super().__init__()
        if kind not in HEAD_KINDS:
            raise ValueError('Choose a flat or structured head')
        self.kind = kind
        self.linear = nn.Linear(FEATURE_COUNT, len(ZONES) + int(kind == 'structured'),
                                dtype=torch.float64)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, values, current):
        scores = self.linear(values)
        if self.kind == 'flat':
            return F.log_softmax(scores, dim=1)
        return gru.zone_change_log_probs(scores[:, :1], scores[:, 1:], current)


def day_folds(day_ids, folds=5, seed=7):
    """Keep all forecasts of a simulated day in the same validation fold."""
    day_ids = np.asarray(day_ids)
    days = np.unique(day_ids)
    if not 2 <= folds <= len(days):
        raise ValueError('Use at least two folds and at least one full day per fold')
    np.random.default_rng(seed).shuffle(days)
    return [np.isin(day_ids, fold) for fold in np.array_split(days, folds)]


def fit_head(values, current, targets, kind, l2):
    """Fit the convex full-batch objective with an L2 penalty on weights."""
    head = LinearEnsemble(kind)
    optimizer = torch.optim.LBFGS(head.parameters(), lr=1, max_iter=100,
                                  line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = F.nll_loss(head(values, current), targets) + l2 * head.linear.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return head.eval()


def fit_pipeline(validation_rows, *, folds=5, seed=7, l2_values=L2_VALUES):
    """Rank both heads on validation predictions made outside their fitting folds."""
    if not l2_values or any(l2 <= 0 for l2 in l2_values):
        raise ValueError('Supply positive L2 values')
    values, current = encode_scores(validation_rows[GRU_SCORES], validation_rows[CATBOOST_SCORES],
                                    validation_rows['current_zone'])
    targets = torch.tensor([ZONES.index(zone) for zone in validation_rows['target_zone']])
    split = day_folds(validation_rows['day_id'], folds, seed)
    candidate_rows, candidate_scores = [], {}
    for kind in HEAD_KINDS:
        for l2 in l2_values:
            oof = values.new_empty((len(values), len(ZONES)))
            for held_out in split:
                use = torch.from_numpy(held_out)
                head = fit_head(values[~use], current[~use], targets[~use], kind, l2)
                with torch.no_grad():
                    oof[use] = head(values[use], current[use])
            # Compare integer correct counts before using log loss as a tie-break.
            correct = int((oof.argmax(dim=1) == targets).sum())
            candidate_rows.append(dict(head=kind, l2=l2, correct=correct,
                                       accuracy=correct / len(values),
                                       log_loss=F.nll_loss(oof, targets).item()))
            candidate_scores[kind, l2] = oof

    candidates = pd.DataFrame(candidate_rows).sort_values(
        ['correct', 'log_loss', 'head', 'l2'], ascending=[False, True, True, False],
        ignore_index=True,
    )
    selected = candidates.iloc[0]
    head = fit_head(values, current, targets, selected['head'], selected['l2'])
    best_by_kind = candidates.drop_duplicates('head')
    oof_predictions = {
        row.head: prediction_rows(validation_rows, candidate_scores[row.head, row.l2].exp().numpy())
        for row in best_by_kind.itertuples(index=False)
    }
    return head, candidates, oof_predictions


def save_checkpoint(path, head, candidates, oof_predictions, base, *, folds=5, seed=7):
    selected = candidates.iloc[0]
    if selected['head'] != head.kind:
        raise ValueError('Checkpoint must contain the selected head')
    validation = {kind: summarize_predictions(rows) for kind, rows in oof_predictions.items()}
    with atomic_output(path) as temporary:
        torch.save(dict(format_version=FORMAT_VERSION, zones=list(ZONES), base_hashes=base.hashes,
                        head=head.kind, l2=float(selected['l2']), seed=seed, folds=folds,
                        candidates=candidates.to_dict('records'), validation=validation,
                        weights=head.state_dict()), temporary)


def load_checkpoint(path, base):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['format_version'] != FORMAT_VERSION or tuple(checkpoint['zones']) != ZONES:
        raise ValueError('This ensemble uses a different feature or zone format')
    if checkpoint['base_hashes'] != base.hashes:
        raise ValueError('The base checkpoint hashes differ from the ones used to fit this ensemble')
    model = LinearEnsemble(checkpoint['head'])
    model.load_state_dict(checkpoint['weights'])
    return model.eval(), checkpoint


def prediction_rows(rows, probabilities):
    probabilities = check_probabilities(probabilities, len(rows))
    predicted = np.asarray(ZONES)[probabilities.argmax(axis=1)]
    targets = [ZONES.index(zone) for zone in rows['target_zone']]
    target_probability = probabilities[np.arange(len(rows)), targets]
    return rows[FIELDS].assign(predicted_zone=predicted,
                               loss=-np.log(np.clip(target_probability, 1e-14, 1)),
                               correct=predicted == rows['target_zone'].to_numpy())


@torch.no_grad()
def evaluate_pipeline(head, rows):
    """Score the ensemble, both base models, and two fixed blends."""
    neural = rows[GRU_SCORES].to_numpy()
    trees = rows[CATBOOST_SCORES].to_numpy()
    values, current = encode_scores(neural, trees, rows['current_zone'])
    stay_zone = np.eye(len(ZONES), dtype=bool)[current.numpy()]
    # Keep CatBoost's stay mass. Share the remaining mass using the GRU's
    # conditional distribution over destinations other than the current zone.
    destinations = np.where(stay_zone, 0, np.maximum(neural, 1e-14))
    destinations /= destinations.sum(axis=1, keepdims=True)
    stay = (trees * stay_zone).sum(axis=1, keepdims=True)
    specialist = np.where(stay_zone, stay, (1 - stay) * destinations)
    distributions = dict(catboost=trees, gru=neural, average=(trees + neural) / 2,
                         specialist=specialist, ensemble=head(values, current).exp().numpy())
    return {name: prediction_rows(rows, scores) for name, scores in distributions.items()}


def summarize_predictions(predictions):
    """Keep overall, stay/change, and issue-time metrics for the report."""
    def summarize(rows):
        return dict(forecasts=len(rows), correct=int(rows['correct'].sum()),
                    accuracy=float(rows['correct'].mean()), log_loss=float(rows['loss'].mean()))

    changed = predictions['target_zone'] != predictions['current_zone']
    clocks = predictions['checkpoint'].dt.strftime('%H:%M')
    return dict(overall=summarize(predictions), changes=summarize(predictions[changed]),
                stays=summarize(predictions[~changed]),
                intervals={clock: summarize(rows) for clock, rows in predictions.groupby(clocks, sort=False)})


@torch.no_grad()
def predict_pipeline(head, base, reports, logs, checkpoint):
    """Forecast one report using only that day's visible observations."""
    checkpoint = pd.Timestamp(checkpoint)
    visible, visible_logs = get_ai_input(reports, logs, checkpoint)
    report = visible.loc[visible['time'].eq(checkpoint)]
    if (visible['day_id'].nunique() != 1 or len(report) != 1
            or not 1 <= report['report_index'].iloc[0] <= CHECKPOINTS_PER_DAY):
        raise ValueError('Choose a forecast report from one simulated day')
    visible = visible.sort_values('time')
    current_zone = get_target_zone(visible_logs, checkpoint)
    _, neural = gru.DayPredictor(base.gru).predict(visible, visible_logs)
    _, trees = catboost.predict_pipeline(base.catboost, visible, visible_logs, checkpoint)
    values, current = encode_scores([[neural[z] for z in ZONES]],
                                    [[trees[z] for z in ZONES]], [current_zone])
    probability = head(values, current)[0].exp()
    return ZONES[int(probability.argmax())], dict(zip(ZONES, probability.tolist()))
