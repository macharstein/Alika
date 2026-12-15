"""Train and use one CatBoost model for the next confirmed zone."""

from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd

from tools.forecast_data import (
    ROOT, TEST_PATH, TRAIN_PATH, VAL_PATH, ZONES, atomic_output, get_day, get_day_ids,
    get_target_zone, is_zone_entry, ordered_logs, summarize_results,
)


CHECKPOINT_PATH = ROOT / 'Shallow_baseline/checkpoints/catboost_raw.cbm'
LOG_EVENTS = ('WOKE_UP', 'GROOM', 'FELL_ASLEEP', 'DRINK', 'CHASE_START',
              'CATCH', 'FAIL', 'EAT_START', 'EAT_END')
WINDOW_MINUTES = (60, 180, 1440)
RECENT_ENTRIES = range(1, 5)
CATEGORICAL_FEATURES = ['current', 'weather', 'last_event'] + [
    f'entry_zone_{lag}' for lag in RECENT_ENTRIES
]
FEATURE_COLUMNS = [
    'hour', 'current', 'weather', 'last_event', 'last_event_age', 'entry_age', 'num_entries',
]
for lag in RECENT_ENTRIES:
    FEATURE_COLUMNS.extend((f'entry_zone_{lag}', f'entry_age_{lag}'))
FEATURE_COLUMNS.extend(f'{event}_{window}' for window in WINDOW_MINUTES for event in LOG_EVENTS)


def model_settings(iterations=350, depth=5, learning_rate=0.05, seed=7, thread_count=4):
    """The tree budget and random seed for a reproducible run."""
    return dict(iterations=iterations, depth=depth, learning_rate=learning_rate,
                random_seed=seed, thread_count=thread_count, loss_function='MultiClass',
                allow_writing_files=False, verbose=False)


def minutes_since(now, event):
    return 1440 if event is None else (now - event.time).total_seconds() / 60


def make_features(report, logs):
    """Build one row from the report clock and logs visible at that time."""
    checkpoint = report.time
    if 'day_id' in logs and not logs['day_id'].eq(report.day_id).all():
        raise ValueError('Reports and logs must belong to one day')
    visible = ordered_logs(logs.loc[logs['time'] <= checkpoint])
    history = list(visible.itertuples(index=False))
    entries = [event for event in history if is_zone_entry(event.logs)]
    last_event = history[-1] if history else None
    last_entry = entries[-1] if entries else None
    features = {
        'hour': checkpoint.hour,
        'current': last_entry.logs['zone'] if last_entry else 'Den',
        'weather': (last_event.logs['weather'] or '') if last_event else '',
        'last_event': last_event.logs['event_name'] if last_event else '',
        'last_event_age': minutes_since(checkpoint, last_event),
        'entry_age': minutes_since(checkpoint, last_entry),
        'num_entries': len(entries),
    }
    for lag in RECENT_ENTRIES:
        entry = entries[-lag] if len(entries) >= lag else None
        features[f'entry_zone_{lag}'] = entry.logs['zone'] if entry else ''
        features[f'entry_age_{lag}'] = minutes_since(checkpoint, entry)
    for window in WINDOW_MINUTES:
        recent = [event.logs['event_name'] for event in history
                  if minutes_since(checkpoint, event) <= window]
        for name in LOG_EVENTS:
            features[f'{name}_{window}'] = recent.count(name)

    return features


def make_day_examples(reports, logs):
    """Pair each visible feature row with the zone at the next checkpoint."""
    checkpoints = list(reports.itertuples(index=False))
    rows = []
    for report, next_report in zip(checkpoints, checkpoints[1:]):
        row = make_features(report, logs)
        row.update(day_id=report.day_id, checkpoint=report.time, target_time=next_report.time,
                   target_zone=get_target_zone(logs, next_report.time))
        rows.append(row)
    return pd.DataFrame(rows)


def load_examples(source_path, day_ids=None):
    """Load tabular features without reading PNGs into memory."""
    ids = get_day_ids(source_path) if day_ids is None else list(day_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Choose a nonempty selection of distinct days')
    return pd.concat([
        make_day_examples(*get_day(day, source_path)) for day in ids
    ], ignore_index=True)


def train_pipeline(source_path=TRAIN_PATH, *, day_ids=None, settings=None, checkpoint_path=None):
    examples = load_examples(source_path, day_ids)
    model = CatBoostClassifier(**(settings if settings is not None else model_settings()))
    model.fit(examples[FEATURE_COLUMNS], examples['target_zone'], cat_features=CATEGORICAL_FEATURES)
    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, model)
    return model


def save_checkpoint(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as temporary:
        model.save_model(str(temporary), format='cbm')


def load_checkpoint(path=CHECKPOINT_PATH):
    model = CatBoostClassifier()
    model.load_model(str(path), format='cbm')
    if model.feature_names_ != FEATURE_COLUMNS:
        raise ValueError(f'{path} does not match the current CatBoost feature schema')
    return model


def zone_probabilities(model, examples):
    """Return one column per zone in the submission class order."""
    probabilities = model.predict_proba(examples[FEATURE_COLUMNS])
    output = np.zeros((len(examples), len(ZONES)))
    output[:, [ZONES.index(zone) for zone in model.classes_]] = probabilities
    return output


def evaluate_pipeline(model, source_path, *, day_ids=None):
    examples = load_examples(source_path, day_ids)
    probs = zone_probabilities(model, examples)
    labels = [ZONES.index(zone) for zone in examples['target_zone']]
    predictions = examples[['day_id', 'checkpoint', 'target_time', 'target_zone']].copy()
    predictions['current_zone'] = examples['current']
    predictions['predicted_zone'] = np.asarray(ZONES)[probs.argmax(axis=1)]
    predictions['loss'] = -np.log(np.clip(probs[np.arange(len(probs)), labels], 1e-14, 1))
    predictions['correct'] = predictions['predicted_zone'] == predictions['target_zone']
    return predictions, *summarize_results(predictions)


def validate_pipeline(model, source_path=VAL_PATH, *, day_ids=None):
    return evaluate_pipeline(model, source_path, day_ids=day_ids)


def test_pipeline(model, source_path=TEST_PATH, *, day_ids=None):
    return evaluate_pipeline(model, source_path, day_ids=day_ids)


def predict_pipeline(model, reports, logs, checkpoint):
    """Predict from a visible report without reading its future target."""
    report = reports.loc[reports['time'] == checkpoint]
    if (len(report) != 1 or reports['day_id'].nunique() != 1
            or report['report_index'].iloc[0] not in range(1, 8)):
        raise ValueError('Choose a forecast report timestamp from the day')
    features = make_features(next(report.itertuples(index=False)), logs)
    probs = zone_probabilities(model, pd.DataFrame([features]))[0]
    return ZONES[int(probs.argmax())], dict(zip(ZONES, probs))
