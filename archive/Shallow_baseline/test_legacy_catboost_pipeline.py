"""Small end-to-end checks for the shallow next-zone model."""

from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd
import pytest

from lionsim.events import ZONE_TOKENS
from lionsim.sqlite_common import SCHEMA
from archive.Shallow_baseline.helpers import (
    FEATURE_COLUMNS, load_checkpoint, make_day_examples, model_settings,
    predict_pipeline, train_pipeline, validate_pipeline, zone_probabilities,
)
from archive.tools.forecast_data import ZONES, get_ai_input, get_day


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / 'reports.db'
    fixes = {}
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(SCHEMA)
        for day in range(1, 4):
            times = pd.date_range(f'2026-01-0{day} 08:00', periods=8, freq='3h')
            fixes[str(day)] = [[time.isoformat(), 2 + i * .1, 8 - i * .1]
                               for i, time in enumerate(times[:7])]
            for i, (stamp, zone) in enumerate(zip(times, ZONES), start=1):
                row_id = day * 10 + i
                date, clock = stamp.isoformat().split('T')
                db.execute('INSERT INTO images VALUES (?, ?, ?, ?, ?, ?)',
                           (row_id, day, date, clock, i, b''))
                db.execute('INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?, ?)',
                           (row_id, day, date, clock, ZONE_TOKENS[zone], zone, 'clear'))
    return path, fixes


def test_features_stop_at_the_checkpoint(dataset):
    path, fixes = dataset
    reports, logs = get_day(1, path, fixes, include_png=False)
    before = make_day_examples(reports, logs)
    changed = logs.copy()
    changed.at[1, 'logs'] = dict(event_name='ENTER_ROAD', zone='Road', weather='rain')
    after = make_day_examples(reports, changed)
    pd.testing.assert_series_equal(before.loc[0, FEATURE_COLUMNS], after.loc[0, FEATURE_COLUMNS])
    assert before.loc[0, 'target_zone'] != after.loc[0, 'target_zone']
    assert len(before) == 7
    assert before.iloc[-1].target_time.hour == 5
    assert before.loc[0, 'fix_x'] == pytest.approx(.2)

    without_gps, logs = get_day(1, path, include_png=False)
    assert make_day_examples(without_gps, logs)['fix_x'].isna().all()


def test_training_reload_validation_and_forecast(dataset, tmp_path):
    path, fixes = dataset
    checkpoint = tmp_path / 'catboost.cbm'
    settings = model_settings(iterations=5, depth=2, thread_count=1)
    model = train_pipeline(path, fixes, day_ids=[1, 2], settings=settings, checkpoint_path=checkpoint)
    loaded = load_checkpoint(checkpoint)
    reports, logs = get_day(3, path, fixes, include_png=False)
    rows = make_day_examples(reports, logs)
    np.testing.assert_array_equal(zone_probabilities(model, rows), zone_probabilities(loaded, rows))
    predictions, overall, by_time = validate_pipeline(loaded, fixes, path, day_ids=[3])
    assert len(predictions) == len(by_time) == 7
    assert np.isfinite(overall['loss']).all()
    cutoff = reports.loc[2, 'time']
    visible_reports, visible_logs = get_ai_input(reports, logs, cutoff)
    zone, probabilities = predict_pipeline(loaded, visible_reports, visible_logs, cutoff)
    assert sum(probabilities.values()) == pytest.approx(1)
    assert zone == predictions.iloc[2].predicted_zone
