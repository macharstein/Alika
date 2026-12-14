"""Small end-to-end checks for the shallow next-zone model."""

from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd
import pytest

from lionsim.events import ZONE_TOKENS
from lionsim.sqlite_common import SCHEMA
from Shallow_baseline.helpers import (
    FEATURE_COLUMNS, load_checkpoint, make_day_examples, model_settings,
    predict_pipeline, train_pipeline, validate_pipeline, zone_probabilities,
)
from tools.forecast_data import ZONES, get_ai_input, get_day


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / 'reports.db'
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(SCHEMA)
        for day in range(1, 4):
            times = pd.date_range(f'2026-01-0{day} 08:00', periods=8, freq='3h')
            for i, (stamp, zone) in enumerate(zip(times, ZONES), start=1):
                row_id = day * 10 + i
                date, clock = stamp.isoformat().split('T')
                db.execute('INSERT INTO images VALUES (?, ?, ?, ?, ?, ?)',
                           (row_id, day, date, clock, i, b''))
                db.execute('INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?, ?)',
                           (row_id, day, date, clock, ZONE_TOKENS[zone], zone, 'clear'))
    return path


def test_features_stop_at_the_checkpoint(dataset):
    reports, logs = get_day(1, dataset)
    before = make_day_examples(reports, logs)
    changed = logs.copy()
    changed.at[1, 'logs'] = dict(event_name='ENTER_ROAD', zone='Road', weather='rain')
    after = make_day_examples(reports, changed)
    pd.testing.assert_series_equal(before.loc[0, FEATURE_COLUMNS], after.loc[0, FEATURE_COLUMNS])
    assert before.loc[0, 'target_zone'] != after.loc[0, 'target_zone']
    assert len(before) == 7
    assert before.iloc[-1].target_time.hour == 5
    assert len(FEATURE_COLUMNS) == 42
    assert 'png' not in reports
    with_gps = reports.assign(gps_x_km=8, gps_y_km=9)
    pd.testing.assert_frame_equal(before, make_day_examples(with_gps, logs))


def test_training_reload_validation_and_forecast(dataset, tmp_path):
    checkpoint = tmp_path / 'catboost.cbm'
    settings = model_settings(iterations=5, depth=2, thread_count=1)
    model = train_pipeline(dataset, day_ids=[1, 2], settings=settings, checkpoint_path=checkpoint)
    loaded = load_checkpoint(checkpoint)
    reports, logs = get_day(3, dataset)
    rows = make_day_examples(reports, logs)
    np.testing.assert_array_equal(zone_probabilities(model, rows), zone_probabilities(loaded, rows))
    predictions, overall, by_time = validate_pipeline(loaded, dataset, day_ids=[3])
    assert len(predictions) == len(by_time) == 7
    assert np.isfinite(overall['loss']).all()
    cutoff = reports.loc[2, 'time']
    visible_reports, visible_logs = get_ai_input(reports, logs, cutoff)
    zone, probabilities = predict_pipeline(loaded, visible_reports, visible_logs, cutoff)
    assert sum(probabilities.values()) == pytest.approx(1)
    assert zone == predictions.iloc[2].predicted_zone


def test_gps_checkpoint_is_rejected():
    from tools.forecast_data import ROOT

    checkpoint = ROOT / 'archive/Shallow_baseline/checkpoints/catboost.cbm'
    with pytest.raises(ValueError, match='feature schema'):
        load_checkpoint(checkpoint)
