"""Verify the tabular GRU on small SQLite splits without image assets."""

from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd
import pytest
import torch

from archive.CatBoost_GRU import helpers
from lionsim.events import ZONE_TOKENS
from lionsim.sqlite_common import SCHEMA
from archive.Shallow_baseline.helpers import make_day_examples
from archive.tools.forecast_data import ZONES, get_day


@pytest.fixture
def dataset(tmp_path):
    database = tmp_path / 'reports.db'
    fixes = {}
    with closing(sqlite3.connect(database)) as conn, conn:
        conn.executescript(SCHEMA)
        for day in range(1, 4):
            reports = pd.date_range(f'2026-01-0{day} 08:00', periods=8, freq='3h')
            fixes[str(day)] = [[time.isoformat(), 2 + i * .1, 8 - i * .1]
                              for i, time in enumerate(reports[:7])]
            for index, (report, zone) in enumerate(zip(reports, ZONES), start=1):
                row_id = day * 10 + index
                date, clock = report.isoformat().split('T')
                conn.execute('INSERT INTO images VALUES (?, ?, ?, ?, ?, ?)',
                             (row_id, day, date, clock, index, b''))
                conn.execute('INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?, ?)',
                             (row_id, day, date, clock, ZONE_TOKENS[zone], zone, 'clear'))
    return database, fixes


def test_shared_rows_and_day_order(dataset):
    database, fixes = dataset
    reports, logs = get_day(1, database, fixes, include_png=False)
    expected = make_day_examples(reports, logs)
    rows = helpers.load_examples(database, fixes, day_ids=[2, 1])
    encoder = helpers.fit_encoder(rows)
    ordered, values, targets = helpers.prepare_days(rows, encoder)

    pd.testing.assert_frame_equal(ordered.iloc[:7], expected)
    assert values.shape[:2] == targets.shape == (2, 7)
    assert ordered.iloc[6].checkpoint.hour == 2
    assert ordered.iloc[6].target_time.hour == 5

    missing = expected.assign(fix_x=np.nan, fix_y=np.nan, weather='unseen')
    encoded = helpers.encode_features(missing, encoder)
    assert torch.isfinite(encoded).all()
    assert encoded[:, -1].eq(0).all()
    assert values[:, :, -1].eq(1).all()


def test_training_reload_and_causal_predictions(dataset, tmp_path):
    database, fixes = dataset
    checkpoint = tmp_path / 'tabular_gru.pt'
    settings = helpers.model_settings(hidden_size=8, batch_size=1)
    model, history, best_epoch = helpers.train_pipeline(
        database, fixes, val_path=database, val_fixes=fixes, day_ids=[1, 2],
        val_day_ids=[3], settings=settings, epochs=2, checkpoint_path=checkpoint,
    )
    assert best_epoch == history.loc[history.val_loss.idxmin(), 'epoch']
    loaded = helpers.load_checkpoint(checkpoint)
    reports, logs = get_day(3, database, fixes, include_png=False)
    cutoff = reports.loc[2, 'time']
    zone, probabilities = helpers.predict_pipeline(loaded, reports, logs, cutoff)
    assert helpers.predict_pipeline(model, reports, logs, cutoff) == (zone, probabilities)
    assert sum(probabilities.values()) == pytest.approx(1)

    later_reports = reports.copy()
    later_reports.loc[later_reports['time'] > cutoff, 'gps_x_km'] = 999
    later_logs = logs.copy()
    later_logs.at[3, 'logs'] = dict(event_name='ENTER_ROAD', zone='Road', weather='rain')
    assert helpers.predict_pipeline(loaded, later_reports, later_logs, cutoff) == (zone, probabilities)

    predictions, overall, by_time = helpers.test_pipeline(loaded, fixes, database, day_ids=[3])
    assert len(predictions) == len(by_time) == 7
    assert predictions.iloc[2].predicted_zone == zone
    assert np.isfinite(overall['loss']).all()
    assert predictions.iloc[2].loss == pytest.approx(
        -np.log(probabilities[predictions.iloc[2].target_zone]), abs=1e-6,
    )
