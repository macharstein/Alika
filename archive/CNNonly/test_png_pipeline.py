"""Check causal PNG/label pairing and frozen evaluation/checkpoint behavior."""

import io
import sqlite3

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from archive.CNNonly import helpers as h


@pytest.fixture
def database(tmp_path):
    path = tmp_path / 'split.db'
    timestamps = pd.date_range('2026-01-01 08:00', periods=8, freq='3h')
    with sqlite3.connect(path) as connection:
        connection.execute('CREATE TABLE images (day_index, report_index, date, time_of_day, image)')
        connection.execute('CREATE TABLE logs (id, day_index, date, time_of_day, event_name, zone)')
        for day in [1, 2, 3]:
            for i, timestamp in enumerate(timestamps):
                pixels = np.zeros((32, 32, 3), dtype=np.uint8)
                pixels[4:25, 3 + i] = 255
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, format='PNG')
                connection.execute('INSERT INTO images VALUES (?,?,?,?,?)',
                    (day, i, timestamp.strftime('%Y-%m-%d'), timestamp.strftime('%H:%M:%S'),
                     buffer.getvalue()))
            connection.executemany('INSERT INTO logs VALUES (?,?,?,?,?,?)', [
                (1, day, '2026-01-01', '11:00:00', 'ENTER_SHADE', 'Shade'),
                (2, day, '2026-01-01', '23:30:00', 'ENTER_PLAIN', 'Plain'),
                (3, day, '2026-01-02', '02:00:00', 'ENTER_WATER', 'Waterhole'),
                (4, day, '2026-01-02', '03:00:00', 'FAIL', 'Road'),
                (5, day, '2026-01-02', '05:01:00', 'ENTER_DEN', 'Den'),
            ])
    return path


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_labels_midnight_and_future_pngs(database):
    day = h.get_day(1, database)
    assert day.zone.tolist() == ['Den'] + ['Shade'] * 5 + ['Waterhole'] * 2
    settings = h.model_settings(image_size=16)
    examples = h.make_day_examples(day, settings)
    assert len(examples) == 7
    assert [e['target_zone'] for e in examples] == day.zone.tolist()[1:]
    assert examples[-1]['checkpoint'] == '02:00'
    assert examples[-1]['target_time'] == '05:00'
    assert examples[0]['image'].shape == (1, 16, 16)
    # No future image or future label can change the first input.
    changed = day.copy()
    changed.loc[1, 'image'] = day.image.iloc[4]
    changed.loc[1, 'zone'] = 'Road'
    changed.loc[7, 'image'] = b'final PNG must never be decoded'
    updated = h.make_day_examples(changed, settings)
    assert torch.equal(examples[0]['image'], updated[0]['image'])
    assert updated[0]['target_zone'] == 'Road'
    with pytest.raises(ValueError, match='eight ordered'):
        h.make_day_examples(day.iloc[:-1], settings)


def test_training_frozen_evaluation_reload_and_resume(database, tmp_path):
    settings = h.model_settings(image_size=16)
    best, last = tmp_path / 'best.pt', tmp_path / 'last.pt'
    kwargs = dict(source_path=database, checkpoint_path=best, training_path=last,
                  validation_path=database, day_ids=[1, 2], validation_day_ids=[3],
                  settings=settings, day_batch_size=1, batch_size=3, device='cpu')
    model, _, _, progress = h.train_pipeline(epochs=1, **kwargs)
    assert progress['completed_epochs'] == 1
    assert best.exists() and last.exists()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model.train()
    rows, summary, by_time = h.validate_pipeline(
        model, settings, database, day_ids=[1, 2, 3], day_batch_size=2, batch_size=4)
    assert model.training
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert len(rows) == 21 and summary.predictions.iloc[0] == 21 and len(by_time) == 7
    assert np.isfinite(rows.loss).all()
    assert np.allclose(rows.filter(like='probability_').sum(axis=1), 1)
    png = h.get_day(1, database).image.iloc[0]
    prediction = h.predict_pipeline(model, settings, png)
    assert prediction.predicted_zone.iloc[0] == rows.predicted_zone.iloc[0]
    assert model.training
    reloaded, _, saved_settings, _ = h.load_checkpoint(last, device='cpu')
    pd.testing.assert_frame_equal(prediction, h.predict_pipeline(reloaded, saved_settings, png))
    _, _, _, resumed = h.train_pipeline(epochs=2, **kwargs)
    assert resumed['completed_epochs'] == 2 and len(resumed['history']) == 2
    with pytest.raises(ValueError, match='Resume requires'):
        h.train_pipeline(epochs=3, **{**kwargs, 'day_ids': [1]})


@pytest.mark.parametrize('accuracies, expected_epochs, stopped', [
    ([0.5, 0.5004, 0.5008, 0.5012] + [0.5012] * 5, 9, True),
    ([0.5, 0.49, 0.48, 0.47, 0.46, 0.45], 6, True),
    ([0.5 + i * 0.002 for i in range(25)], 25, False),
])
def test_patience_accumulated_gains_epoch_cap_and_resume(
        database, tmp_path, monkeypatch, accuracies, expected_epochs, stopped):
    calls = []

    def validation(*args, **kwargs):
        accuracy = accuracies[len(calls)]
        calls.append(accuracy)
        # Loss keeps improving even while accuracy plateaus: saving a better
        # checkpoint must not reset accuracy patience.
        return None, pd.DataFrame([dict(loss=2.0 - len(calls) * 0.01, accuracy=accuracy)]), None

    monkeypatch.setattr(h, 'validate_pipeline', validation)
    kwargs = dict(source_path=database, validation_path=database, day_ids=[1],
                  validation_day_ids=[2], checkpoint_path=tmp_path / 'best.pt',
                  training_path=tmp_path / 'last.pt', settings=h.model_settings(image_size=16),
                  device='cpu', epochs=100, min_delta=0.001, patience=5)
    _, _, _, progress = h.train_pipeline(**kwargs)
    assert progress['completed_epochs'] == expected_epochs
    assert len(calls) == expected_epochs
    assert progress['stopped_early'] is stopped
    assert progress['bad_epochs'] == (5 if stopped else 0)
    if stopped:
        _, _, _, resumed = h.train_pipeline(**kwargs)
        assert resumed['bad_epochs'] == 5
        assert len(calls) == expected_epochs


def test_min_delta_boundary():
    progress = dict(plateau_accuracy=None, bad_epochs=0)
    h._update_accuracy_patience(progress, 0.5, 0.001)
    h._update_accuracy_patience(progress, 0.501, 0.001)
    assert progress == dict(plateau_accuracy=0.501, bad_epochs=0)
