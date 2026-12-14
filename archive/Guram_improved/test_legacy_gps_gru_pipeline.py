"""Checks for causal forecasts, GPS outages and GRU checkpoints."""

from contextlib import closing
from dataclasses import replace
from io import BytesIO
import sqlite3

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import pytest
import torch

from archive.Guram_improved.helpers import (
    CATEGORIES, ZONES, DayPredictor, DayStore, Edge, Graph, NextZoneGRU,
    load_checkpoint, make_day_examples, migrate_gru_validation, model_settings, predict_pipeline,
    pretrain_pipeline, read_checkpoint, train_pipeline, validate_pipeline,
    update_gru_validation, waterhole_features, zone_change_log_probs,
)
from lionsim.events import ZONE_TOKENS
from lionsim.sqlite_common import SCHEMA
from archive.tools.forecast_data import get_ai_input


def route_png(report_index):
    image = Image.new('RGB', (101, 101))
    draw = ImageDraw.Draw(image)
    end = 20 + report_index * 5
    draw.line([(20, 20), (end, 20)], fill='white')
    draw.ellipse((end - 2, 18, end + 2, 22), fill='white')
    stream = BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def stores(tmp_path):
    path = tmp_path / 'reports.db'
    fixes = {}
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(SCHEMA)
        for day in range(1, 4):
            times = pd.date_range(f'2026-01-0{day} 08:00', periods=8, freq='3h')
            fixes[str(day)] = [[time.isoformat(), (20 + i * 5) / 10, 8.]
                               for i, time in enumerate(times[:7], start=1)]
            for i, (stamp, zone) in enumerate(zip(times, ZONES), start=1):
                row_id = day * 10 + i
                date, clock = stamp.isoformat().split('T')
                db.execute('INSERT INTO images VALUES (?, ?, ?, ?, ?, ?)',
                           (row_id, day, date, clock, i, route_png(i)))
                db.execute('INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?, ?)',
                           (row_id, day, date, clock, ZONE_TOKENS[zone], zone, 'clear'))
    cache = tmp_path / 'graphs'
    return (DayStore(path, fixes, day_ids=[1, 2], cache_root=cache),
            DayStore(path, fixes, day_ids=[3], cache_root=cache))


def test_two_stage_loss_is_normalized_and_masks_stay_destination():
    change = torch.tensor([[.7], [-.3]], requires_grad=True)
    destination = torch.tensor([[8., 1., 0.], [1., 9., 2.]], requires_grad=True)
    log_probability = zone_change_log_probs(change, destination, torch.tensor([0, 1]))
    torch.testing.assert_close(log_probability.exp().sum(1), torch.ones(2))
    torch.testing.assert_close(log_probability[0, 0].exp(), torch.sigmoid(-change[0, 0]))
    torch.nn.functional.nll_loss(log_probability, torch.tensor([0, 2])).backward()
    assert torch.count_nonzero(destination.grad[0]) == 0
    assert destination.grad[1, 1] == 0


def test_gps_gap_uses_den_and_previous_position(stores):
    _, val = stores
    day = val.get(3).inputs
    den, middle, tip = (20, 20), (20, 40), (20, 60)
    graph = Graph((101, 101), (den, middle, tip), (Edge((den, middle), 20), Edge((middle, tip), 20)),
                  (den, middle, tip), (den,), marker_found=True)
    repeat = replace(graph, new_nodes=())
    outage = replace(day, graphs=(graph, repeat), gps=day.gps[:2] * 0)
    inferred = NextZoneGRU().report_graphs(outage)
    assert [g.endpoints for g in inferred] == [(tip,), (tip,)]
    gps = np.array([[.55, .65, 1], [0, 0, 0], [.70, .65, 1]], dtype=np.float32)
    assert waterhole_features(gps).flatten().tolist() == pytest.approx([
        .20, 1, 0, 0, 0, 0, 0, 0, .05, 1, .15, 1,
    ])


def test_future_updates_leave_earlier_predictions_unchanged(stores):
    _, val = stores
    original = val.get(3)
    reports, logs = val.get_tables(3)
    reports.loc[1, ['gps_x_km', 'gps_y_km']] = float('nan')
    logs.at[1, 'logs'] = dict(event_name='DRINK', zone='Waterhole', weather='rain')
    altered = make_day_examples(reports, logs, original.frames, CATEGORIES, ZONES)
    assert original.targets[0] != altered.targets[0]
    assert altered.inputs.change_events[0].tolist() == original.inputs.change_events[0].tolist()
    assert altered.inputs.change_events[1, :2].tolist() == [0, 1]
    model = NextZoneGRU().eval()
    with torch.no_grad():
        before, after = model([original.inputs, altered.inputs])
    torch.testing.assert_close(before[0], after[0], rtol=2e-5, atol=2e-6)

    stream = DayPredictor(model)
    for i, checkpoint in enumerate(altered.inputs.checkpoints[:3]):
        visible = get_ai_input(reports, logs, checkpoint)
        _, probabilities = stream.predict(*visible)
        torch.testing.assert_close(torch.tensor(list(probabilities.values())), after[i].exp(), rtol=2e-5, atol=2e-6)
        assert len(stream.last_updates) == 1
        stream.predict(*visible)
        assert not stream.last_updates


def test_training_resume_reload_and_validation(stores, tmp_path):
    train, val = stores
    settings = model_settings(batch_size=1, freeze_epochs=1)
    autoencoder, _ = pretrain_pipeline(train, val, tmp_path / 'autoencoder.pt',
                                      settings=settings, epochs=1, device='cpu')
    direct, resumed = tmp_path / 'direct.pt', tmp_path / 'resumed.pt'
    kwargs = dict(settings=settings, pretrained=autoencoder.encoder, epochs=1, device='cpu')
    train_pipeline(train, val, direct, **kwargs)
    _, progress = train_pipeline(train, val, resumed, stop_after_batches=1, **kwargs)
    assert progress['next_offset'] == 1
    train_pipeline(train, val, resumed, resume=True, **kwargs)
    for key, tensor in read_checkpoint(direct)['weights'].items():
        torch.testing.assert_close(read_checkpoint(resumed)['weights'][key], tensor, rtol=0, atol=0)
    model = load_checkpoint(resumed, 'cpu')
    predictions, overall, by_time = validate_pipeline(model, val, batch_size=1)
    assert len(predictions) == len(by_time) == 7
    assert np.isfinite(overall['loss']).all()
    reports, logs = val.get_tables(3)
    zone, probabilities = predict_pipeline(model, reports, logs, reports.loc[2, 'time'])
    assert zone == predictions.iloc[2].predicted_zone
    assert sum(probabilities.values()) == pytest.approx(1)


def test_validation_loss_progress_separates_checkpoint_selection_from_patience():
    progress = dict(best_score=None, bad_epochs=0)
    settings = model_settings(patience=5, min_delta=0.001)
    losses = [0.8000, 0.7996, 0.7992, 0.7988, 0.7986, 0.7990, 0.7991, 0.7990, 0.7989]
    best_epochs, counts = [], []
    for epoch, loss in enumerate(losses, start=1):
        entry = dict(epoch=epoch, val_loss=loss, val_accuracy=0.60 + epoch / 100)
        if update_gru_validation(progress, entry, settings['min_delta'], count_patience=True):
            best_epochs.append(epoch)
        counts.append(progress['bad_epochs'])

    assert counts == [0, 1, 2, 0, 1, 2, 3, 4, 5]
    assert best_epochs == [1, 2, 3, 4, 5]
    assert progress['best_epoch'] == 5
    assert progress['bad_epochs'] == settings['patience']
    assert progress['plateau_loss'] == pytest.approx(0.7988)


def test_validation_loss_progress_respects_encoder_freeze():
    progress = dict(best_score=None, bad_epochs=0)
    update_gru_validation(progress, dict(epoch=1, val_loss=.80, val_accuracy=.65),
                          .001, count_patience=False)
    update_gru_validation(progress, dict(epoch=2, val_loss=.81, val_accuracy=.66),
                          .001, count_patience=False)
    assert progress['bad_epochs'] == 0
    update_gru_validation(progress, dict(epoch=3, val_loss=.81, val_accuracy=.66),
                          .001, count_patience=True)
    assert progress['bad_epochs'] == 1
    with pytest.raises(ValueError, match='finite'):
        update_gru_validation(progress, dict(epoch=4, val_loss=float('nan'), val_accuracy=.66),
                              .001, count_patience=True)


@pytest.mark.parametrize('next_offset, expected_epoch', [(0, 3), (16, 2)])
def test_migrate_gru_validation_only_uses_weights_with_known_validation_loss(next_offset, expected_epoch):
    history = [
        dict(epoch=1, val_loss=.83, val_accuracy=.63),
        dict(epoch=2, val_loss=.81, val_accuracy=.67),
        dict(epoch=3, val_loss=.80, val_accuracy=.66),
    ]
    saved = dict(progress=dict(history=history, epoch=3, next_offset=next_offset, bad_epochs=5),
                 best_weights={'epoch': 2}, weights={'epoch': 3})
    progress, weights = migrate_gru_validation(saved, min_delta=.001)
    assert weights['epoch'] == progress['best_epoch'] == expected_epoch
    assert progress['next_offset'] == next_offset
    assert progress['bad_epochs'] == 0
