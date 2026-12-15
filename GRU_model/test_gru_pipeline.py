"""Causality, encoder parity, and checkpoint checks for the final GRU."""

from contextlib import closing
from io import BytesIO
import shutil
import sqlite3

import pandas as pd
from PIL import Image, ImageDraw
import pytest
import torch

from GRU_model import helpers as gru
from SimpleCNN import helpers as cnn
from tools.compare_forecasts import match_results


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def database(tmp_path, forecast_schema):
    path = tmp_path / 'train.db'
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript(forecast_schema)
        for day in (1, 2):
            reports = pd.date_range(f'2026-01-0{day} 08:00', periods=8, freq='3h')
            for index, timestamp in enumerate(reports, start=1):
                position = (index + day - 2) % len(cnn.ZONES)
                zone, event = cnn.ZONES[position], cnn.EVENTS[position]
                date, clock = timestamp.isoformat().split('T')
                identifier = 8 * (day - 1) + index
                image = Image.new('RGB', (32, 32))
                ImageDraw.Draw(image).line((2, day * 2, 8 + index, 10), fill='white', width=2)
                with BytesIO() as buffer:
                    image.save(buffer, 'PNG')
                    connection.execute('INSERT INTO images VALUES (?, ?, ?, ?, ?, ?)',
                                       (identifier, day, date, clock, index, buffer.getvalue()))
                connection.execute('INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?, ?)',
                                   (identifier, day, date, clock, event, zone, 'clear'))
    return path


def test_encoder_parity_and_day_state(database):
    torch.manual_seed(7)
    model = gru.NextZoneGRU().eval()
    days = cnn.load_day_batch([1, 2], database)
    cnn_steps = cnn.make_day_examples(days[0])
    sequences = next(gru._day_batches(model, database, [1, 2], 2))
    for actual, expected in zip(sequences[0], cnn_steps):
        for key in gru.INPUT_KEYS:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert type(model.cnn) is cnn.CNN
    assert type(model.standard) is cnn.SimpleNN
    assert model.temporal.input_size == 137
    assert model.temporal.num_layers == 1
    assert not model.temporal.bidirectional

    with torch.no_grad():
        scores = gru._forward(model, sequences)
        first_alone = gru._forward(model, sequences[:1])
        altered = [step.copy() for step in sequences[0]]
        altered[0]['checkpoint_time'] = torch.tensor([0.75])
        changed_earlier = gru._forward(model, [altered])
    assert scores.shape == (2, 7, 8)
    torch.testing.assert_close(scores[0], first_alone[0], atol=1e-6, rtol=1e-6)
    with torch.no_grad():
        second_alone = gru._forward(model, sequences[1:])
    torch.testing.assert_close(scores[1], second_alone[0], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(changed_earlier[0, 1], first_alone[0, 1])


@pytest.mark.parametrize(('checkpoint', 'step'), [('14:00', 2), ('02:00', 6)])
def test_prefix_prediction_matches_full_day(database, checkpoint, step):
    model = gru.NextZoneGRU()
    day = cnn.get_day(1, database)
    examples = cnn.make_day_examples(day)
    with torch.no_grad():
        expected = gru._forward(model, [examples])[0, step].softmax(-1)
    report_prefixes, log_prefixes = cnn.my_day_to_entry(day)
    visible = {'route': report_prefixes[step], 'logs': day['logs'].loc[
        day['logs'].id.isin(log_prefixes[step].id)]}
    _, probabilities = gru.predict_pipeline(model, visible, checkpoint)
    assert sum(probabilities.values()) == pytest.approx(1)
    torch.testing.assert_close(torch.tensor(list(probabilities.values())), expected,
                               atol=1e-6, rtol=1e-6)
    assert model.training

    changed = {key: frame.copy() for key, frame in day.items()}
    changed['route'].loc[step + 1:, 'image'] = b'future PNG'
    changed['logs'].loc[step + 1:, 'weather'] = 'rain'
    _, with_future = gru.predict_pipeline(model, changed, checkpoint)
    assert with_future == probabilities


def test_training_resume_reload_and_evaluation(database, tmp_path):
    validation = tmp_path / 'val.db'
    shutil.copyfile(database, validation)
    path = tmp_path / 'gru.pt'
    _, first = gru.train_pipeline(database, validation, path, epochs=1,
                                  day_ids=[1], val_day_ids=[2], batch_size=1, device='cpu')
    assert len(first) == 1
    assert path.with_name('gru.last.pt').exists()
    path.unlink()
    _, history = gru.train_pipeline(database, validation, path, epochs=2,
                                    day_ids=[1], val_day_ids=[2], batch_size=1, device='cpu')
    assert history['epoch'].tolist() == [1, 2]
    model = gru.load_checkpoint(path, device='cpu')
    predictions, overall, by_time = gru.evaluate_pipeline(model, validation, batch_size=1)
    assert len(match_results(predictions, validation)) == 14
    assert len(by_time) == 7
    assert list(by_time['checkpoint'])[-1] == '02:00'
    assert set(predictions.loc[predictions['checkpoint'] == '02:00', 'target_time']) == {'05:00'}
    _, selected, _ = gru.validate_pipeline(model, validation, day_ids=[2], batch_size=1)
    assert selected.at[0, 'loss'] == pytest.approx(history['validation_loss'].min())
    assert overall.at[0, 'loss'] > 0
