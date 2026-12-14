"""Causal data processing and real-data end-to-end checks for the lion CNN."""

import copy
import io
import random

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from SimpleCNN import helpers as h


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def settings():
    return h.model_settings(image_size=32)


@pytest.fixture
def day():
    return h.get_day(1)


def test_causal_examples_and_target_shift(day, settings):
    original = {k: v.copy(deep=True) for k, v in day.items()}
    examples = h.make_day_examples(day, settings)
    labels = h.day_label(day)
    assert len(examples) == 7
    assert [e['target_zone'] for e in examples] == labels[1:]
    assert examples[-1]['checkpoint'] == '02:00'
    assert examples[-1]['target_time'] == '05:00'
    for i, example in enumerate(examples):
        assert example['image'].shape == (8, 32, 32)
        assert example['logs'].shape == (64, 37)
        assert example['report_mask'].tolist() == [1.] * (i + 1) + [0.] * (7 - i)
        assert not example['image'][i + 1:].any()
        active = example['logs'][:, -1].bool()
        assert example['logs'][active, :35].sum(dim=1).eq(3).all()
        assert example['logs'][active, 35].le(example['checkpoint_time'][0]).all()
        assert not example['logs'][~active].any()
    # At 08:00, changing later PNGs and the 08:57 entry changes only its target.
    changed = {k: v.copy(deep=True) for k, v in day.items()}
    changed['route'].loc[changed['route'].index[1:], 'image'] = b'not needed before 11:00'
    changed['logs'].loc[4, ['event_name', 'zone']] = ['ENTER_DEN', 'Den']
    visible = h._examples(changed, settings, checkpoint='08:00')[0]
    for key in ['image', 'logs', 'report_mask', 'checkpoint_time']:
        assert torch.equal(visible[key], examples[0][key])
    changed['route'] = original['route']
    assert h.make_day_examples(changed, settings)[0]['target_zone'] != examples[0]['target_zone']
    for key in day:
        pd.testing.assert_frame_equal(day[key], original[key])


def test_clock_and_inspection_helpers(day):
    day = {key: value.drop(columns='date') for key, value in day.items()}
    routes, logs = h.my_day_to_entry(day)
    assert [len(r) for r in routes] == list(range(1, 9))
    assert logs[-1]['time_of_day'].between(0, 1440).all()
    first_id = logs[0].id.iloc[0]
    assert all(log.loc[log.id == first_id, 'time_of_day'].iloc[0] == logs[0].time_of_day.iloc[0]
               for log in logs)
    assert h.clock_to_number(pd.Timedelta(days=1, hours=2)) == 1260
    shuffled = {k: v.sample(frac=1, random_state=3) for k, v in day.items()}
    assert h.day_label(shuffled) == h.day_label(day)


def test_categories_empty_history_and_limits(day, settings):
    sample = day['logs'].iloc[:1].copy()
    sample.loc[:, 'zone'] = None
    sample.loc[:, 'event_name'] = 'NEW_EVENT'
    sample.loc[:, 'weather'] = 'NEW_WEATHER'
    encoded = h.one_hot_encode(sample, settings)
    assert encoded['zone=NONE'].iloc[0] == 1
    assert encoded['event_name=UNKNOWN'].iloc[0] == 1
    assert encoded['weather=UNKNOWN'].iloc[0] == 1
    assert len(settings['feature_columns']) == 35
    single = h.one_hot_encode(sample.iloc[0], settings)
    assert single['zone=NONE'] == 1
    empty = {**day, 'logs': day['logs'].iloc[:0]}
    assert h.day_label(empty) == ['Den'] * 8
    assert all(not e['logs'].any() for e in h.make_day_examples(empty, settings))
    with pytest.raises(ValueError, match='max_events'):
        h.make_day_examples(day, h.model_settings(image_size=32, max_events=1))
    with pytest.raises(ValueError, match='ordered'):
        h.make_day_examples({**day, 'route': day['route'].iloc[:-1]}, settings)
    with pytest.raises(ValueError, match='05:00'):
        h._checkpoint_minutes('05:00')


def test_image_preprocessing_retains_thin_near_white_paths(settings):
    rgb = np.zeros((1000, 1000, 3), dtype=np.uint8)
    rgb[10, 10] = 220
    rgb[500, 500] = 255
    rgb[700, 700] = 199
    original = rgb.copy()
    black = h.black_out(rgb)
    assert black[10, 10].tolist() == [255] * 3
    assert not black[700, 700].any()
    assert np.array_equal(rgb, original)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format='PNG')
    tensor = h.process_image(buffer.getvalue(), settings)
    assert tensor.shape == (32, 32)
    assert tensor.dtype == torch.float32
    assert set(tensor.unique().tolist()) == {0., 1.}
    assert tensor[0, 0] == 1
    assert tensor[16, 16] == 1


def test_checkpoint_boundary_labels():
    logs = pd.DataFrame(dict(id=[1, 2, 3, 4], day_index=[1] * 4,
        time_of_day=['08:00:00', '23:00:00', '02:00:00', '02:30:00'],
        event_name=['ENTER_DEN', 'ENTER_PLAIN', 'ENTER_SHADE', 'FAIL'],
        zone=['Den', 'Plain', 'Shade', 'Waterhole'], weather=['clear'] * 4))
    route = pd.DataFrame(dict(id=range(1, 9), day_index=[1] * 8,
        time_of_day=['08:00:00', '11:00:00', '14:00:00', '17:00:00',
                     '20:00:00', '23:00:00', '02:00:00', '05:00:00']))
    assert h.day_label(dict(route=route, logs=logs)) == ['Den'] * 5 + ['Plain', 'Shade', 'Shade']


def test_training_both_branches_and_prediction(day, settings):
    torch.manual_seed(7)
    model, optimizer = h.create_model(settings, device='cpu')
    examples = h.make_day_examples(day, settings)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    results = h.run_ai_batch(model, examples, settings, optimizer, batch_size=3)
    assert len(results) == 7 and np.isfinite(results.loss).all()
    for branch in ['cnn', 'standard', 'net']:
        assert any(not torch.equal(value, before[key]) for key, value in model.state_dict().items()
                   if key.startswith(branch + '.'))
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for p in getattr(model, branch).parameters())
    evaluated = h.run_ai_batch(model, examples, settings, batch_size=3)
    route, logs = h._day_tables(day)
    for i in [0, 6]:
        example = examples[i]
        cutoff = example['checkpoint_minutes']
        visible = {'route': route.loc[route._minutes <= cutoff].drop(columns='_minutes'),
                   'logs': logs.loc[logs._minutes <= cutoff].drop(columns='_minutes')}
        prediction = h.predict_pipeline(model, settings, visible, example['checkpoint'])
        assert prediction.predicted_zone.iloc[0] == evaluated.predicted_zone.iloc[i]
        assert prediction.filter(like='probability_').sum(axis=1).iloc[0] == pytest.approx(1)
        full = h.predict_pipeline(model, settings, day, example['checkpoint'])
        pd.testing.assert_frame_equal(prediction, full)
    assert model.training


def test_reload_resume_matches_direct_training(tmp_path, settings):
    torch.manual_seed(7)
    model, optimizer = h.create_model(settings, device='cpu')
    days = [1, 2, 3, 4]
    first = h.prepare_ai_batch(h.load_day_batch(days[:2]), settings)
    second = h.prepare_ai_batch(h.load_day_batch(days[2:]), settings)
    h.run_ai_batch(model, first, settings, optimizer, batch_size=3)
    progress = dict(source_path=str(h.TRAIN_PATH.resolve()), day_ids=days, day_batch_size=2,
                    batch_size=3, next_epoch=0, next_day_offset=2, history=[])
    path = tmp_path / 'resume.pt'
    h.save_checkpoint(path, model, optimizer, settings, progress)
    expected_rng = random.random(), np.random.rand(), torch.rand(1)
    restored, restored_optimizer, cfg, saved = h.load_checkpoint(path, device='cpu')
    assert random.random() == expected_rng[0]
    assert np.random.rand() == expected_rng[1]
    assert torch.equal(torch.rand(1), expected_rng[2])
    assert cfg == settings and saved == progress and restored_optimizer.state
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])
    h.run_ai_batch(model, second, settings, optimizer, batch_size=3)
    resumed, _, _, finished = h.train_pipeline(checkpoint_path=path, day_ids=days,
        day_batch_size=2, batch_size=3, epochs=1, device='cpu')
    assert finished['next_epoch'] == 1 and finished['next_day_offset'] == 0
    for key, value in model.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key])
    # Rerunning a completed run must not retrain it.
    again, _, _, same = h.train_pipeline(checkpoint_path=path, day_ids=days,
        day_batch_size=2, batch_size=3, epochs=1, device='cpu')
    assert same == finished
    for key, value in resumed.state_dict().items():
        assert torch.equal(value, again.state_dict()[key])
    with pytest.raises(FileExistsError):
        h.train_pipeline(checkpoint_path=path, day_ids=days, resume=False, device='cpu')
    with pytest.raises(ValueError, match='batch_size'):
        h.train_pipeline(checkpoint_path=path, day_ids=days, day_batch_size=2, batch_size=4, device='cpu')
    with pytest.raises(ValueError, match='settings'):
        h.train_pipeline(checkpoint_path=path, day_ids=days, day_batch_size=2,
                         batch_size=3, settings=h.model_settings(), device='cpu')


def test_real_split_evaluation_preserves_state(settings):
    torch.manual_seed(7)
    model, optimizer = h.create_model(settings, device='cpu')
    examples = h.make_day_examples(h.get_day(1), settings)
    h.run_ai_batch(model, examples, settings, optimizer)
    before = copy.deepcopy(model.state_dict())
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    for function in [h.validate_pipeline, h.test_pipeline]:
        predictions, overall, by_time = function(model, settings, day_ids=[1, 2, 3],
                                                 day_batch_size=2, batch_size=3)
        assert len(predictions) == 21 and len(by_time) == 7
        assert overall.predictions.iloc[0] == 21
        assert overall.loss.iloc[0] == pytest.approx(predictions.loss.mean())
        assert overall.accuracy.iloc[0] == pytest.approx(predictions.correct.mean())
        assert by_time.predictions.eq(3).all()
        assert model.training
        for key, value in model.state_dict().items():
            assert torch.equal(value, before[key])
    after = optimizer.state_dict()
    assert after['param_groups'] == optimizer_before['param_groups']
    for key, entry in optimizer_before['state'].items():
        for name, value in entry.items():
            assert torch.equal(value, after['state'][key][name])


def test_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    assert h.select_device().type == 'cpu'
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    assert h.select_device().type == 'mps'
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    assert h.select_device().type == 'cuda'
    assert h.select_device('cpu').type == 'cpu'
    with pytest.raises(ValueError):
        h.select_device('invalid')


@pytest.mark.parametrize('device', ['mps', 'cuda'])
def test_available_accelerator_training_reload(tmp_path, day, settings, device):
    available = torch.backends.mps.is_available() if device == 'mps' else torch.cuda.is_available()
    if not available:
        pytest.skip(f'{device} unavailable')
    model, optimizer = h.create_model(settings, device=device)
    examples = h.make_day_examples(day, settings)
    result = h.run_ai_batch(model, examples, settings, optimizer, batch_size=3)
    assert np.isfinite(result.loss).all()
    expected = h.predict_pipeline(model, settings, day, '08:00')
    path = tmp_path / 'device.pt'
    h.save_checkpoint(path, model, optimizer, settings, {})
    restored, opt, _, _ = h.load_checkpoint(path, device=device)
    actual = h.predict_pipeline(restored, settings, day, '08:00')
    np.testing.assert_allclose(actual.filter(like='probability_'),
                               expected.filter(like='probability_'), rtol=1e-4, atol=1e-5)
    h.run_ai_batch(restored, examples, settings, opt, batch_size=3)
    cpu_model, _, _, _ = h.load_checkpoint(path, device='cpu')
    cpu = h.predict_pipeline(cpu_model, settings, day, '08:00')
    np.testing.assert_allclose(cpu.filter(like='probability_'),
                               expected.filter(like='probability_'), rtol=1e-3, atol=1e-4)


def test_fresh_pipeline_and_total_epoch_resume(tmp_path, settings):
    path = tmp_path / 'fresh.pt'
    model, _, saved_settings, progress = h.train_pipeline(
        checkpoint_path=path, day_ids=[1, 2], epochs=1,
        day_batch_size=1, batch_size=4, settings=settings, device='cpu')
    assert saved_settings == settings
    assert progress['next_epoch'] == 1 and len(progress['history']) == 2
    before = {key: value.clone() for key, value in model.state_dict().items()}
    model, _, _, progress = h.train_pipeline(
        checkpoint_path=path, day_ids=[1, 2], epochs=2,
        day_batch_size=1, batch_size=4, device='cpu')
    assert progress['next_epoch'] == 2 and len(progress['history']) == 4
    assert any(not torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert progress['history'][-1]['epoch'] == 2
    with pytest.raises(ValueError, match='day_ids'):
        h.train_pipeline(checkpoint_path=path, day_ids=[2, 1], day_batch_size=1, batch_size=4)
