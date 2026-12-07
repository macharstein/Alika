"""Focused checks for the beginner-friendly baseline cells, without running plotting cells."""
import ast
from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch


@pytest.fixture(scope='module')
def baseline():
    folder = Path(__file__).parent
    notebook = json.loads((folder / 'data.ipynb').read_text())
    scope = dict(pd=pd, np=np, torch=torch, sqlite3=sqlite3, closing=closing,
                 Path=Path, io=io, Image=Image, db_path=folder.parent / 'data/train/lion_train.db')
    # Only definitions from earlier sections are needed by the baseline.
    for i in [8, 11, 20, 21]:
        tree = ast.parse(''.join(notebook['cells'][i]['source']))
        definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<gathering>', 'exec'), scope)
    for cell in notebook['cells']:
        part = cell.get('metadata', {}).get('lstm_part', '')
        if part and part[:2] <= '06':
            exec(''.join(cell['source']), scope)
            if part == '01_settings':
                scope['DEVICE'] = 'cpu'
    torch.set_num_threads(1)
    scope['display'] = lambda value: None
    scope['source'] = scope['db_path']
    scope['categories'] = scope['get_categories'](scope['source'])
    scope['settings'] = scope['get_model_settings'](scope['source'])
    scope['zones'] = [z for z in scope['categories']['zone'] if z not in ['NONE', 'UNKNOWN']]
    scope['tables'] = scope['get_ai_tables']([1, 2, 3, 4], scope['source'])
    return scope


def test_examples_and_causal_cutoffs(baseline):
    b = baseline
    w, logs = b['tables']
    examples = b['make_day_examples'](w, logs, 1, b['categories'], b['settings'])
    assert len(examples) == 7
    assert [e['route'].shape for e in examples] == [(k, 3000) for k in range(1, 8)]
    assert examples[-1]['checkpoint'].hour == 2
    assert examples[-1]['target_time'].hour == 5
    assert examples[-1]['checkpoint'].date() > examples[-2]['checkpoint'].date()
    for e in examples:
        _, visible = b['get_ai_input'](w, logs, 1, e['checkpoint'])
        assert len(e['logs']) == len(visible)
        assert visible['time'].le(e['checkpoint']).all()
        assert e['route'].min() >= 0 and e['route'].max() <= 1
    # Change future logs: the 08:00 input must stay identical while its label changes.
    changed = logs.copy(deep=True)
    index = changed.index[(changed.day_id == 1) & (changed.time > examples[0]['checkpoint'])][0]
    changed.at[index, 'logs'] = dict(event_name='ENTER_DEN', zone='Den', weather='clear')
    new_example = b['make_day_examples'](w, changed, 1, b['categories'], b['settings'])[0]
    assert torch.equal(new_example['logs'], examples[0]['logs'])
    assert new_example['target_zone'] == 'Den'
    assert examples[0]['target_zone'] == 'Shade'


def test_encoding_labels_and_errors(baseline):
    b = baseline
    w, logs = b['tables']
    small = w.iloc[:1].copy()
    small.at[small.index[0], 'white_pixels'] = [(999, 0)]
    encoded = b['encode_route'](small, b['settings'])
    assert encoded[0, 0] == 1 and torch.count_nonzero(encoded) == 1
    small.at[small.index[0], 'white_pixels'] = [(1, 1)] * 1501
    with pytest.raises(ValueError, match='Day 1.*1500'):
        b['encode_route'](small, b['settings'])
    unknown = pd.DataFrame({'logs': [dict(event_name='NEW_EVENT', zone=None, weather='NEW_WEATHER')]})
    values = b['encode_logs'](unknown, b['categories'])
    assert values.sum().item() == 3
    assert values[0, b['categories']['event_name'].index('UNKNOWN')] == 1
    offset = len(b['categories']['event_name'])
    assert values[0, offset + b['categories']['zone'].index('NONE')] == 1
    empty = logs.iloc[:0]
    assert b['get_target_zone'](empty, pd.Timestamp('2026-01-01 11:00'), 1) == 'Den'
    # A non-entry event with a different zone must not change the target.
    sample = pd.DataFrame({'time': pd.to_datetime(['2026-01-01 08:00', '2026-01-01 09:00']),
        'logs': [dict(event_name='ENTER_PLAIN', zone='Plain'), dict(event_name='FAIL', zone='Den')]})
    assert b['get_target_zone'](sample, pd.Timestamp('2026-01-01 11:00'), 1) == 'Plain'
    model, _ = b['create_model'](b['categories'], b['settings'], b['zones'], 0.001)
    assert model(encoded, b['encode_logs'](empty, b['categories'])).shape == (1, 8)


def test_train_reload_resume_and_validation(baseline, tmp_path):
    b = baseline
    categories, settings, zones = b['categories'], b['settings'], b['zones']
    torch.manual_seed(7)
    model, optimizer = b['create_model'](categories, settings, zones, 0.001)
    w, logs = b['tables']
    batch1 = w[w.day_id <= 2], logs[logs.day_id <= 2]
    batch2 = w[w.day_id > 2], logs[logs.day_id > 2]
    before = model.head.weight.detach().clone()
    result = b['run_ai_batch'](model, *batch1, categories, settings, zones, optimizer)
    assert len(result) == 14 and np.isfinite(result.loss).all()
    assert not torch.equal(before, model.head.weight)
    progress = dict(source_path=str(b['source'].resolve()), day_ids=[1, 2, 3, 4], batch_size=2,
                    next_epoch=0, next_day_offset=2, history=[])
    path = tmp_path / 'model.pt'
    b['save_checkpoint'](path, model, optimizer, categories, settings, zones, progress)
    restored, restored_optimizer, cats, cfg, labels, saved = b['load_checkpoint'](path)
    example = b['make_day_examples'](w, logs, 1, categories, settings)[0]
    with torch.no_grad():
        assert torch.equal(model(example['route'], example['logs']), restored(example['route'], example['logs']))
    assert cats == categories and cfg == settings and labels == zones and saved == progress
    assert restored_optimizer.state_dict()['state']
    # Compare continuing directly with resuming from the saved next-batch position.
    b['run_ai_batch'](model, *batch2, categories, settings, zones, optimizer)
    resumed, _, _, _, _, final = b['train_pipeline'](
        b['source'], path, day_ids=[1, 2, 3, 4], batch_size=2, resume=True)
    assert final['next_epoch'] == 1 and final['next_day_offset'] == 0
    for key, value in model.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key])
    val_path = b['source'].parent.parent / 'val/lion_val.db'
    vw, vl = b['get_ai_tables']([1, 2], val_path)
    before_validation = {key: value.clone() for key, value in resumed.state_dict().items()}
    validation = b['run_ai_batch'](resumed, vw, vl, categories, settings, zones)
    assert len(validation) == 14 and np.isfinite(validation.loss).all()
    for key, value in resumed.state_dict().items():
        assert torch.equal(value, before_validation[key])


def test_device_selection(baseline, monkeypatch, capsys):
    b = baseline
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    assert b['select_device']('auto').type == 'cpu'
    assert 'continuing on CPU' in capsys.readouterr().out
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    assert b['select_device']('auto').type == 'mps'
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    assert b['select_device']('auto').type == 'cuda'
    assert b['select_device']('cpu').type == 'cpu'
    with pytest.raises(ValueError, match='Device must'):
        b['select_device']('invalid')


def test_evaluation_pipelines_preserve_state(baseline):
    import copy
    b = baseline
    cats, cfg, zones = b['categories'], b['settings'], b['zones']
    model, optimizer = b['create_model'](cats, cfg, zones, 0.001, device='cpu')
    b['run_ai_batch'](model, *b['tables'], cats, cfg, zones, optimizer)
    weights = {key: value.clone() for key, value in model.state_dict().items()}
    state = copy.deepcopy(optimizer.state_dict())
    model.train()
    root = Path(__file__).parent.parent
    for function, split, name in [('validate_pipeline', 'val', 'lion_val.db'),
                                   ('test_pipeline', 'test', 'lion_test.db')]:
        path = root / 'data_2' / split / name
        # Three days and batches of two force a shorter final batch.
        predictions, overall, by_time = b[function](model, cats, cfg, zones,
            source_path=path, day_ids=[1, 2, 3], batch_size=2)
        assert len(predictions) == 21 and len(by_time) == 7
        assert overall.predictions.iloc[0] == 21
        assert overall.loss.iloc[0] == pytest.approx(predictions.loss.mean())
        assert overall.accuracy.iloc[0] == pytest.approx(predictions.correct.mean())
        assert by_time.predictions.eq(3).all()
        assert model.training
        for key, value in model.state_dict().items():
            assert torch.equal(value, weights[key])
    after = optimizer.state_dict()
    assert after['param_groups'] == state['param_groups']
    for key, entry in state['state'].items():
        for name, value in entry.items():
            assert torch.equal(value, after['state'][key][name])


@pytest.mark.parametrize('device', ['cpu', 'mps', 'cuda'])
def test_real_device_training_and_reload(baseline, tmp_path, device):
    b = baseline
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable in this runtime')
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable in this runtime')
    cats, cfg, zones = b['categories'], b['settings'], b['zones']
    model, optimizer = b['create_model'](cats, cfg, zones, 0.001, device=device)
    w, logs = b['tables']
    w, logs = w[w.day_id == 1], logs[logs.day_id == 1]
    examples = b['prepare_ai_batch'](w, logs, cats, cfg, zones, torch.device(device))
    for example in examples:
        for field in ['route', 'logs', 'target']:
            assert example[field].device.type == device
    before = model.head.weight.detach().clone()
    result = b['run_ai_batch'](model, w, logs, cats, cfg, zones, optimizer)
    assert len(result) == 7 and np.isfinite(result.loss).all()
    assert not torch.equal(model.head.weight, before)
    for entry in optimizer.state.values():
        assert entry['exp_avg'].device.type == device
        assert entry['exp_avg_sq'].device.type == device
    path = tmp_path / 'device.pt'
    b['save_checkpoint'](path, model, optimizer, cats, cfg, zones, {'next_epoch': 1})
    restored, restored_opt, _, _, _, progress = b['load_checkpoint'](path, device=device)
    assert progress == {'next_epoch': 1}
    example = examples[0]
    with torch.no_grad():
        expected = model(example['route'], example['logs'])
        actual = restored(example['route'], example['logs'])
        torch.testing.assert_close(actual, expected)
        empty = example['logs'][:0]
        assert restored(example['route'], empty).shape == (1, 8)
    b['run_ai_batch'](restored, w, logs, cats, cfg, zones, restored_opt)
    # Checkpoints also load on CPU for use on another machine.
    cpu_model, _, _, _, _, _ = b['load_checkpoint'](path, device='cpu')
    with torch.no_grad():
        cpu_scores = cpu_model(example['route'].cpu(), example['logs'].cpu())
        torch.testing.assert_close(cpu_scores, expected.cpu(), rtol=1e-3, atol=1e-4)
    # The one-step MPS workaround must preserve the CPU calculation and gradients.
    model.zero_grad()
    cpu_model.zero_grad()
    model(example['route'], example['logs']).sum().backward()
    cpu_model(example['route'].cpu(), example['logs'].cpu()).sum().backward()
    for gpu_parameter, cpu_parameter in zip(model.parameters(), cpu_model.parameters()):
        torch.testing.assert_close(gpu_parameter.grad.cpu(), cpu_parameter.grad, rtol=3e-3, atol=3e-4)
