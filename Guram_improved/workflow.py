"""Small verification data and the full experiment calls used in the notebook."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import mkdtemp
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from lionsim.config import load_config
from lionsim.io_utils import atomic_output
from lionsim.plotting import render_reports
from lionsim.sqlite_common import SCHEMA, digest, read_only, write_json

from .benchmark import baseline_functions, evaluate_baseline
from .data import DayStore, baseline_labels, get_ai_input, get_target_zone, verify_release
from .gps import observed_fixes
from .training import (RunSettings, evaluate_pipeline, predict_checkpoint, pretrain_pipeline, read_checkpoint,
                       summarize_results, train_pipeline, validate_pipeline)


SMOKE_SPLITS = {'train': 4, 'val': 3, 'test': 3}
SMOKE_VERSION = 2


def render_fixture_day(day_id, start, split_number):
    """Use the production PNG renderer on a short, deliberately traceable route."""
    config = load_config()
    config['images']['size_px'] = 250
    offset = 0.05 * (day_id + split_number)
    waypoints = [(2, 8), (2.65, 7.65), (3.3, 7.15), (3.8, 6.4 + offset), (4.65, 6.3),
                 (5.15, 5.7), (5.45, 4.95 - offset), (6.2 + offset, 4.35), (7.2, 4.1)]
    gps = pd.DataFrame(waypoints, columns=['x_km', 'y_km'])
    checkpoints = pd.date_range(start + pd.Timedelta(hours=8), periods=8, freq='3h')
    reports = [{'path_up_to_index': i, 'report_time': time.isoformat(), 'report_index': i}
               for i, time in enumerate(checkpoints, start=1)]
    blobs = render_reports(SimpleNamespace(gps=gps), reports, config, None)
    images = [((day_id - 1) * 8 + i, day_id, time.strftime('%Y-%m-%d'), time.strftime('%H:%M:%S'), i, blob)
              for i, (time, blob) in enumerate(zip(checkpoints, blobs), start=1)]
    zones = [('WOKE_UP', 'Den'), ('ENTER_KOPJE', 'Kopje'), ('ENTER_SHADE', 'Shade'),
             ('ENTER_PLAIN', 'Plain'), ('ENTER_ROAD', 'Road'), ('ENTER_WATER', 'Waterhole'),
             ('ENTER_HUNT', 'Hunting ground'), ('ENTER_FEED', 'Feeding spot')]
    times = [start + pd.Timedelta(hours=6), *checkpoints[1:]]
    logs = [(day_id * 100 + i, day_id, time.strftime('%Y-%m-%d'), time.strftime('%H:%M:%S'), event, zone, 'clear')
            for i, (time, (event, zone)) in enumerate(zip(times, zones), start=1)]
    fixes = [[time.isoformat(), *waypoint] for time, waypoint in zip(checkpoints[:7], waypoints[1:8])]
    return images, logs, fixes


def prepare_smoke_data(output):
    directory = Path(output) / f'fixtures_v{SMOKE_VERSION}'
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split_number, (split, count) in enumerate(SMOKE_SPLITS.items()):
        path = directory / f'{split}.db'
        fix_path = path.with_suffix('.fixes.json')
        paths[split] = path
        if path.exists() and fix_path.exists():
            continue
        fixes_by_day = {}
        with atomic_output(path) as temporary, closing(sqlite3.connect(temporary)) as connection:
            with connection:
                connection.executescript(SCHEMA)
                for day_id in range(1, count + 1):
                    start = pd.Timestamp('2026-03-01') + pd.Timedelta(days=day_id + 10 * split_number)
                    images, logs, fixes = render_fixture_day(day_id, start, split_number)
                    connection.executemany('INSERT INTO images VALUES (?, ?, ?, ?, ?, ?)', images)
                    connection.executemany('INSERT INTO logs VALUES (?, ?, ?, ?, ?, ?, ?)', logs)
                    fixes_by_day[str(day_id)] = fixes
            write_json(fix_path, fixes_by_day)
    return paths


def open_store(path, output, *, fixes=None, fixes_identity=None):
    categories, zones = baseline_labels()
    fix_path = Path(path).with_suffix('.fixes.json')
    if fixes is None and fix_path.is_file():
        fixes = json.loads(fix_path.read_text())
        fixes_identity = digest(fixes)
    return DayStore(path, Path(output) / 'graphs', categories, zones,
                    fixes=fixes, fixes_identity=fixes_identity)


def open_release_store(root, split, output, *, with_gps=False):
    path = verify_release(root, split)
    fixes, identity = observed_fixes(path, split, Path(output) / 'gps') if with_gps else (None, None)
    store = open_store(path, output, fixes=fixes, fixes_identity=identity)
    if split == 'train':
        with closing(read_only(path)) as connection:
            for field, categories in store.categories.items():
                values = {row[0] if row[0] is not None else 'NONE'
                          for row in connection.execute(f'SELECT DISTINCT {field} FROM logs')}
                if sorted(values | {'NONE', 'UNKNOWN'}) != categories:
                    raise ValueError(f'The training vocab for {field} differs from Guram’s checkpoint')
    return store


def run_smoke(output, *, paths=None):
    """Run the same pretraining, training, resume, and prediction on tiny CPU data."""
    output = Path(output)
    paths = paths if paths is not None else prepare_smoke_data(output)
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix='run-', dir=output))
    settings = RunSettings(device='cpu', batch_size=2, pretrain_epochs=1, train_epochs=2, freeze_epochs=1)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    start = perf_counter()
    try:
        stores = {name: open_store(path, output) for name, path in paths.items()}
        train, val = stores['train'], stores['val']
        pretrain = pretrain_pipeline(train, val, run_dir / 'autoencoder.pt', settings)
        checkpoint = run_dir / 'transformer.pt'
        paused = train_pipeline(train, val, checkpoint, settings, pretrained=pretrain.model.encoder, stop_after_batches=1)
        assert paused.progress['next_offset'] == 2
        result = train_pipeline(train, val, checkpoint, settings, pretrained=pretrain.model.encoder, resume=True)
        assert result.progress['epoch'] == 2 and result.progress['batches'] == 4
        saved = read_checkpoint(checkpoint)
        assert any(not torch.equal(weights.cpu(), saved['weights'][f'encoder.{key}'])
                   for key, weights in pretrain.model.encoder.state_dict().items())
        counts = {}
        fixture_accuracy = {}
        for split, store in stores.items():
            predictions, overall, _ = evaluate_pipeline(result.model, store, 2, cached=True)
            assert len(predictions) == SMOKE_SPLITS[split] * 7 and np.isfinite(predictions['loss']).all()
            counts[split] = len(predictions)
            fixture_accuracy[split] = float(overall['accuracy'].iloc[0])
        cache_work = predictions['refreshed_node_layers']
        full_work = predictions['nodes'] * 3
        assert (cache_work < full_work).any()

        reports, logs = stores['test'].get_tables(1)
        reference_label = baseline_functions()['get_target_zone']
        for target_time in reports['time'].iloc[1:]:
            assert get_target_zone(logs, target_time) == reference_label(logs, target_time, 1)
        day = stores['test'].get(1)
        with torch.no_grad():
            packed = result.model([day.inputs])[0]
            cached, _ = result.model.predict_day(day.inputs)
        torch.testing.assert_close(packed, cached, rtol=2e-5, atol=2e-6)
        visible = get_ai_input(reports, logs, day.inputs.checkpoints[0])
        predicted_zone, scores = predict_checkpoint(result.model, *visible, stores['test'].categories, stores['test'].zones)
        torch.testing.assert_close(scores[0], packed[0], rtol=2e-5, atol=2e-6)
        assert result.model.gps_embedding is not None and result.model.change_head is not None
        torch.testing.assert_close(scores.exp().sum(1), torch.ones(1))
        metrics = {
            'predictions': counts, 'fixture_accuracy': fixture_accuracy,
            'seconds': round(perf_counter() - start, 2), 'checkpoint_batches': result.progress['batches'],
            'validation_reconstruction_rmse_px': pretrain.progress['history'][0]['val_rmse_px'],
            'example_prediction': predicted_zone, 'score_shape': list(scores.shape),
            'checkpoint': str(checkpoint),
            'fixture_test_node_layers_refreshed': int(cache_work.sum()),
            'fixture_test_node_layers_full': int(full_work.sum()),
            'fixture_update_ms_p50': float(predictions['update_ms'].median()),
            'fixture_update_ms_p95': float(predictions['update_ms'].quantile(0.95)),
        }
        (run_dir / 'verification.json').write_text(json.dumps(metrics, indent=2) + '\n')
        return result.model, metrics
    finally:
        torch.set_num_threads(previous_threads)


def run_experiments(train, val, output, settings, *, resume=False):
    output = Path(output)
    autoencoder = pretrain_pipeline(train, val, output / 'autoencoder.pt', settings, resume=resume)
    comparisons = []
    for name in ('transformer', 'gru', 'logs_only', 'from_scratch'):
        path = output / f'{name}.pt'
        run = train_pipeline(train, val, path, settings, name=name, pretrained=autoencoder.model.encoder, resume=resume)
        _, overall, _ = validate_pipeline(run.model, val, settings.batch_size)
        comparisons.append({'model': name, **overall.iloc[0].to_dict()})
    baseline = evaluate_baseline(val, settings.batch_size, settings.device)
    overall, _ = summarize_results(baseline)
    comparisons.append({'model': 'guram', **overall.iloc[0].to_dict()})
    table = pd.DataFrame(comparisons)
    table.to_csv(output / 'validation_comparison.csv', index=False)
    eligible = table[table['model'].isin(['transformer', 'gru'])]
    winner = eligible.sort_values(['accuracy', 'loss'], ascending=[False, True], kind='stable').iloc[0]['model']
    checkpoint = output / f'{winner}.pt'
    choice = {'model': winner, 'checkpoint': checkpoint.name, 'sha256': file_digest(checkpoint),
              'validation': comparisons}
    with atomic_output(output / 'selection.json') as temporary:
        temporary.write_text(json.dumps(choice, indent=2) + '\n')
    return table, checkpoint


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def selected_checkpoint(output):
    output = Path(output)
    manifest = output / 'selection.json'
    if not manifest.is_file():
        raise FileNotFoundError('Run full training and validation before evaluating the test split.')
    choice = json.loads(manifest.read_text())
    checkpoint = output / choice['checkpoint']
    if file_digest(checkpoint) != choice['sha256']:
        raise ValueError('The selected checkpoint changed. Complete validation before evaluating the test split.')
    return checkpoint
