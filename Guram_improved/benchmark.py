"""Compare paired checkpoint predictions with Guram's checked-in baseline."""

import ast
from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn

from .data import BASELINE_CHECKPOINT, ROOT
from .training import evaluate_pipeline, read_checkpoint, select_device


# The baseline lives in a notebook. Load its named definitions without running its training cells.
BASELINE_DEFINITIONS = {
    'turn_into_image', 'get_white_pixels', 'get_ai_tables', 'get_ai_input', 'encode_route',
    'encode_logs', 'get_target_zone', 'make_day_examples', 'lstm_hidden', 'NextZoneLSTM',
    'prepare_ai_batch', 'run_ai_batch',
}


def baseline_functions():
    path = ROOT / 'Guram_baseline/data.ipynb'
    with path.open() as stream:
        notebook = json.load(stream)
    definitions = []
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            tree = ast.parse(''.join(cell['source']))
            definitions.extend(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                               and node.name in BASELINE_DEFINITIONS)
    if {node.name for node in definitions} != BASELINE_DEFINITIONS:
        raise ValueError('The baseline notebook is missing a benchmark definition')
    scope = dict(pd=pd, np=np, torch=torch, nn=nn, sqlite3=sqlite3, closing=closing, Image=Image,
                 io=io, db_path=None)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), scope)
    return scope


def evaluate_baseline(store, batch_size, device):
    baseline = baseline_functions()
    saved = read_checkpoint(BASELINE_CHECKPOINT)
    if saved['zones'] != store.zones or saved['categories'] != store.categories:
        raise ValueError('Guram and the improved model must use the same class and category order')
    log_width = sum(map(len, saved['categories'].values()))
    model = baseline['NextZoneLSTM'](log_width, saved['settings'], len(saved['zones']))
    model.load_state_dict(saved['model_weights'])
    model.to(select_device(device)).eval()
    batches = []
    for start in range(0, len(store.day_ids), batch_size):
        days = store.day_ids[start:start + batch_size]
        reports, logs = baseline['get_ai_tables'](days, store.path)
        batches.append(baseline['run_ai_batch'](model, reports, logs, saved['categories'], saved['settings'], saved['zones']))
    return pd.concat(batches, ignore_index=True)


def compare_predictions(improved, baseline, *, draws=10000, seed=7):
    keys = ['day_id', 'checkpoint', 'target_time', 'target_zone']
    paired = improved.merge(baseline, on=keys, suffixes=('_improved', '_guram'), validate='one_to_one')
    if len(paired) != len(improved) or len(paired) != len(baseline):
        raise ValueError('Improved and Guram predictions have different examples or targets')
    diff = paired['correct_improved'].astype(float) - paired['correct_guram'].astype(float)
    by_day = paired.assign(gain=diff).groupby('day_id')['gain']
    if paired.empty or not by_day.size().eq(7).all():
        raise ValueError('A paired benchmark requires all seven reports per day')
    gains = by_day.mean().to_numpy()
    rng = np.random.default_rng(seed)
    # Keep whole days together and bound the size of the bootstrap array.
    bootstrap = np.concatenate([
        rng.choice(gains, (min(500, draws - start), len(gains))).mean(axis=1)
        for start in range(0, draws, 500)
    ])
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    comparisons = []
    slices = [('overall', paired), *list(paired.groupby(paired['checkpoint'].dt.strftime('%H:%M'), sort=False))]
    slices.append(('zone_changes', paired[paired['target_zone'] != paired['current_zone']]))
    for name, rows in slices:
        comparisons.append({
            'slice': name, 'predictions': len(rows),
            'guram_accuracy': rows['correct_guram'].mean(), 'improved_accuracy': rows['correct_improved'].mean(),
            'guram_loss': rows['loss_guram'].mean(), 'improved_loss': rows['loss_improved'].mean(),
        })
    stats = {'accuracy_gain': float(gains.mean()), 'ci_low': float(low), 'ci_high': float(high), 'win': bool(low > 0)}
    return paired, pd.DataFrame(comparisons), stats


def evaluate_benchmark(model, store, settings, output_dir):
    improved, _, _ = evaluate_pipeline(model, store, settings.batch_size, cached=True)
    baseline = evaluate_baseline(store, settings.batch_size, settings.device)
    paired, table, stats = compare_predictions(improved, baseline, seed=settings.seed)
    stats.update({
        'median_graph_nodes': float(improved['nodes'].median()),
        'refreshed_node_layers': int(improved['refreshed_node_layers'].sum()),
        'full_node_layers': int(improved['nodes'].sum() * 3),
        'gnn_update_ms_p50': float(improved['update_ms'].median()),
        'gnn_update_ms_p95': float(improved['update_ms'].quantile(0.95)),
    })
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paired.to_csv(output_dir / 'paired_predictions.csv', index=False)
    table.to_csv(output_dir / 'comparison.csv', index=False)
    (output_dir / 'accuracy_gain.json').write_text(json.dumps(stats, indent=2) + '\n')
    return table, stats
