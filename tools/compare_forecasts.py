"""Score the three final forecasts and update the repository comparison."""

import argparse
from contextlib import closing
import hashlib
import json

import numpy as np
import pandas as pd

from tools.forecast_data import (
    ENTRY_EVENTS, ROOT, TEST_PATH, VAL_PATH, ZONES, atomic_output, read_only,
)


DOCS = ROOT / 'docs/models'
OUTPUTS = ROOT / 'outputs/final_model_comparison'
MODELS = {
    'simplecnn': ('SimpleCNN', 'SimpleCNN/checkpoints/cnn.pt'),
    'catboost': ('Shallow_baseline', 'Shallow_baseline/checkpoints/catboost_raw.cbm'),
    'gru': ('GRU_model', 'GRU_model/checkpoints/gru.pt'),
}
SPLITS = {'val': VAL_PATH, 'test': TEST_PATH}
INTERVALS = ('08:00', '11:00', '14:00', '17:00', '20:00', '23:00', '02:00')
TARGET_CLOCKS = ('11:00', '14:00', '17:00', '20:00', '23:00', '02:00', '05:00')
START_MARKER = '<!-- comparison:start -->'
END_MARKER = '<!-- comparison:end -->'


def checkpoint_identity(name):
    label, relative_path = MODELS[name]
    return dict(label=label, checkpoint=relative_path,
                sha256=hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest())


def expected_rows(database):
    """Independently derive issue and target zones from the two report times."""
    event_slots = ','.join('?' for _ in ENTRY_EVENTS)
    zone_slots = ','.join('?' for _ in ZONES)
    zone_at = '''
        SELECT l.zone FROM logs l WHERE l.day_index=a.day_index
        AND l.event_name IN ({events}) AND l.zone IN ({zones})
        AND (l.date,l.time_of_day) <= ({report}.date,{report}.time_of_day)
        ORDER BY l.date DESC,l.time_of_day DESC,l.id DESC LIMIT 1
    '''
    current_zone, target_zone = [
        zone_at.format(events=event_slots, zones=zone_slots, report=report)
        for report in ('a', 'b')
    ]
    with closing(read_only(database)) as conn:
        return pd.read_sql_query(f"""
            SELECT a.day_index AS day_id, substr(a.time_of_day,1,5) AS checkpoint,
                   substr(b.time_of_day,1,5) AS target_time,
                   coalesce(({current_zone}), 'Den') AS current_zone,
                   coalesce(({target_zone}), 'Den') AS target_zone
            FROM images a JOIN images b ON a.day_index=b.day_index AND a.report_index+1=b.report_index
            ORDER BY a.day_index, a.report_index
        """, conn, params=(ENTRY_EVENTS + ZONES) * 2)


def score(name, split, device):
    checkpoint = ROOT / MODELS[name][1]
    path = SPLITS[split]
    if name == 'catboost':
        from Shallow_baseline import helpers as shallow
        return shallow.evaluate_pipeline(shallow.load_checkpoint(checkpoint), path)[0]

    import torch

    torch.set_num_threads(3)
    if name == 'gru':
        from GRU_model import helpers as gru
        return gru.evaluate_pipeline(gru.load_checkpoint(checkpoint, device), path)[0]

    from SimpleCNN import helpers as cnn
    model, _, settings, _ = cnn.load_checkpoint(checkpoint, device=device)
    return cnn.evaluate_pipeline(model, settings, path, batch_size=32)[0]


def match_results(measurements, database):
    """Require one prediction for every shared target and a finite log loss."""
    measurements = measurements.copy()
    for field in ('checkpoint', 'target_time'):
        measurements[field] = measurements[field].astype(str).str.extract(r'(\d\d:\d\d)')[0]
    targets = expected_rows(database)
    paired = measurements.merge(targets, on=list(targets.columns), validate='one_to_one')
    if targets.empty or len(paired) != len(targets) or len(paired) != len(measurements):
        raise ValueError(f'Predictions do not match every shared target in {database}')
    if not paired['predicted_zone'].isin(ZONES).all():
        raise ValueError('Predictions include an unknown zone')
    if not paired['correct'].eq(paired['predicted_zone'].eq(paired['target_zone'])).all():
        raise ValueError('Predictions contain incorrect scoring flags')
    if not np.isfinite(paired['loss']).all():
        raise ValueError('Predictions contain non-finite log loss')
    return paired


def summarize(rows):
    return dict(forecasts=len(rows), correct=int(rows['correct'].sum()),
                accuracy=float(rows['correct'].mean()), log_loss=float(rows['loss'].mean()))


def write_json(path, value):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def evaluate(name, device):
    entry = checkpoint_identity(name)
    for split, path in SPLITS.items():
        rows = match_results(score(name, split, device), path)
        with atomic_output(OUTPUTS / f'{name}_{split}.csv') as temporary:
            rows.to_csv(temporary, index=False)
        entry[split] = {
            'overall': summarize(rows),
            'intervals': {start: summarize(rows[rows['checkpoint'] == start]) for start in INTERVALS},
        }
        overall = entry[split]['overall']
        print(f"{MODELS[name][0]} {split} | {overall['forecasts']} forecasts | "
              f"log loss {overall['log_loss']:.4f} | accuracy {overall['accuracy']:.2%}",
              flush=True)
    if entry['sha256'] != checkpoint_identity(name)['sha256']:
        raise ValueError('Checkpoint changed during scoring. Run the evaluation again.')
    write_json(OUTPUTS / f'{name}.json', entry)


def collect():
    """Publish scores only when they correspond to the current checkpoint."""
    metrics_path = DOCS / 'forecast_metrics.json'
    previous = json.loads(metrics_path.read_text())['models'] if metrics_path.exists() else {}
    entries = {}
    for name in MODELS:
        if not (ROOT / MODELS[name][1]).is_file():
            continue
        identity = checkpoint_identity(name)
        fresh = OUTPUTS / f'{name}.json'
        entry = json.loads(fresh.read_text()) if fresh.exists() else previous.get(name, {})
        if entry.get('sha256') == identity['sha256']:
            entries[name] = {**entry, **identity}
    write_json(metrics_path, {'dataset': 'data_2 v6.1', 'models': entries})
    return entries


def update_report(entries):
    lines = ['| Model | Validation log loss | Validation accuracy | Test log loss | Test accuracy |',
             '| --- | ---: | ---: | ---: | ---: |']
    for name, (label, _) in MODELS.items():
        values = []
        for split in SPLITS:
            overall = entries.get(name, {}).get(split, {}).get('overall')
            if overall:
                values.extend((f"{overall['log_loss']:.4f}", f"{overall['accuracy']:.2%}"))
            else:
                values.extend(('Pending', 'Pending'))
        lines.append('| ' + ' | '.join([label, *values]) + ' |')
    path = DOCS / 'MODEL_REPORT.md'
    before, remainder = path.read_text().split(START_MARKER, 1)
    _, after = remainder.split(END_MARKER, 1)
    with atomic_output(path) as temporary:
        temporary.write_text(before + START_MARKER + '\n' + '\n'.join(lines) + '\n' + END_MARKER + after)


def render(entries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout='constrained')
    styles = {'simplecnn': '#775aa5', 'catboost': '#238579', 'gru': '#266391'}
    for name, entry in entries.items():
        intervals = entry['val']['intervals']
        for axis, key in zip(axes, ('log_loss', 'accuracy')):
            axis.plot(INTERVALS, [intervals[start][key] for start in INTERVALS],
                      color=styles[name], label=entry['label'], marker='o')
    axes[0].set_ylabel('Validation log loss')
    axes[1].set_ylabel('Validation accuracy')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_xticks(range(len(INTERVALS)),
                       [f'{start} → {end}' for start, end in zip(INTERVALS, TARGET_CLOCKS)])
    axes[1].set_xlabel('Forecast interval')
    for axis in axes:
        axis.grid(axis='y', alpha=.3)
    if entries:
        axes[0].legend()
    with atomic_output(DOCS / 'forecast_comparison.png') as temporary:
        figure.savefig(temporary, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate', choices=MODELS, action='append',
                        help='Score the named checkpoint on validation and test')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--collect', action='store_true',
                        help='Update the report and figure from available scores')
    args = parser.parse_args()
    for name in dict.fromkeys(args.evaluate or []):
        evaluate(name, args.device)
    if args.collect or not args.evaluate:
        entries = collect()
        update_report(entries)
        render(entries)


if __name__ == '__main__':
    main()
