"""Score frozen forecast models and data baselines, then render the validation charts."""

import argparse
from contextlib import closing
import hashlib
import json

import pandas as pd

from lionsim.sqlite_common import read_only, write_json
from archive.tools.forecast_data import DATA_ROOT, ROOT, ZONES, open_split, verify_release


DOCS = ROOT / 'archive/docs/models'
OUTPUTS = ROOT / 'outputs/model_comparison'
CHECKPOINTS = {
    'guram': ('Dual LSTM (current checkpoint)', 'archive/Guram_baseline/checkpoints/baseline.pt'),
    'simplecnn': ('CNN–MLP', 'SimpleCNN/checkpoints/cnn.pt'),
    'catboost': ('CatBoost', 'archive/Shallow_baseline/checkpoints/catboost.cbm'),
    'gru': ('Improved two-stage GRU', 'archive/Guram_improved/checkpoints/gru.pt'),
    'tabular_gru': ('Tabular GRU', 'archive/CatBoost_GRU/checkpoints/tabular_gru.pt'),
    # The current baseline.pt is newer than the one the original chart scored.
    'guram_original': ('Dual LSTM', 'outputs/model_comparison/guram_original.pt'),
}
INTERVALS = tuple(zip(
    ('08:00', '11:00', '14:00', '17:00', '20:00', '23:00', '02:00'),
    ('11:00', '14:00', '17:00', '20:00', '23:00', '02:00', '05:00'),
))


def clock(values):
    """Normalize absolute timestamps and clock strings to the same HH:MM keys."""
    return values.astype(str).str.extract(r'(\d\d:\d\d)')[0]


def expected_rows(database):
    """Independently derive the two confirmed zones used for evaluation."""
    with closing(read_only(database)) as conn:
        return pd.read_sql_query("""
            SELECT a.day_index AS day_id, substr(a.time_of_day,1,5) AS checkpoint,
                   substr(b.time_of_day,1,5) AS target_time,
                   coalesce((
                       SELECT l.zone FROM logs l WHERE l.day_index=a.day_index
                       AND substr(l.event_name,1,6)='ENTER_' AND l.zone IS NOT NULL
                       AND (l.date,l.time_of_day) <= (a.date,a.time_of_day)
                       ORDER BY l.date DESC,l.time_of_day DESC,l.id DESC LIMIT 1
                   ),'Den') AS current_zone,
                   coalesce((
                       SELECT l.zone FROM logs l WHERE l.day_index=b.day_index
                       AND substr(l.event_name,1,6)='ENTER_' AND l.zone IS NOT NULL
                       AND (l.date,l.time_of_day) <= (b.date,b.time_of_day)
                       ORDER BY l.date DESC,l.time_of_day DESC,l.id DESC LIMIT 1
                   ),'Den') AS target_zone
            FROM images a JOIN images b ON a.day_index=b.day_index AND a.report_index+1=b.report_index
        """, conn)


def score(model_name, split, path, device):
    checkpoint = ROOT / CHECKPOINTS[model_name][1]
    if model_name == 'catboost':
        from archive.Shallow_baseline import helpers as shallow
        _, fixes = open_split(DATA_ROOT, split)
        return shallow.evaluate_pipeline(shallow.load_checkpoint(checkpoint), path, fixes)[0]

    import torch

    torch.set_num_threads(3)
    if model_name == 'tabular_gru':
        from archive.CatBoost_GRU import helpers as tabular
        _, fixes = open_split(DATA_ROOT, split)
        return tabular.evaluate_pipeline(tabular.load_checkpoint(checkpoint, device), path, fixes)[0]
    if model_name == 'gru':
        from archive.Guram_improved import helpers as gru
        _, fixes = open_split(DATA_ROOT, split)
        return gru.evaluate_pipeline(gru.load_checkpoint(checkpoint, device), gru.DayStore(path, fixes))[0]
    if model_name == 'simplecnn':
        from SimpleCNN import helpers as cnn
        model, _, settings, _ = cnn.load_checkpoint(checkpoint, device=device)
        return cnn.evaluate_pipeline(model, settings, path, batch_size=32)[0]

    from archive.Guram_baseline import helpers as guram
    model, _, categories, settings, zones, _ = guram.load_checkpoint(checkpoint, device=device)
    # The notebook's reporting wrapper calls IPython display. These are the same
    # batches and scoring path, using a terminal-friendly progress message.
    days = guram.get_day_ids(path)
    batches = []
    for start in range(0, len(days), 32):
        reports, logs = guram.get_ai_tables(days[start:start + 32], path)
        batches.append(guram.run_ai_batch(model.eval(), reports, logs, categories, settings, zones))
        if (start + 32) % 256 == 0:
            print(model_name, split, start + 32, 'days', flush=True)
    return pd.concat(batches, ignore_index=True)


def evaluate(model_name, split, device):
    import numpy as np

    path = verify_release(DATA_ROOT, split)
    measurements = score(model_name, split, path, device)
    measurements['checkpoint'] = clock(measurements['checkpoint'])
    measurements['target_time'] = clock(measurements['target_time'])
    targets = expected_rows(path)
    keys = ['day_id', 'checkpoint', 'target_time', 'target_zone']
    if 'current_zone' in measurements:
        keys.append('current_zone')
    paired = measurements.merge(targets, on=keys, validate='one_to_one')
    if len(paired) != len(targets) or len(paired) != len(measurements):
        raise ValueError(f'{model_name} did not predict the shared {split} targets')
    if not paired['correct'].eq(paired['predicted_zone'].eq(paired['target_zone'])).all():
        raise ValueError(f'{model_name} contains incorrect scoring flags')
    if not np.isfinite(paired['loss']).all():
        raise ValueError(f'{model_name} contains non-finite log loss')
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    paired.to_csv(OUTPUTS / f'{model_name}_{split}.csv', index=False)
    print(f'{model_name} {split}  {len(paired)} forecasts, {paired.correct.mean():.2%}, loss {paired.loss.mean():.4f}',
          flush=True)


def summarize(rows):
    return {'forecasts': len(rows), 'correct': int(rows['correct'].sum()),
            'accuracy': float(rows['correct'].mean()), 'log_loss': float(rows['loss'].mean())}


def build_data_baselines():
    """Measure the label distribution and score two rules using past information."""
    starts = [start for start, _ in INTERVALS]

    def zone_counts(rows):
        return pd.crosstab(rows['checkpoint'], rows['target_zone']).reindex(
            index=starts, columns=ZONES, fill_value=0,
        )

    def accuracy(correct):
        return {'forecasts': len(correct), 'correct': int(correct.sum()),
                'accuracy': float(correct.mean())}

    training = expected_rows(verify_release(DATA_ROOT, 'train'))
    zone_by_interval = zone_counts(training).idxmax(axis=1)
    baselines = {'time_only': {'predicted_zones': zone_by_interval.to_dict()}, 'persistence': {}}
    for split in ('val', 'test'):
        rows = expected_rows(verify_release(DATA_ROOT, split))
        predictions = {
            'time_only': rows['checkpoint'].map(zone_by_interval),
            'persistence': rows['current_zone'],
        }
        for name, predicted_zone in predictions.items():
            correct = predicted_zone.eq(rows['target_zone'])
            baselines[name][split] = {
                'overall': accuracy(correct),
                'intervals': {start: accuracy(correct[rows['checkpoint'] == start]) for start in starts},
            }
        if split == 'val':
            validation_zone_counts = zone_counts(rows).to_dict(orient='index')
    return {'baselines': baselines, 'validation_zone_counts': validation_zone_counts}


def build_metrics():
    models = {}
    for name, (label, checkpoint) in CHECKPOINTS.items():
        entry = {'label': label, 'checkpoint': checkpoint,
                 'sha256': hashlib.sha256((ROOT / checkpoint).read_bytes()).hexdigest()}
        for split in ('val', 'test'):
            frame = pd.read_csv(OUTPUTS / f'{name}_{split}.csv')
            changed = frame['target_zone'] != frame['current_zone']
            entry[split] = {
                'overall': summarize(frame), 'changes': summarize(frame[changed]),
                'stays': summarize(frame[~changed]),
                'intervals': {start: summarize(frame[frame['checkpoint'] == start]) for start, _ in INTERVALS},
            }
        models[name] = entry
    DOCS.mkdir(parents=True, exist_ok=True)
    write_json(DOCS / 'forecast_metrics.json', {
        'dataset': 'data_2 v6.1', 'models': models, **build_data_baselines(),
    })


def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.patheffects as effects
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator, PercentFormatter
    import numpy as np

    metrics = json.loads((DOCS / 'forecast_metrics.json').read_text())
    models = metrics['models']
    styles = {
        'guram_original': '#cc8640',
        'simplecnn': '#775aa5',
        'gru': '#266391',
        'catboost': '#238579',
    }
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.labelcolor': '#263547', 'xtick.color': '#263547',
                         'ytick.color': '#475975', 'text.color': '#1c2a3d'})
    fig, ax = plt.subplots(figsize=(14, 5.25), layout='constrained')
    x = np.arange(len(INTERVALS))
    handles = []
    offsets = .22 * (np.arange(len(styles)) - (len(styles) - 1) / 2)
    for offset, (name, color) in zip(offsets, styles.items()):
        values = [models[name]['val']['intervals'][start]['accuracy'] * 100 for start, _ in INTERVALS]
        bars = ax.bar(x + offset, values, .20, color=color, label=models[name]['label'], zorder=3)
        handles.append(bars)
        ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=8, zorder=5,
                     path_effects=[effects.withStroke(linewidth=2.2, foreground='white')])
    for name, label, color, linestyle, marker in (
        ('time_only', 'Time-only majority', '#263547', '--', 'o'),
        ('persistence', 'Persistence', '#ab3656', '-.', 'D'),
    ):
        intervals = metrics['baselines'][name]['val']['intervals']
        values = [intervals[start]['accuracy'] * 100 for start, _ in INTERVALS]
        line, = ax.plot(x, values, label=label, color=color, linestyle=linestyle, marker=marker,
                        markersize=4, linewidth=1.6, drawstyle='steps-mid', zorder=3.5,
                        path_effects=[effects.withStroke(linewidth=3, foreground='white')])
        handles.append(line)
    ax.set_xticks(x, [f'{start} → {end}' for start, end in INTERVALS])
    ax.set_xlabel('Forecast interval', labelpad=10)
    ax.set_ylabel('Top-1 validation accuracy')
    ax.set_ylim(0, 103)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(axis='y', color='#dce4ec', linewidth=.75)
    ax.tick_params(axis='both', length=0, pad=6)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.spines['bottom'].set_color('#c6d1de')
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0, 1.08), ncol=len(handles),
              fontsize=10, frameon=False, borderaxespad=0)
    fig.suptitle('Validation accuracy by forecast interval', x=.025, ha='left', fontsize=18, fontweight='bold')
    fig.savefig(DOCS / 'forecast_accuracy_comparison.png', dpi=180, facecolor='white')
    plt.close(fig)

    counts = pd.DataFrame.from_dict(metrics['validation_zone_counts'], orient='index')
    counts = counts.reindex(index=[start for start, _ in INTERVALS], columns=ZONES)
    shares = counts.div(counts.sum(axis=1), axis=0).to_numpy().T
    fig, ax = plt.subplots(figsize=(9, 5.25), layout='constrained')
    color_max = np.ceil(shares.max() * 10) / 10
    heatmap = ax.imshow(shares, cmap='Blues', vmin=0, vmax=color_max, aspect='auto')
    for (row, column), share in np.ndenumerate(shares):
        color = 'white' if share >= .36 else '#263547'
        ax.text(column, row, f'{share:.1%}' if share else '–', ha='center', va='center', color=color)
    ax.set_xticks(np.arange(len(INTERVALS)), [end for _, end in INTERVALS])
    ax.set_yticks(np.arange(len(ZONES)), ZONES)
    ax.set_xlabel('Target report time', labelpad=10)
    ax.tick_params(axis='both', length=0, pad=6)
    ax.spines[:].set_visible(False)
    scale = fig.colorbar(heatmap, ax=ax, shrink=.94, format=PercentFormatter(1, decimals=0))
    scale.set_label('Share of validation targets')
    scale.outline.set_visible(False)
    fig.suptitle('Confirmed zone distribution by target report', x=.025, ha='left', fontsize=18, fontweight='bold')
    fig.savefig(DOCS / 'forecast_zone_distribution.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate', choices=CHECKPOINTS, action='append',
                        help='Score the named checkpoint on validation and test')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--collect', action='store_true', help='Refresh the report data from scored predictions')
    parser.add_argument('--refresh-baselines', action='store_true',
                        help='Refresh the two data baselines and the target distribution from SQLite')
    args = parser.parse_args()
    for model_name in args.evaluate or []:
        for split in ('val', 'test'):
            evaluate(model_name, split, args.device)
    if args.collect:
        build_metrics()
    elif args.refresh_baselines:
        path = DOCS / 'forecast_metrics.json'
        metrics = json.loads(path.read_text())
        metrics.update(build_data_baselines())
        write_json(path, metrics)
    if args.collect or args.refresh_baselines or not args.evaluate:
        render()


if __name__ == '__main__':
    main()
