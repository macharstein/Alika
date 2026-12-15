"""Score the three final forecasts and update the repository comparison."""

import argparse
from contextlib import closing
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from tools.forecast_data import (
    ENTRY_EVENTS, ROOT, TEST_PATH, TRAIN_PATH, VAL_PATH, ZONES, atomic_output, read_only,
)
from tools.verify_release import verify_release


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
BOOTSTRAP = dict(unit='day', samples=5000, seed=7, confidence=0.95)
RULE_LABELS = {'global': 'Overall majority', 'time_only': 'Majority by interval',
               'persistence': 'Persistence'}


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
    if not np.isfinite(paired['loss']).all() or paired.loss.lt(0).any():
        raise ValueError('Predictions contain invalid log loss')
    return paired


def bootstrap_accuracy(rows, selections):
    """Resample the same ordered days for every model, rule and accuracy slice."""
    days = pd.Index(sorted(rows.day_id.unique()))
    totals, successes = [], []
    for selected in selections.values():
        grouped = rows.loc[selected].groupby('day_id')['correct'].agg(['size', 'sum'])
        grouped = grouped.reindex(days, fill_value=0)
        totals.append(grouped['size'].to_numpy())
        successes.append(grouped['sum'].to_numpy())
    totals, successes = np.column_stack(totals), np.column_stack(successes)
    if not len(days) or np.any(totals.sum(axis=0) == 0):
        raise ValueError('Each accuracy slice must contain forecasts')

    sampler = np.random.default_rng(BOOTSTRAP['seed'])
    estimates = []
    for first in range(0, BOOTSTRAP['samples'], 128):
        size = min(128, BOOTSTRAP['samples'] - first)
        sampled_days = sampler.integers(len(days), size=(size, len(days)))
        denominators = totals[sampled_days].sum(axis=1)
        numerators = successes[sampled_days].sum(axis=1)
        estimates.append(np.divide(numerators, denominators,
                                   out=np.full(denominators.shape, np.nan),
                                   where=denominators > 0))
    values = np.concatenate(estimates)
    results = {}
    for index, name in enumerate(selections):
        finite = values[np.isfinite(values[:, index]), index]
        tail = (1 - BOOTSTRAP['confidence']) / 2
        interval = np.quantile(finite, [tail, 1 - tail])
        correct, forecasts = int(successes[:, index].sum()), int(totals[:, index].sum())
        results[name] = dict(forecasts=forecasts, correct=correct, accuracy=correct / forecasts,
                             accuracy_ci=interval.tolist(),
                             accuracy_bootstrap_sd=float(finite.std(ddof=1)),
                             bootstrap_samples=len(finite))
    return results


def accuracy_summaries(rows, *, model):
    changed = rows.target_zone.ne(rows.current_zone)
    selections = {'overall': rows.day_id.notna(), **{
        start: rows.checkpoint.eq(start) for start in INTERVALS}}
    if model:
        selections.update(changes=changed, stays=~changed)
    results = bootstrap_accuracy(rows, selections)
    if model:
        for key, selected in selections.items():
            results[key]['log_loss'] = float(rows.loc[selected, 'loss'].mean())
    intervals = {start: results.pop(start) for start in INTERVALS}
    return dict(results, intervals=intervals)


def write_json(path, value):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def evaluate(name, device):
    entry = dict(checkpoint_identity(name), accuracy_uncertainty=BOOTSTRAP)
    for split, path in SPLITS.items():
        rows = match_results(score(name, split, device), path)
        with atomic_output(OUTPUTS / f'{name}_{split}.csv') as temporary:
            rows.to_csv(temporary, index=False)
        entry[split] = accuracy_summaries(rows, model=True)
        overall = entry[split]['overall']
        print(f"{MODELS[name][0]} {split} | {overall['forecasts']} forecasts | "
              f"log loss {overall['log_loss']:.4f} | accuracy {overall['accuracy']:.2%}",
              flush=True)
    if entry['sha256'] != checkpoint_identity(name)['sha256']:
        raise ValueError('Checkpoint changed during scoring. Run the evaluation again.')
    write_json(OUTPUTS / f'{name}.json', entry)


def reference_scores():
    """Choose majority zones on training labels and freeze them for both splits."""
    def counts(rows):
        return pd.crosstab(rows.checkpoint, rows.target_zone).reindex(
            index=INTERVALS, columns=ZONES, fill_value=0)

    training = counts(expected_rows(TRAIN_PATH))
    majority = training.sum().idxmax()
    by_time = training.idxmax(axis=1)
    rules = {'global': {'predicted_zone': majority},
             'time_only': {'predicted_zones': by_time.to_dict()}, 'persistence': {}}
    distributions = {}
    for split, path in SPLITS.items():
        rows = expected_rows(path)
        distributions[split] = counts(rows).to_dict(orient='index')
        predictions = {'global': majority, 'time_only': rows.checkpoint.map(by_time),
                       'persistence': rows.current_zone}
        for name, prediction in predictions.items():
            rules[name][split] = accuracy_summaries(
                rows.assign(correct=rows.target_zone.eq(prediction)), model=False)
    return dict(baselines=rules, zone_counts=distributions)


def collect():
    """Publish scores only when they correspond to the current checkpoint."""
    metrics_path = DOCS / 'forecast_metrics.json'
    previous = json.loads(metrics_path.read_text())['models'] if metrics_path.exists() else {}
    entries = {}
    for name in MODELS:
        identity = checkpoint_identity(name)
        fresh = OUTPUTS / f'{name}.json'
        entry = json.loads(fresh.read_text()) if fresh.exists() else {}
        if (entry.get('sha256') != identity['sha256']
                or entry.get('accuracy_uncertainty') != BOOTSTRAP):
            entry = previous.get(name, {})
        if (entry.get('sha256') != identity['sha256']
                or entry.get('accuracy_uncertainty') != BOOTSTRAP):
            raise ValueError(f'Run --evaluate {name} to score the current checkpoint with intervals')
        for split, days in [('val', 1095), ('test', 730)]:
            results = entry[split]
            intervals = results['intervals']
            if (results['overall']['forecasts'] != days * len(INTERVALS)
                    or set(intervals) != set(INTERVALS)
                    or any(row['forecasts'] != days for row in intervals.values())
                    or sum(row['correct'] for row in intervals.values()) != results['overall']['correct']):
                raise ValueError(f'Incomplete or inconsistent results for {name} on {split}')
        entries[name] = {**entry, **identity}
    write_json(metrics_path, {'dataset': 'data_2 v6.1', 'accuracy_uncertainty': BOOTSTRAP,
                              'models': entries, **reference_scores()})
    return entries


def accuracy_label(score):
    low, high = score['accuracy_ci']
    return f"{score['accuracy']:.2%} [{low:.2%}, {high:.2%}]"


def update_report(entries):
    lines = ['| Model | Validation log loss | Validation accuracy | Test log loss | Test accuracy |',
             '| --- | ---: | ---: | ---: | ---: |']
    for name, (label, _) in MODELS.items():
        values = []
        for split in SPLITS:
            overall = entries.get(name, {}).get(split, {}).get('overall')
            if overall:
                values.extend((f"{overall['log_loss']:.4f}", accuracy_label(overall)))
            else:
                values.extend(('Pending', 'Pending'))
        lines.append('| ' + ' | '.join([label, *values]) + ' |')
    metrics = json.loads((DOCS / 'forecast_metrics.json').read_text())
    lines.extend(['', '### Reference strategies', '',
                  '| Rule | Validation accuracy | Test accuracy |',
                  '| --- | ---: | ---: |'])
    for name, title in RULE_LABELS.items():
        rule = metrics['baselines'][name]
        lines.append(f"| {title} | {accuracy_label(rule['val']['overall'])} | "
                     f"{accuracy_label(rule['test']['overall'])} |")
    path = DOCS / 'MODEL_REPORT.md'
    report = path.read_text()

    def replace_table(report, start, end, rows):
        before, remainder = report.split(start, 1)
        _, after = remainder.split(end, 1)
        return before + start + '\n' + '\n'.join(rows) + '\n' + end + after

    report = replace_table(report, START_MARKER, END_MARKER, lines)
    groups = ['| Model | Same zone · 2,202 test forecasts | Changed zone · 2,908 test forecasts |',
              '| --- | ---: | ---: |']
    for name, label in [('catboost', 'CatBoost'), ('gru', 'GRU'), ('simplecnn', 'SimpleCNN')]:
        scores = entries[name]['test']
        cells = [f"{scores[group]['correct']:,} correct · {accuracy_label(scores[group])}"
                 for group in ('stays', 'changes')]
        groups.append('| ' + ' | '.join([label, *cells]) + ' |')
    report = replace_table(report, '<!-- groups:start -->', '<!-- groups:end -->', groups)
    for split in SPLITS:
        table = ['| Forecast interval | Most frequent training zone | Overall majority | By interval | Persistence | CatBoost | GRU | SimpleCNN |',
                 '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        names = (*RULE_LABELS, 'catboost', 'gru', 'simplecnn')
        scores = {**metrics['baselines'], **entries}
        for start, target in zip(INTERVALS, TARGET_CLOCKS):
            values = [scores[name][split]['intervals'][start] for name in names]
            best = max(value['accuracy'] for value in values)
            cells = [f'**{accuracy_label(value)}**' if value['accuracy'] == best
                     else accuracy_label(value) for value in values]
            zone = metrics['baselines']['time_only']['predicted_zones'][start]
            table.append('| ' + ' | '.join([f'{start} → {target}', zone, *cells]) + ' |')
        report = replace_table(report, f'<!-- {split}:start -->', f'<!-- {split}:end -->', table)
    with atomic_output(path) as temporary:
        temporary.write_text(report)


def render(entries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    metrics = json.loads((DOCS / 'forecast_metrics.json').read_text())
    models = {'catboost': ('CatBoost', '#087967'), 'gru': ('GRU', '#2464a1'),
              'simplecnn': ('SimpleCNN', '#7954a6')}
    rules = {'global': ('Overall majority', '#aa5520'),
             'time_only': ('Majority by interval', '#283747'),
             'persistence': ('Persistence', '#ba365e')}
    scores = {**entries, **metrics['baselines']}
    styles = {name: style for name, style in {**models, **rules}.items() if name in scores}
    plt.rcParams.update({'font.size': 11, 'text.color': '#203449',
                         'xtick.color': '#344b60', 'ytick.color': '#344b60'})

    def save(fig, filename):
        with atomic_output(DOCS / filename) as temporary:
            fig.savefig(temporary, dpi=170, facecolor='white')
        plt.close(fig)

    def format_axis(axis, title):
        axis.set_title(title, loc='left', fontsize=15, fontweight='bold', pad=16)
        axis.set_axisbelow(True)
        axis.grid(axis='y', color='#dce4ec')
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=7)

    def error_bars(summaries):
        values = np.array([summary['accuracy'] for summary in summaries])
        low, high = np.array([summary['accuracy_ci'] for summary in summaries]).T
        return np.maximum(0, np.array([values - low, high - values]))

    caps = dict(ecolor='#203449', capsize=3, elinewidth=1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained',
                             gridspec_kw={'width_ratios': [1.8, 1]})
    for axis, key, title in zip(axes, ('accuracy', 'log_loss'),
                                 ('Top-1 accuracy · higher is better', 'Log loss · lower is better')):
        names = [name for name in styles if key == 'accuracy' or name in models]
        x = np.arange(len(names))
        for split, offset, color in [('val', -.19, '#8eb8d8'), ('test', .19, '#194d75')]:
            summaries = [scores[name][split]['overall'] for name in names]
            values = [row[key] for row in summaries]
            bars = axis.bar(x + offset, values, .36, color=color,
                            yerr=error_bars(summaries) if key == 'accuracy' else None,
                            error_kw=caps,
                            label='Validation' if split == 'val' else 'Test')
            labels = [f'{v:.1%}' if key == 'accuracy' else f'{v:.3f}' for v in values]
            axis.bar_label(bars, labels=labels, fontsize=9, padding=4)
        short = {'global': 'Overall\nmajority', 'time_only': 'Majority\nby interval'}
        axis.set_xticks(x, [short.get(name, styles[name][0]) for name in names])
        if key == 'accuracy':
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.set_ylim(0, .85)
            axis.legend(ncol=2, frameon=False, loc='upper left')
        else:
            axis.margins(y=.16)
        format_axis(axis, title)
    save(fig, 'forecast_comparison.png')

    for split, label in [('val', 'Validation'), ('test', 'Test')]:
        fig, axis = plt.subplots(figsize=(14, 5.6), layout='constrained')
        x = np.arange(len(INTERVALS))
        for index, (name, (title, color)) in enumerate(styles.items()):
            intervals = scores[name][split]['intervals']
            values = [intervals[start]['accuracy'] for start in INTERVALS]
            if name in models:
                bars = axis.bar(x + (index - 1) * .23, values, .215, color=color, label=title,
                                yerr=error_bars([intervals[start] for start in INTERVALS]),
                                error_kw=caps)
                axis.bar_label(bars, labels=[f'{v:.1%}' for v in values], padding=4, fontsize=9,
                               bbox=dict(facecolor='white', edgecolor='none', pad=.5), zorder=5)
            else:
                marker, line = {'global': ('s', ':'), 'time_only': ('o', '--'),
                                'persistence': ('D', '-.')}[name]
                axis.plot(x, values, marker=marker, linestyle=line, color=color, label=title,
                          linewidth=1.8, markersize=6, markeredgecolor='white', drawstyle='steps-mid')
        axis.set_xticks(x, [f'{a} → {b}' for a, b in zip(INTERVALS, TARGET_CLOCKS)])
        axis.set_ylim(0, 1)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.legend(ncol=6, loc='lower left', bbox_to_anchor=(0, 1), frameon=False)
        format_axis(axis, '')
        fig.suptitle(f'{label} accuracy by forecast interval', x=.015, ha='left',
                     fontsize=18, fontweight='bold')
        save(fig, f'forecast_accuracy_{split}.png')

    counts = pd.DataFrame.from_dict(metrics['zone_counts']['val'], orient='index')
    counts = counts.reindex(index=INTERVALS, columns=ZONES)
    shares = counts.div(counts.sum(axis=1), axis=0).to_numpy().T
    fig, axis = plt.subplots(figsize=(10, 5), layout='constrained')
    axis.imshow(shares, cmap='Blues', vmin=0, aspect='auto')
    for (row, column), share in np.ndenumerate(shares):
        axis.text(column, row, f'{share:.1%}' if share else '–', ha='center', va='center',
                  color='white' if share > .55 * shares.max() else '#203449')
    axis.set_xticks(range(len(TARGET_CLOCKS)), TARGET_CLOCKS)
    axis.set_yticks(range(len(ZONES)), ZONES)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=7)
    axis.set_title('Validation targets by report time', loc='left', pad=16,
                   fontsize=16, fontweight='bold')
    save(fig, 'forecast_zone_distribution.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate', choices=MODELS, action='append',
                        help='Score the named checkpoint on validation and test')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--collect', action='store_true',
                        help='Update the report and figure from available scores')
    args = parser.parse_args()
    verify_release()
    names = list(dict.fromkeys(args.evaluate or []))
    if 'catboost' in names and len(names) > 1:
        # Isolate the native OpenMP runtimes loaded by CatBoost and PyTorch.
        subprocess.run([sys.executable, '-m', 'tools.compare_forecasts', '--evaluate', 'catboost'],
                       cwd=ROOT, check=True)
        names.remove('catboost')
    for name in names:
        evaluate(name, args.device)
    if args.collect or not args.evaluate:
        entries = collect()
        update_report(entries)
        render(entries)


if __name__ == '__main__':
    main()
