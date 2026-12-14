"""Read the same report times, public logs, and replayed GPS for both forecasts."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
import hashlib
from itertools import groupby
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from lionsim import __version__
from lionsim.config import load_config
from lionsim.events import TOKENS, ZONE_TOKENS
from lionsim.reports import build_reports
from lionsim.simulator import simulate_day
from lionsim.sqlite_common import assert_schema, digest, read_only, write_json


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / 'data_2'
TRAIN_PATH = DATA_ROOT / 'train/lion_train.db'
VAL_PATH = DATA_ROOT / 'val/lion_val.db'
TEST_PATH = DATA_ROOT / 'test/lion_test.db'
GPS_CACHE = ROOT / 'outputs/guram_improved/gps'
GPS_COLUMNS = ('gps_x_km', 'gps_y_km')
MAP_SIZE_KM = (10.0, 10.0)
CHECKPOINTS_PER_DAY = 7
FIELDS = ('event_name', 'zone', 'weather')
ZONES = tuple(sorted(ZONE_TOKENS))
CATEGORIES = {
    'event_name': sorted((*TOKENS, 'NONE', 'UNKNOWN')),
    'zone': sorted((*ZONES, 'NONE', 'UNKNOWN')),
    'weather': sorted(('clear', 'hot', 'overcast', 'rain', 'NONE', 'UNKNOWN')),
}


def verify_release(root, split):
    """Check the archived release identity before using any of its rows."""
    root = Path(root)
    plan = json.loads((ROOT / 'data_2/split_plan.json').read_text())
    part = plan['splits'][split]
    path = root / part['database']
    sidecar = path.with_suffix('.meta.json')
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f'Place the original data_2 database and sidecar at {path} and {sidecar}.')
    expected = {
        'split': split, 'seed': part['seed'], 'days': part['days'],
        'start_date': part['start_date'], 'end_date': part['end_date'],
        'version': plan['package_version'], 'schema': plan['schema'],
        'config_hash': plan['config_hash'], 'image_size': plan['image_size'],
        'plan_hash': digest(plan),
    }
    actual = json.loads(sidecar.read_text())
    mismatch = [key for key, value in expected.items() if actual.get(key) != value]
    if mismatch:
        raise ValueError(f'{path} does not match the data_2 release fields {mismatch}')
    with closing(read_only(path)) as connection:
        assert_schema(connection)
        days = connection.execute(
            'SELECT day_index, count(*), count(DISTINCT report_index), min(report_index), max(report_index) '
            'FROM images GROUP BY day_index ORDER BY day_index'
        ).fetchall()
        if days != [(day, 8, 8, 1, 8) for day in range(1, part['days'] + 1)]:
            raise ValueError(f'{path} has incomplete report coverage')
        log_day_count, first_log_day, last_log_day = connection.execute(
            'SELECT count(DISTINCT day_index), min(day_index), max(day_index) FROM logs'
        ).fetchone()
        if (log_day_count, first_log_day, last_log_day) != (part['days'], 1, part['days']):
            raise ValueError(f'{path} has incomplete log coverage')
        wrong_dates = connection.execute(
            "SELECT 1 FROM images WHERE date != date(?, printf('+%d days', day_index - 1 + (report_index >= 7))) LIMIT 1",
            (part['start_date'],),
        ).fetchone()
        if wrong_dates:
            raise ValueError(f'{path} has report dates outside the planned days')
    return path


def get_day_ids(source_path):
    with closing(read_only(source_path)) as connection:
        return [row[0] for row in connection.execute('SELECT DISTINCT day_index FROM images ORDER BY day_index')]


def get_ai_tables(day_id, source_path, include_png=True):
    """Return a report table and a JSON-shaped event table, as in Guram's notebook."""
    blobs = ', CASE WHEN report_index <= 7 THEN image END AS png' if include_png else ''
    with closing(read_only(source_path)) as connection:
        reports = pd.read_sql_query(
            'SELECT id, day_index AS day_id, date, time_of_day, report_index' + blobs
            + ' FROM images WHERE day_index = ? ORDER BY report_index', connection, params=(day_id,),
        )
        logs = pd.read_sql_query(
            'SELECT id, day_index AS day_id, date, time_of_day, event_name, zone, weather '
            'FROM logs WHERE day_index = ? ORDER BY date, time_of_day, id', connection, params=(day_id,),
        )
    for table in (reports, logs):
        table['time'] = pd.to_datetime(table['date'] + ' ' + table['time_of_day'])
    expected = []
    if not reports.empty:
        start = reports['time'].iloc[0].normalize() + pd.Timedelta(hours=8)
        expected = list(pd.date_range(start, periods=8, freq='3h'))
    if list(reports['report_index']) != list(range(1, 9)) or list(reports['time']) != expected:
        raise ValueError(f'Day {day_id} must have one report at each checkpoint from 08:00 to 05:00')
    logs['logs'] = logs[list(FIELDS)].to_dict('records')
    return reports, logs[['id', 'day_id', 'time', 'logs']]


def get_ai_input(reports, logs, checkpoint):
    """Reveal only the PNG and JSON history available at this checkpoint."""
    if checkpoint not in set(reports['time']):
        raise ValueError(f'{checkpoint} is not a report time')
    return reports[reports['time'] <= checkpoint], logs[logs['time'] <= checkpoint]


def ordered_logs(logs):
    # The SQLite reader includes ids to preserve event order within the same second.
    columns = ['time', 'id'] if 'id' in logs else ['time']
    return logs.sort_values(columns, kind='stable')


def is_zone_entry(event):
    return event['event_name'].startswith('ENTER_') and pd.notna(event['zone'])


def get_target_zone(logs, target_time):
    zone = 'Den'
    for row in ordered_logs(logs).itertuples(index=False):
        if row.time > target_time:
            break
        if is_zone_entry(row.logs):
            zone = row.logs['zone']
    return zone


@lru_cache(maxsize=1)
def replay_config():
    return load_config()


def replay_day(job):
    day_id, seed, start_date = job
    config = replay_config()
    day = simulate_day(config, day_index=day_id, seed=seed, start_date=start_date,
                       seed_sequence=np.random.SeedSequence(seed, spawn_key=(day_id - 1,)))
    reports = build_reports(day, config)
    fixes = []
    for report in reports:
        fix = day.gps.iloc[report['path_up_to_index']]
        fixes.append([report['report_time'], float(fix['x_km']), float(fix['y_km'])])
    events = [(event['t'], event['token'], event.get('zone'), day.weather) for event in day.events]
    return day_id, fixes, events


def observed_fixes(path, split, cache_root, *, workers=8):
    """Match replayed public events and report times before accepting GPS rows."""
    plan = json.loads((ROOT / 'data_2/split_plan.json').read_text())
    part = plan['splits'][split]
    config = replay_config()
    if __version__ != plan['package_version'] or digest(config.to_dict()) != plan['config_hash']:
        raise ValueError('The simulator and config must match the v6.1 GPS replay plan')
    if (config['map']['width_km'], config['map']['height_km']) != MAP_SIZE_KM:
        raise ValueError('Observed GPS normalization expects the v6.1 map dimensions')

    stat = path.stat()
    source = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT / 'lionsim').glob('*.py')}
    key = digest({'format': 1, 'plan': plan, 'source': source, 'numpy': np.__version__, 'split': split,
                  'database': [str(path.resolve()), stat.st_size, stat.st_mtime_ns]})
    cache_path = Path(cache_root) / f'{split}-{key}.json'
    if cache_path.is_file():
        return json.loads(cache_path.read_text()), key

    with closing(read_only(path)) as connection:
        date_rows = connection.execute(
            "SELECT day_index, date || 'T' || time_of_day FROM images ORDER BY day_index, report_index"
        ).fetchall()
        event_rows = connection.execute(
            "SELECT day_index, date || 'T' || time_of_day, event_name, zone, weather "
            "FROM logs ORDER BY day_index, date, time_of_day, id"
        ).fetchall()
    report_times = {day: [row[1] for row in rows] for day, rows in groupby(date_rows, key=lambda row: row[0])}
    expected = {day: [row[1:] for row in rows] for day, rows in groupby(event_rows, key=lambda row: row[0])}
    jobs = ((i, part['seed'], part['start_date']) for i in range(1, part['days'] + 1))
    result = {}
    print(f'Regenerating observed GPS fixes for {split}', flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        for day_id, fixes, events in pool.map(replay_day, jobs, chunksize=8):
            if events != expected[day_id] or [f[0] for f in fixes] != report_times[day_id]:
                raise ValueError(f'GPS replay did not match public records for {split} day {day_id}')
            if not np.isfinite(np.asarray([fix[1:] for fix in fixes])).all():
                raise ValueError(f'GPS replay produced a non-finite fix for {split} day {day_id}')
            result[str(day_id)] = fixes[:7]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(cache_path, result)
    return result, key

def open_split(root, split, gps_cache=GPS_CACHE, *, workers=4):
    """Return a checked database path and its observed checkpoint fixes."""
    path = verify_release(root, split)
    fixes, _ = observed_fixes(path, split, gps_cache, workers=workers)
    return path, fixes


def get_day(day_id, source_path, fixes=None, *, include_png=True):
    """Return a day's reports and public logs, optionally with its observed GPS."""
    reports, logs = get_ai_tables(day_id, source_path, include_png)
    if fixes is None:
        return reports, logs
    rows = pd.DataFrame(fixes[str(day_id)], columns=['time', *GPS_COLUMNS])
    rows['time'] = pd.to_datetime(rows['time'])
    if list(rows['time']) != list(reports['time'].iloc[:CHECKPOINTS_PER_DAY]):
        raise ValueError(f'Observed GPS fixes do not match report times for day {day_id}')
    reports = reports.merge(rows, on='time', how='left', validate='one_to_one')
    return reports, logs


def summarize_results(predictions):
    """Return overall and per-checkpoint top-1 accuracy and log loss."""
    overall = pd.DataFrame([{
        'predictions': len(predictions), 'loss': predictions['loss'].mean(),
        'accuracy': predictions['correct'].mean(),
    }])
    timed = predictions.assign(clock=predictions['checkpoint'].dt.strftime('%H:%M'))
    by_checkpoint = timed.groupby('clock', sort=False).agg(
        predictions=('correct', 'size'), loss=('loss', 'mean'), accuracy=('correct', 'mean'),
    ).reset_index()
    return overall, by_checkpoint
