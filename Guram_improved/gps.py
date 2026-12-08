"""Recreate observed GPS fixes for the archived SQLite report checkpoints."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
import hashlib
from itertools import groupby
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from lionsim import __version__
from lionsim.config import load_config
from lionsim.reports import build_reports
from lionsim.simulator import simulate_day
from lionsim.sqlite_common import digest, read_only, write_json

from .data import MAP_SIZE_KM, ROOT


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
