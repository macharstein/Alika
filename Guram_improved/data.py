"""Read Guram's public inputs and assemble one causal token sequence per day."""

from contextlib import closing
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lionsim.io_utils import atomic_output
from lionsim.sqlite_common import assert_schema, digest, read_only

from .trajectory import Edge, Frame, Graph, PARSER_VERSION, TrajectoryTracker


ROOT = Path(__file__).resolve().parents[1]
BASELINE_CHECKPOINT = ROOT / 'Guram_baseline/checkpoints/baseline.pt'
FIELDS = ('event_name', 'zone', 'weather')
CHECKPOINTS_PER_DAY = 7
GPS_COLUMNS = ('gps_x_km', 'gps_y_km')
MAP_SIZE_KM = (10.0, 10.0)
DEN_XY = (0.2, 0.8)
WATERHOLE_XY = (0.75, 0.65)
CHANGE_FEATURE_WIDTH = 8


@dataclass(frozen=True)
class DayInput:
    day_id: int
    checkpoints: tuple
    graphs: tuple[Graph, ...]
    tokens: np.ndarray
    report_positions: tuple[int, ...]
    current_zones: tuple[str, ...]
    gps: np.ndarray | None = None
    change_events: np.ndarray | None = None


@dataclass(frozen=True)
class TrainingDay:
    inputs: DayInput
    target_times: tuple
    targets: tuple[str, ...]
    frames: tuple[Frame, ...]


def baseline_labels():
    baseline = torch.load(BASELINE_CHECKPOINT, map_location='cpu', weights_only=True)
    return baseline['categories'], baseline['zones']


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


def trace_reports(reports):
    tracker = TrajectoryTracker()
    return tuple(tracker.update(blob) for blob in reports.loc[reports['report_index'] <= 7, 'png'])


def token_width(categories):
    return sum(len(categories[field]) for field in FIELDS) + 3


def report_gps(reports):
    """Return one normalized (x, y, available) observation per report."""
    coordinates = reports.reindex(columns=GPS_COLUMNS).to_numpy(dtype=np.float32)
    available = np.isfinite(coordinates).all(axis=1)
    gps = np.zeros((len(reports), 3), dtype=np.float32)
    gps[available, :2] = coordinates[available] / np.asarray(MAP_SIZE_KM, dtype=np.float32)
    gps[:, 2] = available
    return gps


def waterhole_features(gps):
    """Use the current and previous available report fixes, in chronological order."""
    features = np.zeros((len(gps), 4), dtype=np.float32)
    last_distance = None
    for i, (x, y, available) in enumerate(gps):
        if not available:
            continue
        distance = np.hypot(x - WATERHOLE_XY[0], y - WATERHOLE_XY[1])
        features[i, :2] = distance, 1
        if last_distance is not None:
            features[i, 2:] = last_distance - distance, 1
        last_distance = distance
    return features


def make_day_input(reports, logs, frames, categories):
    """Interleave one token per observed event and one token per report."""
    reports = reports.iloc[:CHECKPOINTS_PER_DAY]
    if len(reports) != len(frames) or reports.empty:
        raise ValueError('Provide one graph for each visible forecast report')
    events = list(ordered_logs(logs).itertuples(index=False))
    start = reports['time'].iloc[0] - pd.Timedelta(hours=3)
    previous_time = start
    current_zone, latest_weather, last_entry = 'Den', None, start
    token_rows, report_positions, current_zones = [], [], []
    change_events = []
    last_drink = None
    entry_observed = False
    event_index = 0

    def append_token(time, values, zone_age=0.0):
        nonlocal previous_time
        one_hot = np.zeros(token_width(categories), dtype=np.float32)
        offset = 0
        for field in FIELDS:
            choices = categories[field]
            if field in values:
                value = values[field] if pd.notna(values[field]) else 'NONE'
                value = value if value in choices else 'UNKNOWN'
                one_hot[offset + choices.index(value)] = 1
            offset += len(choices)
        one_hot[-3:] = [
            (time - start).total_seconds() / 86400,
            np.log1p(max(0.0, (time - previous_time).total_seconds()) / 60) / 8,
            zone_age,
        ]
        token_rows.append(one_hot)
        previous_time = time

    for report in reports.itertuples(index=False):
        while event_index < len(events) and events[event_index].time <= report.time:
            event = events[event_index]
            append_token(event.time, event.logs)
            latest_weather = event.logs['weather']
            if is_zone_entry(event.logs):
                current_zone, last_entry = event.logs['zone'], event.time
                entry_observed = True
            if event.logs['event_name'] == 'DRINK':
                last_drink = event.time
            event_index += 1
        report_positions.append(len(token_rows))
        current_zones.append(current_zone)
        zone_age = (report.time - last_entry).total_seconds() / 86400
        append_token(report.time, {'zone': current_zone, 'weather': latest_weather}, zone_age)
        drink_age = 0 if last_drink is None else (report.time - last_drink).total_seconds() / 86400
        change_events.append([drink_age, last_drink is not None, zone_age, entry_observed])

    return DayInput(
        int(reports['day_id'].iloc[0]), tuple(reports['time']), tuple(frame.graph for frame in frames),
        np.stack(token_rows), tuple(report_positions), tuple(current_zones), report_gps(reports),
        np.asarray(change_events, dtype=np.float32),
    )


def make_day_examples(reports, logs, frames, categories, zones):
    inputs = make_day_input(reports, logs, frames, categories)
    target_times = tuple(reports['time'].iloc[1:])
    targets = tuple(get_target_zone(logs, time) for time in target_times)
    if len(targets) != CHECKPOINTS_PER_DAY or not set(targets) <= set(zones):
        raise ValueError(f'Day {inputs.day_id} has invalid target zones or checkpoint coverage')
    return TrainingDay(inputs, target_times, targets, frames)


def read_graph(record):
    return Graph(
        tuple(record['size']), tuple(map(tuple, record['nodes'])),
        tuple(Edge(tuple(map(tuple, edge['pixels'])), edge['length']) for edge in record['edges']),
        tuple(map(tuple, record['new_nodes'])), tuple(map(tuple, record['endpoints'])),
        record['order_confident'], record['marker_found'], tuple(record['heading']),
        tuple(map(tuple, record['ordered_visits'])),
    )


class DayStore:
    """Read one day at a time and reuse parsed PNG graphs across training epochs."""

    def __init__(self, path, cache_root, categories, zones, *, fixes=None, fixes_identity=None):
        self.path = Path(path).resolve()
        self.day_ids = get_day_ids(self.path)
        self.categories = categories
        self.zones = zones
        stat = self.path.stat()
        fingerprint = (str(self.path), stat.st_size, stat.st_mtime_ns, PARSER_VERSION)
        image_identity = hashlib.sha256(repr(fingerprint).encode()).hexdigest()
        self.identity = image_identity if fixes_identity is None else f'{image_identity}:{fixes_identity}'
        self.cache_dir = Path(cache_root) / image_identity
        self.fixes = fixes

    def get_tables(self, day_id, include_png=True):
        reports, logs = get_ai_tables(day_id, self.path, include_png=include_png)
        if self.fixes is not None:
            fixes = pd.DataFrame(self.fixes[str(day_id)], columns=['time', *GPS_COLUMNS])
            fixes['time'] = pd.to_datetime(fixes['time'])
            if list(fixes['time']) != list(reports['time'].iloc[:CHECKPOINTS_PER_DAY]):
                raise ValueError(f'Observed GPS fixes do not match report times for day {day_id}')
            reports = reports.merge(fixes, on='time', how='left', validate='one_to_one')
        return reports, logs

    def get(self, day_id):
        cached = self.cache_dir / f'{day_id}.json.gz'
        if cached.exists():
            reports, logs = self.get_tables(day_id, include_png=False)
            with gzip.open(cached, 'rt') as stream:
                records = json.load(stream)
            frames = tuple(
                Frame(read_graph(row['graph']), tuple(map(tuple, row['ordered_points'])),
                      tuple(map(tuple, row['ordered_fragment'])))
                for row in records
            )
        else:
            reports, logs = self.get_tables(day_id)
            frames = trace_reports(reports)
            cached.parent.mkdir(parents=True, exist_ok=True)
            with atomic_output(cached) as temp:
                with gzip.open(temp, 'wt') as stream:
                    json.dump([asdict(frame) for frame in frames], stream, separators=(',', ':'), default=int)
        return make_day_examples(reports, logs, frames, self.categories, self.zones)
