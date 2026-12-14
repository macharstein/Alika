"""Read the public forecast tables without importing the simulator."""

from contextlib import closing, contextmanager
import os
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / 'data_2'
TRAIN_PATH = DATA_ROOT / 'train/lion_train.db'
VAL_PATH = DATA_ROOT / 'val/lion_val.db'
TEST_PATH = DATA_ROOT / 'test/lion_test.db'
FIELDS = ('event_name', 'zone', 'weather')
ZONES = ('Den', 'Shade', 'Kopje', 'Waterhole', 'Hunting ground',
         'Feeding spot', 'Plain', 'Road')
ENTRY_EVENTS = ('ENTER_DEN', 'ENTER_SHADE', 'ENTER_KOPJE', 'ENTER_WATER',
                'ENTER_HUNT', 'ENTER_FEED', 'ENTER_PLAIN', 'ENTER_ROAD')


def read_only(path):
    uri = Path(path).expanduser().resolve().as_uri() + '?mode=ro'
    return sqlite3.connect(uri, uri=True)


@contextmanager
def atomic_output(destination):
    """Replace the destination only after the writer finishes successfully."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f'.{destination.stem}.',
                                       suffix=destination.suffix, dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        with temporary.open('rb') as handle:
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def get_day_ids(source_path):
    with closing(read_only(source_path)) as connection:
        return [row[0] for row in connection.execute('SELECT DISTINCT day_index FROM images ORDER BY day_index')]


def get_day(day_id, source_path):
    """Read report times and public events for one day without loading PNGs."""
    with closing(read_only(source_path)) as connection:
        reports = pd.read_sql_query(
            'SELECT id, day_index AS day_id, date, time_of_day, report_index '
            'FROM images WHERE day_index = ? ORDER BY report_index', connection, params=(day_id,),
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
    """Reveal only the report and event history available at this checkpoint."""
    if checkpoint not in set(reports['time']):
        raise ValueError(f'{checkpoint} is not a report time')
    return reports[reports['time'] <= checkpoint], logs[logs['time'] <= checkpoint]


def ordered_logs(logs):
    # The SQLite reader includes ids to preserve event order within the same second.
    columns = ['time', 'id'] if 'id' in logs else ['time']
    return logs.sort_values(columns, kind='stable')


def is_zone_entry(event):
    return event['event_name'] in ENTRY_EVENTS and event['zone'] in ZONES


def get_target_zone(logs, target_time):
    zone = 'Den'
    for row in ordered_logs(logs).itertuples(index=False):
        if row.time > target_time:
            break
        if is_zone_entry(row.logs):
            zone = row.logs['zone']
    return zone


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
