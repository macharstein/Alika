"""Reusable data preparation and LSTM pipeline helpers for the baseline notebook.

Database and checkpoint paths are resolved relative to the working directory,
matching ``data.ipynb``. Pass paths explicitly when calling from another directory.
Importing this module does not read data, train models, or write checkpoints.
"""

from contextlib import closing
import io
from pathlib import Path
import sqlite3

from IPython.display import display
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn


BATCH_SIZE = 128
MAX_PIXELS = 1500
HIDDEN_SIZE = 64
LEARNING_RATE = 0.001
EPOCHS = 1
AI_BATCH_SIZE = 128
DEVICE = 'auto'
DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / 'data_2/train/lion_train.db'
DEFAULT_VAL_PATH = Path(__file__).resolve().parents[2] / 'data_2/val/lion_val.db'
DEFAULT_TEST_PATH = Path(__file__).resolve().parents[2] / 'data_2/test/lion_test.db'


def load_data(db_path, batch_size=BATCH_SIZE):
    """Read selected log columns in id order, fetching rows in batches.

    Args:
        db_path: SQLite database path, opened read-only.
        batch_size: Positive number of rows per SQL fetch; all batches are
            concatenated into the returned DataFrame.

    Returns:
        A DataFrame with the seven log columns, including for an empty table.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")

    columns = [
        "id", "day_index", "date", "time_of_day",
        "event_name", "zone", "weather",
    ]
    query = f"SELECT {', '.join(columns)} FROM logs ORDER BY id"
    uri = Path(db_path).expanduser().resolve().as_uri() + "?mode=ro"

    with closing(sqlite3.connect(uri, uri=True)) as con:
        batches = list(pd.read_sql_query(query, con, chunksize=batch_size))

    if not batches:
        return pd.DataFrame(columns=columns)

    return pd.concat(batches, ignore_index=True)


def query(sql_statement, SOURCE_PATH=DEFAULT_DB_PATH):
    """Run a SQL query against SOURCE_PATH and return a DataFrame.

    Close the database connection after reading the result. SOURCE_PATH defaults
    to the raw training database used in the notebook's exploration section.
    """
    with closing(sqlite3.connect(SOURCE_PATH)) as connection:
        return pd.read_sql_query(sql_statement, connection)


def get_day(day: int, source_path=DEFAULT_DB_PATH) -> dict[str, pd.DataFrame]:
    """Return a day's image rows as ``route`` and event rows as ``logs``."""
    with closing(sqlite3.connect(source_path)) as connection:
        route = pd.read_sql_query(
            'SELECT * FROM images WHERE day_index = ?', connection, params=(day,)
        )
        logs = pd.read_sql_query(
            'SELECT * FROM logs WHERE day_index = ?', connection, params=(day,)
        )
    return {"route": route, "logs": logs}


def turn_into_image(blob: bytes) -> Image.Image:
    """Decode image bytes into a fully loaded PIL image independent of its buffer."""
    img = Image.open(io.BytesIO(blob))
    img.load()
    return img


def png_to_array(my_day, i=0) -> np.ndarray:
    """Decode route image i from a get_day result into an RGB NumPy array."""
    blob = my_day["route"]["image"].iloc[i]
    return np.array(turn_into_image(blob))[..., :3]


def get_white_pixels(rgb: np.ndarray) -> list[tuple[int, int]]:
    """Return exact white pixel coordinates as (y, x) pairs in row order."""
    mask = np.all(rgb == 255, axis=-1)
    ys, xs = np.where(mask)
    return list(zip(ys, xs))


def get_all_data_for_a_day(day_index, source_path=DEFAULT_DB_PATH):
    """Return the first eight reports' white pixels by clock time, plus day logs."""
    data = get_day(day_index, source_path)
    day_route = data["route"]
    day_logs = data["logs"]

    route_arrays = [png_to_array(data, i) for i in range(8)]
    whites_arrays = [get_white_pixels(arr) for arr in route_arrays]

    return {
        "whites": list(zip(day_route["time_of_day"], whites_arrays)),
        "logs": day_logs,
    }


def get_all_batch_data(batch_size=BATCH_SIZE, last_day_in_batch=0,
                       source_path=DEFAULT_DB_PATH):
    """Load consecutive days starting after last_day_in_batch from one database."""
    batch_data_table = []
    for i in range(last_day_in_batch + 1, last_day_in_batch + batch_size + 1):
        data = get_all_data_for_a_day(i, source_path)
        batch_data_table.append(data)
    return batch_data_table


def get_ai_tables(day_ids, source_path=DEFAULT_DB_PATH):
    """Build sorted white-pixel and log tables for days from one database.

    Each day must have exactly eight reports, three hours apart starting at
    08:00. Full timestamps preserve ordering across midnight. White pixels use
    (y, x) coordinates; log dictionaries retain event_name, zone, and weather.

    Returns:
        The DataFrames (white_table, log_table), with columns
        (day_id, time, white_pixels) and (day_id, time, logs), respectively.

    Raises:
        ValueError: A day has missing, duplicate, or unexpected reports.
    """
    white_rows = []
    log_rows = []

    with closing(sqlite3.connect(source_path)) as connection:
        for day_id in day_ids:
            route = pd.read_sql_query(
                "SELECT * FROM images WHERE day_index = ? ORDER BY date, time_of_day, id",
                connection, params=(day_id,),
            )
            day_logs = pd.read_sql_query(
                "SELECT * FROM logs WHERE day_index = ? ORDER BY date, time_of_day, id",
                connection, params=(day_id,),
            )
            if route.empty:
                raise ValueError(f"Day {day_id}: missing all eight reports")

            route["time"] = pd.to_datetime(route["date"] + " " + route["time_of_day"])
            # Start at 08:00 on the first report date, then step across midnight.
            start = route["time"].min().normalize() + pd.Timedelta(hours=8)
            checkpoints = pd.date_range(start, periods=8, freq="3h")
            missing = checkpoints.difference(route["time"])
            if len(missing):
                raise ValueError(f"Day {day_id}: missing reports {list(missing)}")
            if len(route) != 8 or not route["time"].isin(checkpoints).all():
                raise ValueError(f"Day {day_id}: expected exactly one report per checkpoint")

            for _, row in route.iterrows():
                rgb = np.array(turn_into_image(row["image"]))[..., :3]
                white_rows.append({
                    "day_id": day_id,
                    "time": row["time"],
                    "white_pixels": get_white_pixels(rgb),
                })

            for _, row in day_logs.iterrows():
                log_rows.append({
                    "day_id": day_id,
                    "time": pd.to_datetime(row["date"] + " " + row["time_of_day"]),
                    "logs": {
                        "event_name": row["event_name"],
                        "zone": row["zone"],
                        "weather": row["weather"],
                    },
                })

    white_table = pd.DataFrame(white_rows, columns=["day_id", "time", "white_pixels"])
    log_table = pd.DataFrame(log_rows, columns=["day_id", "time", "logs"])
    white_table["time"] = pd.to_datetime(white_table["time"])
    log_table["time"] = pd.to_datetime(log_table["time"])
    white_table = white_table.sort_values(["day_id", "time"], kind="stable").reset_index(drop=True)
    log_table = log_table.sort_values(["day_id", "time"], kind="stable").reset_index(drop=True)
    return white_table, log_table


def get_ai_input(white_table, log_table, day_id, checkpoint):
    """Return only this day's rows observed through a full timestamp."""
    checkpoint = pd.Timestamp(checkpoint)
    day_reports = white_table[white_table["day_id"] == day_id]
    if checkpoint not in day_reports["time"].values:
        raise ValueError(f"Day {day_id}: {checkpoint} is not a report checkpoint")

    visible_whites = white_table[
        (white_table["day_id"] == day_id) & (white_table["time"] <= checkpoint)
    ].reset_index(drop=True)
    visible_logs = log_table[
        (log_table["day_id"] == day_id) & (log_table["time"] <= checkpoint)
    ].reset_index(drop=True)
    return visible_whites, visible_logs


def reveal_ai_day(white_table, log_table, day_id):
    """Yield the checkpoint and its two cumulative input tables in order."""
    checkpoints = white_table.loc[white_table["day_id"] == day_id, "time"].sort_values()
    if checkpoints.empty:
        raise ValueError(f"Day {day_id}: no reports")
    for checkpoint in checkpoints:
        visible_whites, visible_logs = get_ai_input(white_table, log_table, day_id, checkpoint)
        yield checkpoint, visible_whites, visible_logs


def get_day_ids(source_path):
    """Return distinct image day indices from a database in ascending order."""
    with closing(sqlite3.connect(source_path)) as connection:
        rows = connection.execute('SELECT DISTINCT day_index FROM images ORDER BY day_index')
        return [row[0] for row in rows]


def get_categories(source_path):
    """Return sorted training categories per log field, including NONE and UNKNOWN."""
    with closing(sqlite3.connect(source_path)) as connection:
        logs = pd.read_sql_query('SELECT event_name, zone, weather FROM logs', connection)
    categories = {}
    for field in ['event_name', 'zone', 'weather']:
        values = logs[field].fillna('NONE').unique().tolist()
        categories[field] = sorted(set(values + ['NONE', 'UNKNOWN']))
    return categories


def get_model_settings(source_path, max_pixels=MAX_PIXELS, hidden_size=HIDDEN_SIZE):
    """Read image dimensions and combine them with coordinate and hidden-size limits."""
    with closing(sqlite3.connect(source_path)) as connection:
        blob = connection.execute('SELECT image FROM images LIMIT 1').fetchone()[0]
    image = turn_into_image(blob)
    return {
        'max_pixels': max_pixels,
        'hidden_size': hidden_size,
        'image_height': image.height,
        'image_width': image.width,
    }


def select_device(requested=DEVICE):
    """Prefer a GPU, and explain when the code must use the CPU."""
    requested = str(requested)
    if requested not in ['auto', 'cuda', 'mps', 'cpu']:
        raise ValueError("Device must be 'auto', 'cuda', 'mps', or 'cpu'")
    if requested in ['auto', 'cuda'] and torch.cuda.is_available():
        device = torch.device('cuda')
    elif requested in ['auto', 'mps'] and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
        if requested != 'cpu':
            print(f"No GPU available for '{requested}'; continuing on CPU.")
    print('Using device:', device)
    return device


def encode_route(reports, settings):
    """Pad and scale (y, x) pairs into a float tensor of shape (reports, max_pixels * 2).

    Coordinates are divided by the image dimensions minus one; zero padding
    stays zero. Raise ValueError if a report exceeds the configured pixel limit.
    """
    route = np.zeros((len(reports), settings['max_pixels'], 2), dtype=np.float32)
    for i, (_, row) in enumerate(reports.iterrows()):
        points = row['white_pixels']
        if len(points) > settings['max_pixels']:
            raise ValueError(f"Day {row['day_id']} at {row['time']}: more than 1500 coordinate pairs")
        if points:
            route[i, :len(points)] = points
    # Coordinates are (y, x). Padding remains zero after scaling.
    route[:, :, 0] /= max(settings['image_height'] - 1, 1)
    route[:, :, 1] /= max(settings['image_width'] - 1, 1)
    return torch.from_numpy(route.reshape(len(reports), settings['max_pixels'] * 2))


def encode_logs(logs, categories):
    """One timestep per event: [event one-hot | zone one-hot | weather one-hot]."""
    width = sum(len(values) for values in categories.values())
    encoded = torch.zeros((len(logs), width))
    for i, log in enumerate(logs['logs']):
        offset = 0
        for field, values in categories.items():
            value = log[field]
            if pd.isna(value):
                value = 'NONE'
            if value not in values:
                value = 'UNKNOWN'
            encoded[i, offset + values.index(value)] = 1
            offset += len(values)
    return encoded


def get_target_zone(day_logs, target_time, day_id):
    """Return the last zone confirmed by an ENTER event through target_time.

    Missing confirmations fall back to Den. day_id identifies the calling day
    and is retained for compatibility with the notebook's target helper.
    """
    last_zone = None
    for _, row in day_logs.sort_values('time', kind='stable').iterrows():
        if row['time'] > target_time:
            break
        log = row['logs']
        if log['event_name'].startswith('ENTER_') and pd.notna(log['zone']):
            last_zone = log['zone']
    if last_zone is None:
        last_zone = "Den"
        #raise ValueError(f'Day {day_id} at {target_time}: no confirmed zone for the target')
    return last_zone


def make_day_examples(white_table, log_table, day_id, categories, settings):
    """Build seven examples. Future logs are used for targets only."""
    reports = white_table[white_table['day_id'] == day_id].sort_values('time')
    day_logs = log_table[log_table['day_id'] == day_id].sort_values('time', kind='stable')
    checkpoints = reports['time'].tolist()
    if len(checkpoints) != 8:
        raise ValueError(f'Day {day_id}: expected eight reports')

    examples = []
    for i in range(7):
        checkpoint = checkpoints[i]
        target_time = checkpoints[i + 1]
        visible_reports, visible_logs = get_ai_input(white_table, log_table, day_id, checkpoint)
        target_zone = get_target_zone(day_logs, target_time, day_id)
        examples.append({
            'day_id': day_id,
            'checkpoint': checkpoint,
            'target_time': target_time,
            'route': encode_route(visible_reports, settings),
            'logs': encode_logs(visible_logs, categories),
            'target_zone': target_zone,
        })
    return examples


def lstm_hidden(lstm, sequence):
    """Return the last real LSTM hidden state for an unbatched sequence.

    On MPS, append an ignored zero step to one-step sequences to work around
    the backend's single-timestep backward issue.
    """
    if sequence.device.type == 'mps' and len(sequence) == 1:
        padded = torch.cat([sequence, sequence.new_zeros(sequence.shape)], dim=0)
        output, _ = lstm(padded.unsqueeze(0))
        return output[:, 0]
    _, (hidden, _) = lstm(sequence.unsqueeze(0))
    return hidden[-1]


class NextZoneLSTM(nn.Module):
    """Predict zone scores from separate route and log LSTMs followed by a linear head."""

    def __init__(self, log_size, settings, number_of_zones):
        """Initialize the two LSTM branches and the zone classification head."""
        super().__init__()
        self.hidden_size = settings['hidden_size']
        self.route_lstm = nn.LSTM(settings['max_pixels'] * 2, self.hidden_size, batch_first=True)
        self.log_lstm = nn.LSTM(log_size, self.hidden_size, batch_first=True)
        self.head = nn.Linear(self.hidden_size * 2, number_of_zones)

    def forward(self, route, logs):
        """Return zone logits for one prefix, using zeros for an empty log sequence."""
        # Add a batch dimension of 1. No saved hidden state: recompute this prefix.
        h1 = lstm_hidden(self.route_lstm, route)  # (1, 64)
        if len(logs) == 0:
            h2 = route.new_zeros((1, self.hidden_size))
        else:
            h2 = lstm_hidden(self.log_lstm, logs)  # (1, 64)
        z = torch.cat([h1, h2], dim=1)  # (1, 128)
        return self.head(z)


def create_model(categories, settings, zones, learning_rate, device=DEVICE):
    """Create a baseline model and Adam optimizer on the selected device."""
    log_size = sum(len(values) for values in categories.values())
    device = select_device(device)
    model = NextZoneLSTM(log_size, settings, len(zones)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    return model, optimizer


def prepare_ai_batch(white_table, log_table, categories, settings, zones, device):
    """Encode one batch on CPU, then put all its numerical tensors on the device."""
    examples = []
    for day_id in white_table['day_id'].unique():
        day_examples = make_day_examples(white_table, log_table, day_id, categories, settings)
        examples.extend(day_examples)
    for example in examples:
        example['route'] = example['route'].to(device)
        example['logs'] = example['logs'].to(device)
        example['target'] = torch.tensor(
            [zones.index(example['target_zone'])], dtype=torch.long, device=device
        )
    return examples


def run_ai_batch(model, white_table, log_table, categories, settings, zones, optimizer=None):
    """With an optimizer, train. Without one, evaluate without changing weights."""
    training = optimizer is not None
    model.train(training)
    loss_function = nn.CrossEntropyLoss()
    results = []

    device = next(model.parameters()).device
    examples = prepare_ai_batch(white_table, log_table, categories, settings, zones, device)
    for example in examples:
        target = example['target']
        with torch.set_grad_enabled(training):
            scores = model(example['route'], example['logs'])
            loss = loss_function(scores, target)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        predicted_zone = zones[scores.argmax(dim=1).item()]
        results.append({
            'day_id': int(example['day_id']),
            'checkpoint': example['checkpoint'],
            'target_time': example['target_time'],
            'target_zone': example['target_zone'],
            'predicted_zone': predicted_zone,
            'loss': loss.item(),
            'correct': predicted_zone == example['target_zone'],
        })
    return pd.DataFrame(results)


def summarize_results(results):
    """Return overall and per-checkpoint prediction counts, mean loss, and accuracy."""
    overall = pd.DataFrame([{
        'predictions': len(results),
        'loss': results['loss'].mean(),
        'accuracy': results['correct'].mean(),
    }])
    timed = results.assign(checkpoint=results['checkpoint'].dt.strftime('%H:%M'))
    by_checkpoint = timed.groupby('checkpoint', sort=False).agg(
        predictions=('correct', 'size'), loss=('loss', 'mean'), accuracy=('correct', 'mean')
    ).reset_index()
    return overall, by_checkpoint


def show_metrics(results):
    """Print overall prediction metrics and display the per-checkpoint DataFrame."""
    overall, by_checkpoint = summarize_results(results)
    print(f"Predictions: {len(results)}, loss: {overall['loss'].iloc[0]:.4f}, accuracy: {overall['accuracy'].iloc[0]:.1%}")
    display(by_checkpoint)


def save_checkpoint(path, model, optimizer, categories, settings, zones, progress):
    """Atomically save model, optimizer, encoding settings, and resume progress."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        'model_weights': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'categories': categories,
        'settings': settings,
        'zones': zones,
        'progress': progress,
    }
    # Finish writing before replacing the previous checkpoint.
    temporary_path = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(path, device=DEVICE):
    """Restore model, optimizer, categories, settings, zones, and training progress.

    Load weights on CPU first, then move parameters and Adam running averages
    to the selected device so a checkpoint can be reused across hardware.
    """
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    categories = checkpoint['categories']
    settings = checkpoint['settings']
    zones = checkpoint['zones']
    learning_rate = checkpoint['optimizer_state']['param_groups'][0]['lr']
    model, optimizer = create_model(categories, settings, zones, learning_rate, device)
    model.load_state_dict(checkpoint['model_weights'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    # Adam's running averages follow the parameters. Its step counter stays on CPU.
    device = next(model.parameters()).device
    for state in optimizer.state.values():
        for name in ['exp_avg', 'exp_avg_sq', 'max_exp_avg_sq']:
            if name in state:
                state[name] = state[name].to(device)
    return model, optimizer, categories, settings, zones, checkpoint['progress']


def train_pipeline(source_path, checkpoint_path, day_ids=None, epochs=EPOCHS,
                   batch_size=AI_BATCH_SIZE, learning_rate=LEARNING_RATE, resume=False, device=DEVICE,
                   *, max_pixels=MAX_PIXELS, hidden_size=HIDDEN_SIZE):
    """Train day batches and save weights, optimizer, and progress after each batch.

    With resume=True, continue from the saved next batch using the checkpoint's
    settings and learning rate; the source, day ids, and batch size must match.
    epochs is the total requested epoch count, including completed epochs.
    max_pixels and hidden_size configure new models only.

    Returns:
        (model, optimizer, categories, settings, zones, progress).
    """
    if batch_size <= 0 or epochs <= 0:
        raise ValueError('batch_size and epochs must be positive')
    source_path = str(Path(source_path).resolve())
    if day_ids is None:
        day_ids = get_day_ids(source_path)
    day_ids = [int(day_id) for day_id in day_ids]
    if not day_ids or len(day_ids) != len(set(day_ids)):
        raise ValueError('Supply a nonempty list of distinct day ids')

    if resume:
        model, optimizer, categories, settings, zones, progress = load_checkpoint(checkpoint_path, device)
        if progress['source_path'] != source_path or progress['day_ids'] != day_ids:
            raise ValueError('Resume must use the same training database and day ids')
        if progress['batch_size'] != batch_size:
            raise ValueError('Resume must use the saved batch size')
        # The saved optimizer already contains its learning rate.
    else:
        categories = get_categories(source_path)
        settings = get_model_settings(source_path, max_pixels, hidden_size)
        zones = [zone for zone in categories['zone'] if zone not in ['NONE', 'UNKNOWN']]
        model, optimizer = create_model(categories, settings, zones, learning_rate, device)
        progress = {
            'source_path': source_path, 'day_ids': day_ids, 'batch_size': batch_size,
            'next_epoch': 0, 'next_day_offset': 0, 'history': [],
        }

    for epoch in range(progress['next_epoch'], epochs):
        start_offset = progress['next_day_offset']
        for start in range(start_offset, len(day_ids), batch_size):
            batch_days = day_ids[start:start + batch_size]
            white_table, log_table = get_ai_tables(batch_days, source_path)
            results = run_ai_batch(model, white_table, log_table, categories, settings, zones, optimizer)
            progress['history'].append({
                'epoch': epoch + 1, 'first_day': batch_days[0], 'last_day': batch_days[-1],
                'loss': float(results['loss'].mean()), 'accuracy': float(results['correct'].mean()),
            })
            next_offset = start + len(batch_days)
            progress['next_epoch'] = epoch
            progress['next_day_offset'] = next_offset
            if next_offset == len(day_ids):
                progress['next_epoch'] = epoch + 1
                progress['next_day_offset'] = 0
            save_checkpoint(checkpoint_path, model, optimizer, categories, settings, zones, progress)
            print(f"Epoch {epoch + 1}, days {batch_days[0]}–{batch_days[-1]}")
            show_metrics(results)
    return model, optimizer, categories, settings, zones, progress


def evaluate_pipeline(model, source_path, categories, settings, zones,
                      day_ids=None, batch_size=AI_BATCH_SIZE):
    """Evaluate a split in batches using the model's current device."""
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    if day_ids is None:
        day_ids = get_day_ids(source_path)
    day_ids = [int(day_id) for day_id in day_ids]
    if not day_ids or len(day_ids) != len(set(day_ids)):
        raise ValueError('Supply a nonempty list of distinct day ids')

    print('Evaluating on device:', next(model.parameters()).device)
    was_training = model.training
    batch_results = []
    try:
        for start in range(0, len(day_ids), batch_size):
            batch_days = day_ids[start:start + batch_size]
            white_table, log_table = get_ai_tables(batch_days, source_path)
            # No optimizer: evaluation mode, no gradients, and no weight updates.
            results = run_ai_batch(model, white_table, log_table, categories, settings, zones)
            batch_results.append(results)
    finally:
        model.train(was_training)

    # Summarize all predictions, so short batches receive the right weight.
    predictions = pd.concat(batch_results, ignore_index=True)
    overall, by_checkpoint = summarize_results(predictions)
    show_metrics(predictions)
    return predictions, overall, by_checkpoint


def validate_pipeline(model, categories, settings, zones, source_path=DEFAULT_VAL_PATH,
                      day_ids=None, batch_size=AI_BATCH_SIZE):
    """Evaluate validation days and return predictions, overall metrics, and checkpoint metrics."""
    return evaluate_pipeline(model, source_path, categories, settings, zones, day_ids, batch_size)


def test_pipeline(model, categories, settings, zones, source_path=DEFAULT_TEST_PATH,
                  day_ids=None, batch_size=AI_BATCH_SIZE):
    """Evaluate test days and return predictions, overall metrics, and checkpoint metrics."""
    return evaluate_pipeline(model, source_path, categories, settings, zones, day_ids, batch_size)
