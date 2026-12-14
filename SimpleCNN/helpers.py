"""Batched lion-route CNN training, evaluation, and next-checkpoint prediction.

Only visible reports and logs become inputs. Calendar dates and record IDs never
become model features. Importing this module does not read or train anything.
"""

from contextlib import closing
import io
from pathlib import Path
import random
import sqlite3

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / 'data_2/train/lion_train.db'
VAL_PATH = ROOT / 'data_2/val/lion_val.db'
TEST_PATH = ROOT / 'data_2/test/lion_test.db'
ZONES = ('Den', 'Shade', 'Kopje', 'Waterhole', 'Hunting ground',
         'Feeding spot', 'Plain', 'Road')
EVENTS = ('ENTER_DEN', 'ENTER_SHADE', 'ENTER_KOPJE', 'ENTER_WATER',
          'ENTER_HUNT', 'ENTER_FEED', 'ENTER_PLAIN', 'ENTER_ROAD',
          'WOKE_UP', 'FELL_ASLEEP', 'GROOM', 'DRINK', 'CHASE_START',
          'CATCH', 'FAIL', 'EAT_START', 'EAT_END')
CATEGORIES = {
    'zone': list(ZONES) + ['NONE', 'UNKNOWN'],
    'event_name': list(EVENTS) + ['NONE', 'UNKNOWN'],
    'weather': ['clear', 'hot', 'overcast', 'rain', 'NONE', 'UNKNOWN'],
}
FEATURE_COLUMNS = tuple(f'{field}={value}' for field, values in CATEGORIES.items()
                        for value in values)
CHECKPOINT_MINUTES = tuple(range(180, 1441, 180))  # Minutes since starting-day 05:00.
FORMAT_VERSION = 1


def model_settings(**overrides):
    """Return serializable architecture, vocabulary, and preprocessing settings."""
    settings = dict(image_size=128, threshold=200, max_events=64, embedding_dim=64,
                    categories={k: list(v) for k, v in CATEGORIES.items()},
                    zones=list(ZONES), feature_columns=list(FEATURE_COLUMNS),
                    log_features=37, report_slots=8, format_version=FORMAT_VERSION)
    unknown = set(overrides) - {'image_size', 'threshold', 'max_events', 'embedding_dim'}
    if unknown:
        raise ValueError(f'Unknown model settings: {sorted(unknown)}')
    settings.update(overrides)
    for field in ['image_size', 'max_events', 'embedding_dim']:
        if not isinstance(settings[field], int) or settings[field] <= 0:
            raise ValueError(f'{field} must be a positive integer')
    if settings['image_size'] < 4 or not 0 <= settings['threshold'] <= 255:
        raise ValueError('image_size must be >= 4 and threshold must be between 0 and 255')
    return settings


def _connect(source_path):
    """Open an existing SQLite database read-only; never create a missing file."""
    return sqlite3.connect(Path(source_path).expanduser().resolve().as_uri() + '?mode=ro', uri=True)


def load_data(db_path=TRAIN_PATH, batch_size=128):
    """Read the seven public log columns in chunks and concatenate their rows."""
    _positive(batch_size=batch_size)
    with closing(_connect(db_path)) as connection:
        chunks = list(pd.read_sql_query(
            'SELECT id, day_index, date, time_of_day, event_name, zone, weather '
            'FROM logs ORDER BY id', connection, chunksize=batch_size))
    return pd.concat(chunks, ignore_index=True)


def get_day_ids(source_path=TRAIN_PATH):
    """Return sorted report day IDs from one split database."""
    with closing(_connect(source_path)) as connection:
        return [int(row[0]) for row in connection.execute(
            'SELECT DISTINCT day_index FROM images ORDER BY day_index')]


def load_day_batch(day_ids, source_path=TRAIN_PATH):
    """Load only the requested days' PNG bytes and public logs on CPU."""
    ids = [int(i) for i in day_ids]
    if not ids:
        return []
    placeholders = ','.join('?' for _ in ids)
    with closing(_connect(source_path)) as connection:
        routes = pd.read_sql_query(
            f'SELECT * FROM images WHERE day_index IN ({placeholders}) ORDER BY id',
            connection, params=ids)
        logs = pd.read_sql_query(
            f'SELECT * FROM logs WHERE day_index IN ({placeholders}) ORDER BY id',
            connection, params=ids)
    return [{'route': routes.loc[routes.day_index == i].reset_index(drop=True),
             'logs': logs.loc[logs.day_index == i].reset_index(drop=True)} for i in ids]


def get_day(day, source_path=TRAIN_PATH):
    """Return one day's route DataFrame and logs DataFrame without decoding PNGs."""
    return load_day_batch([day], source_path)[0]


def turn_into_image(blob):
    """Decode PNG bytes into an independent RGB PIL image."""
    with Image.open(io.BytesIO(blob)) as image:
        return image.convert('RGB')


def png_to_array(day, i=0):
    """Decode report i from a get_day result into an RGB uint8 array."""
    return np.array(turn_into_image(day['route']['image'].iloc[i]))


def black_out(image, threshold=200):
    """Return an RGB binary copy that retains white and near-white path pixels."""
    mask = (np.asarray(image)[..., :3] >= threshold).all(axis=-1)
    return np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=-1)


def process_image(blob, settings):
    """Threshold before max pooling to retain thin paths in a float32 image mask."""
    rgb = np.asarray(turn_into_image(blob))
    mask = (rgb >= settings['threshold']).all(axis=-1).astype(np.float32)
    tensor = torch.from_numpy(mask)[None, None]
    return F.adaptive_max_pool2d(tensor, settings['image_size'])[0, 0]


def clock_to_number(clock, pivot=pd.Timedelta(hours=5)):
    """Convert a Timedelta or Timedelta Series to minutes since the 05:00 pivot."""
    return (clock - pivot) / pd.Timedelta(minutes=1)


def _timed(frame):
    """Order records by id and unwrap clock rollovers without calendar dates."""
    table = frame.sort_values('id', kind='stable').copy().reset_index(drop=True)
    clock = pd.to_timedelta(table['time_of_day'])
    if clock.isna().any() or ((clock < pd.Timedelta(0)) | (clock >= pd.Timedelta(days=1))).any():
        raise ValueError('time_of_day must contain valid 24-hour clock values')
    offset = clock.diff().lt(pd.Timedelta(0)).cumsum()
    table['_minutes'] = clock_to_number(clock + pd.to_timedelta(offset, unit='D'))
    return table


def _day_tables(day, full=True):
    """Validate a single day's chronological reports and events."""
    routes, logs = _timed(day['route']), _timed(day['logs'])
    if routes.empty:
        raise ValueError('Day has no route reports')
    ids = routes['day_index'].unique()
    if len(ids) != 1 or not logs['day_index'].isin(ids).all():
        raise ValueError('Reports and logs must belong to one day')
    expected = list(CHECKPOINT_MINUTES if full else CHECKPOINT_MINUTES[:len(routes)])
    if routes['_minutes'].tolist() != expected:
        raise ValueError('Expected ordered 3-hour reports from 08:00 through next-day 05:00')
    # Clock-only input must start on the starting calendar day. Otherwise there
    # is insufficient information to distinguish an initial 02:00 from next-day 02:00.
    if not logs.empty and logs['_minutes'].iloc[0] < 0:
        raise ValueError('Clock-only logs must include the starting-day history from 05:00')
    return routes, logs


def one_hot_encode(log, settings=None):
    """Encode fixed categories; keep id/time metadata and map missing/unknown values.

    Return a DataFrame for a DataFrame input, or a dictionary for one row. IDs
    are inspection metadata only and are excluded from the model features.
    """
    settings = model_settings() if settings is None else settings
    single = isinstance(log, (dict, pd.Series))
    frame = pd.DataFrame([log]) if single else log
    encoded = frame[['id', 'time_of_day']].copy()
    for field, categories in settings['categories'].items():
        values = frame[field].fillna('NONE').replace({'None': 'NONE'})
        values = values.where(values.isin(categories), 'UNKNOWN')
        for value in categories:
            encoded[f'{field}={value}'] = values.eq(value).astype(np.float32)
    return encoded.iloc[0].to_dict() if single else encoded


def _confirmed_zone(logs, checkpoint):
    """Return the latest observed ENTER zone, with the baseline's Den fallback."""
    entries = logs.loc[(logs['_minutes'] <= checkpoint)
                       & logs.event_name.isin(EVENTS[:8]) & logs.zone.isin(ZONES)]
    return entries.zone.iloc[-1] if not entries.empty else 'Den'


def day_label(day):
    """Return confirmed zones at eight checkpoints; these are not shifted targets."""
    _, logs = _day_tables(day)
    return [_confirmed_zone(logs, t) for t in CHECKPOINT_MINUTES]


def my_day_to_entry(day, settings=None):
    """Return eight cumulative route/log DataFrames using minutes since 05:00.

    PNG bytes remain in route rows. Logs include encoded categories and id
    metadata. The model tensor builder excludes id and pads these histories.
    """
    routes, logs = _day_tables(day)
    route_entries, log_entries = [], []
    for checkpoint in CHECKPOINT_MINUTES:
        visible = logs.loc[logs['_minutes'] <= checkpoint]
        encoded = one_hot_encode(visible, settings)
        encoded['time_of_day'] = visible['_minutes']
        route_entries.append(routes.loc[routes['_minutes'] <= checkpoint].drop(
            columns='_minutes').reset_index(drop=True))
        log_entries.append(encoded.reset_index(drop=True))
    return route_entries, log_entries


def _checkpoint_minutes(checkpoint):
    """Resolve an HH:MM[:SS] clock or numeric minutes since 05:00."""
    if isinstance(checkpoint, str):
        parts = checkpoint.split(':')
        if len(parts) == 2:
            checkpoint += ':00'
        minutes = float(pd.to_timedelta(checkpoint) / pd.Timedelta(minutes=1))
        minutes = minutes - 300 if minutes >= 480 else minutes + 1140
    else:
        minutes = float(checkpoint)
    if minutes not in CHECKPOINT_MINUTES[:-1]:
        raise ValueError('Predict at 08:00 through next-day 02:00; 05:00 has no next checkpoint')
    return minutes


def _clock(minutes):
    """Format simulated minutes since 05:00 as an HH:MM clock."""
    total = int(minutes + 300) % 1440
    return f'{total // 60:02d}:{total % 60:02d}'


def _examples(day, settings, checkpoint=None):
    """Decode each visible report once and form causal fixed-size CPU examples."""
    training = checkpoint is None
    routes, logs = _day_tables(day, full=training)
    checkpoints = CHECKPOINT_MINUTES[:-1] if training else [_checkpoint_minutes(checkpoint)]
    latest = max(checkpoints)
    visible_routes = routes.loc[routes['_minutes'] <= latest]
    if len(visible_routes) != CHECKPOINT_MINUTES.index(int(latest)) + 1:
        raise ValueError('Missing a report at or before the requested checkpoint')
    images = [process_image(blob, settings) for blob in visible_routes.image]
    encoded = one_hot_encode(logs, settings)
    numerical = encoded[settings['feature_columns']].to_numpy(dtype=np.float32)
    examples = []
    for time in checkpoints:
        route_count = int((visible_routes['_minutes'] <= time).sum())
        selected = logs['_minutes'].le(time).to_numpy()
        count = int(selected.sum())
        if count > settings['max_events']:
            raise ValueError(f'Day {int(routes.day_index.iloc[0])}: {count} visible events exceed '
                             f'max_events={settings["max_events"]}; increase the setting for a new model')
        route_tensor = torch.zeros((8, settings['image_size'], settings['image_size']))
        route_tensor[:route_count] = torch.stack(images[:route_count])
        log_tensor = torch.zeros((settings['max_events'], settings['log_features']))
        if count:
            log_tensor[:count, :35] = torch.from_numpy(numerical[selected])
            log_tensor[:count, 35] = torch.tensor(logs.loc[selected, '_minutes'].to_numpy(
                dtype=np.float32) / 1440)
            log_tensor[:count, 36] = 1
        mask = torch.zeros(8)
        mask[:route_count] = 1
        example = dict(image=route_tensor, logs=log_tensor, report_mask=mask,
                       checkpoint_time=torch.tensor([time / 1440], dtype=torch.float32),
                       day_id=int(routes.day_index.iloc[0]), checkpoint=_clock(time),
                       checkpoint_minutes=int(time), target_time=_clock(time + 180),
                       target_minutes=int(time + 180), current_zone=_confirmed_zone(logs, time))
        if training:
            zone = _confirmed_zone(logs, time + 180)
            example.update(target=torch.tensor(settings['zones'].index(zone), dtype=torch.long),
                           target_zone=zone)
        examples.append(example)
    return examples


def make_day_examples(day, settings=None):
    """Build seven examples: visible data at checkpoint k targets the zone at k+1."""
    return _examples(day, model_settings() if settings is None else settings)


def prepare_ai_batch(days, settings):
    """Build CPU tensors for one bounded batch of loaded days."""
    return [example for day in days for example in make_day_examples(day, settings)]


class CNN(nn.Module):
    """Encode eight ordered, padded route channels into a learned embedding."""

    def __init__(self, embedding_dim=64):
        """Create a route encoder independent of the input image dimensions."""
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                                      nn.Linear(16 * 4 * 4, embedding_dim), nn.ReLU())

    def forward(self, image):
        """Encode a float image tensor shaped (batch, 8, height, width)."""
        return self.features(image)


class SimpleNN(nn.Module):
    """Encode an ordered padded log history with a fixed-size MLP."""

    def __init__(self, input_dim, hidden_dim=128, output_dim=64):
        """Create the log embedding branch."""
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, output_dim), nn.ReLU())

    def forward(self, logs):
        """Encode the complete padded visible log history."""
        return self.net(logs)


class JoinedNN(nn.Module):
    """Predict eight next-checkpoint zone logits from route and log embeddings."""

    def __init__(self, settings):
        """Build both trainable branches and their shared classification head."""
        super().__init__()
        dim = settings['embedding_dim']
        self.cnn = CNN(dim)
        self.standard = SimpleNN(settings['max_events'] * settings['log_features'], 128, dim)
        self.net = nn.Sequential(nn.Linear(dim * 2 + 9, 128), nn.ReLU(),
                                 nn.Linear(128, len(settings['zones'])))

    def forward(self, image, logs, report_mask, checkpoint_time):
        """Return (batch, 8) raw scores for cross-entropy or probability conversion."""
        joined = torch.cat([self.cnn(image), self.standard(logs), report_mask, checkpoint_time], dim=1)
        return self.net(joined)


def select_device(requested='auto'):
    """Prefer CUDA, then MPS, then CPU; unavailable requested GPUs fall back to CPU."""
    if str(requested) not in ['auto', 'cuda', 'mps', 'cpu']:
        raise ValueError('device must be auto, cuda, mps, or cpu')
    if requested in ['auto', 'cuda'] and torch.cuda.is_available():
        return torch.device('cuda')
    if requested in ['auto', 'mps'] and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def create_model(settings=None, learning_rate=0.001, device='auto'):
    """Create the complete joined model and an Adam optimizer for both branches."""
    settings = model_settings() if settings is None else settings
    if learning_rate <= 0:
        raise ValueError('learning_rate must be positive')
    model = JoinedNN(settings).to(select_device(device))
    return model, torch.optim.Adam(model.parameters(), lr=learning_rate)


def _positive(**values):
    """Reject invalid batch sizes and epoch counts before reading or training."""
    for name, value in values.items():
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f'{name} must be a positive integer')


def _day_ids(source_path, day_ids):
    """Resolve a nonempty, distinct selection of split-local day IDs."""
    ids = get_day_ids(source_path) if day_ids is None else [int(i) for i in day_ids]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Supply a nonempty selection of distinct day IDs')
    return ids


def _inputs(examples, device):
    """Stack an active minibatch and transfer only its input tensors to the device."""
    return [torch.stack([example[key] for example in examples]).to(device)
            for key in ['image', 'logs', 'report_mask', 'checkpoint_time']]


def run_ai_batch(model, examples, settings, optimizer=None, batch_size=16):
    """Train/evaluate tensor minibatches, returning one result row per prediction."""
    _positive(batch_size=batch_size)
    training = optimizer is not None
    was_training = model.training
    device = next(model.parameters()).device
    results = []
    try:
        model.train(training)
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            target = torch.stack([example['target'] for example in batch]).to(device)
            with torch.set_grad_enabled(training):
                scores = model(*_inputs(batch, device))
                losses = F.cross_entropy(scores, target, reduction='none')
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    losses.mean().backward()
                    optimizer.step()
            predictions = scores.detach().argmax(dim=1).cpu().tolist()
            loss_values = losses.detach().cpu().tolist()
            for example, prediction, loss in zip(batch, predictions, loss_values):
                row = {key: example[key] for key in ['day_id', 'checkpoint', 'checkpoint_minutes',
                       'target_time', 'target_minutes', 'target_zone', 'current_zone']}
                row.update(predicted_zone=settings['zones'][prediction], loss=loss,
                           correct=settings['zones'][prediction] == example['target_zone'])
                results.append(row)
    finally:
        model.train(was_training)
    return pd.DataFrame(results)


def summarize_results(results):
    """Return prediction-weighted overall and chronological per-checkpoint metrics."""
    overall = pd.DataFrame([dict(predictions=len(results), loss=results.loss.mean(),
                                 accuracy=results.correct.mean())])
    by_time = results.groupby(['checkpoint_minutes', 'checkpoint'], sort=True).agg(
        predictions=('correct', 'size'), loss=('loss', 'mean'), accuracy=('correct', 'mean')
    ).reset_index()
    return overall, by_time


def _random_state():
    """Capture generator state using only types accepted by weights_only loading."""
    numpy_state = np.random.get_state()
    state = dict(python=random.getstate(), torch=torch.get_rng_state(),
                 numpy=[numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]])
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state['mps'] = torch.mps.get_rng_state()
    return state


def _restore_random_state(state):
    """Restore saved CPU and available accelerator generator states."""
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    value = state['numpy']
    np.random.set_state((value[0], np.array(value[1], dtype=np.uint32), *value[2:]))
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    if 'mps' in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state['mps'])


def save_checkpoint(path, model, optimizer, settings, progress):
    """Atomically save the complete training state without modifying other checkpoints."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(dict(format_version=FORMAT_VERSION, model=model.state_dict(),
                    optimizer=optimizer.state_dict(), settings=settings, progress=progress,
                    random_state=_random_state()), temporary)
    temporary.replace(path)


def load_checkpoint(path, device='auto'):
    """Restore (model, optimizer, settings, progress), including RNG and Adam state."""
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('format_version') != FORMAT_VERSION:
        raise ValueError('Unsupported CNN checkpoint format')
    settings = saved['settings']
    optimizer_state = saved['optimizer']
    model, optimizer = create_model(settings, optimizer_state['param_groups'][0]['lr'], device)
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(optimizer_state)
    target_device = next(model.parameters()).device
    for state in optimizer.state.values():
        for key in ['exp_avg', 'exp_avg_sq', 'max_exp_avg_sq']:
            if key in state:
                state[key] = state[key].to(target_device)
    _restore_random_state(saved['random_state'])
    return model, optimizer, settings, saved['progress']


def train_pipeline(source_path=TRAIN_PATH, checkpoint_path=None, *, day_ids=None, epochs=1,
                   day_batch_size=16, batch_size=16, learning_rate=0.001, settings=None,
                   resume='auto', overwrite=False, device='auto', seed=7):
    """Train day batches and resume automatically when the CNN checkpoint exists.

    epochs is the total desired count. Resume requires identical source, day
    selection, and batch sizes. Explicit fresh training refuses to replace an
    existing checkpoint unless overwrite=True. Return model, optimizer,
    settings, and progress. An interrupted day batch is repeated from disk.
    """
    _positive(epochs=epochs, day_batch_size=day_batch_size, batch_size=batch_size)
    if resume not in ['auto', True, False]:
        raise ValueError('resume must be auto, True, or False')
    path = Path(checkpoint_path) if checkpoint_path is not None else ROOT / 'SimpleCNN/checkpoints/cnn.pt'
    source = str(Path(source_path).resolve())
    ids = _day_ids(source, day_ids)
    continuing = path.exists() if resume == 'auto' else resume
    if continuing:
        model, optimizer, saved_settings, progress = load_checkpoint(path, device)
        if settings is not None and settings != saved_settings:
            raise ValueError('Resume must use the saved model/preprocessing settings')
        settings = saved_settings
        for field, expected in dict(source_path=source, day_ids=ids,
                                    day_batch_size=day_batch_size, batch_size=batch_size).items():
            if progress[field] != expected:
                raise ValueError(f'Resume must use the saved {field}')
    else:
        if path.exists() and not overwrite:
            raise FileExistsError('Checkpoint exists; use resume or explicitly set overwrite=True')
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        settings = model_settings() if settings is None else settings
        model, optimizer = create_model(settings, learning_rate, device)
        progress = dict(source_path=source, day_ids=ids, day_batch_size=day_batch_size,
                        batch_size=batch_size, next_epoch=0, next_day_offset=0, history=[])
    print('Training on:', next(model.parameters()).device)
    model.train()
    for epoch in range(progress['next_epoch'], epochs):
        for offset in range(progress['next_day_offset'], len(ids), day_batch_size):
            days = ids[offset:offset + day_batch_size]
            examples = prepare_ai_batch(load_day_batch(days, source), settings)
            results = run_ai_batch(model, examples, settings, optimizer, batch_size)
            overall, _ = summarize_results(results)
            progress['history'].append(dict(epoch=epoch + 1, first_day=days[0], last_day=days[-1],
                                            **overall.iloc[0].to_dict()))
            next_offset = offset + len(days)
            progress['next_epoch'] = epoch + int(next_offset == len(ids))
            progress['next_day_offset'] = 0 if next_offset == len(ids) else next_offset
            save_checkpoint(path, model, optimizer, settings, progress)
            print(f'Epoch {epoch + 1}, days {days[0]}–{days[-1]}: '
                  f'loss={overall.loss.iloc[0]:.4f}, accuracy={overall.accuracy.iloc[0]:.1%}')
            del examples
    return model, optimizer, settings, progress


def evaluate_pipeline(model, settings, source_path, *, day_ids=None, day_batch_size=16, batch_size=16):
    """Evaluate bounded day batches without altering weights, optimizer, or training mode."""
    _positive(day_batch_size=day_batch_size, batch_size=batch_size)
    ids = _day_ids(source_path, day_ids)
    batches = []
    for offset in range(0, len(ids), day_batch_size):
        examples = prepare_ai_batch(load_day_batch(ids[offset:offset + day_batch_size], source_path), settings)
        batches.append(run_ai_batch(model, examples, settings, batch_size=batch_size))
        del examples
    predictions = pd.concat(batches, ignore_index=True)
    overall, by_time = summarize_results(predictions)
    return predictions, overall, by_time


def validate_pipeline(model, settings, source_path=VAL_PATH, **kwargs):
    """Return validation predictions, overall metrics, and per-checkpoint metrics."""
    return evaluate_pipeline(model, settings, source_path, **kwargs)


def test_pipeline(model, settings, source_path=TEST_PATH, **kwargs):
    """Return test predictions, overall metrics, and per-checkpoint metrics."""
    return evaluate_pipeline(model, settings, source_path, **kwargs)


def predict_pipeline(model, settings, day, checkpoint):
    """Predict from visible reports/logs with no future data or labels required.

    checkpoint accepts HH:MM[:SS] or minutes since starting-day 05:00. The input
    may contain the full day or just the cumulative visible prefix. Return one
    row with the predicted zone, confidence, and one probability per zone.
    """
    examples = _examples(day, settings, checkpoint=checkpoint)
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            probabilities = model(*_inputs(examples, next(model.parameters()).device)).softmax(dim=1)[0].cpu()
    finally:
        model.train(was_training)
    example = examples[0]
    row = {key: example[key] for key in ['day_id', 'checkpoint', 'checkpoint_minutes', 'target_time', 'target_minutes']}
    row.update(predicted_zone=settings['zones'][int(probabilities.argmax())], confidence=float(probabilities.max()))
    row.update({f'probability_{zone}': float(p) for zone, p in zip(settings['zones'], probabilities)})
    return pd.DataFrame([row])
