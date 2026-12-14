"""Minimal PNG-only next-zone CNN. Logs supply labels, never model inputs."""

from contextlib import closing
from pathlib import Path
import math
import random

import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from SimpleCNN.helpers import (
    ROOT, TRAIN_PATH, VAL_PATH, TEST_PATH, ZONES, _connect,
    black_out, process_image, select_device, turn_into_image,
)


CHECKPOINT_PATH = ROOT / 'archive/CNNonly/checkpoints/cnn_only.pt'
TRAINING_PATH = ROOT / 'archive/CNNonly/checkpoints/cnn_only_training.pt'


def model_settings(image_size=128, threshold=200):
    """Use the same white-path preprocessing and class order as SimpleCNN."""
    if not isinstance(image_size, int) or image_size < 4:
        raise ValueError('image_size must be an integer >= 4')
    if not 0 <= threshold <= 255:
        raise ValueError('threshold must be between 0 and 255')
    return dict(image_size=image_size, threshold=threshold, zones=list(ZONES))


def get_day_ids(source_path=TRAIN_PATH):
    """Return split-local day IDs without reading images or combining splits."""
    with closing(_connect(source_path)) as connection:
        return [row[0] for row in connection.execute(
            'SELECT DISTINCT day_index FROM images ORDER BY day_index')]


def get_day(day, source_path=TRAIN_PATH):
    """Load eight PNGs and checkpoint labels; no log features are returned.

    Labels use the last ENTER zone at or before each report timestamp, defaulting
    to Den. Full timestamps preserve ordering across midnight.
    """
    with closing(_connect(source_path)) as connection:
        return pd.read_sql_query("""
            SELECT i.day_index AS day_id, i.report_index, i.date, i.time_of_day,
                   i.image, coalesce((
                       SELECT l.zone FROM logs l
                       WHERE l.day_index=i.day_index
                       AND substr(l.event_name,1,6)='ENTER_' AND l.zone IS NOT NULL
                       AND (l.date,l.time_of_day) <= (i.date,i.time_of_day)
                       ORDER BY l.date DESC,l.time_of_day DESC,l.id DESC LIMIT 1
                   ),'Den') AS zone
            FROM images i WHERE i.day_index=? ORDER BY i.report_index
        """, connection, params=(int(day),))


def make_day_examples(day, settings=None):
    """Pair PNG k with label k+1; the last PNG is never a forecast input."""
    settings = model_settings() if settings is None else settings
    day = day.sort_values('report_index').reset_index(drop=True)
    timestamps = pd.to_datetime(day['date'] + ' ' + day['time_of_day'])
    clocks = ['08:00:00', '11:00:00', '14:00:00', '17:00:00',
              '20:00:00', '23:00:00', '02:00:00', '05:00:00']
    if (len(day) != 8 or day.day_id.nunique() != 1
            or day.report_index.nunique() != 8 or day.time_of_day.tolist() != clocks
            or not timestamps.diff().iloc[1:].eq(pd.Timedelta(hours=3)).all()):
        raise ValueError('Expected eight ordered reports from 08:00 through next-day 05:00')
    examples = []
    for i in range(7):
        current, target = day.iloc[i], day.iloc[i + 1]
        examples.append(dict(
            image=process_image(current.image, settings).unsqueeze(0),
            target=torch.tensor(settings['zones'].index(target.zone), dtype=torch.long),
            day_id=int(current.day_id), checkpoint=current.time_of_day[:5],
            checkpoint_minutes=(i + 1) * 180, target_time=target.time_of_day[:5],
            target_zone=target.zone,
        ))
    return examples


class CNN(nn.Module):
    """Two convolutions and one linear head; forward accepts only an image."""

    def __init__(self, classes=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(16 * 4 * 4, classes),
        )

    def forward(self, image):
        """Map (batch, 1, height, width) path masks to eight zone logits."""
        return self.net(image)


def create_model(settings=None, learning_rate=0.001, device='auto'):
    """Create the small CNN and Adam optimizer."""
    if learning_rate <= 0:
        raise ValueError('learning_rate must be positive')
    settings = model_settings() if settings is None else settings
    model = CNN(len(settings['zones'])).to(select_device(device))
    return model, torch.optim.Adam(model.parameters(), lr=learning_rate)


def _positive(**values):
    for name, value in values.items():
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f'{name} must be a positive integer')


def _day_ids(source_path, day_ids):
    ids = get_day_ids(source_path) if day_ids is None else [int(i) for i in day_ids]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Supply nonempty, distinct day IDs')
    return ids


def run_ai_batch(model, examples, settings, optimizer=None, batch_size=16):
    """Train or score minibatches; only image tensors are passed to the CNN."""
    _positive(batch_size=batch_size)
    was_training = model.training
    device = next(model.parameters()).device
    rows = []
    try:
        model.train(optimizer is not None)
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            images = torch.stack([e['image'] for e in batch]).to(device)
            targets = torch.stack([e['target'] for e in batch]).to(device)
            with torch.set_grad_enabled(optimizer is not None):
                logits = model(images)
                losses = F.cross_entropy(logits, targets, reduction='none')
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    losses.mean().backward()
                    optimizer.step()
            probabilities = logits.detach().softmax(dim=1).cpu()
            for example, probs, loss in zip(batch, probabilities, losses.detach().cpu()):
                zone = settings['zones'][int(probs.argmax())]
                row = {k: example[k] for k in ['day_id', 'checkpoint', 'checkpoint_minutes',
                                               'target_time', 'target_zone']}
                row.update(predicted_zone=zone, correct=zone == example['target_zone'],
                           loss=float(loss))
                row.update({f'probability_{z}': float(p) for z, p in zip(settings['zones'], probs)})
                rows.append(row)
    finally:
        model.train(was_training)
    return pd.DataFrame(rows)


def summarize_results(results):
    """Return overall and chronological per-checkpoint accuracy and log loss."""
    overall = pd.DataFrame([dict(predictions=len(results), loss=results.loss.mean(),
                                 accuracy=results.correct.mean())])
    by_time = results.groupby(['checkpoint_minutes', 'checkpoint'], sort=True).agg(
        predictions=('correct', 'size'), loss=('loss', 'mean'), accuracy=('correct', 'mean')
    ).reset_index()
    return overall, by_time


def _run_split(model, settings, source_path, ids, day_batch_size, batch_size, optimizer=None):
    _positive(day_batch_size=day_batch_size, batch_size=batch_size)
    results = []
    for offset in range(0, len(ids), day_batch_size):
        examples = [e for day in ids[offset:offset + day_batch_size]
                    for e in make_day_examples(get_day(day, source_path), settings)]
        results.append(run_ai_batch(model, examples, settings, optimizer, batch_size))
    return pd.concat(results, ignore_index=True)


def evaluate_pipeline(model, settings, source_path, *, day_ids=None, day_batch_size=16, batch_size=16):
    """Score one split in bounded CPU day batches without changing model weights."""
    predictions = _run_split(model, settings, source_path, _day_ids(source_path, day_ids),
                             day_batch_size, batch_size)
    overall, by_time = summarize_results(predictions)
    return predictions, overall, by_time


def validate_pipeline(model, settings, source_path=VAL_PATH, **kwargs):
    """Evaluate the same validation database used by SimpleCNN."""
    return evaluate_pipeline(model, settings, source_path, **kwargs)


def test_pipeline(model, settings, source_path=TEST_PATH, **kwargs):
    """Evaluate the held-out test database; never used for checkpoint selection."""
    return evaluate_pipeline(model, settings, source_path, **kwargs)


def save_checkpoint(path, model, optimizer, settings, progress):
    """Save weights, Adam state, preprocessing, and epoch progress atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(dict(format='png-only-cnn-v1', model=model.state_dict(),
                    optimizer=optimizer.state_dict(), settings=settings, progress=progress), temporary)
    temporary.replace(path)


def load_checkpoint(path=CHECKPOINT_PATH, device='auto'):
    """Restore the PNG-only model and its saved training settings."""
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('format') != 'png-only-cnn-v1':
        raise ValueError('Expected a PNG-only CNN checkpoint')
    model, optimizer = create_model(saved['settings'], saved['optimizer']['param_groups'][0]['lr'], device)
    model.load_state_dict(saved['model'])
    optimizer.load_state_dict(saved['optimizer'])
    return model, optimizer, saved['settings'], saved['progress']


def _update_accuracy_patience(progress, accuracy, min_delta):
    """Use the GRU's last-qualifying-score rule, applied to accuracy gains."""
    if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError('Validation accuracy must be finite and between 0 and 1')
    reference = progress.get('plateau_accuracy')
    if reference is None or (accuracy > reference and accuracy >= reference + min_delta):
        progress['plateau_accuracy'] = accuracy
        progress['bad_epochs'] = 0
    else:
        progress['bad_epochs'] += 1


def train_pipeline(source_path=TRAIN_PATH, checkpoint_path=CHECKPOINT_PATH, *,
                   validation_path=VAL_PATH, training_path=TRAINING_PATH,
                   day_ids=None, validation_day_ids=None, epochs=25, day_batch_size=16,
                   batch_size=16, learning_rate=0.001, settings=None, device='auto',
                   seed=7, resume='auto', overwrite=False, min_delta=0.001, patience=5):
    """Train on PNG/label pairs and keep the lowest-validation-loss checkpoint.

    epochs is the total desired count, capped at 25. Like Guram_improved's GRU,
    count patience from the last qualifying score, allowing smaller gains to
    accumulate. Here the monitored score is validation accuracy: stop after
    patience epochs without at least min_delta improvement. Accuracy is a
    fraction, so 0.001 means 0.1 percentage points. Checkpoint selection remains
    based on validation loss, with accuracy breaking ties.
    The separate training checkpoint resumes
    from the last completed epoch; interrupted epochs are repeated. Validation
    selects weights; test data is never read here. Return the final training state.
    """
    _positive(epochs=epochs, day_batch_size=day_batch_size, batch_size=batch_size, patience=patience)
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError('min_delta must be finite and nonnegative')
    epochs = min(epochs, 25)
    if resume not in ['auto', True, False]:
        raise ValueError('resume must be auto, True, or False')
    best_path, last_path = Path(checkpoint_path), Path(training_path)
    if best_path.resolve() == last_path.resolve():
        raise ValueError('Use separate best and training checkpoint paths')
    ids = _day_ids(source_path, day_ids)
    val_ids = _day_ids(validation_path, validation_day_ids)
    config = dict(source_path=str(Path(source_path).resolve()), day_ids=ids,
                  validation_path=str(Path(validation_path).resolve()), validation_day_ids=val_ids,
                  checkpoint_path=str(best_path.resolve()), day_batch_size=day_batch_size,
                  batch_size=batch_size, seed=seed)
    continuing = last_path.exists() if resume == 'auto' else resume
    if continuing:
        model, optimizer, saved_settings, progress = load_checkpoint(last_path, device)
        if progress['config'] != config or (settings is not None and settings != saved_settings):
            raise ValueError('Resume requires the same splits, day IDs, settings, paths, seed, and batch sizes')
        settings = saved_settings
    else:
        if not overwrite and (best_path.exists() or last_path.exists()):
            raise FileExistsError('Checkpoint exists; resume or use a new path')
        torch.manual_seed(seed)
        settings = model_settings() if settings is None else settings
        model, optimizer = create_model(settings, learning_rate, device)
        progress = dict(config=config, completed_epochs=0, best_loss=float('inf'), history=[])
    print('Training on:', next(model.parameters()).device)
    # Older checkpoints retain their training history. Initialize the new policy
    # from that history without replacing their saved weights or optimizer.
    if (progress.get('early_stopping_policy') != 'accuracy-patience-v1'
            or progress.get('min_delta') != min_delta):
        progress.update(plateau_accuracy=None, bad_epochs=0)
        for entry in progress['history']:
            _update_accuracy_patience(progress, entry['val_accuracy'], min_delta)
    progress.update(min_delta=min_delta, patience=patience,
                    early_stopping_policy='accuracy-patience-v1')
    progress['stopped_early'] = progress['bad_epochs'] >= patience
    progress.setdefault('best_accuracy', next((entry['val_accuracy'] for entry in progress['history']
                                             if entry['epoch'] == progress.get('best_epoch')), -1.0))
    if progress['stopped_early']:
        print('Training already reached early-stopping patience; use new checkpoint paths for a fresh run.')
        return model, optimizer, settings, progress
    for epoch in range(progress['completed_epochs'], epochs):
        shuffled = ids.copy()
        random.Random(seed + epoch).shuffle(shuffled)
        train_rows = _run_split(model, settings, source_path, shuffled,
                                day_batch_size, batch_size, optimizer)
        _, val_summary, _ = validate_pipeline(
            model, settings, validation_path, day_ids=val_ids,
            day_batch_size=day_batch_size, batch_size=batch_size)
        val_loss = float(val_summary.loss.iloc[0])
        val_accuracy = float(val_summary.accuracy.iloc[0])
        if not math.isfinite(val_loss):
            raise ValueError('Validation loss must be finite')
        _update_accuracy_patience(progress, val_accuracy, min_delta)
        progress['stopped_early'] = progress['bad_epochs'] >= patience
        progress['completed_epochs'] = epoch + 1
        progress['history'].append(dict(epoch=epoch + 1, train_loss=float(train_rows.loss.mean()),
            train_accuracy=float(train_rows.correct.mean()), val_loss=val_loss,
            val_accuracy=val_accuracy))
        if (val_loss < progress['best_loss']
                or (val_loss == progress['best_loss'] and val_accuracy > progress['best_accuracy'])):
            progress['best_loss'] = val_loss
            progress['best_accuracy'] = val_accuracy
            progress['best_epoch'] = epoch + 1
            save_checkpoint(best_path, model, optimizer, settings, progress)
        save_checkpoint(last_path, model, optimizer, settings, progress)
        print(f'Epoch {epoch + 1}: train loss={train_rows.loss.mean():.4f}, '
              f'validation loss={val_loss:.4f}, accuracy={val_accuracy:.2%}')
        if progress['stopped_early']:
            print(f'Early stopping: {patience} epochs without validation accuracy '
                  f'improving by at least {min_delta} from the last qualifying score.')
            break
    return model, optimizer, settings, progress


def predict_pipeline(model, settings, png):
    """Predict the next zone from PNG bytes or a PNG path, without labels/logs."""
    blob = Path(png).read_bytes() if isinstance(png, (str, Path)) else png
    image = process_image(blob, settings)[None, None].to(next(model.parameters()).device)
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            probabilities = model(image).softmax(dim=1)[0].cpu()
    finally:
        model.train(was_training)
    row = dict(predicted_zone=settings['zones'][int(probabilities.argmax())],
               confidence=float(probabilities.max()))
    row.update({f'probability_{z}': float(p) for z, p in zip(settings['zones'], probabilities)})
    return pd.DataFrame([row])
