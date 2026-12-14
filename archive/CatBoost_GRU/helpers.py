"""Use the CatBoost feature rows as a causal sequence for an eight-zone GRU."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from lionsim.io_utils import atomic_output
from archive.Shallow_baseline.helpers import (
    CATEGORICAL_FEATURES, FEATURE_COLUMNS, load_examples, make_features,
)
from archive.tools.forecast_data import (
    CHECKPOINTS_PER_DAY, ROOT, TEST_PATH, TRAIN_PATH, VAL_PATH, ZONES,
    get_ai_input, summarize_results,
)


CHECKPOINT_PATH = ROOT / 'archive/CatBoost_GRU/checkpoints/tabular_gru.pt'
NUMERIC_FEATURES = [column for column in FEATURE_COLUMNS if column not in CATEGORICAL_FEATURES]
FORMAT_VERSION = 1


def model_settings(hidden_size=64, dropout=0.1, learning_rate=0.001, batch_size=64,
                   seed=7, patience=8):
    """Keep the network and training settings together."""
    return dict(hidden_size=hidden_size, dropout=dropout, learning_rate=learning_rate,
                batch_size=batch_size, seed=seed, patience=patience)


def select_device(device):
    if device != 'auto':
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def fit_encoder(rows):
    """Learn scaling and category vocabularies from training rows only."""
    numbers = rows[NUMERIC_FEATURES].replace([np.inf, -np.inf], np.nan)
    categories = {
        column: sorted(rows[column].fillna('').unique().tolist())
        for column in CATEGORICAL_FEATURES
    }
    return dict(
        mean=numbers.mean().fillna(0).tolist(),
        scale=numbers.std(ddof=0).replace(0, 1).fillna(1).tolist(),
        categories=categories,
    )


def encode_features(rows, encoder):
    """Encode the shared columns and mark an unavailable GPS fix."""
    numbers = rows[NUMERIC_FEATURES].to_numpy(dtype=np.float32)
    scaled = (numbers - np.asarray(encoder['mean'])) / np.asarray(encoder['scale'])
    columns = [np.where(np.isfinite(scaled), scaled, 0)]
    for column in CATEGORICAL_FEATURES:
        values = rows[column].fillna('').to_numpy()
        # A category unseen in training produces zeros in this group of columns.
        columns.append(values[:, None] == np.asarray(encoder['categories'][column]))
    has_fix = np.isfinite(rows[['fix_x', 'fix_y']].to_numpy(dtype=np.float32)).all(axis=1)
    columns.append(has_fix[:, None])
    return torch.from_numpy(np.concatenate(columns, axis=1).astype(np.float32))


def prepare_days(rows, encoder):
    """Pack complete, sorted days so the GRU state resets between days."""
    rows = rows.sort_values(['day_id', 'checkpoint'], kind='stable').reset_index(drop=True)
    if not rows.groupby('day_id')['checkpoint'].nunique().eq(CHECKPOINTS_PER_DAY).all():
        raise ValueError('Each day must have seven distinct forecast reports')
    if rows.duplicated(['day_id', 'checkpoint']).any():
        raise ValueError('Repeated forecast report in a day')
    values = encode_features(rows, encoder)
    targets = torch.tensor([ZONES.index(zone) for zone in rows['target_zone']], dtype=torch.long)
    day_values = values.reshape(-1, CHECKPOINTS_PER_DAY, values.shape[-1])
    day_targets = targets.reshape(-1, CHECKPOINTS_PER_DAY)
    return rows, day_values, day_targets


class TabularGRU(nn.Module):
    """Read one feature row at a time and score all zones after each report."""

    def __init__(self, encoder, settings):
        super().__init__()
        self.encoder = encoder
        self.settings = settings
        width = len(NUMERIC_FEATURES) + sum(map(len, encoder['categories'].values())) + 1
        self.gru = nn.GRU(width, settings['hidden_size'], batch_first=True)
        self.dropout = nn.Dropout(settings['dropout'])
        self.head = nn.Linear(settings['hidden_size'], len(ZONES))

    def forward(self, values):
        states, _ = self.gru(values)
        return self.head(self.dropout(states))


def train_pipeline(source_path=TRAIN_PATH, fixes=None, *, val_path=VAL_PATH, val_fixes=None,
                   day_ids=None, val_day_ids=None, settings=None, epochs=40,
                   device='cpu', checkpoint_path=None):
    """Fit on training days and select the checkpoint using validation log loss."""
    settings = model_settings() if settings is None else settings
    if epochs < 1 or settings['batch_size'] < 1 or settings['patience'] < 1:
        raise ValueError('Epochs, batch size, and patience must be positive')
    device = select_device(device)
    torch.manual_seed(settings['seed'])
    train_rows = load_examples(source_path, fixes, day_ids=day_ids)
    val_rows = load_examples(val_path, val_fixes, day_ids=val_day_ids)
    encoder = fit_encoder(train_rows)
    _, train_values, train_targets = prepare_days(train_rows, encoder)
    _, val_values, val_targets = prepare_days(val_rows, encoder)
    val_values, val_targets = val_values.to(device), val_targets.to(device)
    batches = DataLoader(
        TensorDataset(train_values, train_targets), batch_size=settings['batch_size'],
        shuffle=True, generator=torch.Generator().manual_seed(settings['seed']),
    )
    model = TabularGRU(encoder, settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'])
    best_loss, best_epoch, best_weights = float('inf'), 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for values, targets in batches:
            optimizer.zero_grad()
            logits = model(values.to(device)).flatten(0, 1)
            targets = targets.to(device).flatten()
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * targets.numel()

        model.eval()
        with torch.no_grad():
            logits = model(val_values).flatten(0, 1)
            labels = val_targets.flatten()
            val_loss = F.cross_entropy(logits, labels).item()
            val_accuracy = (logits.argmax(dim=-1) == labels).float().mean().item()
        if not np.isfinite(val_loss):
            raise RuntimeError(f'Validation loss became non-finite at epoch {epoch}')
        train_loss = total_loss / train_targets.numel()
        history.append(dict(epoch=epoch, train_loss=train_loss,
                            val_loss=val_loss, val_accuracy=val_accuracy))
        print(f'Epoch {epoch:2d}  train loss {train_loss:.4f}  '
              f'val loss {val_loss:.4f}  val accuracy {val_accuracy:.2%}', flush=True)

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = deepcopy(model.state_dict())
        if epoch - best_epoch >= settings['patience']:
            break

    model.load_state_dict(best_weights)
    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, model, history, best_epoch)
    return model.eval(), pd.DataFrame(history), best_epoch


def save_checkpoint(path, model, history, best_epoch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as temporary:
        torch.save(dict(format_version=FORMAT_VERSION, weights=model.state_dict(),
                        encoder=model.encoder, settings=model.settings, zones=list(ZONES),
                        history=history, best_epoch=best_epoch), temporary)


def load_checkpoint(path=CHECKPOINT_PATH, device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['format_version'] != FORMAT_VERSION or tuple(checkpoint['zones']) != ZONES:
        raise ValueError('This checkpoint uses a different feature or zone format')
    model = TabularGRU(checkpoint['encoder'], checkpoint['settings'])
    model.load_state_dict(checkpoint['weights'])
    return model.to(select_device(device)).eval()


@torch.no_grad()
def evaluate_pipeline(model, source_path, fixes=None, *, day_ids=None):
    rows = load_examples(source_path, fixes, day_ids=day_ids)
    rows, values, targets = prepare_days(rows, model.encoder)
    device = next(model.parameters()).device
    model.eval()
    logits = model(values.to(device)).flatten(0, 1)
    loss = F.cross_entropy(logits, targets.flatten().to(device), reduction='none')
    predictions = rows[['day_id', 'checkpoint', 'target_time', 'target_zone']].copy()
    predictions['current_zone'] = rows['current']
    predictions['predicted_zone'] = np.asarray(ZONES)[logits.argmax(dim=-1).cpu().numpy()]
    predictions['loss'] = loss.cpu().numpy()
    predictions['correct'] = predictions['predicted_zone'] == predictions['target_zone']
    return predictions, *summarize_results(predictions)


def validate_pipeline(model, fixes=None, source_path=VAL_PATH, **kwargs):
    return evaluate_pipeline(model, source_path, fixes, **kwargs)


def test_pipeline(model, fixes=None, source_path=TEST_PATH, **kwargs):
    return evaluate_pipeline(model, source_path, fixes, **kwargs)


@torch.no_grad()
def predict_pipeline(model, reports, logs, checkpoint):
    """Forecast from the visible report prefix using the shared feature builder."""
    visible, logs = get_ai_input(reports, logs, checkpoint)
    if visible['day_id'].nunique() != 1 or not 1 <= len(visible) <= CHECKPOINTS_PER_DAY:
        raise ValueError('Provide a forecast report and its earlier reports from one day')
    visible = visible.sort_values('time', kind='stable')
    rows = pd.DataFrame([make_features(report, logs) for report in visible.itertuples(index=False)])
    device = next(model.parameters()).device
    values = encode_features(rows, model.encoder).unsqueeze(0).to(device)
    model.eval()
    probabilities = model(values)[0, -1].softmax(dim=-1).cpu().numpy()
    return ZONES[int(probabilities.argmax())], dict(zip(ZONES, probabilities.tolist()))
