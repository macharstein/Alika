"""Train, resume, validate, and predict using the same functions as the notebook."""

from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from lionsim.io_utils import atomic_output

from .data import make_day_input, report_gps, token_width
from .model import NextZoneModel, TrajectoryAutoencoder, synchronize
from .trajectory import TrajectoryTracker, arc_positions, image_coordinates, reconstruction_example


@dataclass(frozen=True)
class RunSettings:
    device: str = 'auto'
    batch_size: int = 16  # Days, not report rows.
    pretrain_epochs: int = 25
    train_epochs: int = 30
    freeze_epochs: int = 5
    patience: int = 5
    seed: int = 7
    learning_rate: float = 3e-4
    encoder_learning_rate: float = 1e-4
    factorized: bool = True
    waterhole_context: bool = True
    robust_gps: bool = True


@dataclass(frozen=True)
class FitResult:
    model: torch.nn.Module
    progress: dict


def select_device(requested):
    if requested == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    if requested not in {'cpu', 'mps', 'cuda'}:
        raise ValueError('Choose auto, cpu, mps or cuda')
    if (requested == 'cuda' and not torch.cuda.is_available()) or (requested == 'mps' and not torch.backends.mps.is_available()):
        raise ValueError(f'{requested} is not available on this machine')
    return torch.device(requested)


def batch_days(store, day_ids, size):
    for start in range(0, len(day_ids), size):
        yield [store.get(int(day_id)) for day_id in day_ids[start:start + size]]


def reconstruction_batch(model, days):
    samples = [reconstruction_example(frame) for day in days for frame in day.frames]
    samples = [sample for sample in samples if sample is not None]
    if not samples:
        return None, 0, 0.0
    graphs, routes = zip(*samples)
    width = max(map(len, routes))
    device = next(model.parameters()).device
    queries = torch.zeros((len(routes), width), device=device)
    targets = torch.zeros((len(routes), width, 2), device=device)
    valid = torch.zeros((len(routes), width), dtype=torch.bool, device=device)
    scales = torch.tensor([[graph.size[1] - 1, graph.size[0] - 1] for graph in graphs], device=device)
    for index, (graph, points) in enumerate(samples):
        length = len(points)
        queries[index, :length] = torch.as_tensor(arc_positions(points), device=device)
        targets[index, :length] = torch.as_tensor(image_coordinates(points, graph.size), device=device)
        valid[index, :length] = True
    errors = model(graphs, queries) - targets
    count = sum(map(len, routes))
    summed = (errors.square().sum(-1) * valid).sum()
    pixels_squared = (((errors * scales[:, None]).square().sum(-1)) * valid).sum().detach().item()
    return summed / count, count, pixels_squared


def gps_outages(days):
    """Simulate both individual missing fixes and whole-day GPS outages."""
    masked = []
    for day in days:
        if day.gps is None:
            masked.append(day)
            continue
        gps = day.gps.copy()
        if torch.rand(()).item() < 0.10:
            gps[:] = 0
        else:
            gps[(torch.rand(len(gps)) < 0.15).numpy()] = 0
        masked.append(replace(day, gps=gps))
    return masked


def classification_batch(model, days, zones):
    inputs = [day.inputs for day in days]
    if model.training and model.robust_gps:
        inputs = gps_outages(inputs)
    logits = torch.cat(model(inputs))
    labels = [zones.index(zone) for day in days for zone in day.targets]
    targets = torch.tensor(labels, dtype=torch.long, device=logits.device)
    if model.change_head is not None:
        # A stay contributes the binary stay loss. A change contributes the
        # binary change loss plus the conditional destination loss.
        loss = F.nll_loss(logits, targets)
    else:
        loss = F.cross_entropy(logits, targets)
    return loss, len(labels), (logits.detach().argmax(1) == targets).sum().item()


def configure_rng(seed, device):
    torch.manual_seed(seed)
    if device.type == 'mps':
        torch.mps.manual_seed(seed)


def read_rng(device):
    state = {'cpu': torch.get_rng_state()}
    if device.type == 'cuda':
        state['cuda'] = torch.cuda.get_rng_state(device)
    if device.type == 'mps':
        state['mps'] = torch.mps.get_rng_state()
    return state


def restore_rng(state, device):
    torch.set_rng_state(state['cpu'])
    if device.type == 'cuda' and 'cuda' in state:
        torch.cuda.set_rng_state(state['cuda'], device)
    if device.type == 'mps' and 'mps' in state:
        torch.mps.set_rng_state(state['mps'])


def save_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as temporary:
        torch.save(state, temporary)


def read_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def score_epoch(batch_metric, model, store, batch_size):
    totals = np.zeros(3)
    model.eval()
    with torch.no_grad():
        for days in batch_days(store, store.day_ids, batch_size):
            loss, count, extra = batch_metric(model, days)
            if count:
                totals += [float(loss) * count, count, extra]
    if not totals[1]:
        raise ValueError('Validation produced no eligible points or report targets')
    return float(totals[0] / totals[1]), float(totals[2] / totals[1]), int(totals[1])


def fit(model, train, val, path, settings, epochs, batch_metric, kind, options, *,
        resume=False, freeze_epochs=0, stop_after_batches=None):
    """Share the batch loop while keeping reconstruction and classification losses separate."""
    device = next(model.parameters()).device
    signature = {
        'train': train.identity, 'val': val.identity, 'kind': kind, 'options': options,
        'seed': settings.seed, 'batch_size': settings.batch_size, 'freeze_epochs': freeze_epochs,
        'patience': settings.patience, 'learning_rate': settings.learning_rate,
        'encoder_learning_rate': settings.encoder_learning_rate,
    }
    if min(settings.batch_size, settings.patience, epochs) < 1:
        raise ValueError('Batch size, patience, and epochs must be positive')
    encoder = model.encoder if kind == 'classifier' else None
    if encoder is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=0.01)
    else:
        encoder_parameters = set(encoder.parameters())
        head_parameters = [parameter for parameter in model.parameters() if parameter not in encoder_parameters]
        optimizer = torch.optim.AdamW([
            {'params': head_parameters, 'lr': settings.learning_rate},
            {'params': list(encoder.parameters()), 'lr': settings.encoder_learning_rate if freeze_epochs else settings.learning_rate},
        ], weight_decay=0.01)
    progress = {'epoch': 0, 'next_offset': 0, 'history': [], 'batches': 0,
                'bad_epochs': 0, 'best_score': None, 'train_sum': 0.0, 'train_count': 0}
    best_weights = None
    path = Path(path)
    if resume and path.exists():
        checkpoint = read_checkpoint(path)
        if checkpoint['signature'] != signature or checkpoint['zones'] != train.zones or checkpoint['categories'] != train.categories:
            raise ValueError(f'{path} was saved for different data or settings. Use its original settings or a new output directory.')
        model.load_state_dict(checkpoint['weights'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        restore_rng(checkpoint['rng'], device)
        progress, best_weights = checkpoint['progress'], checkpoint['best_weights']
    elif path.exists() and not resume:
        raise FileExistsError(f'{path} already exists. Enable resume or choose a new output directory.')

    def save():
        save_checkpoint(path, {
            'signature': signature, 'weights': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'progress': progress, 'best_weights': best_weights, 'rng': read_rng(device),
            'categories': train.categories, 'zones': train.zones,
        })

    initial_batches = progress['batches']
    while progress['epoch'] < epochs and progress['bad_epochs'] < settings.patience:
        epoch = progress['epoch']
        if encoder is not None:
            encoder.requires_grad_(epoch >= freeze_epochs)
        order = np.random.default_rng(settings.seed + epoch).permutation(train.day_ids)
        model.train()
        for offset in range(progress['next_offset'], len(order), settings.batch_size):
            days = [train.get(int(day_id)) for day_id in order[offset:offset + settings.batch_size]]
            loss, count, _ = batch_metric(model, days)
            if count:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                progress['train_sum'] += loss.detach().item() * count
                progress['train_count'] += count
            progress['next_offset'] = offset + len(days)
            progress['batches'] += 1
            save()
            if stop_after_batches is not None and progress['batches'] - initial_batches >= stop_after_batches:
                return FitResult(model, progress)
        if not progress['train_count']:
            raise ValueError('Training produced no eligible points or report targets')
        val_loss, extra, count = score_epoch(batch_metric, model, val, settings.batch_size)
        score = (extra, -val_loss) if kind == 'classifier' else (-extra, -val_loss)
        metrics = {
            'epoch': epoch + 1, 'train_loss': progress['train_sum'] / progress['train_count'],
            'val_loss': val_loss, 'validation_count': count,
        }
        if kind == 'classifier':
            metrics['val_accuracy'] = extra
        else:
            metrics['val_rmse_px'] = extra ** 0.5
        progress['history'].append(metrics)
        if progress['best_score'] is None or score > tuple(progress['best_score']):
            progress['best_score'] = score
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            progress['bad_epochs'] = 0
        elif epoch >= freeze_epochs:
            progress['bad_epochs'] += 1
        progress.update(epoch=epoch + 1, next_offset=0, train_sum=0.0, train_count=0)
        save()
        print(f'{options.get("name", kind)} epoch {epoch + 1}  {metrics}')
    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()
    return FitResult(model, progress)


def pretrain_pipeline(train, val, path, settings, *, resume=False):
    device = select_device(settings.device)
    configure_rng(settings.seed, device)
    model = TrajectoryAutoencoder().to(device)
    return fit(model, train, val, path, settings, settings.pretrain_epochs,
               reconstruction_batch, 'autoencoder', {'name': 'autoencoder'}, resume=resume)


def train_pipeline(train, val, path, settings, *, name='transformer', pretrained=None,
                   resume=False, stop_after_batches=None):
    if name not in {'transformer', 'gru', 'logs_only', 'from_scratch'}:
        raise ValueError(f'Unknown experiment {name}')
    device = select_device(settings.device)
    configure_rng(settings.seed, device)
    options = {'name': name, 'sequence_model': 'gru' if name == 'gru' else 'transformer',
               'use_route': name != 'logs_only'}
    use_gps = name != 'logs_only' and train.fixes is not None
    if use_gps and val.fixes is None:
        raise ValueError('GPS training requires observed fixes in the validation split')
    if use_gps:
        options['use_gps'] = True
    if settings.factorized:
        options['factorized'] = True
    waterhole_context = settings.waterhole_context
    robust_gps = use_gps and settings.robust_gps
    if waterhole_context:
        options['waterhole_context'] = True
    if robust_gps:
        options['robust_gps'] = True
    model = NextZoneModel(token_width(train.categories), len(train.zones),
                          options['sequence_model'], options['use_route'], zone_names=train.zones,
                          use_gps=use_gps, factorized=settings.factorized,
                          waterhole_context=waterhole_context, robust_gps=robust_gps).to(device)
    use_pretrained = pretrained is not None and name in {'transformer', 'gru'}
    if use_pretrained:
        weights = pretrained.state_dict()
        model.encoder.load_state_dict(weights)
        fingerprint = hashlib.sha256()
        for tensor in weights.values():
            fingerprint.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        options['pretrained_encoder'] = fingerprint.hexdigest()

    configure_rng(settings.seed, device)

    def classify(model, days):
        return classification_batch(model, days, train.zones)

    return fit(model, train, val, path, settings, settings.train_epochs, classify, 'classifier', options,
               resume=resume, freeze_epochs=settings.freeze_epochs if use_pretrained else 0,
               stop_after_batches=stop_after_batches)


def load_predictor(path, device='auto'):
    saved = read_checkpoint(path)
    if saved['signature']['kind'] != 'classifier' or saved['best_weights'] is None:
        raise ValueError(f'{path} does not contain a validated classifier')
    options = saved['signature']['options']
    model = NextZoneModel(token_width(saved['categories']), len(saved['zones']),
                          options['sequence_model'], options['use_route'], zone_names=saved['zones'],
                          use_gps=options.get('use_gps', False), factorized=options.get('factorized', False),
                          waterhole_context=options.get('waterhole_context', False),
                          robust_gps=options.get('robust_gps', False))
    model.load_state_dict(saved['best_weights'])
    return model.to(select_device(device)).eval(), saved['categories'], saved['zones']


def summarize_results(predictions):
    overall = pd.DataFrame([{
        'predictions': len(predictions), 'loss': predictions['loss'].mean(),
        'accuracy': predictions['correct'].mean(),
    }])
    timed = predictions.assign(clock=predictions['checkpoint'].dt.strftime('%H:%M'))
    by_checkpoint = timed.groupby('clock', sort=False).agg(
        predictions=('correct', 'size'), loss=('loss', 'mean'), accuracy=('correct', 'mean'),
    ).reset_index()
    return overall, by_checkpoint


@torch.no_grad()
def evaluate_pipeline(model, store, batch_size, *, cached=False):
    results = []
    was_training = model.training
    model.eval()
    try:
        for days in batch_days(store, store.day_ids, batch_size):
            if cached:
                outputs = []
                for day in days:
                    device = next(model.parameters()).device
                    synchronize(device)
                    before = perf_counter()
                    scores, work = model.predict_day(day.inputs, measure_updates=True)
                    synchronize(device)
                    outputs.append((scores, work, (perf_counter() - before) * 1000))
            else:
                outputs = [(scores, [], None) for scores in model([day.inputs for day in days])]
            for day, (scores, work, elapsed) in zip(days, outputs):
                labels = torch.tensor([store.zones.index(zone) for zone in day.targets], device=scores.device)
                log_probs = scores if model.change_head is not None else F.log_softmax(scores, dim=1)
                losses = F.nll_loss(log_probs, labels, reduction='none').cpu().tolist()
                current = torch.tensor([store.zones.index(zone) for zone in day.inputs.current_zones],
                                       device=scores.device)
                change_probabilities = (-torch.expm1(log_probs.gather(1, current[:, None]))).flatten().cpu().tolist()
                predicted = [store.zones[index] for index in scores.argmax(1).cpu().tolist()]
                for index, checkpoint in enumerate(day.inputs.checkpoints):
                    results.append({
                        'day_id': day.inputs.day_id, 'checkpoint': checkpoint,
                        'target_time': day.target_times[index], 'target_zone': day.targets[index],
                        'current_zone': day.inputs.current_zones[index], 'predicted_zone': predicted[index],
                        'changed_zone': day.targets[index] != day.inputs.current_zones[index],
                        'change_probability': change_probabilities[index],
                        'loss': losses[index], 'correct': predicted[index] == day.targets[index],
                        'nodes': len(day.inputs.graphs[index].nodes),
                        'refreshed_node_layers': work[index]['node_layers'] if work else None,
                        'update_ms': work[index]['update_ms'] if work else None,
                        'day_model_ms': elapsed,
                    })
    finally:
        model.train(was_training)
    predictions = pd.DataFrame(results)
    overall, by_checkpoint = summarize_results(predictions)
    return predictions, overall, by_checkpoint


def validate_pipeline(model, store, batch_size):
    return evaluate_pipeline(model, store, batch_size)


class DayPredictor:
    """Keep the image and GNN state between consecutive predictions for one day."""

    def __init__(self, model, categories, zones):
        self.model = model
        self.categories = categories
        self.zones = zones
        self.history = []
        self.reset()

    def reset(self):
        self.tracker = TrajectoryTracker()
        self.history.clear()
        self.frames = []
        self.vectors = []
        self.cache = None
        self.encoder_revision = None

    @torch.no_grad()
    def predict(self, reports, logs):
        if self.model.training:
            raise ValueError('Call model.eval() before prediction')
        visible = reports.loc[reports['report_index'] <= 7]
        rows = visible[['day_id', 'time', 'png']].itertuples(index=False, name=None)
        history = [(*row, tuple(fix)) for row, fix in zip(rows, report_gps(visible))]
        encoder = self.model.encoder
        revision = tuple((id(p), p._version, p.device) for p in encoder.parameters()) if encoder is not None else ()
        if history[:len(self.history)] != self.history or revision != self.encoder_revision:
            self.reset()
        self.encoder_revision = revision
        self.last_updates = []
        seen = len(self.history)
        try:
            for _, _, png, _ in history[seen:]:
                self.frames.append(self.tracker.update(png))
            inputs = make_day_input(reports, logs, self.frames, self.categories)
            if encoder is not None and seen < len(history):
                for graph in self.model.report_graphs(inputs)[seen:]:
                    vector, self.cache, work = encoder.encode_update(graph, self.cache)
                    self.vectors.append(vector)
                    self.last_updates.append(work)
        except Exception:
            self.reset()
            raise
        self.history = history
        vectors = torch.stack(self.vectors) if self.vectors else None
        latest = self.model([inputs], route_vectors=vectors)[0][-1:].cpu()
        return self.zones[int(latest.argmax(1).item())], latest


def predict_checkpoint(model, reports, logs, categories, zones):
    """Score the last supplied checkpoint using visible PNGs and JSON-shaped updates."""
    return DayPredictor(model, categories, zones).predict(reports, logs)
