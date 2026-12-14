"""Fit and evaluate image-only trajectory embeddings without simulator replay."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import partial
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from archive.Guram_improved.helpers import Graph, ROUTE_WIDTH, TrajectoryEncoder, select_device
from lionsim.io_utils import atomic_output, write_json
from archive.tools.forecast_data import DATA_ROOT, ROOT, ZONES, get_ai_tables, get_day_ids, get_target_zone, verify_release
from .geometry import ImageTargets, PREDICTION_QUERIES, ZONE_NAMES, labeled_images, snapshot_graph, visit_order


OUTPUTS = ROOT / 'outputs/trajectory_autoencoder'


@dataclass(frozen=True)
class Example:
    graph: Graph
    targets: ImageTargets
    next_zone: int


def load_day(day_id, database):
    reports, logs = get_ai_tables(day_id, database)
    blobs = reports['png'].iloc[:-1]
    target_times = reports['time'].iloc[1:]
    # Logs supply the separate forecast label only. The encoder and its
    # supervision use the current PNG and, for the teacher, its earlier PNGs.
    return [
        Example(graph, targets, ZONES.index(get_target_zone(logs, time)))
        for (graph, targets), time in zip(labeled_images(blobs), target_times, strict=True)
    ]


def load_split(split, *, max_days=None, seed=7, workers=1):
    database = verify_release(DATA_ROOT, split)
    day_ids = get_day_ids(database)
    if max_days is not None:
        if max_days < 1:
            raise ValueError('The day limit must be positive')
        day_ids = sorted(np.random.default_rng(seed).choice(
            day_ids, size=min(max_days, len(day_ids)), replace=False,
        ).tolist())
    print(f'{split}: extracting geometry from {len(day_ids)} days', flush=True)
    load = partial(load_day, database=database)
    if workers == 1:
        return [example for day in day_ids for example in load(day)]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        return [example for day in pool.map(load, day_ids, chunksize=4) for example in day]


class ImageAutoencoder(nn.Module):
    """Share a 96-value graph embedding between curve and feature decoders."""

    def __init__(self):
        super().__init__()
        self.confidence_thresholds = (.5, .5)
        self.encoder = TrajectoryEncoder()
        self.query = nn.Sequential(nn.Linear(ROUTE_WIDTH + 9, 128), nn.GELU(),
                                   nn.Linear(128, 128), nn.GELU())
        self.coordinates = nn.Linear(128, 2)
        self.zones = nn.Linear(128, len(ZONE_NAMES))
        self.local_roughness = nn.Linear(128, 1)
        self.coverage = nn.Linear(ROUTE_WIDTH, len(ZONES))
        self.heading = nn.Linear(ROUTE_WIDTH, 2)
        self.roughness = nn.Linear(ROUTE_WIDTH, 2)
        self.confidence = nn.Linear(ROUTE_WIDTH, 2)

    def decode_route(self, embedding, positions):
        angles = positions[..., None] * positions.new_tensor([1, 2, 4, 8]) * (2 * torch.pi)
        queries = torch.cat((positions[..., None], angles.sin(), angles.cos()), dim=-1)
        values = torch.cat((embedding[:, None].expand(-1, positions.shape[1], -1), queries), dim=-1)
        hidden = self.query(values)
        return {
            'xy': self.coordinates(hidden).sigmoid(),
            'zones': self.zones(hidden),
            'local_roughness': F.softplus(self.local_roughness(hidden).squeeze(-1)),
        }

    def decode_features(self, embedding):
        return {
            'coverage': self.coverage(embedding),
            'heading': F.normalize(self.heading(embedding), dim=-1),
            'roughness': F.softplus(self.roughness(embedding)),
            'confidence': self.confidence(embedding),
        }


def make_batch(examples, device):
    """Pad only the variable-length route targets and record their valid positions."""
    size = len(examples)
    routes = [example.targets.route for example in examples]
    width = max((len(route.positions) for route in routes if route is not None), default=1)
    positions = np.zeros((size, width), dtype=np.float32)
    xy = np.zeros((size, width, 2), dtype=np.float32)
    zones = np.zeros((size, width), dtype=np.int64)
    local_roughness = np.full((size, width), np.nan, dtype=np.float32)
    route_mask = np.zeros((size, width), dtype=bool)
    headings = np.full((size, 2), np.nan, dtype=np.float32)
    roughness = np.full((size, 2), np.nan, dtype=np.float32)
    for row, example in enumerate(examples):
        target = example.targets
        if target.route is not None:
            count = len(target.route.positions)
            positions[row, :count] = target.route.positions
            xy[row, :count] = target.route.xy
            zones[row, :count] = target.route.zones
            local_roughness[row, :count] = target.route.roughness
            route_mask[row, :count] = True
        if target.heading is not None:
            headings[row] = target.heading
        if target.roughness is not None:
            roughness[row] = target.roughness
    arrays = dict(positions=positions, xy=xy, zones=zones, route_mask=route_mask,
                  local_roughness=local_roughness, heading=headings, roughness=roughness,
                  coverage=np.stack([example.targets.coverage for example in examples]))
    return {key: torch.as_tensor(value, device=device) for key, value in arrays.items()}


def masked_mean(values, valid):
    return torch.where(valid, values, 0).sum() / valid.sum().clamp_min(1)


def roughness_loss(prediction, target):
    errors = F.smooth_l1_loss(prediction, target.nan_to_num(), reduction='none')
    return masked_mean(errors, target.isfinite())


def batch_loss(model, examples, *, multitask):
    device = next(model.parameters()).device
    target = make_batch(examples, device)
    embedding = model.encoder([example.graph for example in examples])
    route = model.decode_route(embedding, target['positions'])
    valid = target['route_mask']
    coordinates = masked_mean((route['xy'] - target['xy']).square().sum(-1), valid)
    if not multitask:
        return 10 * coordinates

    features = model.decode_features(embedding)
    heading_valid = target['heading'].isfinite().all(dim=1)
    heading_error = 1 - (features['heading'] * target['heading'].nan_to_num()).sum(dim=1)
    zones = F.cross_entropy(route['zones'].transpose(1, 2), target['zones'], reduction='none')
    confidence = torch.stack((valid.any(dim=1), heading_valid), dim=1).float()
    return (
        10 * coordinates
        + masked_mean(zones, valid)
        + F.binary_cross_entropy_with_logits(features['coverage'], target['coverage'])
        + masked_mean(heading_error, heading_valid)
        + roughness_loss(route['local_roughness'], target['local_roughness'])
        + roughness_loss(features['roughness'], target['roughness'])
        + .25 * F.binary_cross_entropy_with_logits(features['confidence'], confidence)
    )


def batches(examples, batch_size, order):
    for start in range(0, len(order), batch_size):
        yield [examples[index] for index in order[start:start + batch_size]]


def train_autoencoder(train, val, *, multitask, epochs, batch_size, device, seed=7):
    """Fit one encoder and keep the checkpoint with the lowest validation loss."""
    if epochs < 1 or batch_size < 1:
        raise ValueError('Epochs and batch size must be positive')
    if any(not any(example.targets.route is not None for example in split) for split in (train, val)):
        raise ValueError('Both splits need confidently ordered routes for the coordinate comparison')
    torch.manual_seed(seed)
    model = ImageAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best_loss, best_weights, history = float('inf'), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(train))
        total = 0.
        for batch in batches(train, batch_size, order):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, batch, multitask=multitask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        model.eval()
        with torch.no_grad():
            val_loss = sum(float(batch_loss(model, batch, multitask=multitask)) * len(batch)
                           for batch in batches(val, batch_size, range(len(val)))) / len(val)
        if not np.isfinite(val_loss):
            raise ValueError(f'Non-finite validation loss at epoch {epoch}')
        if val_loss < best_loss:
            best_loss, best_weights = val_loss, deepcopy(model.state_dict())
        history.append(dict(epoch=epoch, train_loss=total / len(train), val_loss=val_loss))
        print(f'{"multi-task" if multitask else "coordinates"} epoch {epoch}: '
              f'train {total / len(train):.4f}, validation {val_loss:.4f}', flush=True)
    model.load_state_dict(best_weights)
    return model, history


@torch.no_grad()
def describe_image(model, png, *, threshold=None):
    """Estimate trajectory features from one report image."""
    model.eval()
    graph = snapshot_graph(png)
    device = next(model.parameters()).device
    embedding = model.encoder([graph])
    features = model.decode_features(embedding)
    positions = torch.linspace(0., 1., PREDICTION_QUERIES, device=device)[None]
    route = model.decode_route(embedding, positions)
    order_score, heading_score = features['confidence'][0].sigmoid().tolist()
    order_threshold, heading_threshold = (
        model.confidence_thresholds if threshold is None else (threshold, threshold)
    )
    has_order = bool(graph.nodes) and order_score >= order_threshold
    order = visit_order(route['zones'][0].argmax(dim=-1).tolist()) if has_order else None
    has_heading = bool(graph.nodes) and heading_score >= heading_threshold
    heading = features['heading'][0].tolist() if has_heading else None
    coverage = features['coverage'][0].sigmoid().tolist() if graph.nodes else [0.] * len(ZONES)
    return dict(embedding=embedding[0].cpu().numpy(), zone_coverage=dict(zip(ZONES, coverage)),
                visit_order=order, order_confidence=order_score if graph.nodes else 0.,
                ordered_xy=route['xy'][0].cpu().numpy() if has_order else None,
                ordered_roughness_px=route['local_roughness'][0].cpu().numpy() if has_order else None,
                heading=heading, heading_confidence=heading_score if graph.nodes else 0.,
                roughness_px=features['roughness'][0].tolist() if graph.nodes else None)


def availability_threshold(scores, available):
    """Choose the highest validation score threshold among cutoffs with the best F1."""
    if not np.any(available):
        return 1.
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    true = np.cumsum(available[order])
    candidates = np.flatnonzero(np.r_[np.diff(sorted_scores) != 0, True])
    f1 = 2 * true[candidates] / (candidates + 1 + np.sum(available))
    return float(sorted_scores[candidates[f1.argmax()]])


@torch.no_grad()
def calibrate_confidence(model, validation, batch_size):
    """Tune order and heading availability cutoffs using validation images only."""
    embeddings = encode_examples(model, validation, batch_size)
    device = next(model.parameters()).device
    scores = model.confidence(embeddings.to(device)).sigmoid().cpu().numpy()
    targets = np.asarray([(item.targets.route is not None, item.targets.heading is not None)
                          for item in validation])
    nonblank = np.asarray([bool(item.graph.nodes) for item in validation])
    model.confidence_thresholds = tuple(
        availability_threshold(scores[nonblank, i], targets[nonblank, i]) for i in range(2)
    )
    return model.confidence_thresholds


@torch.no_grad()
def evaluate_features(model, examples, *, multitask, batch_size=32):
    """Score geometry only where the image-derived teacher supplies a target."""
    model.eval()
    device = next(model.parameters()).device
    coordinate_errors, heading_errors, order_scores, wiggle_errors, local_errors = [], [], [], [], []
    all_heading_errors, all_order_scores = [], []
    true_overlaps, predicted_overlaps, correct_overlaps = 0, 0, 0
    order_available, heading_available, order_emitted, heading_emitted = 0, 0, 0, 0
    for batch in batches(examples, batch_size, range(len(examples))):
        embedding = model.encoder([example.graph for example in batch])
        target = make_batch(batch, device)
        route = model.decode_route(embedding, target['positions'])
        valid = target['route_mask']
        sizes = embedding.new_tensor([(item.graph.size[1] - 1, item.graph.size[0] - 1) for item in batch])
        squared = ((route['xy'] - target['xy']) * sizes[:, None]).square().sum(-1)
        coordinate_errors.extend(squared[valid].cpu().tolist())
        if not multitask:
            continue

        features = model.decode_features(embedding)
        overlap = features['coverage'].sigmoid() >= .5
        actual_overlap = target['coverage'].bool()
        nonblank = torch.tensor([bool(item.graph.nodes) for item in batch], device=device)
        overlap &= nonblank[:, None]
        true_overlaps += int(actual_overlap.sum())
        predicted_overlaps += int(overlap.sum())
        correct_overlaps += int((actual_overlap & overlap).sum())

        thresholds = embedding.new_tensor(model.confidence_thresholds)
        confidence = (features['confidence'].sigmoid() >= thresholds) & nonblank[:, None]
        order_confident, heading_confident = confidence.unbind(dim=1)
        order_emitted += int(order_confident.sum())
        heading_emitted += int(heading_confident.sum())
        has_heading = target['heading'].isfinite().all(dim=1)
        heading_available += int(has_heading.sum())
        alignment = (features['heading'] * target['heading'].nan_to_num()).sum(dim=1)
        angles = torch.rad2deg(alignment.clamp(-1, 1).acos())
        all_heading_errors.extend(angles[has_heading].cpu().tolist())
        heading_errors.extend(angles[heading_confident & has_heading].cpu().tolist())

        positions = torch.linspace(0., 1., PREDICTION_QUERIES, device=device).expand(len(batch), -1)
        predicted_zones = model.decode_route(embedding, positions)['zones'].argmax(dim=-1).cpu().tolist()
        for item, confident, labels in zip(batch, order_confident.tolist(), predicted_zones, strict=True):
            if item.targets.route is not None:
                order_available += 1
                actual = item.targets.route.visit_zones
                predicted = visit_order(labels)
                score = (actual == predicted, SequenceMatcher(None, actual, predicted, autojunk=False).ratio())
                all_order_scores.append(score)
                if confident:
                    order_scores.append(score)
        has_wiggles = target['roughness'].isfinite()
        wiggle_errors.extend((features['roughness'] - target['roughness']).abs()[has_wiggles].cpu().tolist())
        has_local = target['local_roughness'].isfinite()
        local_errors.extend((route['local_roughness'] - target['local_roughness']).abs()[has_local].cpu().tolist())

    metrics = dict(reports=len(examples), ordered_points=len(coordinate_errors),
                   coordinate_rmse_px=float(np.sqrt(np.mean(coordinate_errors))) if coordinate_errors else None)
    if multitask:
        metrics.update(
            zone_overlap_f1=2 * correct_overlaps / max(true_overlaps + predicted_overlaps, 1),
            order_teacher_available=order_available, order_emitted=order_emitted, order_scored=len(order_scores),
            visit_order_accuracy=float(np.mean([score[0] for score in order_scores])) if order_scores else None,
            visit_order_similarity=float(np.mean([score[1] for score in order_scores])) if order_scores else None,
            visit_order_accuracy_all_labeled=float(np.mean([score[0] for score in all_order_scores]))
            if all_order_scores else None,
            heading_teacher_available=heading_available, heading_emitted=heading_emitted,
            heading_scored=len(heading_errors),
            heading_mae_degrees=float(np.mean(heading_errors)) if heading_errors else None,
            heading_mae_degrees_all_labeled=float(np.mean(all_heading_errors)) if all_heading_errors else None,
            roughness_mae_px=float(np.mean(wiggle_errors)) if wiggle_errors else None,
            local_roughness_mae_px=float(np.mean(local_errors)) if local_errors else None,
        )
    return metrics


@torch.no_grad()
def encode_examples(model, examples, batch_size):
    model.eval()
    return torch.cat([
        model.encoder([example.graph for example in batch]).cpu()
        for batch in batches(examples, batch_size, range(len(examples)))
    ])


def forecast_probe(model, splits, *, batch_size, seed):
    """Fit the same linear next-zone classifier to each frozen image embedding."""
    embeddings = {name: encode_examples(model, rows, batch_size) for name, rows in splits.items()}
    labels = {name: torch.tensor([row.next_zone for row in rows]) for name, rows in splits.items()}
    torch.manual_seed(seed)
    classifier = nn.Linear(ROUTE_WIDTH, len(ZONES))
    optimizer = torch.optim.LBFGS(classifier.parameters(), max_iter=100, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(classifier(embeddings['train']), labels['train'])
        loss = loss + .001 * classifier.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        scores = {}
        for name in ('val', 'test'):
            logits = classifier(embeddings[name])
            correct = int(logits.argmax(dim=1).eq(labels[name]).sum())
            scores[name] = dict(forecasts=len(logits), correct=correct, accuracy=correct / len(logits),
                                log_loss=float(F.cross_entropy(logits, labels[name])))
    return classifier.eval(), scores


def load_autoencoder(path, device='cpu'):
    """Load a fitted checkpoint for single-PNG feature extraction."""
    model = ImageAutoencoder()
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['weights'])
    model.confidence_thresholds = tuple(checkpoint.get('confidence_thresholds', (.5, .5)))
    return model.to(select_device(device)).eval()


def run_experiment(*, output=OUTPUTS, train_days=None, eval_days=None, epochs=20,
                   batch_size=32, device='auto', workers=1, seed=7):
    output = Path(output)
    device = select_device(device)
    splits = {name: load_split(name, max_days=train_days if name == 'train' else eval_days,
                              seed=seed, workers=workers) for name in ('train', 'val', 'test')}
    results = dict(seed=seed, device=str(device), epochs=epochs, batch_size=batch_size,
                   split_reports={name: len(rows) for name, rows in splits.items()})
    for name in ('coordinates', 'multitask'):
        full = name == 'multitask'
        model, history = train_autoencoder(splits['train'], splits['val'], multitask=full,
                                           epochs=epochs, batch_size=batch_size, device=device, seed=seed)
        if full:
            calibrate_confidence(model, splits['val'], batch_size)
        geometry = {split: evaluate_features(model, splits[split], multitask=full, batch_size=batch_size)
                    for split in ('val', 'test')}
        probe, forecast = forecast_probe(model, splits, batch_size=batch_size, seed=seed)
        results[name] = dict(history=history, geometry=geometry, forecast=forecast,
                             confidence_thresholds=model.confidence_thresholds if full else None)
        with atomic_output(output / f'{name}.pt') as temporary:
            torch.save(dict(weights=model.state_dict(), probe_weights=probe.state_dict(),
                            zones=list(ZONES), experiment=name,
                            confidence_thresholds=model.confidence_thresholds), temporary)
        write_json(output / 'metrics.json', results)
        print(f'{name} test forecast: {forecast["test"]["accuracy"]:.2%}, '
              f'log loss {forecast["test"]["log_loss"]:.4f}', flush=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUTS)
    parser.add_argument('--train-days', type=int)
    parser.add_argument('--eval-days', type=int)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--threads', type=int, default=2)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    run_experiment(**args)
