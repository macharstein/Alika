"""One GPS-aware graph encoder and two-stage GRU for next-zone forecasting."""

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import gzip
import hashlib
from heapq import heappop, heappush
from io import BytesIO
import json
from math import hypot
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize
import torch
from torch import nn
from torch.nn import functional as F

from lionsim.io_utils import atomic_output
from lionsim.sqlite_common import digest
from archive.tools.forecast_data import (
    CATEGORIES, CHECKPOINTS_PER_DAY, FIELDS, GPS_COLUMNS, MAP_SIZE_KM, ROOT,
    ZONES, get_ai_input, get_day, get_day_ids,
    get_target_zone, is_zone_entry, ordered_logs, summarize_results,
)


CHECKPOINT_PATH = ROOT / 'archive/Guram_improved/checkpoints/gru.pt'
GRAPH_CACHE = ROOT / 'outputs/guram_improved/graphs'
DEN_XY = (0.2, 0.8)
WATERHOLE_XY = (0.75, 0.65)
CHANGE_FEATURE_WIDTH = 8


# Trace cumulative images into a sparse graph

Pixel = tuple[int, int]  # Image row, column. The model uses normalized x, y.
NEAR_WHITE = 160
BEAM_WIDTH = 8
PARSER_VERSION = 4
NEIGHBORS = ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))


@dataclass(frozen=True)
class Edge:
    pixels: tuple[Pixel, ...]
    length: float


@dataclass(frozen=True)
class Graph:
    size: tuple[int, int]
    nodes: tuple[Pixel, ...]
    edges: tuple[Edge, ...]
    new_nodes: tuple[Pixel, ...] = ()
    endpoints: tuple[Pixel, ...] = ()
    order_confident: bool = False
    marker_found: bool = False
    heading: tuple[float, float] = (0.0, 0.0)
    ordered_visits: tuple[Pixel, ...] = ()


@dataclass(frozen=True)
class Frame:
    graph: Graph
    ordered_points: tuple[Pixel, ...] = ()
    ordered_fragment: tuple[Pixel, ...] = ()


@dataclass(frozen=True)
class Walk:
    points: tuple[Pixel, ...]
    step_points: tuple[Pixel, ...]
    covered: frozenset[int]
    steps: tuple[int, ...]
    cost: float
    previous_confident: bool


def distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def image_coordinates(points, size):
    """Convert (row, column) to (x, y) in [0, 1], with y upwards."""
    height, width = size
    xy = np.asarray(points, dtype=np.float32).reshape(-1, 2)[:, ::-1].copy()
    xy[:, 0] /= max(width - 1, 1)
    xy[:, 1] = 1 - xy[:, 1] / max(height - 1, 1)
    return xy


def unit_direction(start, end):
    length = distance(start, end)
    if length == 0:
        return (0.0, 0.0)
    return ((end[1] - start[1]) / length, (start[0] - end[0]) / length)


def disk(radius):
    extent = int(np.ceil(radius))
    rows, cols = np.ogrid[-extent:extent + 1, -extent:extent + 1]
    return rows ** 2 + cols ** 2 <= radius ** 2


def locate_marker(near, white, previous, last_marker):
    """Find stroke-width peaks that resemble the renderer's white endpoint dot."""
    rows = np.flatnonzero(near.any(axis=1))
    cols = np.flatnonzero(near.any(axis=0))
    if not len(rows):
        return ()
    y0, x0 = max(0, rows[0] - 3), max(0, cols[0] - 3)
    region = (slice(y0, rows[-1] + 4), slice(x0, cols[-1] + 4))
    near, white = near[region], white[region]
    footprint = disk(2.2)
    near_count = ndimage.convolve(near.astype(np.uint8), footprint)
    white_count = ndimage.convolve(white.astype(np.uint8), footprint)
    scores = near_count.astype(float) + 0.8 * white_count
    if previous is not None:
        added = ndimage.convolve((near & ~previous[region]).astype(np.uint8), footprint)
        scores += 0.35 * added
        if last_marker is not None:
            row, col = last_marker[0] - y0, last_marker[1] - x0
            if 0 <= row < near.shape[0] and 0 <= col < near.shape[1] and near[row, col]:
                scores[row, col] += 1.0
    eligible = (near_count >= 9) & (white_count >= 4) & near
    peaks = eligible & (scores == ndimage.maximum_filter(scores, size=5))
    candidates = sorted(map(tuple, np.argwhere(peaks)), key=lambda p: (-scores[p], p))
    if not candidates:
        return ()
    best = candidates[0]
    return tuple((p[0] + y0, p[1] + x0) for p in candidates if scores[best] - scores[p] <= 0.5)[:3]


def pixel_neighbors(pixels):
    """Use eight neighbors and omit diagonal shortcuts around right angles."""
    adjacency = {}
    for row, col in sorted(pixels):
        adjacent = []
        for dy, dx in NEIGHBORS:
            other = (row + dy, col + dx)
            if other not in pixels:
                continue
            diagonal = dy and dx
            if diagonal and ((row + dy, col) in pixels or (row, col + dx) in pixels):
                continue
            adjacent.append(other)
        adjacency[(row, col)] = adjacent
    return adjacency


def trace_chains(adjacency):
    """Follow degree-two chains, retaining branches and pure cycles."""
    used = set()
    junctions = [pixel for pixel, neighbors in adjacency.items() if len(neighbors) != 2]
    for start in [*junctions, *adjacency]:
        for neighbor in adjacency[start]:
            if (start, neighbor) in used:
                continue
            chain = [start]
            current, following = start, neighbor
            while True:
                used.update(((current, following), (following, current)))
                chain.append(following)
                if following == start or len(adjacency[following]) != 2:
                    break
                first, second = adjacency[following]
                current, following = following, second if first == current else first
            forward = tuple(chain)
            yield min(forward, forward[::-1])


def sample_chain(chain, stride, old_nodes):
    """Keep old sample positions when a chain grows or gets split at a junction."""
    distances = [0.0]
    for first, second in zip(chain, chain[1:]):
        distances.append(distances[-1] + distance(first, second))
    stops = [0]
    for index in range(1, len(chain) - 1):
        if chain[index] in old_nodes or distances[index] - distances[stops[-1]] >= stride:
            stops.append(index)
    if chain[0] == chain[-1] and len(stops) == 1:
        stops.append(len(chain) // 2)
    stops.append(len(chain) - 1)
    return tuple(
        Edge(chain[first:last + 1], distances[last] - distances[first])
        for first, last in zip(stops, stops[1:])
    )


def build_graph(skeleton, size, stride, old_nodes, old_chains):
    adjacency = pixel_neighbors(skeleton)
    nodes = {p for p, neighbors in adjacency.items() if not neighbors}
    chains = {}
    edges = []
    for chain in trace_chains(adjacency):
        pieces = old_chains.get(chain)
        if pieces is None:
            pieces = sample_chain(chain, stride, old_nodes)
        chains[chain] = pieces
        edges.extend(pieces)
        for edge in pieces:
            nodes.update((edge.pixels[0], edge.pixels[-1]))
    return Graph(size, tuple(sorted(nodes)), tuple(edges)), chains


def tangent(points):
    """Fit a local line to a short directed piece of centerline."""
    if len(points) < 3:
        return unit_direction(points[0], points[-1])
    xy = np.asarray([(col, -row) for row, col in points], dtype=float)
    centered = xy - xy.mean(axis=0)
    _, _, directions = np.linalg.svd(centered, full_matrices=False)
    direction = directions[0]
    if direction @ (xy[-1] - xy[0]) < 0:
        direction = -direction
    return tuple(direction)


def routes_to_endpoints(adjacency, lengths, targets):
    """Find shortest connected distances to the nearest observed endpoint."""
    distances = {node: 0.0 for node in targets}
    queue = [(0.0, node) for node in targets]
    following = {}
    while queue:
        length, node = heappop(queue)
        if length > distances[node]:
            continue
        for index, neighbor, _, _ in adjacency[node]:
            proposal = length + lengths[index]
            if proposal < distances.get(neighbor, float('inf')):
                distances[neighbor] = proposal
                following[neighbor] = (node, index)
                heappush(queue, (proposal, neighbor))
    return distances, following


def walk_route(graph, starts, targets, fresh_edges):
    """Keep several walks when a crossing or retrace admits competing orders."""
    by_node = defaultdict(list)
    for index, edge in enumerate(graph.edges):
        points = edge.pixels
        by_node[points[0]].append((index, points[-1], tangent(points[:6]), tangent(points[-6:])))
        reverse = points[::-1]
        by_node[points[-1]].append((index, points[0], tangent(reverse[:6]), tangent(reverse[-6:])))
    if not targets:
        return []
    target_set = set(targets)
    lengths = [edge.length for edge in graph.edges]
    distance_to_target, following = routes_to_endpoints(by_node, lengths, sorted(target_set))

    def covered_length(walk):
        return sum(lengths[index] for index in walk.covered)

    def rank(walk):
        return (-covered_length(walk), walk.cost, len(walk.steps), walk.points)

    beam = [item for item in starts if item[0].step_points[-1] in distance_to_target]
    connected_starts = beam
    finished = []
    # A sampled edge may be traversed twice, so an out-and-back stays possible.
    for _ in range(2 * len(graph.edges) + 1):
        expanded = {}
        for walk, incoming in beam:
            here = walk.step_points[-1]
            if here in target_set:
                finished.append(walk)
                if fresh_edges <= walk.covered:
                    continue
            for edge_index, other, leaving, arriving in by_node[here]:
                if walk.steps.count(edge_index) >= 2:
                    continue
                turn = 0.0
                if incoming != (0.0, 0.0):
                    turn = 1.0 - float(np.clip(np.dot(incoming, leaving), -1.0, 1.0))
                covered = walk.covered
                if edge_index in fresh_edges:
                    covered = covered | {edge_index}
                candidate = Walk(
                    (*walk.points, other), (*walk.step_points, other), covered,
                    (*walk.steps, edge_index), walk.cost + turn + 0.025 * lengths[edge_index],
                    walk.previous_confident,
                )
                key = (other, edge_index, candidate.covered, candidate.points)
                old = expanded.get(key)
                if old is None or rank(candidate) < rank(old[0]):
                    expanded[key] = (candidate, arriving)
        if not expanded:
            break
        def priority(item):
            walk, _ = item
            remaining = distance_to_target[walk.step_points[-1]]
            return (walk.cost + 0.025 * remaining - 0.045 * covered_length(walk), walk.points)

        beam = sorted(expanded.values(), key=priority)[:BEAM_WIDTH]
    if not finished:
        # A beam can spend its budget exploring loops. Keep connected evidence with low order confidence.
        for walk, _ in connected_starts:
            points = list(walk.step_points)
            steps = []
            while points[-1] in following:
                node, index = following[points[-1]]
                points.append(node)
                steps.append(index)
            finished.append(Walk((*walk.points, *points[1:]), tuple(points), frozenset(fresh_edges.intersection(steps)),
                                 tuple(steps), 0.025 * sum(lengths[index] for index in steps), False))
    # The same sequence can be reached from tied marker candidates.
    unique = {}
    for walk in sorted(finished, key=rank):
        unique.setdefault(walk.points, walk)
        if len(unique) == BEAM_WIDTH:
            break
    return list(unique.values())


def shared_run(walks):
    """Return the longest directed run shared by the current plausible walks."""
    if not walks:
        return ()
    first = walks[0].step_points
    lengths = [len(first) - i for i in range(len(first))]
    for walk in walks[1:]:
        positions = defaultdict(list)
        others = walk.step_points
        for index, pixel in enumerate(others):
            positions[pixel].append(index)
        for i, pixel in enumerate(first):
            longest = 0
            for j in positions[pixel]:
                length = 0
                limit = min(lengths[i], len(others) - j)
                while length < limit and first[i + length] == others[j + length]:
                    length += 1
                longest = max(longest, length)
            lengths[i] = longest
    index = max(range(len(first)), key=lengths.__getitem__)
    best = first[index:index + lengths[index]]
    return best if len(best) >= 3 else ()


class TrajectoryTracker:
    """Keep one day of raster, graph and tentative visit order."""

    def __init__(self):
        self.previous_mask = None
        self.centerline = None
        self.old_chains = {}
        self.previous_nodes = ()
        self.last_marker = None
        self.walks = []

    def update(self, png):
        with Image.open(BytesIO(png)) as image:
            rgb = np.asarray(image.convert('RGB'))
        minimum = np.minimum(np.minimum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
        near = minimum >= NEAR_WHITE
        size = near.shape
        if self.previous_mask is not None and size != self.previous_mask.shape:
            raise ValueError('All trajectory PNGs for a day must have the same size')
        stride = max(2, round(0.006 * min(size)))
        markers = locate_marker(near, minimum == 255, self.previous_mask, self.last_marker)
        marker = markers[0] if markers else None
        centerline = skeletonize(near)
        if self.previous_mask is not None:
            changed = ndimage.binary_dilation(near ^ self.previous_mask, iterations=4)
            # Preserve stable centerline outside the changed stroke and marker.
            centerline = np.where(changed, centerline, self.centerline)
        if marker is not None:
            row, col = marker
            y0, y1 = max(0, row - 2), min(size[0], row + 3)
            x0, x1 = max(0, col - 2), min(size[1], col + 3)
            yy, xx = np.ogrid[y0:y1, x0:x1]
            dot = (yy - row) ** 2 + (xx - col) ** 2 <= 2.2 ** 2
            patch = centerline[y0:y1, x0:x1]
            if self.centerline is None:
                patch[dot] = False
            else:
                patch[dot] = self.centerline[y0:y1, x0:x1][dot]
        pixels = set(map(tuple, np.argwhere(centerline)))
        old_nodes = set(self.previous_nodes)
        geometry, chains = build_graph(pixels, size, stride, old_nodes, self.old_chains)
        fresh_edges = set()
        for index, edge in enumerate(geometry.edges):
            if self.centerline is None or any(not self.centerline[p] for p in edge.pixels):
                fresh_edges.add(index)
        new_nodes = {p for i in fresh_edges for p in (geometry.edges[i].pixels[0], geometry.edges[i].pixels[-1])}
        new_nodes.update(p for p in geometry.nodes if p not in old_nodes)
        frame = self.order_frame(geometry, markers, fresh_edges, new_nodes, stride)
        self.previous_mask, self.centerline = near, centerline
        self.previous_nodes, self.old_chains = geometry.nodes, chains
        self.last_marker = marker
        return frame

    def order_frame(self, geometry, markers, fresh_edges, new_nodes, stride):
        nodes = geometry.nodes
        if not nodes:
            return Frame(geometry)

        def snap(pixel):
            return min(nodes, key=lambda node: (distance(node, pixel), node))

        size = geometry.size
        den = (round(0.2 * (size[0] - 1)), round(0.2 * (size[1] - 1)))
        anchor = snap(den)
        endpoints = tuple(dict.fromkeys(snap(marker) for marker in markers))
        if not endpoints:
            endpoints = (max(nodes, key=lambda node: distance(node, anchor)),)
        starts = []
        for points, confident in self.walks:
            start = snap(points[-1])
            prefix = points if points[-1] == start else (*points, start)
            bearing = unit_direction(points[-2], points[-1]) if len(points) >= 2 else (0.0, 0.0)
            walk = Walk(prefix, (start,), frozenset(), (), 0.0, confident)
            starts.append((walk, bearing))
        if not starts:
            walk = Walk((anchor,), (anchor,), frozenset(), (), 0.0, True)
            starts.append((walk, (0.0, 0.0)))
        walks = walk_route(geometry, starts, endpoints, fresh_edges)
        if not walks:
            self.walks = [((endpoint,), False) for endpoint in endpoints]
            graph = Graph(size, nodes, geometry.edges, tuple(sorted(new_nodes)), endpoints, False, bool(markers))
            return Frame(graph)
        lengths = [edge.length for edge in geometry.edges]
        best = walks[0]
        best_length = sum(lengths[index] for index in best.covered)
        available = sum(lengths[index] for index in fresh_edges)
        plausible = [
            walk for walk in walks
            if best_length - sum(lengths[index] for index in walk.covered) <= stride
            and walk.cost <= best.cost + 0.5
        ]
        # A visible endpoint alone does not reveal the order of fully retraced legs.
        current_confident = bool(markers and fresh_edges) and best_length >= 0.95 * available
        current_confident = current_confident and len(plausible) == 1
        confident = best.previous_confident and current_confident
        self.walks = [(walk.points, confident and walk == best) for walk in plausible]
        heading = (0.0, 0.0)
        if current_confident and len(best.step_points) >= 2:
            heading = unit_direction(best.step_points[-2], best.step_points[-1])
        fragment = shared_run(plausible) if markers and bool(fresh_edges) else ()
        ordered = best.points if confident else ()
        graph = Graph(size, nodes, geometry.edges, tuple(sorted(new_nodes)), endpoints, confident,
                      bool(markers), heading, ordered or fragment)
        return Frame(graph, ordered, fragment)


def reconstruction_example(frame):
    """Give the decoder a consistent sequence without supervising guessed visits."""
    if len(frame.ordered_points) >= 3:
        return frame.graph, frame.ordered_points
    points = frame.ordered_fragment
    if len(points) < 3:
        return None
    nodes = tuple(sorted(set(points)))
    wanted = {frozenset(pair) for pair in zip(points, points[1:])}
    edges = tuple(edge for edge in frame.graph.edges if frozenset((edge.pixels[0], edge.pixels[-1])) in wanted)
    graph = Graph(frame.graph.size, nodes, edges, nodes, (points[-1],), True, True, ordered_visits=points)
    return graph, points


def arc_positions(points):
    steps = [distance(a, b) for a, b in zip(points, points[1:])]
    lengths = np.asarray([0.0, *np.cumsum(steps)], dtype=np.float32)
    return lengths / max(float(lengths[-1]), 1.0)


# Prepare the reports and the chronological input sequence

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
    """Load one day at a time and reuse parsed PNG graphs between epochs."""

    def __init__(self, path, fixes=None, *, day_ids=None, cache_root=GRAPH_CACHE):
        self.path = Path(path).resolve()
        all_ids = get_day_ids(self.path)
        self.day_ids = all_ids if day_ids is None else list(day_ids)
        if not self.day_ids or len(set(self.day_ids)) != len(self.day_ids) or not set(self.day_ids) <= set(all_ids):
            raise ValueError('Choose distinct, available day IDs')
        self.fixes = fixes
        info = self.path.stat()
        image_key = hashlib.sha256(repr((
            str(self.path), info.st_size, info.st_mtime_ns, PARSER_VERSION,
        )).encode()).hexdigest()
        self.cache_dir = Path(cache_root) / image_key
        self.identity = digest({'images': image_key, 'fixes': fixes, 'days': self.day_ids})

    def get_tables(self, day_id, include_png=True):
        return get_day(day_id, self.path, self.fixes, include_png=include_png)

    def get(self, day_id):
        file = self.cache_dir / f'{day_id}.json.gz'
        if file.is_file():
            reports, logs = self.get_tables(day_id, include_png=False)
            with gzip.open(file, 'rt') as stream:
                records = json.load(stream)
            frames = tuple(
                Frame(read_graph(row['graph']), tuple(map(tuple, row['ordered_points'])),
                      tuple(map(tuple, row['ordered_fragment'])))
                for row in records
            )
        else:
            reports, logs = self.get_tables(day_id)
            frames = trace_reports(reports)
            file.parent.mkdir(parents=True, exist_ok=True)
            with atomic_output(file) as temporary:
                with gzip.open(temporary, 'wt') as stream:
                    json.dump([asdict(frame) for frame in frames], stream, separators=(',', ':'), default=int)
        return make_day_examples(reports, logs, frames, CATEGORIES, ZONES)


# Encode the graph and predict the next zone

NODE_WIDTH = 64
ROUTE_WIDTH = 96


@dataclass(frozen=True)
class GraphInputs:
    nodes: tuple
    features: np.ndarray
    sources: np.ndarray
    destinations: np.ndarray
    attributes: np.ndarray
    incoming: dict


def graph_inputs(graph):
    lookup = {pixel: index for index, pixel in enumerate(graph.nodes)}
    xy = image_coordinates(graph.nodes, graph.size)
    columns = []
    incoming = defaultdict(list)
    for edge in graph.edges:
        a, b = edge.pixels[0], edge.pixels[-1]
        for origin, target in ((a, b), (b, a)):
            incoming[target].append((origin, edge.length))
            columns.append((lookup[origin], lookup[target], edge.length))
    columns.sort(key=lambda column: (column[1], column[0], column[2]))
    sources = np.asarray([column[0] for column in columns], dtype=np.int64)
    destinations = np.asarray([column[1] for column in columns], dtype=np.int64)
    lengths = np.asarray([column[2] for column in columns], dtype=np.float32)
    lengths /= max(min(graph.size) - 1, 1)
    attributes = np.column_stack((xy[sources] - xy[destinations], lengths)).astype(np.float32)
    degree = np.bincount(destinations, minlength=len(graph.nodes)).astype(np.float32)
    features = np.column_stack((xy, degree / 8))
    signatures = {pixel: tuple(sorted(incoming[pixel])) for pixel in graph.nodes}
    return GraphInputs(graph.nodes, features, sources, destinations, attributes, signatures)


def indices(values, device):
    return torch.as_tensor(values, dtype=torch.long, device=device)


class MessageLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(NODE_WIDTH + 3, NODE_WIDTH), nn.GELU())
        self.update = nn.Sequential(nn.Linear(2 * NODE_WIDTH, NODE_WIDTH), nn.GELU())
        self.norm = nn.LayerNorm(NODE_WIDTH)

    def forward(self, hidden, self_index, sources, destinations, attributes):
        """Sum inbound messages only for the destination rows requested."""
        own = hidden[self_index]
        total = torch.zeros_like(own)
        if len(sources):
            messages = self.message(torch.cat((hidden[sources], attributes), dim=-1))
            total = total.index_add(0, destinations, messages)
        return self.norm(own + self.update(torch.cat((own, total), dim=-1)))


@dataclass(frozen=True)
class EncoderCache:
    graph: GraphInputs
    hidden: tuple
    total: torch.Tensor
    versions: tuple
    size: tuple


class TrajectoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(3, NODE_WIDTH)
        self.layers = nn.ModuleList(MessageLayer() for _ in range(3))
        self.readout = nn.Sequential(nn.Linear(4 * NODE_WIDTH + 8, ROUTE_WIDTH), nn.LayerNorm(ROUTE_WIDTH))

    def pool(self, graph, hidden, total=None):
        device = hidden.device
        lookup = {pixel: index for index, pixel in enumerate(graph.nodes)}
        zero = hidden.new_zeros(NODE_WIDTH)

        def mean(pixels):
            return hidden[indices([lookup[pixel] for pixel in pixels], device)].mean(0) if pixels else zero

        # Weight known visits by their order while keeping cached node embeddings reusable.
        visits = tuple(pixel for pixel in graph.ordered_visits if pixel in lookup)
        order_summary = zero
        if len(visits) >= 2:
            weights = hidden.new_tensor(2 * arc_positions(visits) - 1)
            vectors = hidden[indices([lookup[pixel] for pixel in visits], device)]
            order_summary = (weights[:, None] * vectors).mean(0)
        total = hidden.sum(0) if total is None else total
        end_xy = image_coordinates(graph.endpoints, graph.size).mean(0) if graph.endpoints else (0.0, 0.0)
        summary = hidden.new_tensor([
            *end_xy, *graph.heading, float(graph.order_confident), float(graph.marker_found),
            np.log1p(len(graph.nodes)) / 8, np.log1p(len(graph.new_nodes)) / 8,
        ])
        return self.readout(torch.cat((total / max(len(hidden), 1), mean(graph.new_nodes), mean(graph.endpoints),
                                       order_summary, summary)))

    def forward(self, graphs):
        """Pack graphs into one sparse batch for efficient training."""
        device = self.input.weight.device
        prepared = [graph_inputs(graph) for graph in graphs]
        starts = np.cumsum([0, *(len(graph.nodes) for graph in graphs)])
        features = np.concatenate([graph.features for graph in prepared])
        sources = np.concatenate([graph.sources + start for graph, start in zip(prepared, starts)])
        destinations = np.concatenate([graph.destinations + start for graph, start in zip(prepared, starts)])
        attributes = torch.as_tensor(np.concatenate([graph.attributes for graph in prepared]), device=device)
        hidden = self.input(torch.as_tensor(features, device=device))
        own = torch.arange(len(hidden), device=device)
        for layer in self.layers:
            hidden = layer(hidden, own, indices(sources, device), indices(destinations, device), attributes)
        return torch.stack([self.pool(graph, hidden[a:b]) for graph, a, b in zip(graphs, starts, starts[1:])])

    @torch.no_grad()
    def encode_update(self, graph, cache=None):
        """Refresh the exact affected rows after one cumulative image update."""
        if self.training:
            raise ValueError('Use eval mode when caching trajectory embeddings')
        prepared = graph_inputs(graph)
        device = self.input.weight.device
        versions = tuple((id(parameter), parameter._version) for parameter in self.parameters())
        if cache is not None and (cache.versions != versions or cache.size != graph.size or cache.total.device != device):
            cache = None
        old_rows = {} if cache is None else {node: i for i, node in enumerate(cache.graph.nodes)}
        matched = [(i, old_rows[node]) for i, node in enumerate(graph.nodes) if node in old_rows]
        new_index = indices([new for new, _ in matched], device)
        old_index = indices([old for _, old in matched], device)
        topology = np.asarray([
            cache is None or cache.graph.incoming.get(node) != prepared.incoming[node]
            for node in graph.nodes
        ], dtype=bool)
        changed = np.asarray([
            node not in old_rows or not np.array_equal(prepared.features[i], cache.graph.features[old_rows[node]])
            for i, node in enumerate(graph.nodes)
        ], dtype=bool)

        def copy_stable(level):
            values = self.input.weight.new_zeros((len(graph.nodes), NODE_WIDTH))
            if cache is not None:
                values[new_index] = cache.hidden[level][old_index]
            return values

        hidden = copy_stable(0)
        active = np.flatnonzero(changed)
        if len(active):
            hidden[indices(active, device)] = self.input(torch.as_tensor(prepared.features[active], device=device))
        all_levels = [hidden]
        refreshed = [len(active)]
        for level, layer in enumerate(self.layers, start=1):
            next_changed = changed | topology
            next_changed[prepared.destinations[changed[prepared.sources]]] = True
            active = np.flatnonzero(next_changed)
            updated = copy_stable(level)
            if len(active):
                active_index = indices(active, device)
                inbound = next_changed[prepared.destinations]
                local_destinations = np.searchsorted(active, prepared.destinations[inbound])
                updated[active_index] = layer(
                    hidden, active_index, indices(prepared.sources[inbound], device),
                    indices(local_destinations, device), torch.as_tensor(prepared.attributes[inbound], device=device),
                )
            changed, hidden = next_changed, updated
            all_levels.append(hidden)
            refreshed.append(len(active))

        if cache is None:
            total = hidden.sum(0)
        else:
            current_rows = set(graph.nodes)
            stale_rows = [old for node, old in old_rows.items() if node not in current_rows]
            stale_rows.extend(old_rows[graph.nodes[i]] for i in active if graph.nodes[i] in old_rows)
            if len(stale_rows) + len(active) > len(hidden):
                # Summing the new rows is cheaper and avoids subtracting nearly equal totals.
                total = hidden.sum(0)
            else:
                total = cache.total - cache.hidden[-1][indices(stale_rows, device)].sum(0)
                total = total + hidden[indices(active, device)].sum(0)
        new_cache = EncoderCache(prepared, tuple(all_levels), total, versions, graph.size)
        return self.pool(graph, hidden, total), new_cache, refreshed


class TrajectoryAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = TrajectoryEncoder()
        self.decoder = nn.Sequential(
            nn.Linear(ROUTE_WIDTH + 9, 128), nn.GELU(), nn.Linear(128, 128),
            nn.GELU(), nn.Linear(128, 2), nn.Sigmoid(),
        )

    def forward(self, graphs, positions):
        route = self.encoder(graphs).unsqueeze(1)
        angles = positions[..., None] * positions.new_tensor([1, 2, 4, 8]) * (2 * torch.pi)
        queries = torch.cat((positions[..., None], angles.sin(), angles.cos()), dim=-1)
        return self.decoder(torch.cat((route.expand(-1, positions.shape[1], -1), queries), dim=-1))


def zone_change_log_probs(change_logits, destination_logits, current_zone):
    """Assign the stay mass to the current zone and distribute the change mass."""
    is_current = torch.arange(destination_logits.shape[1], device=current_zone.device) == current_zone[:, None]
    conditional = F.log_softmax(destination_logits.masked_fill(is_current, -torch.inf), dim=1)
    return torch.where(is_current, F.logsigmoid(-change_logits), F.logsigmoid(change_logits) + conditional)


def connected_endpoint(graph, anchor, *, require_corroboration):
    """Follow new terminal branches reachable from the previous anchor."""
    neighbors = {node: [] for node in graph.nodes}
    for edge in graph.edges:
        a, b = edge.pixels[0], edge.pixels[-1]
        neighbors[a].append(b)
        neighbors[b].append(a)
    reached = {anchor}
    pending = [anchor]
    while pending:
        for node in neighbors[pending.pop()]:
            if node not in reached:
                reached.add(node)
                pending.append(node)
    frontiers = {node for node in graph.new_nodes if node in reached and len(neighbors[node]) == 1}
    frontiers.discard(anchor)
    if len(frontiers) > 1 and graph.marker_found:
        corroborated = frontiers.intersection(graph.endpoints)
        if len(corroborated) == 1:
            frontiers = corroborated
    if len(frontiers) != 1:
        return None
    endpoint = next(iter(frontiers))
    simple_path = len(reached) > 1 and all(len(neighbors[node]) <= 2 for node in reached)
    if require_corroboration and not simple_path and endpoint not in graph.endpoints:
        return None
    return endpoint


class NextZoneGRU(nn.Module):
    """Combine route, GPS and log tokens, then score change and destination."""

    def __init__(self):
        super().__init__()
        width = token_width(CATEGORIES)
        self.encoder = TrajectoryEncoder()
        self.event_embedding = nn.Linear(width, ROUTE_WIDTH)
        self.report_embedding = nn.Linear(width, ROUTE_WIDTH)
        self.route_embedding = nn.Linear(ROUTE_WIDTH, ROUTE_WIDTH, bias=False)
        self.gps_embedding = nn.Linear(3, ROUTE_WIDTH, bias=False)
        self.temporal = nn.GRU(ROUTE_WIDTH, ROUTE_WIDTH, num_layers=2, dropout=0.1, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(ROUTE_WIDTH), nn.Linear(ROUTE_WIDTH, len(ZONES)))
        self.change_head = nn.Linear(ROUTE_WIDTH + CHANGE_FEATURE_WIDTH, 1)

    def report_graph(self, graph, fix):
        """Anchor the graph readout to GPS while keeping its cached node embeddings."""
        if not fix[2] or not graph.nodes:
            return graph
        xy = image_coordinates(graph.nodes, graph.size)
        node = graph.nodes[int(np.argmin(np.sum((xy - fix[:2]) ** 2, axis=1)))]
        return replace(graph, endpoints=(node,))

    def report_fixes(self, day):
        return day.gps if day.gps is not None else np.zeros((len(day.graphs), 3), dtype=np.float32)

    def report_graphs(self, day):
        previous = np.asarray(DEN_XY, dtype=np.float32)
        recent_fix = False
        image_endpoints = ()
        graphs = []
        for graph, fix in zip(day.graphs, self.report_fixes(day)):
            image_changed = bool(graph.new_nodes) or image_endpoints != graph.endpoints
            image_endpoints = graph.endpoints
            if fix[2]:
                previous = fix[:2]
                recent_fix = True
            if fix[2] or not graph.nodes:
                graphs.append(self.report_graph(graph, fix))
                recent_fix = bool(fix[2])
                continue
            xy = image_coordinates(graph.nodes, graph.size)
            anchor = graph.nodes[int(np.argmin(np.sum((xy - previous) ** 2, axis=1)))]
            endpoint = connected_endpoint(graph, anchor, require_corroboration=not recent_fix)
            if endpoint is None and not recent_fix and image_changed and graph.marker_found and graph.endpoints:
                # With no recent GPS, an old anchor alone cannot resolve a branched trail.
                previous = image_coordinates(graph.endpoints[:1], graph.size)[0]
                graphs.append(graph)
                continue
            endpoint = endpoint if endpoint is not None else anchor
            previous = xy[graph.nodes.index(endpoint)]
            graphs.append(replace(graph, endpoints=(endpoint,), heading=(0.0, 0.0),
                                  marker_found=False, order_confident=False, ordered_visits=()))
            recent_fix = False
        return graphs

    def change_context(self, day):
        gps = self.report_fixes(day)
        events = day.change_events
        if events is None:
            events = np.zeros((len(gps), 4), dtype=np.float32)
        return np.column_stack((waterhole_features(gps), events))

    def forward(self, days, route_vectors=None):
        """Return one eight-column log-probability tensor per day."""
        device = self.head[-1].weight.device
        width = days[0].tokens.shape[1]
        max_length = max(len(day.tokens) for day in days)
        values = np.zeros((len(days), max_length, width), dtype=np.float32)
        report_rows, report_slots = [], []
        for i, day in enumerate(days):
            values[i, :len(day.tokens)] = day.tokens
            report_rows.extend([i] * len(day.report_positions))
            report_slots.extend(day.report_positions)
        values = torch.as_tensor(values, device=device)
        rows = indices(report_rows, device)
        slots = indices(report_slots, device)

        tokens = self.event_embedding(values)
        report_tokens = self.report_embedding(values[rows, slots])
        fixes = torch.as_tensor(np.concatenate([self.report_fixes(day) for day in days]), device=device)
        if route_vectors is None:
            graphs = [graph for day in days for graph in self.report_graphs(day)]
            route_vectors = self.encoder(graphs)
        report_tokens = report_tokens + self.gps_embedding(fixes)
        report_tokens = report_tokens + self.route_embedding(route_vectors)
        tokens[rows, slots] = report_tokens
        hidden, _ = self.temporal(tokens)

        state = self.head[0](hidden[rows, slots])
        destinations = self.head[1](state)
        context = np.concatenate([self.change_context(day) for day in days])
        change_input = torch.cat((state, torch.as_tensor(context, device=device)), dim=1)
        current = indices([ZONES.index(zone) for day in days for zone in day.current_zones], device)
        scores = zone_change_log_probs(self.change_head(change_input), destinations, current)
        return scores.split([len(day.report_positions) for day in days])


# Train, save, and resume the graph pretraining or the GRU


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


def model_settings(batch_size=16, seed=7, learning_rate=3e-4, encoder_learning_rate=1e-4,
                   freeze_epochs=5, patience=5, min_delta=0.001):
    """Return settings saved with the optimizer when training is interrupted."""
    if batch_size < 1 or patience < 1 or freeze_epochs < 0:
        raise ValueError('Batch size and patience must be positive, and freeze epochs cannot be negative')
    if not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError('Minimum validation loss improvement must be finite and nonnegative')
    return dict(batch_size=batch_size, seed=seed, learning_rate=learning_rate,
                encoder_learning_rate=encoder_learning_rate, freeze_epochs=freeze_epochs,
                patience=patience, min_delta=min_delta)


def classification_batch(model, days):
    inputs = [day.inputs for day in days]
    if model.training:
        inputs = gps_outages(inputs)
    scores = torch.cat(model(inputs))
    target = indices([ZONES.index(zone) for day in days for zone in day.targets], scores.device)
    return F.nll_loss(scores, target), target.numel(), (scores.argmax(1) == target).sum().item()


def validation_pass(model, store, batch_size, batch_loss):
    model.eval()
    total_loss, total_correct, count = 0.0, 0.0, 0
    with torch.no_grad():
        for days in batch_days(store, store.day_ids, batch_size):
            loss, size, extra = batch_loss(model, days)
            if size:
                total_loss += loss.item() * size
                total_correct += extra
                count += size
    if not count:
        raise ValueError('Validation produced no eligible points or report targets')
    return total_loss / count, total_correct / count


def update_gru_validation(progress, entry, min_delta, *, count_patience):
    """Keep the lowest-loss checkpoint and track meaningful gains separately."""
    loss = entry['val_loss']
    if not np.isfinite(loss):
        raise ValueError('GRU validation loss must be finite')
    score = (-loss, entry['val_accuracy'])
    best = progress['best_score'] is None or score > tuple(progress['best_score'])
    if best:
        progress['best_score'] = score
        progress['best_epoch'] = entry['epoch']

    reference = progress.get('plateau_loss')
    if reference is None or (loss < reference and loss <= reference - min_delta):
        progress['plateau_loss'] = loss
        progress['bad_epochs'] = 0
    elif count_patience:
        progress['bad_epochs'] += 1
    return best


def migrate_gru_validation(saved, min_delta):
    """Initialize the new policy from the validated weights in an older native checkpoint."""
    progress = saved['progress']
    history = progress['history']
    best_weights = saved['best_weights']
    progress.update(best_score=None, best_epoch=None, plateau_loss=None, bad_epochs=0)
    if history:
        # Older runs saved the highest-accuracy weights plus the latest training weights.
        original_best = max(history, key=lambda row: (row['val_accuracy'], -row['val_loss']))
        update_gru_validation(progress, original_best, min_delta, count_patience=False)
        if progress['next_offset'] == 0:
            if update_gru_validation(progress, history[-1], min_delta, count_patience=False):
                best_weights = saved['weights']
        progress['plateau_loss'] = -progress['best_score'][0]
    return progress, best_weights


def _fit(model, optimizer, train, val, path, settings, epochs, batch_loss, *,
         stage, freeze_epochs=0, pretrained_id=None, resume=False, stop_after_batches=None):
    """Train in day batches. The latest weights resume and the best weights evaluate."""
    if epochs < 1:
        raise ValueError('Epochs must be at least one')
    path = Path(path)
    device = next(model.parameters()).device
    signature_settings = dict(settings)
    if stage == 'gru':
        min_delta = signature_settings.setdefault('min_delta', 0.001)
        if not np.isfinite(min_delta) or min_delta < 0:
            raise ValueError('Minimum validation loss improvement must be finite and nonnegative')
    else:
        signature_settings.pop('min_delta', None)
    batch_size, seed = settings['batch_size'], settings['seed']
    signature = dict(stage=stage, train=train.identity, val=val.identity,
                     settings=signature_settings, pretrained=pretrained_id)
    progress = dict(epoch=0, next_offset=0, batches=0, history=[], best_score=None,
                    bad_epochs=0, loss_sum=0.0, examples=0)
    best_weights = None
    if path.exists():
        if not resume:
            raise FileExistsError(f'{path} already exists. Enable resume or choose another checkpoint.')
        saved = read_checkpoint(path)
        legacy_signature = {**signature, 'settings': {
            key: value for key, value in signature_settings.items() if key != 'min_delta'
        }}
        legacy_gru = stage == 'gru' and saved.get('signature') == legacy_signature
        if not legacy_gru and saved.get('signature') != signature:
            raise ValueError(f'{path} belongs to a different training run')
        model.load_state_dict(saved['weights'])
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng'], device)
        progress, best_weights = saved['progress'], saved['best_weights']
        if legacy_gru:
            progress, best_weights = migrate_gru_validation(saved, min_delta)

    if stage == 'gru':
        progress.pop('stop_reason', None)

    def save():
        save_checkpoint(path, dict(kind=stage, signature=signature, weights=model.state_dict(),
                                   best_weights=best_weights, optimizer=optimizer.state_dict(),
                                   progress=progress, rng=read_rng(device)))

    initial_batches = progress['batches']
    while progress['epoch'] < epochs and progress['bad_epochs'] < settings['patience']:
        epoch = progress['epoch']
        if stage == 'gru':
            model.encoder.requires_grad_(epoch >= freeze_epochs)
        day_ids = np.random.default_rng(seed + epoch).permutation(train.day_ids)
        model.train()
        for offset in range(progress['next_offset'], len(day_ids), batch_size):
            days = [train.get(int(day)) for day in day_ids[offset:offset + batch_size]]
            loss, count, _ = batch_loss(model, days)
            if count:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                progress['loss_sum'] += loss.detach().item() * count
                progress['examples'] += count
            progress['next_offset'] = offset + len(days)
            progress['batches'] += 1
            save()
            if stop_after_batches is not None and progress['batches'] - initial_batches >= stop_after_batches:
                return model, progress

        if not progress['examples']:
            raise ValueError('Training produced no eligible points or report targets')
        val_loss, extra = validation_pass(model, val, batch_size, batch_loss)
        entry = dict(epoch=epoch + 1, train_loss=progress['loss_sum'] / progress['examples'], val_loss=val_loss)
        if stage == 'gru':
            entry['val_accuracy'] = extra
            best = update_gru_validation(progress, entry, min_delta, count_patience=epoch >= freeze_epochs)
        else:
            entry['val_rmse_px'] = extra ** 0.5
            score = (-extra, -val_loss)
            best = progress['best_score'] is None or score > tuple(progress['best_score'])
            if best:
                progress['best_score'], progress['bad_epochs'] = score, 0
            elif epoch >= freeze_epochs:
                progress['bad_epochs'] += 1
        progress['history'].append(entry)
        if best:
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        progress.update(epoch=epoch + 1, next_offset=0, loss_sum=0.0, examples=0)
        save()
        print(f'{stage} epoch {epoch + 1}  {entry}', flush=True)

    if stage == 'gru':
        progress['stop_reason'] = (
            'patience' if progress['bad_epochs'] >= settings['patience'] else 'epoch_limit'
        )
        save()
    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model.eval(), progress


def pretrain_pipeline(train, val, checkpoint_path, *, settings=None, device='auto', epochs=25, resume=False):
    settings = settings if settings is not None else model_settings()
    device = select_device(device)
    configure_rng(settings['seed'], device)
    model = TrajectoryAutoencoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=0.01)
    return _fit(model, optimizer, train, val, checkpoint_path, settings, epochs, reconstruction_batch,
                stage='autoencoder', resume=resume)


def train_pipeline(train, val, checkpoint_path, *, settings=None, device='auto', epochs=30,
                   pretrained=None, resume=False, stop_after_batches=None):
    settings = settings if settings is not None else model_settings()
    device = select_device(device)
    configure_rng(settings['seed'], device)
    model = NextZoneGRU().to(device)
    pretrained_id, freeze_epochs = None, 0
    if pretrained is not None:
        weights = pretrained.state_dict()
        model.encoder.load_state_dict(weights)
        fingerprint = hashlib.sha256()
        for tensor in weights.values():
            fingerprint.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        pretrained_id = fingerprint.hexdigest()
        freeze_epochs = settings['freeze_epochs']
    encoder_parameters = set(model.encoder.parameters())
    other_parameters = [parameter for parameter in model.parameters() if parameter not in encoder_parameters]
    optimizer = torch.optim.AdamW([
        {'params': other_parameters, 'lr': settings['learning_rate']},
        {'params': list(model.encoder.parameters()), 'lr': (
            settings['encoder_learning_rate'] if pretrained is not None else settings['learning_rate']
        )},
    ], weight_decay=0.01)
    configure_rng(settings['seed'], device)
    return _fit(model, optimizer, train, val, checkpoint_path, settings, epochs, classification_batch,
                stage='gru', freeze_epochs=freeze_epochs, pretrained_id=pretrained_id,
                resume=resume, stop_after_batches=stop_after_batches)


def load_checkpoint(path=CHECKPOINT_PATH, device='auto'):
    """Load the selected GRU or the best weights from a completed training epoch."""
    checkpoint = read_checkpoint(path)
    if checkpoint.get('kind') != 'gru' or checkpoint.get('best_weights') is None:
        raise ValueError(f'{path} has no validated GRU weights')
    model = NextZoneGRU()
    model.load_state_dict(checkpoint['best_weights'])
    return model.to(select_device(device)).eval()


# Evaluate and forecast with the selected GRU


@torch.no_grad()
def evaluate_pipeline(model, store, batch_size=16):
    rows = []
    was_training = model.training
    model.eval()
    try:
        for days in batch_days(store, store.day_ids, batch_size):
            outputs = model([day.inputs for day in days])
            for day, scores in zip(days, outputs):
                for i, score in enumerate(scores.cpu()):
                    target = day.targets[i]
                    predicted = ZONES[int(score.argmax())]
                    rows.append({
                        'day_id': day.inputs.day_id, 'checkpoint': day.inputs.checkpoints[i],
                        'target_time': day.target_times[i], 'target_zone': target,
                        'current_zone': day.inputs.current_zones[i], 'predicted_zone': predicted,
                        'loss': -score[ZONES.index(target)].item(), 'correct': predicted == target,
                    })
    finally:
        model.train(was_training)
    predictions = pd.DataFrame(rows)
    return predictions, *summarize_results(predictions)


def validate_pipeline(model, store, batch_size=16):
    return evaluate_pipeline(model, store, batch_size)


def test_pipeline(model, store, batch_size=16):
    return evaluate_pipeline(model, store, batch_size)


class DayPredictor:
    """Reuse the graph cache as each new report becomes visible."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.tracker = TrajectoryTracker()
        self.history, self.frames, self.vectors = [], [], []
        self.cache = None
        self.revision = None
        self.last_updates = []

    @torch.no_grad()
    def predict(self, reports, logs):
        if self.model.training:
            raise ValueError('Call model.eval() before prediction')
        visible = reports.loc[reports['report_index'] <= CHECKPOINTS_PER_DAY]
        rows = visible[['day_id', 'time', 'png']].itertuples(index=False, name=None)
        history = [(*row, tuple(fix)) for row, fix in zip(rows, report_gps(visible))]
        encoder = self.model.encoder
        revision = tuple((id(p), p._version, p.device) for p in encoder.parameters())
        if history[:len(self.history)] != self.history or revision != self.revision:
            self.reset()
        self.revision = revision
        self.last_updates = []
        seen = len(self.history)
        try:
            for _, _, png, _ in history[seen:]:
                self.frames.append(self.tracker.update(png))
            day = make_day_input(visible, logs, self.frames, CATEGORIES)
            if seen < len(history):
                for graph in self.model.report_graphs(day)[seen:]:
                    vector, self.cache, work = encoder.encode_update(graph, self.cache)
                    self.vectors.append(vector)
                    self.last_updates.append(work)
            score = self.model([day], route_vectors=torch.stack(self.vectors))[0][-1].cpu()
        except Exception:
            self.reset()
            raise
        self.history = history
        return ZONES[int(score.argmax())], dict(zip(ZONES, score.exp().tolist()))


def predict_pipeline(model, reports, logs, checkpoint):
    """Forecast at one timestamp. Use DayPredictor to reuse work over a day."""
    return DayPredictor(model).predict(*get_ai_input(reports, logs, checkpoint))
