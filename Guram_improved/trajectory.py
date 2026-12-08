"""Turn cumulative report PNGs into sparse graphs and ordered visit estimates."""

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from io import BytesIO
from math import hypot

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize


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
