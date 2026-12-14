"""Image-only geometry and supervision for the trajectory autoencoder."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from archive.Guram_improved.helpers import (
    NEAR_WHITE, Frame, Graph, TrajectoryTracker, build_graph, image_coordinates,
    locate_marker, pixel_neighbors, trace_chains,
)
from lionsim.config import load_config
from archive.tools.forecast_data import ZONES


OUTSIDE = 'Outside'
ZONE_NAMES = (*ZONES, OUTSIDE)
ROUTE_QUERIES = 128
PREDICTION_QUERIES = 512


@lru_cache(maxsize=1)
def map_geometry():
    return load_config()['map']


def zone_indices(xy):
    """Classify normalized image coordinates against the static map geometry."""
    geometry = map_geometry()
    x, y = (np.asarray(xy) * (geometry['width_km'], geometry['height_km'])).T
    labels = np.full(len(x), len(ZONES), dtype=np.int64)
    for label, name in enumerate(ZONES):
        zone = geometry['zones'][name]
        if zone['shape'] == 'circle':
            cx, cy = zone['center']
            inside = np.square(x - cx) + np.square(y - cy) <= zone['radius'] ** 2
        else:
            xmin, xmax = zone['x']
            ymin, ymax = zone['y']
            inside = (xmin <= x) & (x <= xmax) & (ymin <= y) & (y <= ymax)
        labels[inside] = label
    return labels


def snapshot_graph(png):
    """Parse just one PNG, with no route-order or heading fields from the teacher."""
    with Image.open(BytesIO(png)) as image:
        minimum = np.asarray(image.convert('RGB')).min(axis=-1)
    near = minimum >= NEAR_WHITE
    centerline = skeletonize(near)
    markers = locate_marker(near, minimum == 255, None, None)
    # Keep dense edge pixels and sample more closely so short bends can reach the encoder.
    pixels = set(map(tuple, np.argwhere(centerline)))
    geometry, _ = build_graph(pixels, near.shape, stride=3, old_nodes=set(), old_chains={})
    endpoints = ()
    if markers and geometry.nodes:
        nodes = np.asarray(geometry.nodes)
        endpoints = tuple(dict.fromkeys(
            geometry.nodes[int(np.square(nodes - marker).sum(axis=1).argmin())]
            for marker in markers
        ))
    return Graph(geometry.size, geometry.nodes, geometry.edges, endpoints=endpoints,
                 marker_found=bool(endpoints))


def arc_distances(points):
    points = np.asarray(points, dtype=np.float64)
    return np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]


def resample_path(points, distances, queries):
    points = np.asarray(points, dtype=np.float64)
    return np.column_stack([np.interp(queries, distances, axis) for axis in points.T])


def local_roughness(dense_points, junctions=()):
    """Measure pixel-scale deviations between two smoothed paths away from junctions."""
    distances = arc_distances(dense_points)
    grid = np.arange(0., distances[-1] + 1.)
    if distances[-1] < 20.:
        return grid, np.full(len(grid), np.nan)
    points = resample_path(dense_points, distances, grid)
    fine = gaussian_filter1d(points, 2., axis=0, mode='nearest')
    coarse = gaussian_filter1d(points, 8., axis=0, mode='nearest')
    tangents = np.gradient(coarse, axis=0)
    lengths = np.linalg.norm(tangents, axis=1)
    residuals = fine - coarse
    # Measure lateral deflection so the smoothing at an endpoint of a straight
    # line cannot create a wiggle by shifting its points along the line.
    cross = residuals[:, 0] * tangents[:, 1] - residuals[:, 1] * tangents[:, 0]
    rough = np.abs(cross) / np.maximum(lengths, 1e-8)
    valid = (grid >= 8.) & (grid <= distances[-1] - 8.)
    valid &= lengths > 1e-8
    if len(junctions):
        valid &= cKDTree(junctions).query(points)[0] >= 8.
    rough[~valid] = np.nan
    return grid, rough


def stroke_targets(graph):
    """Build unordered zone and roughness targets using the current image alone."""
    pixels = set(graph.nodes)
    for edge in graph.edges:
        pixels.update(edge.pixels)
    labels = zone_indices(image_coordinates(sorted(pixels), graph.size))
    # Require several centerline pixels to avoid counting a one-pixel boundary touch.
    coverage = (np.bincount(labels, minlength=len(ZONE_NAMES))[:len(ZONES)] >= 3).astype(np.float32)
    adjacency = pixel_neighbors(pixels)
    junctions = [pixel for pixel, neighbors in adjacency.items() if len(neighbors) > 2]
    roughness = []
    for chain in trace_chains(adjacency):
        _, values = local_roughness(chain, junctions)
        if np.isfinite(values).any():
            roughness.extend(values[np.isfinite(values)])
    if not roughness:
        return coverage, None
    return coverage, np.asarray([np.mean(roughness), np.quantile(roughness, .9)], dtype=np.float32)


def directed_edges(graph):
    """Index dense edges and preserve parallel-edge ambiguity."""
    paths = {}
    for edge in graph.edges:
        for pixels in (edge.pixels, edge.pixels[::-1]):
            key = (pixels[0], pixels[-1])
            if key in paths and paths[key] != pixels:
                paths[key] = None
            else:
                paths[key] = pixels
    return paths


def dense_walk(points, paths, *, terminal_only=False):
    """Expand an ordered node walk or just its unambiguous terminal suffix."""
    pairs = list(zip(points, points[1:]))
    if terminal_only:
        pairs.reverse()
    edges = []
    for pair in pairs:
        edge = paths.get(pair)
        if edge is None:
            if terminal_only:
                break
            return ()
        edges.append(edge)
    if terminal_only:
        edges.reverse()
    if not edges:
        return ()
    return tuple(pixel for edge in edges for pixel in edge[:-1]) + (edges[-1][-1],)


def endpoint_heading(points):
    """Find the unit derivative of a one-sided fit over the final 30 pixels."""
    if len(points) < 3:
        return None
    distances = arc_distances(points)
    length = distances[-1]
    if length < 20.:
        return None
    tail = min(length, 30.)
    queries = np.linspace(length - tail, length, 16)
    window = resample_path(points, distances, queries)
    if np.linalg.norm(window[-1] - window[0]) < 5.:
        return None
    # Fit x and upward y as functions of arc distance. The linear coefficient
    # is the derivative at the right boundary of the fit.
    xy = window[:, ::-1] * (1., -1.)
    derivative = np.polynomial.polynomial.polyfit((queries - length) / tail, xy, 2)[1]
    norm = np.linalg.norm(derivative)
    if norm < 1e-6 or derivative @ (xy[-1] - xy[-4]) <= 0:
        return None
    return (derivative / norm).astype(np.float32)


@dataclass(frozen=True)
class RouteTargets:
    positions: np.ndarray
    xy: np.ndarray
    zones: np.ndarray
    roughness: np.ndarray
    visit_zones: tuple[str, ...]


@dataclass(frozen=True)
class ImageTargets:
    coverage: np.ndarray
    route: RouteTargets | None
    heading: np.ndarray | None
    roughness: np.ndarray | None


def visit_order(labels):
    """Collapse adjacent repetitions and retain visits after an unzoned gap."""
    return tuple(ZONE_NAMES[int(value)] for index, value in enumerate(labels)
                 if index == 0 or value != labels[index - 1])


def ordered_targets(dense, size, junctions):
    distances = arc_distances(dense)
    if distances[-1] < 3.:
        return None
    # Include the observed steps on both sides of zone boundaries as well as a
    # uniform grid. Short crossings would otherwise be missed by quantization.
    dense_zones = zone_indices(image_coordinates(dense, size))
    boundaries = np.flatnonzero(dense_zones[1:] != dense_zones[:-1])
    queries = np.unique(np.r_[np.linspace(0., distances[-1], ROUTE_QUERIES),
                              distances[boundaries], distances[boundaries + 1]])
    xy = image_coordinates(resample_path(dense, distances, queries), size)
    grid, roughness = local_roughness(dense, junctions)
    return RouteTargets((queries / distances[-1]).astype(np.float32), xy, zone_indices(xy),
                        np.interp(queries, grid, roughness).astype(np.float32), visit_order(dense_zones))


def image_targets(graph: Graph, teacher_frame: Frame) -> ImageTargets:
    """Use a causal teacher frame for direction and order, and mask ambiguity."""
    coverage, roughness = stroke_targets(graph)
    teacher_graph = teacher_frame.graph
    paths = directed_edges(teacher_graph)
    dense = ()
    if teacher_graph.order_confident and teacher_graph.marker_found and len(teacher_graph.endpoints) == 1:
        dense = dense_walk(teacher_frame.ordered_points, paths)
    degree = Counter(endpoint for edge in teacher_graph.edges for endpoint in (edge.pixels[0], edge.pixels[-1]))
    junctions = [node for node, count in degree.items() if count > 2]
    route = ordered_targets(dense, teacher_graph.size, junctions) if dense else None

    heading = None
    terminal = teacher_frame.ordered_points or teacher_frame.ordered_fragment
    if (teacher_graph.marker_found and len(teacher_graph.endpoints) == 1
            and terminal and terminal[-1] == teacher_graph.endpoints[0]):
        suffix = dense_walk(terminal, paths, terminal_only=True)
        heading = endpoint_heading(suffix)
    return ImageTargets(coverage, route, heading, roughness)


def labeled_images(blobs):
    """Create student/teacher pairs in prefix order, without reading any logs."""
    teacher = TrajectoryTracker()
    for png in blobs:
        graph = snapshot_graph(png)
        targets = image_targets(graph, teacher.update(png))
        yield graph, targets
