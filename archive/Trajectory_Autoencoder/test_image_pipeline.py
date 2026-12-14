"""Verify the image-only input contract and the geometry targets."""

from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from archive.Guram_improved.helpers import Edge, Frame, Graph
from archive.Trajectory_Autoencoder.geometry import (
    ImageTargets, OUTSIDE, ZONE_NAMES, dense_walk, directed_edges, endpoint_heading,
    image_targets, labeled_images, local_roughness, snapshot_graph, visit_order,
)
from archive.Trajectory_Autoencoder.helpers import (
    Example, ImageAutoencoder, availability_threshold, batch_loss, describe_image,
)


def png_route(points, marker=True):
    image = Image.new('RGB', (101, 101))
    draw = ImageDraw.Draw(image)
    draw.line(points, fill='white', width=1)
    if marker:
        x, y = points[-1]
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill='white')
    stream = BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


def test_student_graph_is_identical_with_and_without_earlier_pngs():
    current = png_route([(20, 20), (50, 20), (50, 70)])
    prior = png_route([(20, 20), (50, 20)])
    graph, _ = list(labeled_images([prior, current]))[-1]
    assert graph == snapshot_graph(current)
    assert not graph.ordered_visits
    assert not graph.order_confident
    assert graph.heading == (0., 0.)
    assert graph.endpoints


def test_heading_follows_the_terminal_curve_in_upward_map_coordinates():
    points = [(50, col) for col in range(10, 55)] + [(row, 54) for row in range(49, 4, -1)]
    np.testing.assert_allclose(endpoint_heading(points), [0., 1.], atol=1e-5)
    assert endpoint_heading(points[-5:]) is None


def test_ordered_curve_and_terminal_fragment_have_separate_masks():
    points = tuple((20, col) for col in range(20, 61))
    start, end = points[0], points[-1]
    graph = Graph((101, 101), (start, end), (Edge(points, 40.),),
                  endpoints=(end,), marker_found=True, order_confident=True)
    full = image_targets(graph, Frame(graph, ordered_points=(start, end)))
    np.testing.assert_allclose(full.route.xy[[0, -1]], [[.20, .80], [.60, .80]], atol=1e-6)
    np.testing.assert_allclose(full.heading, [1., 0.], atol=1e-6)

    partial = Frame(replace(graph, order_confident=False), ordered_fragment=(start, end))
    masked = image_targets(graph, partial)
    assert masked.route is None
    np.testing.assert_allclose(masked.heading, [1., 0.], atol=1e-6)


def test_revisits_and_parallel_edges_preserve_ambiguity():
    den = ZONE_NAMES.index('Den')
    plain = ZONE_NAMES.index('Plain')
    outside = ZONE_NAMES.index(OUTSIDE)
    assert visit_order([den, den, outside, plain, den]) == ('Den', OUTSIDE, 'Plain', 'Den')

    graph = snapshot_graph(png_route([(20, 20), (80, 20), (80, 80), (20, 80), (20, 20)]))
    a, b = (20, 20), (20, 80)
    two_paths = replace(graph, edges=(Edge((a, (20, 50), b), 60.),
                                      Edge((a, (80, 20), (80, 80), b), 180.)))
    assert dense_walk((a, b), directed_edges(two_paths)) == ()

    # An ambiguous teacher supplies geometry and coverage, but no temporal targets.
    teacher_graph = replace(graph, endpoints=(), marker_found=False, order_confident=False)
    labels = image_targets(graph, Frame(teacher_graph))
    assert labels.route is None and labels.heading is None
    assert labels.coverage[den] == 1


def test_small_raster_noise_is_weaker_than_persistent_wiggles():
    columns = np.arange(120)
    straight = np.column_stack((np.zeros(len(columns)), columns))
    noise = np.column_stack((columns % 2, columns))
    wiggles = np.column_stack((5 * np.sin(columns * 2 * np.pi / 24), columns))
    rough = [np.nanmean(local_roughness(points)[1]) for points in (straight, noise, wiggles)]
    assert rough[0] == pytest.approx(0.)
    assert rough[2] > rough[1] + .5


def test_masked_targets_are_finite_and_the_public_api_needs_only_a_png():
    png = png_route([(20, 20), (62, 20)], marker=False)
    graph = snapshot_graph(png)
    target = ImageTargets(np.zeros(len(ZONE_NAMES) - 1, dtype=np.float32), None, None, None)
    model = ImageAutoencoder()
    loss = batch_loss(model, [Example(graph, target, 0)], multitask=True)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.count_nonzero(model.coordinates.weight.grad) == 0
    result = describe_image(model, png, threshold=1.)
    assert result['embedding'].shape == (96,)
    assert result['visit_order'] is None and result['heading'] is None


def test_availability_cutoff_can_use_informative_scores_below_one_half():
    scores = np.array([.1, .2, .3, .4])
    assert availability_threshold(scores, np.array([False, True, True, False])) == pytest.approx(.2)
    assert availability_threshold(scores, np.zeros(4, dtype=bool)) == 1.
