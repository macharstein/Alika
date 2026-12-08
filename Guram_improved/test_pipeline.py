"""Focused checks for graph topology, causality, and checkpoint continuation."""

from dataclasses import replace
from io import BytesIO

import pandas as pd
from PIL import Image, ImageDraw
import pytest
import torch

from Guram_improved.benchmark import baseline_functions, evaluate_baseline
from Guram_improved.data import get_ai_input, get_ai_tables, make_day_examples, trace_reports, waterhole_features
from Guram_improved.model import NextZoneModel, TrajectoryEncoder, zone_change_log_probs
from Guram_improved.training import DayPredictor, RunSettings, predict_checkpoint, read_checkpoint, train_pipeline
from Guram_improved.trajectory import Edge, Graph, TrajectoryTracker, Walk, build_graph, walk_route
from Guram_improved.workflow import open_store, prepare_smoke_data


@pytest.fixture(scope='module', autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def stores(tmp_path_factory):
    folder = tmp_path_factory.mktemp('alika-fixtures')
    paths = prepare_smoke_data(folder)
    return {split: open_store(path, folder) for split, path in paths.items()}


def make_png(points, marker=None, size=101):
    image = Image.new('RGB', (size, size))
    draw = ImageDraw.Draw(image)
    if points:
        draw.line([(col, row) for row, col in points], fill='white', width=1)
    if marker is not None:
        row, col = marker
        draw.ellipse((col - 2, row - 2, col + 2, row + 2), fill='white')
    stream = BytesIO()
    image.save(stream, format='PNG')
    return stream.getvalue()


def test_figure_eight_keeps_both_closed_loops():
    center = (8, 8)
    left = {(8, 4), (7, 5), (6, 6), (7, 7), center, (9, 7), (10, 6), (9, 5)}
    right = {(8, 12), (7, 11), (6, 10), (7, 9), center, (9, 9), (10, 10), (9, 11)}
    graph, chains = build_graph(left | right, (16, 16), 3, set(), {})
    assert sum(pixels[0] == pixels[-1] == center for pixels in chains) == 2
    assert sum(center in (edge.pixels[0], edge.pixels[-1]) for edge in graph.edges) == 4
    assert len(graph.edges) - len(graph.nodes) + 1 == 2


def test_crossing_prefers_smooth_continuation_but_keeps_hard_turn():
    west, center, east, north, south = (10, 0), (10, 10), (10, 20), (0, 10), (20, 10)
    edges = tuple(Edge((center, end), 10.0) for end in (west, east, north, south))
    graph = Graph((21, 21), (west, center, east, north, south), edges)
    start = Walk((west,), (west,), frozenset(), (), 0.0, True)
    walks = walk_route(graph, [(start, (1.0, 0.0))], (east, north), {0})
    assert walks[0].points == (west, center, east)
    hard_turn = walk_route(graph, [(start, (1.0, 0.0))], (north,), {0, 2})
    assert hard_turn[0].points == (west, center, north)


def test_endpoint_retrace_and_blank_frame_are_causal():
    tracker = TrajectoryTracker()
    assert not tracker.update(make_png([])).graph.nodes
    points = [(20, 20), (20, 80)]
    first = tracker.update(make_png(points, (20, 80)))
    assert first.graph.marker_found
    assert first.graph.endpoints[0][1] > 70
    repeated = tracker.update(make_png(points, (20, 80)))
    assert repeated.graph.nodes == first.graph.nodes and repeated.graph.edges == first.graph.edges
    assert not repeated.graph.new_nodes and not repeated.graph.order_confident
    retrace = tracker.update(make_png(points, (20, 40)))
    assert retrace.graph.marker_found and not retrace.graph.order_confident
    assert abs(retrace.graph.endpoints[0][1] - 40) <= 3


def test_encoder_updates_only_affected_neighborhoods():
    def chain(count):
        nodes = tuple((10, i) for i in range(count))
        return Graph((41, 41), nodes, tuple(Edge((a, b), 1.0) for a, b in zip(nodes, nodes[1:])),
                     endpoints=(nodes[-1],))

    encoder = TrajectoryEncoder().eval()
    cache = None
    for step, length in enumerate((30, 30, 33, 28)):
        graph = chain(length)
        with torch.no_grad():
            cached, cache, work = encoder.encode_update(graph, cache)
            recomputed = encoder([graph])[0]
        torch.testing.assert_close(cached, recomputed, rtol=2e-5, atol=2e-6)
        if step < 2:
            assert work == ([30] * 4 if step == 0 else [0] * 4)
        else:
            assert sum(work) < length * 4
    empty = Graph((41, 41), (), ())
    vector, _, work = encoder.encode_update(empty, cache)
    torch.testing.assert_close(vector, encoder([empty])[0], rtol=2e-5, atol=2e-6)
    assert work == [0] * 4


def test_visit_order_changes_readout_without_refreshing_geometry():
    points = ((10, 4), (10, 10), (10, 16))
    graph = Graph((21, 21), points, tuple(Edge((a, b), 6.0) for a, b in zip(points, points[1:])),
                  ordered_visits=points)
    encoder = TrajectoryEncoder().eval()
    forward, cache, _ = encoder.encode_update(graph)
    reversed_graph = replace(graph, ordered_visits=points[::-1])
    backward, _, work = encoder.encode_update(reversed_graph, cache)
    assert work == [0] * 4 and not torch.allclose(forward, backward)
    torch.testing.assert_close(backward, encoder([reversed_graph])[0], rtol=2e-5, atol=2e-6)


def test_two_stage_loss_matches_binary_and_changed_destination_terms():
    gate = torch.tensor([[0.7], [-0.3]], requires_grad=True)
    destination = torch.tensor([[8., 1., 0.], [1., 9., 2.]], requires_grad=True)
    current = torch.tensor([0, 1])
    target = torch.tensor([0, 2])
    joint = zone_change_log_probs(gate, destination, current)
    torch.testing.assert_close(joint.exp().sum(1), torch.ones(2))
    torch.testing.assert_close(joint.exp()[[0, 1], current], torch.sigmoid(-gate).flatten())
    loss = torch.nn.functional.nll_loss(joint, target, reduction='sum')
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        gate.flatten(), torch.tensor([0., 1.]), reduction='sum',
    ) - torch.log_softmax(destination[1, [0, 2]], dim=0)[1]
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.count_nonzero(destination.grad[0]) == 0
    assert destination.grad[1, 1] == 0
    assert torch.count_nonzero(destination.grad[1]) == 2
    assert torch.isfinite(gate.grad).all()


def test_report_gps_is_causal_and_anchors_the_graph(stores):
    store = stores['val']
    reports, logs = store.get_tables(1)
    day = store.get(1)
    model = NextZoneModel(day.inputs.tokens.shape[-1], len(store.zones), zone_names=store.zones,
                          use_gps=True, factorized=True).eval()
    graph = day.inputs.graphs[0]
    known_node = graph.nodes[0]
    h, w = graph.size
    changed = reports.copy()
    changed.loc[0, ['gps_x_km', 'gps_y_km']] = [known_node[1] / (w-1) * 10, (1-known_node[0] / (h-1)) * 10]
    altered = make_day_examples(changed, logs, day.frames, store.categories, store.zones)
    assert model.report_graph(graph, altered.inputs.gps[0]).endpoints == (known_node,)

    changed = reports.copy()
    changed.loc[1, 'gps_x_km'] = 0.0
    altered = make_day_examples(changed, logs, day.frames, store.categories, store.zones)
    with torch.no_grad():
        before, after = model([day.inputs, altered.inputs])
    torch.testing.assert_close(before[0], after[0], rtol=2e-5, atol=2e-6)
    assert not torch.allclose(before[1], after[1])

    stream = DayPredictor(model, store.categories, store.zones)
    for i, checkpoint in enumerate(day.inputs.checkpoints[:2]):
        _, scores = stream.predict(*get_ai_input(reports, logs, checkpoint))
        torch.testing.assert_close(scores[0], before[i], rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('factorized', [False, True])
def test_waterhole_features_and_missing_fix_use_only_visible_history(stores, factorized):
    store = stores['val']
    reports, logs = store.get_tables(1)
    day = store.get(1)
    gps = day.inputs.gps.copy()
    gps[:3] = [[0.55, 0.65, 1], [0, 0, 0], [0.70, 0.65, 1]]
    spatial = waterhole_features(gps)
    assert spatial[:3].flatten().tolist() == pytest.approx([.2, 1, 0, 0, 0, 0, 0, 0, .05, 1, .15, 1])

    drink = logs.iloc[[0]].copy()
    drink['time'] = reports.iloc[1].time
    drink['id'] = logs.id.max() + 1
    drink['logs'] = [{'event_name': 'DRINK', 'zone': 'Waterhole', 'weather': 'clear'}]
    changed = make_day_examples(reports, pd.concat([logs, drink]), day.frames, store.categories, store.zones)
    assert changed.inputs.change_events[0].tolist() == day.inputs.change_events[0].tolist()
    assert changed.inputs.change_events[1, :2].tolist() == [0, 1]
    assert changed.inputs.change_events[2, :2].tolist() == pytest.approx([.125, 1])

    model = NextZoneModel(day.inputs.tokens.shape[-1], len(store.zones), zone_names=store.zones,
                          use_gps=True, factorized=factorized, waterhole_context=True, robust_gps=True).eval()
    assert (model.flat_context is None) == factorized
    reports.loc[1, ['gps_x_km', 'gps_y_km']] = float('nan')
    outage = make_day_examples(reports, logs, day.frames, store.categories, store.zones)
    stream = DayPredictor(model, store.categories, store.zones)
    with torch.no_grad():
        packed = model([outage.inputs])[0]
    for i, checkpoint in enumerate(day.inputs.checkpoints[:3]):
        _, scores = stream.predict(*get_ai_input(reports, logs, checkpoint))
        torch.testing.assert_close(scores[0], packed[i], rtol=2e-5, atol=2e-6)


def test_den_anchor_follows_connected_fresh_endpoint(stores):
    day = stores['val'].get(1).inputs
    model = NextZoneModel(day.tokens.shape[-1], 8, use_gps=True, robust_gps=True).eval()
    den, middle, tip = (20, 20), (20, 40), (20, 60)
    graph = Graph((101, 101), (den, middle, tip), (Edge((den, middle), 20), Edge((middle, tip), 20)),
                  (den, middle, tip), (den,), marker_found=True)
    repeat = replace(graph, new_nodes=())
    outage = replace(day, graphs=(graph, repeat), gps=day.gps[:2] * 0)
    anchored = model.report_graphs(outage)
    assert [g.endpoints for g in anchored] == [(tip,), (tip,)]
    assert not any(g.marker_found for g in anchored)


def test_label_parity_and_future_inputs(stores):
    store = stores['train']
    reports, logs = get_ai_tables(1, store.path)
    targets = make_day_examples(reports, logs, trace_reports(reports), store.categories, store.zones)
    baseline = baseline_functions()['get_target_zone']
    assert targets.targets == tuple(baseline(logs, stamp, 1) for stamp in targets.target_times)
    assert targets.target_times[-1].hour == 5
    assert targets.target_times[-1].date() > targets.inputs.checkpoints[-2].date()
    cutoff = targets.inputs.checkpoints[0]
    visible_reports, visible_logs = get_ai_input(reports, logs, cutoff)
    assert len(visible_reports) == 1 and visible_logs['time'].le(cutoff).all()
    changed_reports = reports.copy()
    changed_reports.loc[1, 'png'] = make_png([(50, 50), (100, 150)], (100, 150), size=250)
    changed_logs = logs.copy()
    row = changed_logs.index[changed_logs['time'] == targets.target_times[0]][0]
    changed_logs.at[row, 'logs'] = {'event_name': 'ENTER_DEN', 'zone': 'Den', 'weather': 'clear'}
    changed = make_day_examples(changed_reports, changed_logs, trace_reports(changed_reports), store.categories, store.zones)
    assert targets.targets[0] == 'Kopje' and changed.targets[0] == 'Den'
    model = NextZoneModel(targets.inputs.tokens.shape[-1], len(store.zones)).eval()
    with torch.no_grad():
        before, after = model([targets.inputs, changed.inputs])
    torch.testing.assert_close(before[0], after[0], rtol=2e-5, atol=2e-6)


def test_resume_matches_uninterrupted_run(stores, tmp_path):
    train, val = stores['train'], stores['val']
    settings = RunSettings(device='cpu', batch_size=2, train_epochs=1)
    direct_path, resumed_path = tmp_path / 'direct.pt', tmp_path / 'resumed.pt'
    train_pipeline(train, val, direct_path, settings, name='logs_only')
    train_pipeline(train, val, resumed_path, settings, name='logs_only', stop_after_batches=1)
    train_pipeline(train, val, resumed_path, settings, name='logs_only', resume=True)
    direct, resumed = read_checkpoint(direct_path), read_checkpoint(resumed_path)
    assert direct['progress'] == resumed['progress']
    for key, tensor in direct['weights'].items():
        torch.testing.assert_close(tensor, resumed['weights'][key], rtol=0, atol=0)


def test_streaming_forecast_only_encodes_new_reports(stores):
    store = stores['val']
    reports, logs = get_ai_tables(1, store.path)
    day = store.get(1)
    model = NextZoneModel(day.inputs.tokens.shape[-1], len(store.zones)).eval()
    stream = DayPredictor(model, store.categories, store.zones)
    for checkpoint in day.inputs.checkpoints[:3]:
        prefix = get_ai_input(reports, logs, checkpoint)
        zone, streamed = stream.predict(*prefix)
        assert len(stream.last_updates) == 1
        expected_zone, expected = predict_checkpoint(model, *prefix, store.categories, store.zones)
        assert zone == expected_zone
        torch.testing.assert_close(streamed, expected, rtol=2e-5, atol=2e-6)
        stream.predict(*prefix)
        assert not stream.last_updates


def test_baseline_checkpoint_runs_on_the_same_fixture_rows(stores):
    store = stores['val']
    predictions = evaluate_baseline(store, batch_size=2, device='cpu')
    assert len(predictions) == 21
    actual_targets = predictions.groupby('day_id')['target_zone'].agg(tuple)
    expected = pd.Series({day_id: store.get(day_id).targets for day_id in store.day_ids})
    assert actual_targets.to_dict() == expected.to_dict()
