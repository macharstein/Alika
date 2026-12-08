"""Sparse trajectory encoder, ordered decoder, and causal zone predictor."""

from collections import defaultdict
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import CHANGE_FEATURE_WIDTH, DEN_XY, waterhole_features

from .trajectory import arc_positions, image_coordinates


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


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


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


class NextZoneModel(nn.Module):
    def __init__(self, token_width, number_of_zones, sequence_model='transformer', use_route=True,
                 *, zone_names=None, use_gps=False, factorized=False, waterhole_context=False, robust_gps=False):
        super().__init__()
        self.sequence_model = sequence_model
        self.encoder = TrajectoryEncoder() if use_route else None
        self.event_embedding = nn.Linear(token_width, ROUTE_WIDTH)
        self.report_embedding = nn.Linear(token_width, ROUTE_WIDTH)
        self.route_embedding = nn.Linear(ROUTE_WIDTH, ROUTE_WIDTH, bias=False) if use_route else None
        self.gps_embedding = nn.Linear(3, ROUTE_WIDTH, bias=False) if use_gps else None
        self.zone_names = tuple(zone_names) if zone_names is not None else ()
        self.waterhole_context = waterhole_context
        self.robust_gps = robust_gps
        if sequence_model == 'transformer':
            layer = nn.TransformerEncoderLayer(
                d_model=ROUTE_WIDTH, nhead=4, dim_feedforward=192, dropout=0.1,
                activation='gelu', batch_first=True, norm_first=True,
            )
            self.temporal = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        elif sequence_model == 'gru':
            self.temporal = nn.GRU(ROUTE_WIDTH, ROUTE_WIDTH, num_layers=2, dropout=0.1, batch_first=True)
        else:
            raise ValueError(f'Unsupported sequence model {sequence_model}')
        self.head = nn.Sequential(nn.LayerNorm(ROUTE_WIDTH), nn.Linear(ROUTE_WIDTH, number_of_zones))
        if factorized and (len(self.zone_names) != number_of_zones or number_of_zones < 2):
            raise ValueError('The zone-change head needs the ordered zone vocabulary')
        change_width = ROUTE_WIDTH + (CHANGE_FEATURE_WIDTH if waterhole_context else 0)
        self.change_head = nn.Linear(change_width, 1) if factorized else None
        self.flat_context = (nn.Linear(CHANGE_FEATURE_WIDTH, number_of_zones, bias=False)
                             if waterhole_context and not factorized else None)

    def report_graph(self, graph, fix):
        """Anchor the graph readout to GPS while keeping its cached node embeddings."""
        if self.gps_embedding is None or not fix[2] or not graph.nodes:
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
            if not self.robust_gps or fix[2] or not graph.nodes:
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
        if self.gps_embedding is None:
            gps = np.zeros_like(gps)
        events = day.change_events
        if events is None:
            events = np.zeros((len(gps), 4), dtype=np.float32)
        return np.column_stack((waterhole_features(gps), events))

    def forward(self, days, route_vectors=None):
        """Return one [report count, zone count] tensor per day."""
        device = self.head[-1].weight.device
        width = days[0].tokens.shape[1]
        max_length = max(len(day.tokens) for day in days)
        values = np.zeros((len(days), max_length, width), dtype=np.float32)
        padding = np.ones((len(days), max_length), dtype=bool)
        rows, positions = [], []
        for i, day in enumerate(days):
            length = len(day.tokens)
            values[i, :length] = day.tokens
            padding[i, :length] = False
            rows.extend([i] * len(day.report_positions))
            positions.extend(day.report_positions)
        values = torch.as_tensor(values, device=device)
        rows, positions = indices(rows, device), indices(positions, device)
        tokens = self.event_embedding(values)
        report_tokens = self.report_embedding(values[rows, positions])
        if self.gps_embedding is not None:
            fixes = np.concatenate([self.report_fixes(day) for day in days])
            report_tokens = report_tokens + self.gps_embedding(torch.as_tensor(fixes, device=device))
        if self.encoder is not None:
            if route_vectors is None:
                route_vectors = self.encoder([graph for day in days for graph in self.report_graphs(day)])
            report_tokens = report_tokens + self.route_embedding(route_vectors)
        tokens[rows, positions] = report_tokens
        if self.sequence_model == 'gru':
            hidden, _ = self.temporal(tokens)
        else:
            causal = torch.ones(max_length, max_length, dtype=torch.bool, device=device).triu(diagonal=1)
            hidden = self.temporal(tokens, mask=causal, src_key_padding_mask=torch.as_tensor(padding, device=device))
        features = self.head[0](hidden[rows, positions])
        scores = self.head[1](features)
        if self.waterhole_context:
            context = torch.as_tensor(np.concatenate([self.change_context(day) for day in days]), device=device)
            if self.flat_context is not None:
                scores = scores + self.flat_context(context)
        if self.change_head is not None:
            current = indices([self.zone_names.index(zone) for day in days for zone in day.current_zones], device)
            change_features = features
            if self.waterhole_context:
                change_features = torch.cat((features, context), dim=1)
            scores = zone_change_log_probs(self.change_head(change_features), scores, current)
        return scores.split([len(day.report_positions) for day in days])

    @torch.no_grad()
    def predict_day(self, day, *, measure_updates=False):
        """Score reports with daily graph caching. Returns raw scores and cache work."""
        if self.training:
            raise ValueError('Call model.eval() before prediction')
        vectors = None
        work = []
        if self.encoder is not None:
            cache = None
            embeddings = []
            device = next(self.parameters()).device
            for graph in self.report_graphs(day):
                if measure_updates:
                    synchronize(device)
                    start = perf_counter()
                vector, cache, refreshed = self.encoder.encode_update(graph, cache)
                elapsed = None
                if measure_updates:
                    synchronize(device)
                    elapsed = (perf_counter() - start) * 1000
                embeddings.append(vector)
                work.append({'node_layers': sum(refreshed[1:]), 'update_ms': elapsed})
            vectors = torch.stack(embeddings)
        return self([day], route_vectors=vectors)[0], work
