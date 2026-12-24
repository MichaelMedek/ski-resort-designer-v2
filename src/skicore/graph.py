# Copyright (c) 2026 Michael Medek
"""The directed resort graph of runs, lifts and walks, its strong components and the core areas.

Runs split at every junction and walks never let a skier climb. The nodes are the model's nodes, then one node per
run crossing, then one per slope end's walk onto a run passing by; all of it follows from the geometry and the terrain.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from skicore.geo import F64, Arr, LocalFrame, pair_distance
from skicore.junctions import (
    Crossings,
    Places,
    Runs,
    Search,
    crossings,
    near_segments,
    nearest_places,
    runs_of,
    search_of,
    terrain_height,
)
from skicore.kinds import BIDIRECTIONAL, Reach
from skicore.model import Model
from skicore.rules import Rules
from skicore.terrain import DemWindow
from skicore.walks import Pairs, WalkKind, chain_bound, walk_directions

Ints = NDArray[np.intp]
I64 = NDArray[np.int64]
HubLink = tuple[int, int, bool]  # (a, b, both ways): a -> b is walkable


class EdgeKind(StrEnum):
    """What a graph edge is: a run sub-edge, a lift ride up or down, or a walk."""

    SLOPE = "slope"
    LIFT = "lift"
    LIFT_DOWN = "lift_down"  # the reverse ride of a gondola, aerial tram or funicular
    WALK = "walk"


@dataclass(frozen=True, eq=False)
class SkiGraph:
    """The resort graph, its edges as parallel arrays; edge e leads from edge_u[e] to edge_v[e]."""

    frame: LocalFrame
    node_ids: tuple[str, ...]  # model nodes, then crossings "x<k>", then walk places on runs "v<k>:<slope id>"
    n_model: int
    lonlat: F64
    xy: F64  # lonlat in the frame
    z: F64
    edge_u: I64
    edge_v: I64
    edge_kind: tuple[EdgeKind, ...]
    edge_entity: tuple[str, ...]  # the slope or lift id; "" for a walk
    edge_s0: F64  # where a run sub-edge starts along its slope (slope_arc); 0 for every other edge
    edge_s1: F64
    edge_length: F64
    edge_drop: F64
    hub_links: tuple[HubLink, ...]  # every walked pair
    hub_kinds: tuple[WalkKind, ...]  # the kind of each walked pair
    positions: Mapping[str, int]

    @property
    def n_nodes(self) -> int:
        """The number of nodes, model and virtual."""
        return len(self.node_ids)

    def index(self, *, node_id: str) -> int:
        """The graph index of a node.

        Args:
            node_id: A model or virtual node id.
        """
        return self.positions[node_id]

    def link_partners(self, *, node_id: str) -> frozenset[str]:
        """The model nodes that a walk within the link distance joins to a model node, either way.

        Args:
            node_id: A model node id.
        """
        i = self.index(node_id=node_id)
        ends = np.asarray([(a, b) for a, b, _ in self.hub_links], dtype=np.intp).reshape(-1, 2)
        link = np.asarray([k == WalkKind.LINK for k in self.hub_kinds], dtype=np.bool_)
        other = np.concatenate((ends[link & (ends[:, 0] == i), 1], ends[link & (ends[:, 1] == i), 0]))
        return frozenset(self.node_ids[k] for k in other[other < self.n_model].tolist())


@dataclass(frozen=True, eq=False)
class _Edges:
    u: I64
    v: I64
    kind: tuple[EdgeKind, ...]
    entity: tuple[str, ...]
    s0: F64
    s1: F64
    length: F64
    drop: F64


def _concat(*, parts: list[_Edges]) -> _Edges:
    return _Edges(
        u=np.concatenate([p.u for p in parts]),
        v=np.concatenate([p.v for p in parts]),
        kind=tuple(k for p in parts for k in p.kind),
        entity=tuple(e for p in parts for e in p.entity),
        s0=np.concatenate([p.s0 for p in parts]),
        s1=np.concatenate([p.s1 for p in parts]),
        length=np.concatenate([p.length for p in parts]),
        drop=np.concatenate([p.drop for p in parts]),
    )


@dataclass(frozen=True, eq=False)
class _Stops:
    """Stops on runs: the run, the arc length there, the run's height there and the graph node."""

    run: Ints
    arc: F64
    z: F64
    node: Ints


def _at(*, on: Places, node: Ints) -> _Stops:
    return _Stops(run=on.run, arc=on.arc, z=on.z, node=node)


def _slope_edges(*, runs: Runs, stops: list[_Stops]) -> _Edges:
    """One run sub-edge between every two consecutive stops of a run, downhill along it."""
    run = np.concatenate([s.run for s in stops])
    arc = np.concatenate([s.arc for s in stops])
    z = np.concatenate([s.z for s in stops])
    node = np.concatenate([s.node for s in stops])
    order = np.lexsort((node, arc, run))
    run, arc, z, node = run[order], arc[order], z[order], node[order]
    a = np.flatnonzero(run[:-1] == run[1:])
    return _Edges(
        u=node[a].astype(np.int64),
        v=node[a + 1].astype(np.int64),
        kind=(EdgeKind.SLOPE,) * a.size,
        entity=tuple(runs.ids[k] for k in run[a].tolist()),
        s0=arc[a],
        s1=arc[a + 1],
        length=arc[a + 1] - arc[a],
        drop=z[a] - z[a + 1],
    )


def _lift_edges(*, model: Model, index: Mapping[str, int], lonlat: F64, z: F64) -> _Edges:
    """Every lift ride up, then every ride down of a lift that runs both ways."""
    lifts = list(model.lifts.values())
    down = [x for x in lifts if x.lift_type in BIDIRECTIONAL]
    bottom = np.asarray([index[x.bottom] for x in lifts + down], dtype=np.int64)
    top = np.asarray([index[x.top] for x in lifts + down], dtype=np.int64)
    up = np.arange(bottom.size) < len(lifts)
    u, v = np.where(up, bottom, top), np.where(up, top, bottom)
    zero = np.zeros(bottom.size)
    return _Edges(
        u=u,
        v=v,
        kind=(EdgeKind.LIFT,) * len(lifts) + (EdgeKind.LIFT_DOWN,) * len(down),
        entity=tuple(x.id for x in lifts + down),
        s0=zero,
        s1=zero,
        length=pair_distance(a=lonlat[bottom].reshape(-1, 2), b=lonlat[top].reshape(-1, 2)),
        drop=z[u] - z[v],
    )


@dataclass(frozen=True, eq=False)
class _Roles:
    """What each model node is to a walk: a lift station, a slope's first or last node, a slope end no station holds."""

    station: Arr
    terminal: Arr  # a station, or a slope's first or last node: what a long walk joins
    walker: Arr  # a slope's last node that no station holds: what alone walks onto a run passing by


def walks_onto_runs(*, station: Arr, last: Arr) -> Arr:
    """Which nodes walk onto a run passing by: a slope's last node that no lift station holds (owner rule).

    A run passing a lift station joins it only where it lands on it within the merge distance.

    Args:
        station: Per node whether it is a lift station.
        last: Per node whether it is a slope's last node.
    """
    return np.asarray(last & ~station)


def _roles(*, model: Model, index: Mapping[str, int]) -> _Roles:
    """Every model node's walk role, from the lifts and slopes that hold it."""
    n = len(index)
    station = np.zeros(n, dtype=np.bool_)
    station[[index[k] for x in model.lifts.values() for k in (x.bottom, x.top)]] = True
    first = np.zeros(n, dtype=np.bool_)
    first[[index[x.nodes[0]] for x in model.slopes.values()]] = True
    last = np.zeros(n, dtype=np.bool_)
    last[[index[x.nodes[-1]] for x in model.slopes.values()]] = True
    walker = walks_onto_runs(station=station, last=last)
    return _Roles(station=station, terminal=station | first | last, walker=walker)


def _transfers(*, model: Model, index: Mapping[str, int], station: Arr, i: Ints, j: Ints) -> Arr:
    """Whether each model node pair is two lift stations that no single lift joins."""
    n = len(index)
    ends = np.asarray([(index[x.bottom], index[x.top]) for x in model.lifts.values()], dtype=np.int64).reshape(-1, 2)
    joined = np.minimum(ends[:, 0], ends[:, 1]) * n + np.maximum(ends[:, 0], ends[:, 1])
    key = np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j)
    return np.asarray(station[i] & station[j] & ~np.isin(key, joined))


def _node_pairs(*, lonlat: F64, frame: LocalFrame, pad: float, radius: float) -> tuple[Ints, Ints, F64]:
    """Every pair of model nodes at most the radius apart, measured at the pair's own latitude, i < j."""
    near = cKDTree(frame.xy_of(lonlat=lonlat)).query_pairs(r=radius * pad, output_type="ndarray").reshape(-1, 2)
    i, j = near[:, 0].astype(np.intp), near[:, 1].astype(np.intp)
    d = pair_distance(a=lonlat[i], b=lonlat[j])
    ok = np.flatnonzero(d <= radius)
    order = ok[np.lexsort((j[ok], i[ok]))]
    return i[order], j[order], d[order]


@dataclass(frozen=True, eq=False)
class _Walked:
    edges: _Edges
    links: tuple[HubLink, ...]
    kinds: tuple[WalkKind, ...]


def _links(
    *, pairs: Pairs, ab: Arr, ba: Arr, kind: tuple[WalkKind, ...]
) -> tuple[tuple[HubLink, ...], tuple[WalkKind, ...]]:
    """Every pair with a kept walk as (a, b, both ways), a -> b kept, with its kind."""
    linked = np.flatnonzero(ab | ba)
    first = np.where(ab, pairs.i, pairs.j)[linked]
    second = np.where(ab, pairs.j, pairs.i)[linked]
    links = tuple(zip(first.tolist(), second.tolist(), (ab & ba)[linked].tolist(), strict=True))
    return links, tuple(kind[k] for k in linked.tolist())


def _walk_edges(*, pairs: Pairs, onto: Arr, lonlat: F64, z: F64, on: tuple[DemWindow, Rules]) -> _Walked:
    """The kept walks: each pair's walkable directions, and no chain over steeper ground that climbs.

    A walk onto a run passing by goes onto it only, never off it to the slope end. A transfer walks through a station
    and a gentle walk climbs like a village street: neither is a step of a climbing chain over steeper ground, so the
    chain bound decides the other walks only.

    Args:
        pairs: The candidate pairs.
        onto: Per pair whether it is a slope end and its place on a run passing by.
        lonlat: Every graph node's lon/lat.
        z: Every graph node's height.
        on: The loaded DEM window, and the network scales and the height noise.
    """
    window, rules = on
    w = walk_directions(pairs=pairs, lonlat=lonlat, z=z, window=window, rules=rules)
    u = np.concatenate((pairs.i, pairs.j))
    v = np.concatenate((pairs.j, pairs.i))
    keep = np.concatenate((w.ij, w.ji & ~onto))
    walkable = np.flatnonzero(keep)
    free = np.tile(pairs.transfer | w.gentle, 2)[walkable]
    keep[walkable] = chain_bound(u=u[walkable], v=v[walkable], z=z, free=free, eps=rules.hubs.level_eps_m)
    links, kinds = _links(pairs=pairs, ab=keep[: pairs.i.size], ba=keep[pairs.i.size :], kind=w.kind)
    zero = np.zeros(int(np.sum(keep)))
    edges = _Edges(
        u=u[keep].astype(np.int64),
        v=v[keep].astype(np.int64),
        kind=(EdgeKind.WALK,) * zero.size,
        entity=("",) * zero.size,
        s0=zero,
        s1=zero,
        length=np.tile(pairs.d, 2)[keep],
        drop=z[u[keep]] - z[v[keep]],
    )
    return _Walked(edges=edges, links=links, kinds=kinds)


@dataclass(frozen=True, eq=False)
class _Junctions:
    """Where the model's nodes and runs meet: nodes on run interiors, crossings, and slope ends' places on runs."""

    stop_node: Ints
    stop_on: Places
    cross: Crossings
    walk_node: Ints
    walk_on: Places
    walk_d: F64
    roles: _Roles  # what each model node is to a walk


def _junctions(*, search: Search, nodes: F64, roles: _Roles, rules: Rules) -> _Junctions:
    """The three meeting mechanisms of nodes and runs, decided on the lines alone.

    Owner rule: a run passing by joins a station or another run's start by no walk; it lands on the node within the
    merge distance or stays apart. Only a slope's end that no station holds walks onto a run passing by.

    Args:
        search: The runs, their frame and its search-radius factor.
        nodes: (n, 2) the model nodes' lon/lat.
        roles: Every model node's walk role.
        rules: The merge and walk distances and the routing step.
    """
    runs = search.runs
    chain = runs.brk_node.astype(np.int64) * len(runs.ids) + runs.brk_run
    near = near_segments(search=search, points=nodes, radius=rules.hubs.walk_m)  # the merge distance is shorter
    stop_node, stop_on, _ = nearest_places(search=search, near=near.within(radius=rules.hubs.merge_m), stops=chain)
    stops = np.concatenate((chain, stop_node.astype(np.int64) * len(runs.ids) + stop_on.run))
    walk_node, walk_on, walk_d = nearest_places(search=search, near=near.of(points=roles.walker), stops=stops)
    return _Junctions(
        stop_node=stop_node,
        stop_on=stop_on,
        cross=crossings(search=search, spacing=rules.calibration.grid_route_m),
        walk_node=walk_node,
        walk_on=walk_on,
        walk_d=walk_d,
        roles=roles,
    )


def _run_stops(*, runs: Runs, junctions: _Junctions, n_model: int) -> list[_Stops]:
    """Every stop of every run: its chain nodes, the nodes beside it, its crossings and the walk places on it."""
    n_x = junctions.cross.on_a.run.size
    x_idx = np.arange(n_x, dtype=np.intp) + n_model
    w_idx = np.arange(junctions.walk_node.size, dtype=np.intp) + n_model + n_x
    return [
        _Stops(run=runs.brk_run, arc=runs.arc[runs.brk_vertex], z=runs.z[runs.brk_vertex], node=runs.brk_node),
        _at(on=junctions.stop_on, node=junctions.stop_node),
        _at(on=junctions.cross.on_a, node=x_idx),
        _at(on=junctions.cross.on_b, node=x_idx),
        _at(on=junctions.walk_on, node=w_idx),
    ]


def _pairs(*, model: Model, index: Mapping[str, int], search: Search, junctions: _Junctions, rules: Rules) -> Pairs:
    """Every candidate walk: model node pairs within the longest walk, and each slope end to its places on runs.

    Owner rule: beyond the link distance a walk joins stations and slope ends and starts only, never a run passing by.

    Args:
        model: The design model.
        index: The graph index of every model node.
        search: The runs, their frame and its search-radius factor.
        junctions: The slope ends' places on runs and every model node's walk role.
        rules: The link and walk distances.
    """
    hubs, roles = rules.hubs, junctions.roles
    nodes = model.lonlats(ids=index)
    i, j, d = _node_pairs(lonlat=nodes, frame=search.frame, pad=search.pad, radius=hubs.walk_m)
    hub = np.flatnonzero((d <= hubs.link_m) | (roles.terminal[i] & roles.terminal[j]))
    i, j, d = i[hub], j[hub], d[hub]
    n_w = junctions.walk_node.size
    w_idx = np.arange(n_w, dtype=np.intp) + len(index) + junctions.cross.on_a.run.size
    station = _transfers(model=model, index=index, station=roles.station, i=i, j=j) & (d <= hubs.link_m)
    return Pairs(
        i=np.concatenate((i, junctions.walk_node)),
        j=np.concatenate((j, w_idx)),
        d=np.concatenate((d, junctions.walk_d)),
        transfer=np.concatenate((station, np.zeros(n_w, dtype=np.bool_))),
    )


def build_graph(*, model: Model, window: DemWindow, rules: Rules) -> SkiGraph:
    """The directed graph of the model's runs, lifts and walks.

    Args:
        model: The design model.
        window: The loaded DEM window, for the heights of crossings and walk places and the ground of every walk.
        rules: The network scales, the height noise, the class grades and the routing step.
    """
    ids = sorted(model.nodes)
    index = {n: k for k, n in enumerate(ids)}
    nodes = model.lonlats(ids=ids)
    runs = runs_of(model=model, index=index)
    search = search_of(runs=runs, nodes=nodes)
    junctions = _junctions(search=search, nodes=nodes, roles=_roles(model=model, index=index), rules=rules)
    cross, walk_on = junctions.cross, junctions.walk_on
    lonlat = np.vstack((nodes, cross.on_a.lonlat, walk_on.lonlat))
    z = np.concatenate(
        (
            np.asarray([model.nodes[n].z for n in ids], dtype=np.float64),
            terrain_height(window=window, lonlat=cross.on_a.lonlat, what="a slope crossing"),
            terrain_height(window=window, lonlat=walk_on.lonlat, what="a walk's end on a run"),
        )
    )
    names = (
        *ids,
        *(f"x{k}" for k in range(cross.on_a.run.size)),
        *(f"v{k}:{runs.ids[r]}" for k, r in enumerate(walk_on.run.tolist())),
    )
    pairs = _pairs(model=model, index=index, search=search, junctions=junctions, rules=rules)
    # The places on runs follow the model nodes and the crossings.
    walked = _walk_edges(pairs=pairs, onto=pairs.j >= len(ids), lonlat=lonlat, z=z, on=(window, rules))
    edges = _concat(
        parts=[
            _slope_edges(runs=runs, stops=_run_stops(runs=runs, junctions=junctions, n_model=len(ids))),
            _lift_edges(model=model, index=index, lonlat=lonlat, z=z),
            walked.edges,
        ]
    )
    return SkiGraph(
        frame=search.frame,
        node_ids=names,
        n_model=len(ids),
        lonlat=lonlat,
        xy=search.frame.xy_of(lonlat=lonlat),
        z=z,
        edge_u=edges.u,
        edge_v=edges.v,
        edge_kind=edges.kind,
        edge_entity=edges.entity,
        edge_s0=edges.s0,
        edge_s1=edges.s1,
        edge_length=edges.length,
        edge_drop=edges.drop,
        hub_links=walked.links,
        hub_kinds=walked.kinds,
        positions={n: k for k, n in enumerate(names)},
    )


def adjacency(*, n: int, u: I64, v: I64) -> csr_array[np.float64, tuple[int, int]]:
    """The 0/1 adjacency of the given edges, one stored entry per node pair however many edges join it.

    Args:
        n: The number of nodes.
        u: Edge tails.
        v: Edge heads.
    """
    pair = np.unique(np.column_stack((u, v)).astype(np.int64), axis=0).reshape(-1, 2)
    return csr_array((np.ones(pair.shape[0]), (pair[:, 0], pair[:, 1])), shape=(n, n))


def strong_labels(*, graph: SkiGraph, keep: Arr) -> NDArray[np.int32]:
    """Strongly connected component labels per node over the kept edges.

    Args:
        graph: The resort graph.
        keep: Per edge whether it counts.

    Returns:
        The component label of each graph node.
    """
    adj = adjacency(n=graph.n_nodes, u=graph.edge_u[keep], v=graph.edge_v[keep])
    _, labels = connected_components(adj, directed=True, connection="strong")
    return np.asarray(labels, dtype=np.int32)


def scc_labels(*, graph: SkiGraph) -> NDArray[np.int32]:
    """Strongly connected component labels per node, riding lifts down where they run both ways.

    Args:
        graph: The resort graph.

    Returns:
        The component label of each graph node.
    """
    return strong_labels(graph=graph, keep=np.ones(graph.edge_u.size, dtype=np.bool_))


def skiable_labels(*, graph: SkiGraph) -> NDArray[np.int32]:
    """Strong components without riding a lift down.

    A skier gets between any two nodes of one component by skiing, walking and riding up.

    Args:
        graph: The resort graph.

    Returns:
        The component label of each graph node.
    """
    return skiable_within(graph=graph, usable=np.ones(graph.edge_u.size, dtype=np.bool_))


def skiable_within(*, graph: SkiGraph, usable: Arr) -> NDArray[np.int32]:
    """Strong components without riding a lift down, over the usable edges only.

    Args:
        graph: The resort graph.
        usable: Per edge whether a skier may use it.

    Returns:
        The component label of each graph node.
    """
    return strong_labels(
        graph=graph, keep=usable & np.asarray([k != EdgeKind.LIFT_DOWN for k in graph.edge_kind], dtype=np.bool_)
    )


@dataclass(frozen=True, eq=False)
class Core:
    """The core areas: every strong component holding both stations of a lift, a ski circuit."""

    labels: NDArray[np.int32]
    core_labels: frozenset[int]
    exists: bool
    reached: NDArray[np.bool_]  # per graph node: whether a way from a core area leads to it

    def reach(self, *, u: int, v: int) -> Reach:
        """How an object from u to v stands to the core areas.

        Outside a core, a way from a core to its start makes it a dead end: a way on from its end back into a core
        would put both ends into that core's strong component.

        Args:
            u: Graph index of its start.
            v: Graph index of its end.

        Returns:
            Inside a core, a dead end or disconnected.
        """
        inside = self.in_core(u=u, v=v)
        reached = bool(self.reached.item(u))
        if inside:
            return Reach.CORE
        elif reached:
            return Reach.DEAD_END
        elif not reached:
            return Reach.DISCONNECTED
        else:
            assert_never(reached)

    def in_core(self, *, u: int, v: int) -> bool:
        """Whether an object from u to v lies inside one core area.

        Args:
            u: Graph index of its start.
            v: Graph index of its end.

        Returns:
            True when both ends lie in one core component.
        """
        lu = self.labels.item(u)
        return lu in self.core_labels and lu == self.labels.item(v)


def core(*, graph: SkiGraph, model: Model) -> Core:
    """Every strong component holding both stations of a lift is a core area, a circuit only a lift closes.

    Each loaded resort's own network is one; the flags exist only once one such component exists.

    Args:
        graph: The resort graph.
        model: The design model whose lifts are counted.
    """
    labels = scc_labels(graph=graph)
    lifts = list(model.lifts.values())
    bottom = labels[np.asarray([graph.index(node_id=x.bottom) for x in lifts], dtype=np.intp)].astype(np.int64)
    top = labels[np.asarray([graph.index(node_id=x.top) for x in lifts], dtype=np.intp)].astype(np.int64)
    per = np.bincount(bottom[bottom == top], minlength=int(np.amax(labels, initial=-1)) + 1)
    cores = frozenset(np.flatnonzero(per).tolist())
    reached = _reached(graph=graph, sources=np.flatnonzero(np.isin(labels, list(cores))))
    return Core(labels=labels, core_labels=cores, exists=bool(cores), reached=reached)


def _reached(*, graph: SkiGraph, sources: NDArray[np.intp]) -> NDArray[np.bool_]:
    """Per graph node whether a way from one of the sources leads to it, over every edge the core areas use."""
    if sources.size == 0:
        return np.zeros(graph.n_nodes, dtype=np.bool_)
    elif sources.size > 0:
        adj = adjacency(n=graph.n_nodes, u=graph.edge_u, v=graph.edge_v)
        dist = dijkstra(adj, directed=True, indices=sources, unweighted=True, min_only=True)
        out: NDArray[np.bool_] = np.isfinite(np.asarray(dist, dtype=np.float64))
        return out
    else:
        msg = "unreachable: there are sources or none"
        raise ValueError(msg)
