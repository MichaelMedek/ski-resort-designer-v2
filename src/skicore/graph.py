# Copyright (c) 2026 Michael Medek
"""The directed resort graph of runs, lifts and walks, its strong components and the core areas.

Runs split at every junction, and walks join lift stations both ways, no direction climbing beyond the height noise
but a station transfer between real lifts nothing else replaces; all of it follows from the geometry and the terrain.
"""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cached_property
from types import MappingProxyType
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra
from scipy.spatial import cKDTree

from skicore.geo import F64, Arr, LocalFrame, frame_for, pair_distance
from skicore.junctions import (
    Crossings,
    Places,
    Runs,
    Search,
    crossings,
    node_stops,
    runs_of,
    search_of,
    terrain_height,
)
from skicore.kinds import LiftOrigin, Reach
from skicore.model import Model, frozen_map
from skicore.rules import Rules
from skicore.terrain import DemWindow
from skicore.walks import PairEnd, Pairs, WalkKind, Walks, walk_directions

Ints = NDArray[np.intp]
I64 = NDArray[np.int64]
HubLink = tuple[int, int, bool]  # (a, b, both ways): a -> b is walkable


class EdgeKind(StrEnum):
    """What a graph edge is: a run sub-edge, a lift ride up or down, or a walk."""

    SLOPE = "slope"
    LIFT = "lift"
    LIFT_DOWN = "lift_down"  # the reverse ride of a lift that also rides down
    WALK = "walk"


# How an object stands to the core areas, by the rank Core.reaches gives it: inside one, a dead end, disconnected.
REACH_ORDER: Final[tuple[Reach, ...]] = tuple(Reach)
# Each edge kind's code in SkiGraph.edge_code, in the kinds' order.
EDGE_CODE: Final[Mapping[EdgeKind, int]] = MappingProxyType({k: code for code, k in enumerate(EdgeKind)})


@dataclass(frozen=True, eq=False)
class SkiGraph:
    """The resort graph, its edges as parallel arrays; edge e leads from edge_u[e] to edge_v[e]."""

    frame: LocalFrame
    node_ids: tuple[str, ...]  # model nodes, then crossings "x<k>"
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

    @cached_property
    def edge_code(self) -> NDArray[np.int8]:
        """Each edge's kind as its EDGE_CODE, built once per graph, so every kind mask is one vector comparison."""
        return np.fromiter((EDGE_CODE[k] for k in self.edge_kind), dtype=np.int8, count=len(self.edge_kind))

    def of_kind(self, *, kinds: Collection[EdgeKind]) -> NDArray[np.bool_]:
        """Per edge whether its kind is one of the given ones.

        Args:
            kinds: The edge kinds.
        """
        codes = np.fromiter((EDGE_CODE[k] for k in kinds), dtype=np.int8, count=len(kinds))
        return np.isin(self.edge_code, codes)

    @cached_property
    def entities(self) -> tuple[tuple[str, ...], NDArray[np.intp]]:
        """The distinct slope and lift ids of the edges, in first use, and each edge's index into them."""
        first: dict[str, int] = {}
        inverse = np.fromiter(
            (first.setdefault(e, len(first)) for e in self.edge_entity), dtype=np.intp, count=len(self.edge_entity)
        )
        return tuple(first), inverse

    def entity_mask(self, *, kinds: Collection[EdgeKind], holds: Callable[[str], bool]) -> NDArray[np.bool_]:
        """Per edge whether its kind is one of the given ones and its slope or lift holds, asked once per id.

        Args:
            kinds: The edge kinds.
            holds: Whether a slope or lift id of an edge of these kinds holds.
        """
        of = self.of_kind(kinds=kinds)
        names, inverse = self.entities
        used = np.unique(inverse[of])
        held = np.zeros(len(names), dtype=np.bool_)
        held[used] = np.fromiter((holds(names[i]) for i in used.tolist()), dtype=np.bool_, count=used.size)
        return of & held[inverse]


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
    down = [x for x in lifts if x.rides_down]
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
class _Stations:
    """Per model node whether riders leave a lift there and whether they board one, and every lift's (bottom, top)."""

    leave: Arr
    board: Arr
    lifts: I64


def _stations(*, model: Model, index: Mapping[str, int]) -> _Stations:
    """Every lift's stations among the model nodes.

    Riders leave a lift at its top and board at its bottom, and do both at both stations of a lift that also rides down.
    """
    lifts = np.asarray([(index[x.bottom], index[x.top]) for x in model.lifts.values()], dtype=np.int64).reshape(-1, 2)
    both = [(index[x.bottom], index[x.top]) for x in model.lifts.values() if x.rides_down]
    down = np.asarray(both, dtype=np.int64).reshape(-1, 2)
    leave, board = np.zeros((2, len(index)), dtype=np.bool_)
    leave[lifts[:, 1]] = True
    leave[down[:, 0]] = True
    board[lifts[:, 0]] = True
    board[down[:, 1]] = True
    return _Stations(leave=leave, board=board, lifts=lifts)


def _one_lift(*, n: int, lifts: I64, i: Ints, j: Ints) -> Arr:
    """Whether each model node pair is the two stations of one lift."""
    joined = np.minimum(lifts[:, 0], lifts[:, 1]) * n + np.maximum(lifts[:, 0], lifts[:, 1])
    key = np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j)
    return np.asarray(np.isin(key, joined))


def _node_pairs(*, lonlat: F64, frame: LocalFrame, pad: float, radius: float) -> tuple[Ints, Ints, F64]:
    """Every pair of model nodes at most the radius apart, measured at the pair's own latitude, i < j."""
    near = cKDTree(frame.xy_of(lonlat=lonlat)).query_pairs(r=radius * pad, output_type="ndarray").reshape(-1, 2)
    i, j = near[:, 0].astype(np.intp), near[:, 1].astype(np.intp)
    d = pair_distance(a=lonlat[i], b=lonlat[j])
    ok = np.flatnonzero(d <= radius)
    order = ok[np.lexsort((j[ok], i[ok]))]
    return i[order], j[order], d[order]


@dataclass(frozen=True, eq=False)
class _WalkSet:
    """Walked pairs of model nodes, i < j: which ways each leads, its distance and its kind."""

    i: Ints
    j: Ints
    ij: Arr
    ji: Arr
    d: F64
    kind: tuple[WalkKind, ...]

    def where(self, *, at: Arr) -> "_WalkSet":
        """The pairs where the mask holds."""
        k = np.flatnonzero(at)
        return _WalkSet(
            i=self.i[k],
            j=self.j[k],
            ij=self.ij[k],
            ji=self.ji[k],
            d=self.d[k],
            kind=tuple(self.kind[x] for x in k.tolist()),
        )


@dataclass(frozen=True, eq=False)
class _Walked:
    edges: _Edges
    links: tuple[HubLink, ...]
    kinds: tuple[WalkKind, ...]


def _walked(*, walks: _WalkSet, z: F64) -> _Walked:
    """The walk edges, one per way each pair leads, and every pair as (a, b, both ways) with a -> b walkable."""
    u = np.concatenate((walks.i[walks.ij], walks.j[walks.ji])).astype(np.int64)
    v = np.concatenate((walks.j[walks.ij], walks.i[walks.ji])).astype(np.int64)
    zero = np.zeros(u.size)
    first = np.where(walks.ij, walks.i, walks.j)
    second = np.where(walks.ij, walks.j, walks.i)
    edges = _Edges(
        u=u,
        v=v,
        kind=(EdgeKind.WALK,) * u.size,
        entity=("",) * u.size,
        s0=zero,
        s1=zero,
        length=np.concatenate((walks.d[walks.ij], walks.d[walks.ji])),
        drop=z[u] - z[v],
    )
    links = tuple(zip(first.tolist(), second.tolist(), (walks.ij & walks.ji).tolist(), strict=True))
    return _Walked(edges=edges, links=links, kinds=walks.kind)


@dataclass(frozen=True, eq=False)
class _Transfers:
    """Per model node whether a completing transfer may leave it and lead into it, and each runless station's run node.

    A real station no slope holds is joined both ways to its own run node, the one the import gave it.
    """

    out_of: Arr
    into: Arr
    run_node: I64  # per model node, the run node of the runless real station it is, else -1

    def allowed(self, *, u: I64, v: I64) -> Arr:
        """Per walk u -> v whether the second pass may build it, its distance and ground aside."""
        station_walk = self.out_of[u] & self.into[v]
        to_runless = (self.run_node[v] == u) & self.into[v]
        from_runless = (self.run_node[u] == v) & self.out_of[u]
        return np.asarray(station_walk | to_runless | from_runless)


@dataclass(frozen=True, eq=False)
class _WalkEnds:
    """Where a walk may lead: the lift stations among the model nodes, those of real lifts, the slopes and the rides."""

    stations: _Stations
    real: _Transfers  # where a completing transfer may leave and enter: real lifts' stations and real runs' nodes
    slopes: _Edges
    lifts: _Edges
    gap: F64  # per candidate pair, the distance of its ends measured at their real lifts' own mapped stations


def _mapped_gaps(*, model: Model, index: Mapping[str, int], pairs: Pairs, merge_m: float) -> F64:
    """Per pair the least distance between its ends' places: each node, and every real lift's mapped station on it.

    A node holding several lifts' stations sits at their median; each real lift's station as mapped, within the merge
    distance of its node, is where that lift's riders leave or board, so two stations are measured there.

    Args:
        model: The design.
        index: The graph index of every model node.
        pairs: The candidate pairs.
        merge_m: The learned merge distance, m.
    """
    place, start, count = _places(model=model, index=index, merge_m=merge_m)
    ci, cj = count[pairs.i], count[pairs.j]
    combos = ci * cj
    first = np.cumsum(combos) - combos
    row = np.repeat(np.arange(pairs.i.size, dtype=np.intp), combos)
    k = np.arange(row.size, dtype=np.intp) - first[row]
    d = pair_distance(a=place[start[pairs.i][row] + k // cj[row]], b=place[start[pairs.j][row] + k % cj[row]])
    return np.asarray(np.minimum.reduceat(d, first), dtype=np.float64).reshape(-1)


def _places(*, model: Model, index: Mapping[str, int], merge_m: float) -> tuple[F64, Ints, Ints]:
    """Every node's places, grouped by node: the node, then its real lifts' mapped stations within the merge distance.

    Returns:
        The places' lon/lat, and each node's first place and number of places.
    """
    nodes = model.lonlats(ids=index)
    ends = [
        (index[n], s.line[k]) for x in model.lifts.values() for s in x.sources for k, n in ((0, x.bottom), (-1, x.top))
    ]
    at = np.asarray([k for k, _ in ends], dtype=np.intp)
    mapped = np.asarray([ll for _, ll in ends], dtype=np.float64).reshape(-1, 2)
    on = pair_distance(a=nodes[at], b=mapped) <= merge_m
    owner = np.concatenate((np.arange(len(index), dtype=np.intp), at[on]))
    order = np.argsort(owner, kind="stable")
    count = np.bincount(owner, minlength=len(index)).astype(np.intp)
    return np.vstack((nodes, mapped[on]))[order], np.cumsum(count) - count, count


def _real_lifts(*, model: Model) -> Model:
    """The design with its imported lifts only: a placed, generated or proposed lift takes no part in a transfer."""
    real = {k: x for k, x in model.lifts.items() if x.origin == LiftOrigin.REAL}
    return replace(model, lifts=frozen_map(d=real))


def _transfers(*, model: Model, index: Mapping[str, int], link_m: float) -> _Transfers:
    """The nodes a completing transfer leaves and the real lift stations it enters.

    Owner rule: a transfer leaves a station where riders leave a real lift, or the end of a real run, and enters a
    station where riders board a real lift or a real run starts; a real station at which no run ends is joined both
    ways to the node the import gave it on the nearest real run; a drawn or proposed object takes no part.
    """
    real = _stations(model=_real_lifts(model=model), index=index)
    runs = [x.nodes for x in model.slopes.values() if x.sources]  # a real run has its imported sources
    ends, starts = np.zeros((2, len(index)), dtype=np.bool_)
    ends[np.asarray([index[n[-1]] for n in runs], dtype=np.intp)] = True
    starts[np.asarray([index[n[0]] for n in runs], dtype=np.intp)] = True
    station = real.leave | real.board
    return _Transfers(
        out_of=real.leave | ends,
        into=real.board | (station & starts),
        run_node=_run_nodes(model=model, index=index, link_m=link_m),
    )


def runless_station_nodes(*, model: Model, link_m: float) -> dict[str, str]:
    """Per real lift station no slope holds, its run node: the nearest node of a real run within the link distance.

    Owner rule (real resorts stay whole): the import gives such a station a node on the nearest real run, where a walk
    joins them both ways; this one choice names that node for the walks and for the pass-node cleanup alike.

    Args:
        model: The design.
        link_m: The learned link distance, m.
    """
    held = {n for s in model.slopes.values() for n in s.nodes}
    stations = sorted({n for x in model.lifts.values() if x.sources for n in (x.bottom, x.top)} - held)
    on_runs = sorted({n for s in model.slopes.values() if s.sources for n in s.nodes})
    found = bool(stations) and bool(on_runs)
    if not found:
        return {}
    elif found:
        a, b = model.lonlats(ids=stations), model.lonlats(ids=on_runs)
        frame = frame_for(lonlat=np.vstack((a, b)))
        d, k = cKDTree(frame.xy_of(lonlat=b)).query(frame.xy_of(lonlat=a))
        near = np.asarray(d) <= link_m
        return {
            stations[i]: on_runs[j]
            for i, j in zip(np.flatnonzero(near).tolist(), np.asarray(k)[near].tolist(), strict=True)
        }
    else:
        assert_never(found)


def _run_nodes(*, model: Model, index: Mapping[str, int], link_m: float) -> I64:
    """Per model node, the graph index of the run node of the runless real station it is, else -1."""
    out = np.full(len(index), -1, dtype=np.int64)
    for station, node in runless_station_nodes(model=model, link_m=link_m).items():
        out[index[station]] = index[node]
    return out


def _slope_reached(*, slopes: _Edges, n: int, u: I64, v: I64) -> Arr:
    """Per walk u -> v whether the slopes alone already lead a skier from u to v, so the walk is no way of its own."""
    tails, row = np.unique(u, return_inverse=True)
    hops = dijkstra(adjacency(n=n, u=slopes.u, v=slopes.v), directed=True, indices=tails, unweighted=True)
    return np.asarray(np.isfinite(hops[row.reshape(-1), v]))


def _walk_edges(*, pairs: Pairs, lonlat: F64, z: F64, ends: _WalkEnds, on: tuple[DemWindow, Rules]) -> _WalkSet:
    """The automatic walks: each pair's walkable directions, then the completing transfers.

    Owner rule: a walk leads both ways where no direction climbs beyond the height noise, and never where the slopes
    alone already lead; a second pass then builds the climbing station transfers without which two lift stations would
    stay apart.

    Args:
        pairs: The candidate pairs, each a lift station and a model node.
        lonlat: Every graph node's lon/lat.
        z: Every graph node's height.
        ends: The lift stations and the slope edges.
        on: The loaded DEM window, and the network scales and the height noise.
    """
    window, rules = on
    w = walk_directions(pairs=pairs, lonlat=lonlat, z=z, window=window, rules=rules)
    u = np.concatenate((pairs.i, pairs.j)).astype(np.int64)
    v = np.concatenate((pairs.j, pairs.i)).astype(np.int64)
    keep = np.concatenate((w.ij, w.ji))
    keep[keep] = ~_slope_reached(slopes=ends.slopes, n=z.size, u=u[keep], v=v[keep])
    linked = (ends.gap <= rules.hubs.link_m) & w.sound
    station_pair = np.tile(linked, 2) & ends.real.allowed(u=u, v=v)
    built = _completing_transfers(
        walk=(u, v), z=z, candidate=station_pair, kept=keep, ways=_concat(parts=[ends.slopes, ends.lifts])
    )
    n = pairs.i.size
    kind = np.where(built[:n] | built[n:], WalkKind.TRANSFER, WalkKind.RULE)
    walks = _WalkSet(
        i=pairs.i,
        j=pairs.j,
        ij=(keep | built)[:n],
        ji=(keep | built)[n:],
        d=pairs.d,
        kind=tuple(WalkKind(k) for k in kind.tolist()),
    )
    return walks.where(at=walks.ij | walks.ji)


def _completing_transfers(*, walk: tuple[I64, I64], z: F64, candidate: Arr, kept: Arr, ways: _Edges) -> Arr:
    """The climbing transfers the second pass builds: each only where no way leads from its start to its end otherwise.

    Owner rule: the walk rule stands first; for the import of real resorts only, a walk out of a station riders leave a
    real lift at, or out of the end of a real run, into another real lift's station riders board or a real run starts
    at, within the link distance measured at the lifts' own mapped stations, is then built even though it climbs, least
    climb first, and so is the walk either way between a real station no slope holds and its own run node, the one the
    import gave it; any other slope node, a drawn lift and a proposed one never take part, so planning builds none.

    Args:
        walk: Every walk's start and end (graph nodes).
        z: Every graph node's height.
        candidate: Per walk whether it is such a transfer on sound ground.
        kept: Per walk whether the walk rule keeps it.
        ways: The slope edges and the rides.
    """
    u, v = walk
    tails, heads = [ways.u, u[kept]], [ways.v, v[kept]]
    adj = adjacency(n=z.size, u=np.concatenate(tails), v=np.concatenate(heads))
    _, label = connected_components(adj, directed=True, connection="strong")
    # A pair inside one strong component is joined already, and building a walk only ever joins more.
    tried = np.flatnonzero(candidate & ~kept & (label[u] != label[v]))
    out = np.zeros(u.size, dtype=np.bool_)
    # Each start's reach over the ways so far; a built walk changes the ways, so it forgets every reach.
    reach: dict[int, NDArray[np.bool_]] = {}
    for k in tried[np.argsort(z[v[tried]] - z[u[tried]], kind="stable")].tolist():
        start = int(u[k])
        known = start in reach
        if not known:
            reach[start] = _reach_from(adj=adj, start=start, n=z.size)
        elif known:
            pass  # the ways are unchanged since this start's reach was found
        else:
            assert_never(known)
        joined = bool(reach[start][v[k]])
        if joined:
            pass  # another way leads there already, so this walk is not built
        elif not joined:
            out[k] = True
            tails.append(u[k : k + 1])
            heads.append(v[k : k + 1])
            adj = adjacency(n=z.size, u=np.concatenate(tails), v=np.concatenate(heads))
            reach.clear()
        else:
            assert_never(joined)
    return out


def _reach_from(*, adj: csr_array[np.float64, tuple[int, int]], start: int, n: int) -> NDArray[np.bool_]:
    """Per graph node whether the ways lead to it from a start node.

    Args:
        adj: The ways.
        start: The start node.
        n: The number of graph nodes.
    """
    seen = np.zeros(n, dtype=np.bool_)
    seen[breadth_first_order(adj, start, directed=True, return_predecessors=False)] = True
    return seen


@dataclass(frozen=True, eq=False)
class _Junctions:
    """Where the model's nodes and runs meet: nodes on run interiors and crossings."""

    stop_node: Ints
    stop_on: Places
    cross: Crossings


def _junctions(*, search: Search, rules: Rules) -> _Junctions:
    """The meeting mechanisms of nodes and runs, decided on the lines alone.

    Owner rule: runs that meet join only by a shared node; a node within the merge distance of a run is a stop of it.

    Args:
        search: The runs, the model nodes and their frame.
        rules: The merge distance and the routing step.
    """
    merge_m = rules.hubs.merge_m
    stops = node_stops(search=search, merge_m=merge_m)
    return _Junctions(
        stop_node=stops.node,
        stop_on=stops.on,
        cross=crossings(search=search, spacing=rules.calibration.grid_route_m, stops=stops, merge_m=merge_m),
    )


def _run_stops(*, runs: Runs, junctions: _Junctions, n_model: int) -> list[_Stops]:
    """Every stop of every run: its chain nodes, the nodes beside it and its crossings."""
    x_idx = np.arange(junctions.cross.on_a.run.size, dtype=np.intp) + n_model
    return [
        _Stops(run=runs.brk_run, arc=runs.arc[runs.brk_vertex], z=runs.z[runs.brk_vertex], node=runs.brk_node),
        _at(on=junctions.stop_on, node=junctions.stop_node),
        _at(on=junctions.cross.on_a, node=x_idx),
        _at(on=junctions.cross.on_b, node=x_idx),
    ]


def _pairs(*, model: Model, index: Mapping[str, int], search: Search, rules: Rules, stations: _Stations) -> Pairs:
    """Every candidate walk: a lift station and a model node within the longest walk.

    Owner rule: a walk joins a lift station to another lift's station or a slope node; two non-station nodes never
    walk, and a walk never ends on a run's line between its nodes.

    Args:
        model: The design model.
        index: The graph index of every model node.
        search: The runs, their frame and its search-radius factor.
        rules: The link and walk distances.
        stations: The lift stations among the model nodes.
    """
    hubs = rules.hubs
    nodes = model.lonlats(ids=index)
    i, j, d = _node_pairs(lonlat=nodes, frame=search.frame, pad=search.pad, radius=hubs.walk_m)
    station = stations.leave | stations.board
    hub = np.flatnonzero((station[i] | station[j]) & ~_one_lift(n=len(index), lifts=stations.lifts, i=i, j=j))
    i, j, d = i[hub], j[hub], d[hub]
    transfer = station[i] & station[j] & (d <= hubs.link_m)
    return Pairs(i=i, j=j, d=d, transfer=transfer)


def walks_from(*, station: F64, nodes: F64, transfer: Arr, window: DemWindow, rules: Rules) -> Arr:
    """Per node whether the resort graph walks a skier from a lift top station to it, as a single walk.

    The same rule the graph walks by: a node within the longest walk, in the directions the ground allows.

    Args:
        station: The top station's lon, lat and height.
        nodes: (n, 3) the nodes' lon, lat and height.
        transfer: Per node whether it is a station of another lift, a transfer within the link distance.
        window: The loaded DEM window, the ground of every walk.
        rules: The link and walk distances, the height noise and the class grades.
    """
    near, _, walks = star_walks(
        station=(station, PairEnd.FIRST), nodes=nodes, transfer=transfer, radius=rules.hubs.walk_m, on=(window, rules)
    )
    out = np.zeros(len(nodes), dtype=np.bool_)
    out[near] = walks.ij
    return out


def star_walks(
    *, station: tuple[F64, PairEnd], nodes: F64, transfer: Arr, radius: float, on: tuple[DemWindow, Rules]
) -> tuple[NDArray[np.intp], F64, Walks]:
    """The walks between a station and each node within a radius of it, the station at the given end of every pair.

    Args:
        station: The station's lon, lat and height, and the end of every pair it is, the nodes being the other.
        nodes: (n, 3) the nodes' lon, lat and height.
        transfer: Per node whether it is a station of another lift, a transfer within the link distance.
        radius: The distance the nodes lie within, m.
        on: The loaded DEM window, the ground of every walk, and the walk rules.

    Returns:
        The nodes within the radius, their distances, m, and their walks.
    """
    window, rules = on
    place, station_end = station
    d = pair_distance(a=np.broadcast_to(place[:2], nodes[:, :2].shape), b=nodes[:, :2])
    near = np.flatnonzero(d <= radius)
    at_station = np.zeros(near.size, dtype=np.intp)
    at_nodes = np.arange(1, near.size + 1, dtype=np.intp)
    if station_end == PairEnd.FIRST:
        i, j = at_station, at_nodes
    elif station_end == PairEnd.SECOND:
        i, j = at_nodes, at_station
    else:
        assert_never(station_end)
    pairs = Pairs(i=i, j=j, d=d[near], transfer=transfer[near] & (d[near] <= rules.hubs.link_m))
    at = np.vstack((place[None, :], nodes[near]))
    return near, pairs.d, walk_directions(pairs=pairs, lonlat=at[:, :2], z=at[:, 2], window=window, rules=rules)


def build_graph(*, model: Model, window: DemWindow, rules: Rules) -> SkiGraph:
    """The directed graph of the model's runs, lifts and walks.

    Args:
        model: The design model.
        window: The loaded DEM window, for the heights of crossings and the ground of every walk.
        rules: The network scales, the height noise, the class grades and the routing step.
    """
    ids = sorted(model.nodes)
    index = {n: k for k, n in enumerate(ids)}
    nodes = model.lonlats(ids=ids)
    runs = runs_of(model=model, index=index)
    search = search_of(runs=runs, nodes=nodes)
    junctions = _junctions(search=search, rules=rules)
    cross = junctions.cross
    lonlat = np.vstack((nodes, cross.on_a.lonlat))
    z = np.concatenate(
        (
            np.asarray([model.nodes[n].z for n in ids], dtype=np.float64),
            terrain_height(window=window, lonlat=cross.on_a.lonlat, what="a slope crossing"),
        )
    )
    names = (
        *ids,
        *(f"x{k}" for k in range(cross.on_a.run.size)),
    )
    stations = _stations(model=model, index=index)
    pairs = _pairs(model=model, index=index, search=search, rules=rules, stations=stations)
    ends = _WalkEnds(
        stations=stations,
        real=_transfers(model=model, index=index, link_m=rules.hubs.link_m),
        slopes=_slope_edges(runs=runs, stops=_run_stops(runs=runs, junctions=junctions, n_model=len(ids))),
        lifts=_lift_edges(model=model, index=index, lonlat=lonlat, z=z),
        gap=_mapped_gaps(model=model, index=index, pairs=pairs, merge_m=rules.hubs.merge_m),
    )
    walked = _walked(walks=_walk_edges(pairs=pairs, lonlat=lonlat, z=z, ends=ends, on=(window, rules)), z=z)
    edges = _concat(parts=[ends.slopes, ends.lifts, walked.edges])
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
    """
    adj = adjacency(n=graph.n_nodes, u=graph.edge_u[keep], v=graph.edge_v[keep])
    _, labels = connected_components(adj, directed=True, connection="strong")
    return np.asarray(labels, dtype=np.int32)


def scc_labels(*, graph: SkiGraph) -> NDArray[np.int32]:
    """Strongly connected component labels per node, riding lifts down where they run both ways.

    Args:
        graph: The resort graph.
    """
    return strong_labels(graph=graph, keep=np.ones(graph.edge_u.size, dtype=np.bool_))


def skiable_labels(*, graph: SkiGraph) -> NDArray[np.int32]:
    """Strong components without riding a lift down.

    A skier gets between any two nodes of one component by skiing, walking and riding up.

    Args:
        graph: The resort graph.
    """
    return skiable_within(graph=graph, usable=np.ones(graph.edge_u.size, dtype=np.bool_))


def skiable_within(*, graph: SkiGraph, usable: Arr) -> NDArray[np.int32]:
    """Strong components without riding a lift down, over the usable edges only.

    Args:
        graph: The resort graph.
        usable: Per edge whether a skier may use it.
    """
    return strong_labels(graph=graph, keep=usable & ~graph.of_kind(kinds=(EdgeKind.LIFT_DOWN,)))


@dataclass(frozen=True, eq=False)
class Core:
    """The core areas: every strong component holding both stations of a lift, a ski circuit."""

    labels: NDArray[np.int32]
    core_labels: frozenset[int]
    exists: bool
    reached: NDArray[np.bool_]  # per graph node: whether a way from a core area leads to it
    feeds: NDArray[np.bool_]  # per graph node: whether a way from it leads into a core area

    def reaches(self, *, u: Ints, v: Ints) -> Ints:
        """How each object, judged by its stretch from u to v, stands to the core areas, as its rank in REACH_ORDER.

        A way from a core to its start, or from its end into a core, makes an outside stretch a one-way dead end; only
        one no way joins to a core either way is disconnected, so a feeder lift into a core is one-way. A slope is
        judged by its longest stretch between consecutive nodes, a lift by its stations.

        Args:
            u: Graph index of each stretch's start.
            v: Graph index of each stretch's end.

        Returns:
            Per object, the rank of inside a core, a dead end or disconnected.
        """
        ranks = np.full(u.size, REACH_ORDER.index(Reach.DISCONNECTED), dtype=np.intp)
        ranks[self.reached[u] | self.feeds[v]] = REACH_ORDER.index(Reach.DEAD_END)
        ranks[self.in_core(u=u, v=v)] = REACH_ORDER.index(Reach.CORE)
        return ranks

    def in_core(self, *, u: Ints, v: Ints) -> NDArray[np.bool_]:
        """Whether each object or stretch from u to v lies inside one core area.

        Args:
            u: Graph index of each start.
            v: Graph index of each end.

        Returns:
            True where both ends lie in one core component.
        """
        lu = self.labels[u]
        return np.asarray(np.isin(lu, list(self.core_labels)) & (lu == self.labels[v]), dtype=np.bool_)


def core(*, graph: SkiGraph, model: Model) -> Core:
    """Every strong component holding both stations of a lift is a core area, a circuit only a lift closes.

    Each loaded resort's own network is one; the flags exist only once one such component exists.

    Args:
        graph: The resort graph.
        model: The design model whose lifts are counted.
    """
    return core_on(graph=graph, model=model, edges=np.ones(graph.edge_u.size, dtype=np.bool_))


def core_on(*, graph: SkiGraph, model: Model, edges: Arr) -> Core:
    """The core areas of the graph on the given edges only, as a rule asks what a design would be without some of them.

    Args:
        graph: The resort graph.
        model: The design model whose lifts are counted.
        edges: Per edge whether it is used.
    """
    labels = strong_labels(graph=graph, keep=edges)
    return _core_on(
        graph=graph, labels=labels, cores=_lift_circuits(graph=graph, model=model, labels=labels), edges=edges
    )


def core_of(*, graph: SkiGraph, labels: NDArray[np.int32], cores: frozenset[int]) -> Core:
    """The core areas of the given strong components, with what leads from them and what leads into them.

    Args:
        graph: The resort graph.
        labels: Each graph node's strong-component label.
        cores: The labels of the components that are core areas.
    """
    return _core_on(graph=graph, labels=labels, cores=cores, edges=np.ones(graph.edge_u.size, dtype=np.bool_))


def _core_on(*, graph: SkiGraph, labels: NDArray[np.int32], cores: frozenset[int], edges: Arr) -> Core:
    """The core areas of the given strong components, with what leads from and into them over the used edges."""
    sources = np.flatnonzero(np.isin(labels, list(cores)))
    n, u, v = graph.n_nodes, graph.edge_u[edges], graph.edge_v[edges]
    return Core(
        labels=labels,
        core_labels=cores,
        exists=bool(cores),
        reached=reached(adj=adjacency(n=n, u=u, v=v), sources=sources),
        feeds=reached(adj=adjacency(n=n, u=v, v=u), sources=sources),
    )


def core_labels(*, graph: SkiGraph, model: Model) -> tuple[NDArray[np.int32], frozenset[int]]:
    """Each graph node's strong-component label, and the labels of the components holding both stations of a lift."""
    labels = scc_labels(graph=graph)
    return labels, _lift_circuits(graph=graph, model=model, labels=labels)


def _lift_circuits(*, graph: SkiGraph, model: Model, labels: NDArray[np.int32]) -> frozenset[int]:
    """The labels of the strong components holding both stations of a lift."""
    lifts = list(model.lifts.values())
    bottom = labels[np.asarray([graph.index(node_id=x.bottom) for x in lifts], dtype=np.intp)].astype(np.int64)
    top = labels[np.asarray([graph.index(node_id=x.top) for x in lifts], dtype=np.intp)].astype(np.int64)
    per = np.bincount(bottom[bottom == top], minlength=int(np.amax(labels, initial=-1)) + 1)
    return frozenset(np.flatnonzero(per).tolist())


def reached(*, adj: csr_array[np.float64, tuple[int, int]], sources: Ints) -> Arr:
    """The nodes an adjacency leads to from any source, the sources included.

    Args:
        adj: The adjacency.
        sources: The source node indices.
    """
    if not sources.size:
        none: Arr = np.zeros(adj.shape[0], dtype=np.bool_)
        return none
    elif sources.size:
        dist = dijkstra(adj, indices=np.unique(sources), unweighted=True, min_only=True)
        return np.asarray(np.isfinite(dist))
    else:
        msg = "unreachable: there are sources or none"
        raise ValueError(msg)
