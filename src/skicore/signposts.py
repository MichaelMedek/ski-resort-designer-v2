# Copyright (c) 2026 Michael Medek
"""Which forks a signpost serves, and the way its boards face.

A sign stands at every fork whose choice matters and at no other: both its ways run on as pistes of their own, they
do not meet again within one groomed area, and either a wrong turn misses a lift the other way reaches, unless that
lift's boarding station stands within the merge distance of the fork, or the two ways differ in difficulty. It faces
the skiers who arrive at the fork.
"""

import heapq
import math
from collections.abc import Collection
from dataclasses import dataclass
from typing import assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from skicore.constants import SIGN_KEEP
from skicore.derive import Derived
from skicore.geo import F64, LocalFrame
from skicore.graph import EdgeKind, SkiGraph
from skicore.junctions import slope_arc
from skicore.kinds import RUN_CLASS_ORDER
from skicore.model import Model
from skicore.polyline import points_at
from skicore.route_plan import pair_matrix, walk_cost
from skicore.rules import HubRules
from skicore.stations import station_plan

# The edges a skier moves on to the next lift without riding one, and the rides a guest boards.
GROUND = frozenset({EdgeKind.SLOPE, EdgeKind.WALK})
RIDES = frozenset({EdgeKind.LIFT, EdgeKind.LIFT_DOWN})


@dataclass(frozen=True)
class Ground:
    """What a fork's choice is judged by: the network skied and walked, and every boarding station.

    Attributes:
        graph: The ski graph.
        xy: Every node in the frame of the design's nodes, (n, 2), m.
        cost: Every edge's cost as the route planner weighs a slope and a walk, m; a ride's is its length.
        matrix: The slope and walk edges by their cost, the least per node pair.
        leaving: The slope edges out of each node, by node index.
        boards: The lift id of each boarding edge: a ride up from a bottom, or down from the top of a two-way lift.
        nodes: The node each boarding edge leaves, (b,).
        places: The centre of the station plan each boarding edge leaves, (b, 2) in the frame of the design's nodes, m.
        ranks: Each slope's run class by its rank, easiest first, by slope id.
    """

    graph: SkiGraph
    xy: F64
    cost: F64
    matrix: csr_array[np.float64, tuple[int, int]]
    leaving: dict[int, list[int]]
    boards: NDArray[np.str_]
    nodes: NDArray[np.int64]
    places: F64
    ranks: dict[str, int]


def ground_of(*, derived: Derived, frame: LocalFrame) -> Ground:
    """The network a fork's choice is judged by, from the design's derivation.

    Args:
        derived: The design's derivation.
        frame: The frame of the design's nodes.
    """
    g = derived.graph
    cost = np.where(g.of_kind(kinds=(EdgeKind.WALK,)), walk_cost(length=g.edge_length, drop=g.edge_drop), g.edge_length)
    leaving: dict[int, list[int]] = {u: [] for u in range(g.n_nodes)}
    for e in np.flatnonzero(g.of_kind(kinds=(EdgeKind.SLOPE,))).tolist():
        leaving[g.edge_u.item(e)].append(e)
    rides: list[int] = np.flatnonzero(g.of_kind(kinds=RIDES)).tolist()
    places = [np.zeros((0, 2))]
    places.extend(
        station_plan(
            geo=derived.lifts[g.edge_entity[e]].geo, top=g.edge_kind[e] == EdgeKind.LIFT_DOWN, frame=frame
        ).mean(axis=0)[None]
        for e in rides
    )
    rank = {c: k for k, c in enumerate(RUN_CLASS_ORDER)}
    return Ground(
        graph=g,
        xy=frame.xy_of(lonlat=g.lonlat),
        cost=cost,
        matrix=pair_matrix(graph=g, on=g.of_kind(kinds=GROUND), weight=cost)[0],
        leaving=leaving,
        boards=np.asarray([g.edge_entity[e] for e in rides], dtype=np.str_),
        nodes=g.edge_u[rides],
        places=np.concatenate(places),
        ranks={sid: rank[info.run_class] for sid, info in derived.slopes.items()},
    )


@dataclass(frozen=True)
class Choice:
    """A fork's choice as its sign shows it: the two ways its top boards name and the lifts each board lists.

    Attributes:
        junction: The fork's node index.
        ways: The left and the right side's innermost slope edge out of the junction.
        lifts: The lift ids the left and the right board list.
    """

    junction: int
    ways: tuple[int, int]
    lifts: tuple[list[str], list[str]]


def matters(*, choice: Choice, ground: Ground, hubs: HubRules) -> bool:
    """Whether a fork's choice matters, so a sign stands there: its usefulness reaches SIGN_KEEP.

    The usefulness is the commitment times the length: how much a wrong turn costs, or all of it where the two ways
    differ in difficulty, times how far the shorter way runs on as a piste of its own. Two ways that meet again within
    the link distance are pistes that reach each other within one groomed area, which need no sign.

    Args:
        choice: The fork's choice.
        ground: The network it is judged by.
        hubs: The learned merge, link and walk distances.
    """
    g = ground.graph
    starts = [g.edge_v.item(e) for e in choice.ways]
    near = np.asarray(dijkstra(ground.matrix, directed=True, indices=starts), dtype=np.float64)
    near += ground.cost[list(choice.ways)][:, None]
    meet = np.max(near, axis=0)
    meet[choice.junction] = np.inf
    apart = float(np.min(meet)) > hubs.link_m
    ranks = [ground.ranks[g.edge_entity[e]] for e in choice.ways]
    commitment = max(_missed(choice=choice, ground=ground, near=near, hubs=hubs), float(ranks[0] != ranks[1]))
    length = min(
        _run_on(ground=ground, way=_Way(junction=choice.junction, other=near[1 - k], cap=hubs.link_m), edge=e)
        for k, e in enumerate(choice.ways)
    )
    return apart and commitment * _ramp(x=length, lo=hubs.merge_m, hi=hubs.link_m) >= SIGN_KEEP


def _ramp(*, x: float, lo: float, hi: float) -> float:
    """0 up to lo, 1 from hi on, linear between; an infinite x is 1."""
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


def _missed(*, choice: Choice, ground: Ground, near: F64, hubs: HubRules) -> float:
    """How much a wrong turn costs for the most decisive lift only one board lists, in [0, 1].

    Args:
        choice: The fork's choice.
        ground: The network it is judged by.
        near: The cost from the junction along the left and along the right way to every node, (2, n).
        hubs: The learned merge, link and walk distances.
    """
    costs = [0.0]
    for side, lifts in enumerate(choice.lifts):
        only = [x for x in lifts if x not in choice.lifts[1 - side]]
        costs.extend(
            _detour(ground=ground, lift=x, ways=(near[side], near[1 - side]), fork=choice.junction, hubs=hubs)
            for x in only
        )
    return max(costs)


def _detour(*, ground: Ground, lift: str, ways: tuple[F64, F64], fork: int, hubs: HubRules) -> float:
    """How much missing one lift costs a skier who took the other way, in [0, 1].

    The skier pays the extra cost to its boarding station over slopes and walks, loops back through the junction
    allowed: nothing up to the link distance, all of it from the longest walk on, linearly between, all of it where no
    way leads there. Where the boarding station the board's own way reaches first stands within the merge distance of
    the fork, missing the lift costs nothing: its station stands at the fork.

    Args:
        ground: The network it is judged by.
        lift: The lift.
        ways: The cost to every node from the junction along the way whose board lists the lift, and along the other.
        fork: The fork's node index.
        hubs: The learned merge, link and walk distances.
    """
    own, other = ways
    at = np.flatnonzero(ground.boards == lift)
    first = at[int(np.argmin(own[ground.nodes[at]]))]
    at_fork = float(np.hypot(*(ground.places[first] - ground.xy[fork]))) <= hubs.merge_m
    if at_fork:
        return 0.0
    elif not at_fork:
        extra = float(np.min(other[ground.nodes[at]]) - own[ground.nodes[first]])
        return _ramp(x=extra, lo=hubs.link_m, hi=hubs.walk_m)
    else:
        assert_never(at_fork)


@dataclass(frozen=True)
class _Way:
    """One of a fork's two ways as it runs on.

    Attributes:
        junction: The fork's node index.
        other: The cost from the junction along the other way to every node.
        cap: How far a way counts at most, m: from there on it runs on as a piste of its own whatever follows.
    """

    junction: int
    other: F64
    cap: float


def _run_on(*, ground: Ground, way: _Way, edge: int) -> float:
    """How far a way runs on from its junction as a piste of its own, at most its cap, m.

    Its own places are those it reaches along slopes, never through the junction, sooner than the other way does; it
    runs on through every fork, so a short way leading straight into the next fork counts with its ways on, and stops
    where it ends or the other way has been first. It runs as far as the farthest of them by its shortest way there.

    Args:
        ground: The network it is judged by.
        way: The way.
        edge: Its slope edge out of the junction.
    """
    g = ground.graph
    queue = [(float(g.edge_length[edge]), g.edge_v.item(edge))]
    reached: dict[int, float] = {}
    while queue:
        length, node = heapq.heappop(queue)
        mine = node not in reached and node != way.junction and way.other.item(node) > length
        if mine:
            reached[node] = length
            for e in [e for e in ground.leaving[node] if length < way.cap]:
                heapq.heappush(queue, (length + float(g.edge_length[e]), g.edge_v.item(e)))
        elif not mine:
            pass  # the other way was there first, it has been reached already or it is the junction
        else:
            assert_never(mine)
    return min(way.cap, max(reached.values(), default=0.0))


def arrival_heading(*, model: Model, derived: Derived, junction: int, frame: LocalFrame, fallback: float) -> float:
    """The way a sign's reader looks, facing the skiers who arrive at its fork, degrees from north.

    Along the runs that arrive there, each over its last piste width; where none arrives, along the lifts that arrive
    there, each from the station it leaves to the one it reaches; where neither, the fallback.

    Args:
        model: The design.
        derived: Its derivation.
        junction: The fork's node index.
        frame: The frame of the design's nodes.
        fallback: The heading where nothing arrives, degrees from north.
    """
    g = derived.graph
    runs = [
        _run_arrival(model=model, derived=derived, edge=e, frame=frame)
        for e in _arriving(graph=g, junction=junction, kinds=(EdgeKind.SLOPE,))
    ]
    lifts = [
        _lift_arrival(derived=derived, edge=e, frame=frame) for e in _arriving(graph=g, junction=junction, kinds=RIDES)
    ]
    if runs:
        return _towards(directions=runs)
    elif lifts:
        return _towards(directions=lifts)
    elif not runs and not lifts:
        return fallback
    else:
        msg = "unreachable: runs or lifts arrive or neither"
        raise ValueError(msg)


def _arriving(*, graph: SkiGraph, junction: int, kinds: Collection[EdgeKind]) -> list[int]:
    """The edges of the given kinds that arrive at a node."""
    edges: list[int] = np.flatnonzero((graph.edge_v == junction) & graph.of_kind(kinds=kinds)).tolist()
    return edges


def _towards(*, directions: list[F64]) -> float:
    """The heading of the sum of directions, degrees from north."""
    east, north = np.sum(directions, axis=0)
    return math.degrees(math.atan2(east, north))


def _run_arrival(*, model: Model, derived: Derived, edge: int, frame: LocalFrame) -> F64:
    """A run's direction as it arrives at the end of one of its edges, over its last piste width, a unit (x, y)."""
    g = derived.graph
    sid = g.edge_entity[edge]
    slope = model.slopes[sid]
    arc = slope_arc(slope=slope)
    end = g.edge_s1.item(edge)
    width = float(np.interp(end, arc, derived.slopes[sid].width))
    ends = points_at(
        xy=frame.xy_of(lonlat=slope.coords[:, :2]),
        arc=arc,
        at=np.asarray([max(g.edge_s0.item(edge), end - width), end]),
    )
    step = ends[1] - ends[0]
    return np.asarray(step / np.hypot(*step))


def _lift_arrival(*, derived: Derived, edge: int, frame: LocalFrame) -> F64:
    """A ride's direction from the station it leaves to the one it reaches, a unit (x, y)."""
    g = derived.graph
    geo = derived.lifts[g.edge_entity[edge]].geo
    up = np.diff(frame.xy_of(lonlat=np.vstack((geo.bottom[:2], geo.top[:2]))), axis=0)[0]
    kind = g.edge_kind[edge]
    if kind == EdgeKind.LIFT:
        return np.asarray(up / np.hypot(*up))
    elif kind == EdgeKind.LIFT_DOWN:
        return np.asarray(-up / np.hypot(*up))
    elif kind in {EdgeKind.SLOPE, EdgeKind.WALK}:
        msg = f"unreachable: a {kind} edge is no ride"
        raise ValueError(msg)
    else:
        assert_never(kind)
