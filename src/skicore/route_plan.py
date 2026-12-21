# Copyright (c) 2026 Michael Medek
"""Route planning: per difficulty cap, the route with the fewest lift rides and the one with the least skiing.

Slopes harder than the cap are removed before searching. Each criterion is a lexicographic order of whole-number
costs per edge, solved exactly: Dijkstra on one cost at a time, each pass restricted to the edges that lie on some
optimum of the costs before it, and the fewest edges last.
"""

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components, dijkstra

from skicore.constants import COORD_STEP_M
from skicore.errors import ContractError, Refusal
from skicore.geo import F64, Arr
from skicore.graph import EdgeKind, SkiGraph, adjacency
from skicore.kinds import RUN_CLASS_ORDER, RefusalReason, RunClass

# The caps the user picks, green, blue, red and black, and the classes each allows: black includes expert runs.
CAPS: Mapping[RunClass, frozenset[RunClass]] = {
    RunClass.NOVICE: frozenset(RUN_CLASS_ORDER[:1]),
    RunClass.EASY: frozenset(RUN_CLASS_ORDER[:2]),
    RunClass.INTERMEDIATE: frozenset(RUN_CLASS_ORDER[:3]),
    RunClass.ADVANCED: frozenset(RUN_CLASS_ORDER),
}
assert all(cap in allowed for cap, allowed in CAPS.items())
# Whole numbers in float64 are exact below this bound.
EXACT_INT_MAX = float(2**53)


class Criterion(StrEnum):
    """What a route minimises."""

    FEWEST_LIFTS = "fewest_lifts"
    SHORTEST_SLOPE = "shortest_slope"


class NoRoute(StrEnum):
    """Why no route joins two nodes, read off the graph's components."""

    SEPARATE = "separate"  # no chain of edges joins them either way: two networks
    DIRECTION = "direction"  # only the way back exists: the end lies where nothing from the start leads


@dataclass(frozen=True, eq=False)
class Route:
    """One planned route: its graph edges in order, its lift rides and its skied length."""

    edges: tuple[int, ...]
    n_lifts: int
    slope_length: float


@dataclass(frozen=True, eq=False)
class _Costs:
    """Per edge the whole-number costs: a lift ride, a ride down, distance on foot or skis and drop skied in steps."""

    rides: NDArray[np.int64]
    down: NDArray[np.int64]
    travel: NDArray[np.int64]
    drop: NDArray[np.int64]
    slope: Arr


def _costs(*, graph: SkiGraph) -> _Costs:
    slope, ride, down, walk = [], [], [], []
    for kind in graph.edge_kind:
        if kind == EdgeKind.SLOPE:
            slope.append(True)
            ride.append(False)
            down.append(False)
            walk.append(False)
        elif kind == EdgeKind.LIFT:
            slope.append(False)
            ride.append(True)
            down.append(False)
            walk.append(False)
        elif kind == EdgeKind.LIFT_DOWN:
            slope.append(False)
            ride.append(True)
            down.append(True)
            walk.append(False)
        elif kind == EdgeKind.WALK:
            slope.append(False)
            ride.append(False)
            down.append(False)
            walk.append(True)
        else:
            assert_never(kind)
    is_slope = np.asarray(slope, dtype=np.bool_)
    on_foot_or_skis = is_slope | np.asarray(walk, dtype=np.bool_)
    return _Costs(
        rides=np.asarray(ride, dtype=np.int64),
        down=np.asarray(down, dtype=np.int64),
        travel=np.rint(np.where(on_foot_or_skis, graph.edge_length, 0.0) / COORD_STEP_M).astype(np.int64),
        drop=np.rint(np.where(is_slope, np.abs(graph.edge_drop), 0.0) / COORD_STEP_M).astype(np.int64),
        slope=is_slope,
    )


def _order(*, costs: _Costs, criterion: Criterion) -> tuple[NDArray[np.int64], ...]:
    """The costs a criterion minimises, most important first.

    Fewest lifts: lift rides, then rides down, then the distance skied and walked. Shortest slope: rides down first, so
    a route never shortens its way by riding a lift down where some route skis instead, then the distance skied and
    walked, then the gentlest descent.
    """
    if criterion == Criterion.FEWEST_LIFTS:
        return costs.rides, costs.down, costs.travel
    elif criterion == Criterion.SHORTEST_SLOPE:
        return costs.down, costs.travel, costs.drop
    else:
        assert_never(criterion)


def _matrix(*, graph: SkiGraph, on: Arr, weight: F64) -> tuple[csr_array[np.float64, tuple[int, int]], Arr]:
    """The edges in `on` with their weights, one entry per node pair at its least weight, and which edges those are.

    Args:
        graph: The resort graph.
        on: The edges searched.
        weight: Per edge its weight, positive.

    Returns:
        The matrix and, per edge, whether it is the stored one of its pair.
    """
    e = np.flatnonzero(on)
    order = e[np.lexsort((e, weight[e], graph.edge_v[e], graph.edge_u[e]))]
    pair = graph.edge_u[order] * graph.n_nodes + graph.edge_v[order]
    first = order[np.unique(pair, return_index=True)[1]]
    stored = np.zeros(on.size, dtype=np.bool_)
    stored[first] = True
    n = graph.n_nodes
    return csr_array((weight[first], (graph.edge_u[first], graph.edge_v[first])), shape=(n, n)), stored


def _tight(*, graph: SkiGraph, usable: Arr, order: tuple[NDArray[np.int64], ...], start: int) -> Arr:
    """The usable edges on some lexicographically least route from start to wherever it leads, cost by cost.

    Each pass minimises c * n + 1 per edge: a least path has fewer than n edges, so the whole part of its total over n
    is the least total of c, and an edge lies on some least path exactly where it is tight in c.
    """
    n = graph.n_nodes
    on = usable.copy()
    for c in order:
        if (float(np.sum(c[on])) + 1.0) * n >= EXACT_INT_MAX:
            msg = "a route cost exceeds the exact range of the search"
            raise ContractError(msg)
        mat, _ = _matrix(graph=graph, on=on, weight=c.astype(np.float64) * n + 1.0)
        best = np.floor(np.asarray(dijkstra(mat, directed=True, indices=start)) / n)
        with np.errstate(invalid="ignore"):  # an edge from an unreached node is never tight
            on &= np.isfinite(best[graph.edge_u]) & (best[graph.edge_u] + c == best[graph.edge_v])
    return on


def _route(*, graph: SkiGraph, on: Arr, start: int, end: int) -> Route | None:
    """The route with the fewest edges along the given edges, or None where they do not reach the end."""
    mat, stored = _matrix(graph=graph, on=on, weight=np.ones(on.size))
    dist, pred = dijkstra(mat, directed=True, indices=start, return_predecessors=True)
    reached = bool(np.isfinite(dist[end]))
    if not reached:
        return None
    elif reached:
        e = np.flatnonzero(stored)
        pairs = zip(graph.edge_u[e].tolist(), graph.edge_v[e].tolist(), strict=True)
        lookup = dict(zip(pairs, e.tolist(), strict=True))
        path = [end]
        while path[-1] != start:
            path.append(int(pred[path[-1]]))
        edges = tuple(lookup[a, b] for a, b in itertools.pairwise(reversed(path)))
        kinds = [graph.edge_kind[k] for k in edges]
        skied = np.asarray([k for k, kind in zip(edges, kinds, strict=True) if kind == EdgeKind.SLOPE], dtype=np.intp)
        return Route(
            edges=edges,
            n_lifts=sum(1 for kind in kinds if kind in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN}),
            slope_length=float(np.sum(graph.edge_length[skied])),
        )
    else:
        assert_never(reached)


def no_route_cause(*, graph: SkiGraph, start: int, end: int) -> NoRoute:
    """Why no edge chain leads from start to end: two separate networks, or only the way back.

    Args:
        graph: The resort graph.
        start: Graph index of the start.
        end: Graph index of the end.

    Returns:
        The cause.
    """
    _, weak = connected_components(adjacency(n=graph.n_nodes, u=graph.edge_u, v=graph.edge_v), connection="weak")
    joined = bool(weak[start] == weak[end])
    if joined:
        return NoRoute.DIRECTION
    elif not joined:
        return NoRoute.SEPARATE
    else:
        assert_never(joined)


def walk_leg(*, graph: SkiGraph, edge: int) -> F64:
    """The two ends of a walk of a route, from where the skier sets off to where they arrive.

    Args:
        graph: The resort graph.
        edge: A walk edge.

    Returns:
        The (2, 3) lon/lat/height rows of its start and end.

    Raises:
        ValueError: The edge is not a walk.
    """
    if graph.edge_kind[edge] != EdgeKind.WALK:
        raise ValueError(graph.edge_kind[edge])
    ends = np.asarray((graph.edge_u.item(edge), graph.edge_v.item(edge)), dtype=np.intp)
    return np.column_stack((graph.lonlat[ends], graph.z[ends]))


def _routes(
    *, graph: SkiGraph, classes: Mapping[str, RunClass], start: int, end: int
) -> dict[RunClass, dict[Criterion, Route | None]]:
    """Per cap and criterion the best route, None where there is none."""
    costs = _costs(graph=graph)
    out: dict[RunClass, dict[Criterion, Route | None]] = {}
    for cap, allowed in CAPS.items():
        harder = [s and classes[e] not in allowed for s, e in zip(costs.slope.tolist(), graph.edge_entity, strict=True)]
        usable = ~np.asarray(harder, dtype=np.bool_)
        out[cap] = {
            c: _route(
                graph=graph,
                on=_tight(graph=graph, usable=usable, order=_order(costs=costs, criterion=c), start=start),
                start=start,
                end=end,
            )
            for c in Criterion
        }
    return out


def plan(
    *, graph: SkiGraph, classes: Mapping[str, RunClass], start: str, end: str
) -> dict[RunClass, dict[Criterion, Route | None]] | Refusal:
    """The fewest-lifts and the least-skiing route per difficulty cap, or a refusal when there is none.

    Args:
        graph: The resort graph.
        classes: Each slope's class.
        start: The start node id.
        end: The end node id.

    Returns:
        Per cap, both routes (None where that cap has none); a SAME_NODE refusal when start and end are one node, a
        NO_ROUTE refusal naming its cause when no cap has a route.
    """
    s, t = graph.index(node_id=start), graph.index(node_id=end)
    if s == t:
        return Refusal(reason=RefusalReason.SAME_NODE, detail={})
    out = _routes(graph=graph, classes=classes, start=s, end=t)
    found = any(r is not None for by in out.values() for r in by.values())
    if found:
        return out
    elif not found:
        return Refusal(reason=RefusalReason.NO_ROUTE, detail={"why": no_route_cause(graph=graph, start=s, end=t).value})
    else:
        assert_never(found)
