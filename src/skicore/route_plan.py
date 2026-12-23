# Copyright (c) 2026 Michael Medek
"""Route planning: per difficulty cap, the route with the fewest lift rides and the one with the least skiing.

Slopes harder than the cap are removed first. Each criterion is a lexicographic order of whole-number edge costs, solved
exactly by one Dijkstra per cost on the edges optimal for the costs before it, the fewest edges last.
"""

import heapq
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
from skicore.errors import ContractError, Done, Refusal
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
# A route as its graph edges in order.
Path = tuple[int, ...]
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

    Fewest lifts: lift rides, rides down, distance skied and walked. Shortest slope: rides down first, so no route
    rides a lift down to shorten a way some route skis, then distance skied and walked, then the gentlest descent.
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


def _least(*, graph: SkiGraph, on: Arr, c: NDArray[np.int64], node: int, backwards: bool) -> F64:
    """Per node the least total of one cost along the given edges from a node, or to it searched backwards.

    The search minimises c * n + 1 per edge: a least path has fewer than n edges, so the whole part of its total over n
    is the least total of c, inf where no path joins them.

    Raises:
        ContractError: A total could leave the exact range of the search.
    """
    n = graph.n_nodes
    exceeds = (float(np.sum(c[on])) + 1.0) * n >= EXACT_INT_MAX
    if exceeds:
        msg = "a route cost exceeds the exact range of the search"
        raise ContractError(msg)
    elif not exceeds:
        mat, _ = _matrix(graph=graph, on=on, weight=c.astype(np.float64) * n + 1.0)
        searched = _searched(mat=mat, backwards=backwards)
        return np.floor(np.asarray(dijkstra(searched, directed=True, indices=node)) / n)
    else:
        assert_never(exceeds)


def _searched(
    *, mat: csr_array[np.float64, tuple[int, int]], backwards: bool
) -> csr_array[np.float64, tuple[int, int]]:
    """The matrix a search walks: as it is, or reversed for a search towards a node."""
    if backwards:
        return csr_array(mat.T)
    elif not backwards:
        return mat
    else:
        assert_never(backwards)


def _tight(*, graph: SkiGraph, usable: Arr, order: tuple[NDArray[np.int64], ...], start: int) -> Arr:
    """The usable edges on some lexicographically least route from start to wherever it leads, cost by cost.

    An edge lies on some least path exactly where it is tight in each cost, so each cost is minimised over the edges
    tight for the costs before it.
    """
    on = usable.copy()
    for c in order:
        best = _least(graph=graph, on=on, c=c, node=start, backwards=False)
        with np.errstate(invalid="ignore"):  # an edge from an unreached node is never tight
            on &= np.isfinite(best[graph.edge_u]) & (best[graph.edge_u] + c == best[graph.edge_v])
    return on


def _to_end(*, graph: SkiGraph, usable: Arr, order: tuple[NDArray[np.int64], ...], end: int) -> F64:
    """Per node its lexicographically least costs to the end along the usable edges, the fewest edges last.

    The passes of _tight searched backwards from the end; a row is inf where no usable path leads to the end.

    Returns:
        (nodes, costs + 1) the least totals, most important first, then the fewest edges.
    """
    on = usable.copy()
    cols: list[F64] = []
    for c in order:
        best = _least(graph=graph, on=on, c=c, node=end, backwards=True)
        with np.errstate(invalid="ignore"):  # an edge into a node that leads nowhere is never tight
            on &= np.isfinite(best[graph.edge_v]) & (best[graph.edge_v] + c == best[graph.edge_u])
        cols.append(best)
    mat, _ = _matrix(graph=graph, on=on, weight=np.ones(on.size))
    cols.append(np.asarray(dijkstra(_searched(mat=mat, backwards=True), directed=True, indices=end)))
    return np.column_stack(cols)


def _best(*, graph: SkiGraph, on: Arr, order: tuple[NDArray[np.int64], ...], start: int, end: int) -> Path | None:
    """The lexicographically least route along the given edges, the fewest edges last; None where none leads there."""
    tight = _tight(graph=graph, usable=on, order=order, start=start)
    mat, stored = _matrix(graph=graph, on=tight, weight=np.ones(on.size))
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
        return tuple(lookup[a, b] for a, b in itertools.pairwise(reversed(path)))
    else:
        assert_never(reached)


def _route(*, graph: SkiGraph, usable: Arr, order: tuple[NDArray[np.int64], ...], start: int, end: int) -> Route | None:
    """The least route that never leaves a slope to rejoin it farther down, or None where no route leads there."""
    first = _best(graph=graph, on=usable, order=order, start=start, end=end)
    if first is None:
        return None
    elif isinstance(first, tuple):
        reach = _to_end(graph=graph, usable=usable, order=order, end=end)
        search = _Search(graph=graph, usable=usable, order=order, end=end, start=start, reach=reach, taken=[])
        edges = _deviations(search=search, first=first)
        kinds = [graph.edge_kind[k] for k in edges]
        skied = np.asarray([k for k, kind in zip(edges, kinds, strict=True) if kind == EdgeKind.SLOPE], dtype=np.intp)
        return Route(
            edges=edges,
            n_lifts=sum(1 for kind in kinds if kind in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN}),
            slope_length=float(np.sum(graph.edge_length[skied])),
        )
    else:
        assert_never(first)


@dataclass(frozen=True, eq=False)
class _Search:
    """The search for the least route that stays on its slopes, and the routes it has taken so far, in order."""

    graph: SkiGraph
    usable: Arr
    order: tuple[NDArray[np.int64], ...]
    end: int
    start: int
    reach: F64  # per node its least costs to the end on every usable edge, the fewest edges last
    taken: list[Path]


# The queue entry of a whole route, whose cost is exact; any other entry is a deviation at that index, at its bound.
WHOLE = -1


def _deviations(*, search: _Search, first: Path) -> Path:
    """The least route that stays on its slopes: loopless routes in the criterion's order until the first that does.

    Yen's deviations (W Yen 1971) from each route taken in order, each queued at a lower bound of its cost and searched
    only once it comes first; a route that rejoins a slope deviates only up to the rejoining edge, since every route
    sharing its edges that far breaks the rule too. A detour can be shorter than the slope's own stretch, so the rule is
    part of the search and the result is the true optimum of the routes it allows.

    Raises:
        ContractError: A route leads there but no loopless one stays on its slopes.
    """
    seq = itertools.count()
    queue: list[tuple[tuple[int, ...], int, Path, int]] = [
        (_cost(order=search.order, edges=first), next(seq), first, WHOLE)
    ]
    queued = {first}
    while queue:
        _, _, path, at = heapq.heappop(queue)
        if at == WHOLE and _rejoins_at(graph=search.graph, edges=path) == len(path):
            return path
        elif at == WHOLE:
            search.taken.append(path)
            for i in range(_rejoins_at(graph=search.graph, edges=path) + 1):
                bound = _bound(search=search, path=path, i=i)
                if bound is not None:
                    heapq.heappush(queue, (bound, next(seq), path, i))
        elif at > WHOLE:
            tail = _best(
                graph=search.graph,
                on=_spur_edges(search=search, path=path, i=at),
                order=search.order,
                start=_nodes(search=search, path=path)[at],
                end=search.end,
            )
            if isinstance(tail, tuple) and path[:at] + tail not in queued:
                queued.add(path[:at] + tail)
                heapq.heappush(
                    queue, (_cost(order=search.order, edges=path[:at] + tail), next(seq), path[:at] + tail, WHOLE)
                )
        else:
            msg = f"unreachable: queue entry {at} is a whole route or a deviation"
            raise ValueError(msg)
    msg = f"no loopless route from node {search.start} to node {search.end} stays on its slopes"
    raise ContractError(msg)


def _nodes(*, search: _Search, path: Path) -> tuple[int, ...]:
    """The nodes a route passes, its start first."""
    return (search.start, *search.graph.edge_v[list(path)].tolist())


def _spur_edges(*, search: _Search, path: Path, i: int) -> Arr:
    """The edges a deviation of a route at its i-th node may use.

    It leaves that node by no edge a taken route with the same first i edges leaves it by, and it passes none of the
    route's earlier nodes, so every route is found once and loopless.
    """
    on = search.usable.copy()
    on[[p[i] for p in search.taken if p[:i] == path[:i]]] = False
    root = np.zeros(search.graph.n_nodes, dtype=np.bool_)
    root[list(_nodes(search=search, path=path)[:i])] = True
    on &= ~root[search.graph.edge_u] & ~root[search.graph.edge_v]
    return on


def _bound(*, search: _Search, path: Path, i: int) -> tuple[int, ...] | None:
    """A lower bound of the cost of a route's deviation at its i-th node, None where no deviation leaves it there.

    Its first i edges, then the cheapest first edge it may take plus the least costs from there to the end on every
    usable edge, which no edge it may not use can lower.
    """
    g = search.graph
    out = np.flatnonzero(_spur_edges(search=search, path=path, i=i) & (g.edge_u == _nodes(search=search, path=path)[i]))
    rows = np.column_stack([*(c[out] for c in search.order), np.ones(out.size)]) + search.reach[g.edge_v[out]]
    rows = rows[np.all(np.isfinite(rows), axis=1)]
    if not rows.shape[0]:
        return None
    elif rows.shape[0]:
        least = rows[np.lexsort(rows.T[::-1])[0]]
        root = _cost(order=search.order, edges=path[:i])
        return tuple(r + int(x) for r, x in zip(root, least.tolist(), strict=True))
    else:
        msg = "unreachable: a deviation leaves the node or not"
        raise ValueError(msg)


def _cost(*, order: tuple[NDArray[np.int64], ...], edges: Path) -> tuple[int, ...]:
    """A route's totals of the criterion's costs, most important first, then its number of edges."""
    at = np.asarray(edges, dtype=np.intp)
    return (*(int(np.sum(c[at])) for c in order), len(edges))


def _rejoins_at(*, graph: SkiGraph, edges: Path) -> int:
    """The index of a route's first edge that comes back to a slope farther down than it left it, or its length."""
    on = [graph.edge_kind[e] == EdgeKind.SLOPE for e in edges]
    entity = [graph.edge_entity[e] for e in edges]
    # Per departure from a slope: the edge it leaves on, the slope and where along it the route leaves it.
    left = [
        (m, entity[m], graph.edge_s1.item(e))
        for m, e in enumerate(edges)
        if on[m] and (m + 1 == len(edges) or entity[m + 1] != entity[m])
    ]
    back = [
        m
        for m, e in enumerate(edges)
        if on[m] and any(d < m and s == entity[m] and graph.edge_s0.item(e) >= at for d, s, at in left)
    ]
    return min(back, default=len(edges))


def no_route_cause(*, graph: SkiGraph, start: int, end: int) -> NoRoute:
    """Why no edge chain leads from start to end: two separate networks, or only the way back.

    Args:
        graph: The resort graph.
        start: Graph index of the start.
        end: Graph index of the end.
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
    elif graph.edge_kind[edge] == EdgeKind.WALK:
        ends = np.asarray((graph.edge_u.item(edge), graph.edge_v.item(edge)), dtype=np.intp)
        return np.column_stack((graph.lonlat[ends], graph.z[ends]))
    else:
        msg = "unreachable: the edge is a walk or not"
        raise ValueError(msg)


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
            c: _route(graph=graph, usable=usable, order=_order(costs=costs, criterion=c), start=start, end=end)
            for c in Criterion
        }
    return out


def plan(
    *, graph: SkiGraph, classes: Mapping[str, RunClass], start: str, end: str
) -> Done[dict[RunClass, dict[Criterion, Route | None]]] | Refusal:
    """The fewest-lifts and the least-skiing route per difficulty cap, or a refusal when there is none.

    Args:
        graph: The resort graph.
        classes: Each slope's class.
        start: The start node id.
        end: The end node id.

    Returns:
        Done with both routes per cap (None where that cap has none); a SAME_NODE refusal when start and end are one
        node, a NO_ROUTE refusal naming its cause when no cap has a route.
    """
    s, t = graph.index(node_id=start), graph.index(node_id=end)
    if s == t:
        return Refusal(reason=RefusalReason.SAME_NODE, detail={})
    elif s != t:
        return _planned(graph=graph, classes=classes, start=s, end=t)
    else:
        msg = "unreachable: start and end are one node or two"
        raise ValueError(msg)


def _planned(
    *, graph: SkiGraph, classes: Mapping[str, RunClass], start: int, end: int
) -> Done[dict[RunClass, dict[Criterion, Route | None]]] | Refusal:
    """The routes between two distinct nodes, or the NO_ROUTE refusal naming its cause when no cap has one."""
    s, t = start, end
    out = _routes(graph=graph, classes=classes, start=s, end=t)
    found = any(r is not None for by in out.values() for r in by.values())
    if found:
        return Done(value=out)
    elif not found:
        return Refusal(reason=RefusalReason.NO_ROUTE, detail={"why": no_route_cause(graph=graph, start=s, end=t).value})
    else:
        assert_never(found)
