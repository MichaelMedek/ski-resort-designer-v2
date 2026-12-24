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

# The caps the user picks, blue, red and black, and the classes each allows: every class up to the cap.
CAPS: Mapping[RunClass, frozenset[RunClass]] = {
    cap: frozenset(RUN_CLASS_ORDER[: RUN_CLASS_ORDER.index(cap) + 1]) for cap in RUN_CLASS_ORDER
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
    NEITHER = "neither"  # one network, but no chain of edges leads from either node to the other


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


def _least(*, graph: SkiGraph, on: Arr, c: NDArray[np.int64], node: int) -> F64:
    """Per node the least total of one cost along the given edges from a node.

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
        return np.floor(np.asarray(dijkstra(mat, directed=True, indices=node)) / n)
    else:
        assert_never(exceeds)


def _tight(*, graph: SkiGraph, usable: Arr, order: tuple[NDArray[np.int64], ...], start: int) -> Arr:
    """The usable edges on some lexicographically least route from start to wherever it leads, cost by cost.

    An edge lies on some least path exactly where it is tight in each cost, so each cost is minimised over the edges
    tight for the costs before it.
    """
    on = usable.copy()
    for c in order:
        best = _least(graph=graph, on=on, c=c, node=start)
        with np.errstate(invalid="ignore"):  # an edge from an unreached node is never tight
            on &= np.isfinite(best[graph.edge_u]) & (best[graph.edge_u] + c == best[graph.edge_v])
    return on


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


def _route(
    *, graph: SkiGraph, usable: Arr, order: tuple[NDArray[np.int64], ...], ends: tuple[int, int], left: set[int]
) -> Route | None:
    """The least route that never leaves a slope to rejoin it farther down, or None where no route leads there."""
    edges = _staying(graph=graph, usable=usable, order=order, ends=ends, left=left)
    if edges is None:
        return None
    elif isinstance(edges, tuple):
        kinds = [graph.edge_kind[k] for k in edges]
        skied = np.asarray([k for k, kind in zip(edges, kinds, strict=True) if kind == EdgeKind.SLOPE], dtype=np.intp)
        return Route(
            edges=edges,
            n_lifts=sum(1 for kind in kinds if kind in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN}),
            slope_length=float(np.sum(graph.edge_length[skied])),
        )
    else:
        assert_never(edges)


def _staying(
    *, graph: SkiGraph, usable: Arr, order: tuple[NDArray[np.int64], ...], ends: tuple[int, int], left: set[int]
) -> Path | None:
    """The least route that stays on its slopes: the least route itself where it does, else the remembering search.

    Each least route that rejoins a slope farther down names the edge it left that slope by, and the search remembers
    from then on whether a route has left by it, until the least route rejoins none; the edges hold for every cap and
    order, so `left` gathers them across the searches of one query.
    """
    start, end = ends
    path = _best(graph=graph, on=usable, order=order, start=start, end=end)
    while isinstance(path, tuple) and (edge := _left_by(graph=graph, edges=path)) is not None:
        left.add(edge)
        path = _remembering(walk=_Walk.of(graph=graph, usable=usable, order=order, left=left), ends=ends)
    return path


# Per slope a route has left by a remembered edge, the point along it from which on the route may not ride it again.
_Limits = tuple[tuple[str, float], ...]
# No remembered edge just ridden.
_OFF = -1


@dataclass(frozen=True, eq=False)
class _Walk:
    """The usable edges as the remembering search reads them: per node its edges out, per edge its costs."""

    slope: list[bool]
    entity: tuple[str, ...]
    s0: list[float]
    s1: list[float]
    to: list[int]
    out: list[list[int]]
    cost: list[tuple[int, ...]]  # the criterion's costs, most important first, then one edge
    left: frozenset[int]  # the remembered edges

    @staticmethod
    def of(*, graph: SkiGraph, usable: Arr, order: tuple[NDArray[np.int64], ...], left: set[int]) -> "_Walk":
        """The usable edges of a graph with a criterion's costs and the remembered edges."""
        out: list[list[int]] = [[] for _ in range(graph.n_nodes)]
        for e in np.flatnonzero(usable).tolist():
            out[graph.edge_u.item(e)].append(e)
        return _Walk(
            slope=[k == EdgeKind.SLOPE for k in graph.edge_kind],
            entity=graph.edge_entity,
            s0=graph.edge_s0.tolist(),
            s1=graph.edge_s1.tolist(),
            to=graph.edge_v.tolist(),
            out=out,
            cost=list(zip(*(c.tolist() for c in order), [1] * graph.edge_u.size, strict=True)),
            left=frozenset(left),
        )


@dataclass(frozen=True, eq=False)
class _Label:
    """A route the search reached a node by: its costs, the node, what it remembers, and the label and edge before."""

    cost: tuple[int, ...]
    node: int
    last: int  # the remembered edge just ridden, or _OFF
    limits: _Limits
    back: "_Label | None"
    edge: int


def _remembering(*, walk: _Walk, ends: tuple[int, int]) -> Path | None:
    """The least route that rejoins no slope farther down than where it left it by a remembered edge, or None.

    A label-setting search over the nodes and what a route remembers (W Irnich and Desaulniers 2005): labels leave in
    the order of their costs, and a label is dropped where one taken before at its node remembers no more, since every
    way on from it is open to the earlier one too. What a route remembers depends on its way there, which no search over
    the nodes alone holds, so this search runs only where the least route breaks the rule.
    """
    start, end = ends
    seq = itertools.count()
    zero = (0,) * len(walk.cost[0])
    heap = [(zero, next(seq), _Label(cost=zero, node=start, last=_OFF, limits=(), back=None, edge=_OFF))]
    taken: list[list[_Limits]] = [[] for _ in walk.out]
    while heap:
        _, _, label = heapq.heappop(heap)
        arrived = label.node == end
        dominated = any(_looser(a=a, b=label.limits) for a in taken[label.node])
        if arrived:
            return _edges_of(label=label)
        elif dominated:
            pass  # an earlier route at this node remembers no more, so every way on from here is open to it too
        elif not dominated:
            taken[label.node].append(_pending(walk=walk, label=label))
            for step in _moves(walk=walk, label=label):
                heapq.heappush(heap, (step.cost, next(seq), step))
        else:
            assert_never(dominated)
    return None


def _moves(*, walk: _Walk, label: _Label) -> list[_Label]:
    """The labels one edge on from a label, along every usable edge the route may still ride."""
    steps = [(e, _limits_after(walk=walk, label=label, edge=e)) for e in walk.out[label.node]]
    return [
        _Label(
            cost=tuple(a + b for a, b in zip(label.cost, walk.cost[e], strict=True)),
            node=walk.to[e],
            last=_remembered(walk=walk, edge=e),
            limits=limits,
            back=label,
            edge=e,
        )
        for e, limits in steps
        if not (walk.slope[e] and any(s == walk.entity[e] and walk.s0[e] >= at for s, at in limits))
    ]


def _limits_after(*, walk: _Walk, label: _Label, edge: int) -> _Limits:
    """The limits as a route rides an edge: a remembered edge just ridden adds its end where the route leaves it."""
    leaves = label.last != _OFF and not (walk.slope[edge] and walk.entity[edge] == walk.entity[label.last])
    if leaves:
        return _with_limit(limits=label.limits, entity=walk.entity[label.last], at=walk.s1[label.last])
    elif not leaves:
        return label.limits
    else:
        assert_never(leaves)


def _pending(*, walk: _Walk, label: _Label) -> _Limits:
    """The most a label can remember after its next edge: its limits and the end of a remembered edge just ridden."""
    ridden = label.last != _OFF
    if ridden:
        return _with_limit(limits=label.limits, entity=walk.entity[label.last], at=walk.s1[label.last])
    elif not ridden:
        return label.limits
    else:
        assert_never(ridden)


def _with_limit(*, limits: _Limits, entity: str, at: float) -> _Limits:
    """The limits with one more on a slope, the higher point of the two where it has one already."""
    held = [q for s, q in limits if s == entity]
    return tuple(sorted([*((s, q) for s, q in limits if s != entity), (entity, min([at, *held]))]))


def _looser(*, a: _Limits, b: _Limits) -> bool:
    """Whether limits a forbid nothing limits b allow: every slope a limits, b limits at the same point or higher up."""
    return all(any(t == s and q <= at for t, q in b) for s, at in a)


def _remembered(*, walk: _Walk, edge: int) -> int:
    """An edge just ridden as a route remembers it: itself where it is a remembered one, else _OFF."""
    remembered = edge in walk.left
    if remembered:
        return edge
    elif not remembered:
        return _OFF
    else:
        assert_never(remembered)


def _edges_of(*, label: _Label) -> Path:
    """The edges of the route that reached a label, its start first."""
    edges: list[int] = []
    at = label
    while at.back is not None:
        edges.append(at.edge)
        at = at.back
    return tuple(reversed(edges))


def _left_by(*, graph: SkiGraph, edges: Path) -> int | None:
    """The edge a route last leaves a slope by before it first comes back to it farther down; None where none."""
    back = _rejoins_at(graph=graph, edges=edges)
    rejoins = back < len(edges)
    if rejoins:
        entity, at = graph.edge_entity[edges[back]], graph.edge_s0.item(edges[back])
        left = [
            m
            for m in range(back)
            if graph.edge_kind[edges[m]] == EdgeKind.SLOPE
            and graph.edge_entity[edges[m]] == entity
            and graph.edge_entity[edges[m + 1]] != entity
            and graph.edge_s1.item(edges[m]) <= at
        ]
        return edges[max(left)]
    elif not rejoins:
        return None
    else:
        assert_never(rejoins)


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
    """Why no edge chain leads from start to end: two separate networks, only the way back, or neither way.

    A shared network says nothing of direction, so the way back is claimed only where an edge chain leads it.

    Args:
        graph: The resort graph.
        start: Graph index of the start.
        end: Graph index of the end.
    """
    adj = adjacency(n=graph.n_nodes, u=graph.edge_u, v=graph.edge_v)
    _, weak = connected_components(adj, connection="weak")
    joined = bool(weak[start] == weak[end])
    back = bool(np.isfinite(dijkstra(adj, directed=True, indices=end, unweighted=True)[start]))
    if not joined:
        return NoRoute.SEPARATE
    elif back:
        return NoRoute.DIRECTION
    elif not back:
        return NoRoute.NEITHER
    else:
        assert_never(back)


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


def usable_at(*, graph: SkiGraph, classes: Mapping[str, RunClass], cap: RunClass) -> Arr:
    """Per edge whether a skier capped at a class may use it: every edge but a slope harder than the cap.

    Args:
        graph: The resort graph.
        classes: Every slope's class.
        cap: The hardest class the skier skis.
    """
    allowed = CAPS[cap]
    harder = [
        k == EdgeKind.SLOPE and classes[e] not in allowed
        for k, e in zip(graph.edge_kind, graph.edge_entity, strict=True)
    ]
    return ~np.asarray(harder, dtype=np.bool_)


def _routes(
    *, graph: SkiGraph, classes: Mapping[str, RunClass], start: int, end: int
) -> dict[RunClass, dict[Criterion, Route | None]]:
    """Per cap and criterion the best route, None where there is none; the edges routes left slopes by hold for all."""
    costs = _costs(graph=graph)
    left: set[int] = set()
    out: dict[RunClass, dict[Criterion, Route | None]] = {}
    for cap in CAPS:
        usable = usable_at(graph=graph, classes=classes, cap=cap)
        out[cap] = {
            c: _route(graph=graph, usable=usable, order=_order(costs=costs, criterion=c), ends=(start, end), left=left)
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
