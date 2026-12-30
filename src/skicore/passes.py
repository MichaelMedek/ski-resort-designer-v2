# Copyright (c) 2026 Michael Medek
"""The pass-through nodes of an import, where just two slope pieces meet, joined away unless two lifts need their walks.

Owner rule (nodes stand only where they matter): a node is a lift station, an end of a run or a junction of at least
three slope pieces, counted over slopes and never over walks; the import joins every other one away before the second
walk pass, and keeps one only where its walks give two lifts the only way between them.
"""

from typing import assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from skicore.edits import EditContext, joined_at
from skicore.geo import Arr, frame_for
from skicore.graph import EdgeKind, SkiGraph, adjacency, build_graph
from skicore.model import Model, id_number
from skicore.walks import WalkKind

I64 = NDArray[np.int64]
RIDES = frozenset({EdgeKind.LIFT, EdgeKind.LIFT_DOWN})  # the edges a skier rides, never skis or walks


def runless_station_nodes(*, model: Model, link_m: float) -> frozenset[str]:
    """The node of every real lift station no slope holds: the nearest node of a real run within the link distance.

    Owner rule (real resorts stay whole): the import gives such a station a node on the nearest real run, where a walk
    joins them, so that node matters as a junction does.

    Args:
        model: The design.
        link_m: The learned link distance, m.
    """
    held = {n for s in model.slopes.values() for n in s.nodes}
    stations = sorted({n for x in model.lifts.values() if x.sources for n in (x.bottom, x.top)} - held)
    on_runs = sorted({n for s in model.slopes.values() if s.sources for n in s.nodes})
    found = bool(stations) and bool(on_runs)
    if not found:
        return frozenset()
    elif found:
        a, b = model.lonlats(ids=stations), model.lonlats(ids=on_runs)
        frame = frame_for(lonlat=np.vstack((a, b)))
        d, k = cKDTree(frame.xy_of(lonlat=b)).query(frame.xy_of(lonlat=a))
        return frozenset(on_runs[j] for j in np.asarray(k)[np.asarray(d) <= link_m].tolist())
    else:
        assert_never(found)


def pass_nodes(*, model: Model, among: frozenset[str], link_m: float) -> list[str]:
    """The given nodes where exactly one slope piece arrives and one leaves and no lift has a station, in id order.

    A slope's first node has a piece leaving it, its last one a piece arriving and each inner chain node one of each;
    the node a real station no slope holds walks to is no pass-through node.

    Args:
        model: The design.
        among: The nodes that may be pass-through nodes.
        link_m: The learned link distance, m.
    """
    ids = sorted(model.nodes)
    index = {n: k for k, n in enumerate(ids)}
    slopes = list(model.slopes.values())
    first = [index[s.nodes[0]] for s in slopes]
    last = [index[s.nodes[-1]] for s in slopes]
    inner = [index[n] for s in slopes for n in s.nodes[1:-1]]
    arrive = np.bincount(np.asarray(last + inner, dtype=np.intp), minlength=len(ids))
    leave = np.bincount(np.asarray(first + inner, dtype=np.intp), minlength=len(ids))
    station = np.isin(ids, [n for x in model.lifts.values() for n in (x.bottom, x.top)])
    kept = np.isin(ids, sorted(runless_station_nodes(model=model, link_m=link_m)))
    through = (arrive == 1) & (leave == 1) & ~station & ~kept & np.isin(ids, sorted(among))
    return sorted((ids[k] for k in np.flatnonzero(through).tolist()), key=lambda n: id_number(object_id=n))


def _ways(*, graph: SkiGraph) -> tuple[I64, I64, I64, I64]:
    """The ways a skier skis or walks before the second walk pass: the slope edges and the walk rule's walks both ways.

    Returns:
        The tails and heads of every way, and each walk's two ends in graph nodes, -1 for a slope edge.
    """
    slope = graph.of_kind(kinds=(EdgeKind.SLOPE,))
    links = np.asarray(graph.hub_links, dtype=np.int64).reshape(-1, 3)
    rule = np.asarray([k == WalkKind.RULE for k in graph.hub_kinds], dtype=np.bool_)
    a, b, both = links[rule, 0], links[rule, 1], links[rule, 2].astype(np.bool_)
    none = np.full(int(np.sum(slope)), -1, dtype=np.int64)
    tails = np.concatenate((graph.edge_u[slope], a, b[both]))
    heads = np.concatenate((graph.edge_v[slope], b, a[both]))
    return tails, heads, np.concatenate((none, a, a[both])), np.concatenate((none, b, b[both]))


def _reach(*, graph: SkiGraph, ways: tuple[I64, I64], cut: Arr) -> Arr:
    """Per station riders leave a lift at and station riders board one at, whether the uncut ways lead to it."""
    ride = graph.of_kind(kinds=RIDES)
    leave, board = np.unique(graph.edge_v[ride]), np.unique(graph.edge_u[ride])
    tails, heads = ways
    adj = adjacency(n=graph.n_nodes, u=tails[~cut], v=heads[~cut])
    hops = dijkstra(adj, directed=True, indices=leave, unweighted=True).reshape(leave.size, graph.n_nodes)
    return np.asarray(np.isfinite(hops[:, board]))


def needed_by_lifts(*, graph: SkiGraph, nodes: list[str]) -> frozenset[str]:
    """The nodes whose walks a way from a lift to a lift needs, tried in order; every other one goes with its walks.

    Over the slopes and the walk rule's walks, without the rides and the second pass's transfers, a node stays where
    taking its walks, after those of the nodes tried before it, leaves some station riders board unreached from a
    station riders leave that reached it.

    Args:
        graph: The resort graph of the design with the nodes.
        nodes: The pass-through nodes, in the order they are tried.
    """
    tails, heads, end_a, end_b = _ways(graph=graph)
    at = np.asarray([graph.index(node_id=n) for n in nodes], dtype=np.int64)
    walked = (np.isin(end_a, at) | np.isin(end_b, at)) & (end_a >= 0)
    tried = bool(np.any(graph.of_kind(kinds=RIDES))) and bool(np.any(walked))
    if not tried:
        return frozenset()  # no lift a walk joins, or no walk at the nodes: every node goes
    elif tried:
        before = _reach(graph=graph, ways=(tails, heads), cut=np.zeros(tails.size, dtype=np.bool_))
        # Taking every walk at once changing nothing means taking any of them in order changes nothing either.
        spare = bool(np.array_equal(_reach(graph=graph, ways=(tails, heads), cut=walked), before))
        if spare:
            return frozenset()
        elif not spare:
            return _in_order(graph=graph, ways=(tails, heads, end_a, end_b), tried=(nodes, at, walked), before=before)
        else:
            assert_never(spare)
    else:
        assert_never(tried)


def _in_order(
    *, graph: SkiGraph, ways: tuple[I64, I64, I64, I64], tried: tuple[list[str], I64, Arr], before: Arr
) -> frozenset[str]:
    """The nodes whose walks some lift station reach needs, each tried after the walks of the nodes before it are gone.

    Args:
        graph: The resort graph.
        ways: The tails and heads of every way, and each walk's two ends, -1 for a slope edge.
        tried: The nodes in order, their graph nodes, and per way whether it is a walk at one of them.
        before: The reach of the lift stations with every way.
    """
    tails, heads, end_a, end_b = ways
    nodes, at, walked = tried
    cut = np.zeros(tails.size, dtype=np.bool_)
    needed: set[str] = set()
    for n, k in zip(nodes, at.tolist(), strict=True):
        trial = cut | (walked & ((end_a == k) | (end_b == k)))
        same = bool(np.array_equal(_reach(graph=graph, ways=(tails, heads), cut=trial), before))
        if same:
            cut = trial
        elif not same:
            needed.add(n)
        else:
            assert_never(same)
    return frozenset(needed)


def without_passes(*, model: Model, made: frozenset[str], ctx: EditContext) -> Model:
    """The imported design with its pass-through nodes joined away, but those two lifts need for their walks.

    Only the nodes the import made are candidates, so what the user built or the design held before stays as it is.

    Args:
        model: The design after the import, its ends landed and its crossings shared.
        made: The nodes the import made.
        ctx: The terrain window, rules and derive cache.
    """
    candidates = pass_nodes(model=model, among=made, link_m=ctx.rules.hubs.link_m)
    graph = build_graph(model=model, window=ctx.window, rules=ctx.rules)
    needed = needed_by_lifts(graph=graph, nodes=candidates)
    return joined_at(model=model, nodes=frozenset(candidates) - needed, ctx=ctx)
