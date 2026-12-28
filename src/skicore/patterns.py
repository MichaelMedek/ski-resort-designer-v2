# Copyright (c) 2026 Michael Medek
"""Design patterns of a lift network, measured alike on real domains and on a growing extension.

What a lift is for (repeating runs of several classes, connecting to another lift, a summit top, a valley-floor
bottom), how many classes its top serves, and which places a skier reaches without skiing a black run.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from skicore.errors import ContractError
from skicore.geo import F64, Arr
from skicore.graph import EdgeKind, SkiGraph, adjacency
from skicore.kinds import Purpose, RunClass
from skicore.model import Lift
from skicore.rules import Rules
from skicore.sites import disc_cells
from skicore.terrain import DemWindow

Ints = NDArray[np.intp]


def _disc(*, window: DemWindow, lonlat: F64, radius: float) -> F64:
    """The height of every DEM cell whose centre lies within the radius of a point, NaN where it has no terrain."""
    i, j = disc_cells(lonlat=lonlat, radius=radius)
    return window.cells(i=i, j=j)


def ground_known(*, window: DemWindow, lonlat: F64, radius: float) -> bool:
    """Whether every DEM cell whose centre lies within the radius of a point has terrain, so its ground can be read.

    A planned station near the end of the loaded terrain or beside a no-data hole has unknown ground around it; such a
    place is not one the planner can judge, and not a broken contract.

    Args:
        window: The loaded DEM window.
        lonlat: The point (lon, lat).
        radius: The radius, m.
    """
    return bool(np.all(np.isfinite(_disc(window=window, lonlat=lonlat, radius=radius))))


def ground_within(*, window: DemWindow, lonlat: F64, radius: float) -> F64:
    """The height of every DEM cell whose centre lies within the radius of a point.

    Args:
        window: The loaded DEM window.
        lonlat: The point (lon, lat).
        radius: The radius, m.

    Returns:
        The heights, m.

    Raises:
        ContractError: A cell within the radius has no terrain; a planned station is checked by ground_known first.
    """
    z = _disc(window=window, lonlat=lonlat, radius=radius)
    known = bool(np.all(np.isfinite(z)))
    if not known:
        msg = f"no terrain within {radius:.0f} m of the station at {lonlat.tolist()}"
        raise ContractError(msg)
    elif known:
        return z
    else:
        assert_never(known)


def is_summit(*, window: DemWindow, lonlat: F64, z: float, rules: Rules) -> bool:
    """Whether a top is a local terrain maximum: no ground within the link distance higher beyond the height noise.

    Args:
        window: The loaded DEM window.
        lonlat: The top (lon, lat).
        z: The top's height, m.
        rules: The network scales.
    """
    ground = ground_within(window=window, lonlat=lonlat, radius=rules.hubs.link_m)
    return bool(np.max(ground) <= z + rules.hubs.level_eps_m)


def is_valley(*, window: DemWindow, lonlat: F64, z: float, rules: Rules) -> bool:
    """Whether a bottom is a local terrain minimum: no ground within the link distance lower beyond the height noise.

    Args:
        window: The loaded DEM window.
        lonlat: The bottom (lon, lat).
        z: The bottom's height, m.
        rules: The network scales.
    """
    ground = ground_within(window=window, lonlat=lonlat, radius=rules.hubs.link_m)
    return bool(np.min(ground) >= z - rules.hubs.level_eps_m)


def is_black(*, run_class: RunClass) -> bool:
    """Whether a run class is black, the steepest class."""
    return run_class == RunClass.BLACK


def ski_edges(*, graph: SkiGraph) -> Arr:
    """The edges a skier uses without riding a lift: runs and walks."""
    return np.asarray([k in {EdgeKind.SLOPE, EdgeKind.WALK} for k in graph.edge_kind], dtype=np.bool_)


def non_black_edges(*, graph: SkiGraph, black: frozenset[str]) -> Arr:
    """The edges a skier uses who skis no black run: lift rides up, walks and the runs that are not black.

    Args:
        graph: The network graph.
        black: The ids of the black runs.
    """
    out = [
        k in {EdgeKind.LIFT, EdgeKind.WALK} or (k == EdgeKind.SLOPE and e not in black)
        for k, e in zip(graph.edge_kind, graph.edge_entity, strict=True)
    ]
    return np.asarray(out, dtype=np.bool_)


Adjacency = csr_array[np.float64, tuple[int, int]]


def edge_adjacency(*, graph: SkiGraph, edges: Arr, reverse: bool) -> Adjacency:
    """The 0/1 adjacency of the given edges, each edge reversed when asked.

    Args:
        graph: The network graph.
        edges: Per edge whether it is used.
        reverse: Whether each edge leads from its head to its tail instead.
    """
    if reverse:
        return adjacency(n=graph.n_nodes, u=graph.edge_v[edges], v=graph.edge_u[edges])
    elif not reverse:
        return adjacency(n=graph.n_nodes, u=graph.edge_u[edges], v=graph.edge_v[edges])
    else:
        assert_never(reverse)


def reached(*, adj: Adjacency, sources: Ints) -> Arr:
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


def reached_each(*, adj: Adjacency, sources: Ints) -> Arr:
    """Per source, the nodes an adjacency leads to from it, the source included.

    Args:
        adj: The adjacency.
        sources: The source node indices.

    Returns:
        (sources, nodes) whether each node is reached from each source.
    """
    dist = dijkstra(adj, indices=sources, unweighted=True)
    return np.asarray(np.isfinite(dist)).reshape(len(sources), adj.shape[0])


def no_way_back(*, graph: SkiGraph, black: frozenset[str], lifts: Sequence[Lift]) -> frozenset[str]:
    """The given lifts that ride down: those no way leads from whose top back to their bottom without them.

    Owner rule: a lift the import or a lasso tool builds rides down only where the route planner finds no route from its
    top to its bottom over blue and red runs, walks and other lifts ridden up; a way that needs a black run counts as
    none. A way back that rode the lift itself would reach its bottom before boarding it, and a route that leaves a run
    to rejoin it farther down may ski on along it instead, so one search from every top at once decides every lift
    alike, as the route planner would, whatever their order.

    Args:
        graph: The design's graph, its walks built.
        black: The ids of its black runs.
        lifts: The lifts to decide.
    """
    if not lifts:
        return frozenset()
    elif lifts:
        tops = np.asarray([graph.index(node_id=x.top) for x in lifts], dtype=np.intp)
        bottoms = np.asarray([graph.index(node_id=x.bottom) for x in lifts], dtype=np.intp)
        starts, row = np.unique(tops, return_inverse=True)
        adj = edge_adjacency(graph=graph, edges=non_black_edges(graph=graph, black=black), reverse=False)
        back = reached_each(adj=adj, sources=starts)[row.reshape(-1), bottoms]
        return frozenset(x.id for x, b in zip(lifts, back.tolist(), strict=True) if not b)
    else:
        msg = "unreachable: there are lifts to decide or none"
        raise ValueError(msg)


@dataclass(frozen=True)
class TopRuns:
    """The runs a lift's top serves: their classes, and the classes of those that lead back to its own bottom."""

    classes: frozenset[RunClass]
    back: frozenset[RunClass]


def purposes(*, back: frozenset[RunClass], connect: bool, summit: bool, valley: bool) -> frozenset[Purpose]:
    """The purposes a lift holds.

    Args:
        back: The classes of the runs from its top that lead back to its own bottom.
        connect: Whether its top reaches another lift's bottom on skis.
        summit: Whether its top is a summit station.
        valley: Whether its bottom is a valley-floor station.
    """
    held = {Purpose.REPEAT: len(back) > 1, Purpose.CONNECT: connect, Purpose.SUMMIT: summit, Purpose.VALLEY: valley}
    return frozenset(p for p, h in held.items() if h)


def walk_edges(*, graph: SkiGraph) -> Arr:
    """The walks of the graph: the edges that join a station complex to the runs beside it."""
    return np.asarray([k == EdgeKind.WALK for k in graph.edge_kind], dtype=np.bool_)


def top_runs(*, graph: SkiGraph, classes: Mapping[str, RunClass], at: Arr, back_to: Arr) -> TopRuns:
    """The runs a lift's top serves: those leaving a place a skier walks to from the top, and which of them lead back.

    Args:
        graph: The network graph.
        classes: The class of every run.
        at: Per node whether a skier walks to it from the top, the top included.
        back_to: Per node whether skiing from it reaches the lift's own bottom.
    """
    slope = np.asarray([k == EdgeKind.SLOPE for k in graph.edge_kind], dtype=np.bool_)
    leaving = np.flatnonzero(at[graph.edge_u] & slope)
    runs = {graph.edge_entity[e]: e for e in leaving.tolist()}
    return TopRuns(
        classes=frozenset(classes[s] for s in runs),
        back=frozenset(classes[s] for s, e in runs.items() if back_to.item(graph.edge_v.item(e))),
    )
