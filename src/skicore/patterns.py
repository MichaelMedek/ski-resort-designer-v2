# Copyright (c) 2026 Michael Medek
"""Design patterns of a lift network, measured alike on real domains and on a growing extension.

What a lift is for (repeating runs of several classes, connecting to another lift, a summit top, a valley-floor
bottom), how many classes its top serves, and which places a skier reaches without skiing a black run.
"""

from collections.abc import Sequence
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
from skicore.sites import PLACE_M, disc_cells
from skicore.terrain import DemWindow, to_cell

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


def nearest_post(*, window: DemWindow, lonlat: F64) -> F64:
    """The height of the DEM post nearest each point.

    Args:
        window: The loaded DEM window.
        lonlat: The points, (n, 2) lon, lat.

    Returns:
        One height per point, m.
    """
    col, row = to_cell(lon=lonlat[:, 0], lat=lonlat[:, 1])
    i = np.asarray(np.rint(row - 0.5), dtype=np.intp)
    j = np.asarray(np.rint(col - 0.5), dtype=np.intp)
    return window.cells(i=i, j=j)


def is_summit(*, window: DemWindow, lonlat: F64) -> bool:
    """Whether a top is a local terrain maximum: its nearest post is the highest of every post within one place.

    The grid knows the ground only at its posts, so the station's own post decides, with no tolerance.

    Args:
        window: The loaded DEM window.
        lonlat: The top (lon, lat).
    """
    ground = ground_within(window=window, lonlat=lonlat, radius=PLACE_M)
    return bool(np.max(ground) <= nearest_post(window=window, lonlat=lonlat.reshape(1, 2)).item(0))


def is_valley(*, window: DemWindow, lonlat: F64) -> bool:
    """Whether a bottom is a local terrain minimum: its nearest post is the lowest of every post within one place.

    Args:
        window: The loaded DEM window.
        lonlat: The bottom (lon, lat).
    """
    ground = ground_within(window=window, lonlat=lonlat, radius=PLACE_M)
    return bool(np.min(ground) >= nearest_post(window=window, lonlat=lonlat.reshape(1, 2)).item(0))


def is_black(*, run_class: RunClass) -> bool:
    """Whether a run class is black, the steepest class."""
    return run_class == RunClass.BLACK


def ski_edges(*, graph: SkiGraph) -> Arr:
    """The edges a skier uses without riding a lift: runs and walks."""
    return graph.of_kind(kinds=(EdgeKind.SLOPE, EdgeKind.WALK))


def non_black_edges(*, graph: SkiGraph, black: frozenset[str]) -> Arr:
    """The edges a skier uses who skis no black run: lift rides up, walks and the runs that are not black.

    Args:
        graph: The network graph.
        black: The ids of the black runs.
    """
    return graph.of_kind(kinds=(EdgeKind.LIFT, EdgeKind.WALK)) | graph.entity_mask(
        kinds=(EdgeKind.SLOPE,), holds=lambda e: e not in black
    )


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
