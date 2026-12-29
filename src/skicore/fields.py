# Copyright (c) 2026 Michael Medek
"""Run fields of automatic extension: multi-source least-cost fields on the planning grid inside the lasso.

On the reversed graph a field gives the cost to ski from a cell into the network (a new top); on the forward graph
the cost to ski from the network down to a cell (a new valley station). Predecessors are the slopelines.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label, maximum_filter
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from skicore.constants import M2_PER_KM2, PERCENT, PLAN_ARRAY_BYTES
from skicore.geo import F64, Arr, LocalFrame, ball_pairs, polygon_mask
from skicore.kinds import RUN_CLASS_ORDER, RunClass
from skicore.router import cross_penalty, grade_penalty
from skicore.rules import Rules
from skicore.terrain import DemWindow, TerrainGrid, along_cross, grid

# The 8 king steps: the fields need distances and slopelines, not headings.
STEPS: NDArray[np.intp] = np.asarray(
    [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], dtype=np.intp
)
# The most float64 values one vectorised planning array holds within the planning memory budget.
PLAN_VALUES: Final = PLAN_ARRAY_BYTES // np.dtype(np.float64).itemsize


@dataclass(frozen=True, eq=False)
class PlanGrid:
    """The planning grid of a lasso: terrain, the cells inside the lasso, and their indices."""

    terrain: TerrainGrid
    cy: NDArray[np.intp]  # row of each active cell
    cx: NDArray[np.intp]
    index: NDArray[np.intp]  # (ny, nx) -> active cell or -1
    centres: cKDTree  # the active cells' centres, searched by distance
    # Per admitted class: skiing edges, and the same reversed.
    ski: Mapping[RunClass, tuple[csr_array[np.float64, tuple[int, int]], csr_array[np.float64, tuple[int, int]]]]

    @property
    def n(self) -> int:
        """Number of active cells."""
        return int(self.cy.size)

    def xy(self, *, cells: NDArray[np.intp]) -> F64:
        """Frame coordinates of cell centres.

        Args:
            cells: Active cell indices.

        Returns:
            The (n, 2) cell-centre coordinates in metres.
        """
        t = self.terrain
        return np.column_stack((t.x0 + self.cx[cells] * t.step, t.y0 + self.cy[cells] * t.step))

    def z(self, *, cells: NDArray[np.intp]) -> F64:
        """Terrain height of cells.

        Args:
            cells: Active cell indices.
        """
        return np.asarray(self.terrain.z[self.cy[cells], self.cx[cells]])

    def cells_of(self, *, xy: F64) -> NDArray[np.intp]:
        """Active cell of each point.

        Args:
            xy: Points as (x, y) rows in metres.

        Returns:
            The active cell of each point, -1 outside the active cells.
        """
        t = self.terrain
        j = np.round((xy[:, 0] - t.x0) / t.step).astype(np.intp)
        i = np.round((xy[:, 1] - t.y0) / t.step).astype(np.intp)
        ok = (i >= 0) & (i < t.shape[0]) & (j >= 0) & (j < t.shape[1])
        out = np.full(len(xy), -1, dtype=np.intp)
        out[ok] = self.index[i[ok], j[ok]]
        return out


def _inside(*, terrain: TerrainGrid, lasso_xy: F64, step: float) -> Arr:
    """The grid cells inside the lasso with known terrain.

    Args:
        terrain: The planning terrain grid.
        lasso_xy: Lasso vertices in the frame.
        step: Grid step, m.

    Returns:
        The (ny, nx) mask.
    """
    ny, nx = terrain.shape
    xs = terrain.x0 + step * np.arange(nx)
    ys = terrain.y0 + step * np.arange(ny)
    return (
        polygon_mask(polygon_xy=lasso_xy, x=xs, y=ys)
        & np.isfinite(terrain.z)
        & np.isfinite(terrain.dzdx)
        & np.isfinite(terrain.dzdy)
    )


def lasso_fits(*, lasso_xy: F64, rules: Rules) -> bool:
    """Whether the skiing graph of a lasso fits the planning memory budget, decided before any of it is built.

    The graph holds one edge per king step out of every cell of the grid over the lasso's bounding box, and the box
    alone bounds that cell count, so a lasso of any size is decided at once.

    Args:
        lasso_xy: Lasso vertices in the frame.
        rules: The planner rules.
    """
    step = rules.calibration.grid_plan_m
    span: F64 = np.maximum.reduce(lasso_xy, axis=0) - np.minimum.reduce(lasso_xy, axis=0)
    cells = (np.floor(span / step) + 1.0).prod()
    return int(cells) * len(STEPS) <= PLAN_VALUES


def plan_grid(*, window: DemWindow, frame: LocalFrame, lasso_xy: F64, rules: Rules) -> PlanGrid:
    """The planning grid of a lasso with its skiing graphs, built once per lasso.

    A lasso beyond the planning memory budget plans on no cell: Extend refuses it first, and Connect joins it by the
    lifts a user could place alone, which need no cell.

    Args:
        window: The terrain window.
        frame: The local frame of the lasso.
        lasso_xy: Lasso vertices in the frame.
        rules: The planner rules.
    """
    step = rules.calibration.grid_plan_m
    lo: F64 = np.minimum.reduce(lasso_xy, axis=0)
    hi: F64 = np.maximum.reduce(lasso_xy, axis=0)
    fits = lasso_fits(lasso_xy=lasso_xy, rules=rules)
    if fits:
        terrain = grid(window=window, frame=frame, bbox_xy=(lo.item(0), lo.item(1), hi.item(0), hi.item(1)), step=step)
    elif not fits:
        empty = np.empty((0, 0), dtype=np.float64)
        terrain = TerrainGrid(x0=lo.item(0), y0=lo.item(1), step=step, z=empty, dzdx=empty, dzdy=empty)
    else:
        assert_never(fits)
    return _plan_grid(terrain=terrain, lasso_xy=lasso_xy, rules=rules)


def _plan_grid(*, terrain: TerrainGrid, lasso_xy: F64, rules: Rules) -> PlanGrid:
    """The planning grid of a lasso on the terrain grid over its bounding box, or over none beyond the budget."""
    step = terrain.step
    inside = _inside(terrain=terrain, lasso_xy=lasso_xy, step=step)
    cy, cx = np.nonzero(inside)
    index = np.full(terrain.shape, -1, dtype=np.intp)
    index[cy, cx] = np.arange(cy.size)
    centres = cKDTree(np.column_stack((terrain.x0 + cx * step, terrain.y0 + cy * step)))
    pg = PlanGrid(
        terrain=terrain,
        cy=cy,
        cx=cx,
        index=index,
        centres=centres,
        ski=MappingProxyType({}),
    )
    ski: dict[RunClass, tuple[csr_array[np.float64, tuple[int, int]], csr_array[np.float64, tuple[int, int]]]] = {}
    for cls in RUN_CLASS_ORDER:  # built once per lasso: every field and every joining run searches them
        u, v, w = ski_edges(pg=pg, run_class=cls, rules=rules)
        ski[cls] = (csr_array((w, (u, v)), shape=(pg.n, pg.n)), csr_array((w, (v, u)), shape=(pg.n, pg.n)))
    return replace(pg, ski=MappingProxyType(ski))


@dataclass(frozen=True, eq=False)
class RunField:
    """A least-cost field of one run class from the source cells of the network, with its slopelines."""

    run_class: RunClass
    reverse: bool
    dist: F64  # per active cell
    pred: NDArray[np.intp]  # predecessor towards the sources
    source: NDArray[np.intp]  # the source cell each cell's slopeline reaches (-1 if none)

    def traces(self, *, cells: NDArray[np.intp]) -> list[NDArray[np.intp]]:
        """The slopelines from cells to their sources, every one walked back at once, a step per row.

        Args:
            cells: The active cells to start from.

        Returns:
            Per cell the cells of its slopeline in skiing order (downhill).
        """
        # A source has no predecessor (-1); as its own, a walk that reached it stays there.
        home = np.where(self.pred >= 0, self.pred, np.arange(self.pred.size, dtype=np.intp))
        rows = [np.asarray(cells, dtype=np.intp)]
        while (home[rows[-1]] != rows[-1]).any():
            rows.append(home[rows[-1]])
        walks = np.column_stack(rows)
        # A cell is never its own predecessor, so each walk moves on every step until its source.
        lengths: list[int] = (np.count_nonzero(walks[:, 1:] != walks[:, :-1], axis=1) + 1).tolist()
        paths = [walks[k, :n] for k, n in enumerate(lengths)]
        if self.reverse:
            return paths
        elif not self.reverse:
            return [p[::-1] for p in paths]
        else:
            assert_never(self.reverse)


def _king_edges(*, pg: PlanGrid) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Every king step u -> v between two active cells.

    Args:
        pg: The planning grid.
    """
    t = pg.terrain
    src: list[NDArray[np.intp]] = []
    dst: list[NDArray[np.intp]] = []
    for k in range(len(STEPS)):
        dx, dy = STEPS.item(k, 0), STEPS.item(k, 1)
        ty, tx = pg.cy + dy, pg.cx + dx
        ok = (ty >= 0) & (ty < t.shape[0]) & (tx >= 0) & (tx < t.shape[1])
        tgt = np.full(pg.n, -1, dtype=np.intp)
        tgt[ok] = pg.index[ty[ok], tx[ok]]
        good = tgt >= 0
        src.append(np.nonzero(good)[0])
        dst.append(tgt[good])
    return np.concatenate(src), np.concatenate(dst)


def _edge_slopes(*, pg: PlanGrid, u: NDArray[np.intp], v: NDArray[np.intp]) -> tuple[F64, F64, F64]:
    """Length, along-grade and cross-slope of each edge u -> v.

    Args:
        pg: The planning grid.
        u: The edge sources.
        v: The edge targets.

    Returns:
        The edge lengths (m), grades (%, positive downhill) and cross-slopes (%).
    """
    t = pg.terrain
    d = pg.xy(cells=v) - pg.xy(cells=u)
    ds = np.hypot(d[:, 0], d[:, 1])
    g = PERCENT * (pg.z(cells=u) - pg.z(cells=v)) / ds
    ux, uy = d[:, 0] / ds, d[:, 1] / ds
    gx = 0.5 * (t.dzdx[pg.cy[u], pg.cx[u]] + t.dzdx[pg.cy[v], pg.cx[v]])
    gy = 0.5 * (t.dzdy[pg.cy[u], pg.cx[u]] + t.dzdy[pg.cy[v], pg.cx[v]])
    _, c = along_cross(gx=gx, gy=gy, ux=ux, uy=uy)
    return ds, g, c


def ski_edges(*, pg: PlanGrid, run_class: RunClass, rules: Rules) -> tuple[NDArray[np.intp], NDArray[np.intp], F64]:
    """Directed skiing edges u -> v between active cells with the cost of the class (no sketch terms).

    Args:
        pg: The planning grid.
        run_class: The run class whose costs apply.
        rules: The planner rules.

    Returns:
        The edge sources, targets and costs.
    """
    cal = rules.calibration
    rr = rules.runs[run_class]
    u, v = _king_edges(pg=pg)
    ds, g, c = _edge_slopes(pg=pg, u=u, v=v)
    cost = ds * (1.0 + grade_penalty(g=g, run=rr, rules=rules) + cal.router_w_cross * cross_penalty(c=c, run=rr))
    keep = np.isfinite(cost)
    return u[keep], v[keep], cost[keep]


@dataclass(frozen=True, eq=False)
class Search:
    """One bounded least-cost search from a cell: its settled cells and predecessors, and whether it proves the rest.

    Only the settled cells are kept, so a search retains what it reached, never the whole grid.
    """

    cells: NDArray[np.int32]  # the settled cells, ascending
    pred: NDArray[np.int32]  # the position in `cells` of each settled cell's predecessor towards the start, -1 at it
    complete: bool  # every cell it left unreached is unreachable

    @property
    def nbytes(self) -> int:
        """The bytes the search retains."""
        return self.cells.nbytes + self.pred.nbytes

    def settled(self, *, at: NDArray[np.intp]) -> NDArray[np.bool_]:
        """Which of the cells the search settled."""
        pos = np.minimum(np.searchsorted(self.cells, at), self.cells.size - 1)
        return np.asarray(self.cells[pos] == at, dtype=np.bool_)

    def positions(self, *, at: NDArray[np.intp]) -> NDArray[np.intp]:
        """The position in `cells` of each of the cells, every one settled."""
        return np.asarray(np.searchsorted(self.cells, at), dtype=np.intp)


# The searches already run per class and start cell; the skiing graphs are fixed for a lasso, so they stay valid.
Searches = dict[tuple[RunClass, int], Search]
# CHOICE architecture: the most bytes the searches of one lasso retain, one planning array, so the memo never holds
# more than one skiing graph of an admitted lasso; the oldest searches give way and run again when asked.
SEARCH_MEMO_BYTES: Final = PLAN_ARRAY_BYTES


def _search(*, pg: PlanGrid, run_class: RunClass, source: int, targets: NDArray[np.intp]) -> Search:
    """The doubling bounded search from one cell until it reaches the targets or proves the rest unreachable.

    Args:
        pg: The planning grid with its skiing graphs.
        run_class: The class whose graph is searched.
        source: The start cell.
        targets: The end cells.
    """
    graph = pg.ski[run_class][0]
    heaviest = float(np.max(graph.data, initial=0.0))
    span = pg.xy(cells=targets) - pg.xy(cells=np.asarray([source], dtype=np.intp))
    limit = max(float(np.max(np.hypot(span[:, 0], span[:, 1]), initial=0.0)), pg.terrain.step)
    reached = -1
    while True:
        dist, pred = dijkstra(graph, directed=True, indices=source, limit=limit, return_predecessors=True)
        settled = int(np.count_nonzero(np.isfinite(dist)))
        complete = settled == reached and limit / 2.0 >= heaviest
        done = bool(np.isfinite(dist[targets]).all() or complete)
        if done:
            cells = np.flatnonzero(np.isfinite(dist)).astype(np.int32)
            before = pred[cells]
            at = np.where(before >= 0, np.searchsorted(cells, before), -1).astype(np.int32)
            return Search(cells=cells, pred=at, complete=complete)
        elif not done:
            reached = settled
            limit *= 2.0
        else:
            assert_never(done)


def run_field(*, pg: PlanGrid, sources: NDArray[np.intp], run_class: RunClass, reverse: bool) -> RunField:
    """The least-cost field of one run class from the source cells.

    Args:
        pg: The planning grid with its skiing graphs.
        sources: The source cells of the network.
        run_class: The run class whose graph is searched.
        reverse: True for the cost to ski from each cell into the sources (new top); False for the cost from the
            sources down to it (new valley station).
    """
    forward, backward = pg.ski[run_class]
    if reverse:  # searches from the sources against the skiing direction
        mat = backward
    elif not reverse:
        mat = forward
    else:
        assert_never(reverse)
    dist, pred, src = dijkstra(mat, directed=True, indices=sources, min_only=True, return_predecessors=True)
    return RunField(
        run_class=run_class,
        reverse=reverse,
        dist=np.asarray(dist),
        pred=np.asarray(pred, dtype=np.intp),
        source=np.asarray(src, dtype=np.intp),
    )


def local_maxima(*, grid: F64, radius: int) -> Arr:
    """The cells highest within a disc of the radius, one cell for each plateau of equal maxima.

    Neighbouring maxima lie within each other's disc and so are equal; each connected group of them is one plateau, a
    lake or a flat summit, and keeps its first cell in row order, so a plateau is one station, not one per cell.

    Args:
        grid: Values per grid cell, -inf where there is none.
        radius: The disc radius in cells, at least one.
    """
    offsets: NDArray[np.intp] = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    footprint: NDArray[np.bool_] = offsets[0] ** 2 + offsets[1] ** 2 <= radius * radius
    top: Arr = (grid == maximum_filter(grid, footprint=footprint)) & np.isfinite(grid)
    labels, _ = label(top, structure=np.ones((3, 3), dtype=np.bool_))
    flat = np.asarray(labels, dtype=np.intp).ravel()
    _, first = np.unique(flat, return_index=True)
    out = np.zeros(flat.size, dtype=np.bool_)
    out[first[flat[first] > 0]] = True
    kept: Arr = out.reshape(grid.shape)
    return kept


def skiable_cells(*, pg: PlanGrid, fields: Iterable[RunField]) -> Arr:
    """The skiable cells of the planning grid: those a run field of an admitted class reaches, in either direction.

    Args:
        pg: The planning grid.
        fields: The run fields of every admitted class in both directions from the network's sources.
    """
    out = np.zeros(pg.n, dtype=np.bool_)
    for f in fields:
        out |= np.isfinite(f.dist)
    return out


def cells_near(*, pg: PlanGrid, xy: F64, radius: float) -> Arr:
    """The active cells whose centre lies within a distance of any of the points.

    Args:
        pg: The planning grid.
        xy: Points as (x, y) rows in metres.
        radius: The distance, m.
    """
    near = np.zeros(pg.n, dtype=np.bool_)
    near[ball_pairs(tree=pg.centres, points=xy, r=radius)[1]] = True
    return near


def in_strip(*, cells_xy: F64, runs_xy: list[F64], radius: float) -> Arr:
    """Whether each point lies within a distance of a run and nearest to a vertex of it that is not one of its ends.

    This is the strip a run serves on both sides, 2r per metre of run in open terrain: the half discs beyond its ends
    are left out, so a short run in fresh terrain serves no more per metre than a long one.

    Args:
        cells_xy: The points (x, y), m.
        runs_xy: Each run's vertices (x, y), m, in order.
        radius: The distance, m.
    """
    out = np.zeros(len(cells_xy), dtype=np.bool_)
    for xy in runs_xy:
        d, i = cKDTree(xy).query(cells_xy, distance_upper_bound=radius)
        out |= np.isfinite(d) & (i > 0) & (i < len(xy) - 1)
    return out


def cell_km2(*, pg: PlanGrid) -> float:
    """The area of one planning cell, km2."""
    return pg.terrain.step**2 / M2_PER_KM2


def bounded_slopelines(
    *, pg: PlanGrid, run_class: RunClass, source: int, targets: NDArray[np.intp], searches: Searches
) -> list[NDArray[np.intp] | None]:
    """The cheapest slopelines of a class from one cell down to each of some cells, searching no farther than needed.

    The bound starts at the farthest target's plane distance, a floor, and doubles until all are reached or a doubling
    adds no cell while half the bound covers the costliest step, proving the rest unreachable; memo SEARCH_MEMO_BYTES.

    Args:
        pg: The planning grid with its skiing graphs.
        run_class: The class whose graph is searched.
        source: The start cell.
        targets: The end cells.
        searches: The searches run so far on this grid, extended in place.

    Returns:
        Per target its cells from the source down to it, or None when the class cannot ski there.
    """
    key = (run_class, source)
    if key not in searches or not (searches[key].complete or searches[key].settled(at=targets).all()):
        fresh = _search(pg=pg, run_class=run_class, source=source, targets=targets)
        _remember(searches=searches, key=key, search=fresh)
    elif not (key not in searches or not (searches[key].complete or searches[key].settled(at=targets).all())):
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)
    search = searches[key]
    reached = search.settled(at=targets)
    ok = reached.copy()
    ok[reached] = search.pred[search.positions(at=targets[reached])] >= 0  # the start itself has no slopeline
    steps = _walk_back(search=search, starts=targets[ok], source=source)
    lengths = np.count_nonzero(steps != source, axis=0) + 1  # each walk holds the source once, at its end
    paths = iter(steps[: lengths.item(k), k][::-1].astype(np.intp) for k in range(lengths.size))
    out: list[NDArray[np.intp] | None] = []
    for reached in ok.tolist():
        if reached:
            out.append(next(paths))
        elif not reached:
            out.append(None)
        else:
            assert_never(reached)
    return out


def _remember(*, searches: Searches, key: tuple[RunClass, int], search: Search) -> None:
    """Keep a search in the memo, letting the oldest ones go until every kept search fits SEARCH_MEMO_BYTES."""
    if key in searches:
        del searches[key]
    elif key not in searches:
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)
    held = sum(x.nbytes for x in searches.values()) + search.nbytes
    while held > SEARCH_MEMO_BYTES and searches:
        held -= searches.pop(next(iter(searches))).nbytes
    searches[key] = search


def _walk_back(*, search: Search, starts: NDArray[np.intp], source: int) -> NDArray[np.intp]:
    """The predecessor walks from every start back to the source, one column each, padded with the source.

    Args:
        search: The search, every start reached.
        starts: The cells to walk back from.
        source: The search's start cell.

    Returns:
        (L, n) cells, row 0 the starts, each column ending in the source and holding it from there on.
    """
    home = search.positions(at=np.asarray([source], dtype=np.intp)).item(0)
    # The source alone has no predecessor (-1); as its own, a walk that reached it stays there.
    pred = search.pred.astype(np.intp)
    pred[home] = home
    rows = [search.positions(at=starts)]
    while (rows[-1] != home).any():
        rows.append(pred[rows[-1]])
    walks = np.vstack([np.zeros((0, starts.size), dtype=np.intp), *(r[None, :] for r in rows)])
    return np.asarray(search.cells[walks], dtype=np.intp)
