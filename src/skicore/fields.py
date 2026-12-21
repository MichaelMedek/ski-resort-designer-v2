# Copyright (c) 2026 Michael Medek
"""Run fields of automatic extension: multi-source least-cost fields on the planning grid inside the lasso.

On the reversed graph a field gives the cost to ski from a cell into the network (a new top); on the forward graph
the cost to ski from the network down to a cell (a new valley station). Predecessors are the slopelines.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from skicore.constants import PLAN_ARRAY_BYTES
from skicore.errors import ContractError
from skicore.geo import F64, Arr, LocalFrame, polygon_mask
from skicore.kinds import EXTENSION_CLASSES, RunClass
from skicore.router import cross_penalty, grade_penalty
from skicore.rules import Rules
from skicore.terrain import DemWindow, TerrainGrid, grid

# The 8 king steps: the fields need distances and slopelines, not headings.
STEPS: NDArray[np.intp] = np.asarray(
    [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], dtype=np.intp
)
# The most float64 values one vectorised planning array holds within the planning memory budget.
PLAN_VALUES: Final = PLAN_ARRAY_BYTES // np.dtype(np.float64).itemsize


@dataclass(frozen=True, eq=False)
class PlanGrid:
    """The planning grid of a lasso: terrain, the cells inside the lasso, and their indices."""

    frame: LocalFrame
    terrain: TerrainGrid
    inside: Arr  # (ny, nx) inside the lasso with known terrain
    cy: NDArray[np.intp]  # row of each active cell
    cx: NDArray[np.intp]
    index: NDArray[np.intp]  # (ny, nx) -> active cell or -1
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

        Returns:
            The heights in metres.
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

    Returns:
        Whether the lasso can be planned.
    """
    step = rules.calibration.grid_plan_m
    span: F64 = np.maximum.reduce(lasso_xy, axis=0) - np.minimum.reduce(lasso_xy, axis=0)
    cells = (np.floor(span / step) + 1.0).prod()
    return int(cells) * len(STEPS) <= PLAN_VALUES


def plan_grid(*, window: DemWindow, frame: LocalFrame, lasso_xy: F64, rules: Rules) -> PlanGrid:
    """The planning grid of a lasso with its skiing graphs, built once per lasso.

    Args:
        window: The terrain window.
        frame: The local frame of the lasso.
        lasso_xy: Lasso vertices in the frame.
        rules: The planner rules.

    Returns:
        The planning grid.

    Raises:
        ContractError: The lasso does not fit the planning memory budget; both lasso tools refuse such a lasso first.
    """
    if not lasso_fits(lasso_xy=lasso_xy, rules=rules):
        msg = "a lasso beyond the planning memory budget reached the planning grid"
        raise ContractError(msg)
    step = rules.calibration.grid_plan_m
    lo: F64 = np.minimum.reduce(lasso_xy, axis=0)
    hi: F64 = np.maximum.reduce(lasso_xy, axis=0)
    terrain = grid(window=window, frame=frame, bbox_xy=(lo.item(0), lo.item(1), hi.item(0), hi.item(1)), step=step)
    inside = _inside(terrain=terrain, lasso_xy=lasso_xy, step=step)
    cy, cx = np.nonzero(inside)
    index = np.full(terrain.shape, -1, dtype=np.intp)
    index[cy, cx] = np.arange(cy.size)
    pg = PlanGrid(frame=frame, terrain=terrain, inside=inside, cy=cy, cx=cx, index=index, ski=MappingProxyType({}))
    ski: dict[RunClass, tuple[csr_array[np.float64, tuple[int, int]], csr_array[np.float64, tuple[int, int]]]] = {}
    for cls in EXTENSION_CLASSES:  # built once per lasso: every field and every joining run searches them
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

    def trace(self, *, cell: int) -> NDArray[np.intp]:
        """The slopeline from a cell to its source.

        Args:
            cell: The active cell to start from.

        Returns:
            The cells of the slopeline in skiing order (downhill).
        """
        path = [cell]
        while self.pred.item(path[-1]) >= 0:
            path.append(int(self.pred.item(path[-1])))
        cells = np.asarray(path, dtype=np.intp)
        if self.reverse:
            return cells
        elif not self.reverse:
            return cells[::-1]
        else:
            assert_never(self.reverse)


def _king_edges(*, pg: PlanGrid) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Every king step u -> v between two active cells.

    Args:
        pg: The planning grid.

    Returns:
        The edge sources and targets.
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
    g = 100.0 * (pg.z(cells=u) - pg.z(cells=v)) / ds
    ux, uy = d[:, 0] / ds, d[:, 1] / ds
    gx = 0.5 * (t.dzdx[pg.cy[u], pg.cx[u]] + t.dzdx[pg.cy[v], pg.cx[v]])
    gy = 0.5 * (t.dzdy[pg.cy[u], pg.cx[u]] + t.dzdy[pg.cy[v], pg.cx[v]])
    steep = 100.0 * np.hypot(gx, gy)
    c = np.sqrt(np.maximum(steep**2 - (-100.0 * (gx * ux + gy * uy)) ** 2, 0.0))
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


def run_field(*, pg: PlanGrid, sources: NDArray[np.intp], run_class: RunClass, reverse: bool) -> RunField:
    """The least-cost field of one run class from the source cells.

    Args:
        pg: The planning grid with its skiing graphs.
        sources: The source cells of the network.
        run_class: The run class whose graph is searched.
        reverse: True for the cost to ski from each cell into the sources (new top); False for the cost from the
            sources down to it (new valley station).

    Returns:
        The field with its predecessors and reached sources.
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
