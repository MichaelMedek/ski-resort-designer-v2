# Copyright (c) 2026 Michael Medek
"""Sketch -> slope routing on the corridor state graph (cell x 16 headings) with penalty escalation for the 300 m cap.

Automatic difficulty picks the feasible class whose run follows the sketch most closely, exact ties easier.
"""

import math
from dataclasses import dataclass
from typing import TypeAliasType, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from skicore.classify import classify
from skicore.constants import CHAIKIN_PASSES, PLAN_ARRAY_BYTES
from skicore.errors import Refusal
from skicore.geo import F64, Arr, LocalFrame
from skicore.kinds import RUN_CLASS_ORDER, RefusalReason, RunClass
from skicore.polyline import (
    LineMeasure,
    chaikin,
    cumulative_length,
    mean_deviation,
    measure,
    points_to_polyline,
    resample,
)
from skicore.rules import Calibration, Rules, RunRules, count
from skicore.terrain import DemWindow, TerrainGrid, elevation, grid

Ints = TypeAliasType("Ints", NDArray[np.intp])

# King and knight steps give the 16 headings.
MOVES: Ints = np.asarray(
    (
        (1, 0),
        (2, 1),
        (1, 1),
        (1, 2),
        (0, 1),
        (-1, 2),
        (-1, 1),
        (-2, 1),
        (-1, 0),
        (-2, -1),
        (-1, -1),
        (-1, -2),
        (0, -1),
        (1, -2),
        (1, -1),
        (2, -1),
    ),
    dtype=np.intp,
)  # (dx, dy) in cells, ordered by angle
N_HEAD = len(MOVES)
HEADING_SPACING_DEG = 360.0 / N_HEAD  # the mean spacing of the 16 move directions
_MOVE_DEG: F64 = np.degrees(np.arctan2(MOVES[:, 1], MOVES[:, 0]))
_HEADINGS: F64 = np.sort(_MOVE_DEG % 360.0)
_WRAPPED: F64 = np.append(_HEADINGS, _HEADINGS.item(0) + 360.0)
_GAPS: F64 = np.diff(_WRAPPED)
# A lattice heading stands for every real heading up to half a gap to its neighbours, so a lattice turn exceeds the
# real turn it represents by at most the widest gap between neighbouring headings (atan 1/2, about 26.6 degrees).
HEADING_SLACK_DEG = float(np.max(_GAPS))
# The most float64 values one vectorised corridor array holds within the planning memory budget.
_ROUTE_VALUES = PLAN_ARRAY_BYTES // np.dtype(np.float64).itemsize


@dataclass(frozen=True, eq=False)
class RoutedRun:
    """A routed and finished run: the class it was routed as, its label from steep300 and its sketch deviation."""

    routed_as: RunClass
    label: RunClass
    xy: F64
    m: LineMeasure
    deviation: float


@dataclass(frozen=True, eq=False)
class Corridor:
    """The state graph of one sketch: structure and the class-independent part of every edge cost."""

    frame: LocalFrame
    sketch_xy: F64
    cell_xy: F64  # (cells, 2)
    indptr: Ints  # the state graph's CSR structure, sorted by source state once per corridor
    dst: Ints
    ds: F64  # move length per edge
    g: F64  # along-grade per edge (positive downhill)
    c: F64  # cross-slope per edge
    base: F64  # the class-independent cost: length, sketch distance, backtracking and turn
    n_states: int
    start: int
    end_states: Ints


@dataclass(frozen=True, eq=False)
class _Cells:
    """The corridor cells of a sketch on its routing grid, with the per-grid-cell sketch distance and arc length."""

    terrain: TerrainGrid
    width: float
    dist: F64  # distance to the nearest sketch cell per grid cell, m
    s_near: F64  # arc length of the nearest sketch point per grid cell, m
    cy: Ints
    cx: Ints
    cell_xy: F64


@dataclass(frozen=True, eq=False)
class _Moves:
    """Moves between corridor cells, cell-major: move k leaves cell src[k] along heading head[k] into cell dst[k]."""

    src: Ints
    dst: Ints
    head: Ints
    vec: F64
    ds: F64
    g: F64


def corridor_width(*, length: float, rules: Rules) -> float:
    """The corridor half-width around a sketch: a share of its length, clipped to the calibrated range.

    Args:
        length: The sketch length in metres.
        rules: The planner rules.

    Returns:
        The corridor width in metres.
    """
    cal = rules.calibration
    width: float = np.clip(cal.corridor_share * length, cal.corridor_min_m, cal.corridor_max_m)
    return float(width)


def grade_penalty(*, g: F64, run: RunRules, rules: Rules) -> F64:
    """P_g: infinite below the uphill limit, then the uphill, below-target, target-to-cap and over-cap pieces.

    Args:
        g: Along-grades in percent (positive downhill).
        run: The class's run rules.
        rules: The planner rules.

    Returns:
        The grade penalty per grade.
    """
    cal = rules.calibration
    t, cap = run.target, run.cap100
    excess: F64 = np.maximum(0.0, (cal.grade_flat - g) / 2.0)
    flat = excess**2
    penalty: F64 = np.select(
        (g < cal.grade_uphill_limit, g < 0, g < t, g <= cap),
        (
            np.full_like(g, np.inf),
            cal.grade_uphill_base - cal.grade_uphill_slope * g,
            cal.grade_below_w * ((t - g) / t) ** 2 + flat,
            cal.grade_above_w * ((g - t) / (cap - t)) ** 2 + flat,
        ),
        default=cal.grade_above_w + cal.grade_over_w * (g - cap) ** 2,
    )
    return np.asarray(penalty)


def cross_penalty(*, c: F64, run: RunRules) -> F64:
    """P_c: zero up to the class's comfortable cross-slope, then quadratic towards its maximum.

    Args:
        c: Cross-slopes in percent.
        run: The class's run rules.

    Returns:
        The cross-slope penalty per cross-slope.
    """
    excess: F64 = np.maximum(0.0, (c - run.cross_ok) / (run.cross_max - run.cross_ok))
    return np.asarray(excess**2)


def _rasterise(*, shape: tuple[int, int], x0: float, y0: float, step: float, xy: F64) -> Arr:
    """The grid cells a polyline passes through, sampled at half the grid step."""
    dense = resample(xy=xy, step=step / 2)
    j = np.round((dense[:, 0] - x0) / step).astype(np.intp)
    i = np.round((dense[:, 1] - y0) / step).astype(np.intp)
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    mask = np.zeros(shape, dtype=bool)
    mask[i[ok], j[ok]] = True
    return mask


def _padded_bbox(*, xy: F64, width: float, step: float) -> tuple[float, float, float, float]:
    """The bounding box of the points grown by the corridor width and two grid steps."""
    mins: F64 = np.minimum.reduce(xy, axis=0)
    maxs: F64 = np.maximum.reduce(xy, axis=0)
    lo = mins - width - 2 * step
    hi = maxs + width + 2 * step
    return (lo.item(0), lo.item(1), hi.item(0), hi.item(1))


def _sketch_fields(*, terrain: TerrainGrid, sketch_xy: F64, step: float) -> tuple[F64, F64]:
    """Per grid cell, the distance to the nearest sketch cell and the arc length of the nearest sketch point."""
    ny, nx = terrain.shape
    sk = _rasterise(shape=(ny, nx), x0=terrain.x0, y0=terrain.y0, step=step, xy=sketch_xy)
    dist, idx = distance_transform_edt(~sk, return_indices=True)
    dist *= step
    # Arc length of the nearest sketch point per cell, for the backtracking indicator.
    flat = (idx[0, :, :] * nx + idx[1, :, :]).ravel()
    cells, inverse = np.unique(flat, return_inverse=True)  # only the sketch's own cells need projecting
    near_x: F64 = np.multiply(cells % nx, step)
    near_y: F64 = np.multiply(cells // nx, step)
    near_xy = np.column_stack((terrain.x0 + near_x, terrain.y0 + near_y))
    s_cells = points_to_polyline(points_xy=near_xy, line_xy=sketch_xy)[1]
    return dist, s_cells[inverse].reshape(ny, nx)


def sketch_fits(*, sketch_xy: F64, rules: Rules) -> bool:
    """Whether the corridor of a sketch fits the planning memory budget, decided before any of it is built.

    Its terrain covers the padded bounding box. Every corridor cell lies within W of a sketch cell, so its square of
    side h lies within R = W + sqrt(2) h of the sketch, and n h^2 <= 2 R L + pi R^2 bounds the n cells whose allowed
    turns make the state-graph edges.

    Args:
        sketch_xy: The sketch, (n, 2) local metres.
        rules: The planner rules.

    Returns:
        Whether the sketch can be routed.
    """
    step = rules.calibration.grid_route_m
    length = cumulative_length(xy=sketch_xy).item(-1)
    width = corridor_width(length=length, rules=rules)
    x0, y0, x1, y1 = _padded_bbox(xy=sketch_xy, width=width, step=step)
    box = (math.floor((x1 - x0) / step) + 1) * (math.floor((y1 - y0) / step) + 1)
    reach = width + math.sqrt(2.0) * step
    cells = math.floor((2.0 * reach * length + math.pi * reach**2) / step**2)
    turns = int(np.count_nonzero(_turn_table(cal=rules.calibration)[0]))
    return box <= _ROUTE_VALUES and cells * turns <= _ROUTE_VALUES


def _corridor_cells(*, window: DemWindow, frame: LocalFrame, sketch_xy: F64, rules: Rules) -> _Cells | None:
    """The corridor cells around a sketch, or None when no cell with finite terrain lies within the corridor."""
    step = rules.calibration.grid_route_m
    width = corridor_width(length=cumulative_length(xy=sketch_xy).item(-1), rules=rules)
    terrain = grid(window=window, frame=frame, bbox_xy=_padded_bbox(xy=sketch_xy, width=width, step=step), step=step)
    dist, s_near = _sketch_fields(terrain=terrain, sketch_xy=sketch_xy, step=step)
    finite = np.isfinite(terrain.z) & np.isfinite(terrain.dzdx) & np.isfinite(terrain.dzdy)
    inside = (dist <= width) & finite
    cy, cx = np.nonzero(inside)
    if cy.size == 0:
        return None
    cell_x: F64 = np.multiply(cx, step)
    cell_y: F64 = np.multiply(cy, step)
    cell_xy = np.column_stack((terrain.x0 + cell_x, terrain.y0 + cell_y))
    return _Cells(terrain=terrain, width=width, dist=dist, s_near=s_near, cy=cy, cx=cx, cell_xy=cell_xy)


def _nearest_cell(*, cell_xy: F64, p: F64, step: float) -> int:
    """The corridor cell nearest to p, or -1 when it lies farther than two grid steps."""
    d: F64 = np.hypot(cell_xy[:, 0] - p.item(0), cell_xy[:, 1] - p.item(1))
    k = int(np.argmin(d))
    near = d.item(k) <= 2 * step
    if near:
        return k
    elif not near:
        return -1
    else:
        assert_never(near)


def _targets(*, cells: _Cells) -> Ints:
    """Per corridor cell and heading, the corridor cell the move reaches, or -1 when it leaves the corridor."""
    ny, nx = cells.terrain.shape
    cell_id = np.full((ny, nx), -1, dtype=np.int64)
    cell_id[cells.cy, cells.cx] = np.arange(cells.cy.size)
    tgt: Ints = np.full((cells.cy.size, N_HEAD), -1)
    for h in range(N_HEAD):
        ty, tx = cells.cy + MOVES.item(h, 1), cells.cx + MOVES.item(h, 0)
        ok = (ty >= 0) & (ty < ny) & (tx >= 0) & (tx < nx)
        tgt[ok, h] = cell_id[ty[ok], tx[ok]]
    return tgt


def _moves(*, cells: _Cells, cal: Calibration) -> _Moves:
    """The moves between corridor cells; steeper uphill steps are infinite for every class, so never an edge."""
    tgt = _targets(cells=cells)
    ms, mh = np.nonzero(tgt >= 0)
    md = tgt[ms, mh]
    vec: F64 = np.multiply(MOVES[mh], cal.grid_route_m)
    ds: F64 = np.hypot(vec[:, 0], vec[:, 1])
    z = cells.terrain.z[cells.cy, cells.cx]
    g = 100.0 * (z[ms] - z[md]) / ds
    keep = g >= cal.grade_uphill_limit
    return _Moves(src=ms[keep], dst=md[keep], head=mh[keep], vec=vec[keep], ds=ds[keep], g=g[keep])


def _cross_slope(*, cells: _Cells, moves: _Moves) -> F64:
    """The cross-slope per move from the gradient averaged over its two cells."""
    terrain, cy, cx, ms, md = cells.terrain, cells.cy, cells.cx, moves.src, moves.dst
    ux, uy = moves.vec[:, 0] / moves.ds, moves.vec[:, 1] / moves.ds
    gx = 0.5 * (terrain.dzdx[cy[ms], cx[ms]] + terrain.dzdx[cy[md], cx[md]])
    gy = 0.5 * (terrain.dzdy[cy[ms], cx[ms]] + terrain.dzdy[cy[md], cx[md]])
    norm: F64 = np.hypot(gx, gy)
    steep = 100.0 * norm
    g_mid = -100.0 * (gx * ux + gy * uy)
    c: F64 = np.sqrt(np.maximum(steep**2 - g_mid**2, 0.0))
    return c


def _move_base(*, cells: _Cells, moves: _Moves, cal: Calibration) -> F64:
    """The class-independent cost per move: its length weighted by sketch distance and backtracking."""
    cy, cx, ms, md = cells.cy, cells.cx, moves.src, moves.dst
    d = cells.dist[cy[md], cx[md]]
    back = (cells.s_near[cy[md], cx[md]] < cells.s_near[cy[ms], cx[ms]]).astype(np.float64)
    per_m = 1.0 + cal.router_w_sketch * (d / cells.width) ** 2 + cal.router_w_back * back
    return moves.ds * per_m


def _turn_table(*, cal: Calibration) -> tuple[Arr, F64]:
    """Per (incoming, outgoing) heading, whether the turn is allowed and its cost.

    A turn is allowed while the smallest real turn it can stand for is within the learned turn limit.
    """
    delta: F64 = np.abs((_MOVE_DEG[None, :] - _MOVE_DEG[:, None] + 180.0) % 360.0 - 180.0)  # [h_in, h_out]
    allowed = delta - HEADING_SLACK_DEG <= cal.max_turn_deg
    turn = cal.router_w_turn * cal.grid_route_m * (delta / HEADING_SPACING_DEG) ** 2
    return allowed, turn


def _turn_pairs(*, moves: _Moves, n: int, allowed: Arr) -> tuple[Ints, Ints, Ints, Ints]:
    """The allowed transitions, cell-major so the source states come out sorted: (cell, h_in, h_out, move)."""
    move_of: Ints = np.full((n, N_HEAD), -1)
    move_of[moves.src, moves.head] = np.arange(moves.src.size)
    pair_in, pair_out = np.nonzero(allowed)  # the allowed turns, ordered by incoming heading
    e_cell, e_pair = np.nonzero(move_of[:, pair_out] >= 0)
    e_in, e_out = pair_in[e_pair], pair_out[e_pair]
    return e_cell, e_in, e_out, move_of[e_cell, e_out]


def _edges(*, moves: _Moves, n: int, c_start: int, cal: Calibration) -> tuple[Ints, Ints, F64]:
    """The state-graph edges: (source state, move, turn cost) per edge, sorted by source state.

    States are (cell, heading of arrival); turn admissibility and cost depend on the two headings only, so the edges
    come out sorted by source state, a CSR every class and escalation reuses. The virtual start state, the last one,
    leaves the start cell any way.
    """
    allowed, turn = _turn_table(cal=cal)
    e_cell, e_in, e_out, e_move = _turn_pairs(moves=moves, n=n, allowed=allowed)
    first = np.flatnonzero(moves.src == c_start)
    start = n * N_HEAD
    src = np.concatenate((e_cell * N_HEAD + e_in, np.full(first.size, start)))
    cost = np.concatenate((turn[e_in, e_out], np.zeros(first.size)))
    return src, np.concatenate((e_move, first)), cost


def build_corridor(*, window: DemWindow, frame: LocalFrame, sketch_xy: F64, rules: Rules) -> Corridor | None:
    """The corridor state graph of a sketch, built once and reused for every class.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        sketch_xy: The oriented sketch, (n, 2) local metres.
        rules: The planner rules.

    Returns:
        The corridor, or None when no corridor cell lies at its start or end.
    """
    cal = rules.calibration
    cells = _corridor_cells(window=window, frame=frame, sketch_xy=sketch_xy, rules=rules)
    if cells is None:
        return None
    c_start = _nearest_cell(cell_xy=cells.cell_xy, p=sketch_xy[0, :], step=cal.grid_route_m)
    c_end = _nearest_cell(cell_xy=cells.cell_xy, p=sketch_xy[-1, :], step=cal.grid_route_m)
    if c_start < 0 or c_end < 0:
        return None
    moves = _moves(cells=cells, cal=cal)
    c = _cross_slope(cells=cells, moves=moves)
    move_base = _move_base(cells=cells, moves=moves, cal=cal)
    n = cells.cy.size
    src, e_move, turn_cost = _edges(moves=moves, n=n, c_start=c_start, cal=cal)
    n_states = n * N_HEAD + 1
    return Corridor(
        frame=frame,
        sketch_xy=sketch_xy,
        cell_xy=cells.cell_xy,
        indptr=np.concatenate(((0,), np.cumsum(np.bincount(src, minlength=n_states)))),
        dst=moves.dst[e_move] * N_HEAD + moves.head[e_move],
        ds=moves.ds[e_move],
        g=moves.g[e_move],
        c=c[e_move],
        base=move_base[e_move] + turn_cost,
        n_states=n_states,
        start=n_states - 1,
        end_states=c_end * N_HEAD + np.arange(N_HEAD),
    )


def _solve(*, cor: Corridor, fixed: F64, graded: F64, w_g: float) -> F64 | None:
    """The cheapest path for one grade weight; `fixed` and `graded` are the class's per-edge cost parts."""
    mat: csr_array[np.float64, tuple[int, int]] = csr_array(
        (fixed + w_g * graded, cor.dst, cor.indptr), shape=(cor.n_states, cor.n_states)
    )
    dist, pred = dijkstra(mat, directed=True, indices=cor.start, return_predecessors=True)
    k = int(np.argmin(dist[cor.end_states]))
    end = cor.end_states.item(k)
    if not np.isfinite(dist.item(end)):
        return None
    path = [end]
    while path[-1] != cor.start:
        path.append(pred.item(path[-1]))
    cells = [s // N_HEAD for s in path[:-1][::-1]]
    return np.vstack((cor.sketch_xy[:1], cor.cell_xy[cells]))  # the virtual start state sits at the sketch start


def finish_line(*, window: DemWindow, frame: LocalFrame, path_xy: F64, rules: Rules) -> LineMeasure | None:
    """Chaikin x3, resample at the routing step, drape and measure.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        path_xy: The router's path, (n, 2) local metres.
        rules: The planner rules.

    Returns:
        The measured line, or None where the smoothed line or its gradient stencil touches no-data, which no run can
        cross.
    """
    cal = rules.calibration
    xy = resample(xy=chaikin(xy=path_xy, passes=CHAIKIN_PASSES), step=cal.grid_route_m)
    lon, lat = frame.to_lonlat(x=xy[:, 0], y=xy[:, 1])
    h = cal.learn_gradient_m
    ring_x = np.concatenate((xy[:, 0] + h, xy[:, 0] - h, xy[:, 0], xy[:, 0]))
    ring_y = np.concatenate((xy[:, 1], xy[:, 1], xy[:, 1] + h, xy[:, 1] - h))
    rlon, rlat = frame.to_lonlat(x=ring_x, y=ring_y)
    if not (
        np.isfinite(elevation(window=window, lon=lon, lat=lat)).all()
        and np.isfinite(elevation(window=window, lon=rlon, lat=rlat)).all()
    ):
        return None
    return measure(window=window, frame=frame, xy=xy, gradient_h=h)


@dataclass(frozen=True, eq=False)
class ClassRoute:
    """The outcome of routing one class: its run if feasible, and the refusal certificate otherwise."""

    run: RoutedRun | None
    path: F64 | None  # the router's path the run was finished from
    best_steep300: float | None  # the smallest steep300 reached over the escalations (the refusal certificate)


def routed_run(*, m: LineMeasure, run_class: RunClass, sketch_xy: F64, rules: Rules) -> RoutedRun:
    """The run a finished line stands for, routed as `run_class` along the sketch.

    Args:
        m: The finished, measured line.
        run_class: The class the line was routed as.
        sketch_xy: The sketch, (n, 2) local metres.
        rules: The planner rules.

    Returns:
        The routed run with its label and sketch deviation.
    """
    return RoutedRun(
        routed_as=run_class,
        label=classify(steep300=m.steep300, rules=rules),
        xy=m.xy,
        m=m,
        deviation=mean_deviation(line_xy=m.xy, ref_xy=sketch_xy),
    )


def _descends(*, m: LineMeasure, rules: Rules) -> bool:
    """Whether a finished line descends overall and climbs no more than the uphill limit on the way."""
    return m.uphill <= rules.calibration.uphill_max_m and m.drop > 0


def admitted(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> bool:
    """The router's admission of a finished line as a run of a class: it descends and keeps steep300 within the cap.

    Every emitter of a run applies it to its final line, so no run is admitted by a check of an earlier line.

    Args:
        m: The finished, measured line.
        run_class: The class the line is a run of.
        rules: The planner rules.

    Returns:
        Whether the line is a run of the class.
    """
    return _descends(m=m, rules=rules) and m.steep300 <= rules.runs[run_class].cap300


def route_class(*, window: DemWindow, cor: Corridor, run_class: RunClass, rules: Rules) -> ClassRoute:
    """Route one class on a corridor, doubling the grade weight while steep300 exceeds the class cap.

    Args:
        window: The loaded DEM window.
        cor: The sketch's corridor.
        run_class: The class to route.
        rules: The planner rules.

    Returns:
        The class's route outcome.
    """
    cal = rules.calibration
    rr = rules.runs[run_class]
    w_g = 1.0
    best: float | None = None
    fixed = cor.base + cor.ds * cal.router_w_cross * cross_penalty(c=cor.c, run=rr)
    graded = cor.ds * grade_penalty(g=cor.g, run=rr, rules=rules)
    for _ in range(count(value=cal.escalation_count) + 1):
        path = _solve(cor=cor, fixed=fixed, graded=graded, w_g=w_g)
        if path is None:
            return ClassRoute(run=None, path=None, best_steep300=best)
        m = finish_line(window=window, frame=cor.frame, path_xy=path, rules=rules)
        if m is None:
            return ClassRoute(run=None, path=None, best_steep300=best)
        if admitted(m=m, run_class=run_class, rules=rules):
            run = routed_run(m=m, run_class=run_class, sketch_xy=cor.sketch_xy, rules=rules)
            return ClassRoute(run=run, path=path, best_steep300=m.steep300)
        if _descends(m=m, rules=rules):  # a descending line over the cap certifies how close the class came
            if best is None:
                best = m.steep300
            elif isinstance(best, float):
                best = min(best, m.steep300)
            else:
                assert_never(best)
        w_g *= cal.escalation_factor
    return ClassRoute(run=None, path=None, best_steep300=best)


def class_path(
    *, window: DemWindow, frame: LocalFrame, sketch_xy: F64, run_class: RunClass, rules: Rules
) -> F64 | None:
    """The router's path for one class along a sketch.

    A pure function of its inputs, so it runs anywhere the same terrain window is loaded and the line finished from
    it is the same.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        sketch_xy: The oriented sketch, (n, 2) local metres.
        run_class: The class to route.
        rules: The planner rules.

    Returns:
        The path, or None when the class has no route or the sketch does not fit the planning memory budget.
    """
    if not sketch_fits(sketch_xy=sketch_xy, rules=rules):
        return None
    cor = build_corridor(window=window, frame=frame, sketch_xy=sketch_xy, rules=rules)
    if cor is None:
        return None
    return route_class(window=window, cor=cor, run_class=run_class, rules=rules).path


def orient_sketch(*, window: DemWindow, frame: LocalFrame, sketch_xy: F64) -> F64:
    """A sketch drawn bottom-up is turned around; this is normalisation, never a refusal.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        sketch_xy: The sketch, (n, 2) local metres.

    Returns:
        The sketch running from its higher to its lower end.
    """
    lon, lat = frame.to_lonlat(x=sketch_xy[[0, -1], 0], y=sketch_xy[[0, -1], 1])
    z = elevation(window=window, lon=lon, lat=lat)
    drawn_up = z.item(0) < z.item(1)
    if drawn_up:
        return sketch_xy[::-1].copy()
    elif not drawn_up:
        return sketch_xy
    else:
        assert_never(drawn_up)


def route_auto(
    *, window: DemWindow, frame: LocalFrame, sketch_xy: F64, rules: Rules, classes: tuple[RunClass, ...]
) -> RoutedRun | Refusal:
    """Automatic difficulty over `classes`: the feasible class whose run lies closest to the sketch.

    Exact ties go to the easier class; with no feasible class, the refusal reports the smallest steep300 the
    escalated searches found.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        sketch_xy: The oriented sketch, (n, 2) local metres.
        rules: The planner rules.
        classes: The candidate classes.

    Returns:
        The chosen run, or the refusal with its certificate, or of a sketch beyond the planning memory budget.
    """
    if not sketch_fits(sketch_xy=sketch_xy, rules=rules):
        return Refusal(reason=RefusalReason.SKETCH_TOO_LARGE, detail={})
    cor = build_corridor(window=window, frame=frame, sketch_xy=sketch_xy, rules=rules)
    if cor is None:
        return Refusal(reason=RefusalReason.NO_FEASIBLE_CLASS, detail={})
    feasible: list[RoutedRun] = []
    certificate: dict[str, float | str] = {}
    best_cert: float | None = None
    for cls in classes:
        res = route_class(window=window, cor=cor, run_class=cls, rules=rules)
        if res.run is not None:
            feasible.append(res.run)
        elif res.best_steep300 is not None and (best_cert is None or res.best_steep300 < best_cert):
            best_cert = res.best_steep300
            certificate = {
                "best": round(res.best_steep300, 1),
                "cap": round(rules.runs[cls].cap300, 1),
                "class": cls.value,
            }
    if not feasible:
        return Refusal(reason=RefusalReason.NO_FEASIBLE_CLASS, detail=certificate)
    return min(feasible, key=lambda r: (r.deviation, RUN_CLASS_ORDER.index(r.routed_as)))
