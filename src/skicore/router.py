# Copyright (c) 2026 Michael Medek
"""Sketch -> slope routing on the corridor state graph (cell x 16 headings) with penalty escalation for the 300 m cap.

Automatic difficulty picks the feasible class whose run follows the sketch most closely, exact ties easier.
"""

import math
from dataclasses import dataclass
from operator import itemgetter
from typing import TypeAliasType, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from skicore.classify import classify
from skicore.constants import CHAIKIN_PASSES, PERCENT, ROUTER_UNIT_WEIGHT
from skicore.earthwork import buildable, class_excess
from skicore.errors import Done, Refusal
from skicore.geo import F64, Arr, LocalFrame
from skicore.glide import CRUISE_HEAD_M, glides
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
from skicore.rules import Calibration, Rules, RunRules
from skicore.terrain import DemWindow, TerrainGrid, along_cross, elevation, grid

Ints = TypeAliasType("Ints", NDArray[np.intp])
# The index width the least-cost search takes, so it never copies a corridor's structure to narrow it per search.
Index32 = TypeAliasType("Index32", NDArray[np.int32])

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
_MOVE_DEG: F64 = np.degrees(np.arctan2(MOVES[:, 1], MOVES[:, 0]))
_HEADINGS: F64 = np.sort(_MOVE_DEG % 360.0)
_WRAPPED: F64 = np.append(_HEADINGS, _HEADINGS.item(0) + 360.0)
_GAPS: F64 = np.diff(_WRAPPED)
# A lattice heading stands for every real heading up to half a gap to its neighbours, so a lattice turn exceeds the
# real turn it represents by at most the widest gap between neighbouring headings (atan 1/2, about 26.6 degrees).
HEADING_SLACK_DEG = float(np.max(_GAPS))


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
    indptr: Index32  # the state graph's CSR structure, sorted by source state once per corridor
    dst: Index32
    move: Ints  # the move of each edge: the grade and cross-slope terms depend on the move alone
    ds: F64  # length per move
    g: F64  # along-grade per move (positive downhill)
    c: F64  # cross-slope per move
    base: F64  # per edge, the class-independent cost: length, sketch distance, backtracking and turn
    move_base: F64  # per move, its class-independent cost without a turn, the least of its edges'
    sketch_bound: float  # the standardised sketch distance at the corridor's edge, (W_c / s)^2
    n_states: int
    start: int
    end_states: Ints
    floor: float  # a lower bound on every path's cost: an edge costs at least its move's length, a path moves once
    straight: float  # the straight distance from the start cell to the end cell
    toward: F64  # per move, how much nearer to the end cell it leads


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
    """
    cal = rules.calibration
    width: float = np.clip(cal.corridor_share * length, cal.corridor_min_m, cal.corridor_max_m)
    return float(width)


def grade_penalty(*, g: F64, run: RunRules, rules: Rules) -> F64:
    """P_g: the uphill, below-target, target-to-cap and over-cap pieces; a steep climb is costly, never barred.

    Args:
        g: Along-grades in percent (positive downhill).
        run: The class's run rules.
        rules: The planner rules.
    """
    cal = rules.calibration
    t, cap = run.target, run.cap100
    flat: F64 = cal.grade_flat_w * np.maximum(0.0, cal.grade_flat - g) ** 2
    penalty: F64 = np.select(
        (g < 0, g < t, g <= cap),
        (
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


def corridor_edges(*, length: float, rules: Rules) -> int:
    """An upper bound on the state-graph edges of the corridor of a sketch of the given length.

    Every corridor cell lies within W of a sketch cell, so its square of side h lies within R = W + sqrt(2) h of the
    sketch, and n h^2 <= 2 R L + pi R^2 bounds the n cells whose allowed turns make the edges.

    Args:
        length: The sketch length, m.
        rules: The planner rules.
    """
    step = rules.calibration.grid_route_m
    reach = corridor_width(length=length, rules=rules) + math.sqrt(2.0) * step
    cells = math.floor((2.0 * reach * length + math.pi * reach**2) / step**2)
    return cells * int(np.count_nonzero(_turn_table(cal=rules.calibration)[0]))


def sketch_fits(*, sketch_xy: F64, rules: Rules) -> bool:
    """Whether the corridor of a sketch fits the route budget, decided before any of it is built.

    The budget is the corridor of the longest real run, so only a sketch longer than every real one is refused; its
    terrain covers the padded bounding box, which the budget holds as well.

    Args:
        sketch_xy: The sketch, (n, 2) local metres.
        rules: The planner rules.
    """
    step = rules.calibration.grid_route_m
    length = cumulative_length(xy=sketch_xy).item(-1)
    x0, y0, x1, y1 = _padded_bbox(xy=sketch_xy, width=corridor_width(length=length, rules=rules), step=step)
    box = (math.floor((x1 - x0) / step) + 1) * (math.floor((y1 - y0) / step) + 1)
    budget = corridor_edges(length=rules.calibration.sketch_max_m, rules=rules)  # the longest real sketch's bound
    return box <= budget and corridor_edges(length=length, rules=rules) <= budget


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
    elif cy.size != 0:
        cell_x: F64 = np.multiply(cx, step)
        cell_y: F64 = np.multiply(cy, step)
        cell_xy = np.column_stack((terrain.x0 + cell_x, terrain.y0 + cell_y))
        return _Cells(terrain=terrain, width=width, dist=dist, s_near=s_near, cy=cy, cx=cx, cell_xy=cell_xy)
    else:
        msg = "unreachable: a corridor has cells or not"
        raise ValueError(msg)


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
    # A border as wide as the longest move holds no cell, so every move of every cell is one lookup.
    rim = int(np.max(np.abs(MOVES)))
    cell_id: Ints = np.full((ny + 2 * rim, nx + 2 * rim), -1)
    cell_id[cells.cy + rim, cells.cx + rim] = np.arange(cells.cy.size)
    tgt: Ints = cell_id[(cells.cy + rim)[:, None] + MOVES[:, 1], (cells.cx + rim)[:, None] + MOVES[:, 0]]
    return tgt


def _moves(*, cells: _Cells, cal: Calibration) -> _Moves:
    """The moves between corridor cells, every king step to a corridor cell."""
    tgt = _targets(cells=cells)
    ms, mh = np.nonzero(tgt >= 0)
    md = tgt[ms, mh]
    step: F64 = np.multiply(MOVES, cal.grid_route_m)  # per heading, then per move
    vec = step[mh]
    ds: F64 = np.hypot(step[:, 0], step[:, 1])[mh]
    z = cells.terrain.z[cells.cy, cells.cx]
    g = PERCENT * (z[ms] - z[md]) / ds
    return _Moves(src=ms, dst=md, head=mh, vec=vec, ds=ds, g=g)


def _cross_slope(*, cells: _Cells, moves: _Moves) -> F64:
    """The cross-slope per move from the gradient averaged over its two cells."""
    terrain, ms, md = cells.terrain, moves.src, moves.dst
    ux, uy = moves.vec[:, 0] / moves.ds, moves.vec[:, 1] / moves.ds
    dzdx, dzdy = terrain.dzdx[cells.cy, cells.cx], terrain.dzdy[cells.cy, cells.cx]  # per cell, then per move
    gx = 0.5 * (dzdx[ms] + dzdx[md])
    gy = 0.5 * (dzdy[ms] + dzdy[md])
    _, c = along_cross(gx=gx, gy=gy, ux=ux, uy=uy)
    return c


def _move_base(*, cells: _Cells, moves: _Moves, cal: Calibration, scale: float) -> F64:
    """The class-independent cost per move: its length weighted by sketch distance and backtracking.

    A move one sketch precision off the sketch costs one metre more per metre (theory, unit weight).
    """
    ms, md = moves.src, moves.dst
    far = ((cells.dist[cells.cy, cells.cx] / scale) ** 2)[md]  # per cell, then per move
    s_near = cells.s_near[cells.cy, cells.cx]
    back = (s_near[md] < s_near[ms]).astype(np.float64)
    per_m = 1.0 + cal.router_w_sketch * far + cal.router_w_back * back
    return moves.ds * per_m


def _turn_table(*, cal: Calibration) -> tuple[Arr, F64]:
    """Per (incoming, outgoing) heading, whether the turn is allowed and its cost.

    A turn is allowed while the smallest real turn it can stand for is within the learned turn limit; its cost is the
    turn standardised by that limit with the unit weight, so a turn at the limit costs one routing step (theory).
    """
    delta: F64 = np.abs((_MOVE_DEG[None, :] - _MOVE_DEG[:, None] + 180.0) % 360.0 - 180.0)  # [h_in, h_out]
    allowed = delta - HEADING_SLACK_DEG <= cal.max_turn_deg
    turn = ROUTER_UNIT_WEIGHT * cal.grid_route_m * (delta / cal.max_turn_deg) ** 2
    return allowed, turn


def _edges(*, moves: _Moves, n: int, c_start: int, cal: Calibration) -> tuple[Ints, Ints, F64]:
    """The state-graph edges by source state: the edge count of every state, and per edge its move and turn cost.

    States are (cell, arrival heading); edges are allowed turns into a cell's moves, sorted by source state then
    heading, a CSR every class and escalation reuses. The virtual start state, the last one, leaves the start any way.
    """
    allowed, turn = _turn_table(cal=cal)
    move_of: Ints = np.full(n * N_HEAD, -1)
    move_of[moves.src * N_HEAD + moves.head] = np.arange(moves.src.size)
    has = (move_of >= 0).reshape(n, N_HEAD)
    turn_in, turn_out = np.nonzero(allowed)  # by h_in, then h_out
    into = move_of.reshape(n, N_HEAD)[:, turn_out]  # per cell and allowed turn, the move it turns into, or -1
    on = into >= 0
    # The allowed turns into moves it has, counted by a float product: exact for counts this small, and fast.
    per_state = (has.astype(np.float64) @ allowed.T.astype(np.float64)).astype(np.intp).ravel()
    first = np.flatnonzero(moves.src == c_start)
    count = np.concatenate((per_state, np.asarray([first.size], dtype=np.intp)))
    cost = np.concatenate((np.broadcast_to(turn[turn_in, turn_out], into.shape)[on], np.zeros(first.size)))
    return count, np.concatenate((into[on], first)), cost


def build_corridor(
    *, window: DemWindow, frame: LocalFrame, sketch_xy: F64, rules: Rules, generated: bool
) -> Corridor | None:
    """The corridor state graph of a sketch, built once and reused for every class.

    The sketch term is standardised by the sketch's own precision: a drawn sketch is precise to the merge
    distance, within which a line is the sketched line, a generated line only to its corridor (theory).

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        sketch_xy: The oriented sketch, (n, 2) local metres.
        rules: The planner rules.
        generated: Whether the sketch is the planner's own line rather than a drawn one.

    Returns:
        The corridor, or None when no corridor cell lies at its start or end.
    """
    cal = rules.calibration
    cells = _corridor_cells(window=window, frame=frame, sketch_xy=sketch_xy, rules=rules)
    if cells is None:
        return None
    elif isinstance(cells, _Cells):
        scale = _sketch_scale(cells=cells, generated=generated, rules=rules)
        return _corridor_of(cells=cells, frame=frame, sketch_xy=sketch_xy, cal=cal, scale=scale)
    else:
        assert_never(cells)


def _sketch_scale(*, cells: _Cells, generated: bool, rules: Rules) -> float:
    """The distance off the sketch at which the sketch term costs one metre more per metre: its precision, m."""
    if generated:
        return cells.width
    elif not generated:
        return rules.hubs.merge_m
    else:
        assert_never(generated)


def _corridor_of(
    *, cells: _Cells, frame: LocalFrame, sketch_xy: F64, cal: Calibration, scale: float
) -> Corridor | None:
    """The corridor over its cells, or None when no corridor cell lies at the sketch's start or end.

    Args:
        cells: The corridor cells.
        frame: The local metric frame.
        sketch_xy: The oriented sketch, (n, 2) local metres.
        cal: The router values.
        scale: The sketch's precision, the distance off it at which the sketch term costs one metre per metre.
    """
    c_start = _nearest_cell(cell_xy=cells.cell_xy, p=sketch_xy[0, :], step=cal.grid_route_m)
    c_end = _nearest_cell(cell_xy=cells.cell_xy, p=sketch_xy[-1, :], step=cal.grid_route_m)
    if c_start < 0 or c_end < 0:
        return None
    elif not (c_start < 0 or c_end < 0):
        moves = _moves(cells=cells, cal=cal)
        c = _cross_slope(cells=cells, moves=moves)
        move_base = _move_base(cells=cells, moves=moves, cal=cal, scale=scale)
        n = cells.cy.size
        count, e_move, turn_cost = _edges(moves=moves, n=n, c_start=c_start, cal=cal)
        n_states = n * N_HEAD + 1
        to_end: F64 = np.hypot(
            cells.cell_xy[:, 0] - cells.cell_xy[c_end, 0], cells.cell_xy[:, 1] - cells.cell_xy[c_end, 1]
        )
        return Corridor(
            frame=frame,
            sketch_xy=sketch_xy,
            cell_xy=cells.cell_xy,
            indptr=np.concatenate(((0,), np.cumsum(count))).astype(np.int32),
            dst=(moves.dst * N_HEAD + moves.head)[e_move].astype(np.int32),  # each move's arrival state, then per edge
            move=e_move,
            ds=moves.ds,
            g=moves.g,
            c=c,
            base=move_base[e_move] + turn_cost,
            move_base=move_base,
            sketch_bound=(cells.width / scale) ** 2,
            n_states=n_states,
            start=n_states - 1,
            end_states=c_end * N_HEAD + np.arange(N_HEAD),
            floor=max(to_end.item(c_start), cal.grid_route_m),
            straight=to_end.item(c_start),
            toward=to_end[moves.src] - to_end[moves.dst],
        )
    else:
        msg = "unreachable: the sketch ends have corridor cells or not"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class _Solved:
    """The cheapest path of one grade weight: its points and the state-graph edge of each of its steps."""

    xy: F64
    edges: Ints


def _path_edges(*, cor: Corridor, states: Ints) -> Ints:
    """The edge of each step of a state path: a state reaches the next by exactly one edge, in its short CSR row."""
    u, v = states[:-1], states[1:]
    lo, hi = cor.indptr[u], cor.indptr[u + 1]
    slot = lo[:, None] + np.arange(int(np.max(hi - lo)))[None, :]
    hit = (slot < hi[:, None]) & (cor.dst[np.minimum(slot, cor.dst.size - 1)] == v[:, None])
    return np.asarray(slot[np.arange(u.size), np.argmax(hit, axis=1)], dtype=np.intp)


def _settled(*, cor: Corridor, mat: csr_array[np.float64, tuple[int, int]], limit: float) -> tuple[F64, Ints]:
    """The least-cost search from the start that settles the states of cost at most `limit`, with predecessors."""
    dist, pred = dijkstra(mat, directed=True, indices=cor.start, limit=limit, return_predecessors=True)
    return np.asarray(dist, dtype=np.float64), np.asarray(pred, dtype=np.intp)


def _search(
    *, cor: Corridor, mat: csr_array[np.float64, tuple[int, int]], bound: float, rate: float, factor: float
) -> tuple[F64, Ints] | None:
    """The bounded search that reaches an end state, or None when no end state is reachable.

    A known path bounds the search by its own cost; with none the bound widens by `factor` until an end settles.

    Raises:
        ValueError: The known path is not within the bound it was costed at.
    """
    known = not math.isinf(bound)
    if known:
        dist, pred = _settled(cor=cor, mat=mat, limit=bound)
        within = bool(np.isfinite(dist[cor.end_states]).any())
        if not within:
            msg = "unreachable: a path costed at the bound lies within it"
            raise ValueError(msg)
        elif within:
            return dist, pred
        else:
            assert_never(within)
    elif not known:
        return _widening(cor=cor, mat=mat, start=rate * cor.straight, factor=factor)
    else:
        assert_never(known)


def _widening(
    *, cor: Corridor, mat: csr_array[np.float64, tuple[int, int]], start: float, factor: float
) -> tuple[F64, Ints] | None:
    """The search with no known path: its bound grows from the cost floor by `factor` until an end settles.

    The bound counts from the start's potential `start`; past the sum of all reduced edge costs it is unbounded.
    """
    total = float(np.sum(mat.data))
    limit = cor.floor
    while True:
        dist, pred = _settled(cor=cor, mat=mat, limit=limit - start)
        if np.isfinite(dist[cor.end_states]).any():
            return dist, pred
        elif math.isinf(limit):
            return None
        elif not math.isinf(limit):
            limit = _grown_limit(limit=limit * factor, past=limit * factor - start >= total)
        else:
            msg = "unreachable: the search bound is infinite or not"
            raise ValueError(msg)


def _grown_limit(*, limit: float, past: bool) -> float:
    """The grown search bound, unbounded once it is past every edge cost."""
    if past:
        return math.inf
    elif not past:
        return limit
    else:
        assert_never(past)


def _solve(*, cor: Corridor, weights: F64, known: Ints | None, rate: float, factor: float) -> _Solved | None:
    """The cheapest path for one grade weight, its cost per edge the class's fixed part plus the weighted grade part.

    A* with the consistent potential `rate` times the straight distance to the end: states settle in cost order, so a
    bound of at least the cheapest cost settles the cheapest path exactly.

    Args:
        cor: The corridor.
        weights: The reduced cost per edge at the grade weight.
        known: The edges of a known path from the start to the end, None when none is known.
        rate: The least cost per metre of any edge, the potential's slope.
        factor: The growth of the search bound while no path is known.

    Returns:
        The cheapest path, or None when the end is unreachable.
    """
    mat: csr_array[np.float64, tuple[int, int]] = csr_array(
        (weights, cor.dst, cor.indptr), shape=(cor.n_states, cor.n_states)
    )
    if known is None:
        bound = math.inf
    elif isinstance(known, np.ndarray):
        bound = _cost(weights=weights, edges=known)
    else:
        assert_never(known)
    found = _search(cor=cor, mat=mat, bound=bound, rate=rate, factor=factor)
    if found is None:
        return None
    elif isinstance(found, tuple):
        dist, pred = found
        end = cor.end_states.item(int(np.argmin(dist[cor.end_states])))
        path = [end]
        while path[-1] != cor.start:
            path.append(pred.item(path[-1]))
        states = np.asarray(path[::-1], dtype=np.intp)
        cells = states[1:] // N_HEAD
        xy = np.vstack((cor.sketch_xy[:1], cor.cell_xy[cells]))  # the virtual start state sits at the sketch start
        return _Solved(xy=xy, edges=_path_edges(cor=cor, states=states))
    else:
        assert_never(found)


def _cost(*, weights: F64, edges: Ints) -> float:
    """A path's cost at a grade weight's edge costs, summed step after step from the start as the search sums it."""
    return float(np.cumsum(weights[edges]).item(-1))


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
    known = bool(
        np.isfinite(elevation(window=window, lon=lon, lat=lat)).all()
        and np.isfinite(elevation(window=window, lon=rlon, lat=rlat)).all()
    )
    if not known:
        return None
    elif known:
        return measure(window=window, frame=frame, xy=xy, gradient_h=h)
    else:
        assert_never(known)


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
    """
    return RoutedRun(
        routed_as=run_class,
        label=classify(steep300=m.steep300, rules=rules),
        xy=m.xy,
        m=m,
        deviation=mean_deviation(line_xy=m.xy, ref_xy=sketch_xy),
    )


def _descends(*, m: LineMeasure) -> bool:
    """Whether a finished line descends overall; how much it climbs on the way only ranks a generated run."""
    return m.drop > 0


def admitted(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> bool:
    """The router's admission of a finished line as a run of a class: it descends and keeps steep300 within the cap.

    Every emitter of a run applies it to its final line, so no run is admitted by a check of an earlier line.

    Args:
        m: The finished, measured line.
        run_class: The class the line is a run of.
        rules: The planner rules.
    """
    return _descends(m=m) and m.steep300 <= rules.runs[run_class].cap300


def generated_admitted(*, m: LineMeasure, run_class: RunClass, rules: Rules, entry_head: float) -> bool:
    """The admission of a generated line: the router's, a skier never stops on it, and no long unrealistic earthwork.

    A user's sketch is held to the router's admission alone; a built slope that needs pushing or heavy earthwork carries
    a warning.

    Args:
        m: The finished, measured line.
        run_class: The class the line is a run of.
        rules: The planner rules.
        entry_head: The head a skier enters the line with, m.
    """
    return (
        admitted(m=m, run_class=run_class, rules=rules)
        and glides(m=m, entry_head=entry_head, rules=rules)
        and buildable(m=m, run_class=run_class, rules=rules)
    )


def _admits(*, m: LineMeasure, run_class: RunClass, rules: Rules, glide: bool) -> bool:
    """The admission a route is held to: a generated line's with the glide rule, a sketch's without it.

    A route does not know where its line will start, so it is held to the glide rule at the most a skier can enter
    with, the cruising head; the run on its final line is held to it again at its start node's entry head.
    """
    if glide:
        return generated_admitted(m=m, run_class=run_class, rules=rules, entry_head=CRUISE_HEAD_M)
    elif not glide:
        return admitted(m=m, run_class=run_class, rules=rules)
    else:
        assert_never(glide)


def potential_rate(*, cor: Corridor, terms: F64) -> float:
    """The A* potential's cost per metre of straight distance to the end: the least cost per metre of any move.

    No edge costs less per metre than its move's base and class terms, as turn and grade parts are never negative, and a
    move gets at most its length nearer the end, so the potential is consistent.

    Args:
        cor: The corridor.
        terms: The class's cross-slope and earthwork cost per move.
    """
    return float(np.min((cor.move_base + terms) / cor.ds))


def route_class(*, window: DemWindow, cor: Corridor, run_class: RunClass, rules: Rules, glide: bool) -> ClassRoute:
    """Route one class on a corridor, doubling the grade weight while its line is not admitted.

    The escalation weighs the grade penalty, flats and climbs included, ever more, so a line that is too steep or
    on which a skier would stop gives way to one that follows the class's grades more closely.

    Args:
        window: The loaded DEM window.
        cor: The sketch's corridor.
        run_class: The class to route.
        rules: The planner rules.
        glide: Whether the line is generated, so the glide rule admits it too.
    """
    cal = rules.calibration
    rr = rules.runs[run_class]
    w_g = 1.0
    best: float | None = None
    # Each move's terms once, then per edge: a move is the edge of every turn into it. Earthwork beyond the cut limit
    # costs the length of normally graded piste that moves as much earth, at its learned weight.
    earth = cal.router_w_earth * class_excess(
        cross_slope=cor.c, bend=np.zeros_like(cor.c), run_class=run_class, rules=rules
    )
    terms = cor.ds * (cal.router_w_cross * cross_penalty(c=cor.c, run=rr) + earth)
    graded = (cor.ds * grade_penalty(g=cor.g, run=rr, rules=rules))[cor.move]
    rate = potential_rate(cor=cor, terms=terms)
    # The potential reduces each move once; rounding may leave an edge straight towards the end a hair below zero,
    # where its exact reduced cost is zero.
    fixed = np.maximum(cor.base + (terms - rate * cor.toward)[cor.move], 0.0)
    known: Ints | None = None  # the escalation's previous path, costed at the new weight, bounds the next search
    weights = fixed + w_g * graded
    others = 1.0 + cal.router_w_cross + cal.router_w_sketch * cor.sketch_bound + cal.router_w_back
    for _ in range(escalation_doublings(others=others, cal=cal) + 1):
        solved = _solve(cor=cor, weights=weights, known=known, rate=rate, factor=cal.escalation_factor)
        if solved is None or (m := finish_line(window=window, frame=cor.frame, path_xy=solved.xy, rules=rules)) is None:
            return ClassRoute(run=None, path=None, best_steep300=best)
        elif admitted := _admits(m=m, run_class=run_class, rules=rules, glide=glide):
            run = routed_run(m=m, run_class=run_class, sketch_xy=cor.sketch_xy, rules=rules)
            return ClassRoute(run=run, path=solved.xy, best_steep300=m.steep300)
        elif not admitted:
            best = _closest(m=m, cap300=rr.cap300, best=best)
            w_g *= cal.escalation_factor
            weights = fixed + w_g * graded
            known = solved.edges
        else:
            assert_never(admitted)
    return ClassRoute(run=None, path=None, best_steep300=best)


def escalation_doublings(*, others: float, cal: Calibration) -> int:
    """The doublings until the grade weight at the cap exceeds the other terms of a corridor at their bounds.

    Args:
        others: The other terms per metre at their bounds: the length's one, the cross-slope and backtracking
            weights and the sketch term at the corridor's edge.
        cal: The router values.
    """
    return math.floor(math.log2(max(others / cal.grade_above_w, 1.0))) + 1


def _closest(*, m: LineMeasure, cap300: float, best: float | None) -> float | None:
    """The smallest steep300 so far: a descending line over the cap certifies how close the escalation came."""
    certifies = _descends(m=m) and m.steep300 > cap300
    if certifies and best is None:
        return m.steep300
    elif certifies and isinstance(best, float):
        return min(best, m.steep300)
    elif not certifies:
        return best
    else:
        msg = "unreachable: a line certifies the cap or not"
        raise ValueError(msg)


def class_path(
    *, window: DemWindow, frame: LocalFrame, sketch_xy: F64, run_class: RunClass, rules: Rules
) -> F64 | None:
    """The router's path for one class along a generated run's sketch, held to the glide rule too.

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
    if (
        not sketch_fits(sketch_xy=sketch_xy, rules=rules)
        or (cor := build_corridor(window=window, frame=frame, sketch_xy=sketch_xy, rules=rules, generated=True)) is None
    ):
        return None
    elif isinstance(cor, Corridor):
        return route_class(window=window, cor=cor, run_class=run_class, rules=rules, glide=True).path
    else:
        assert_never(cor)


def orient_sketch(*, window: DemWindow, frame: LocalFrame, sketch_xy: F64) -> F64:
    """A sketch drawn bottom-up is turned around; this is normalisation, never a refusal.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        sketch_xy: The sketch, (n, 2) local metres.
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
) -> Done[RoutedRun] | Refusal:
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
    elif (cor := build_corridor(window=window, frame=frame, sketch_xy=sketch_xy, rules=rules, generated=False)) is None:
        return Refusal(reason=RefusalReason.NO_FEASIBLE_CLASS, detail={})
    elif isinstance(cor, Corridor):
        return _route_classes(window=window, cor=cor, rules=rules, classes=classes)
    else:
        assert_never(cor)


def _route_classes(
    *, window: DemWindow, cor: Corridor, rules: Rules, classes: tuple[RunClass, ...]
) -> Done[RoutedRun] | Refusal:
    """The feasible class whose run lies closest to the sketch, or the refusal naming the closest certificate."""
    routes = [(cls, route_class(window=window, cor=cor, run_class=cls, rules=rules, glide=False)) for cls in classes]
    feasible = [res.run for _, res in routes if isinstance(res.run, RoutedRun)]
    # The refusal names the class whose escalated search came closest to its cap, the first of equal ones.
    certs = [(res.best_steep300, cls) for cls, res in routes if res.run is None and res.best_steep300 is not None]
    if not feasible:
        return Refusal(reason=RefusalReason.NO_FEASIBLE_CLASS, detail=_certificate(certs=certs, rules=rules))
    elif feasible:
        return Done(value=min(feasible, key=lambda r: (r.deviation, RUN_CLASS_ORDER.index(r.routed_as))))
    else:
        msg = "unreachable: a class is feasible or none is"
        raise ValueError(msg)


def _certificate(*, certs: list[tuple[float, RunClass]], rules: Rules) -> dict[str, float | str]:
    """The closest a class's escalated search came to its cap, and that cap; empty where no search came near."""
    closest = min(certs, key=itemgetter(0), default=None)
    if closest is None:
        return {}
    elif isinstance(closest, tuple):
        best, cls = closest
        return {"best": round(best, 1), "cap": round(rules.runs[cls].cap300, 1), "class": cls.value}
    else:
        assert_never(closest)
