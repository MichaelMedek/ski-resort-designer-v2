# Copyright (c) 2026 Michael Medek
"""Earthwork: the excavation beyond the cut limit (the original app's belt model), and the graded surface drawn.

A level piste whose centreline stays on the terrain cuts its inner edge and fills its outer edge by c W / 200; where the
terrain allows less than the class's narrowest piste, building that piste cuts deeper than the limit. Drawn, the belt's
cut and fill banks run out at the norm bank slope until they meet the terrain, or stand vertical at the belt's edge
where the terrain beyond it is at least as steep, each bank as a whole along its edge, as the ski simulator draws every
piste and station platform; the drawing judges nothing.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
from numpy.typing import NDArray

from skicore.constants import (
    BANK_BATCH_STEPS,
    BANK_SLOPE,
    PERCENT,
    STEEP_SHORT_M,
    TOE_PRECISION_M,
    WIDTH_BAND,
    WidthBand,
)
from skicore.geo import F64, TINY, LocalFrame, frame_for
from skicore.kinds import RunClass
from skicore.polyline import LineMeasure, drape
from skicore.rules import Rules
from skicore.terrain import DemWindow
from skicore.width import HALVES, cut_limit, slope_width


def _wedge(*, width: F64 | float, depth: F64 | float) -> F64:
    """The cross-section of the cut wedge of one half: a triangle of half the width and the edge depth, m^2."""
    return np.asarray(np.multiply(width, depth) / (2.0 * HALVES))


def edge_cut(*, cross_slope: F64, bend: F64, band: WidthBand, c_ok: float) -> F64:
    """H per point: the deeper of the two edges of the level piste at its width W, against the terrain, m.

    The terrain across the line is z + c x / 100 + k x^2 / 2, so the deeper edge at x = +-W/2 lies |c| W / 200 +
    |k| W^2 / 8 from the level belt: a sidehill's cut, a crest's fill or a gully's cut.

    Args:
        cross_slope: Cross-slope per point, %.
        bend: The terrain's curvature across the line per point, 1/m.
        band: The class's width band.
        c_ok: The class's learned median cross-slope, %.
    """
    c = np.abs(np.asarray(cross_slope, dtype=np.float64))
    width = slope_width(cross_slope=c, band=band, c_ok=c_ok)
    return np.asarray(c * width / (HALVES * PERCENT) + np.abs(bend) * width**2 / (4.0 * HALVES))


def excess_ratio(*, cross_slope: F64, bend: F64, band: WidthBand, c_ok: float) -> F64:
    """E = V / V_ok per point: the excavation beyond the cut limit in metres of normally graded piste per metre.

    The piste is built at its width, never narrower than the class minimum; V is the part of its cut wedge deeper than
    the limit, W (H - H_th)^2 / (4 H), and V_ok the cut wedge of a full-width piste at the limit, H_th W_max / 4.

    Args:
        cross_slope: Cross-slope per point, %.
        bend: The terrain's curvature across the line per point, 1/m.
        band: The class's width band.
        c_ok: The class's learned median cross-slope, %.

    Returns:
        e per point, zero wherever the edge cut keeps within the limit.
    """
    c = np.abs(np.asarray(cross_slope, dtype=np.float64))
    width = slope_width(cross_slope=c, band=band, c_ok=c_ok)
    h_th = cut_limit(band=band, c_ok=c_ok)
    depth = edge_cut(cross_slope=c, bend=bend, band=band, c_ok=c_ok)
    beyond = np.maximum(depth - h_th, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):  # level ground cuts nothing
        deep = np.where(depth > 0, beyond**2 / depth, 0.0)
    return np.asarray(_wedge(width=width, depth=deep) / _wedge(width=band.w_max, depth=h_th))


def class_excess(*, cross_slope: F64, bend: F64, run_class: RunClass, rules: Rules) -> F64:
    """E per point for a run of a class, by its width band and learned median cross-slope."""
    return excess_ratio(
        cross_slope=cross_slope, bend=bend, band=WIDTH_BAND[run_class], c_ok=rules.runs[run_class].cross_ok
    )


def _segments(*, m: LineMeasure, per_point: F64) -> F64:
    """A per-point quantity integrated over each segment by the trapezoid rule."""
    return np.asarray(0.5 * (per_point[1:] + per_point[:-1]) * np.diff(m.s))


def equivalent_length(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> float:
    """L_e = the integral of e: the run's earthwork beyond the cut limit as a length of normally graded piste, m."""
    return float(
        np.sum(
            _segments(m=m, per_point=class_excess(cross_slope=m.cross, bend=m.bend, run_class=run_class, rules=rules))
        )
    )


def graded_share(*, runs: Sequence[tuple[LineMeasure, RunClass]], rules: Rules) -> float:
    """L / (L + L_e): the share of the runs' building effort that is normal grading, 1 where none is beyond the limit.

    Args:
        runs: Each run's measured line and class.
        rules: The planner rules.

    Returns:
        The share, in (0, 1].
    """
    length = sum(m.length for m, _ in runs)
    extra = sum(equivalent_length(m=m, run_class=k, rules=rules) for m, k in runs)
    return length / (length + extra)


# Unrealistic earthwork: the excavation beyond the cut limit exceeds the whole cut of a metre of normal piste (e > 1).
WHOLE_GRADING = 1.0


def _unrealistic(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> NDArray[np.bool_]:
    """Per point, whether its excavation beyond the cut limit exceeds a whole normal grading: the earthwork doubles."""
    return np.asarray(class_excess(cross_slope=m.cross, bend=m.bend, run_class=run_class, rules=rules) > WHOLE_GRADING)


def needs_unrealistic(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> bool:
    """Whether any point of the line needs unrealistic earthwork, the heavy-earthwork warning's condition."""
    return bool(np.any(_unrealistic(m=m, run_class=run_class, rules=rules)))


@dataclass(frozen=True)
class SideCut:
    """What the heavy-earthwork warning names: the deepest vertical side cut where it is needed, and over how long."""

    height: float  # the largest edge cut H at a point that needs unrealistic earthwork, m
    length: float  # the length of the segments that touch such a point, m


def side_cut(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> SideCut:
    """The side cut of a line that needs unrealistic earthwork somewhere, at the piste width the class builds.

    Args:
        m: The measured line, with at least one point that needs unrealistic earthwork.
        run_class: The class the line is a run of.
        rules: The planner rules.
    """
    bad = _unrealistic(m=m, run_class=run_class, rules=rules)
    h = edge_cut(cross_slope=m.cross, bend=m.bend, band=WIDTH_BAND[run_class], c_ok=rules.runs[run_class].cross_ok)
    touched = bad[1:] | bad[:-1]
    return SideCut(height=float(np.max(h[bad])), length=float(np.sum(np.diff(m.s)[touched])))


def longest_unrealistic(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> float:
    """The longest stretch on which the earthwork beyond the limit exceeds a whole normal grading (e > 1), m.

    Args:
        m: The measured line.
        run_class: The class the line is a run of.
        rules: The planner rules.
    """
    bad = _unrealistic(m=m, run_class=run_class, rules=rules)
    on = bad[1:] & bad[:-1]
    ds = np.where(on, np.diff(m.s), 0.0)
    total = np.cumsum(ds)
    # Each stretch's length is the running total minus the total where it began, the last segment that was off.
    began = np.maximum.accumulate(np.where(on, 0.0, total))
    return float(np.max(total - began, initial=0.0))


def buildable(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> bool:
    """Whether a generated line needs unrealistic earthwork only on stretches within the short window (100 m, ENG).

    A stretch within the short window is a local pitch the planner judges inside one window; a longer one is a sidehill
    no piste is built across.
    """
    return longest_unrealistic(m=m, run_class=run_class, rules=rules) <= STEEP_SHORT_M


# --- the graded surface the ski simulator draws ---------------------------------------------------------------------


@dataclass(frozen=True)
class Rays:
    """Banks to search: each one's start on a level belt's edge, way out and belt height, and whether it is built."""

    start: F64  # (k, 2) in the frame, m
    out: F64  # (k, 2) unit directions
    level: F64  # (k,) m
    banked: NDArray[np.bool_]  # (k,) none where the belt runs on into a tunnel or onto a platform

    def take(self, *, rows: NDArray[np.intp]) -> "Rays":
        """The rays of the given rows."""
        return Rays(start=self.start[rows], out=self.out[rows], level=self.level[rows], banked=self.banked[rows])


def _across(*, xy: F64) -> tuple[F64, F64]:
    """The unit tangent and left normal at each vertex, the tangent bisecting the segments in and out of it.

    Bisected normals of neighbouring vertices never cross on the line, so the graded rows close without a gap.
    """
    d = np.diff(xy, axis=0)
    u = d / np.maximum(np.hypot(d[:, 0], d[:, 1]), TINY)[:, None]
    t = np.vstack((u[:1], u[:-1] + u[1:], u[-1:]))
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), TINY)[:, None]
    return t, np.column_stack((-t[:, 1], t[:, 0]))


def _beyond(*, window: DemWindow, frame: LocalFrame, rays: Rays, rise: F64, u: F64) -> F64:
    """How far the terrain lies beyond each bank at its distances u out from its start, m; NaN on unknown terrain.

    Args:
        window: The loaded terrain.
        frame: The local frame of the points.
        rays: The banks.
        rise: Each bank's rise per metre, its sign telling a cut from a fill.
        u: (k, j) distances out per bank, m.
    """
    pts = rays.start[:, None, :] + rays.out[:, None, :] * u[:, :, None]
    terrain = drape(frame=frame, window=window, xy=pts.reshape(-1, 2)).reshape(u.shape)
    return np.asarray(np.sign(rise[:, None]) * (terrain - rays.level[:, None]) - BANK_SLOPE * u)


@dataclass(frozen=True)
class _Ends:
    """How the banks searched in a batch end: which end in it, how far out each was last beyond the terrain, and how."""

    ended: NDArray[np.bool_]
    below: F64  # the last distance out at which each bank had not met the terrain, m
    met: NDArray[np.bool_]  # it meets the terrain itself within one step beyond that distance
    sheer: NDArray[np.bool_]  # the terrain beyond its edge is at least as steep as the bank


def _meeting(*, g: F64, edge: F64, step: float, done: int) -> _Ends:
    """Which banks end within a batch, how far out they were last beyond the terrain, and how each ends.

    A bank meets the terrain, meets the end of the loaded terrain, or finds the terrain beyond it at least as far from
    it as at its edge: seen from the edge the terrain rises or falls there at least as steeply as the norm slope, so
    the bank would close on it only by running on into or off rock, and it is sheer there.

    Args:
        g: Per bank how far the terrain lies beyond it at the batch's samples, the last sample before them first.
        edge: Per bank how far the terrain lies beyond it at its edge, m.
        step: The distance between two samples, m.
        done: The samples searched before the batch.
    """
    steep = g[:, 1:] >= edge[:, None]
    ends = ~(g[:, 1:] > 0) | steep
    j = np.argmax(ends, axis=1)
    k = np.arange(len(g))
    sheer = steep[k, j]
    return _Ends(
        ended=np.asarray(ends.any(axis=1), dtype=np.bool_),
        below=np.asarray(step * (done + j), dtype=np.float64),
        met=np.asarray(np.isfinite(g[k, j + 1]) & ~sheer, dtype=np.bool_),
        sheer=np.asarray(sheer, dtype=np.bool_),
    )


def _toe(*, beyond_at: Callable[[F64], F64], below: F64, step: float) -> F64:
    """Where each bank meets the terrain within the step beyond its last distance below it, to the rows' precision.

    The meeting is bisected, the bank starting on the terrain's far side and ending on or under it.

    Args:
        beyond_at: How far the terrain lies beyond each bank at (k, 1) distances out, m.
        below: The last distance out at which each bank has not met the terrain, m.
        step: The distance between two samples, m.
    """
    lo, hi = below.copy(), below + step
    for _ in range(math.ceil(math.log2(step / TOE_PRECISION_M))):
        mid = (lo + hi) / 2
        beyond = beyond_at(mid[:, None])[:, 0] > 0
        lo, hi = np.where(beyond, mid, lo), np.where(beyond, hi, mid)
    return np.asarray((lo + hi) / 2)


def _walls(*, rise: F64, sheer: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Per ray round a belt's outline whether its bank stands vertical: whether its bank is sheer at any of its rays.

    A bank is one cut or one fill unbroken round the outline of its belt, the consecutive rays of one sense, from where
    the belt's edge leaves the terrain to where it returns, round a corner onto the belt's end where the edge does not
    return there. Sheer at one of its rays, it would not meet the terrain all along at the norm slope, so it stands
    vertical along its whole length: its outer edge never zigzags between the belt's edge and the terrain, and its
    wall dies away only where the edge returns to the terrain.

    Args:
        rise: Each bank's rise per metre in order round the outline, its sign telling a cut from a fill, 0 for none.
        sheer: Whether the terrain beyond each ray's edge is at least as steep as the bank (_meeting).
    """
    sense = np.sign(rise)
    bank = np.cumsum(sense != np.roll(sense, 1))
    # The rays before the outline's first change of sense continue the bank it closes with.
    bank[bank == 0] = bank[-1]
    return np.asarray(np.bincount(bank, weights=sheer)[bank] > 0, dtype=np.bool_)


def bank_reach(*, window: DemWindow, frame: LocalFrame, rays: Rays, fills: bool, step: float) -> tuple[F64, F64]:
    """Per ray, how far the bank from the edge of a level belt runs out until it meets the terrain, and its toe height.

    A bank rises at the norm slope where the terrain at its start lies above the belt (a cut) and, on a belt that fills,
    falls at it where the terrain lies below (a fill); it ends where it first meets the terrain, or at its last sample
    on known terrain where the loaded terrain ends first, so no bank reaches beyond the loaded terrain. Where the
    terrain beyond the edge is at least as steep before they meet at any ray of a bank (_meeting), the bank stands
    vertical at the edge along its whole length (_walls).

    Args:
        window: The loaded terrain.
        frame: The local frame of the points.
        rays: The banks' starts, directions, belt heights and whether one runs out, in order round the belt's outline.
        fills: Whether the belt fills up to itself where the terrain lies below it.
        step: The distance between two samples, m.

    Returns:
        The run-out of each bank from its start, m, 0 for a vertical bank or none, and its toe's height, m: on the norm
        slope from the belt, the terrain at the edge for a vertical bank, the belt's level for none.
    """
    ground = drape(frame=frame, window=window, xy=rays.start)
    rise = np.zeros(len(ground))
    rise[rays.banked & (ground > rays.level)] = BANK_SLOPE
    rise[rays.banked & (ground < rays.level) & fills] = -BANK_SLOPE
    reach = np.zeros(len(ground))
    met = np.zeros(len(ground), dtype=np.bool_)
    sheer = np.zeros(len(ground), dtype=np.bool_)
    edge = np.abs(ground - rays.level)
    lead = edge.copy()
    todo = np.flatnonzero(rise != 0)
    done = 0
    while todo.size > 0:
        beyond = _beyond(
            window=window,
            frame=frame,
            rays=rays.take(rows=todo),
            rise=rise[todo],
            u=np.tile(step * np.arange(done + 1, done + BANK_BATCH_STEPS + 1, dtype=np.float64), (todo.size, 1)),
        )
        ends = _meeting(g=np.column_stack((lead[todo], beyond)), edge=edge[todo], step=step, done=done)
        hit = todo[ends.ended]
        reach[hit] = ends.below[ends.ended]
        met[hit] = ends.met[ends.ended]
        sheer[hit] = ends.sheer[ends.ended]
        lead[todo] = beyond[:, -1]
        todo = todo[~ends.ended]
        done += BANK_BATCH_STEPS
    walls = _walls(rise=rise, sheer=sheer)
    reach[walls] = 0.0
    found = np.flatnonzero(met & ~walls)
    beyond_at = partial(_beyond, window=window, frame=frame, rays=rays.take(rows=found), rise=rise[found])
    reach[found] = _toe(beyond_at=lambda u: beyond_at(u=u), below=reach[found], step=step)
    return reach, np.where(walls, ground, rays.level + rise * reach)


def _belt_rays(*, xy: F64, z: F64, half: F64, end_banks: tuple[bool, bool]) -> tuple[Rays, F64, F64]:
    """A belt's banks in order round its outline: out of each edge at every vertex, and along the line at both ends.

    Args:
        xy: The belt's centre line in the frame, (n, 2) m.
        z: Its level at each vertex, m.
        half: Its half width at each vertex, m.
        end_banks: Whether a bank runs out from the belt's start and from its end.

    Returns:
        The rays, round the outline: out of the left edge from the first vertex to the last, along the line out of the
        end's left and right edge, out of the right edge from the last vertex to the first, and back along the line out
        of the start's right and left edge; and the left and right edges.
    """
    tangent, normal = _across(xy=xy)
    left, right = xy + half[:, None] * normal, xy - half[:, None] * normal
    sides = np.ones(len(xy), dtype=np.bool_)
    pair = np.ones(len((left, right)), dtype=np.bool_)  # an end's banks, one out of each edge
    rays = Rays(
        start=np.vstack((left, left[-1:], right[-1:], right[::-1], right[:1], left[:1])),
        out=np.vstack((normal, tangent[-1:], tangent[-1:], -normal[::-1], -tangent[:1], -tangent[:1])),
        level=np.concatenate((z, z[-1:], z[-1:], z[::-1], z[:1], z[:1])),
        banked=np.concatenate((sides, pair & end_banks[1], sides, pair & end_banks[0])),
    )
    return rays, left, right


def graded_rows(*, line: F64, half: F64, fills: bool, end_banks: tuple[bool, bool], on: tuple[DemWindow, float]) -> F64:
    """The graded surface of a belt level across its line: per vertex its two edges and the toes of its banks.

    The belt lies level across at the line's height over its half width either side; from each edge, and from the
    edges of both ends along the line, a bank at the norm slope runs out to the terrain or stands vertical at the edge
    along its whole length (bank_reach); an edge on unknown terrain has none, nor has an end where the belt runs on.

    Args:
        line: The belt's centre line, (n, 3) lon, lat, z with n >= 2.
        half: The half width at each vertex, m.
        fills: Whether the belt fills up to itself where the terrain lies below; a cut under a rope only digs.
        end_banks: Whether a bank runs out from the belt's start and from its end, none where it runs on into a tunnel
            or onto a platform.
        on: The loaded terrain and the distance between two samples of a bank, m.

    Returns:
        (n + 2, 4, 3) rows of lon, lat, z: the start's end bank, one row per vertex, the end's end bank; each row its
        left toe, left edge, right edge and right toe, looking along the line; an end row's edges are its banks' toes,
        and an end without a bank repeats its vertex's row.
    """
    window, step = on
    frame = frame_for(lonlat=line[:, :2])
    z = line[:, 2]
    rays, left, right = _belt_rays(xy=frame.xy_of(lonlat=line), z=z, half=half, end_banks=end_banks)
    reach, toe = bank_reach(window=window, frame=frame, rays=rays, fills=fills, step=step)
    toes = np.column_stack((frame.lonlat_of(xy=rays.start + reach[:, None] * rays.out), toe))
    edges = [np.column_stack((frame.lonlat_of(xy=edge), z)) for edge in (left, right)]
    return _assembled(toes=toes, edges=edges)


def _assembled(*, toes: F64, edges: list[F64]) -> F64:
    """The rows of graded_rows from the toes of every bank in the order of _belt_rays and the left and right edges."""
    n = len(edges[0])
    side_l, end_l, end_r, side_r = toes[:n], toes[n], toes[n + 1], toes[n + 2 : 2 * n + 2][::-1]
    start_r, start_l = toes[2 * n + 2], toes[2 * n + 3]
    body = np.stack((side_l, *edges, side_r), axis=1)
    first = np.stack((side_l[0], start_l, start_r, side_r[0]))
    last = np.stack((side_l[-1], end_l, end_r, side_r[-1]))
    return np.concatenate((first[None], body, last[None]))
