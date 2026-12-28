# Copyright (c) 2026 Michael Medek
"""Pistes as belts: two runs whose built belts overlap as one piste, shared by Connect and Extend."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.constants import DEM_CELL_ARCSEC, STEEP_SHORT_M
from skicore.derive import DeriveCache, measure_slope, slope_class
from skicore.geo import F64, Arr, LocalFrame, frame_for
from skicore.model import Model
from skicore.polyline import cumulative_length, points_at, points_to_polyline
from skicore.rules import Rules
from skicore.terrain import ARCSEC_PER_DEG, DemWindow, elevation
from skicore.width import belt_half

if TYPE_CHECKING:
    from skicore.propose import GenRun
elif not TYPE_CHECKING:
    pass  # the names serve only as annotations, so nothing is imported at run time
else:
    assert_never(TYPE_CHECKING)


class Ground(Protocol):
    """The terrain's elevation at points of one frame."""

    @property
    def cell_m(self) -> float:
        """The shortest side of a terrain cell there, m."""
        ...

    def __call__(self, *, xy: F64) -> F64:
        """The elevation of each point, m."""
        ...


@dataclass(frozen=True)
class FrameGround:
    """The loaded terrain seen from one frame."""

    window: DemWindow
    frame: LocalFrame

    @property
    def cell_m(self) -> float:
        """The east side of a terrain cell at the frame's latitude, shorter than its north side."""
        return DEM_CELL_ARCSEC / ARCSEC_PER_DEG * self.frame.kx

    def __call__(self, *, xy: F64) -> F64:
        """The elevation of each point of the frame, m."""
        ll = self.frame.lonlat_of(xy=xy)
        return elevation(window=self.window, lon=ll[:, 0], lat=ll[:, 1])


@dataclass(frozen=True)
class PisteGauge:
    """What tells two belts that overlap one piste from two: the merge distance, the terrain and its height noise."""

    merge: float
    eps: float
    ground: Ground


@dataclass(frozen=True, eq=False)
class Braid:
    """Where a run braids with another line: the first and the last of its crossings, as arc lengths and points."""

    first: tuple[float, F64]
    last: tuple[float, F64]
    other: F64  # the kept piste's line, (m, 2) in the frame
    other_half: F64  # its built half-width per vertex, m
    meets: float  # the arc along it where the run meets it: the foot of the run's first contact
    parts: float  # the arc along it where the run leaves it: the foot of the run's last contact
    leaves: bool  # the other line passes the run's start within the merge distance above the first crossing
    rejoins: bool  # the other line passes the run's end within the merge distance below the last crossing


def shared_pistes(*, belts: list[tuple[F64, F64]], design: list[tuple[F64, F64]], gauge: PisteGauge) -> int:
    """The pairs of runs that lie side by side as one piste: a generated run beside another or beside a design slope.

    The emitted runs of a join hold none: a run that would ends where it meets the other one and leaves it again as a
    branch where they part, so the shared part exists once.

    Args:
        belts: Each generated run's line in one frame and its built half-width per vertex, m.
        design: The same for every slope of the design the runs were planned on.
        gauge: What tells one piste from two.

    Returns:
        The number of such pairs, of two generated runs the shorter one first.
    """
    order = sorted(range(len(belts)), key=lambda k: -cumulative_length(xy=belts[k][0]).item(-1))
    # Every belt's box is read once, and each run meets all boxes of the runs and of the design in one comparison.
    own, slopes = belt_boxes(belts=belts), belt_boxes(belts=design)
    near_own = [in_reach_of(a=run, boxes=own).tolist() for run in belts]
    near_design = [in_reach_of(a=run, boxes=slopes).tolist() for run in belts]
    pairs = [(belts[a], belts[b]) for i, a in enumerate(order) for b in order[:i] if near_own[a][b]]
    pairs += [
        (run, slope)
        for run, near in zip(belts, near_design, strict=True)
        for slope, ok in zip(design, near, strict=True)
        if ok
    ]
    return sum(shared_with(run=run, other=other, gauge=gauge) is not None for run, other in pairs)


def run_half(*, run: "GenRun", rules: Rules) -> F64:
    """A generated run's built half-width per vertex, m."""
    return belt_half(cross_slope=run.run.m.cross, run_class=run.run.label, runs=rules.runs)


def run_belts(*, runs: "list[GenRun]", rules: Rules, frame: LocalFrame) -> list[tuple[F64, F64]]:
    """Each generated run as its line in the frame and its built half-width per vertex."""
    return [(frame.xy_of(lonlat=r.lonlat), run_half(run=r, rules=rules)) for r in runs]


@dataclass(frozen=True, eq=False)
class BeltBoxes:
    """Per belt the lowest and the highest corner of its line's box and its widest half-width, m."""

    low: F64  # (n, 2)
    high: F64  # (n, 2)
    widest: F64  # (n,)


def belt_boxes(*, belts: list[tuple[F64, F64]]) -> BeltBoxes:
    """The boxes of belts, read once for every run compared with the same belts.

    Args:
        belts: Each belt's line and its half-width per vertex, m.
    """
    if not belts:
        return BeltBoxes(low=np.zeros((0, 2)), high=np.zeros((0, 2)), widest=np.zeros(0))
    elif belts:
        starts = np.cumsum([0, *(len(o) for o, _ in belts[:-1])])
        lines = np.concatenate([o for o, _ in belts])
        widest = np.maximum.reduceat(np.concatenate([h for _, h in belts]), starts)
        return BeltBoxes(low=np.minimum.reduceat(lines, starts), high=np.maximum.reduceat(lines, starts), widest=widest)
    else:
        msg = "unreachable: there are belts or none"
        raise ValueError(msg)


def in_reach(*, a: tuple[F64, F64], belts: list[tuple[F64, F64]]) -> Arr:
    """Per belt, whether its box and a's, each grown by its widest half, meet, as two belts must to overlap."""
    return in_reach_of(a=a, boxes=belt_boxes(belts=belts))


def in_reach_of(*, a: tuple[F64, F64], boxes: BeltBoxes) -> Arr:
    """Per belt of the boxes, whether its box and a's, each grown by its widest half, meet.

    Args:
        a: The run's line and its half-width per vertex, m.
        boxes: The belts' boxes.
    """
    reach = (np.max(a[1]) + boxes.widest)[:, None]
    lo, hi = np.min(a[0], axis=0) - reach, np.max(a[0], axis=0) + reach
    apart = np.any(boxes.high < lo, axis=1) | np.any(boxes.low > hi, axis=1)
    return np.asarray(~apart, dtype=np.bool_)


def design_belts(
    *, model: Model, window: DemWindow, rules: Rules, cache: DeriveCache, frame: LocalFrame
) -> list[tuple[F64, F64]]:
    """Every slope of a design as its line in the frame and its built half-width per vertex.

    Args:
        model: The design.
        window: The terrain window.
        rules: The planner rules.
        cache: The derive cache of the slopes' measures.
        frame: The frame the lines are given in.
    """
    out: list[tuple[F64, F64]] = []
    for sl in model.slopes.values():
        m = measure_slope(slope=sl, window=window, rules=rules, cache=cache)
        run_class = slope_class(slope=sl, m=m, rules=rules)
        half = belt_half(cross_slope=m.cross, run_class=run_class, runs=rules.runs)
        out.append((frame.xy_of(lonlat=frame_for(lonlat=sl.coords[:, :2]).lonlat_of(xy=m.xy)), half))
    return out


def shared_with(*, run: tuple[F64, F64], other: tuple[F64, F64], gauge: PisteGauge) -> Braid | None:
    """The first braid of a run with one other run that is one piste, measured along either line, as a braid of the run.

    A short run inside a longer one's belt overlaps it for less than the short window along its own line but longer
    along the other's, so the braid is also taken along the other line and carried onto the run by its feet.
    """
    near = overlaps(run=run, other=other)
    own = _shared_along(run=run, other=other, near=near, gauge=gauge)
    if isinstance(own, Braid):
        return own
    elif own is None:
        back = _shared_along(run=other, other=run, near=overlaps(run=other, other=run), gauge=gauge)
        return _carried(run=run, other=other, ends=near[2], braid=back, gauge=gauge)
    else:
        assert_never(own)


def _carried(
    *, run: tuple[F64, F64], other: tuple[F64, F64], ends: F64, braid: Braid | None, gauge: PisteGauge
) -> Braid | None:
    """A braid along the other line as the run's own: from the first to the last foot on the run of its two contacts.

    Args:
        run: The run's line in the frame and its built half-width per vertex, m.
        other: The other run's line and half-widths, along which the braid was measured.
        ends: The distances of the run's start and end to the other line, m.
        braid: The braid along the other line, if any.
        gauge: What tells one piste from two.
    """
    if braid is None:
        return None
    elif isinstance(braid, Braid):
        line = run[0]
        arc = cumulative_length(xy=line)
        _, t = points_to_polyline(points_xy=np.vstack((braid.first[1], braid.last[1])), line_xy=line)
        first, last = float(np.min(t)), float(np.max(t))
        at = points_at(xy=line, arc=arc, at=np.asarray([first, last]))
        return Braid(
            first=(first, at[0]),
            last=(last, at[1]),
            other=other[0],
            other_half=other[1],
            meets=braid.first[0],
            parts=braid.last[0],
            leaves=bool(first <= gauge.merge and ends.item(0) <= gauge.merge),
            rejoins=bool(arc.item(-1) - last <= gauge.merge and ends.item(1) <= gauge.merge),
        )
    else:
        assert_never(braid)


def _shared_along(
    *, run: tuple[F64, F64], other: tuple[F64, F64], near: tuple[F64, F64, F64], gauge: PisteGauge
) -> Braid | None:
    """The first braid of a run with one other run that is one piste along the run: belts overlapping beyond the window.

    Belts overlap where centrelines lie closer than the sum of the half-widths; overlaps parted for less than the short
    window and around no hill are one braid, also where it reaches a junction.
    """
    line, other_line = run[0], other[0]
    arc = cumulative_length(xy=line)
    lo, hi, ends = near
    if not lo.size:
        return None
    elif lo.size:
        parted = (lo[1:] - hi[:-1] > STEEP_SHORT_M) | _around_hill(
            line=line, arc=arc, other=other_line, gaps=(hi[:-1], lo[1:]), gauge=gauge
        )
        first, last, span = _braids(lo=lo, hi=hi, parted=parted)
        feet = [
            (_foot(line=line, arc=arc, at=a, other=other_line), _foot(line=line, arc=arc, at=b, other=other_line))
            for a, b in zip(first.tolist(), last.tolist(), strict=True)
        ]
        # Two pistes side by side descend the same way: the braid runs down both lines.
        down = np.asarray([b[0] > a[0] for a, b in feet], dtype=np.bool_).reshape(-1)
        junction = (
            (first <= gauge.merge) & (ends.item(0) <= gauge.merge),
            (arc.item(-1) - last <= gauge.merge) & (ends.item(1) <= gauge.merge),
        )
        return _first_shared(
            braids=(first, last),
            points=(points_at(xy=line, arc=arc, at=first), points_at(xy=line, arc=arc, at=last)),
            on=(other, [(a[0], b[0]) for a, b in feet]),
            junction=junction,
            shared=(span > STEEP_SHORT_M) & down,
        )
    else:
        msg = "unreachable: a run overlaps the other run somewhere or nowhere"
        raise ValueError(msg)


def _braids(*, lo: F64, hi: F64, parted: Arr) -> tuple[F64, F64, F64]:
    """The overlaps joined into braids at every parting that does not part them: first and last contact, and length."""
    group = np.concatenate(([0], np.cumsum(parted)))
    heads = np.flatnonzero(np.diff(np.concatenate(([-1], group))) > 0)
    tails = np.flatnonzero(np.diff(np.concatenate((group, [group.item(-1) + 1]))) > 0)
    return lo[heads], hi[tails], np.asarray(np.bincount(group, weights=hi - lo), dtype=np.float64)


def _first_shared(
    *,
    braids: tuple[F64, F64],
    points: tuple[F64, F64],
    on: tuple[tuple[F64, F64], list[tuple[float, float]]],
    junction: tuple[Arr, Arr],
    shared: Arr,
) -> Braid | None:
    """The first braid that is one piste, from where the run meets the other one to where it parts from it, or None.

    The run meets and parts at its own line, where the two belts touch: the skier joins the other piste there, within
    the summed half-widths of its line, never at a point of it up the side slope that the run would have to climb to.
    """
    k = np.flatnonzero(shared)
    if not k.size:
        return None
    elif k.size:
        i = k.item(0)
        return Braid(
            first=(braids[0].item(i), points[0][i]),
            last=(braids[1].item(i), points[1][i]),
            other=on[0][0],
            other_half=on[0][1],
            meets=on[1][i][0],
            parts=on[1][i][1],
            leaves=bool(junction[0][i]),
            rejoins=bool(junction[1][i]),
        )
    else:
        msg = "unreachable: a run braids with the other run as one piste somewhere or nowhere"
        raise ValueError(msg)


def overlaps(*, run: tuple[F64, F64], other: tuple[F64, F64]) -> tuple[F64, F64, F64]:
    """Each stretch along a run on which its belt overlaps the other's, and the distances of its ends to the other line.

    The gap between the centrelines less both half-widths is taken at the vertices of both lines, so neither line's
    vertex spacing cuts a stretch short; a stretch ends where the gap crosses zero.

    Returns:
        The first and the last arc length of each stretch, and the distance of the run's start and end, m.
    """
    arc = cumulative_length(xy=run[0])
    _, t = points_to_polyline(points_xy=other[0], line_xy=run[0])
    at = np.unique(np.concatenate((arc, t)))
    d, s = points_to_polyline(points_xy=points_at(xy=run[0], arc=arc, at=at), line_xy=other[0])
    gap = d - np.interp(at, arc, run[1]) - np.interp(s, cumulative_length(xy=other[0]), other[1])
    edges = np.diff(np.concatenate(([0], (gap < 0).astype(np.int8), [0])))
    lo = _zero(at=at, gap=gap, k=np.flatnonzero(edges > 0), step=-1)
    hi = _zero(at=at, gap=gap, k=np.flatnonzero(edges < 0) - 1, step=1)
    return lo, hi, d[[0, -1]]


def _zero(*, at: F64, gap: F64, k: NDArray[np.intp], step: int) -> F64:
    """Where the gap crosses zero between each sample k inside a stretch and its neighbour outside, at k without one."""
    j = np.clip(k + step, 0, len(at) - 1)
    inner = j != k
    f = np.zeros(len(k), dtype=np.float64)
    f[inner] = gap[k[inner]] / (gap[k[inner]] - gap[j[inner]])
    return np.asarray(at[k] + f * (at[j] - at[k]), dtype=np.float64)


def _around_hill(*, line: F64, arc: F64, other: F64, gaps: tuple[F64, F64], gauge: PisteGauge) -> Arr:
    """Whether each parting of two lines goes around a hill: ground between them above both by more than the noise.

    Each parting is crossed between the points at the same share along both branches, from where they part to where
    they meet again, and every crossing and both branches are sampled at the terrain's cell size.

    Args:
        line: The run's line, (n, 2) in the frame.
        arc: Its arc lengths.
        other: The other line.
        gaps: The first and the last arc length along the run of each parting.
        gauge: The terrain and its height noise.
    """
    lo = gaps[0]
    if not lo.size:
        return np.zeros(0, dtype=np.bool_)
    elif lo.size:
        p, q = _branches(line=line, arc=arc, other=other, gaps=gaps, cell=gauge.ground.cell_m)
        across = _shares(n=math.ceil(float(np.max(np.linalg.norm(q - p, axis=1))) / gauge.ground.cell_m))
        z = gauge.ground(xy=(p[:, None, :] + across[None, :, None] * (q - p)[:, None, :]).reshape(-1, 2))
        ends = np.maximum(gauge.ground(xy=p), gauge.ground(xy=q))
        hill = np.any(z.reshape(len(p), -1) > (ends + gauge.eps)[:, None], axis=1)
        return np.asarray(np.any(hill.reshape(len(lo), -1), axis=1), dtype=np.bool_)
    else:
        msg = "unreachable: two lines part somewhere or nowhere"
        raise ValueError(msg)


def _branches(*, line: F64, arc: F64, other: F64, gaps: tuple[F64, F64], cell: float) -> tuple[F64, F64]:
    """The points at the same shares along both branches of each parting, the run's and the other's, (k, 2) each."""
    lo, hi = gaps
    other_arc = cumulative_length(xy=other)
    _, s = points_to_polyline(points_xy=points_at(xy=line, arc=arc, at=np.concatenate((lo, hi))), line_xy=other)
    s_lo, s_hi = s[: len(lo)], s[len(lo) :]
    along = _shares(n=math.ceil(max(float(np.max(hi - lo)), float(np.max(np.abs(s_hi - s_lo)))) / cell))
    p = points_at(xy=line, arc=arc, at=(lo[:, None] + along[None, :] * (hi - lo)[:, None]).reshape(-1))
    q = points_at(xy=other, arc=other_arc, at=(s_lo[:, None] + along[None, :] * (s_hi - s_lo)[:, None]).reshape(-1))
    return p, q


def _shares(*, n: int) -> F64:
    """The shares strictly inside (0, 1) of at least one sample that cut a stretch into n + 1 equal parts."""
    return np.linspace(0.0, 1.0, max(n, 1) + 2)[1:-1]


def _foot(*, line: F64, arc: F64, at: float, other: F64) -> tuple[float, F64]:
    """The point of the other line nearest the run's point at an arc length along it, and its arc on the other line."""
    _, s = points_to_polyline(points_xy=points_at(xy=line, arc=arc, at=np.asarray([at])), line_xy=other)
    return s.item(0), points_at(xy=other, arc=cumulative_length(xy=other), at=s)[0]
