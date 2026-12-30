# Copyright (c) 2026 Michael Medek
"""Pylon placement: the least total pylon height whose every span holds, found exactly over every place and height.

The rope runs level out of each station to its exit, and the first and last pylon stand under their station's 30 degree
line; inside a station's fixed box the rope rises over the station's cut, beyond the boxes it keeps the clearance above
the exact terrain raised to every graded fill over it, the bound of the final shown surface, the other stations and the
lower ropes it crosses in every span.
"""

import math
from dataclasses import dataclass, replace
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.catenary import params
from skicore.constants import (
    CLEARANCE_RISE_FACTOR,
    CLEARANCE_STEP_M,
    EXIT_TOWER_M,
    LEVEL_EXIT,
    LIFT_PARAMS,
    PROFILE_MATRIX_BYTES,
    STATION_PLAN,
    STATION_ROPE_ANGLE_DEG,
)
from skicore.geo import F64, TINY
from skicore.junctions import ranks, starts
from skicore.kinds import LiftType

Ints = NDArray[np.intp]

# Halving a bracket this often narrows it below the double-precision spacing of any position on a lift line.
BISECTION_STEPS: Final = 64
# Pairs are judged in chunks whose per-element arrays stay below the profile memory budget.
_CHUNK_VALUES: Final = PROFILE_MATRIX_BYTES // np.dtype(np.float64).itemsize
# A line passing over no other lift's lane has no lower rope to clear and no lane to keep its pylons out of.
NO_ROPES: Final = np.zeros((0, 4))
NO_LANES: Final = np.zeros((0, 2))

# A pylon head clears its own ground by construction, which the verdict on the final cable relies on.
assert all(p.pylon_height >= p.clearance for p in LIFT_PARAMS.values())


@dataclass(frozen=True, eq=False)
class Ground:
    """The terrain under a lift line: its height at the profile positions and the exact bilinear surface between them.

    The knots are the profile positions and the line's patch-edge crossings; between two neighbouring knots the line
    stays inside one bilinear patch, so the height there is the quadratic through both knots and the piece's middle.
    """

    s: F64  # profile positions, m, from 0 at the bottom station
    knot_s: F64  # every profile position and patch-edge crossing, ascending, m
    knot_z: F64  # terrain height at each knot, m
    mid_z: F64  # terrain height in the middle of each piece between neighbouring knots, m
    covers: F64  # (k, 3) each stretch [s0, s1] of the line over another station's plan and that station's top, m
    fills: F64  # (k, 4) each stretch [s0, s1, z0, z1] of the line over a graded triangle, its height linear along it, m

    def piece(self, *, k: Ints) -> tuple[F64, F64, F64, F64, F64]:
        """Each piece's start, length and quadratic h0 + beta t + gamma t^2 on the share t along it, m."""
        lo, hi = self.knot_s[k], self.knot_s[k + 1]
        h0, h1, hm = self.knot_z[k], self.knot_z[k + 1], self.mid_z[k]
        gamma = 2.0 * (h0 + h1 - 2.0 * hm)
        return lo, hi - lo, h0, h1 - h0 - gamma, gamma


@dataclass(frozen=True, eq=False)
class PylonSolution:
    """A pylon layout: strict where it keeps the type's full clearance, else the greatest clearance any layout keeps."""

    height: F64  # pylon heights, m
    attach_z: F64  # cable attachment heights at stations and pylons, m (len = pylons + 2)
    attach_s: F64
    full: bool  # whether it keeps the type's full clearance, else the greatest clearance any layout keeps

    @property
    def s(self) -> F64:
        """The pylon positions along the line, m, stations excluded."""
        return self.attach_s[1:-1]


def _quadratic(*, ground: Ground, x: F64) -> tuple[Ints, F64]:
    """The piece holding each position and the exact terrain height there."""
    k = np.clip(np.searchsorted(ground.knot_s, x, side="right") - 1, 0, ground.knot_s.size - 2)
    lo, length, h0, beta, gamma = ground.piece(k=k)
    t = (x - lo) / length
    return k, np.asarray(h0 + beta * t + gamma * t * t)


def _with_knots(*, ground: Ground, extra: F64) -> Ground:
    """The same terrain with more knots: each new knot splits its piece, the halves keep the piece's quadratic."""
    # A unique ordered union: two extra knots that coincide (a line exactly twice the least spacing) are one knot.
    inside = np.unique(extra[(extra > ground.knot_s[0]) & (extra < ground.knot_s[-1]) & ~np.isin(extra, ground.knot_s)])
    if inside.size == 0:
        return ground
    elif inside.size:
        knot_s = np.sort(np.concatenate((ground.knot_s, inside)))
        _, knot_z = _quadratic(ground=ground, x=knot_s)
        _, mid_z = _quadratic(ground=ground, x=0.5 * (knot_s[:-1] + knot_s[1:]))
        knot_z[np.isin(knot_s, ground.knot_s)] = ground.knot_z  # the old knots keep their sampled heights exactly
        return replace(ground, knot_s=knot_s, knot_z=knot_z, mid_z=mid_z)
    else:
        msg = "unreachable: extra knots fall inside or none"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class _Pieces:
    """Terrain pieces, each with the catenary of the span judged over it and that span's two anchors."""

    lo: F64  # start of each piece, m
    hi: F64  # its end, m
    length: F64  # length of each piece, m
    h0: F64  # terrain height at the start, m
    beta: F64  # linear coefficient of the terrain's quadratic on the piece's own share, m
    gamma: F64  # quadratic coefficient on the share, m
    a: F64  # catenary parameter of the span
    x_m: F64  # its vertex position, m
    z_c: F64  # its vertex height offset, m
    x0: F64  # the span's start, m
    g0: F64  # the gap there, its attachment over the terrain's knot, m
    x1: F64  # the span's end, m
    g1: F64  # the gap there, m

    def gap(self, *, x: F64) -> F64:
        """The cable's height above the terrain at positions x, one per piece, m.

        At its own anchors the cable hangs exactly at its attachment over the terrain's knot, so a pylon just the
        clearance tall keeps exactly that clearance at its head, never a rounding error less.
        """
        t = (x - self.lo) / self.length
        cable = self.z_c + self.a * np.cosh((x - self.x_m) / self.a)
        inner = cable - (self.h0 + self.beta * t + self.gamma * t * t)
        return np.asarray(np.where(x == self.x0, self.g0, np.where(x == self.x1, self.g1, inner)))

    def gap_slope(self, *, x: F64) -> F64:
        """The derivative of the gap at positions x, one per piece."""
        t = (x - self.lo) / self.length
        return np.asarray(np.sinh((x - self.x_m) / self.a) - (self.beta + 2.0 * self.gamma * t) / self.length)

    def take(self, *, at: Ints) -> "_Pieces":
        """The pieces at the given indices, repeated as often as named."""
        return _Pieces(
            lo=self.lo[at],
            hi=self.hi[at],
            length=self.length[at],
            h0=self.h0[at],
            beta=self.beta[at],
            gamma=self.gamma[at],
            a=self.a[at],
            x_m=self.x_m[at],
            z_c=self.z_c[at],
            x0=self.x0[at],
            g0=self.g0[at],
            x1=self.x1[at],
            g1=self.g1[at],
        )


def _highest(*, h0: F64, beta: F64, gamma: F64) -> F64:
    """The highest each quadratic piece h0 + beta t + gamma t^2 stands on t in [0, 1], m.

    It is highest at an end or at the turn of a concave piece, which only a concave piece (gamma < 0) has.
    """
    concave = gamma < 0.0
    turn = np.zeros(gamma.size)
    turn[concave] = np.clip(-beta[concave] / (2.0 * gamma[concave]), 0.0, 1.0)
    return np.asarray(np.maximum(np.maximum(h0, h0 + beta + gamma), h0 + beta * turn + gamma * turn * turn))


def _bound_clears(*, p: _Pieces) -> NDArray[np.bool_]:
    """Which pieces a cheap bound clears: the cable's lowest point on the piece above the terrain's highest.

    The cable is lowest where its vertex falls on the piece, else at an end.
    """
    lowest_cable = p.z_c + p.a * np.cosh((np.clip(p.x_m, p.lo, p.hi) - p.x_m) / p.a)
    return np.asarray(lowest_cable >= _highest(h0=p.h0, beta=p.beta, gamma=p.gamma), dtype=np.bool_)


def _interior_clears(*, p: _Pieces) -> NDArray[np.bool_]:
    """Which pieces keep the gap non-negative everywhere inside, judged exactly.

    The gap (catenary minus a quadratic) changes curvature sign only where cosh(u) = 2 gamma a / L^2; split there and
    at the cuts, each part's gap slope is monotone, so bisection finds its one rising root, the inner minimum.
    """
    hi = p.hi
    w = p.a * np.arccosh(np.maximum(2.0 * p.gamma * p.a / (p.length * p.length), 1.0))
    cuts = np.sort(np.column_stack((p.lo, np.clip(p.x_m - w, p.lo, hi), np.clip(p.x_m + w, p.lo, hi), hi)))
    piece = np.repeat(np.arange(p.lo.size, dtype=np.intp), 3)
    r = p.take(at=piece)
    lo, up = cuts[:, :-1].ravel(), cuts[:, 1:].ravel()
    ok = (r.gap(x=lo) >= 0.0) & (r.gap(x=up) >= 0.0)  # every end and cut of every part
    falls = np.flatnonzero((r.gap_slope(x=lo) < 0.0) & (r.gap_slope(x=up) > 0.0))  # only these hold a minimum inside
    rf = r.take(at=falls)
    ok[falls] &= rf.gap(x=_rising_root(p=rf, lo=lo[falls], up=up[falls])) >= 0.0
    return np.asarray(np.bincount(piece[~ok], minlength=p.lo.size) == 0, dtype=np.bool_)


def _rising_root(*, p: _Pieces, lo: F64, up: F64) -> F64:
    """Per piece the root of its rising gap slope between lo and up, by BISECTION_STEPS halvings.

    Once a halving moves no bound, every later one repeats it: the bounds have met at the float resolution.
    """
    steps, moved = 0, True
    while moved and steps < BISECTION_STEPS:
        mid = 0.5 * (lo + up)
        down = p.gap_slope(x=mid) < 0.0
        lower, upper = np.where(down, mid, lo), np.where(down, up, mid)
        moved = not (np.array_equal(lower, lo) and np.array_equal(upper, up))
        lo, up, steps = lower, upper, steps + 1
    return np.asarray(0.5 * (lo + up), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class _Spans:
    """Candidate spans: the knot index of each anchor, its position and attachment height."""

    i: Ints
    j: Ints
    x0: F64
    x1: F64
    z0: F64
    z1: F64

    def take(self, *, at: Ints) -> "_Spans":
        """The spans at the given indices, repeated as often as named."""
        return _Spans(i=self.i[at], j=self.j[at], x0=self.x0[at], x1=self.x1[at], z0=self.z0[at], z1=self.z1[at])


@dataclass(frozen=True, eq=False)
class Exit:
    """Where a lift's rope leaves one of its stations, the ground under it there, the station's box and clearance.

    The rope runs level at the station height out to the exit; from there it climbs at most the station rope angle
    steeper than the ground line under it, the terrain's chord from the exit, and the box ends where a rope climbing
    half that angle steeper than the ground line first stands the type's lowest pylon above the terrain. The cable
    keeps the clearance from the later of the box's end and the rise factor times the distance past the exit at which
    the full angle's line first stands it above the shown ground.
    """

    s: float  # the exit's distance from the bottom station along the line, m
    knot: int  # its knot index in the terrain
    z: float  # the rope's height there, m
    ground: float  # the terrain's height there, m
    box: float  # where the protected box ends, its distance from the bottom station along the line, m
    clear: float  # where the cable starts keeping the clearance, its distance from the bottom station, m


def line_top(*, exit_: tuple[float, float], run: F64, ground: F64, angle: float) -> F64:
    """The highest a rope from an exit may stand a run away: the angle steeper than the ground line under it, m.

    Args:
        exit_: The rope's and the terrain's height at the exit, m.
        run: Horizontal distances away from the exit, m.
        ground: The terrain's height there, m.
        angle: How much steeper than the ground line the rope may climb, rad.
    """
    z, under = exit_
    climb = np.minimum(np.arctan((ground - under) / run) + angle, math.pi / 2.0 - TINY)
    return np.asarray(z + run * np.tan(climb), dtype=np.float64)


def rope_exit(*, lift_type: LiftType) -> float:
    """How far from its line's end a station's rope leaves it: at its exit tower, or straight from a tram's hall, m."""
    level = lift_type in LEVEL_EXIT
    if level:
        return STATION_PLAN[lift_type].front + EXIT_TOWER_M
    elif not level:
        return 0.0
    else:
        assert_never(level)


def lowest_pylon(*, lift_type: LiftType) -> float:
    """The lowest pylon a type stands, the least whole metre at its clearance, m."""
    return float(np.ceil(LIFT_PARAMS[lift_type].clearance))


@dataclass(frozen=True, eq=False)
class _Rule:
    """What a layout search asks of its spans.

    The type, the clearance beyond the boxes, the stations' exits, whether the first and last pylon stand under their
    station's 30 degree line, the bare terrain at every knot, which those lines stand on, the pieces where no layout
    keeps the clearance, which ask only the relaxed one, and the lower ropes its carriers pass over.
    """

    lift_type: LiftType
    clearance: float
    exits: tuple[Exit, Exit]
    steep: bool
    terrain: F64  # the terrain height at each knot, without the graded fill beyond the boxes, m
    relaxed: NDArray[np.bool_]  # per terrain piece whether it asks only the relaxed clearance
    relaxed_clearance: float  # the clearance those pieces ask, m
    ropes: F64  # (m, 4) each stretch [s0, s1] its carriers pass over a lower rope, and that rope's top at its ends, m
    rope_clearance: float  # the clearance the cable keeps above those ropes, m


def _under_lines(*, spans: _Spans, rule: _Rule) -> NDArray[np.bool_]:
    """Which spans keep a station's far anchor under its 30 degree line over the ground line to that anchor's foot.

    The cable sags under its chord, so then the whole span does. A span between two pylons, or a search that drops the
    lines, passes. The ground line is the bare terrain's chord, as the stations' boxes are.
    """
    bottom, top = rule.exits
    angle = math.radians(STATION_ROPE_ANGLE_DEG)
    from_bottom = (spans.i == bottom.knot) & rule.steep
    into_top = (spans.j == top.knot) & rule.steep
    up = np.maximum(spans.x1 - bottom.s, TINY)
    down = np.maximum(top.s - spans.x0, TINY)
    high_bottom = line_top(exit_=(bottom.z, bottom.ground), run=up, ground=rule.terrain[spans.j], angle=angle)
    high_top = line_top(exit_=(top.z, top.ground), run=down, ground=rule.terrain[spans.i], angle=angle)
    under_bottom = spans.z1 <= high_bottom + TINY
    under_top = spans.z0 <= high_top + TINY
    return np.asarray((~from_bottom | under_bottom) & (~into_top | under_top), dtype=np.bool_)


def _covers_clear(*, covers: F64, clearance: float, spans: _Spans, rule: _Rule) -> NDArray[np.bool_]:
    """Which spans keep a clearance above every given top over its stretch of the line beyond the boxes.

    Each top runs straight along its stretch, so the cable less the top is convex, lowest where the cable's slope
    sinh((x - x_m) / a) matches the top's, held to the stretch; a level top is lowest at the cable's vertex.

    Args:
        covers: Each stretch [s0, s1] of the line over another station's plan or under a lower lift's carriers, and that
            station's or rope's top at both ends [z0, z1], m.
        clearance: The clearance the cable keeps above them, m.
        spans: The candidate spans.
        rule: The type and the exits.
    """
    p = LIFT_PARAMS[rule.lift_type]
    bottom, top = rule.exits
    a, x_m, z_c = params(x0=spans.x0, z0=spans.z0, x1=spans.x1, z1=spans.z1, sag=p.sag)
    long = covers[:, 1] > covers[:, 0]
    slope = np.divide(covers[:, 3] - covers[:, 2], covers[:, 1] - covers[:, 0], out=np.zeros(long.size), where=long)
    lo = np.maximum(np.maximum(covers[None, :, 0], spans.x0[:, None]), bottom.clear)
    hi = np.minimum(np.minimum(covers[None, :, 1], spans.x1[:, None]), top.clear)
    lowest = x_m[:, None] + a[:, None] * np.arcsinh(slope)[None, :]
    # A stretch beyond the span is judged nowhere: its point stays on the span, where the cable is finite.
    x = np.clip(np.clip(lowest, lo, np.maximum(lo, hi)), spans.x0[:, None], spans.x1[:, None])
    cable = z_c[:, None] + a[:, None] * np.cosh((x - x_m[:, None]) / a[:, None])
    above = cable >= covers[None, :, 2] + slope[None, :] * (x - covers[None, :, 0]) + clearance
    return np.asarray(np.all((lo >= hi) | above, axis=1), dtype=np.bool_)


@dataclass(frozen=True, eq=False)
class _Watch:
    """The terrain pieces beyond the boxes candidate spans are judged over, grouped by span: each one's span and knot.

    A piece the lowest cable of its span clears is left out, as every higher cable of that span clears it too.
    """

    span: Ints
    k: Ints

    def spread(self, *, spans: int, at: Ints) -> "_Watch":
        """The pieces of the spans at the given indices, in that order and as often as named, numbered by position.

        Args:
            spans: How many spans the pieces belong to.
            at: The spans whose pieces to take.
        """
        count = np.bincount(self.span, minlength=spans)
        times = count[at]
        own = np.repeat(np.arange(at.size, dtype=np.intp), times)
        return _Watch(span=own, k=self.k[starts(counts=count)[at][own] + ranks(counts=times)])


def _beyond(*, ground: Ground, spans: _Spans, rule: _Rule) -> _Watch:
    """Every terrain piece of every span beyond the stations' boxes; a knot at each box end keeps pieces on one side."""
    counts = spans.j - spans.i
    span = np.repeat(np.arange(spans.i.size, dtype=np.intp), counts)
    k = spans.i[span] + ranks(counts=counts)
    lo, length, _h0, _beta, _gamma = ground.piece(k=k)
    bottom, top = rule.exits
    beyond = (lo >= bottom.box) & (lo + length <= top.box)
    return _Watch(span=span[beyond], k=k[beyond])


def _raised(*, ground: Ground, spans: _Spans, watch: _Watch, rule: _Rule) -> _Pieces:
    """The watched pieces with the terrain raised by the clearance, each with its span's catenary.

    Owner rule: a T-bar's span from a station, whose hangers ride on the snow, only stays above the bare terrain. A
    clearance below zero, the best a real line some terrain refuses can get, lets the cable dip that far.
    """
    a, x_m, z_c = params(x0=spans.x0, z0=spans.z0, x1=spans.x1, z1=spans.z1, sag=LIFT_PARAMS[rule.lift_type].sag)
    lo, length, h0, beta, gamma = ground.piece(k=watch.k)
    bottom, top = rule.exits
    s = watch.span
    on_snow = ((spans.i == bottom.knot) | (spans.j == top.knot))[s] & (rule.lift_type == LiftType.SURFACE_LIFT)
    # Owner rule: while a rope rises out of its station to its clearance it only stays above the snow.
    rising = (lo < bottom.clear) | (lo + length > top.clear)
    need = np.where(rule.relaxed[watch.k], min(rule.relaxed_clearance, rule.clearance), rule.clearance)
    lift = np.where(on_snow | rising, np.minimum(need, 0.0), need)
    return _Pieces(
        lo=lo,
        hi=ground.knot_s[watch.k + 1],
        length=length,
        h0=h0 + lift,
        beta=beta,
        gamma=gamma,
        a=a[s],
        x_m=x_m[s],
        z_c=z_c[s],
        x0=spans.x0[s],
        g0=spans.z0[s] - (ground.knot_z[spans.i[s]] + lift),
        x1=spans.x1[s],
        g1=spans.z1[s] - (ground.knot_z[spans.j[s]] + lift),
    )


def _clears(*, p: _Pieces) -> NDArray[np.bool_]:
    """Which pieces the cable clears: by the cheap bound, else judged exactly inside."""
    ok = _bound_clears(p=p)
    rest = np.flatnonzero(~ok)
    ok[rest] = _interior_clears(p=p.take(at=rest))
    return ok


def _terrain(*, ground: Ground, spans: _Spans, watch: _Watch, rule: _Rule) -> NDArray[np.bool_]:
    """Which spans clear all their watched pieces; one whose cable passes under a knot fails before its rest is judged.

    Both the bound and the exact judgement ask the cable to clear each piece's start, so that test alone decides first.
    """
    p = _raised(ground=ground, spans=spans, watch=watch, rule=rule)
    n = spans.i.size
    under = np.bincount(watch.span[p.gap(x=p.lo) < 0.0], minlength=n) > 0
    rest = np.flatnonzero(~under[watch.span])
    ok = _clears(p=p.take(at=rest))
    return np.asarray(~under & (np.bincount(watch.span[rest[~ok]], minlength=n) == 0), dtype=np.bool_)


def _holding(*, ground: Ground, spans: _Spans, watch: _Watch, rule: _Rule) -> NDArray[np.bool_]:
    """Which candidate spans hold: the 30 degree lines at the stations, the other stations and the terrain beyond.

    Owner rule: a rope rises out of its station no steeper than its 30 degree line, over the cut the station's grading
    makes under it through the station's fixed box; beyond the boxes it keeps the clearance above the exact terrain,
    the other stations and the lower ropes it crosses in every span. The terrain is judged only under the spans that
    keep the two other rules.

    Args:
        ground: The terrain, with a knot at every anchor and at each end of the boxes.
        spans: The candidate spans.
        watch: The terrain pieces they are judged over.
        rule: The type, the clearance, the exits and whether the 30 degree lines apply.
    """
    kept = np.flatnonzero(
        _under_lines(spans=spans, rule=rule)
        & _covers_clear(covers=ground.covers[:, [0, 1, 2, 2]], clearance=rule.clearance, spans=spans, rule=rule)
        & _covers_clear(covers=rule.ropes, clearance=rule.rope_clearance, spans=spans, rule=rule)
    )
    holds = np.zeros(spans.i.size, dtype=np.bool_)
    holds[kept] = _terrain(
        ground=ground, spans=spans.take(at=kept), watch=watch.spread(spans=spans.i.size, at=kept), rule=rule
    )
    return holds


def _chunks(*, sizes: Ints) -> list[Ints]:
    """Consecutive runs of items whose sizes add up to at most the profile memory budget, each of one item at least."""
    chunk = np.cumsum(np.maximum(sizes, 1)) // max(_CHUNK_VALUES, 1)
    return [np.flatnonzero(chunk == c) for c in np.unique(chunk).tolist()]


def _judged(*, ground: Ground, spans: _Spans, watch: _Watch, rule: _Rule) -> NDArray[np.bool_]:
    """Which candidate spans hold, judged in chunks whose pieces stay within the profile memory budget."""
    holds = np.zeros(spans.i.size, dtype=np.bool_)
    for sel in _chunks(sizes=np.bincount(watch.span, minlength=spans.i.size)):
        sub = watch.spread(spans=spans.i.size, at=sel)
        holds[sel] = _holding(ground=ground, spans=spans.take(at=sel), watch=sub, rule=rule)
    return holds


def _critical(*, ground: Ground, spans: _Spans, rule: _Rule) -> _Watch:
    """The pieces beyond the boxes each span's lowest cable, the given one, does not clear, judged in chunks.

    A cable only rises with its ends, so every other cable of a span clears every piece its lowest clears.
    """
    found = [_Watch(span=np.zeros(0, dtype=np.intp), k=np.zeros(0, dtype=np.intp))]
    for sel in _chunks(sizes=spans.j - spans.i):
        sub = spans.take(at=sel)
        watch = _beyond(ground=ground, spans=sub, rule=rule)
        fails = ~_clears(p=_raised(ground=ground, spans=sub, watch=watch, rule=rule))
        found.append(_Watch(span=sel[watch.span[fails]], k=watch.k[fails]))
    return _Watch(span=np.concatenate([w.span for w in found]), k=np.concatenate([w.k for w in found]))


def _into(*, x: F64, ends: Ints, lift_type: LiftType) -> tuple[Ints, Ints]:
    """Every span the type allows into each of the given anchors, generated from their positions alone.

    The anchors are ordered, so a span's possible starts form one run before each end, found by bisection with one
    anchor of slack each way and filtered by the exact spacing rule: a span between two pylons at least the least
    spacing long, a span from a station any length, as its 30 degree line caps the pylon next to it, and every span at
    most the longest.

    Args:
        x: Every anchor's position along the line, ascending, m.
        ends: The anchors the spans end at.
        lift_type: The lift type whose spacing applies.

    Returns:
        The start and the end anchor of every allowed span, grouped by end.
    """
    p = LIFT_PARAMS[lift_type]
    m = x.size
    first = np.maximum(np.searchsorted(x, x[ends] - p.span_max, side="left") - 1, 0)
    shortest = np.where(ends == m - 1, 0.0, p.span_min)
    last = np.minimum(np.searchsorted(x, x[ends] - shortest, side="right") + 1, ends)
    first[ends == m - 1] = 0  # the station-to-station span is allowed below the least spacing too
    counts = np.maximum(last - first, 0)
    jj = np.repeat(ends, counts)
    ii = np.repeat(first, counts) + ranks(counts=counts)
    d = x[jj] - x[ii]
    least = np.where((ii == 0) | (jj == m - 1), 0.0, p.span_min)
    keep = (d > 0.0) & (d >= least) & (d <= p.span_max)
    return ii[keep], jj[keep]


@dataclass(frozen=True, eq=False)
class _Anchors:
    """The places a pylon or station may stand: their knot indices, positions and attachment heights."""

    at: Ints
    x: F64
    attach: F64


def _box_end(*, ground: Ground, exit_: Exit, away: float, lift_type: LiftType) -> float:
    """Where a station's protected box ends, its distance from the bottom station, m.

    There a rope from the exit, half the station rope angle steeper than the ground line under it, first stands the top
    of the lowest pylon above the terrain: at the exit itself where the level rope already stands that high there.

    Args:
        ground: The terrain, with a knot at the exit.
        exit_: The station's exit.
        away: +1 for the bottom station, -1 for the top.
        lift_type: The lift type.
    """
    at_exit = exit_.z - exit_.ground >= lowest_pylon(lift_type=lift_type)
    if at_exit:
        return exit_.s
    elif not at_exit:
        return _box_ahead(ground=ground, exit_=exit_, away=away, lift_type=lift_type)
    else:
        assert_never(at_exit)


def _box_ahead(*, ground: Ground, exit_: Exit, away: float, lift_type: LiftType) -> float:
    """Where a station's protected box ends beyond its exit, its distance from the bottom station, m.

    The half-angle line always gains on the ground, so it reaches the lowest pylon's top; found at the first knot it
    does, then by bisection inside the piece before it on the exact terrain, or at the other end of the line where it
    never does.

    Args:
        ground: The terrain, with a knot at the exit.
        exit_: The station's exit, where the level rope stands lower than the lowest pylon's top above the terrain.
        away: +1 for the bottom station, -1 for the top.
        lift_type: The lift type.
    """
    lowest = lowest_pylon(lift_type=lift_type)
    half = math.radians(STATION_ROPE_ANGLE_DEG) / 2.0
    knots = ground.knot_s
    ahead = knots[(knots - exit_.s) * away > 0.0][:: int(away)]
    terrain = ground.knot_z[np.searchsorted(knots, ahead)]
    gap = line_top(exit_=(exit_.z, exit_.ground), run=np.abs(ahead - exit_.s), ground=terrain, angle=half) - terrain
    high = np.flatnonzero(gap >= lowest)
    reached = high.size > 0
    if reached:
        near, far = float(np.append(np.asarray([exit_.s]), ahead)[high[0]]), float(ahead[high[0]])
        for _ in range(BISECTION_STEPS):
            mid = 0.5 * (near + far)
            _k, at = _quadratic(ground=ground, x=np.asarray([mid]))
            top = line_top(exit_=(exit_.z, exit_.ground), run=np.asarray([abs(mid - exit_.s)]), ground=at, angle=half)
            near, far = _bracketed(above=bool(top.item(0) - at.item(0) >= lowest), near=near, mid=mid, far=far)
        return far
    elif not reached:
        return float(knots[-1]) * float(away > 0.0)
    else:
        assert_never(reached)


def _bracketed(*, above: bool, near: float, mid: float, far: float) -> tuple[float, float]:
    """A bisection bracket [near, far] after its middle reached the lowest pylon's top or not."""
    if above:
        return near, mid
    elif not above:
        return mid, far
    else:
        assert_never(above)


def _half_steps(*, s: F64) -> F64:
    """The profile positions and the middle between every two neighbours: the places at the difference step, m.

    At the profile step a span between two pylons is a whole number of steps, its shortest up to a step longer than the
    type's least span, so below a station whose 30 degree line caps the pylon next to it no pylon may stand near enough
    to carry the cable over a knee; half the profile step holds spans nearer every type's least.
    """
    return np.concatenate((s, 0.5 * (s[:-1] + s[1:])))


def _exits(*, ground: Ground, lift_type: LiftType, places: F64) -> tuple[Ground, tuple[Exit, Exit]]:
    """The terrain with knots at the stations' exits and box ends, and the two exits, bottom first.

    It also has a knot at both edges of every other station's plan under the line, where a pylon may stand next to it,
    and at every place a pylon may stand, added once the boxes are found, so the boxes never depend on the places.

    Args:
        ground: The terrain under the lift line.
        lift_type: The lift type.
        places: Where along the line a pylon may stand, every profile position among them, m.
    """
    p = LIFT_PARAMS[lift_type]
    length = float(ground.s[-1])
    # A line too short for both exits keeps a span between them: its exits stand at most a quarter of it out.
    reach = min(rope_exit(lift_type=lift_type), length / 4.0)
    g = _with_knots(ground=ground, extra=np.asarray((reach, length - reach), dtype=np.float64))
    knot = np.searchsorted(g.knot_s, np.asarray((reach, length - reach)))
    exits = [
        Exit(s=s, knot=int(k), z=float(g.knot_z[end]) + p.station_height, ground=float(g.knot_z[k]), box=s, clear=s)
        for s, k, end in ((reach, knot[0], 0), (length - reach, knot[1], -1))
    ]
    boxed = [
        replace(e, box=_box_end(ground=g, exit_=e, away=away, lift_type=lift_type))
        for e, away in zip(exits, (1.0, -1.0), strict=True)
    ]
    edges = np.concatenate(([boxed[0].box, boxed[1].box], ground.covers[:, 0], ground.covers[:, 1], places))
    g = _with_knots(ground=g, extra=edges)
    knot = np.searchsorted(g.knot_s, np.asarray((reach, length - reach)))
    return g, (replace(boxed[0], knot=int(knot[0])), replace(boxed[1], knot=int(knot[1])))


@dataclass(frozen=True, eq=False)
class _Fills:
    """The graded fills over the line beyond the boxes, each the line z = c + k s on its stretch [a, b]."""

    a: F64
    b: F64
    c: F64
    k: F64

    def at(self, *, x: F64, j: Ints) -> F64:
        """The height of fill j at positions x, m."""
        return np.asarray(self.c[j] + self.k[j] * x)


def _fills_between(*, ground: Ground, lo: float, hi: float) -> _Fills:
    """The ground's graded fills held to the stretch between the box ends, each as its line along the line.

    Args:
        ground: The terrain with its graded fills.
        lo: Where the bottom station's box ends, m.
        hi: Where the top station's box ends, m.
    """
    f = ground.fills
    k = (f[:, 3] - f[:, 2]) / (f[:, 1] - f[:, 0])
    c = f[:, 2] - k * f[:, 0]
    a, b = np.maximum(f[:, 0], lo), np.minimum(f[:, 1], hi)
    on = b > a
    return _Fills(a=a[on], b=b[on], c=c[on], k=k[on])


def _runs(*, first: Ints, counts: Ints) -> tuple[Ints, Ints]:
    """Per fill a run of consecutive knots or pieces from its first: the fill of every item and the item's index."""
    j = np.repeat(np.arange(first.size, dtype=np.intp), counts)
    return j, first[j] + ranks(counts=counts)


def _terrain_crossings(*, ground: Ground, fills: _Fills) -> F64:
    """Where each fill crosses the terrain inside a piece under it.

    On a piece the terrain is the quadratic h0 + beta t + gamma t^2 of its share t and a fill A + B t, so they cross at
    the roots of gamma t^2 + (beta - B) t + h0 - A, taken in the stable form, which keeps the linear root of a straight
    piece.

    Args:
        ground: The terrain, with a knot at both ends of every fill.
        fills: The fills.
    """
    first = np.searchsorted(ground.knot_s, fills.a)
    j, piece = _runs(first=first, counts=np.searchsorted(ground.knot_s, fills.b) - first)
    lo, length, h0, beta, gamma = ground.piece(k=piece)
    q1, q0 = beta - fills.k[j] * length, h0 - fills.at(x=lo, j=j)
    disc = q1 * q1 - 4.0 * gamma * q0
    real = disc >= 0.0
    q = -0.5 * (q1 + np.copysign(np.sqrt(np.where(real, disc, 0.0)), q1))
    t = np.concatenate(
        (
            np.divide(q, gamma, out=np.full(q.size, np.nan), where=real & ((gamma > 0.0) | (gamma < 0.0))),
            np.divide(q0, q, out=np.full(q.size, np.nan), where=real & ((q > 0.0) | (q < 0.0))),
        )
    )
    inside = (t > 0.0) & (t < 1.0)
    return np.asarray((np.tile(lo, 2) + np.tile(length, 2) * t)[inside])


def _fill_crossings(*, fills: _Fills) -> F64:
    """Where two fills whose stretches overlap cross, inside the overlap."""
    order = np.argsort(fills.a)
    a, b, c, k = fills.a[order], fills.b[order], fills.c[order], fills.k[order]
    # The fills after each in start order that start before it ends overlap it.
    i, o = _runs(first=np.arange(a.size, dtype=np.intp) + 1, counts=np.searchsorted(a, b) - np.arange(a.size) - 1)
    meet = np.divide(c[o] - c[i], k[i] - k[o], out=np.full(i.size, np.nan), where=(k[i] > k[o]) | (k[i] < k[o]))
    return np.asarray(meet[(meet > np.maximum(a[i], a[o])) & (meet < np.minimum(b[i], b[o]))])


def _filled(*, ground: Ground, lo: float, hi: float) -> tuple[Ground, F64]:
    """The ground beyond the boxes raised to the highest graded fill over it, exactly, and the bare terrain's knots.

    Owner rule: beyond the boxes the cable clears the final shown surface, which never stands above the terrain and
    every fill the graded rows paint there, each linear along the line over its triangle; with a knot at both ends of
    every fill and wherever two of them or a fill and the terrain cross, one of them lies highest on every piece.

    Args:
        ground: The terrain, with a knot at both box ends.
        lo: Where the bottom station's box ends, m.
        hi: Where the top station's box ends, m.
    """
    fills = _fills_between(ground=ground, lo=lo, hi=hi)
    g = _with_knots(ground=ground, extra=np.concatenate((fills.a, fills.b)))
    crossings = np.concatenate((_terrain_crossings(ground=g, fills=fills), _fill_crossings(fills=fills)))
    g = _with_knots(ground=g, extra=crossings)
    first = np.searchsorted(g.knot_s, fills.a)
    counts = np.searchsorted(g.knot_s, fills.b) - first
    j, knot = _runs(first=first, counts=counts + 1)
    knot_z = g.knot_z.copy()
    np.maximum.at(knot_z, knot, fills.at(x=g.knot_s[knot], j=j))
    j, piece = _runs(first=first, counts=counts)
    mid_z = g.mid_z.copy()
    np.maximum.at(mid_z, piece, fills.at(x=0.5 * (g.knot_s[piece] + g.knot_s[piece + 1]), j=j))
    return replace(g, knot_z=knot_z, mid_z=mid_z), g.knot_z


def _cleared(*, bare: Ground, exits: tuple[Exit, Exit], lift_type: LiftType) -> tuple[Ground, F64, tuple[Exit, Exit]]:
    """The shown ground beyond the boxes, the bare terrain at its knots, and the exits with where the clearance starts.

    Owner rule: a rope leaving its station first rises to its clearance, so the cable keeps it beyond the box and from
    the rise factor times the distance past the exit at which the station's 30 degree line first stands it above the
    shown ground, room for its sag; before that the rope stays above the snow. The ground has a knot there. That line
    is judged over the shown ground from the exit on, inside the box too: a platform's fill bank reaching past the box
    end lies under the rope there, and the bare terrain below it would start the clearance where no cable keeps it.

    Args:
        bare: The terrain, with a knot at the exits and the box ends.
        exits: The stations' exits.
        lift_type: The lift type.
    """
    bottom, top = exits
    shown, _terrain = _filled(ground=bare, lo=bottom.s, hi=top.s)
    reach = [
        _clear_from(bare=bare, shown=shown, exit_=e, away=away, lift_type=lift_type)
        for e, away in ((bottom, 1.0), (top, -1.0))
    ]
    clear = (
        max(bottom.box, bottom.s + CLEARANCE_RISE_FACTOR * (reach[0] - bottom.s)),
        min(top.box, top.s - CLEARANCE_RISE_FACTOR * (top.s - reach[1])),
    )
    g, terrain = _filled(ground=_with_knots(ground=bare, extra=np.asarray(clear)), lo=bottom.box, hi=top.box)
    marked = (replace(e, knot=int(np.searchsorted(g.knot_s, e.s)), clear=c) for e, c in zip(exits, clear, strict=True))
    out_bottom, out_top = marked
    return g, terrain, (out_bottom, out_top)


def _over_shown(*, bare: Ground, shown: Ground, exit_: Exit, x: F64) -> F64:
    """How high a station's 30 degree line from its exit stands above the shown ground at positions x, m."""
    _k, under = _quadratic(ground=bare, x=x)
    _k, over = _quadratic(ground=shown, x=x)
    run = np.maximum(np.abs(x - exit_.s), TINY)
    angle = math.radians(STATION_ROPE_ANGLE_DEG)
    return np.asarray(line_top(exit_=(exit_.z, exit_.ground), run=run, ground=under, angle=angle) - over)


def _clear_from(*, bare: Ground, shown: Ground, exit_: Exit, away: float, lift_type: LiftType) -> float:
    """Where a station's 30 degree line first stands the clearance above the shown ground, from the bottom station, m.

    Found at the first knot it does, then by bisection inside the piece before it on the exact ground: at the exit
    where the level rope already stands that high, at the other end of the line where it never does.

    Args:
        bare: The terrain, which the 30 degree line's ground line follows.
        shown: The shown ground beyond the boxes.
        exit_: The station's exit.
        away: +1 for the bottom station, -1 for the top.
        lift_type: The lift type.
    """
    clearance = LIFT_PARAMS[lift_type].clearance
    knots = shown.knot_s
    ahead = np.concatenate((np.asarray([exit_.s]), knots[(knots - exit_.s) * away > 0.0][:: int(away)]))
    high = np.flatnonzero(_over_shown(bare=bare, shown=shown, exit_=exit_, x=ahead) >= clearance)
    reached = high.size > 0
    if reached:
        return _first_clear(
            bare=bare,
            shown=shown,
            exit_=exit_,
            bracket=ahead[[max(int(high[0]) - 1, 0), int(high[0])]],
            clearance=clearance,
        )
    elif not reached:
        return float(knots[-1]) * float(away > 0.0)
    else:
        assert_never(reached)


def _first_clear(*, bare: Ground, shown: Ground, exit_: Exit, bracket: F64, clearance: float) -> float:
    """Where inside a bracket [near, far] the 30 degree line first stands the clearance above the shown ground, m."""
    near, far = float(bracket[0]), float(bracket[1])
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (near + far)
        gap = float(_over_shown(bare=bare, shown=shown, exit_=exit_, x=np.asarray([mid])).item(0))
        near, far = _bracketed(above=gap >= clearance, near=near, mid=mid, far=far)
    return far


def _anchors(*, ground: Ground, exits: tuple[Exit, Exit], lift_type: LiftType, along: F64, lanes: F64) -> _Anchors:
    """The two stations' exits and every place between them a pylon may stand, each pylon at its full height.

    The given places along the line, each box end and both edges of every other station's plan and lower lift's lane
    under the line, so a plan or lane a pylon may not stand in never leaves a gap wider than itself.

    Args:
        ground: The terrain, with a knot at the exits, the box ends, the plans' and lanes' edges and the places along
            the line.
        exits: The stations' exits.
        lift_type: The lift type whose pylon parameters apply.
        along: The places along the line a pylon may stand, m.
        lanes: Each stretch [x0, x1] of the line inside a lower lift's lane, m.
    """
    p = LIFT_PARAMS[lift_type]
    bottom, top = exits
    shut = np.vstack((ground.covers[:, :2], lanes))
    inner = np.concatenate((along, [bottom.box, top.box], shut[:, 0], shut[:, 1]))
    places = np.unique(np.concatenate(([bottom.s], inner[(inner > bottom.s) & (inner < top.s)], [top.s])))
    # No pylon stands inside another station's plan or a lower lift's lane, where that lift's carriers pass.
    over = np.any((places[:, None] > shut[None, :, 0]) & (places[:, None] < shut[None, :, 1]), axis=1)
    over[[0, -1]] = False
    places = places[~over]
    at = np.searchsorted(ground.knot_s, places)
    attach = ground.knot_z[at] + p.pylon_height
    attach[0], attach[-1] = bottom.z, top.z
    return _Anchors(at=at, x=places, attach=attach)


@dataclass(frozen=True, eq=False)
class _Grid:
    """The anchors with the whole-metre heights a pylon may stand at, from the lowest pylon up to the tallest."""

    ground: Ground
    anchors: _Anchors
    heights: F64

    def attach(self, *, k: Ints, h: Ints) -> F64:
        """The attachment height of anchor k with a pylon of height index h there; a station keeps its own."""
        station = (k == 0) | (k == self.anchors.x.size - 1)
        pylon = self.ground.knot_z[self.anchors.at[k]] + self.heights[h]
        return np.asarray(np.where(station, self.anchors.attach[k], pylon))

    def spans(self, *, ii: Ints, jj: Ints, hi: Ints, hj: Ints) -> _Spans:
        """The spans from anchors ii at height indices hi to anchors jj at hj."""
        a = self.anchors
        return _Spans(
            i=a.at[ii],
            j=a.at[jj],
            x0=a.x[ii],
            x1=a.x[jj],
            z0=self.attach(k=ii, h=hi),
            z1=self.attach(k=jj, h=hj),
        )


def _unit(*, grid: _Grid) -> F64:
    """The cost of a pylon at each height index: its height first and then one for itself, as m exceeds every count."""
    return np.asarray(grid.heights * grid.anchors.x.size + 1.0, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class _Ends:
    """Per anchor and pylon height index whether a station span with a pylon there holds.

    The span from the bottom station to the pylon, and the one from the pylon into the top station.
    """

    up: NDArray[np.bool_]  # (m, n)
    down: NDArray[np.bool_]  # (m, n)


def _direct(*, grid: _Grid, rule: _Rule) -> bool:
    """Whether the span from station to station holds: no layout with a pylon costs as little."""
    allowed = bool(grid.anchors.x[-1] - grid.anchors.x[0] <= LIFT_PARAMS[rule.lift_type].span_max)
    if allowed:
        none = np.zeros(1, dtype=np.intp)
        spans = grid.spans(ii=none, jj=np.full(1, grid.anchors.x.size - 1, dtype=np.intp), hi=none, hj=none)
        watch = _beyond(ground=grid.ground, spans=spans, rule=rule)
        return bool(_judged(ground=grid.ground, spans=spans, watch=watch, rule=rule).item(0))
    elif not allowed:
        return False
    else:
        assert_never(allowed)


def _station_ends(*, grid: _Grid, rule: _Rule) -> _Ends:
    """Which spans from the bottom station to a pylon, and from a pylon into the top, hold at each height of the pylon.

    Args:
        grid: The anchors and the pylon heights.
        rule: The type, the clearance, the exits and whether the 30 degree lines apply.
    """
    m, n = grid.anchors.x.size, grid.heights.size
    x, longest = grid.anchors.x, LIFT_PARAMS[rule.lift_type].span_max
    pylons = np.arange(1, m - 1, dtype=np.intp)
    up, down = pylons[x[pylons] - x[0] <= longest], pylons[x[-1] - x[pylons] <= longest]
    holds = _every_height(
        grid=grid,
        ii=np.concatenate((np.zeros(up.size, dtype=np.intp), down)),
        jj=np.concatenate((up, np.full(down.size, m - 1, dtype=np.intp))),
        rule=rule,
    )
    ends = _Ends(up=np.zeros((m, n), dtype=np.bool_), down=np.zeros((m, n), dtype=np.bool_))
    ends.up[up], ends.down[down] = holds[: up.size], holds[up.size :]
    return ends


def _every_height(*, grid: _Grid, ii: Ints, jj: Ints, rule: _Rule) -> NDArray[np.bool_]:
    """Per station span whether it holds at each height of its pylon, (spans, heights).

    A station has one height only and the 30 degree line caps the pylon next to it, so each height of that pylon is
    judged on its own: every height of every such span at once, over the pieces its lowest cable leaves.

    Args:
        grid: The anchors and the pylon heights.
        ii: Every span's start anchor.
        jj: Its end anchor; one of the two is a station.
        rule: The type, the clearance, the exits and whether the 30 degree lines apply.
    """
    n = grid.heights.size
    lowest = np.zeros(ii.size, dtype=np.intp)
    watch = _critical(ground=grid.ground, spans=grid.spans(ii=ii, jj=jj, hi=lowest, hj=lowest), rule=rule)
    pair = np.repeat(np.arange(ii.size, dtype=np.intp), n)
    h = np.tile(np.arange(n, dtype=np.intp), ii.size)
    spans = grid.spans(ii=ii[pair], jj=jj[pair], hi=h, hj=h)
    holds = _judged(ground=grid.ground, spans=spans, watch=watch.spread(spans=ii.size, at=pair), rule=rule)
    return holds.reshape(ii.size, n)


def _one_pylon(*, grid: _Grid, ends: _Ends) -> tuple[Ints, Ints] | None:
    """The cheapest layout over one pylon where it costs less than any over two, else None.

    One pylon at most twice the lowest height does: its lowest height both its station spans hold at, of equal the
    first place, as the search over every layout takes.
    """
    m = grid.anchors.x.size
    both = ends.up & ends.down
    heights = np.flatnonzero(np.any(both, axis=0))
    unit = _unit(grid=grid)
    cheaper = bool(heights.size > 0 and unit[heights[0]] < 2.0 * unit[0])
    if cheaper:
        place_at = int(np.flatnonzero(both[:, heights[0]])[0])
        return np.asarray([0, place_at, m - 1], dtype=np.intp), np.asarray([0, heights[0], 0], dtype=np.intp)
    elif not cheaper:
        return None
    else:
        assert_never(cheaper)


def _between(*, grid: _Grid, ii: Ints, jj: Ints, rule: _Rule) -> Ints:
    """Per span between two pylons the least end height index per start height index, heights.size where none holds.

    A cable only rises with its ends, so the heights a span holds at form a staircase: a span its lowest cable holds
    holds everywhere, one its highest fails holds nowhere; every other is walked for all at once from the tallest
    start and the lowest end, over the pieces its lowest cable leaves: a span that holds steps its start down, one that
    fails its end up.

    Args:
        grid: The anchors and the pylon heights.
        ii: Every span's start anchor, a pylon place.
        jj: Its end anchor, a pylon place.
        rule: The type, the clearance and the exits.
    """
    n, count = grid.heights.size, ii.size
    least = np.full((count, n), n, dtype=np.intp)
    hi, hj = np.full(count, n - 1, dtype=np.intp), np.zeros(count, dtype=np.intp)
    watch = _critical(ground=grid.ground, spans=grid.spans(ii=ii, jj=jj, hi=hj, hj=hj), rule=rule)
    both = np.concatenate((np.arange(count, dtype=np.intp), np.arange(count, dtype=np.intp)))
    corners = grid.spans(ii=ii[both], jj=jj[both], hi=np.concatenate((hj, hi)), hj=np.concatenate((hj, hi)))
    held = _judged(ground=grid.ground, spans=corners, watch=watch.spread(spans=count, at=both), rule=rule)
    least[held[:count]] = 0
    active = np.flatnonzero(held[count:] & ~held[:count])
    while active.size:
        spans = grid.spans(ii=ii[active], jj=jj[active], hi=hi[active], hj=hj[active])
        ok = _judged(ground=grid.ground, spans=spans, watch=watch.spread(spans=count, at=active), rule=rule)
        rose, fell = active[ok], active[~ok]
        least[rose, hi[rose]] = hj[rose]
        hi[rose] -= 1
        hj[fell] += 1
        active = active[(hi[active] >= 0) & (hj[active] < n)]
    return least


def _verdicts(*, grid: _Grid, ii: Ints, jj: Ints, ends: _Ends, rule: _Rule) -> Ints:
    """Per span its verdicts over the heights of its pylons, for the search over every layout.

    Between two pylons the least end height per start height; from the bottom station per end height and into the top
    per start height 0 where it holds and heights.size where not; the span from station to station, judged before, not.

    Args:
        grid: The anchors and the pylon heights.
        ii: Every span's start anchor.
        jj: Its end anchor.
        ends: The station spans' verdicts.
        rule: The type, the clearance, the exits and whether the 30 degree lines apply.
    """
    n, top = grid.heights.size, grid.anchors.x.size - 1
    least = np.full((ii.size, n), n, dtype=np.intp)
    up, down, between = (ii == 0) & (jj < top), (ii > 0) & (jj == top), (ii > 0) & (jj < top)
    least[up] = np.where(ends.up[jj[up]], 0, n)
    least[down] = np.where(ends.down[ii[down]], 0, n)
    least[between] = _between(grid=grid, ii=ii[between], jj=jj[between], rule=rule)
    return least


def _over_pylons(*, grid: _Grid, rule: _Rule) -> tuple[Ints, Ints] | None:
    """The cheapest layout over at least one pylon, or None when none holds: over one where that costs less than two."""
    ends = _station_ends(grid=grid, rule=rule)
    one = _one_pylon(grid=grid, ends=ends)
    if isinstance(one, tuple):
        return one
    elif one is None:
        ii, jj = _into(
            x=grid.anchors.x, ends=np.arange(1, grid.anchors.x.size, dtype=np.intp), lift_type=rule.lift_type
        )
        return _cheapest(grid=grid, ii=ii, jj=jj, least=_verdicts(grid=grid, ii=ii, jj=jj, ends=ends, rule=rule))
    else:
        assert_never(one)


@dataclass(frozen=True, eq=False)
class _Costs:
    """The cheapest layouts from the bottom station, per anchor and height index.

    Per anchor and height index: the least cost arriving there at that height, the least over every height from it up
    and the height index having it, and the anchor and height index the cheapest layout to it comes from.
    """

    at: F64  # (m, n)
    suffix: F64  # (m, n + 1), the last column infinite
    arg: Ints  # (m, n + 1)
    back: Ints  # (m, n, 2)


def _suffix_least(*, cost: F64) -> tuple[F64, Ints]:
    """Per height index the least cost from it up, and the lowest height index that has it."""
    least = np.minimum.accumulate(cost[::-1])[::-1]
    own = np.where(cost == least, np.arange(cost.size), cost.size)
    return least, np.minimum.accumulate(own[::-1])[::-1]


def _arrive(*, costs: _Costs, ii: Ints, least: Ints, unit: F64) -> tuple[F64, Ints]:
    """The least cost of arriving at one pylon place at every height over the given spans into it, and where from.

    A span from a station holds at exactly the end heights its staircase found, its 30 degree line capping them; one
    between two pylons at every end height from its threshold up, from the start's cheapest height from there up.

    Args:
        costs: The costs of every anchor before it.
        ii: The start anchors of the spans into it.
        least: Per span and start height the least height here it holds at.
        unit: The cost of standing here at each height.

    Returns:
        The cost per height index, and per height index the start anchor and its height index.
    """
    levels = np.arange(unit.size)
    start = np.sum(least[:, :, None] > levels[None, None, :], axis=1)
    value = costs.suffix[ii[:, None], start]
    came_h = costs.arg[ii[:, None], start]
    # From the station only the heights its staircase settled hold: each end height has its own verdict.
    station = ii == 0
    value[station] = np.where(least[station] == 0, 0.0, np.inf)
    came_h[station] = 0
    best = np.argmin(value, axis=0)
    came = np.column_stack((ii[best], came_h[best, levels]))
    return value[best, levels] + unit, came


def _top_arrival(*, costs: _Costs, ii: Ints, least: Ints) -> tuple[float, int, int]:
    """The least cost of reaching the top station over the spans into it: the start's cheapest height it holds from.

    Args:
        costs: The costs of every anchor before the top.
        ii: The start anchors of the spans into the top.
        least: Per span and start height whether it holds (0) or not.

    Returns:
        The cost, the start anchor and its height index.
    """
    value = np.where(least == 0, costs.at[ii], np.inf)
    reached = value.size > 0
    if reached:
        flat = int(np.argmin(value))
        span, height = divmod(flat, value.shape[1])
        return float(value.flat[flat]), int(ii[span]), int(height)
    elif not reached:
        return math.inf, 0, 0  # no span reaches the top: no layout holds
    else:
        assert_never(reached)


def _cheapest(*, grid: _Grid, ii: Ints, jj: Ints, least: Ints) -> tuple[Ints, Ints] | None:
    """The anchors and height indices of the cheapest layout, or None when no layout holds.

    The cheapest is the one of the least total pylon height, of equal totals the fewest pylons.

    Args:
        grid: The anchors and the pylon heights.
        ii: Every span's start anchor.
        jj: Its end anchor.
        least: Per span and start height the least end height it holds at.
    """
    n, m = grid.heights.size, grid.anchors.x.size
    unit = _unit(grid=grid)
    costs = _Costs(
        at=np.full((m, n), np.inf),
        suffix=np.full((m, n + 1), np.inf),
        arg=np.full((m, n + 1), n, dtype=np.intp),
        back=np.full((m, n, 2), -1, dtype=np.intp),
    )
    costs.at[0], costs.suffix[0, :n], costs.arg[0, :n] = 0.0, 0.0, np.arange(n)
    by_end = np.argsort(jj, kind="stable")
    bounds = np.searchsorted(jj[by_end], np.arange(m + 1)).tolist()
    for j in range(1, m - 1):
        into = by_end[bounds[j] : bounds[j + 1]]
        reached = into.size > 0
        if reached:
            costs.at[j], costs.back[j] = _arrive(costs=costs, ii=ii[into], least=least[into], unit=unit)
            costs.suffix[j, :n], costs.arg[j, :n] = _suffix_least(cost=costs.at[j])
        elif not reached:
            pass  # no span reaches this place, so it stays unreachable
        else:
            assert_never(reached)
    into = by_end[bounds[m - 1] : bounds[m]]
    total, k, h = _top_arrival(costs=costs, ii=ii[into], least=least[into])
    held = bool(np.isfinite(total))
    if not held:
        return None
    elif held:
        path, height = [m - 1, k], [0, h]
        while path[-1] > 0:
            k, h = costs.back[path[-1], height[-1]].tolist()
            path.append(int(k))
            height.append(int(h))
        return np.asarray(path[::-1], dtype=np.intp), np.asarray(height[::-1], dtype=np.intp)
    else:
        assert_never(held)


def _layout(*, grid: _Grid, rule: _Rule) -> tuple[Ints, Ints] | None:
    """The cheapest layout over every allowed span under a rule, or None when none holds.

    No pylon costs least, so the span from station to station is judged first, and the spans between two pylons only
    where one pylon does not already cost less than any two.
    """
    direct = _direct(grid=grid, rule=rule)
    if direct:
        return np.asarray([0, grid.anchors.x.size - 1], dtype=np.intp), np.zeros(2, dtype=np.intp)
    elif not direct:
        return _over_pylons(grid=grid, rule=rule)
    else:
        assert_never(direct)


def _shortfall(*, grid: _Grid, rule: _Rule) -> tuple[Ints, Ints]:
    """The layout confining the shortfall to where it is unavoidable, on a grid no layout keeps the full clearance over.

    Owner rule: every lift gets a layout, at worst running close to the ground once. Where some pieces no holding span
    passes over at the full clearance, only those ask less: the greatest clearance any layout keeps there, found by
    bisection, while every other piece keeps the full one; where that holds no layout, the whole line asks the greatest
    clearance any layout keeps.
    """
    deep = _deep(grid=grid, rule=rule)
    confined = _confined(grid=grid, rule=rule, deep=deep)
    if isinstance(confined, tuple):
        return confined
    elif confined is None:
        return _uniform(grid=grid, rule=rule, deep=deep)
    else:
        assert_never(confined)


def _deep(*, grid: _Grid, rule: _Rule) -> float:
    """A clearance every layout keeps: below the whole relief of the line and the stations under it, m.

    Every attachment stands on a knot and no cable sags further below it than the line's design sag, so a cable allowed
    below the highest terrain and every station top under the line by this much always holds.
    """
    p, g = LIFT_PARAMS[rule.lift_type], grid.ground
    _lo, _length, h0, beta, gamma = g.piece(k=np.arange(g.knot_s.size - 1, dtype=np.intp))
    top = max([float(np.max(_highest(h0=h0, beta=beta, gamma=gamma))), *g.covers[:, 2].tolist()])
    return -(top - float(np.min(g.knot_z)) + p.pylon_height + p.sag * float(g.knot_s[-1]))


def _confined(*, grid: _Grid, rule: _Rule, deep: float) -> tuple[Ints, Ints] | None:
    """The cheapest layout asking less only of the pieces no holding span passes over, or None where none holds.

    Args:
        grid: The anchors and the pylon heights.
        rule: The full rule.
        deep: A clearance every layout keeps over the whole line, m.
    """
    stuck = ~_covered(grid=grid, rule=rule)
    some = bool(np.any(stuck))
    if some:
        return _relaxed(grid=grid, rule=replace(rule, relaxed=stuck), deep=deep)
    elif not some:
        return None
    else:
        assert_never(some)


def _relaxed(*, grid: _Grid, rule: _Rule, deep: float) -> tuple[Ints, Ints] | None:
    """The cheapest layout keeping the greatest relaxed clearance its relaxed pieces allow, or None where none does."""
    held = _layout(grid=grid, rule=replace(rule, relaxed_clearance=deep)) is not None
    if held:
        low, high = deep, rule.clearance
        while high - low > CLEARANCE_STEP_M:
            mid = 0.5 * (low + high)
            low, high = _halved(
                held=_layout(grid=grid, rule=replace(rule, relaxed_clearance=mid)) is not None,
                low=low,
                mid=mid,
                high=high,
            )
        return _held(found=_layout(grid=grid, rule=replace(rule, relaxed_clearance=low)))
    elif not held:
        return None
    else:
        assert_never(held)


def _uniform(*, grid: _Grid, rule: _Rule, deep: float) -> tuple[Ints, Ints]:
    """The cheapest layout keeping the greatest clearance any layout keeps over the whole line.

    A cable's least height over the terrain only grows as the clearance asked of it falls, so bisection finds it
    between one every layout keeps and the full one; where even that finds none under the 30 degree lines, they are
    dropped.
    """
    steep = _layout(grid=grid, rule=replace(rule, clearance=deep)) is not None
    low, high = deep, rule.clearance
    while high - low > CLEARANCE_STEP_M:
        mid = 0.5 * (low + high)
        held = _layout(grid=grid, rule=replace(rule, clearance=mid, steep=steep)) is not None
        low, high = _halved(held=held, low=low, mid=mid, high=high)
    return _held(found=_layout(grid=grid, rule=replace(rule, clearance=low, steep=steep)))


def _covered(*, grid: _Grid, rule: _Rule) -> NDArray[np.bool_]:
    """Which terrain pieces some span that holds under a rule passes over, at any heights of its pylons.

    The span from station to station holds nowhere where the full layout failed, so only spans over pylons count.
    """
    m, n = grid.anchors.x.size, grid.heights.size
    ii, jj = _into(x=grid.anchors.x, ends=np.arange(1, m, dtype=np.intp), lift_type=rule.lift_type)
    least = _verdicts(grid=grid, ii=ii, jj=jj, ends=_station_ends(grid=grid, rule=rule), rule=rule)
    holding = np.any(least < n, axis=1)
    edges = np.zeros(grid.ground.knot_s.size, dtype=np.intp)
    np.add.at(edges, grid.anchors.at[ii[holding]], 1)
    np.add.at(edges, grid.anchors.at[jj[holding]], -1)
    return np.asarray(np.cumsum(edges)[:-1] > 0, dtype=np.bool_)


def _halved(*, held: bool, low: float, mid: float, high: float) -> tuple[float, float]:
    """The bracket of a bisection after its middle held or not."""
    if held:
        return mid, high
    elif not held:
        return low, mid
    else:
        assert_never(held)


def _held(*, found: tuple[Ints, Ints] | None) -> tuple[Ints, Ints]:
    """A layout the bisection found to hold."""
    if found is None:
        msg = "unreachable: a cable allowed below the highest terrain and every station top under its line always holds"
        raise ValueError(msg)
    elif isinstance(found, tuple):
        return found
    else:
        assert_never(found)


def station_boxes(*, ground: Ground, lift_type: LiftType) -> tuple[float, float]:
    """How far each station's protected box reaches along its line from the line's end, bottom then top, m."""
    _g, (bottom, top) = _exits(ground=ground, lift_type=lift_type, places=ground.s)
    return bottom.box, float(ground.s[-1]) - top.box


def place(*, ground: Ground, lift_type: LiftType) -> PylonSolution:
    """The layout of the least total pylon height, of equal totals the fewest pylons, that keeps the best clearance.

    Owner rules: two pylons of half the height cost as much as one of the full height; every lift gets a layout, the
    full clearance where one keeps it and else the greatest clearance any layout keeps; the rope runs level out of each
    station to its exit, the first and last pylon under their station's 30 degree line. The exits, the boxes and the 30
    degree lines stand on the bare terrain; beyond the boxes every pylon stands on, and every span clears, the terrain
    raised to the graded fills over it. A pylon stands at a profile position; where no layout over those keeps the full
    clearance, also halfway between two, and every layout is sought over both.

    Args:
        ground: The terrain under the lift line, with the graded fills over it.
        lift_type: The lift type whose pylon parameters apply.
    """
    grid, rule, full = _full_layout(ground=ground, ropes=NO_ROPES, lanes=NO_LANES, lift_type=lift_type)
    if isinstance(full, tuple):
        return _solution(grid=grid, layout=full, full=True)
    elif full is None:
        return _solution(grid=grid, layout=_shortfall(grid=grid, rule=rule), full=False)
    else:
        assert_never(full)


def place_over(*, ground: Ground, ropes: F64, lanes: F64, lift_type: LiftType) -> PylonSolution | None:
    """The cheapest layout keeping the full clearance whose carriers pass highest over the given lower ropes, or None.

    Owner rule: where two lift lines cross, the one whose rope runs higher there carries its carriers over the other's
    rope and carriers by its type's clearance beyond its boxes, and none of its pylons stands in the other's lane;
    where no layout keeping the full clearance over the shown ground and the other stations does, the one keeping the
    greatest clearance over those ropes, and None where none keeps its rope above all of them. A pylon stands at a
    profile position, where no layout keeps the type's clearance over the ropes also halfway between two.

    Args:
        ground: The terrain under the lift line, with the other stations under it and the graded fills over it.
        ropes: (m, 4) each stretch [s0, s1] of the line whose carriers pass over a lower lift's rope, and the top of
            that rope under them at both ends [z0, z1], m.
        lanes: (k, 2) each stretch [x0, x1] of the line inside a lower lift's lane, m.
        lift_type: The lift type whose pylon parameters apply.
    """
    grid, rule, full = _full_layout(ground=ground, ropes=ropes, lanes=lanes, lift_type=lift_type)
    if isinstance(full, tuple):
        return _solution(grid=grid, layout=full, full=True)
    elif full is None:
        # The full clearance over the shown ground and the other stations holds throughout; a cable only rises with
        # its ends, so bisection finds the greatest rope clearance any layout keeps from the ropes' level up.
        return _bisected_over(grid=grid, rule=rule, level=_layout(grid=grid, rule=replace(rule, rope_clearance=0.0)))
    else:
        assert_never(full)


def _full_layout(
    *, ground: Ground, ropes: F64, lanes: F64, lift_type: LiftType
) -> tuple[_Grid, _Rule, tuple[Ints, Ints] | None]:
    """The search and the cheapest layout keeping the full clearance at the profile positions, else at half steps too.

    Where none keeps it at the profile positions, the search over half steps with its layout or None, which the
    shortfall is then sought over.

    Args:
        ground: The terrain under the lift line, with the other stations under it and the graded fills over it.
        ropes: Each stretch of the line whose carriers pass over a lower lift's rope, and that rope's top at its ends.
        lanes: Each stretch of the line inside a lower lift's lane, m.
        lift_type: The lift type whose pylon parameters apply.
    """
    grid, rule = _search(ground=ground, lift_type=lift_type, places=ground.s, ropes=ropes, lanes=lanes)
    coarse = _layout(grid=grid, rule=rule)
    if isinstance(coarse, tuple):
        return grid, rule, coarse
    elif coarse is None:
        finer, finer_rule = _search(
            ground=ground, lift_type=lift_type, places=_half_steps(s=ground.s), ropes=ropes, lanes=lanes
        )
        return finer, finer_rule, _layout(grid=finer, rule=finer_rule)
    else:
        assert_never(coarse)


def _bisected_over(*, grid: _Grid, rule: _Rule, level: tuple[Ints, Ints] | None) -> PylonSolution | None:
    """The layout of the greatest rope clearance below the full one, given the layout at the rope level, or None.

    Args:
        grid: The anchors and the pylon heights.
        rule: The type's full rule over the lower ropes, which no layout keeps.
        level: The cheapest layout keeping its rope at the lower ropes' level, None where none does.
    """
    if level is None:
        return None
    elif isinstance(level, tuple):
        low, high, best = 0.0, rule.rope_clearance, level
        while high - low > CLEARANCE_STEP_M:
            mid = 0.5 * (low + high)
            found = _layout(grid=grid, rule=replace(rule, rope_clearance=mid))
            low, high, best = _narrowed(found=found, bracket=(low, mid, high), best=best)
        return _solution(grid=grid, layout=best, full=True)
    else:
        assert_never(level)


def _narrowed(
    *, found: tuple[Ints, Ints] | None, bracket: tuple[float, float, float], best: tuple[Ints, Ints]
) -> tuple[float, float, tuple[Ints, Ints]]:
    """A bisection bracket and its best layout after its middle held a layout or not.

    Args:
        found: The layout at the middle, None where none holds there.
        bracket: The low end, the middle and the high end, m.
        best: The layout at the low end.
    """
    low, mid, high = bracket
    if isinstance(found, tuple):
        return mid, high, found
    elif found is None:
        return low, mid, best
    else:
        assert_never(found)


def _search(*, ground: Ground, lift_type: LiftType, places: F64, ropes: F64, lanes: F64) -> tuple[_Grid, _Rule]:
    """The anchors at the given places along the line with every whole-metre pylon height, and the type's full rule.

    Args:
        ground: The terrain under the lift line, with the graded fills over it.
        lift_type: The lift type whose pylon parameters apply.
        places: Where along the line a pylon may stand, every profile position among them, m.
        ropes: Each stretch of the line whose carriers pass over a lower lift's rope, and that rope's top at its ends.
        lanes: Each stretch of the line inside a lower lift's lane, m, which a knot bounds.
    """
    p = LIFT_PARAMS[lift_type]
    bare, boxed = _exits(ground=ground, lift_type=lift_type, places=np.concatenate((places, lanes.ravel())))
    g, terrain, exits = _cleared(bare=bare, exits=boxed, lift_type=lift_type)
    anchors = _anchors(ground=g, exits=exits, lift_type=lift_type, along=places, lanes=lanes)
    grid = _Grid(ground=g, anchors=anchors, heights=np.arange(lowest_pylon(lift_type=lift_type), p.pylon_height + 1.0))
    rule = _Rule(
        lift_type=lift_type,
        clearance=p.clearance,
        exits=exits,
        steep=True,
        terrain=terrain,
        relaxed=np.zeros(g.knot_s.size - 1, dtype=np.bool_),
        relaxed_clearance=p.clearance,
        ropes=ropes,
        rope_clearance=p.clearance,
    )
    return grid, rule


def _solution(*, grid: _Grid, layout: tuple[Ints, Ints], full: bool) -> PylonSolution:
    """A layout's pylons: their heights, every attachment height and position, and whether it keeps the clearance."""
    path, height = layout
    return PylonSolution(
        height=grid.heights[height[1:-1]],
        attach_z=grid.attach(k=path, h=height),
        attach_s=grid.anchors.x[path],
        full=full,
    )
