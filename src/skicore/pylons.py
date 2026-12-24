# Copyright (c) 2026 Michael Medek
"""Pylon placement: the fewest pylons whose every span holds, found exactly over every place a pylon may stand.

Pylons may stand at every profile position and one minimum spacing from each station; a catenary span holds within the
spacing limits (any length between stations) when it clears the ground where a pylon could stand and the exact terrain.
"""

from dataclasses import dataclass
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.catenary import params
from skicore.constants import LIFT_PARAMS, PROFILE_MATRIX_BYTES
from skicore.geo import F64
from skicore.junctions import ranks
from skicore.kinds import LiftType

Ints = NDArray[np.intp]

# Halving a bracket this often narrows it below the double-precision spacing of any position on a lift line.
BISECTION_STEPS: Final = 64
# Pairs are judged in chunks whose per-element arrays stay below the profile memory budget.
_CHUNK_VALUES: Final = PROFILE_MATRIX_BYTES // np.dtype(np.float64).itemsize

# A pylon head clears its own ground by construction, which the verdict on the final cable relies on.
assert all(p.pylon_height >= p.clearance for p in LIFT_PARAMS.values())


@dataclass(frozen=True, eq=False)
class Ground:
    """The terrain under a lift line: its height at the profile positions and the exact bilinear surface between them.

    The knots are the profile positions and the line's patch-edge crossings; between two neighbouring knots the line
    stays inside one bilinear patch, so the height there is the quadratic through both knots and the piece's middle.
    """

    s: F64  # profile positions, m, from 0 at the bottom station
    z: F64  # terrain height at each profile position, m
    knot_s: F64  # every profile position and patch-edge crossing, ascending, m
    knot_z: F64  # terrain height at each knot, m
    mid_z: F64  # terrain height in the middle of each piece between neighbouring knots, m

    def piece(self, *, k: Ints) -> tuple[F64, F64, F64, F64, F64]:
        """Each piece's start, length and quadratic h0 + beta t + gamma t^2 on the share t along it, m."""
        lo, hi = self.knot_s[k], self.knot_s[k + 1]
        h0, h1, hm = self.knot_z[k], self.knot_z[k + 1], self.mid_z[k]
        gamma = 2.0 * (h0 + h1 - 2.0 * hm)
        return lo, hi - lo, h0, h1 - h0 - gamma, gamma


@dataclass(frozen=True, eq=False)
class PylonSolution:
    """A strict pylon layout."""

    s: F64  # pylon positions along the line, m (stations excluded)
    height: F64  # pylon heights, m
    attach_z: F64  # cable attachment heights at stations and pylons, m (len = pylons + 2)
    attach_s: F64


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
        return Ground(s=ground.s, z=ground.z, knot_s=knot_s, knot_z=knot_z, mid_z=mid_z)
    else:
        msg = "unreachable: extra knots fall inside or none"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class _Pieces:
    """Terrain pieces, each with the catenary of the span judged over it."""

    lo: F64  # start of each piece, m
    length: F64  # length of each piece, m
    h0: F64  # terrain height at the start, m
    beta: F64  # linear coefficient of the terrain's quadratic on the piece's own share, m
    gamma: F64  # quadratic coefficient on the share, m
    a: F64  # catenary parameter of the span
    x_m: F64  # its vertex position, m
    z_c: F64  # its vertex height offset, m

    def gap(self, *, x: F64) -> F64:
        """The cable's height above the terrain at positions x, one per piece, m."""
        t = (x - self.lo) / self.length
        cable = self.z_c + self.a * np.cosh((x - self.x_m) / self.a)
        return np.asarray(cable - (self.h0 + self.beta * t + self.gamma * t * t))

    def gap_slope(self, *, x: F64) -> F64:
        """The derivative of the gap at positions x, one per piece."""
        t = (x - self.lo) / self.length
        return np.asarray(np.sinh((x - self.x_m) / self.a) - (self.beta + 2.0 * self.gamma * t) / self.length)

    def take(self, *, at: Ints) -> "_Pieces":
        """The pieces at the given indices, repeated as often as named."""
        return _Pieces(
            lo=self.lo[at],
            length=self.length[at],
            h0=self.h0[at],
            beta=self.beta[at],
            gamma=self.gamma[at],
            a=self.a[at],
            x_m=self.x_m[at],
            z_c=self.z_c[at],
        )


def _bound_clears(*, p: _Pieces) -> NDArray[np.bool_]:
    """Which pieces a cheap bound clears: the cable's lowest point on the piece above the terrain's highest.

    The cable is lowest where its vertex falls on the piece, else at an end; the terrain is highest at an end or at
    the turn of a concave piece, which only a concave piece (gamma < 0) has.
    """
    hi = p.lo + p.length
    concave = p.gamma < 0.0
    turn = np.zeros(p.gamma.size)
    turn[concave] = np.clip(-p.beta[concave] / (2.0 * p.gamma[concave]), 0.0, 1.0)
    terrain_max = np.maximum(np.maximum(p.h0, p.h0 + p.beta + p.gamma), p.h0 + p.beta * turn + p.gamma * turn * turn)
    lowest_cable = p.z_c + p.a * np.cosh((np.clip(p.x_m, p.lo, hi) - p.x_m) / p.a)
    return np.asarray(lowest_cable >= terrain_max, dtype=np.bool_)


def _interior_clears(*, p: _Pieces) -> NDArray[np.bool_]:
    """Which pieces keep the gap non-negative everywhere inside, judged exactly.

    The gap (catenary minus a quadratic) changes curvature sign only where cosh(u) = 2 gamma a / L^2; split there and
    at the cuts, each part's gap slope is monotone, so bisection finds its one rising root, the inner minimum.
    """
    hi = p.lo + p.length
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


def _span_pieces(*, ground: Ground, spans: _Spans, sag: float) -> tuple[Ints, _Pieces]:
    """Every terrain piece between the anchors of every span, with the span's catenary; and the span of each."""
    a, x_m, z_c = params(x0=spans.x0, z0=spans.z0, x1=spans.x1, z1=spans.z1, sag=sag)
    counts = spans.j - spans.i
    span = np.repeat(np.arange(spans.i.size, dtype=np.intp), counts)
    k = spans.i[span] + ranks(counts=counts)
    lo, length, h0, beta, gamma = ground.piece(k=k)
    return span, _Pieces(lo=lo, length=length, h0=h0, beta=beta, gamma=gamma, a=a[span], x_m=x_m[span], z_c=z_c[span])


def _holding(*, ground: Ground, spans: _Spans, lift_type: LiftType) -> NDArray[np.bool_]:
    """Which candidate spans hold: the clearance where a pylon could stand, and the exact terrain everywhere.

    Args:
        ground: The terrain, with a knot at every anchor.
        spans: The candidate spans.
        lift_type: The lift type whose clearance, spacing and sag apply.

    Returns:
        A boolean per span.
    """
    p = LIFT_PARAMS[lift_type]
    span, pieces = _span_pieces(ground=ground, spans=spans, sag=p.sag)
    # Where a pylon could stand, the cable keeps the line clearance; the knots there are the pieces' starts.
    lo = pieces.lo
    room = (lo - spans.x0[span] >= p.span_min) & (spans.x1[span] - lo >= p.span_min)
    ok = ~room | (pieces.gap(x=lo) >= p.clearance)
    rest = np.flatnonzero(ok & ~_bound_clears(p=pieces))
    ok[rest] = _interior_clears(p=pieces.take(at=rest))
    return np.asarray(np.bincount(span[~ok], minlength=spans.i.size) == 0, dtype=np.bool_)


def _into(*, x: F64, ends: Ints, lift_type: LiftType) -> tuple[Ints, Ints]:
    """Every span the type allows into each of the given anchors, generated from their positions alone.

    The anchors are ordered, so a span's possible starts form one run before each end, found by bisection with one
    anchor of slack each way and filtered by the exact spacing rule (station to station: any length up to the longest).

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
    last = np.minimum(np.searchsorted(x, x[ends] - p.span_min, side="right") + 1, ends)
    stations = ends == m - 1
    first[stations] = 0  # the station-to-station span is allowed below the least spacing too
    counts = np.maximum(last - first, 0)
    jj = np.repeat(ends, counts)
    ii = np.repeat(first, counts) + ranks(counts=counts)
    d = x[jj] - x[ii]
    keep = ((d >= p.span_min) | ((ii == 0) & (jj == m - 1))) & (d <= p.span_max)
    return ii[keep], jj[keep]


def _holding_chunked(*, ground: Ground, cand: _Spans, lift_type: LiftType) -> NDArray[np.bool_]:
    """Which candidate spans hold, judged in chunks whose pieces stay within the profile memory budget."""
    holds = np.zeros(cand.i.size, dtype=np.bool_)
    chunk = np.cumsum(np.maximum(cand.j - cand.i, 1)) // max(_CHUNK_VALUES, 1)
    for c in np.unique(chunk).tolist():
        sel = np.flatnonzero(chunk == c)
        sub = _Spans(i=cand.i[sel], j=cand.j[sel], x0=cand.x0[sel], x1=cand.x1[sel], z0=cand.z0[sel], z1=cand.z1[sel])
        holds[sel] = _holding(ground=ground, spans=sub, lift_type=lift_type)
    return holds


@dataclass(frozen=True, eq=False)
class _Anchors:
    """The places a pylon or station may stand: their knot indices, positions and attachment heights."""

    at: Ints
    x: F64
    attach: F64


def _levels(*, ground: Ground, anchors: _Anchors, lift_type: LiftType) -> tuple[Ints, Ints, Ints] | None:
    """The fewest spans from every anchor reached to the top station, and the holding spans between levels.

    A level-by-level search back from the top station judges, in one batch per level, only the spans from unreached
    anchors into the last level, and stops at the bottom station, so only spans a layout can use are judged.

    Args:
        ground: The terrain, with a knot at every anchor.
        anchors: The anchors.
        lift_type: The lift type.

    Returns:
        Every anchor's level (-1 where not reached), and the start and end anchors of every holding span found from
        an anchor into the level below it; None when the bottom station is never reached.
    """
    m = anchors.x.size
    level = np.full(m, -1, dtype=np.intp)
    level[m - 1] = 0
    frontier = np.asarray([m - 1], dtype=np.intp)
    found_i: list[Ints] = []
    found_j: list[Ints] = []
    depth = 0
    while level[0] < 0 and frontier.size:
        ii, jj = _into(x=anchors.x, ends=frontier, lift_type=lift_type)
        fresh = level[ii] < 0
        ii, jj = ii[fresh], jj[fresh]
        cand = _Spans(
            i=anchors.at[ii],
            j=anchors.at[jj],
            x0=anchors.x[ii],
            x1=anchors.x[jj],
            z0=anchors.attach[ii],
            z1=anchors.attach[jj],
        )
        holds = _holding_chunked(ground=ground, cand=cand, lift_type=lift_type)
        found_i.append(ii[holds])
        found_j.append(jj[holds])
        frontier = np.unique(ii[holds])
        depth += 1
        level[frontier] = depth
    if level[0] < 0:
        return None
    elif level[0] >= 0:
        return level, np.concatenate(found_i), np.concatenate(found_j)
    else:
        msg = "unreachable: the bottom station is reached or not"
        raise ValueError(msg)


def _layout_path(*, level: Ints, ii: Ints, jj: Ints) -> list[int]:
    """The layout from the bottom station to the top over the fewest spans, of equal counts the longest first span.

    From each anchor the farthest anchor one level nearer the top that a holding span reaches is taken, so the first
    span is the longest any fewest-span layout starts with, then the second, and so on.
    """
    path = [0]
    while level[path[-1]] > 0:
        here = path[-1]
        nxt = jj[(ii == here) & (level[jj] == level[here] - 1)]
        path.append(int(nxt.max()))
    return path


def place(*, ground: Ground, lift_type: LiftType) -> PylonSolution | None:
    """The strict layout with the fewest pylons, or None when no layout over the places a pylon may stand holds.

    Args:
        ground: The terrain under the lift line.
        lift_type: The lift type whose pylon parameters apply.

    Returns:
        The layout, or None.
    """
    p = LIFT_PARAMS[lift_type]
    length = float(ground.s[-1])
    g = _with_knots(ground=ground, extra=np.asarray((p.span_min, length - p.span_min), dtype=np.float64))
    places = np.unique(np.concatenate((ground.s, np.asarray((p.span_min, length - p.span_min)))))
    places = places[(places >= 0.0) & (places <= length)]
    at = np.searchsorted(g.knot_s, places)
    attach = g.knot_z[at] + p.pylon_height
    attach[0], attach[-1] = g.knot_z[at[0]] + p.station_height, g.knot_z[at[-1]] + p.station_height
    found = _levels(ground=g, anchors=_Anchors(at=at, x=g.knot_s[at], attach=attach), lift_type=lift_type)
    if found is None:
        return None
    elif isinstance(found, tuple):
        chosen = np.asarray(_layout_path(level=found[0], ii=found[1], jj=found[2]), dtype=np.intp)
        return PylonSolution(
            s=places[chosen[1:-1]],
            height=np.full(chosen.size - 2, float(p.pylon_height)),
            attach_z=attach[chosen],
            attach_s=places[chosen],
        )
    else:
        assert_never(found)
