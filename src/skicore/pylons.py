# Copyright (c) 2026 Michael Medek
"""Pylon placement, the greedy three-phase rule of the original planner.

A pylon goes at the worst clearance violation of a span, recursively; midpoint pylons go on spans longer than the
type allows; and one more clearance pass follows. The search adds pylons only where one may stand; the verdict then
checks the whole final cable against the exact bilinear terrain, so a shortfall no pylon can fix rejects the layout
instead of hiding in it or between the profile positions.

Every span is a catenary between attachment heights (stations at their station height, pylons at the type's pylon
height); one span is checked in one vectorised step, so a layout takes milliseconds.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.catenary import params
from skicore.constants import LADDER_CLEARANCE_SHARE, LADDER_SPAN_FACTOR, LIFT_PARAMS
from skicore.geo import F64
from skicore.kinds import RUNG_ORDER, LiftType, Rung


# Halving a bracket this often narrows it below the double-precision spacing of any position on a lift line.
BISECTION_STEPS: Final = 64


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


@dataclass(frozen=True, eq=False)
class PylonSolution:
    """A pylon layout on one rung of the ladder."""

    rung: Rung
    s: F64  # pylon positions along the line, m (stations excluded)
    height: F64  # pylon heights, m
    attach_z: F64  # cable attachment heights at stations and pylons, m (len = pylons + 2)
    attach_s: F64


def _limits(*, lift_type: LiftType, rung: Rung) -> tuple[float, float, float]:
    """(span_min, span_max, clearance) of a ladder rung."""
    p = LIFT_PARAMS[lift_type]
    if rung == Rung.STRICT:
        return p.span_min, p.span_max, p.clearance
    if rung == Rung.REDUCED_CLEARANCE:
        return p.span_min, p.span_max, LADDER_CLEARANCE_SHARE * p.clearance
    if rung == Rung.DOUBLED_SPAN:
        return p.span_min, LADDER_SPAN_FACTOR * p.span_max, LADDER_CLEARANCE_SHARE * p.clearance
    raise ValueError(rung)


@dataclass(frozen=True)
class _Line:
    s: F64  # profile positions, m
    ground: F64  # terrain height at each position, m
    surface: Ground  # the exact terrain between the positions
    req: F64  # required clearance at each position (ramped near the stations), m
    span_min: float
    span_max: float
    sag: float


@dataclass(frozen=True)
class _Span:
    i0: int  # profile index of the first anchor
    i1: int  # profile index of the second anchor
    z0: float  # cable attachment height at the first anchor, m
    z1: float  # cable attachment height at the second anchor, m


# A pylon head clears its own ground by construction, which the verdict on the final cable relies on.
assert all(p.pylon_height >= p.clearance for p in LIFT_PARAMS.values())

# A span holds a pylon position only when at least one profile point lies strictly between its anchors.
_MIN_INDEX_GAP = 2


def _worst(*, line: _Line, span: _Span) -> tuple[int, float]:
    """(index, violation) of the worst shortfall where a pylon may stand: the placement search, never the verdict.

    A pylon may stand at least the minimum spacing from both anchors; (-1, 0) when no such point falls short.

    Args:
        line: The profile of the lift line.
        span: The span between two anchors.

    Returns:
        The profile index of the worst shortfall and its size, m.
    """
    i0, i1 = span.i0, span.i1
    if i1 - i0 < _MIN_INDEX_GAP:
        return -1, 0.0
    idx = np.arange(i0 + 1, i1)
    a, x_m, z_c = params(
        x0=np.asarray(line.s[i0]),
        z0=np.asarray(span.z0),
        x1=np.asarray(line.s[i1]),
        z1=np.asarray(span.z1),
        sag=line.sag,
    )
    cable = z_c + a * np.cosh((line.s[idx] - x_m) / a)
    short = line.req[idx] - (cable - line.ground[idx])
    room = (line.s[idx] - line.s[i0] >= line.span_min) & (line.s[i1] - line.s[idx] >= line.span_min)
    short = np.where(room, short, -np.inf)
    k = int(np.argmax(short))
    violated = bool(short[k] > 0)
    if violated:
        return int(idx[k]), float(short[k])
    elif not violated:
        return -1, 0.0
    else:
        assert_never(violated)


def _split(*, line: _Line, span: _Span, top: F64, out: set[int]) -> None:
    """Phase 1: a pylon at the worst violation, then the same for the two spans it creates.

    Args:
        line: The profile of the lift line.
        span: The span to clear.
        top: Cable attachment height of a pylon at each profile index, m.
        out: The pylon indices found so far, extended in place.
    """
    if line.s[span.i1] - line.s[span.i0] < 2 * line.span_min:
        return
    k, _ = _worst(line=line, span=span)
    if k < 0:
        return
    out.add(k)
    _split(line=line, span=_Span(i0=span.i0, i1=k, z0=span.z0, z1=float(top[k])), top=top, out=out)
    _split(line=line, span=_Span(i0=k, i1=span.i1, z0=float(top[k]), z1=span.z1), top=top, out=out)


def _anchors(*, n: int, pylons: set[int]) -> list[int]:
    return [0, *sorted(pylons), n - 1]


def _heights(*, anchors: list[int], top: F64, ends: tuple[float, float]) -> list[float]:
    return [ends[0], *[float(top[i]) for i in anchors[1:-1]], ends[1]]


def _line(*, ground: Ground, lift_type: LiftType, rung: Rung) -> _Line:
    """The profile of a lift line with the limits of a ladder rung; the clearance ramps up from the stations.

    Args:
        ground: The terrain under the lift line.
        lift_type: The lift type whose pylon parameters apply.
        rung: The ladder rung whose limits apply.

    Returns:
        The profile.
    """
    p = LIFT_PARAMS[lift_type]
    span_min, span_max, clearance = _limits(lift_type=lift_type, rung=rung)
    length = float(ground.s[-1])
    d_station = np.minimum(ground.s, length - ground.s)
    req = p.station_height + (clearance - p.station_height) * np.minimum(1.0, d_station / span_min)
    return _Line(
        s=ground.s, ground=ground.z, surface=ground, req=req, span_min=span_min, span_max=span_max, sag=p.sag
    )


def _midpoints(*, line: _Line, pylons: set[int]) -> None:
    """Phase 2: midpoint pylons until no span is longer than the type allows.

    Args:
        line: The profile of the lift line.
        pylons: The pylon indices found so far, extended in place.
    """
    s = line.s
    n = len(s)
    for _ in range(n):
        anchors = _anchors(n=n, pylons=pylons)
        long = [(a, b) for a, b in pairwise(anchors) if s[b] - s[a] > line.span_max]
        mids = {int(np.argmin(np.abs(s[a + 1 : b] - 0.5 * (s[a] + s[b])))) + a + 1 for a, b in long if b - a > 1}
        if not mids - pylons:
            break
        pylons |= mids


@dataclass(frozen=True, eq=False)
class _Pieces:
    """The pieces of the terrain between neighbouring knots, each with the catenary of the span holding it."""

    lo: F64  # start of each piece, m
    length: F64  # length of each piece, m
    h0: F64  # terrain height at the start, m
    beta: F64  # linear coefficient of the terrain's quadratic on the piece's own share, m
    gamma: F64  # quadratic coefficient on the share, m
    a: F64  # catenary parameter of the span holding the piece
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

    def take(self, *, at: NDArray[np.intp]) -> "_Pieces":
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


def _pieces(*, surface: Ground, x: F64, a: F64, x_m: F64, z_c: F64) -> _Pieces:
    """The terrain pieces of a final cable, each with its quadratic and the catenary of its span.

    Args:
        surface: The terrain under the lift line.
        x: Positions of the stations and pylons, in order, m.
        a: Catenary parameter of each span.
        x_m: Vertex position of each span, m.
        z_c: Vertex height offset of each span, m.

    Returns:
        Every piece of non-zero length.
    """
    lo, hi = surface.knot_s[:-1], surface.knot_s[1:]
    keep = hi > lo
    h0, h1, hm = surface.knot_z[:-1][keep], surface.knot_z[1:][keep], surface.mid_z[keep]
    gamma = 2.0 * (h0 + h1 - 2.0 * hm)
    k = np.clip(np.searchsorted(x, 0.5 * (lo[keep] + hi[keep]), side="right") - 1, 0, a.size - 1)
    return _Pieces(
        lo=lo[keep],
        length=(hi - lo)[keep],
        h0=h0,
        beta=h1 - h0 - gamma,
        gamma=gamma,
        a=a[k],
        x_m=x_m[k],
        z_c=z_c[k],
    )


def _above_surface(*, surface: Ground, x: F64, a: F64, x_m: F64, z_c: F64) -> bool:
    """Whether the cable stays above the exact bilinear terrain everywhere between the stations.

    On a piece the gap is the catenary minus a quadratic, whose second derivative cosh(u) / a - 2 gamma / L^2 changes
    sign at most where cosh(u) = 2 gamma a / L^2; between those places the gap's slope is monotone, so its smallest
    value lies at a piece end or at the one root of its slope that bisection finds.

    Args:
        surface: The terrain under the lift line.
        x: Positions of the stations and pylons, in order, m.
        a: Catenary parameter of each span.
        x_m: Vertex position of each span, m.
        z_c: Vertex height offset of each span, m.

    Returns:
        Whether the gap is nowhere negative.
    """
    p = _pieces(surface=surface, x=x, a=a, x_m=x_m, z_c=z_c)
    hi = p.lo + p.length
    if bool(np.any(p.gap(x=p.lo) < 0.0)) or bool(np.any(p.gap(x=hi) < 0.0)):
        return False
    # The cable is lowest where its vertex falls on the piece, the terrain highest at an end or its concave turn.
    turn = np.where(p.gamma < 0.0, np.clip(-p.beta / np.minimum(2.0 * p.gamma, -np.finfo(np.float64).tiny), 0, 1), 0)
    terrain_max = np.maximum(np.maximum(p.h0, p.h0 + p.beta + p.gamma), p.h0 + p.beta * turn + p.gamma * turn * turn)
    lowest_cable = p.z_c + p.a * np.cosh((np.clip(p.x_m, p.lo, hi) - p.x_m) / p.a)
    open_ = np.flatnonzero(lowest_cable < terrain_max)  # the pieces the cheap bound does not clear
    if open_.size == 0:
        return True
    q = p.take(at=open_)
    q_hi = q.lo + q.length
    w = q.a * np.arccosh(np.maximum(2.0 * q.gamma * q.a / (q.length * q.length), 1.0))
    cuts = np.sort(np.column_stack((q.lo, np.clip(q.x_m - w, q.lo, q_hi), np.clip(q.x_m + w, q.lo, q_hi), q_hi)))
    r = q.take(at=np.repeat(np.arange(open_.size, dtype=np.intp), 3))
    lo, up = cuts[:, :-1].ravel(), cuts[:, 1:].ravel()
    falls = (r.gap_slope(x=lo) < 0.0) & (r.gap_slope(x=up) > 0.0)  # a minimum lies inside
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + up)
        down = r.gap_slope(x=mid) < 0.0
        lo, up = np.where(down, mid, lo), np.where(down, up, mid)
    return bool(np.all(~falls | (r.gap(x=0.5 * (lo + up)) >= 0.0)))


def _clears(*, line: _Line, anchors: list[int], z: list[float]) -> bool:
    """Whether the whole final cable holds and no span is longer than the type allows.

    Every profile point strictly inside every span counts: where a pylon could stand it needs the required clearance,
    and closer than the minimum span to an anchor (exempt from the line clearance) the cable stays above ground, as it
    does everywhere on the exact terrain between the profile points.

    Args:
        line: The profile of the lift line.
        anchors: Profile indices of the stations and pylons, in order.
        z: Cable attachment height at each anchor, m.

    Returns:
        Whether the layout holds.
    """
    at = np.asarray(anchors, dtype=np.int64)
    za = np.asarray(z, dtype=np.float64)
    x = line.s[at]
    if bool(np.any(np.diff(x) > line.span_max)):
        return False
    inner = np.setdiff1d(np.arange(at.item(0), at.item(-1) + 1), at)
    k = np.searchsorted(at, inner) - 1  # the span holding each inner point
    a, x_m, z_c = params(x0=x[:-1], z0=za[:-1], x1=x[1:], z1=za[1:], sag=line.sag)
    si = line.s[inner]
    clearance = z_c[k] + a[k] * np.cosh((si - x_m[k]) / a[k]) - line.ground[inner]
    exempt = (si - x[k] < line.span_min) | (x[k + 1] - si < line.span_min)
    return bool(np.all(clearance >= np.where(exempt, 0.0, line.req[inner]))) and _above_surface(
        surface=line.surface, x=x, a=a, x_m=x_m, z_c=z_c
    )


def place(*, ground: Ground, lift_type: LiftType, rung: Rung) -> PylonSolution | None:
    """The greedy layout on one rung.

    Args:
        ground: The terrain under the lift line.
        lift_type: The lift type whose pylon parameters apply.
        rung: The ladder rung whose limits apply.

    Returns:
        The layout, or None when the final cable still falls short of the clearance anywhere or a span stays longer
        than the type allows.
    """
    p = LIFT_PARAMS[lift_type]
    line = _line(ground=ground, lift_type=lift_type, rung=rung)
    profile_s, profile_z = ground.s, ground.z
    n = len(profile_s)
    top = profile_z + p.pylon_height
    ends = (float(profile_z[0] + p.station_height), float(profile_z[-1] + p.station_height))
    pylons: set[int] = set()
    _split(line=line, span=_Span(i0=0, i1=n - 1, z0=ends[0], z1=ends[1]), top=top, out=pylons)
    _midpoints(line=line, pylons=pylons)
    anchors = _anchors(n=n, pylons=pylons)  # phase 3: one more clearance pass over the spans phase 2 reshaped
    z = _heights(anchors=anchors, top=top, ends=ends)
    for k in range(len(anchors) - 1):
        _split(line=line, span=_Span(i0=anchors[k], i1=anchors[k + 1], z0=z[k], z1=z[k + 1]), top=top, out=pylons)
    anchors = _anchors(n=n, pylons=pylons)
    z = _heights(anchors=anchors, top=top, ends=ends)
    if not _clears(line=line, anchors=anchors, z=z):
        return None
    inner = np.asarray(anchors[1:-1], dtype=np.int64)
    return PylonSolution(
        rung=rung,
        s=profile_s[inner],
        height=np.full(inner.size, float(p.pylon_height)),
        attach_z=np.asarray(z),
        attach_s=profile_s[np.asarray(anchors, dtype=np.int64)],
    )


def place_with_ladder(*, ground: Ground, lift_type: LiftType) -> PylonSolution | None:
    """Strict, then reduced clearance, then doubled span; None when no rung has a layout.

    Args:
        ground: The terrain under the lift line.
        lift_type: The lift type whose pylon parameters apply.

    Returns:
        The layout of the first rung that has one.
    """
    for rung in RUNG_ORDER:
        sol = place(ground=ground, lift_type=lift_type, rung=rung)
        if sol is not None:
            return sol
    return None
