# Copyright (c) 2026 Michael Medek
"""Lift lines that cross in plan: which passes over the other, the order their layouts are made in, and the obstacle.

Owner rule: where two lift lines cross, the one whose rope runs higher there, each on its own layout, carries its
carriers over the other's rope and carriers by its type's clearance. The lift it passes over is laid out first, so it
clears that lift's final rope: over the stretch of its lane over the other's lane, the top of the other's rope under
each cross-section of its lane, and none of its pylons in the other's lane.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

import numpy as np

from skicore.constants import STATION_PLAN
from skicore.geo import F64, crossing_pairs, frame_for, line_shares
from skicore.lifts import LiftGeometry, Passes, cable_heights


@dataclass(frozen=True, eq=False)
class Crossing:
    """Two lift lines crossing in plan between their stations: the one passing over, the one under it, and where."""

    over: str  # the lift whose rope runs higher at the crossing, each on its own layout
    under: str  # the lift it passes over
    at_over: float  # where they cross, as the share of the higher line from its bottom station
    at_under: float  # the same place as the share of the lower line


def lift_crossings(*, geos: Mapping[str, LiftGeometry]) -> tuple[Crossing, ...]:
    """Every pair of lift lines crossing in plan strictly between their stations, the higher rope there over the other.

    Lines that meet at a station never cross; of two ropes equally high at a crossing the lift first in id order passes
    over the other.

    Args:
        geos: Every lift as laid out on its own, by lift id.
    """
    ids = sorted(geos)
    ends = np.asarray([np.vstack([geos[k].bottom[:2], geos[k].top[:2]]) for k in ids]).reshape(-1, 2)
    xy = frame_for(lonlat=ends).xy_of(lonlat=ends).reshape(-1, 2, 2)
    i, j = crossing_pairs(a0=xy[:, 0], a1=xy[:, 1], b0=xy[:, 0], b1=xy[:, 1])
    once = i < j
    return tuple(
        _crossing(geos=geos, ids=(ids[a], ids[b])) for a, b in zip(i[once].tolist(), j[once].tolist(), strict=True)
    )


def _crossing(*, geos: Mapping[str, LiftGeometry], ids: tuple[str, str]) -> Crossing:
    """Where two crossing lift lines cross, measured in the frame of their own four stations.

    A frame of the two lines alone keeps the crossing exactly as it was through every edit elsewhere in the design, so
    the layout of the lift passing over stays memoised.

    Args:
        geos: Every lift as laid out on its own, by lift id.
        ids: The two lifts, in id order.
    """
    a, b = ids
    start, r, q, w = _lines(first=geos[a], second=geos[b])
    t, u = line_shares(p=start, r=r, q=q, w=w)
    return _ordered(geos=geos, ids=ids, shares=(float(t), float(u)))


def _lines(*, first: LiftGeometry, second: LiftGeometry) -> tuple[F64, F64, F64, F64]:
    """Two lift lines in the frame of their four stations: each bottom station and its way to its top station, m.

    A frame of the two lines alone keeps their crossing exactly as it is through every edit elsewhere in the design.
    """
    ends = np.vstack([first.bottom[:2], first.top[:2], second.bottom[:2], second.top[:2]])
    xy = frame_for(lonlat=ends).xy_of(lonlat=ends)
    return xy[0], xy[1] - xy[0], xy[2], xy[3] - xy[2]


def _ordered(*, geos: Mapping[str, LiftGeometry], ids: tuple[str, str], shares: tuple[float, float]) -> Crossing:
    """A crossing of two lifts, the one whose rope runs higher there passing over, the first of equal ones.

    Args:
        geos: Every lift as laid out on its own, by lift id.
        ids: The two lifts, in id order.
        shares: Where they cross, as the share of each line from its bottom station.
    """
    (a, b), (ta, ub) = ids, shares
    za = float(cable_heights(geo=geos[a], at=np.asarray([ta * geos[a].length])).item(0))
    zb = float(cable_heights(geo=geos[b], at=np.asarray([ub * geos[b].length])).item(0))
    first_over = za >= zb
    if first_over:
        return Crossing(over=a, under=b, at_over=ta, at_under=ub)
    elif not first_over:
        return Crossing(over=b, under=a, at_over=ub, at_under=ta)
    else:
        assert_never(first_over)


def laying_order(*, crossings: Sequence[Crossing]) -> list[str]:
    """The lifts that pass over another, each after every lift it passes over that passes over another too.

    Straight lines can close a cycle of crossings; it is broken at the lift waiting on the fewest others, of equal ones
    the first in id order, which clears the ropes it passes over as they stand then.

    Args:
        crossings: Every crossing of the design's lift lines.
    """
    overs = {c.over for c in crossings}
    waits = {k: {c.under for c in crossings if c.over == k and c.under in overs} for k in sorted(overs)}
    order: list[str] = []
    while waits:
        nxt = min(waits, key=lambda k: (len(waits[k]), k))
        order.append(nxt)
        del waits[nxt]
        for left in waits.values():
            left.discard(nxt)
    return order


def crossing_covers(*, lift_id: str, crossings: Sequence[Crossing], geos: Mapping[str, LiftGeometry]) -> Passes:
    """The obstacles under a lift's line where it passes over other lifts, their ropes as they stand now.

    A lane is its line widened either side by its station plan's half width, which holds its ropes and its widest
    carrier; the other's carriers hang below its rope, so the rope is the top this lift's carriers clear, the highest
    the other's rope stands under each cross-section of this lane, and none of this lift's pylons stands in its lane.

    Args:
        lift_id: The lift passing over.
        crossings: Every crossing of the design's lift lines.
        geos: Every lift by id, each lift it passes over laid out as it stands now.
    """
    own = [_passes(over=geos[lift_id], under=geos[c.under], c=c) for c in crossings if c.over == lift_id]
    return Passes(
        ropes=np.vstack([np.zeros((0, 4)), *(p.ropes for p in own)]),
        lanes=np.vstack([np.zeros((0, 2)), *(p.lanes for p in own)]),
    )


@dataclass(frozen=True, eq=False)
class _Across:
    """Two crossing lines in the frame of their four stations: each line's length and the other's axes on its own.

    With u and n each line's unit direction and left normal, the higher line's axes read on the lower line's: alpha
    = u_h . u_l, beta = n_h . u_l along it and gamma = u_h . n_l, delta = n_h . n_l across it.
    """

    length: float  # the higher line's length in this frame, m
    alpha: float
    beta: float
    gamma: float
    delta: float


def _across(*, over: LiftGeometry, under: LiftGeometry) -> _Across:
    """The two lines' axes on each other, in the frame of their four stations as the crossing is measured."""
    _, r, _, w = _lines(first=over, second=under)
    length = float(np.hypot(*r))
    u_h, u_l = r / length, w / np.hypot(*w)
    n_h, n_l = np.asarray([-u_h[1], u_h[0]]), np.asarray([-u_l[1], u_l[0]])
    return _Across(
        length=length,
        alpha=float(u_h @ u_l),
        beta=float(n_h @ u_l),
        gamma=float(u_h @ n_l),
        delta=float(n_h @ n_l),
    )


def _passes(*, over: LiftGeometry, under: LiftGeometry, c: Crossing) -> Passes:
    """Where one lift's line passes over another's lane, and the other rope's top under its carriers, exactly.

    The higher lane's cross-section a metres past the crossing, its points t across it, lies on the lower line at
    a alpha + t beta and off it by a gamma + t delta, so it covers the lower lane within (w_l + w_h |alpha|) / |gamma|
    of the crossing, and over its stretch of the lower lane the lower rope stands highest at an end or at a cable
    vertex. Both ends move linearly with a between the knees where a bound changes, so the top is convex between those
    and the places where an end passes a vertex, and the line through its values there bounds it from above.

    Args:
        over: The higher lift.
        under: The lower lift, laid out as it stands now.
        c: Where they cross.
    """
    g = _across(over=over, under=under)
    half, other = STATION_PLAN[over.lift_type].half, STATION_PLAN[under.lift_type].half
    sin = abs(g.gamma)
    reach = (other + half * abs(g.alpha)) / sin
    knees = np.asarray([(side * other - edge * half * g.delta) / g.gamma for side in (-1, 1) for edge in (-1, 1)])
    a = np.unique(np.clip(np.concatenate(([-reach, reach], knees)), -reach, reach))
    lo, hi = _under_section(a=a, g=g, half=half, other=other)
    vertices = under.along - c.at_under * under.length
    a = np.unique(np.concatenate((a, _passing(a=a, ends=lo, at=vertices), _passing(a=a, ends=hi, at=vertices))))
    lo, hi = _under_section(a=a, g=g, half=half, other=other)
    top = _rope_top(geo=under, lo=c.at_under * under.length + lo, hi=c.at_under * under.length + hi)
    t = c.at_over + a / g.length
    lane = c.at_over + np.asarray([[-other, other]]) / (sin * g.length)
    return Passes(ropes=np.column_stack((t[:-1], t[1:], top[:-1], top[1:])), lanes=lane)


def _under_section(*, a: F64, g: _Across, half: float, other: float) -> tuple[F64, F64]:
    """The stretch of the lower line under the higher lane's cross-section a metres past the crossing, m.

    Its points t across, |t| <= w_h, that lie in the lower lane, |a gamma + t delta| <= w_l, form one interval; on a
    line square to the other the lane bound holds throughout the covering stretch.
    """
    square = not ((g.delta > 0.0) | (g.delta < 0.0))
    if square:
        t_lo, t_hi = np.full(a.size, -half), np.full(a.size, half)
    elif not square:
        bounds = np.sort(np.column_stack(((-other - a * g.gamma) / g.delta, (other - a * g.gamma) / g.delta)), axis=1)
        t_lo, t_hi = np.maximum(bounds[:, 0], -half), np.minimum(bounds[:, 1], half)
    else:
        assert_never(square)
    ends = np.sort(np.column_stack((a * g.alpha + t_lo * g.beta, a * g.alpha + t_hi * g.beta)), axis=1)
    return ends[:, 0], ends[:, 1]


def _passing(*, a: F64, ends: F64, at: F64) -> F64:
    """Where an end that moves linearly between the given places passes any of the given points, m past the crossing.

    Args:
        a: The places, ascending, m.
        ends: The end at each place, m.
        at: The points, m.
    """
    d = ends[None, :] - at[:, None]
    flips = d[:, :-1] * d[:, 1:] < 0.0
    k, i = np.nonzero(flips)
    share = d[k, i] / (d[k, i] - d[k, i + 1])
    return np.asarray(a[i] + share * (a[i + 1] - a[i]))


def _rope_top(*, geo: LiftGeometry, lo: F64, hi: F64) -> F64:
    """The highest a lift's rope stands over each stretch [lo, hi] along it, held to its line, m.

    Between two neighbouring cable vertices the rope is one convex catenary piece or straight, highest at an end, so
    the highest is at an end of the stretch or at a vertex inside it.

    Args:
        geo: The lift.
        lo: Where each stretch starts, m from the bottom station.
        hi: Where each ends, m.
    """
    a, b = np.clip(lo, 0.0, geo.length), np.clip(hi, 0.0, geo.length)
    ends = np.maximum(cable_heights(geo=geo, at=a), cable_heights(geo=geo, at=b))
    vertex = cable_heights(geo=geo, at=geo.along)
    inside = (geo.along[None, :] > a[:, None]) & (geo.along[None, :] < b[:, None])
    return np.asarray(np.maximum(ends, np.max(np.where(inside, vertex[None, :], -np.inf), axis=1)))
