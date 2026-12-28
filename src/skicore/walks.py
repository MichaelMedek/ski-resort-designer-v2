# Copyright (c) 2026 Michael Medek
"""Walks between places on the ground: which pairs a skier walks, and which way.

A walk leads both ways over known ground without a cliff, unknown terrain being no ground, except that no direction
climbs beyond the height noise, apart from the station transfers a second pass of the graph builds where nothing else
joins two lift stations.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from skicore.constants import PERCENT
from skicore.geo import F64, Arr
from skicore.junctions import starts
from skicore.kinds import RunClass
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation, patch_edges

Ints = NDArray[np.intp]


class WalkKind(StrEnum):
    """Which rule built a walk."""

    RULE = "rule"  # the walk rule: both ways, no direction climbing beyond the height noise
    TRANSFER = "transfer"  # the second pass: a station transfer that climbs where nothing else joins the two stations


class PairEnd(StrEnum):
    """Which end of a walk pair a place is."""

    FIRST = "i"
    SECOND = "j"


@dataclass(frozen=True, eq=False)
class Pairs:
    """Candidate walk pairs between graph nodes: the two ends, their distance and whether they make a transfer."""

    i: Ints
    j: Ints
    d: F64
    transfer: Arr  # two stations of different lifts within the link distance


@dataclass(frozen=True, eq=False)
class Walks:
    """The walkable and skiable directions of every pair."""

    sound: Arr  # known ground without a cliff, where a walk may lead at all
    ij: Arr
    ji: Arr
    ski_ij: Arr  # a skier gets from i down to j at any distance: no cliff, no climb beyond the noise on the way
    ski_ji: Arr


@dataclass(frozen=True, eq=False)
class _Samples:
    """Per straight line its ends and patch-edge crossings in order: line and share of each, and each line's start."""

    line: Ints
    t: F64
    start: Ints
    count: Ints


def _line_samples(*, a: F64, b: F64) -> _Samples:
    """The ends of each line and where it crosses a patch edge: the lines through the cell centres."""
    cross, share = patch_edges(a=a, b=b)
    n = np.arange(a.shape[0], dtype=np.intp)
    line = np.concatenate((n, n, cross))
    t = np.concatenate((np.zeros(n.size), np.ones(n.size), share))
    order = np.lexsort((t, line))
    count = np.bincount(line, minlength=n.size).astype(np.intp)
    return _Samples(line=line[order], t=t[order], start=starts(counts=count), count=count)


def _turns(*, h0: F64, h_mid: F64, h1: F64) -> F64:
    """Per piece inside one patch, the height where its quadratic turns inside the piece, else its middle height.

    h(s) = h0 + beta s + gamma s^2 on the piece's own share s in [0, 1] is fixed by its ends and its middle.
    """
    gamma = 2.0 * (h0 + h1 - 2.0 * h_mid)
    beta = h1 - h0 - gamma
    with np.errstate(divide="ignore", invalid="ignore"):  # a straight piece (gamma = 0) has no stationary point
        s_star = -beta / (2.0 * gamma)
        return np.asarray(np.where((gamma != 0) & (s_star > 0) & (s_star < 1), h0 - beta * beta / (4.0 * gamma), h_mid))


def _profile(*, window: DemWindow, a: F64, b: F64) -> tuple[F64, Ints]:
    """The terrain along each straight line at every place where the bilinear surface can turn.

    Inside a bilinear patch (between neighbouring cell centres) the surface along a line is quadratic, so between the
    ends, patch-edge crossings and each piece's stationary point the terrain is monotone and no hump or dip hides.

    Args:
        window: The loaded DEM window.
        a: (n, 2) lon/lat of the first ends.
        b: (n, 2) lon/lat of the second ends.

    Returns:
        Every line's heights in order from a to b, lines one after the other, and the first height of each line.
    """
    smp = _line_samples(a=a, b=b)
    more = np.ones(smp.t.size, dtype=np.bool_)
    more[smp.start + smp.count - 1] = False
    lo = np.flatnonzero(more)  # every piece, by the sample it starts at
    at_line = np.concatenate((smp.line, smp.line[lo]))
    at_t = np.concatenate((smp.t, 0.5 * (smp.t[lo] + smp.t[lo + 1])))
    h = elevation(
        window=window,
        lon=a[at_line, 0] + at_t * (b[at_line, 0] - a[at_line, 0]),
        lat=a[at_line, 1] + at_t * (b[at_line, 1] - a[at_line, 1]),
    )
    # Each line holds its samples with one turning height between neighbours: the k-th sample of all sits at 2k minus
    # its line, the turn after it one further.
    n = smp.t.size
    out = np.empty(n + lo.size)
    out[2 * np.arange(n) - smp.line] = h[:n]
    out[2 * lo - smp.line[lo] + 1] = _turns(h0=h[lo], h_mid=h[n:], h1=h[lo + 1])
    return out, np.asarray(2 * smp.start - np.arange(smp.start.size), dtype=np.intp)


def ground_climbs(*, window: DemWindow, a: F64, b: F64) -> tuple[Arr, F64, F64]:
    """Whether the terrain between each point pair is known, and the most a walk climbs on it each way.

    Args:
        window: The loaded DEM window.
        a: (n, 2) lon/lat of the first ends.
        b: (n, 2) lon/lat of the second ends.

    Returns:
        Per pair: known terrain, the largest climb walking from a to b, and walking from b to a, m.
    """
    prof, first = _profile(window=window, a=a, b=b)
    finite = np.isfinite(prof)
    known = np.logical_and.reduceat(finite, first)
    h = np.where(finite, prof, 0.0)
    line = np.repeat(np.arange(first.size), np.diff(np.append(first, prof.size)))
    # Lowering each line below every earlier one (raising, for the maximum) restarts the running extreme at its start.
    shift = (float(np.amax(h, initial=0.0) - np.amin(h, initial=0.0)) + 1.0) * line
    low = h - shift
    high = h + shift
    up_ab = np.maximum.reduceat(low - np.minimum.accumulate(low), first)
    up_ba = np.maximum.reduceat(np.maximum.accumulate(high) - high, first)
    return np.asarray(known), np.asarray(up_ab), np.asarray(up_ba)


def _skied(*, sound: Arr, climbs: tuple[F64, F64], rise: F64, eps: float) -> tuple[Arr, Arr]:
    """Which way a skier gets down each pair at any distance: sound ground, no climb nor rise beyond the noise."""
    up_ij, up_ji = climbs
    return sound & (up_ij <= eps) & (rise <= eps), sound & (up_ji <= eps) & (-rise <= eps)


def walk_directions(*, pairs: Pairs, lonlat: F64, z: F64, window: DemWindow, rules: Rules) -> Walks:
    """Which way a skier walks each pair: both ways over known ground without a cliff, never climbing beyond the noise.

    Owner rule: a walk leads both ways, except that no direction climbs more than the height noise, so a walk between
    nodes farther apart in height leads downhill only; beyond the link distance it leads only over gentle ground, a
    mean grade at most the easiest class's target, as a skier skis down where a walk would be steeper.

    Args:
        pairs: The candidate pairs.
        lonlat: Every graph node's lon/lat.
        z: Every graph node's height.
        window: The loaded DEM window.
        rules: The link distance, the height noise and the class grades.
    """
    hubs = rules.hubs
    known, up_ij, up_ji = ground_climbs(window=window, a=lonlat[pairs.i], b=lonlat[pairs.j])
    rise = z[pairs.j] - z[pairs.i]
    sound = known & ~(PERCENT * (np.abs(rise) - hubs.level_eps_m) > rules.runs[RunClass.BLACK].cap100 * pairs.d)
    gentle = PERCENT * np.abs(rise) <= rules.runs[RunClass.BLUE].target * pairs.d
    walked = gentle | (pairs.d <= hubs.link_m)
    one_place = pairs.d == 0
    along, back = _skied(sound=sound, climbs=(up_ij, up_ji), rise=rise, eps=hubs.level_eps_m)
    return Walks(
        sound=np.asarray(sound),
        ij=np.asarray(one_place | (along & walked)),
        ji=np.asarray(one_place | (back & walked)),
        ski_ij=np.asarray(one_place | along),
        ski_ji=np.asarray(one_place | back),
    )
