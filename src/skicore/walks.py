# Copyright (c) 2026 Michael Medek
"""Walks between places on the ground: which pairs a skier walks, which way, and no chain of walks that climbs.

The terrain decides every walk on the exact bilinear surface along its straight line, and unknown terrain is no ground
to walk on. A walk inside a station complex climbs like stairs, a gentle walk like a village street, and no chain of
the other walks climbs more than the height noise.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

from skicore.constants import COORD_STEP_M
from skicore.geo import F64, Arr
from skicore.junctions import ranks
from skicore.kinds import RunClass
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation, to_cell

Ints = NDArray[np.intp]


class WalkKind(StrEnum):
    """What kind of walk joins two places."""

    LINK = "link"  # within the link distance
    LONG = "long"  # beyond the link distance, on gentle ground only
    TRANSFER = "transfer"  # between two lift stations of one station complex


@dataclass(frozen=True, eq=False)
class Pairs:
    """Candidate walk pairs between graph nodes: the two ends, their distance and whether they make a transfer."""

    i: Ints
    j: Ints
    d: F64
    transfer: Arr  # two stations of different lifts within the link distance


@dataclass(frozen=True, eq=False)
class Walks:
    """The walkable directions of every pair, its kind, and whether it is gentle."""

    pairs: Pairs
    kind: tuple[WalkKind, ...]
    gentle: Arr  # a mean grade at most the easiest class's target
    ij: Arr
    ji: Arr


def _grid_crossings(*, x0: F64, x1: F64) -> tuple[Ints, F64]:
    """Where each line from x0 to x1 crosses an integer strictly between its ends, as a share of the line.

    Args:
        x0: Start coordinates.
        x1: End coordinates.

    Returns:
        The line of each crossing and its share along that line.
    """
    first = np.asarray(np.floor(np.minimum(x0, x1)), dtype=np.intp) + 1
    count = np.maximum(np.asarray(np.ceil(np.maximum(x0, x1)), dtype=np.intp) - first, 0)
    line = np.repeat(np.arange(x0.size, dtype=np.intp), count)
    k = first[line] + ranks(counts=count)
    return line, np.asarray((k - x0[line]) / (x1 - x0)[line])


@dataclass(frozen=True, eq=False)
class _Samples:
    """Per straight line its ends and patch-edge crossings in order: line and share of each, and each line's start."""

    line: Ints
    t: F64
    start: Ints
    count: Ints


def _line_samples(*, a: F64, b: F64) -> _Samples:
    """The ends of each line and where it crosses a patch edge: the lines through the cell centres."""
    ca, ra = to_cell(lon=a[:, 0], lat=a[:, 1])
    cb, rb = to_cell(lon=b[:, 0], lat=b[:, 1])
    lu, tu = _grid_crossings(x0=ca - 0.5, x1=cb - 0.5)
    lv, tv = _grid_crossings(x0=ra - 0.5, x1=rb - 0.5)
    n = np.arange(a.shape[0], dtype=np.intp)
    line = np.concatenate((n, n, lu, lv))
    t = np.concatenate((np.zeros(n.size), np.ones(n.size), tu, tv))
    order = np.lexsort((t, line))
    count = np.bincount(line, minlength=n.size).astype(np.intp)
    return _Samples(
        line=line[order], t=t[order], start=np.asarray(np.cumsum(count) - count, dtype=np.intp), count=count
    )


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

    The bilinear patches are the squares between neighbouring cell centres; inside one, the surface along a straight
    line is a quadratic, so between the line's ends, its patch-edge crossings and each piece's stationary point the
    terrain is monotone and no hump or dip hides.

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


def _kinds(*, transfer: Arr, far: Arr) -> tuple[WalkKind, ...]:
    out: list[WalkKind] = []
    for t, f in zip(map(bool, transfer.tolist()), map(bool, far.tolist()), strict=True):
        if t:
            out.append(WalkKind.TRANSFER)
        elif f:
            out.append(WalkKind.LONG)
        elif not f:
            out.append(WalkKind.LINK)
        else:
            assert_never(f)
    return tuple(out)


def walk_directions(*, pairs: Pairs, lonlat: F64, z: F64, window: DemWindow, rules: Rules) -> Walks:
    """Which way a skier can walk each pair on its own, before the chain bound.

    Two ends at one place are one place. A transfer climbs at most the station-transfer height on the way. Any other
    walk needs no cliff between its ends and gentle ground beyond the link distance; it rises at most the noise from
    end to end and climbs at most the noise on the way, or the station-transfer height where its mean grade is gentle,
    as a village street does.

    Args:
        pairs: The candidate pairs.
        lonlat: Every graph node's lon/lat.
        z: Every graph node's height.
        window: The loaded DEM window.
        rules: The network scales and the class grades.

    Returns:
        The walks.
    """
    hubs = rules.hubs
    known, up_ij, up_ji = ground_climbs(window=window, a=lonlat[pairs.i], b=lonlat[pairs.j])
    rise = z[pairs.j] - z[pairs.i]
    gentle = 100.0 * np.abs(rise) <= rules.runs[RunClass.NOVICE].target * pairs.d
    cliff = 100.0 * (np.abs(rise) - hubs.level_eps_m) > rules.runs[RunClass.EXPERT].cap100 * pairs.d
    far = pairs.d > hubs.link_m
    walk = ~pairs.transfer & known & ~cliff & (gentle | ~far)
    on_way = np.where(gentle, hubs.transfer_dz_m, hubs.level_eps_m)  # the climb a walk may meet on its way
    station = pairs.transfer & known
    one_place = pairs.d == 0
    ij = (station & (up_ij <= hubs.transfer_dz_m)) | (walk & (up_ij <= on_way) & (rise <= hubs.level_eps_m))
    ji = (station & (up_ji <= hubs.transfer_dz_m)) | (walk & (up_ji <= on_way) & (-rise <= hubs.level_eps_m))
    return Walks(
        pairs=pairs,
        kind=_kinds(transfer=pairs.transfer, far=far),
        gentle=np.asarray(gentle),
        ij=np.asarray(one_place | ij),
        ji=np.asarray(one_place | ji),
    )


def _spread(*, src: Ints, dst: Ints, value: F64, take_max: bool) -> F64:
    """The extreme value each component reaches along the edges src -> dst, iterated to its fixed point.

    Args:
        src: Edge tails (components).
        dst: Edge heads.
        value: The starting value per component.
        take_max: Spread the maximum backwards (what each component reaches) or the minimum forwards (what reaches it).

    Returns:
        The extreme per component.
    """
    out = value.copy()
    settled = False
    while not settled:
        new = out.copy()
        if take_max:
            np.maximum.at(new, src, out[dst])
        elif not take_max:
            np.minimum.at(new, dst, out[src])
        else:
            assert_never(take_max)
        settled = bool(np.array_equal(new, out))
        out = new
    return out


def _reach_extremes(*, u: Ints, v: Ints, z: F64) -> tuple[F64, F64]:
    """Per node, the highest node it reaches and the lowest node that reaches it along the given edges.

    Computed on the condensation: one strong component reaches all of itself.

    Args:
        u: Edge tails.
        v: Edge heads.
        z: Every node's height.

    Returns:
        The highest reachable height and the lowest reaching height of every node.
    """
    pair = np.unique(np.column_stack((u, v)).astype(np.int64), axis=0).reshape(-1, 2)
    adj = csr_array((np.ones(pair.shape[0]), (pair[:, 0], pair[:, 1])), shape=(z.size, z.size))
    n_comp, label = connected_components(adj, directed=True, connection="strong")
    hi = np.full(n_comp, -np.inf)
    lo = np.full(n_comp, np.inf)
    np.maximum.at(hi, label, z)
    np.minimum.at(lo, label, z)
    cu, cv = label[pair[:, 0]], label[pair[:, 1]]
    across = cu != cv
    hi = _spread(src=cu[across], dst=cv[across], value=hi, take_max=True)
    lo = _spread(src=cu[across], dst=cv[across], value=lo, take_max=False)
    return hi[label], lo[label]


def chain_bound(*, u: Ints, v: Ints, z: F64, free: Arr, eps: float) -> Arr:
    """The walks to keep so that no chain of walks through a bounded climbing walk climbs more than eps.

    A free walk (a transfer, a gentle walk) is kept as its own rule decided, and every bounded walk that does not
    climb is kept. A bounded walk that rises more than eps is a chain of its own that climbs too far, so it is no
    candidate. A climbing candidate u -> v is kept where, along the free walks, the walks that do not climb and the
    candidates that climb no more than it does (rises compared at the height step), the highest place v reaches and
    the lowest place that reaches u lie at most eps apart. A chain through a kept climbing walk lies entirely among the
    walks its largest bounded climbing walk was tested on, so it climbs at most eps; each walk is decided on the
    candidates alone, so the result depends on no order.

    Args:
        u: Walk starts (graph nodes).
        v: Walk ends.
        z: Every graph node's height.
        free: The walks the bound leaves as they are; every other walk is bounded.
        eps: The height noise, m.

    Returns:
        Per walk, True where it is kept.
    """
    rise = z[v] - z[u]
    flat = free | (rise <= 0)
    keep = flat.copy()
    climbing = ~flat & (rise <= eps)
    level = np.ceil(rise / COORD_STEP_M)  # rises are compared no finer than the positions resolve
    for lv in np.unique(level[climbing]).tolist():
        context = flat | (climbing & (level <= lv))
        hi, lo = _reach_extremes(u=u[context], v=v[context], z=z)
        tried = climbing & (level == lv)
        keep[tried] = hi[v[tried]] - lo[u[tried]] <= eps
    return np.asarray(keep)
