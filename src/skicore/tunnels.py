# Copyright (c) 2026 Michael Medek
"""Ski tunnels: the stretches of a mapped run that pass through the rock, found from the mapped line and the terrain.

A skier carrying cruise speed glides over a rise of its head plus the height noise at most, so a mapped segment whose
terrain rises above its higher end by more cannot lie on the surface: the mapper drew it straight through a tunnel. The
tunnel reaches out to the portals, the vertices where the line comes out of the rock, and its floor runs straight
between them at their grade, level across.
"""

from dataclasses import dataclass
from typing import assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.constants import STITCH_TOL_M
from skicore.errors import ContractError
from skicore.geo import F64, LocalFrame, frame_for
from skicore.glide import CRUISE_HEAD_M
from skicore.junctions import starts
from skicore.polyline import LineMeasure, cumulative_length, drape, on_floor, points_to_polyline, segment_lengths
from skicore.terrain import DemWindow

Mask = NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class Tunnel:
    """One tunnel of a mapped run: its mapped line from portal to portal in skiing order and the portals' heights."""

    line: F64  # (k, 2) lon, lat
    z: F64  # (2,) the terrain heights at the entry and the exit portal, m
    length: float  # m along the line


def rise_bound(*, eps: float) -> float:
    """The most a run's terrain rises above a segment's higher end on the surface: the cruise head plus the noise, m.

    Args:
        eps: The terrain's height noise, m.
    """
    return CRUISE_HEAD_M + eps


def find_tunnels(*, lonlat: F64, window: DemWindow, eps: float, step: float) -> tuple[Tunnel, ...]:
    """The tunnels of a mapped run line in its skiing direction; import and learning share this one rule.

    A segment whose terrain rises above its higher end by more than the bound is inside the rock; the tunnel grows over
    each neighbouring vertex while the vertex at its end stands more than the bound above the straight grade from the
    next vertex out to its other end, so every vertex inside stands so. Vertices within the data build's stitch
    tolerance of the one before are one point of the line.

    Args:
        lonlat: The mapped line, (n, 2) lon, lat, in skiing order.
        window: The terrain window it lies in.
        eps: The terrain's height noise, m.
        step: The terrain sampling step along a segment, m: half the DEM cell.

    Returns:
        The tunnels in skiing order, none for a run on the surface.

    Raises:
        ContractError: Terrain is missing under the line.
    """
    frame = frame_for(lonlat=lonlat)
    xy = frame.xy_of(lonlat=lonlat)
    keep = np.concatenate(([True], segment_lengths(xy=xy) > STITCH_TOL_M))
    xy = xy[keep]
    z = drape(frame=frame, window=window, xy=xy)
    rise = _segment_rises(frame=frame, window=window, xy=xy, z=z, step=step)
    known = bool(np.isfinite(rise).all() and np.isfinite(z).all())
    if not known:
        msg = "terrain is missing under a mapped run line"
        raise ContractError(msg)
    elif known:
        s = cumulative_length(xy=xy)
        bound = rise_bound(eps=eps)
        spans = _merged(
            spans=[_grown(span=(k, k + 1), s=s, z=z, bound=bound) for k in np.flatnonzero(rise > bound).tolist()]
        )
        return tuple(
            Tunnel(line=frame.lonlat_of(xy=xy[i : j + 1]), z=z[[i, j]].copy(), length=float(s[j] - s[i]))
            for i, j in spans
        )
    else:
        assert_never(known)


def _segment_rises(*, frame: LocalFrame, window: DemWindow, xy: F64, z: F64, step: float) -> F64:
    """Per segment, the highest terrain inside it above its higher end, sampled every step from its start, m."""
    seg = segment_lengths(xy=xy)
    counts = np.maximum(np.ceil(seg / step), 1).astype(np.intp)
    first = starts(counts=counts)
    owner = np.repeat(np.arange(len(seg)), counts)
    share = (np.arange(int(counts.sum())) - np.repeat(first, counts)) / np.repeat(counts, counts)
    at = xy[owner] + share[:, None] * (xy[owner + 1] - xy[owner])
    high = np.maximum.reduceat(drape(frame=frame, window=window, xy=at), first)
    return np.asarray(high - np.maximum(z[:-1], z[1:]))


def _inside(*, s: F64, z: F64, span: tuple[int, int], bound: float) -> bool:
    """Whether every vertex strictly inside the span stands more than the bound above the straight grade across it."""
    a, b = span
    grade = np.interp(s[a + 1 : b], [s[a], s[b]], [z[a], z[b]])
    return bool(np.all(z[a + 1 : b] - grade > bound))


def _grown(*, span: tuple[int, int], s: F64, z: F64, bound: float) -> tuple[int, int]:
    """A tunnel span grown one neighbouring vertex at a time, back first, while its inside stays in the rock."""
    i, j = span
    while (back := i > 0 and _inside(s=s, z=z, span=(i - 1, j), bound=bound)) or (
        j < len(z) - 1 and _inside(s=s, z=z, span=(i, j + 1), bound=bound)
    ):
        i, j = i - int(back), j + int(not back)
    return i, j


def _merged(*, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The spans with every two that overlap joined; two that only share a portal are two tunnels."""
    out: list[tuple[int, int]] = []
    for i, j in sorted(spans):
        overlaps = bool(out) and i < out[-1][1]
        if overlaps:
            out[-1] = (out[-1][0], max(out[-1][1], j))
        elif not overlaps:
            out.append((i, j))
        else:
            assert_never(overlaps)
    return out


def floor_mask(*, xy: F64, frame: LocalFrame, tunnel: Tunnel, tol: float) -> tuple[Mask, F64]:
    """Which vertices of a line lie inside a tunnel, and the tunnel floor's height under each vertex.

    A vertex is inside where it lies within the tolerance of the tunnel's line and strictly between its portals; the
    floor runs straight from portal to portal at their grade along the tunnel's line.

    Args:
        xy: The line's vertices in the frame, (n, 2) m.
        frame: The line's local frame.
        tunnel: The tunnel.
        tol: How far a vertex on the tunnel's line can lie from it, m.

    Returns:
        The (n,) mask and the (n,) floor heights, m.
    """
    line = frame.xy_of(lonlat=tunnel.line)
    length = float(cumulative_length(xy=line)[-1])
    gap, arc = points_to_polyline(points_xy=xy, line_xy=line)
    inside = (gap <= tol) & (arc > 0.0) & (arc < length)
    return inside, np.asarray(tunnel.z[0] + (tunnel.z[1] - tunnel.z[0]) * arc / length)


def passed(*, xy: F64, frame: LocalFrame, tunnels: tuple[Tunnel, ...], tol: float) -> tuple[Tunnel, ...]:
    """The tunnels a line passes through: those with a vertex of it inside.

    Args:
        xy: The line's vertices in the frame, (n, 2) m.
        frame: The line's local frame.
        tunnels: The tunnels it may pass.
        tol: How far a vertex on a tunnel's line can lie from it, m.
    """
    return tuple(t for t in tunnels if bool(np.any(floor_mask(xy=xy, frame=frame, tunnel=t, tol=tol)[0])))


def inside_tunnels(*, xy: F64, frame: LocalFrame, tunnels: tuple[Tunnel, ...], tol: float) -> Mask:
    """Per vertex of a line, whether it lies inside one of the tunnels.

    Args:
        xy: The line's vertices in the frame, (n, 2) m.
        frame: The line's local frame.
        tunnels: The tunnels.
        tol: How far a vertex on a tunnel's line can lie from it, m.
    """
    out = np.zeros(len(xy), dtype=np.bool_)
    for t in tunnels:
        out |= floor_mask(xy=xy, frame=frame, tunnel=t, tol=tol)[0]
    return out


def through_tunnels(*, m: LineMeasure, frame: LocalFrame, tunnels: tuple[Tunnel, ...], tol: float) -> LineMeasure:
    """A line's measure with every vertex inside a tunnel on the tunnel's floor instead of the terrain over it.

    Args:
        m: The line measured on the terrain.
        frame: The line's local frame.
        tunnels: The tunnels it may pass.
        tol: How far a vertex on a tunnel's line can lie from it, m.

    Returns:
        The measure on the floors, the terrain's elsewhere: the very measure for a line through none.
    """
    through = bool(tunnels)
    if not through:
        return m
    elif through:
        inside = np.zeros(len(m.xy), dtype=np.bool_)
        z = m.z.copy()
        fall = np.zeros_like(m.xy)
        for t in tunnels:
            at, floor = floor_mask(xy=m.xy, frame=frame, tunnel=t, tol=tol)
            line = frame.xy_of(lonlat=t.line)
            axis = (line[-1] - line[0]) / float(np.hypot(*(line[-1] - line[0])))
            inside |= at
            z[at] = floor[at]
            fall[at] = axis * float(t.z[0] - t.z[1]) / t.length
        return on_floor(m=m, inside=inside, z=z, fall=fall)
    else:
        assert_never(through)
