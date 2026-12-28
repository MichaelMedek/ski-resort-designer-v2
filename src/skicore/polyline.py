# Copyright (c) 2026 Michael Medek
"""Polyline geometry: resampling, draping, the steepest window, Chaikin smoothing and distances."""

from dataclasses import dataclass
from functools import cached_property
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from skicore.constants import PERCENT, STEEP_LONG_M, STEEP_SHORT_M
from skicore.errors import ContractError
from skicore.geo import F64, TINY, LocalFrame, project_onto_segments, row_blocks
from skicore.terrain import DemWindow, along_cross, elevation, fall_bearing, gradient_of, gradient_ring

PROJECTION_ARRAYS: Final = 8  # point-by-segment float64 values one projected point holds: offsets, projections, results


def segment_lengths(*, xy: F64) -> F64:
    """The length of each segment of a polyline.

    Args:
        xy: Polyline vertices as (x, y) rows.

    Returns:
        The (n - 1,) segment lengths, m.
    """
    d = xy[1:] - xy[:-1]
    return np.asarray(np.hypot(d[:, 0], d[:, 1]))


def cumulative_length(*, xy: F64) -> F64:
    """Arc length at each vertex, starting at 0.

    Args:
        xy: Polyline vertices as (x, y) rows.

    Returns:
        The cumulative length per vertex, m.
    """
    seg = segment_lengths(xy=xy)
    out = np.zeros(seg.size + 1, dtype=np.float64)
    np.cumsum(seg, out=out[1:])
    return out


def distinct_points(*, lonlat: F64) -> F64:
    """The (lon, lat) rows of a drawn line without its consecutive repeats, as a click held still leaves them."""
    raw: F64 = np.asarray(lonlat, dtype=np.float64).reshape(-1, 2)
    out: F64 = raw[np.concatenate([[True], np.any(np.diff(raw, axis=0) != 0, axis=1)])]
    return out


def points_at(*, xy: F64, arc: F64, at: F64) -> F64:
    """The points of a line at arc lengths along it, every coordinate column interpolated, (k, columns).

    Args:
        xy: The line's vertices, (n, columns).
        arc: Their arc lengths, increasing.
        at: The arc lengths of the points.
    """
    return np.column_stack([np.interp(at, arc, xy[:, k]) for k in range(xy.shape[1])])


def resample(*, xy: F64, step: float) -> F64:
    """Points every `step` along the line, keeping both endpoints."""
    s = cumulative_length(xy=xy)
    if s[-1] <= 0:
        return xy[[0, -1]].copy()
    elif not s[-1] <= 0:
        n = max(int(np.ceil(s[-1] / step)), 1)
        return points_at(xy=xy, arc=s, at=np.linspace(0.0, s[-1], n + 1))
    else:
        msg = "unreachable: a line has length or not"
        raise ValueError(msg)


def resample_n(*, xy: F64, n: int) -> F64:
    """Exactly n points evenly spaced along the line."""
    s = cumulative_length(xy=xy)
    return points_at(xy=xy, arc=s, at=np.linspace(0.0, s[-1], n))


def drape(*, frame: LocalFrame, window: DemWindow, xy: F64) -> F64:
    """Terrain height under each point (NaN outside the window).

    Args:
        frame: The local frame of the points.
        window: The terrain window.
        xy: Points as (x, y) rows in the frame.

    Returns:
        The heights, m.
    """
    lon, lat = frame.to_lonlat(x=xy[:, 0], y=xy[:, 1])
    return elevation(window=window, lon=lon, lat=lat)


def steepest_window(*, s: F64, z: F64, w: float) -> float:
    """Exact max over s0 of 100 (z(s0) - z(s0 + w)) / w; a line shorter than w uses its whole length.

    The drop is piecewise linear in s0 with breaks where the window's start or end meets a vertex, so the maximum
    lies at one of those starts.
    """
    if s[-1] <= 0:
        return 0.0
    elif s[-1] <= w:
        return float(PERCENT * (z[0] - z[-1]) / s[-1])
    elif not s[-1] <= w:
        starts = np.concatenate([s, s - w])
        starts = starts[(starts >= 0) & (starts <= s[-1] - w)]
        return float(np.max(PERCENT * (np.interp(starts, s, z) - np.interp(starts + w, s, z)) / w))
    else:
        msg = "unreachable: a line is longer than the window or not"
        raise ValueError(msg)


def chaikin(*, xy: F64, passes: int) -> F64:
    """Chaikin corner cutting with the endpoints kept."""
    out = xy
    for _ in range(passes):
        p, q = out[:-1], out[1:]
        cut = np.empty((2 * len(p), 2))
        cut[0::2] = 0.75 * p + 0.25 * q
        cut[1::2] = 0.25 * p + 0.75 * q
        out = np.vstack([out[:1], cut, out[-1:]])
    return out


def points_to_polyline(*, points_xy: F64, line_xy: F64) -> tuple[F64, F64]:
    """Distance from each point to the polyline and the arc length of its nearest point on it.

    The points are projected in blocks, so the point-by-segment arrays stay within the planning array bound. An arc
    takes the very segment lengths the line's arc lengths sum, so it never lies beyond the line's end.
    """
    seg = segment_lengths(xy=line_xy)
    s0 = cumulative_length(xy=line_xy)
    a, b = line_xy[None, :-1], line_xy[None, 1:]
    dist = np.empty(len(points_xy))
    arc = np.empty(len(points_xy))
    # One block holds about this many point-by-segment arrays at once: the offsets, projections and the results.
    for blk in row_blocks(rows=len(points_xy), values_per_row=PROJECTION_ARRAYS * (len(line_xy) - 1)):
        d, t = project_onto_segments(points_xy=points_xy[blk, None, :], a=a, b=b)
        k = np.argmin(d, axis=1)
        rows = np.arange(len(k))
        dist[blk] = d[rows, k]
        arc[blk] = s0[k] + t[rows, k] * seg[k]
    return dist, arc


def mean_deviation(*, line_xy: F64, ref_xy: F64) -> float:
    """Mean distance of the line's vertices to the reference polyline."""
    d, _ = points_to_polyline(points_xy=line_xy, line_xy=ref_xy)
    return float(np.mean(d))


def hausdorff(*, a: F64, b: F64) -> float:
    """Symmetric Hausdorff distance between two point sets (vertices of densely resampled lines)."""
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    return float(max(np.max(da), np.max(db)))


@dataclass(frozen=True, eq=False)
class LineMeasure:
    """A draped line with its along-grade, cross-slope and the windowed statistics."""

    xy: F64
    z: F64
    s: F64
    grade: F64  # along-grade per segment, % (positive downhill)
    steepness: F64  # terrain steepness per vertex, %
    cross: F64  # cross-slope per vertex, %
    bend: F64  # the terrain's curvature across the line per vertex, 1/m: negative on a crest, positive in a gully
    fall_bearing: F64  # per vertex, degrees

    @property
    def length(self) -> float:
        """The line's length in plan, m."""
        return float(self.s[-1])

    @property
    def drop(self) -> float:
        """The height its first vertex lies above its last, m."""
        return float(self.z[0] - self.z[-1])

    @cached_property
    def steep100(self) -> float:
        """The steepest grade over the short window, %."""
        return steepest_window(s=self.s, z=self.z, w=STEEP_SHORT_M)

    @cached_property
    def steep300(self) -> float:
        """The steepest grade over the long window, %."""
        return steepest_window(s=self.s, z=self.z, w=STEEP_LONG_M)


def sub_measure(*, m: LineMeasure, start: int, end: int) -> LineMeasure:
    """The measure of the stretch of a measured line between two of its vertices, from the same draped values.

    Args:
        m: The measured line.
        start: The stretch's first vertex.
        end: Its last vertex, after the first.

    Returns:
        The stretch's measure, its distance along it counted from its first vertex.
    """
    return LineMeasure(
        xy=m.xy[start : end + 1],
        z=m.z[start : end + 1],
        s=m.s[start : end + 1] - m.s[start],
        grade=m.grade[start:end],
        steepness=m.steepness[start : end + 1],
        cross=m.cross[start : end + 1],
        bend=m.bend[start : end + 1],
        fall_bearing=m.fall_bearing[start : end + 1],
    )


def measure(*, window: DemWindow, frame: LocalFrame, xy: F64, gradient_h: float) -> LineMeasure:
    """Measure a planar line on the terrain (NaN terrain is a contract violation for a line that must exist).

    The line, its gradient ring and its two sides across are read from the terrain in one pass.
    """
    n, h = len(xy), gradient_h
    across = h * _normals(xy=xy)
    heights = drape(frame=frame, window=window, xy=np.vstack((xy, gradient_ring(xy=xy, h=h), xy + across, xy - across)))
    z = heights[:n]
    gx, gy = gradient_of(z=heights[n : 5 * n], h=h)
    # The curvature across the line, the second difference over the gradient step either side: to the second order the
    # terrain across it is z + c x / 100 + k x^2 / 2, a crest bending down to both sides (k < 0), a gully up.
    bend = np.asarray((heights[5 * n : 6 * n] + heights[6 * n :] - 2.0 * z) / (h * h))
    known = bool(np.isfinite(z).all() and np.isfinite(gx).all() and np.isfinite(gy).all() and np.isfinite(bend).all())
    if not known:
        msg = "terrain is missing under a line that must lie on known terrain"
        raise ContractError(msg)
    elif known:
        return _measured(xy=xy, z=z, gx=gx, gy=gy, bend=bend)
    else:
        assert_never(known)


def _normals(*, xy: F64) -> F64:
    """The unit normal of a line at each vertex, from its segment directions, the last vertex taking the last one's."""
    uv = _directions(xy=xy)
    return np.column_stack((-uv[:, 1], uv[:, 0]))


def _directions(*, xy: F64) -> F64:
    """The unit direction of a line at each vertex, its segment's, the last vertex taking the last segment's."""
    d = np.diff(xy, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    u = np.where(seg[:, None] > 0, d / np.maximum(seg, TINY)[:, None], 0.0)
    if len(u) > 0:
        return np.vstack([u, u[-1:]])
    elif len(u) == 0:
        return np.zeros((1, 2))
    else:
        msg = "unreachable: a line has segments or not"
        raise ValueError(msg)


def _measured(*, xy: F64, z: F64, gx: F64, gy: F64, bend: F64) -> LineMeasure:
    """The measures of a line draped on known terrain, from its elevations and terrain gradients."""
    s = cumulative_length(xy=xy)
    uv = _directions(xy=xy)
    _, cross = along_cross(gx=gx, gy=gy, ux=uv[:, 0], uy=uv[:, 1])
    return LineMeasure(
        xy=xy,
        z=z,
        s=s,
        grade=_grades(s=s, z=z),
        steepness=np.asarray(PERCENT * np.hypot(gx, gy)),
        cross=cross,
        bend=bend,
        fall_bearing=fall_bearing(gx=gx, gy=gy),
    )


def _grades(*, s: F64, z: F64) -> F64:
    """The along-grade of each segment of a line, %, positive downhill; a segment without length has none."""
    ds = np.diff(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(ds > 0, -PERCENT * np.diff(z) / ds, 0.0))


def on_floor(*, m: LineMeasure, inside: NDArray[np.bool_], z: F64, fall: F64) -> LineMeasure:
    """A line's measure with its vertices inside a built floor at the floor's heights instead of the terrain's.

    A floor lies level across, so it has no cross-slope or bend there, and it falls along its axis at its own grade.

    Args:
        m: The line measured on the terrain.
        inside: Per vertex, whether it lies on the floor.
        z: Per vertex, the floor's height, m; read only inside.
        fall: Per vertex, the floor's fall per metre along its axis as (x, y) rows; read only inside.
    """
    heights = np.where(inside, z, m.z)
    gx, gy = -fall[:, 0], -fall[:, 1]
    return LineMeasure(
        xy=m.xy,
        z=heights,
        s=m.s,
        grade=_grades(s=m.s, z=heights),
        steepness=np.where(inside, PERCENT * np.hypot(gx, gy), m.steepness),
        cross=np.where(inside, 0.0, m.cross),
        bend=np.where(inside, 0.0, m.bend),
        fall_bearing=np.where(inside, fall_bearing(gx=gx, gy=gy), m.fall_bearing),
    )
