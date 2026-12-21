# Copyright (c) 2026 Michael Medek
"""Polyline geometry: resampling, draping, the steepest window, sinuosity, Chaikin smoothing and distances."""

from dataclasses import dataclass
from typing import assert_never

import numpy as np
from scipy.spatial import cKDTree

from skicore.constants import STEEP_LONG_M, STEEP_SHORT_M
from skicore.errors import ContractError
from skicore.geo import F64, LocalFrame, project_onto_segments
from skicore.terrain import DemWindow, elevation, gradient_at


def cumulative_length(*, xy: F64) -> F64:
    """Arc length at each vertex, starting at 0.

    Args:
        xy: Polyline vertices as (x, y) rows.

    Returns:
        The cumulative length per vertex, m.
    """
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])


def resample(*, xy: F64, step: float) -> F64:
    """Points every `step` along the line, keeping both endpoints."""
    s = cumulative_length(xy=xy)
    if s[-1] <= 0:
        return xy[[0, -1]].copy()
    n = max(int(np.ceil(s[-1] / step)), 1)
    t = np.linspace(0.0, s[-1], n + 1)
    return np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])


def resample_n(*, xy: F64, n: int) -> F64:
    """Exactly n points evenly spaced along the line."""
    s = cumulative_length(xy=xy)
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])])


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
    if s[-1] <= w:
        return float(100.0 * (z[0] - z[-1]) / s[-1])
    starts = np.concatenate([s, s - w])
    starts = starts[(starts >= 0) & (starts <= s[-1] - w)]
    return float(np.max(100.0 * (np.interp(starts, s, z) - np.interp(starts + w, s, z)) / w))


def sinuosity(*, xy: F64) -> float:
    """Length over chord; infinite for a closed line.

    Args:
        xy: Polyline vertices as (x, y) rows.

    Returns:
        The sinuosity.
    """
    chord = float(np.hypot(*(xy[-1] - xy[0])))
    length = float(cumulative_length(xy=xy)[-1])
    open_line = chord > 0
    if open_line:
        return length / chord
    elif not open_line:
        return float("inf")
    else:
        assert_never(open_line)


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
    """Distance from each point to the polyline and the arc length of its nearest point on it."""
    d, t, seg_len = project_onto_segments(points_xy=points_xy[:, None, :], a=line_xy[None, :-1], b=line_xy[None, 1:])
    k = np.argmin(d, axis=1)
    s0 = cumulative_length(xy=line_xy)
    rows = np.arange(len(points_xy))
    return d[rows, k], s0[k] + t[rows, k] * seg_len[0, k]


def mean_deviation(*, line_xy: F64, ref_xy: F64) -> float:
    """Mean distance of the line's vertices to the reference polyline."""
    d, _ = points_to_polyline(points_xy=line_xy, line_xy=ref_xy)
    return float(np.mean(d))


def hausdorff(*, a: F64, b: F64) -> float:
    """Symmetric Hausdorff distance between two point sets (vertices of densely resampled lines)."""
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    return float(max(np.max(da), np.max(db)))


def project_point(*, xy: F64, p: F64) -> tuple[float, float]:
    """(distance, arc length) of the nearest point on the polyline to p."""
    d, s = points_to_polyline(points_xy=p[None, :], line_xy=xy)
    return float(d[0]), float(s[0])


@dataclass(frozen=True, eq=False)
class LineMeasure:
    """A draped line with its along-grade, cross-slope and the windowed statistics."""

    xy: F64
    z: F64
    s: F64
    grade: F64  # along-grade per segment, % (positive downhill)
    steepness: F64  # terrain steepness per vertex, %
    cross: F64  # cross-slope per vertex, %
    fall_bearing: F64  # per vertex, degrees
    length: float
    drop: float
    uphill: float  # cumulative climb, m
    steep100: float
    steep300: float
    sinuosity: float


def measure(*, window: DemWindow, frame: LocalFrame, xy: F64, gradient_h: float) -> LineMeasure:
    """Measure a planar line on the terrain (NaN terrain is a contract violation for a line that must exist)."""
    z = drape(frame=frame, window=window, xy=xy)
    gx, gy = gradient_at(window=window, frame=frame, xy=xy, h=gradient_h)
    if not (np.isfinite(z).all() and np.isfinite(gx).all() and np.isfinite(gy).all()):
        msg = "terrain is missing under a line that must lie on known terrain"
        raise ContractError(msg)
    s = cumulative_length(xy=xy)
    ds = np.diff(s)
    dz = np.diff(z)
    with np.errstate(divide="ignore", invalid="ignore"):
        grade = np.where(ds > 0, -100.0 * dz / ds, 0.0)
    d = np.diff(xy, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    u = np.where(seg[:, None] > 0, d / np.maximum(seg, 1e-12)[:, None], 0.0)
    if len(u) > 0:
        uv = np.vstack([u, u[-1:]])
    elif len(u) == 0:
        uv = np.zeros((1, 2))
    else:
        msg = "unreachable: a line has segments or not"
        raise ValueError(msg)
    steep = 100.0 * np.hypot(gx, gy)
    g_v = -100.0 * (gx * uv[:, 0] + gy * uv[:, 1])
    return LineMeasure(
        xy=xy,
        z=z,
        s=s,
        grade=np.asarray(grade),
        steepness=np.asarray(steep),
        cross=np.asarray(np.sqrt(np.maximum(steep**2 - g_v**2, 0.0))),
        fall_bearing=np.asarray(np.mod(np.degrees(np.arctan2(-gx, -gy)), 360.0)),
        length=float(s[-1]),
        drop=float(z[0] - z[-1]),
        uphill=float(np.sum(np.maximum(dz, 0.0))),
        steep100=steepest_window(s=s, z=z, w=STEEP_SHORT_M),
        steep300=steepest_window(s=s, z=z, w=STEEP_LONG_M),
        sinuosity=sinuosity(xy=xy),
    )
