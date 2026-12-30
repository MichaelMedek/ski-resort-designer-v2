# Copyright (c) 2026 Michael Medek
"""Local metric frame, bearings and polygon tests (vectorised)."""

import hashlib
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Final, TypeAliasType, TypeVar, assert_never, cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from skicore.constants import METRES_PER_DEG, PLAN_ARRAY_BYTES
from skicore.kinds import COMPASS_ORDER

# `TypeAliasType` instead of a plain assignment: under mypy's no-Any gate a bare `NDArray[...]` value is an expression
# whose type object carries numpy's Any-typed constructor, while a declared alias is a pure type.
F64 = TypeAliasType("F64", NDArray[np.float64])
Arr = TypeAliasType("Arr", NDArray[np.bool_])
K = TypeVar("K")
V = TypeVar("V")

# Floor of a squared length or a length (m², m): a zero-length segment or direction projects onto its one point
# instead of dividing by zero.
TINY: float = 1e-12
# The longest stretch float rounding leaves where two lines only touch at one point, m: a point, not a stretch.
_POINT_M: float = 1e-6
# CHOICE architecture: the bytes of the content digest that keys the memos of pure line geometry, far beyond any
# count of lines one session compares.
_KEY_BYTES: Final = 16


def content_key(*, arrays: tuple[F64, ...]) -> bytes:
    """A digest of arrays' sizes and float values, equal for equal content whatever arrays hold it.

    Args:
        arrays: The arrays, in a fixed order.
    """
    h = hashlib.blake2b(digest_size=_KEY_BYTES)
    for a in arrays:
        h.update(a.size.to_bytes(_KEY_BYTES))
        h.update(np.ascontiguousarray(a, dtype=np.float64))
    return h.digest()


def memoized(*, table: dict[K, V], key: K, make: Callable[[], V]) -> V:
    """The table's value at the key, made and kept on its first use."""
    known = key in table
    if known:
        return table[key]
    elif not known:
        table[key] = make()
        return table[key]
    else:
        assert_never(known)


def lon_scale(*, lat: F64) -> F64:
    """Metres per degree of longitude at each latitude: the east scale of the equirectangular frame there.

    Args:
        lat: Latitudes in degrees.
    """
    return np.asarray(METRES_PER_DEG * np.cos(np.radians(lat)), dtype=np.float64)


@dataclass(frozen=True)
class LocalFrame:
    """Equirectangular frame around (lon0, lat0): x east and y north in metres."""

    lon0: float
    lat0: float

    @cached_property
    def kx(self) -> float:
        """Metres per degree of longitude at the frame's latitude."""
        return float(lon_scale(lat=np.asarray(self.lat0)))

    def to_lonlat(self, *, x: F64, y: F64) -> tuple[F64, F64]:
        """Unproject frame coordinates back to degrees.

        Args:
            x: East coordinates in metres.
            y: North coordinates in metres.
        """
        return self.lon0 + np.asarray(x) / self.kx, self.lat0 + np.asarray(y) / METRES_PER_DEG

    def xy_of(self, *, lonlat: F64) -> F64:
        """Project an (n, 2) lon/lat array into the frame.

        Args:
            lonlat: Points as (lon, lat) rows in degrees.

        Returns:
            The points as (x, y) rows in metres.
        """
        return np.asarray((lonlat[:, :2] - (self.lon0, self.lat0)) * (self.kx, METRES_PER_DEG), dtype=np.float64)

    def lonlat_of(self, *, xy: F64) -> F64:
        """Unproject an (n, 2) frame array to degrees.

        Args:
            xy: Points as (x, y) rows in metres.

        Returns:
            The points as (lon, lat) rows in degrees.
        """
        return np.asarray((self.lon0, self.lat0) + xy[:, :2] / (self.kx, METRES_PER_DEG), dtype=np.float64)


def frame_for(*, lonlat: F64) -> LocalFrame:
    """A frame centred on the bounding box of the given points.

    Args:
        lonlat: Points as (lon, lat) rows in degrees.
    """
    lo: F64 = np.minimum.reduce(lonlat, axis=0)
    hi: F64 = np.maximum.reduce(lonlat, axis=0)
    return LocalFrame(lon0=float((lo.item(0) + hi.item(0)) / 2), lat0=float((lo.item(1) + hi.item(1)) / 2))


def row_blocks(*, rows: int, values_per_row: int) -> "list[slice[int, int, None]]":
    """Blocks of rows whose float64 arrays of values_per_row values per row stay within the planning array bound.

    Args:
        rows: The number of rows.
        values_per_row: The float64 values one row holds across the arrays a block builds at once, at least 1.

    Returns:
        The row slices, in order, covering every row once.
    """
    step = max(1, PLAN_ARRAY_BYTES // (np.dtype(np.float64).itemsize * values_per_row))
    return [slice(k, min(k + step, rows)) for k in range(0, rows, step)]


def pair_distance(*, a: F64, b: F64) -> F64:
    """The distance of each point pair in the equirectangular frame at the pair's own mean latitude.

    It depends on the two points alone, so loading terrain or resorts elsewhere never changes it.

    Args:
        a: (n, 2) lon/lat of the first points.
        b: (n, 2) lon/lat of the second points.

    Returns:
        The distances, m.
    """
    kx = lon_scale(lat=0.5 * (a[:, 1] + b[:, 1]))
    return np.asarray(np.hypot((a[:, 0] - b[:, 0]) * kx, (a[:, 1] - b[:, 1]) * METRES_PER_DEG))


def _edge_x(*, a: tuple[F64, F64], b: tuple[F64, F64], y: F64) -> F64:
    """The x at which each polygon edge a -> b, given by its end coordinates (x, y), crosses the height y."""
    return np.asarray(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))


def points_in_polygon(*, points_xy: F64, polygon_xy: F64) -> Arr:
    """Crossing-number test for many points.

    Args:
        points_xy: Points as (x, y) rows.
        polygon_xy: Polygon vertices as (x, y) rows, implicitly closed.
    """
    px, py = points_xy[:, 0][:, None], points_xy[:, 1][:, None]
    ax, ay = polygon_xy[:, 0][None, :], polygon_xy[:, 1][None, :]
    bx, by = np.roll(polygon_xy[:, 0], -1)[None, :], np.roll(polygon_xy[:, 1], -1)[None, :]
    straddle: Arr = (ay > py) != (by > py)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = _edge_x(a=(ax, ay), b=(bx, by), y=py)
    crossings = straddle & (px < x_cross)
    counts: NDArray[np.intp] = np.count_nonzero(crossings, axis=1)
    parity: NDArray[np.intp] = counts % 2
    inside: Arr = parity == 1
    return np.asarray(inside)


def cross2(*, u: F64, v: F64) -> F64:
    """The planar cross product u x v of 2-D vectors, broadcast over the leading axes (np.cross drops 2-D vectors).

    Args:
        u: First vectors, (..., 2).
        v: Second vectors, (..., 2).

    Returns:
        The signed areas of the parallelograms: positive when v turns left of u.
    """
    return np.asarray(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])


def orient(*, p: F64, q: F64, r: F64) -> F64:
    """Twice the signed area of the triangles (p, q, r), broadcast over the leading axes.

    Args:
        p: First vertices, (..., 2).
        q: Second vertices, (..., 2).
        r: Third vertices, (..., 2).

    Returns:
        The doubled signed areas: positive when r lies left of p -> q.
    """
    return cross2(u=q - p, v=r - p)


def line_shares(*, p: F64, r: F64, q: F64, w: F64) -> tuple[F64, F64]:
    """Where the lines p + t r and q + u w meet, as t and u, broadcast over the leading axes.

    Args:
        p: Points of the first lines, (..., 2).
        r: Their directions, (..., 2).
        q: Points of the second lines, (..., 2).
        w: Their directions, (..., 2).

    Returns:
        The shares t along r and u along w; not finite where the lines are parallel.
    """
    den, d = cross2(u=r, v=w), q - p
    with np.errstate(divide="ignore", invalid="ignore"):  # parallel lines have no share
        return cross2(u=d, v=w) / den, cross2(u=d, v=r) / den


def segments_cross(*, a0: F64, a1: F64, b0: F64, b1: F64) -> Arr:
    """Whether segments a and b cross properly, broadcast over the leading axes: the exact orientation test.

    Args:
        a0: Start points of the segments a, (..., 2).
        a1: End points of the segments a, (..., 2).
        b0: Start points of the segments b, (..., 2).
        b1: End points of the segments b, (..., 2).
    """
    d1, d2 = orient(p=b0, q=b1, r=a0), orient(p=b0, q=b1, r=a1)
    d3, d4 = orient(p=a0, q=a1, r=b0), orient(p=a0, q=a1, r=b1)
    return np.asarray((d1 * d2 < 0) & (d3 * d4 < 0))


def segments_cross_many(*, a0: F64, a1: F64, b0: F64, b1: F64) -> Arr:
    """Proper crossing of every segment a (m, 2) with every segment b (n, 2).

    Args:
        a0: Start points of the segments a, (m, 2).
        a1: End points of the segments a, (m, 2).
        b0: Start points of the segments b, (n, 2).
        b1: End points of the segments b, (n, 2).

    Returns:
        The (m, n) crossing booleans.
    """
    return segments_cross(a0=a0[:, None, :], a1=a1[:, None, :], b0=b0[None, :, :], b1=b1[None, :, :])


def crossing_pairs(*, a0: F64, a1: F64, b0: F64, b1: F64) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Every pair of a segment a and a segment b that cross properly, in row-major order, in bounded blocks.

    The exact orientation test of segments_cross_many over blocks of the segments a, each block's arrays within the
    planning array bound, so two long lines never build one (m, n) matrix at once.

    Args:
        a0: Start points of the segments a, (m, 2).
        a1: End points of the segments a, (m, 2).
        b0: Start points of the segments b, (n, 2).
        b1: End points of the segments b, (n, 2).
    """
    # Each pair holds the four orientations and their two products at once: six values per segment b.
    blocks = row_blocks(rows=a0.shape[0], values_per_row=6 * max(b0.shape[0], 1))
    found = [np.nonzero(segments_cross_many(a0=a0[rows], a1=a1[rows], b0=b0, b1=b1)) for rows in blocks]
    i = np.concatenate(
        [np.zeros(0, dtype=np.intp), *(f[0] + rows.start for f, rows in zip(found, blocks, strict=True))]
    )
    j = np.concatenate([np.zeros(0, dtype=np.intp), *(f[1] for f in found)])
    return i.astype(np.intp), j.astype(np.intp)


def _on_segments(*, points: F64, s0: F64, s1: F64) -> Arr:
    """Whether each point lies on each closed segment, exactly: collinear and inside the segment's bounding box.

    Args:
        points: The points, (m, 2).
        s0: Start points of the segments, (n, 2).
        s1: End points of the segments, (n, 2).

    Returns:
        The (m, n) booleans.
    """
    p = points[:, None, :]
    lo, hi = np.minimum(s0, s1)[None, :, :], np.maximum(s0, s1)[None, :, :]
    in_box = np.all((p >= lo) & (p <= hi), axis=-1)
    return np.asarray((orient(p=s0[None, :, :], q=s1[None, :, :], r=p) == 0) & in_box)


def segments_meet_many(*, a0: F64, a1: F64, b0: F64, b1: F64) -> Arr:
    """Whether every closed segment a (m, 2) shares at least one point with every closed segment b (n, 2).

    Every way two segments can meet is one of two cases: a proper crossing of both interiors, or an end of one lying on
    the other, which covers touching ends, a vertex on an interior (a tangency) and collinear overlaps.

    Args:
        a0: Start points of the segments a, (m, 2).
        a1: End points of the segments a, (m, 2).
        b0: Start points of the segments b, (n, 2).
        b1: End points of the segments b, (n, 2).

    Returns:
        The (m, n) booleans.
    """
    touch = _on_segments(points=a0, s0=b0, s1=b1) | _on_segments(points=a1, s0=b0, s1=b1)
    touch |= (_on_segments(points=b0, s0=a0, s1=a1) | _on_segments(points=b1, s0=a0, s1=a1)).T
    return np.asarray(segments_cross_many(a0=a0, a1=a1, b0=b0, b1=b1) | touch)


def polyline_inside_polygon(*, line_xy: F64, polygon_xy: F64) -> bool:
    """Whether a polyline lies strictly inside a polygon: never on or beyond its boundary.

    A connected line that starts strictly inside stays inside exactly when it meets the boundary nowhere, so the test
    is the first vertex's crossing number (off the boundary) plus no segment meeting any edge in any way.

    Args:
        line_xy: Polyline vertices as (x, y) rows, at least one.
        polygon_xy: Polygon vertices as (x, y) rows, implicitly closed.
    """
    edges0, edges1 = polygon_xy, np.roll(polygon_xy, -1, axis=0)
    return (
        not _on_segments(points=line_xy, s0=edges0, s1=edges1).any()
        and bool(points_in_polygon(points_xy=line_xy[:1], polygon_xy=polygon_xy).item(0))
        and not bool(segments_meet_many(a0=line_xy[:-1], a1=line_xy[1:], b0=edges0, b1=edges1).any())
    )


def segment_inside_polygon(*, a: F64, b: F64, polygon_xy: F64) -> bool:
    """Whether a segment lies strictly inside a polygon: never on or beyond its boundary.

    Args:
        a: Segment start (x, y).
        b: Segment end (x, y).
        polygon_xy: Polygon vertices as (x, y) rows, implicitly closed.
    """
    return polyline_inside_polygon(line_xy=np.vstack((a, b)), polygon_xy=polygon_xy)


def polygon_mask(*, polygon_xy: F64, x: F64, y: F64) -> Arr:
    """Inside mask of a regular grid with cell-centre coordinates x (nx,) and y (ny,), by scanlines.

    The crossing-number test counts the edge crossings of a row at or left of each x: every crossing counts from its
    first cell on, so the crossings of all rows fall into their first cells at once and a running sum counts them.

    Args:
        polygon_xy: Polygon vertices as (x, y) rows, implicitly closed.
        x: Cell-centre x coordinates, (nx,), ascending.
        y: Cell-centre y coordinates, (ny,).
    """
    ax, ay = polygon_xy[:, 0], polygon_xy[:, 1]
    bx, by = np.roll(ax, -1), np.roll(ay, -1)
    straddles: Arr = (ay[None, :] > y[:, None]) != (by[None, :] > y[:, None])  # per row, the edges it crosses
    row, edge = np.nonzero(straddles)
    xc = _edge_x(a=(ax[edge], ay[edge]), b=(bx[edge], by[edge]), y=y[row])
    first = np.searchsorted(x, xc, side="left")  # the first cell at or right of each crossing; nx beyond the last
    width = len(x) + 1
    counts = np.bincount(row * width + first, minlength=len(y) * width).reshape(len(y), width)
    parity: NDArray[np.intp] = np.cumsum(counts, axis=1)[:, :-1] % 2
    mask: Arr = parity == 1
    return mask


def line_segments(*, lines: list[F64]) -> tuple[F64, F64, NDArray[np.intp]]:
    """Every segment of many lines at once: their starts, their ends and the line each belongs to.

    Args:
        lines: Each line's (x, y) vertices, in order.

    Returns:
        The (S, 2) starts, the (S, 2) ends and the (S,) index of each segment's line.
    """
    a = np.vstack([np.zeros((0, 2)), *(x[:-1] for x in lines)])
    b = np.vstack([np.zeros((0, 2)), *(x[1:] for x in lines)])
    owner = np.repeat(np.arange(len(lines), dtype=np.intp), [len(x) - 1 for x in lines])
    return a, b, owner


def ball_pairs(*, tree: cKDTree, points: F64, r: float | F64) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Every pair of a query point and a tree point within its radius, by query point and then by tree point.

    Args:
        tree: The tree of the points searched.
        points: The query points, (n, 2).
        r: The radius, one for all or one per query point.
    """
    near = cast("list[list[int]]", list(tree.query_ball_point(points, r=r, return_sorted=True)))
    counts = np.asarray([len(x) for x in near], dtype=np.intp)
    rows = np.repeat(np.arange(len(near), dtype=np.intp), counts)
    cols = np.fromiter(itertools.chain.from_iterable(near), dtype=np.intp, count=int(np.sum(counts)))
    return rows, cols


def project_onto_segments(*, points_xy: F64, a: F64, b: F64) -> tuple[F64, F64]:
    """Each point's nearest point on the segment a -> b, broadcast over the leading axes.

    The floor under the squared length only keeps the share finite; a length from it would put a point beyond a
    segment shorter than the floor's root, so a caller measuring arcs takes the segments' own lengths.

    Args:
        points_xy: Points, (..., 2).
        a: Segment starts, (..., 2).
        b: Segment ends, (..., 2).

    Returns:
        The distance and the position along the segment as a share of it.
    """
    # One array per coordinate rather than interleaved pairs: the same arithmetic in a fraction of the memory passes.
    px, py = points_xy[..., 0], points_xy[..., 1]
    ax, ay = a[..., 0], a[..., 1]
    abx, aby = b[..., 0] - ax, b[..., 1] - ay
    len2: F64 = np.maximum(abx * abx + aby * aby, TINY)  # a zero-length segment projects onto its one point
    t: F64 = np.clip(((px - ax) * abx + (py - ay) * aby) / len2, 0.0, 1.0)
    d: F64 = np.hypot(px - (ax + t * abx), py - (ay + t * aby))
    return d, t


# The float64 values one row of reach_intervals holds at once, its four segments and every intermediate, rounded up.
REACH_ROW_VALUES: Final = 64


def _empty_where(*, lo: F64, hi: F64, empty: Arr) -> tuple[F64, F64]:
    """The intervals with every empty one as (inf, -inf), which no minimum of lower or maximum of upper ends sees."""
    return np.where(empty, np.inf, lo), np.where(empty, -np.inf, hi)


def _disc_interval(*, p0: F64, d: F64, c: F64, r: float) -> tuple[F64, F64]:
    """The parameters t of the points p0 + t d within r of the point c: between the roots of |p0 + t d - c| = r."""
    w = p0 - c
    dd = np.sum(d * d, axis=-1)
    half = np.sum(d * w, axis=-1)
    disc = half * half - dd * (np.sum(w * w, axis=-1) - r * r)
    root = np.sqrt(np.maximum(disc, 0.0))
    return _empty_where(lo=(-half - root) / dd, hi=(-half + root) / dd, empty=disc < 0)


def _linear_interval(*, f0: F64, df: F64, lo: F64, hi: F64) -> tuple[F64, F64]:
    """The parameters t with lo <= f0 + t df <= hi; where f stays constant it holds everywhere or nowhere."""
    flat = np.abs(df) < TINY
    safe = np.where(flat, 1.0, df)
    ta, tb = (lo - f0) / safe, (hi - f0) / safe
    held = (f0 >= lo) & (f0 <= hi)
    t_lo = np.where(flat, np.where(held, -np.inf, np.inf), np.minimum(ta, tb))
    t_hi = np.where(flat, np.where(held, np.inf, -np.inf), np.maximum(ta, tb))
    return np.asarray(t_lo, dtype=np.float64), np.asarray(t_hi, dtype=np.float64)


def _band_interval(*, p0: F64, d: F64, q0: F64, q1: F64, r: float) -> tuple[F64, F64]:
    """The parameters t of the points p0 + t d within r of the segment q square to it: along q and at most r aside."""
    e = q1 - q0
    length = np.hypot(e[:, 0], e[:, 1])
    u, off = e / length[:, None], p0 - q0
    a_lo, a_hi = _linear_interval(
        f0=np.sum(off * u, axis=-1), df=np.sum(d * u, axis=-1), lo=np.zeros(len(d)), hi=length
    )
    c_lo, c_hi = _linear_interval(
        f0=cross2(u=u, v=off), df=cross2(u=u, v=d), lo=np.full(len(d), -r), hi=np.full(len(d), r)
    )
    lo, hi = np.maximum(a_lo, c_lo), np.minimum(a_hi, c_hi)
    return _empty_where(lo=lo, hi=hi, empty=lo > hi)


def reach_intervals(*, p0: F64, p1: F64, q0: F64, q1: F64, r: float) -> tuple[F64, F64]:
    """The part of each segment p within r of its segment q, as the interval of the share t along p, exact.

    The points within r of a segment form a capsule, which is convex, so a line meets it in one interval: the union of
    its meetings with the discs round q's ends and with the band along q.

    Args:
        p0: Starts of the segments p, (n, 2), m.
        p1: Ends of the segments p, (n, 2), each apart from its start.
        q0: Starts of the segments q, (n, 2).
        q1: Ends of the segments q, (n, 2), each apart from its start.
        r: The reach, m.

    Returns:
        The (n,) lower and upper shares, within [0, 1]; lower above upper where no part of p lies within reach.
    """
    d = p1 - p0
    band_lo, band_hi = _band_interval(p0=p0, d=d, q0=q0, q1=q1, r=r)
    s_lo, s_hi = _disc_interval(p0=p0, d=d, c=q0, r=r)
    e_lo, e_hi = _disc_interval(p0=p0, d=d, c=q1, r=r)
    lo = np.maximum(np.minimum(np.minimum(band_lo, s_lo), e_lo), 0.0)
    hi = np.minimum(np.maximum(np.maximum(band_hi, s_hi), e_hi), 1.0)
    return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)


def _foot_interval(*, u0: F64, du: F64) -> tuple[F64, F64]:
    """The parameters along p, in [0, 1], whose foot u0 + t du on q lies inside q."""
    flat = np.abs(du) < TINY  # p is perpendicular to q: its foot never moves
    safe = np.where(flat, 1.0, du)
    ta, tb = -u0 / safe, (1.0 - u0) / safe
    lo = np.where(flat, np.where((u0 >= 0) & (u0 <= 1), 0.0, 1.0), np.clip(np.minimum(ta, tb), 0.0, 1.0))
    hi = np.where(flat, 1.0, np.clip(np.maximum(ta, tb), 0.0, 1.0))
    return lo, np.maximum(hi, lo)


def _mean_abs_linear(*, f0: F64, df: F64, lo: F64, hi: F64) -> F64:
    """The mean of |f0 + df t| over t in [lo, hi], exact: one trapezoid, or two triangles where it changes sign."""
    a, b = f0 + df * lo, f0 + df * hi
    ga, gb = np.abs(a), np.abs(b)
    mean = np.where(a * b >= 0, 0.5 * (ga + gb), (ga * ga + gb * gb) / np.maximum(2.0 * (ga + gb), TINY))
    return np.asarray(mean, dtype=np.float64)


def _stretch_on(*, p0: F64, p1: F64, q0: F64, q1: F64) -> tuple[F64, F64]:
    """The part of each segment p whose perpendicular foot falls inside segment q, with its distance to q.

    The distance to q's line is linear along p, so its integral over the part is exact for straight segments.

    Returns:
        The (n,) stretch lengths and distance integrals.
    """
    dp, dq, off = p1 - p0, q1 - q0, p0 - q0
    lq2 = np.maximum(np.sum(dq * dq, axis=-1), TINY)
    lo, hi = _foot_interval(u0=np.sum(off * dq, axis=-1) / lq2, du=np.sum(dp * dq, axis=-1) / lq2)
    lq = np.sqrt(lq2)
    f0 = cross2(u=dq, v=off) / lq
    df = cross2(u=dq, v=dp) / lq
    length = (hi - lo) * np.hypot(dp[..., 0], dp[..., 1])
    return length, _mean_abs_linear(f0=f0, df=df, lo=lo, hi=hi) * length


def common_stretch_separation(*, a0: F64, a1: F64, b0: F64, b1: F64) -> tuple[F64, Arr]:
    """The mean separation of segment a and each segment b (n, 2) over their common stretch, and their direction.

    The common stretch is where each segment's perpendicular foot falls inside the other; the separation is the mean
    distance over it, infinite where empty. No angle enters: a steep crossing has a short stretch far from it.

    Args:
        a0: Start of segment a (x, y).
        a1: End of segment a (x, y).
        b0: Start points of the segments b, (n, 2).
        b1: End points of the segments b, (n, 2).

    Returns:
        The (n,) separations and whether each b runs the same way as a.
    """
    a0n, a1n = np.broadcast_to(a0, b0.shape), np.broadcast_to(a1, b0.shape)
    len_a, int_a = _stretch_on(p0=a0n, p1=a1n, q0=b0, q1=b1)
    len_b, int_b = _stretch_on(p0=b0, p1=b1, q0=a0n, q1=a1n)
    both = (len_a > _POINT_M) & (len_b > _POINT_M)  # lines that only touch at a shared end share no stretch
    sep = np.where(both, (int_a + int_b) / np.maximum(len_a + len_b, TINY), np.inf)
    same: Arr = (b1 - b0) @ (a1 - a0) > 0
    return np.asarray(sep, dtype=np.float64), np.asarray(same)


def bearing_of(*, dx: F64, dy: F64) -> F64:
    """The compass bearing of each direction (dx east, dy north): degrees clockwise from north, in [0, 360).

    Args:
        dx: East components.
        dy: North components.

    Returns:
        The bearings, degrees.
    """
    return np.asarray(np.mod(np.degrees(np.arctan2(dx, dy)), 360.0))


def compass_sector(*, bearing: F64) -> NDArray[np.intp]:
    """The compass sector of each bearing (degrees clockwise from north), in the order of the compass points.

    Args:
        bearing: Bearings in degrees.

    Returns:
        The sector index of each bearing, 0 for north.
    """
    n = len(COMPASS_ORDER)
    width = 360.0 / n
    sector: NDArray[np.intp] = np.floor(np.mod(np.asarray(bearing) + width / 2.0, 360.0) / width).astype(np.intp)
    return np.asarray(sector % n, dtype=np.intp)
