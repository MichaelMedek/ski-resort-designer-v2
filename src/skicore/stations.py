# Copyright (c) 2026 Michael Medek
"""Station placement: every station moved from its node clear of every other by the least motion, and its platform.

Two stations' protected boxes that overlap are parted along the line through their centres by the least displacement
along it that parts them, shared equally, each station moving only sideways or forward into its own lift's line;
neighbouring platforms too close for a bank share one level.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls

from skicore.constants import BANK_SLOPE, STATION_PLAN, STATION_TOUCH_M, StationPlan
from skicore.geo import F64, LocalFrame, frame_for
from skicore.lifts import LiftGeometry, crossed


def station_end(*, geo: LiftGeometry, top: bool) -> tuple[float, float, float]:
    """Where a station stands on its lift's line: its distance from the bottom, the way into the line, its terrain."""
    if top:
        return geo.length, -1.0, geo.top.item(2)
    elif not top:
        return 0.0, 1.0, geo.bottom.item(2)
    else:
        assert_never(top)


def station_axis(*, geo: LiftGeometry, top: bool, frame: LocalFrame) -> tuple[F64, F64]:
    """A station's point at its line's end and the unit direction from it into the line, in a frame, m."""
    plan = STATION_PLAN[geo.lift_type]
    s0, inward, _ground = station_end(geo=geo, top=top)
    xy = frame.xy_of(lonlat=geo.cable)
    station = xy[np.argmin(np.abs(geo.along - s0))]
    ahead = np.asarray([np.interp(s0 + inward * min(plan.front, geo.length), geo.along, xy[:, k]) for k in (0, 1)])
    return station, (ahead - station) / np.hypot(*(ahead - station))


def _left(*, d: F64) -> F64:
    """The unit direction square to the left of a unit direction."""
    return np.asarray([-d[1], d[0]])


def station_footprint(*, at: F64, d: F64, plan: StationPlan, shift: tuple[float, float]) -> F64:
    """A station plan's four corners, moved by a shift forward into its line and to its left from the point at, m."""
    across = _left(d=d)
    return np.asarray(
        [
            at + (along + shift[0]) * d + (side * plan.half + shift[1]) * across
            for along in (-plan.back, plan.front)
            for side in (-1, 1)
        ]
    )


def protected_box(*, geo: LiftGeometry, top: bool) -> StationPlan:
    """A station's protected box as a plan: its plan stretched along its line to its fixed 30 degree box, as wide."""
    plan = STATION_PLAN[geo.lift_type]
    return plan._replace(front=max(plan.front, geo.boxes[int(top)]))


def station_plan(*, geo: LiftGeometry, top: bool, frame: LocalFrame) -> F64:
    """The four corners of a built lift's station plan at its line's end, in a frame, m."""
    at, d = station_axis(geo=geo, top=top, frame=frame)
    return station_footprint(at=at, d=d, plan=STATION_PLAN[geo.lift_type], shift=(0.0, 0.0))


def _deep(*, a: F64, b: F64) -> NDArray[np.bool_]:
    """Per pair of rectangles (p, 4, 2) whether they overlap beyond touching: no edge normal parts them (W SAT)."""
    edges = np.concatenate([a[:, 1:3] - a[:, :1], b[:, 1:3] - b[:, :1]], axis=1)
    unit = edges / np.linalg.norm(edges, axis=2, keepdims=True)
    on_a = np.einsum("pkd,pcd->pkc", unit, a)
    on_b = np.einsum("pkd,pcd->pkc", unit, b)
    into_b = on_a.min(axis=2) < on_b.max(axis=2) - STATION_TOUCH_M
    into_a = on_b.min(axis=2) < on_a.max(axis=2) - STATION_TOUCH_M
    return np.asarray(np.all(into_b & into_a, axis=1))


def plans_overlap(*, a: F64, b: F64) -> bool:
    """Whether two rectangles overlap by more than touching: no edge direction of either separates them (W SAT)."""
    return bool(_deep(a=a[None], b=b[None]).item(0))


def plan_gap(*, a: F64, b: F64) -> float:
    """The horizontal gap between two station plans, 0 where they overlap or touch, m."""
    overlap = plans_overlap(a=a, b=b)
    if overlap:
        return 0.0
    elif not overlap:
        # Round each plan in order, its corners as station_footprint lists them.
        ring = [0, 1, 3, 2]
        return min(
            _point_segment(p=p, s0=q[ring[k]], s1=q[ring[(k + 1) % len(ring)]])
            for p_set, q in ((a, b), (b, a))
            for p in p_set
            for k in range(len(ring))
        )
    else:
        assert_never(overlap)


def _point_segment(*, p: F64, s0: F64, s1: F64) -> float:
    """The distance from a point to a segment, m."""
    d = s1 - s0
    t = float(np.clip((p - s0) @ d / (d @ d), 0.0, 1.0))
    return float(np.hypot(*(s0 + t * d - p)))


def lifts_frame(*, geos: Mapping[str, LiftGeometry]) -> LocalFrame:
    """One frame holding every lift's line; a design with lifts has at least one."""
    return frame_for(lonlat=np.vstack([g.cable[:, :2] for g in geos.values()]))


@dataclass(frozen=True, eq=False)
class _Boxes:
    """Every station's protected box in one frame, by lift id and each lift's bottom first."""

    keys: list[tuple[str, bool]]
    corners: F64  # (n, 4, 2), in the order station_footprint lists them, m
    axis: F64  # (n, 2), the unit direction from each station into its own lift's line
    lift: NDArray[np.intp]  # (n,), which lift each station belongs to

    @property
    def centre(self) -> F64:
        """Each box's centre, (n, 2), m."""
        return np.asarray(self.corners.mean(axis=1))


def _boxes(*, geos: Mapping[str, LiftGeometry]) -> _Boxes:
    """Every station's protected box at its node, in key order, so nothing depends on the order lifts are given in."""
    frame = lifts_frame(geos=geos)
    keys = [(lift_id, top) for lift_id in sorted(geos) for top in (False, True)]
    axes = [station_axis(geo=geos[lift_id], top=top, frame=frame) for lift_id, top in keys]
    corners = [
        station_footprint(at=at, d=d, plan=protected_box(geo=geos[lift_id], top=top), shift=(0.0, 0.0))
        for (at, d), (lift_id, top) in zip(axes, keys, strict=True)
    ]
    return _Boxes(
        keys=keys,
        corners=np.asarray(corners),
        axis=np.asarray([d for _at, d in axes]),
        lift=np.repeat(np.arange(len(geos)), 2),
    )


def _overlaps(*, boxes: _Boxes, motion: F64) -> list[tuple[int, int]]:
    """Every pair of stations of different lifts whose boxes, moved by their motions, overlap, in key order."""
    corners = boxes.corners + motion[:, None, :]
    centre = corners.mean(axis=1)
    radius = np.linalg.norm(corners - centre[:, None, :], axis=2).max(axis=1)
    # Two boxes whose enclosing circles part overlap nowhere; only the rest are tested edge by edge.
    reach = np.linalg.norm(centre[:, None, :] - centre[None, :, :], axis=2) < radius[:, None] + radius[None, :]
    i, j = np.nonzero(np.triu(reach & (boxes.lift[:, None] != boxes.lift[None, :]), k=1))
    deep = _deep(a=corners[i], b=corners[j])
    return list(zip(i[deep].tolist(), j[deep].tolist(), strict=True))


def _direction(*, boxes: _Boxes, pair: tuple[int, int]) -> F64:
    """The unit direction the pair's first station parts from its second: the nearest the line through their centres.

    Owner rule: each station moves only sideways or forward into its own lift's line, never back, so the first moves
    relative to the second within the cone of the directions r with r . d_i >= 0 and r . d_j <= 0. Inside the cone
    that is the line through the centres itself, else the cone's edge nearest it, square to one station's axis.
    """
    i, j = pair
    di, dj = boxes.axis[i], boxes.axis[j]
    v = boxes.centre[i] - boxes.centre[j]
    size = float(np.hypot(*v))
    inside = bool(size > 0.0 and float(v @ di) >= 0.0 and float(v @ dj) <= 0.0)
    if inside:
        return np.asarray(v / size)
    elif not inside:
        ni, nj = _left(d=di), _left(d=dj)
        edges = np.vstack(
            [e for e in (ni, -ni) if float(e @ dj) <= 0.0] + [e for e in (nj, -nj) if float(e @ di) >= 0.0]
        )
        return np.asarray(edges[int(np.argmax(edges @ v))])
    else:
        assert_never(inside)


def _exit(*, a: F64, b: F64, e: F64) -> float:
    """The least distance rectangle a moves along the unit direction e, relative to rectangle b, until the two part, m.

    They part once an edge normal k of either separates them (W SAT); e advances along k at the rate e . k, so where
    that rate is positive k separates them after the overlap of their extents on k divided by the rate.
    """
    edges = np.vstack([a[1:3] - a[:1], b[1:3] - b[:1]])
    unit = edges / np.linalg.norm(edges, axis=1, keepdims=True)
    normals = np.vstack([unit, -unit])
    rate = normals @ e
    ahead = rate > 0.0
    need = (b @ normals.T).max(axis=0) - (a @ normals.T).min(axis=0)
    return float(np.min(need[ahead] / rate[ahead]))


def _bound(*, boxes: _Boxes, motion: F64, pair: tuple[int, int]) -> float:
    """How far the pair's first station must have moved from its second along their direction to part them, m.

    Measured from where both stand moved: their motion apart along the direction so far plus the least further motion
    along it that parts their moved boxes.
    """
    i, j = pair
    e = _direction(boxes=boxes, pair=pair)
    moved = float((motion[i] - motion[j]) @ e)
    return moved + _exit(a=boxes.corners[i] + motion[i], b=boxes.corners[j] + motion[j], e=e)


def _least_distance(*, rows: F64, need: F64) -> F64:
    """The least-norm x with rows @ x >= need, by least distance programming through NNLS (W Lawson and Hanson 1974).

    The NNLS fit of the last unit vector by the rows' transpose stacked over the need leaves a residual whose leading
    part, divided by minus its last entry, is x; an x breaking a row means none holds them all, which the stations'
    cones never allow.
    """
    fit = np.vstack([rows.T, need[None, :]])
    unit = np.zeros(fit.shape[0])
    unit[-1] = 1.0
    weights, _ = nnls(fit, unit)
    residual = fit @ weights - unit
    x = -residual[:-1] / residual[-1]
    holds = bool(np.all(rows @ x >= need - STATION_TOUCH_M))
    if holds:
        return np.asarray(x)
    elif not holds:
        msg = "unreachable: moving every station far enough forward or sideways parts every pair"
        raise ValueError(msg)
    else:
        assert_never(holds)


def _solved(*, boxes: _Boxes, bounds: Mapping[tuple[int, int], float]) -> F64:
    """Every station's motion of the least total square: each forward or sideways, each pair parted by its bound.

    Args:
        boxes: Every station's protected box.
        bounds: Per pair of stations how far its first must move from its second along their direction, m.

    Returns:
        Each station's motion in the boxes' frame, (n, 2), m; none for a station of no pair.
    """
    pairs = sorted(bounds)
    moving = sorted({k for pair in pairs for k in pair})
    column = {k: c for c, k in enumerate(moving)}
    rows = np.zeros((len(pairs) + len(moving), 2 * len(moving)))
    for r, (i, j) in enumerate(pairs):
        e = _direction(boxes=boxes, pair=(i, j))
        rows[r, 2 * column[i] : 2 * column[i] + 2] = e
        rows[r, 2 * column[j] : 2 * column[j] + 2] = -e
    for c, k in enumerate(moving):
        rows[len(pairs) + c, 2 * c : 2 * c + 2] = boxes.axis[k]
    need = np.concatenate([np.asarray([bounds[p] for p in pairs]), np.zeros(len(moving))])
    motion = np.zeros_like(boxes.axis)
    motion[moving] = _least_distance(rows=rows, need=need).reshape(-1, 2)
    return motion


def station_shifts(*, geos: Mapping[str, LiftGeometry]) -> dict[tuple[str, bool], tuple[float, float]]:
    """How far each station moves from its node, forward into its own line or aside, so no two protected boxes overlap.

    Owner rule: every pair of overlapping boxes of two lifts is parted along the line through their centres by the
    least displacement along it that parts them, shared equally, each station moving only sideways or forward into its
    own lift's line, never back; where that line would move one back, along the nearest direction moving neither back.

    Several pairs take the least total square of motion parting each by its displacement; a pair left or made
    overlapping raises its displacement and all are solved again. Each round raises one by more than the resolution and
    none passes the pair's overlap along its direction, so the rounds end; the least motion is unique, so no order
    matters.

    Args:
        geos: Every lift built between its nodes, by lift id; at least one.

    Returns:
        Per (lift id, whether the top station) the move forward into its line and to its left, m.
    """
    boxes = _boxes(geos=geos)
    bounds: dict[tuple[int, int], float] = {}
    motion = np.zeros_like(boxes.axis)
    over = _overlaps(boxes=boxes, motion=motion)
    while over:
        bounds |= {pair: _bound(boxes=boxes, motion=motion, pair=pair) for pair in over}
        motion = _solved(boxes=boxes, bounds=bounds)
        over = _overlaps(boxes=boxes, motion=motion)
    return {
        key: (float(motion[k] @ boxes.axis[k]), float(motion[k] @ _left(d=boxes.axis[k])))
        for k, key in enumerate(boxes.keys)
    }


def stepped_ends(*, geo: LiftGeometry, shifts: tuple[tuple[float, float], tuple[float, float]]) -> tuple[F64, F64]:
    """A lift's bottom and top (lon, lat) moved from its nodes by its stations' shifts."""
    frame = frame_for(lonlat=geo.cable[:, :2])
    ends: list[F64] = []
    for top, (forward, left) in ((False, shifts[0]), (True, shifts[1])):
        at, d = station_axis(geo=geo, top=top, frame=frame)
        ends.append(frame.lonlat_of(xy=(at + forward * d + left * _left(d=d))[None])[0])
    return ends[0], ends[1]


def station_levels(*, geos: Mapping[str, LiftGeometry]) -> dict[str, tuple[float, float]]:
    """The level of every station's platform: its terrain, unless a neighbour's platform at the same end is too close.

    Two top or two bottom platforms whose gap holds no norm bank between their levels share one level: the highest of
    their tops, so a skier skis out of every top, and the lowest of their bottoms, so a skier skis into every bottom.
    Sharing spreads over chains of such neighbours until no two platforms of different levels conflict.

    Args:
        geos: Every lift built where its stations stand, by lift id; at least one.

    Returns:
        Per lift id its bottom and its top platform's level, m.
    """
    keys = [(lift_id, top) for lift_id in geos for top in (False, True)]
    frame = lifts_frame(geos=geos)
    level = _shared_levels(
        plans=[station_plan(geo=geos[lift_id], top=top, frame=frame) for lift_id, top in keys],
        ground=np.asarray([station_end(geo=geos[lift_id], top=top)[2] for lift_id, top in keys]),
        tops=np.asarray([top for _lift_id, top in keys], dtype=np.bool_),
    )
    return {lift_id: (level.item(2 * k), level.item(2 * k + 1)) for k, lift_id in enumerate(geos)}


def _shared_levels(*, plans: list[F64], ground: F64, tops: NDArray[np.bool_]) -> F64:
    """The platform levels of stations, neighbours at the same end too close for a bank sharing their extreme level.

    Args:
        plans: Each station's plan corners in one frame, m.
        ground: Each station's terrain, m.
        tops: Whether each is a top station.
    """
    group = np.arange(ground.size)
    level = ground.copy()
    centres = np.asarray([p.mean(axis=0) for p in plans])
    radii = np.asarray([float(np.max(np.hypot(*(p - p.mean(axis=0)).T))) for p in plans])
    # Two plans whose enclosing circles hold a bank between them hold one between the plans too.
    far = np.hypot(*(centres[:, None] - centres[None]).transpose(2, 0, 1)) - radii[:, None] - radii[None]
    same_end = tops[:, None] == tops[None]
    merged = True
    while merged:
        dz = np.abs(level[:, None] - level[None])
        near = (far < dz / BANK_SLOPE) & same_end & (group[:, None] != group[None])
        pairs = [
            (i, j)
            for i, j in zip(*np.nonzero(np.triu(near)), strict=True)
            if plan_gap(a=plans[i], b=plans[j]) < dz[i, j] / BANK_SLOPE
        ]
        merged = bool(pairs)
        for i, j in pairs:
            group[group == group[j]] = group[i]
        for g in np.unique(group):
            members = group == g
            level[members] = np.where(tops[members], ground[members].max(), ground[members].min())
    return level


def station_covers(*, geos: Mapping[str, LiftGeometry], levels: Mapping[str, tuple[float, float]]) -> dict[str, F64]:
    """Per lift the other lifts' stations its cable must clear: each plan's corners (lon, lat) and its top's height.

    Args:
        geos: Every lift built where its stations stand, by lift id; at least one.
        levels: Each lift's bottom and top platform level, m.

    Returns:
        Per lift id the stations of other lifts its line crosses, (k, 9): four corners' lon and lat, then the top's
        height, m.
    """
    frame = lifts_frame(geos=geos)
    rows = {
        lift_id: np.asarray(
            [
                [
                    *frame.lonlat_of(xy=station_plan(geo=geo, top=top, frame=frame)).ravel().tolist(),
                    levels[lift_id][int(top)] + STATION_PLAN[geo.lift_type].top,
                ]
                for top in (False, True)
            ]
        )
        for lift_id, geo in geos.items()
    }
    out: dict[str, F64] = {}
    for lift_id, geo in geos.items():
        others = np.vstack([np.zeros((0, 9)), *(r for other, r in rows.items() if other != lift_id)])
        out[lift_id] = others[crossed(a=geo.bottom[:2], b=geo.top[:2], covers=others)]
    return out
