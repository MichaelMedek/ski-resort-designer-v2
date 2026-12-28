# Copyright (c) 2026 Michael Medek
"""Station placement: every station's plan stepped back behind its node clear of every other, and its platform's level.

A station whose plan overlaps one placed before steps back along its own line, its lift's line extended with it, so
the built lift ends where its station stands; neighbouring platforms too close for a bank share one level.
"""

from collections.abc import Mapping
from typing import assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.constants import BANK_SLOPE, STATION_PLAN, STATION_SHIFT_MAX_M, STATION_SHIFT_STEP_M, StationPlan
from skicore.geo import F64, LocalFrame, frame_for
from skicore.kinds import SHUTTLES, LiftType
from skicore.lifts import LiftGeometry, crossed

# Owner rule: the order stations are placed in, halls first, then bull wheels, then housings, so a housing steps back
# before a hall where a cabin docks.
_PLACING_ORDER: dict[LiftType, int] = {
    LiftType.SURFACE_LIFT: 1,
    LiftType.CHAIRLIFT: 2,
    LiftType.GONDOLA: 2,
} | dict.fromkeys(SHUTTLES, 0)
assert set(_PLACING_ORDER) == set(LiftType), "every lift type has a placing order"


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


def station_footprint(*, at: F64, d: F64, plan: StationPlan, shift: tuple[float, float]) -> F64:
    """A station plan's four corners, moved by a shift forward into its line and to its left from the point at, m."""
    across = np.asarray([-d[1], d[0]])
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


def plans_overlap(*, a: F64, b: F64) -> bool:
    """Whether two rectangles overlap by more than touching: no edge direction of either separates them (W SAT)."""
    axes = [a[1] - a[0], a[2] - a[0], b[1] - b[0], b[2] - b[0]]
    return all(
        min(a @ n.T) < max(b @ n.T) - STATION_SHIFT_STEP_M and min(b @ n.T) < max(a @ n.T) - STATION_SHIFT_STEP_M
        for n in (axis / np.hypot(*axis) for axis in axes)
    )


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


def _offsets(*, length: float) -> list[tuple[float, float]]:
    """A station's candidate shifts in the order tried: forward into its own line, then aside from it, m."""
    steps = np.arange(STATION_SHIFT_STEP_M, STATION_SHIFT_MAX_M + STATION_SHIFT_STEP_M, STATION_SHIFT_STEP_M)
    forward = [(0.0, 0.0)] + [(float(k), 0.0) for k in steps[steps < length / 3.0].tolist()]
    return forward + [(0.0, side * float(k)) for k in steps.tolist() for side in (1.0, -1.0)]


def station_shifts(*, geos: Mapping[str, LiftGeometry]) -> dict[tuple[str, bool], tuple[float, float]]:
    """How far each station moves from its node, forward into its own line or aside, so no two protected boxes overlap.

    A station's protected box is its plan stretched along its line to where its 30 degree line reaches the type's lowest
    pylon top (owner rule). Halls are placed first, then bull wheels, then hoods; each station moves into its own line
    or aside as little as clears the box of every station placed before it, so every station stands on its own lift's
    side of a shared node and two neighbours end wall to wall within one step; twin lifts along one line, which no
    forward step parts, stand side by side instead.

    Args:
        geos: Every lift built between its nodes, by lift id; at least one.

    Returns:
        Per (lift id, whether the top station) the move forward into its line and to its left, m; none where no move up
        to the largest clears, a station dragged onto another lift's line.
    """
    frame = lifts_frame(geos=geos)
    placed: list[tuple[F64, F64]] = []
    shifts: dict[tuple[str, bool], tuple[float, float]] = {}
    for lift_id, geo in sorted(geos.items(), key=lambda item: (_PLACING_ORDER[item[1].lift_type], item[0])):
        for top in (False, True):
            at, d = station_axis(geo=geo, top=top, frame=frame)
            plan = protected_box(geo=geo, top=top)
            reach = 2.0 * (plan.back + plan.front + plan.half + STATION_SHIFT_MAX_M)
            near = [box for centre, box in placed if float(np.hypot(*(centre - at))) < reach]
            clear = next(
                (
                    k
                    for k in _offsets(length=geo.length)
                    if not any(
                        plans_overlap(a=station_footprint(at=at, d=d, plan=plan, shift=k), b=box) for box in near
                    )
                ),
                (0.0, 0.0),
            )
            shifts[lift_id, top] = clear
            placed.append((at, station_footprint(at=at, d=d, plan=plan, shift=clear)))
    return shifts


def stepped_ends(*, geo: LiftGeometry, shifts: tuple[tuple[float, float], tuple[float, float]]) -> tuple[F64, F64]:
    """A lift's bottom and top (lon, lat) moved from its nodes by its stations' shifts."""
    frame = frame_for(lonlat=geo.cable[:, :2])
    ends: list[F64] = []
    for top, (forward, left) in ((False, shifts[0]), (True, shifts[1])):
        at, d = station_axis(geo=geo, top=top, frame=frame)
        ends.append(frame.lonlat_of(xy=(at + forward * d + left * np.asarray([-d[1], d[0]]))[None])[0])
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
