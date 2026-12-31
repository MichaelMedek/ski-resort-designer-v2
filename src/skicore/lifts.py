# Copyright (c) 2026 Michael Medek
"""Lift build: orientation, minimum length, terrain profile, the pylon layout, the 3D cable.

It also gives the ride time and the typical/extreme notes. The origin decides only what counts as acceptable; capacity
is the lift's published or set one, else its type's, and never comes from the network.
"""

from dataclasses import dataclass, replace
from functools import cached_property
from itertools import pairwise
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore import catenary
from skicore.constants import LIFT_PARAMS, LINE_SPEED_M_S, MIN_LIFT_LENGTH_SPANS, PERCENT, PROFILE_MATRIX_BYTES
from skicore.errors import ContractError, Done, Refusal
from skicore.geo import F64, LocalFrame, frame_for, pair_distance
from skicore.kinds import PLANNED_AS, LiftMeasure, LiftOrigin, LiftType, RefusalReason
from skicore.pylons import Ground, PylonSolution, place, place_over, station_boxes
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation, gradient_at, patch_edges

CABLE_POINTS_PER_SPAN: Final = 16  # rendering resolution of each catenary span
PROFILE_MIN_STEPS: Final = 2  # a profile has at least two steps between the stations


@dataclass(frozen=True, eq=False)
class LiftGeometry:
    """A built lift: stations, line, pylon layout, cable and profile."""

    lift_type: LiftType
    bottom: F64  # (lon, lat, z) of the lower station
    top: F64
    length: float  # horizontal, m
    rise: float
    inclined_length: float
    ride_time: float  # s
    solution: PylonSolution | None  # None: a proposal's straight line
    cable: F64  # (n, 3) lon, lat, z
    along: F64  # (n,) horizontal distance of each cable vertex from the bottom station, m
    ground: F64  # (n,) exact terrain height under each cable vertex, for the profile
    pylons: F64  # (k, 4) lon, lat, z_ground, z_top
    surface: Ground  # the exact terrain along the straight line between the stations

    @cached_property
    def boxes(self) -> tuple[float, float]:
        """How far the bottom's and the top's protected box reach along the line, m.

        Measured when first read: only an accepted lift's stations are placed by their boxes, never a proposal's.
        """
        return station_boxes(ground=self.surface, lift_type=self.lift_type)

    @property
    def pylon_s(self) -> F64:
        """Where along the line each pylon stands, m from the bottom station; none for a proposal's chord."""
        sol = self.solution
        if sol is None:
            return np.zeros(0)
        elif isinstance(sol, PylonSolution):
            return sol.s
        else:
            assert_never(sol)

    @property
    def n_pylons(self) -> int:
        """The number of pylons."""
        return len(self.pylons)

    @property
    def strict(self) -> bool:
        """Whether the lift has a layout keeping the full clearance; one on terrain no layout clears keeps less."""
        return self.solution is not None and self.solution.full


def min_length(*, lift_type: LiftType) -> float:
    """The shortest lift of a type.

    Args:
        lift_type: The lift type.

    Returns:
        The minimum horizontal length, m.
    """
    return MIN_LIFT_LENGTH_SPANS * LIFT_PARAMS[lift_type].span_min


def station_span(*, stations: F64) -> float:
    """The horizontal distance between a lift's two stations, (2, 2+) lon/lat first, m."""
    return float(pair_distance(a=stations[:1, :2], b=stations[1:, :2]).item(0))


def long_enough(*, lift_type: LiftType, stations: F64) -> bool:
    """Whether a lift between two stations is at least its type's shortest, the one rule for real, placed and proposed.

    Args:
        lift_type: The lift type.
        stations: Its two stations, (2, 2+) lon/lat first.
    """
    return station_span(stations=stations) >= min_length(lift_type=lift_type)


# No other station lies under a line built on its own, and no graded earthwork.
NO_COVERS: Final = np.zeros((0, 9))
NO_GRADED: Final = np.zeros((0, 9))


@dataclass(frozen=True, eq=False)
class Passes:
    """Where a lift's line passes over the lanes of lower lifts, each stretch as shares of its line from its bottom."""

    ropes: F64  # (m, 4) each stretch [t0, t1] its carriers pass over a lower rope, and that rope's top at its ends, m
    lanes: F64  # (k, 2) each stretch [t0, t1] of the line inside a lower lift's lane, where none of its pylons stands


NO_PASSES: Final = Passes(ropes=np.zeros((0, 4)), lanes=np.zeros((0, 2)))


@dataclass(frozen=True, eq=False)
class Beneath:
    """What a lift's cable clears beyond its stations' boxes besides the terrain.

    The other stations, the graded earthwork, and the ropes of the lifts it passes over where their lines cross.
    """

    covers: F64  # (k, 9) each other station's four plan corners (lon, lat) in plan order and its top's height
    graded: F64  # (k, 9) each graded triangle's three corners, lon, lat and height
    passes: Passes  # where it passes over the lanes of lower lifts


NOTHING_BENEATH: Final = Beneath(covers=NO_COVERS, graded=NO_GRADED, passes=NO_PASSES)


@dataclass(frozen=True, eq=False)
class _Profile:
    """The straight line between the stations: local frame, positions, their distance and the terrain under them."""

    frame: LocalFrame
    pts: F64  # (n, 2) local positions, bottom to top
    s: F64  # (n,) horizontal distance from the bottom station, m
    ground: F64  # (n,) terrain height, NaN on no-data
    surface: Ground  # the exact bilinear terrain along the whole line
    passes: Passes  # where it passes over lower lanes, each stretch in metres from the bottom station


def _profile(*, window: DemWindow, a: F64, b: F64, rules: Rules, beneath: Beneath) -> _Profile:
    """Sample the line at the resample step of real runs (half the coarser DEM cell side, the terrain resolution).

    The positions place the pylons; the exact bilinear terrain between them, through every patch-edge crossing and
    piece middle, raised to the graded fills over it, is what the cable must clear, and so are the tops of the other
    stations the covers name and the ropes of the lifts it passes over. No-data stays NaN and is judged by the lift's
    origin.
    """
    # The frame's scale sits at the stations' mean latitude, so the built length is the pair distance every lift
    # measure uses, in learning, in candidate checks and here.
    frame = LocalFrame(lon0=a.item(0), lat0=0.5 * (a.item(1) + b.item(1)))
    xy = frame.xy_of(lonlat=np.vstack((a, b)))
    d = xy[1, :] - xy[0, :]
    n = int(profile_steps(a=a[None, :], b=b[None, :], rules=rules).item(0))
    t = np.linspace(0.0, 1.0, n + 1)
    knots = np.unique(np.concatenate((t, patch_edges(a=a[None, :], b=b[None, :])[1])))
    at = np.concatenate((knots, 0.5 * (knots[:-1] + knots[1:])))  # every knot, then every piece's middle
    lon, lat = frame.to_lonlat(x=xy[0, 0] + at * d.item(0), y=xy[0, 1] + at * d.item(1))
    z = elevation(window=window, lon=lon, lat=lat)
    length = float(np.hypot(d.item(0), d.item(1)))
    ground = z[np.searchsorted(knots, t)]
    surface = Ground(
        s=t * length,
        knot_s=knots * length,
        knot_z=z[: knots.size],
        mid_z=z[knots.size :],
        covers=_cover_spans(frame=frame, start=xy[0, :], d=d, covers=beneath.covers)[0],
        fills=_graded_spans(frame=frame, start=xy[0, :], d=d, graded=beneath.graded)[0],
    )
    return _Profile(
        frame=frame,
        pts=xy[0, :] + t[:, None] * d,
        s=t * length,
        ground=ground,
        surface=surface,
        passes=Passes(
            ropes=beneath.passes.ropes * np.asarray([length, length, 1.0, 1.0]),
            lanes=beneath.passes.lanes * length,
        ),
    )


@dataclass(frozen=True, eq=False)
class GradedPlan:
    """Every graded triangle with its bounds in plan, measured once for every lift line asking what it passes over."""

    graded: F64  # (k, 9) each triangle's three corners, lon, lat and height
    lo: F64  # (k, 2) its least lon and lat
    hi: F64  # (k, 2) its greatest lon and lat


def graded_plan(*, graded: F64) -> GradedPlan:
    """The graded triangles with their bounds in plan.

    Args:
        graded: Each graded triangle's three corners, lon, lat and height, (k, 9).
    """
    corners = graded.reshape(-1, 3, 3)[:, :, :2]
    return GradedPlan(graded=graded, lo=corners.min(axis=1), hi=corners.max(axis=1))


def graded_under(*, a: F64, b: F64, plan: GradedPlan) -> F64:
    """The graded triangles a straight line from a to b (lon, lat) passes over.

    Args:
        a: One end (lon, lat).
        b: The other end (lon, lat).
        plan: Every graded triangle with its bounds in plan.
    """
    ends = np.vstack([a, b])
    near = np.all((plan.hi >= ends.min(axis=0)) & (plan.lo <= ends.max(axis=0)), axis=1)
    frame = frame_for(lonlat=ends)
    xy = frame.xy_of(lonlat=ends)
    candidates = plan.graded[near]
    return candidates[_graded_spans(frame=frame, start=xy[0], d=xy[1] - xy[0], graded=candidates)[1]]


def crossed(*, a: F64, b: F64, covers: F64) -> NDArray[np.bool_]:
    """Which stations' plans a straight line from a to b (lon, lat) crosses.

    Args:
        a: One end (lon, lat).
        b: The other end (lon, lat).
        covers: Each station's four corners (lon, lat) in plan order and its top's height, (k, 9).
    """
    frame = frame_for(lonlat=np.vstack([a, b]))
    xy = frame.xy_of(lonlat=np.vstack([a, b]))
    return _cover_spans(frame=frame, start=xy[0], d=xy[1] - xy[0], covers=covers)[1]


def _cover_spans(*, frame: LocalFrame, start: F64, d: F64, covers: F64) -> tuple[F64, NDArray[np.bool_]]:
    """The stretches of a straight line over other stations' plans, each [s0, s1, top], m, and which it crosses.

    W Cyrus-Beck clipping of the line against each convex plan.

    Args:
        frame: The line's frame.
        start: The line's bottom station in it, m.
        d: The line from its bottom to its top station, m.
        covers: Each station's four corners (lon, lat) in plan order and its top's height, (k, 9).
    """
    q = frame.xy_of(lonlat=covers[:, :8].reshape(-1, 2)).reshape(-1, 4, 2)[:, [0, 1, 3, 2]]
    lo, hi, keep = _clipped(q=q, start=start, d=d)
    length = float(np.hypot(d.item(0), d.item(1)))
    return np.column_stack((lo * length, hi * length, covers[:, 8]))[keep], keep


def _clipped(*, q: F64, start: F64, d: F64) -> tuple[F64, F64, NDArray[np.bool_]]:
    """The share of a straight line inside each convex polygon, from lo to hi, and which polygons it passes through.

    W Cyrus-Beck clipping: the line start + t d, t in [0, 1], against every edge's inward half plane.

    Args:
        q: Each polygon's corners in order round it, (k, m, 2), m.
        start: The line's start, m.
        d: The line from its start to its end, m.
    """
    edge = np.roll(q, -1, axis=1) - q
    normal = np.stack((-edge[..., 1], edge[..., 0]), axis=-1)
    normal *= np.sign(np.einsum("kec,kec->ke", normal, q.mean(axis=1, keepdims=True) - q))[..., None]
    num = np.einsum("kec,kec->ke", normal, start - q)
    den = np.einsum("kec,c->ke", normal, d)
    bound = np.divide(-num, den, out=np.zeros_like(num), where=(den > 0.0) | (den < 0.0))
    lo = np.max(np.where(den > 0.0, bound, 0.0), axis=1, initial=0.0)
    hi = np.min(np.where(den < 0.0, bound, 1.0), axis=1, initial=1.0)
    keep = (lo < hi) & ~np.any(~(den > 0.0) & ~(den < 0.0) & (num < 0.0), axis=1)
    return np.asarray(lo), np.asarray(hi), np.asarray(keep, dtype=np.bool_)


def _graded_spans(*, frame: LocalFrame, start: F64, d: F64, graded: F64) -> tuple[F64, NDArray[np.bool_]]:
    """The stretches of a straight line over graded triangles, each [s0, s1, z0, z1], m, and which it passes over.

    A triangle's surface is linear, so is its height along the line; a triangle of no area paints nothing.

    Args:
        frame: The line's frame.
        start: The line's bottom station in it, m.
        d: The line from its bottom to its top station, m.
        graded: Each graded triangle's three corners, lon, lat and height, (k, 9).
    """
    corners = graded.reshape(-1, 3, 3)
    q = frame.xy_of(lonlat=corners[:, :, :2].reshape(-1, 2)).reshape(-1, 3, 2)
    lo, hi, keep = _clipped(q=q, start=start, d=d)
    e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    keep &= (area > 0.0) | (area < 0.0)
    span = np.divide(1.0, area, out=np.zeros_like(area), where=keep)
    z = corners[:, :, 2]
    heights = []
    for t in (lo, hi):
        p = start + t[:, None] * d - q[:, 0]
        u = (p[:, 0] * e2[:, 1] - p[:, 1] * e2[:, 0]) * span
        v = (e1[:, 0] * p[:, 1] - e1[:, 1] * p[:, 0]) * span
        heights.append(z[:, 0] + u * (z[:, 1] - z[:, 0]) + v * (z[:, 2] - z[:, 0]))
    length = float(np.hypot(d.item(0), d.item(1)))
    return np.column_stack((lo * length, hi * length, *heights))[keep], keep


def _chord(*, prof: _Profile, ends_z: F64) -> F64:
    """The straight cable from station to station of a proposal's lift, which has no layout.

    Returns:
        (n, 3) lon, lat, z.
    """
    pts = prof.pts
    t = np.linspace(0.0, 1.0, len(prof.s))
    line = prof.frame.lonlat_of(xy=pts[0, :] + t[:, None] * (pts[-1, :] - pts[0, :]))
    return np.column_stack((line, ends_z.item(0) + t * (ends_z.item(1) - ends_z.item(0))))


def _cable(*, prof: _Profile, sol: PylonSolution | None, ends_z: F64, sag: float) -> F64:
    """The 3D cable: catenaries between consecutive attachment points (stations and pylon tops).

    A proposal's lift, which has no layout, runs a straight cable from station to station.

    Returns:
        (n, 3) lon, lat, z.
    """
    if sol is None:
        return _chord(prof=prof, ends_z=ends_z)
    elif isinstance(sol, PylonSolution):
        return _spans(prof=prof, sol=sol, sag=sag)
    else:
        assert_never(sol)


def _draped(*, prof: _Profile, lift_type: LiftType) -> F64:
    """A proposal's straight plan line at the station height over the terrain under it, its pylons not laid out yet.

    Owner rule: a proposal computes no pylons, and its line never passes through the ground, so it follows the profile.

    Returns:
        (n, 3) lon, lat, z.
    """
    return np.column_stack((prof.frame.lonlat_of(xy=prof.pts), prof.ground + LIFT_PARAMS[lift_type].station_height))


def _spans(*, prof: _Profile, sol: PylonSolution, sag: float) -> F64:
    """The catenaries between consecutive attachments of a layout, one polyline, level from each station to its exit.

    Returns:
        (n, 3) lon, lat, z.
    """
    pts, s = prof.pts, prof.s
    attach_s = sol.attach_s
    spans = attach_s.size - 1
    x = np.linspace(attach_s[:-1], attach_s[1:], CABLE_POINTS_PER_SPAN, axis=1)
    k = np.repeat(np.arange(spans), CABLE_POINTS_PER_SPAN).reshape(spans, CABLE_POINTS_PER_SPAN)
    own = np.ones_like(x, dtype=np.bool_)
    own[1:, 0] = False  # every later span starts where the one before ends
    z = _span_heights(sol=sol, sag=sag, x=x[own], k=k[own])
    # The rope runs level out of each station to its exit, which is the station itself for a tram's straight ropes.
    xs = np.concatenate(([0.0], x[own], [s.item(-1)]))
    zs = np.concatenate(([z.item(0)], z, [z.item(-1)]))
    fresh = np.concatenate(([True], np.diff(xs) > 0.0))
    direction = (pts[-1, :] - pts[0, :]) / s.item(-1)
    xy = pts[0, :] + xs[fresh][:, None] * direction
    return np.column_stack((prof.frame.lonlat_of(xy=xy), zs[fresh]))


def _span_heights(*, sol: PylonSolution, sag: float, x: F64, k: NDArray[np.intp]) -> F64:
    """The heights of a layout's cable at positions x along it, each on the catenary of its span k."""
    s, z = sol.attach_s, sol.attach_z
    a, x_m, z_c = catenary.params(x0=s[:-1], z0=z[:-1], x1=s[1:], z1=z[1:], sag=sag)
    return catenary.height(a=a[k], x_m=x_m[k], z_c=z_c[k], x=x)


def cable_heights(*, geo: LiftGeometry, at: F64) -> F64:
    """The height of a lift's line at positions along it, on the very curves its vertices lie on.

    Args:
        geo: The built lift.
        at: Horizontal distances from the bottom station, m, within the line.

    Returns:
        The heights, m.
    """
    sol = geo.solution
    if sol is None:
        # A proposal's straight cable, exact between its vertices.
        return np.asarray(np.interp(at, geo.along, geo.cable[:, 2]), dtype=np.float64)
    elif isinstance(sol, PylonSolution):
        # The rope runs level out of each station to its exit, where its first and last span start.
        inner = np.clip(at, sol.attach_s.item(0), sol.attach_s.item(-1))
        k = np.searchsorted(sol.attach_s[1:-1], inner, side="right")
        return _span_heights(sol=sol, sag=LIFT_PARAMS[geo.lift_type].sag, x=inner, k=k)
    else:
        assert_never(sol)


def _pylons(*, prof: _Profile, lift_type: LiftType, laid: bool) -> PylonSolution | None:
    """The pylon layout of a built lift, or none for a proposal's straight cable."""
    if laid:
        return _layout(prof=prof, lift_type=lift_type)
    elif not laid:
        return None
    else:
        assert_never(laid)


def _layout(*, prof: _Profile, lift_type: LiftType) -> PylonSolution:
    """Lay out the pylons; every lift gets a layout and none is refused or stops a load for one (owner rule)."""
    return _crossing_over(ground=prof.surface, passes=prof.passes, lift_type=lift_type)


def _crossing_over(*, ground: Ground, passes: Passes, lift_type: LiftType) -> PylonSolution:
    """The layout clearing the ropes the line passes over too where it keeps the full clearance, else the one without.

    Owner rule: where two lift lines cross, the one whose rope runs higher there carries its carriers over the other's
    rope and carriers by its clearance; a crossing no layout clears so never lowers the layout's clearance.

    Args:
        ground: The terrain under the line with the other stations under it and the graded fills over it.
        passes: Where the line passes over lower lanes, each stretch in metres from the bottom station.
        lift_type: The lift type whose pylon parameters apply.
    """
    crossing = passes.lanes.size > 0
    if crossing:
        over = place_over(ground=ground, ropes=passes.ropes, lanes=passes.lanes, lift_type=lift_type)
        return _over_or_placed(over=over, ground=ground, lift_type=lift_type)
    elif not crossing:
        return _placed_over(ground=ground, lift_type=lift_type)
    else:
        assert_never(crossing)


def _over_or_placed(*, over: PylonSolution | None, ground: Ground, lift_type: LiftType) -> PylonSolution:
    """A layout over the crossings where one keeps the full clearance, else the one over the stations and terrain."""
    if isinstance(over, PylonSolution):
        return over
    elif over is None:
        return _placed_over(ground=ground, lift_type=lift_type)
    else:
        assert_never(over)


def _placed_over(*, ground: Ground, lift_type: LiftType) -> PylonSolution:
    """The layout clearing the other stations under the line too where it keeps the full clearance, else the terrain's.

    Another station placed under a line so never lowers its layout's clearance.
    """
    over = place(ground=ground, lift_type=lift_type)
    kept = over.full or not ground.covers.size
    if kept:
        return over
    elif not kept:
        return place(ground=replace(ground, covers=NO_COVERS[:, :3]), lift_type=lift_type)
    else:
        assert_never(kept)


def climbs(*, ground: F64, lift_type: LiftType, rules: Rules) -> bool:
    """Check that the ground under the line, bottom to top, behaves as under real lifts of the type.

    It rises above the top station and descends on the way up no more than their learned p95.

    Args:
        ground: Terrain height along the line, bottom to top.
        lift_type: The lift type.
        rules: The learned rules.
    """
    lr = rules.lifts[lift_type]
    overshoot, counter = climb_metrics(ground=ground)
    return overshoot <= lr.overshoot_max and counter <= lr.counter_max


def _refusal(*, prof: _Profile, line: tuple[F64, LiftType, LiftOrigin], rules: Rules) -> Refusal | None:
    """The refusal of a line the origin does not accept, before any layout; None when it is acceptable.

    Owner rule: a placed or generated lift shorter than its type's minimum is refused, by the very check the import
    skips a real one by (long_enough).

    Args:
        prof: The line's terrain profile.
        line: Its two stations, (2, 2) lon/lat, its type and its origin.
        rules: The learned rules.
    """
    stations, lift_type, origin = line
    planned = origin in {LiftOrigin.PLACED, LiftOrigin.GENERATED}
    if not bool(np.all(np.isfinite(prof.surface.knot_z)) and np.all(np.isfinite(prof.surface.mid_z))):
        return _outside_terrain(origin=origin)
    elif prof.s.item(-1) <= 0:
        return Refusal(reason=RefusalReason.SAME_STATION, detail={})
    elif origin == LiftOrigin.GENERATED and not climbs(ground=prof.ground, lift_type=lift_type, rules=rules):
        return Refusal(reason=RefusalReason.LINE_PROFILE, detail={})
    elif planned and not long_enough(lift_type=lift_type, stations=stations):
        return Refusal(
            reason=RefusalReason.LIFT_TOO_SHORT,
            detail={
                "length": round(station_span(stations=stations)),
                "minimum": round(min_length(lift_type=lift_type)),
            },
        )
    elif not (planned and not long_enough(lift_type=lift_type, stations=stations)):
        return None
    else:
        msg = "unreachable: a planned lift is shorter than its type's minimum or not"
        raise ValueError(msg)


def _outside_terrain(*, origin: LiftOrigin) -> Refusal:
    """The refusal of a line reaching beyond the known terrain; a real lift there breaks the contract.

    Raises:
        ContractError: Terrain is missing under a real lift.
    """
    if origin == LiftOrigin.REAL:
        msg = "terrain is missing under a real lift inside the known terrain"
        raise ContractError(msg)
    elif origin in {LiftOrigin.GENERATED, LiftOrigin.PLACED}:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    else:
        assert_never(origin)


def _pylon_rows(*, prof: _Profile, sol: PylonSolution | None) -> F64:
    """Each pylon of an accepted layout as lon, lat, ground and head height; none without a cable layout.

    The heads are the layout's own cable attachments and the ground lies one pylon height below them, so a rendered
    pylon always carries the cable the placer checked on exact terrain, never a re-sampled profile.
    """
    if sol is None:
        return np.zeros((0, 4))
    elif isinstance(sol, PylonSolution):
        pts, s = prof.pts, prof.s
        xy = pts[0, :] + sol.s[:, None] * (pts[-1, :] - pts[0, :]) / s.item(-1)
        head = sol.attach_z[1:-1]
        return np.column_stack((prof.frame.lonlat_of(xy=xy), head - sol.height, head))
    else:
        assert_never(sol)


@dataclass(frozen=True, eq=False)
class _Built:
    """An accepted line: its stations, profile and layout."""

    bottom: F64
    top: F64
    prof: _Profile
    sol: PylonSolution | None


def _geometry(*, built: _Built, lift_type: LiftType, window: DemWindow) -> LiftGeometry:
    """The 3D cable, its profile on the exact terrain under every cable vertex, and the pylons of an accepted layout.

    The ride time is the inclined length at the type's design line speed along its rope.
    """
    p = LIFT_PARAMS[lift_type]
    prof = built.prof
    length = prof.s.item(-1)
    rise = built.top.item(2) - built.bottom.item(2)
    inclined = float(np.hypot(length, rise))
    ends_z = np.asarray(
        (prof.ground.item(0) + p.station_height, prof.ground.item(-1) + p.station_height), dtype=np.float64
    )
    cable = _cable(prof=prof, sol=built.sol, ends_z=ends_z, sag=p.sag)
    offset = prof.frame.xy_of(lonlat=cable[:, :2]) - prof.pts[0, :]
    return LiftGeometry(
        lift_type=lift_type,
        bottom=built.bottom,
        top=built.top,
        length=length,
        rise=rise,
        inclined_length=inclined,
        ride_time=inclined / LINE_SPEED_M_S[lift_type],
        solution=built.sol,
        cable=cable,
        along=np.hypot(offset[:, 0], offset[:, 1]),
        ground=elevation(window=window, lon=cable[:, 0], lat=cable[:, 1]),  # the surface the verdict judged
        pylons=_pylon_rows(prof=prof, sol=built.sol),
        surface=prof.surface,
    )


@dataclass(frozen=True, eq=False)
class LiftLine:
    """A lift to build: its two stations (lon, lat) in either order, its type and where it comes from."""

    a: F64
    b: F64
    lift_type: LiftType
    origin: LiftOrigin


def bottom_first(*, z: F64, eps: float) -> bool:
    """Whether the first of two stations at heights z is the bottom: it is, unless it lies higher beyond the noise.

    A lift carries skiers up, yet two stations within the height noise of each other are level for the terrain, so
    the mapped or clicked order stands there; the twin of a mapped run's orientation rule. Every lift orients by it.

    Args:
        z: The two stations' heights, m.
        eps: The terrain's height noise, m.
    """
    return bool(z.item(0) - z.item(1) <= eps)


def build(*, line: LiftLine, window: DemWindow, rules: Rules) -> Done[LiftGeometry] | Refusal:
    """Build a lift between two stations (lon, lat); the first is the bottom unless it lies higher beyond the noise.

    Args:
        line: The two stations (lon, lat), the lift type, and the origin that decides what counts as acceptable: a
            user click, the planner, or imported real data.
        window: The loaded DEM window.
        rules: The learned rules.

    Returns:
        The lift geometry, or the refusal of an unacceptable line.
    """
    return build_over(line=line, beneath=NOTHING_BENEATH, window=window, rules=rules)


def build_over(*, line: LiftLine, beneath: Beneath, window: DemWindow, rules: Rules) -> Done[LiftGeometry] | Refusal:
    """Build a lift whose cable clears the graded earthwork and, where a layout does so, the other stations under it.

    Args:
        line: The two stations (lon, lat), the lift type and the origin.
        beneath: The other stations and the graded earthwork under its line.
        window: The loaded DEM window.
        rules: The learned rules.

    Returns:
        The lift geometry, or the refusal of an unacceptable line.
    """
    return _on_known_ends(line=line, beneath=beneath, window=window, rules=rules, laid=True)


def straight(*, line: LiftLine, window: DemWindow, rules: Rules) -> Done[LiftGeometry] | Refusal:
    """A proposed lift between two stations as a straight cable, refused as a built lift's line would be.

    Owner rule: a proposal computes no pylons; they are laid out once it is accepted, as for a lift the user places.

    Args:
        line: The two stations (lon, lat), the lift type and the origin.
        window: The loaded DEM window.
        rules: The learned rules.
    """
    return _on_known_ends(line=line, beneath=NOTHING_BENEATH, window=window, rules=rules, laid=False)


def _on_known_ends(
    *, line: LiftLine, beneath: Beneath, window: DemWindow, rules: Rules, laid: bool
) -> Done[LiftGeometry] | Refusal:
    """A lift whose two stations lie on known terrain, laid out with pylons or straight; refused off the terrain."""
    ends = elevation(
        window=window,
        lon=np.asarray((line.a.item(0), line.b.item(0)), dtype=np.float64),
        lat=np.asarray((line.a.item(1), line.b.item(1)), dtype=np.float64),
    )
    known = bool(np.isfinite(ends.item(0)) and np.isfinite(ends.item(1)))
    if not known:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    elif known:
        return _build_on(line=line, ends=ends, beneath=beneath, on=(window, rules), laid=laid)
    else:
        assert_never(known)


def keeps_layout(*, line: LiftLine, window: DemWindow, rules: Rules) -> bool:
    """Whether a lift between two stations holds its line, so a station may move there: its terrain is known.

    Every lift gets a pylon layout (owner rule), so only unknown terrain under the line keeps a station from moving.

    Args:
        line: The two stations (lon, lat) in either order, the lift type and the origin.
        window: The loaded DEM window.
        rules: The learned rules.
    """
    prof = _bottom_up(line=line, window=window, rules=rules)
    return bool(np.all(np.isfinite(prof.surface.knot_z)) and np.all(np.isfinite(prof.surface.mid_z)))


def _bottom_up(*, line: LiftLine, window: DemWindow, rules: Rules) -> _Profile:
    """The profile of a lift line from its bottom station up."""
    ends = elevation(
        window=window,
        lon=np.asarray((line.a.item(0), line.b.item(0)), dtype=np.float64),
        lat=np.asarray((line.a.item(1), line.b.item(1)), dtype=np.float64),
    )
    a_first = bottom_first(z=ends, eps=rules.hubs.level_eps_m)
    if a_first:
        return _profile(window=window, a=line.a, b=line.b, rules=rules, beneath=NOTHING_BENEATH)
    elif not a_first:
        return _profile(window=window, a=line.b, b=line.a, rules=rules, beneath=NOTHING_BENEATH)
    else:
        assert_never(a_first)


def _build_on(
    *, line: LiftLine, ends: F64, beneath: Beneath, on: tuple[DemWindow, Rules], laid: bool
) -> Done[LiftGeometry] | Refusal:
    """Build a lift whose two stations lie on known terrain at the elevations `ends`, oriented by the one lift rule.

    Args:
        line: The two stations (lon, lat), the lift type and the origin.
        ends: The two stations' terrain heights, m.
        beneath: The other stations and the graded earthwork its cable clears.
        on: The loaded DEM window and the learned rules.
        laid: Whether its pylons are laid out; a proposal's lift stays a straight cable.
    """
    window, rules = on
    a, b, lift_type, origin = line.a, line.b, line.lift_type, line.origin
    za, zb = ends.item(0), ends.item(1)
    a_first = bottom_first(z=ends, eps=rules.hubs.level_eps_m)
    if not a_first:
        a, b, za, zb = b, a, zb, za
    elif a_first:
        pass  # the other case leaves everything as it is
    else:
        assert_never(a_first)
    prof = _profile(window=window, a=a, b=b, rules=rules, beneath=beneath)
    refusal = _refusal(prof=prof, line=(np.vstack([a, b]), lift_type, origin), rules=rules)
    if isinstance(refusal, Refusal):
        return refusal
    elif refusal is None:
        return Done(value=_laid(prof=prof, ends=((a, za), (b, zb)), line=line, window=window, laid=laid))
    else:
        assert_never(refusal)


def _laid(
    *,
    prof: _Profile,
    ends: tuple[tuple[F64, float], tuple[F64, float]],
    line: LiftLine,
    window: DemWindow,
    laid: bool,
) -> LiftGeometry:
    """The geometry of an acceptable lift line from its bottom to its top station."""
    (a, za), (b, zb) = ends
    lift_type = line.lift_type
    sol = _pylons(prof=prof, lift_type=lift_type, laid=laid)
    bottom = np.asarray((a.item(0), a.item(1), za), dtype=np.float64)
    top = np.asarray((b.item(0), b.item(1), zb), dtype=np.float64)
    built = _Built(bottom=bottom, top=top, prof=prof, sol=sol)
    geo = _geometry(built=built, lift_type=lift_type, window=window)
    if laid:
        return geo
    elif not laid:
        return replace(geo, cable=_draped(prof=prof, lift_type=lift_type), along=prof.s, ground=prof.ground)
    else:
        assert_never(laid)


@dataclass(frozen=True, eq=False)
class Lines:
    """Straight lift lines from bottom to top, measured as every check of a generated lift measures them."""

    length: F64  # horizontal station-to-station pair distance, m
    rise: F64  # vertical rise, m
    top_z: F64  # top station elevation, m
    bottom_slope: F64  # terrain steepness at the bottom station, %
    top_slope: F64  # terrain steepness at the top station, %


def measure_lines(*, window: DemWindow, frame: LocalFrame, bottom_ll: F64, top_ll: F64, rules: Rules) -> Lines:
    """The station heights, slopes and length of lines (m, 2) -> (m, 2), on the terrain.

    Args:
        window: The terrain window.
        frame: The planning frame.
        bottom_ll: Bottom stations (lon, lat), (m, 2).
        top_ll: Top stations (lon, lat), (m, 2).
        rules: The learned rules.
    """
    zb = elevation(window=window, lon=bottom_ll[:, 0], lat=bottom_ll[:, 1])
    zt = elevation(window=window, lon=top_ll[:, 0], lat=top_ll[:, 1])
    xb, xt = frame.xy_of(lonlat=bottom_ll), frame.xy_of(lonlat=top_ll)
    gx, gy = gradient_at(window=window, frame=frame, xy=np.vstack((xb, xt)), h=rules.calibration.learn_gradient_m)
    slope = PERCENT * np.hypot(gx, gy)
    m = len(bottom_ll)
    return Lines(
        length=pair_distance(a=bottom_ll, b=top_ll),
        rise=zt - zb,
        top_z=zt,
        bottom_slope=slope[:m],
        top_slope=slope[m:],
    )


def extreme_mask(*, lines: Lines, lift_type: LiftType, rules: Rules) -> NDArray[np.bool_]:
    """Which lines have the type's learned p1-p99 length, inclination and vertical: no p99 warning.

    Args:
        lines: The measured lines.
        lift_type: The lift type.
        rules: The learned rules.
    """
    ex = rules.lifts[lift_type].extreme
    incl = PERCENT * lines.rise / np.maximum(lines.length, np.finfo(np.float64).tiny)
    return np.asarray(
        (lines.length >= ex.length[0])
        & (lines.length <= ex.length[1])
        & (incl >= ex.inclination[0])
        & (incl <= ex.inclination[1])
        & (lines.rise >= ex.vertical[0])
        & (lines.rise <= ex.vertical[1]),
        dtype=np.bool_,
    )


def line_measures(*, lines: Lines, sag: F64) -> dict[LiftMeasure, F64]:
    """Every measure the commonness of a line is ranked by.

    Args:
        lines: The measured lines.
        sag: The profile sag of each line.
    """
    return {
        LiftMeasure.LENGTH: lines.length,
        LiftMeasure.INCLINATION: PERCENT * lines.rise / np.maximum(lines.length, np.finfo(np.float64).tiny),
        LiftMeasure.VERTICAL: lines.rise,
        LiftMeasure.TOP_SLOPE: lines.top_slope,
        LiftMeasure.BOTTOM_SLOPE: lines.bottom_slope,
        LiftMeasure.TOP_ELEV: lines.top_z,
        LiftMeasure.SAG: sag,
    }


def profile_steps(*, a: F64, b: F64, rules: Rules) -> NDArray[np.intp]:
    """The profile steps of each line (m, 2) -> (m,): its station-to-station distance at the resample step.

    Args:
        a: Line starts (lon, lat), (m, 2).
        b: Line ends (lon, lat), (m, 2).
        rules: The learned rules.

    Returns:
        The number of steps between the stations, at least PROFILE_MIN_STEPS.
    """
    n = np.ceil(pair_distance(a=a, b=b) / rules.calibration.learn_resample_m).astype(np.intp)
    return np.maximum(n, PROFILE_MIN_STEPS)


def climb_metrics(*, ground: F64) -> tuple[float, float]:
    """How far the ground under a line rises above its top, and how much it descends on the way up.

    Args:
        ground: Terrain height along the line, bottom to top.

    Returns:
        The overshoot and the counter-descent, m.
    """
    return float(np.max(ground) - ground.item(-1)), float(-np.sum(np.minimum(np.diff(ground), 0.0)))


def crest_top(*, window: DemWindow, bottom_ll: F64, top_ll: F64, rules: Rules) -> F64:
    """The top moved back along its line onto the line's highest ground, where real chairlift tops stand.

    Each move ends on a sample higher than the top before it, so the top rises until the highest ground of the line's
    own profile is the top itself, and the line's overshoot is 0.

    Args:
        window: The terrain window, holding the whole line.
        bottom_ll: The bottom station (lon, lat), lower than the top.
        top_ll: The top station (lon, lat).
        rules: The learned rules.

    Returns:
        The top station (lon, lat) on the crest; the top itself when it is the line's highest ground.
    """
    top = top_ll
    prof = _profile(window=window, a=bottom_ll, b=top, rules=rules, beneath=NOTHING_BENEATH)
    k = int(np.argmax(prof.ground))
    while k < prof.ground.size - 1:
        top = prof.frame.lonlat_of(xy=prof.pts[k : k + 1, :])[0, :]
        prof = _profile(window=window, a=bottom_ll, b=top, rules=rules, beneath=NOTHING_BENEATH)
        k = int(np.argmax(prof.ground))
    return top


def _flat_profiles(*, ground: F64, n: NDArray[np.intp]) -> "Profiles":
    """The overshoot, counter-descent and sag of lines whose evenly sampled profiles lie one after another.

    Line i holds n_i + 1 heights, bottom to top. A level line has no rise to share and an infinite sag: the rarest line
    there is.

    Args:
        ground: Every line's heights, line after line.
        n: Each line's steps.
    """
    starts = np.concatenate(([0], np.cumsum(n + 1)[:-1])).astype(np.intp)
    bottom, top = ground[starts], ground[starts + n]
    k = np.arange(ground.size) - np.repeat(starts, n + 1)
    share = k / np.repeat(n, n + 1).astype(np.float64)
    chord = np.repeat(bottom, n + 1) + share * np.repeat(top - bottom, n + 1)
    depth = np.maximum.reduceat(chord - ground, starts)
    rise = top - bottom
    # A step down within a line counts; the step from one line's top to the next line's bottom is no step.
    down = np.minimum(np.diff(ground, append=ground[-1:]), 0.0)
    down[starts + n] = 0.0
    return Profiles(
        overshoot=np.maximum.reduceat(ground, starts) - top,
        counter=-np.add.reduceat(down, starts),
        sag=np.divide(depth, rise, out=np.full(rise.shape, np.inf), where=rise > 0),
    )


def profile_sag(*, ground: F64) -> float:
    """The sag of one evenly sampled profile, bottom to top.

    Args:
        ground: Terrain height along the line, bottom to top, at equal steps.
    """
    return float(_flat_profiles(ground=ground, n=np.asarray([ground.size - 1], dtype=np.intp)).sag.item(0))


@dataclass(frozen=True, eq=False)
class Profiles:
    """What the ground under lines does: overshoot above the top, counter-descent and sag."""

    overshoot: F64  # m
    counter: F64  # m
    sag: F64  # share of the rise


def _chunk_profiles(*, window: DemWindow, bottom_ll: F64, top_ll: F64, n: NDArray[np.intp]) -> Profiles:
    """The profiles of a chunk of lines with n steps each, every line sampled at its own steps only."""
    share = (
        np.arange(int(np.sum(n + 1))) - np.repeat(np.concatenate(([0], np.cumsum(n + 1)[:-1])), n + 1)
    ) / np.repeat(n, n + 1).astype(np.float64)
    a, b = np.repeat(bottom_ll, n + 1, axis=0), np.repeat(top_ll, n + 1, axis=0)
    ground = elevation(
        window=window, lon=a[:, 0] + share * (b[:, 0] - a[:, 0]), lat=a[:, 1] + share * (b[:, 1] - a[:, 1])
    )
    return _flat_profiles(ground=ground, n=n)


def line_profiles(*, window: DemWindow, bottom_ll: F64, top_ll: F64, rules: Rules) -> Profiles:
    """The overshoot, counter-descent and sag of every line, sampled exactly as a lift's own profile.

    Lines go in chunks whose samples stay below the memory budget; each line's values do not depend on the chunk.

    Args:
        window: The terrain window.
        bottom_ll: Bottom stations (lon, lat), (m, 2).
        top_ll: Top stations (lon, lat), (m, 2).
        rules: The learned rules.
    """
    n = profile_steps(a=bottom_ll, b=top_ll, rules=rules)
    if n.size == 0:
        return Profiles(overshoot=np.zeros(0), counter=np.zeros(0), sag=np.zeros(0))
    elif n.size != 0:
        # Each chunk ends where its samples would pass the budget, one line at least.
        per = PROFILE_MATRIX_BYTES // np.dtype(np.float64).itemsize
        cut = np.searchsorted(np.cumsum(n + 1), per * np.arange(1, int(np.sum(n + 1)) // per + 1), side="right")
        bounds = np.unique(np.concatenate(([0], np.maximum(cut, 1), [n.size])))
        parts = [
            _chunk_profiles(window=window, bottom_ll=bottom_ll[i:j], top_ll=top_ll[i:j], n=n[i:j])
            for i, j in pairwise(bounds.tolist())
        ]
        return Profiles(
            overshoot=np.concatenate([p.overshoot for p in parts]),
            counter=np.concatenate([p.counter for p in parts]),
            sag=np.concatenate([p.sag for p in parts]),
        )
    else:
        msg = "unreachable: a batch holds lines or not"
        raise ValueError(msg)


def layout_warnings(*, geo: LiftGeometry) -> list[dict[str, str]]:
    """The warning of a real lift that keeps its straight cable, having no layout that keeps the clearance."""
    if geo.solution is None:
        return [{"field": "pylons", "band": "none"}]
    elif isinstance(geo.solution, PylonSolution):
        return []
    else:
        assert_never(geo.solution)


def range_notes(*, geo: LiftGeometry, rules: Rules) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Notes for values outside the typical p10-p90 and warnings outside the extreme p1-p99 of the type's lifts.

    Args:
        geo: The built lift.
        rules: The learned rules.

    Returns:
        (notes, warnings), each a list of {field, band}.
    """
    return type_notes(line=(geo.length, geo.rise), lift_type=geo.lift_type, rules=rules)


def final_type(*, line: tuple[float, float], planned: LiftType, rules: Rules) -> LiftType:
    """The type a proposed lift of a line takes once the line is final, of the types learned as its planned one.

    Owner rule: a type it fits strictly better than the planned one, fewer warnings first and then fewer notes as a
    lift's details judge them, wins, the least fit of several; on a tie the planned type stays.

    Args:
        line: The line's horizontal length and rise, m.
        planned: The type the planner planned it as.
        rules: The learned rules.
    """

    def fit(*, lift_type: LiftType) -> tuple[int, int]:
        notes, warnings = type_notes(line=line, lift_type=lift_type, rules=rules)
        return len(warnings), len(notes)

    better = [t for t in LiftType if PLANNED_AS[t] == planned and fit(lift_type=t) < fit(lift_type=planned)]
    return min(better, key=lambda t: fit(lift_type=t), default=planned)


def type_notes(
    *, line: tuple[float, float], lift_type: LiftType, rules: Rules
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """A lift line's notes and warnings against one type's learned ranges, as its details would show them.

    Args:
        line: The line's horizontal length and rise, m.
        lift_type: The type whose learned ranges judge it.
        rules: The learned rules.

    Returns:
        (notes, warnings), each a list of {field, band}.
    """
    lr = rules.lifts[lift_type]
    length, rise = line
    incl = PERCENT * rise / length
    notes: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    for field, value, typ, ext in (
        ("length", length, lr.length, lr.extreme.length),
        ("inclination", incl, lr.inclination, lr.extreme.inclination),
        ("vertical", rise, lr.vertical, lr.extreme.vertical),
    ):
        if value < ext[0]:
            warnings.append({"field": field, "band": "low"})
        elif value > ext[1]:
            warnings.append({"field": field, "band": "high"})
        elif value < typ[0]:
            notes.append({"field": field, "band": "low"})
        elif value > typ[1]:
            notes.append({"field": field, "band": "high"})
        elif typ[0] <= value <= typ[1]:
            continue  # typical: neither a note nor a warning
        else:
            msg = f"unreachable: lift {field} {value} lies in no band"
            raise ValueError(msg)
    return notes, warnings
