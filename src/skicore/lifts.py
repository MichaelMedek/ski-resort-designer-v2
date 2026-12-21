# Copyright (c) 2026 Michael Medek
"""Lift build: orientation, minimum length, terrain profile, pylons on the feasibility ladder, the 3D cable.

It also gives the ride time and the typical/extreme notes. The origin decides only what counts as acceptable; capacity
is estimated elsewhere.
"""

from dataclasses import dataclass
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore import catenary
from skicore.constants import LIFT_PARAMS, METRES_PER_DEG, MIN_LIFT_LENGTH_SPANS, PROFILE_MATRIX_BYTES
from skicore.errors import ContractError, Refusal
from skicore.geo import F64, LocalFrame
from skicore.kinds import TRACKED, LiftOrigin, LiftType, RefusalReason, Rung
from skicore.pylons import PylonSolution, place, place_with_ladder
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation, gradient_at

CABLE_POINTS_PER_SPAN: Final = 16  # rendering resolution of each catenary span
PROFILE_MIN_STEPS: Final = 2  # a profile has at least two steps between the stations
DIRECTION_MIN_M: Final = 1e-9  # floors the line length so a zero-length line keeps a finite direction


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
    solution: PylonSolution | None  # None: a real lift with no layout on any rung, drawn without pylons
    cable: F64  # (n, 3) lon, lat, z
    along: F64  # (n,) horizontal distance of each cable vertex from the bottom station, m
    ground: F64  # (n,) terrain height under each cable vertex, for the profile
    pylons: F64  # (k, 4) lon, lat, z_ground, z_top

    @property
    def n_pylons(self) -> int:
        """The number of pylons."""
        return len(self.pylons)

    @property
    def strict(self) -> bool:
        """Whether the layout meets the strict rung."""
        return self.solution is not None and self.solution.rung == Rung.STRICT


def min_length(*, lift_type: LiftType) -> float:
    """The shortest lift of a type.

    Args:
        lift_type: The lift type.

    Returns:
        The minimum horizontal length, m.
    """
    return MIN_LIFT_LENGTH_SPANS * LIFT_PARAMS[lift_type].span_min


@dataclass(frozen=True, eq=False)
class _Profile:
    """The straight line between the stations: local frame, positions, their distance and their ground height."""

    frame: LocalFrame
    pts: F64  # (n, 2) local positions, bottom to top
    s: F64  # (n,) horizontal distance from the bottom station, m
    ground: F64  # (n,) terrain height, NaN on no-data


def _profile(*, window: DemWindow, a: F64, b: F64, rules: Rules) -> _Profile:
    """Sample the line at the terrain's resolvable step (half the coarser DEM cell side, as for real runs).

    No-data stays NaN and is judged by the lift's origin.

    Returns:
        The profile.
    """
    frame = LocalFrame(lon0=a.item(0), lat0=a.item(1))
    xy = frame.xy_of(lonlat=np.vstack((a, b)))
    d = xy[1, :] - xy[0, :]
    n = int(profile_steps(a=a[None, :], b=b[None, :], rules=rules).item(0))
    t = np.linspace(0.0, 1.0, n + 1)
    pts = xy[0, :] + t[:, None] * (xy[1, :] - xy[0, :])
    lon, lat = frame.to_lonlat(x=pts[:, 0], y=pts[:, 1])
    z = elevation(window=window, lon=lon, lat=lat)
    return _Profile(frame=frame, pts=pts, s=t * float(np.hypot(d.item(0), d.item(1))), ground=z)


def _cable(*, prof: _Profile, sol: PylonSolution | None, ends_z: F64, sag: float) -> F64:
    """The 3D cable: catenaries between consecutive attachment points (stations and pylon tops).

    Returns:
        (n, 3) lon, lat, z.
    """
    pts, s = prof.pts, prof.s
    if sol is None:
        attach_s, attach_z = np.asarray((0.0, s.item(-1)), dtype=np.float64), ends_z
    elif isinstance(sol, PylonSolution):
        attach_s, attach_z = sol.attach_s, sol.attach_z
    else:
        assert_never(sol)
    out: list[F64] = []
    direction = (pts[-1, :] - pts[0, :]) / max(s.item(-1), DIRECTION_MIN_M)
    for k in range(len(attach_s) - 1):
        x = np.linspace(attach_s.item(k), attach_s.item(k + 1), CABLE_POINTS_PER_SPAN)
        c = catenary.fit(
            x0=attach_s.item(k), z0=attach_z.item(k), x1=attach_s.item(k + 1), z1=attach_z.item(k + 1), sag=sag
        )
        z = c.z(x=x)
        xy = pts[0, :] + x[:, None] * direction
        ll = prof.frame.lonlat_of(xy=xy)
        out.append(np.column_stack((ll, z))[min(k, 1) :])  # every later span starts where the one before ends
    return np.vstack(out)


def _solved(*, sol: PylonSolution | None) -> PylonSolution | Refusal:
    """A pylon layout, or the refusal when the rungs found none."""
    if sol is None:
        return Refusal(reason=RefusalReason.NO_PYLON_SOLUTION, detail={})
    elif isinstance(sol, PylonSolution):
        return sol
    else:
        assert_never(sol)


def _layout(*, origin: LiftOrigin, s: F64, ground: F64, lift_type: LiftType) -> PylonSolution | Refusal | None:
    """Lay out the pylons as the origin demands.

    A generated lift needs a strict layout; a placed lift takes the best rung; a real lift is never refused and keeps
    a pylon-free cable (None) without a layout on any rung.

    Returns:
        The layout, a refusal, or None for a real lift without a layout.

    Raises:
        ValueError: An unknown origin.
    """
    if origin == LiftOrigin.GENERATED:
        return _solved(sol=place(profile_s=s, profile_z=ground, lift_type=lift_type, rung=Rung.STRICT))
    if origin == LiftOrigin.PLACED:
        return _solved(sol=place_with_ladder(profile_s=s, profile_z=ground, lift_type=lift_type))
    if origin == LiftOrigin.REAL:
        return place_with_ladder(profile_s=s, profile_z=ground, lift_type=lift_type)
    raise ValueError(origin)


def _track(*, s: F64, ground: F64) -> PylonSolution:
    """A funicular: no pylons, its straight track joins the two stations at the terrain, through or on it.

    Returns:
        The pylon-free layout.
    """
    return PylonSolution(
        rung=Rung.STRICT,
        s=np.zeros(0),
        height=np.zeros(0),
        attach_z=np.asarray((ground.item(0), ground.item(-1)), dtype=np.float64),
        attach_s=np.asarray((0.0, s.item(-1)), dtype=np.float64),
    )


def climbs(*, ground: F64, lift_type: LiftType, rules: Rules) -> bool:
    """Check that the ground under the line, bottom to top, behaves as under real lifts of the type.

    It rises above the top station and descends on the way up no more than their learned p95.

    Args:
        ground: Terrain height along the line, bottom to top.
        lift_type: The lift type.
        rules: The learned rules.

    Returns:
        Whether both the overshoot and the counter-descent are within the learned limits.
    """
    lr = rules.lifts[lift_type]
    overshoot, counter = climb_metrics(ground=ground)
    return overshoot <= lr.overshoot_max and counter <= lr.counter_max


def _refusal(*, prof: _Profile, lift_type: LiftType, origin: LiftOrigin, rules: Rules) -> Refusal | None:
    """The refusal of a line the origin does not accept, before any layout; None when it is acceptable.

    Returns:
        The refusal, or None.

    Raises:
        ContractError: Terrain is missing under a real lift.
    """
    if not bool(np.all(np.isfinite(prof.ground))):
        if origin == LiftOrigin.REAL:
            msg = "terrain is missing under a real lift inside the known terrain"
            raise ContractError(msg)
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    length = prof.s.item(-1)
    if length <= 0:
        return Refusal(reason=RefusalReason.SAME_STATION, detail={})
    if origin == LiftOrigin.GENERATED and not climbs(ground=prof.ground, lift_type=lift_type, rules=rules):
        return Refusal(reason=RefusalReason.LINE_PROFILE, detail={})
    if origin in {LiftOrigin.PLACED, LiftOrigin.GENERATED} and length < min_length(lift_type=lift_type):
        return Refusal(
            reason=RefusalReason.LIFT_TOO_SHORT,
            detail={"length": round(length), "minimum": round(min_length(lift_type=lift_type))},
        )
    return None


def _pylon_rows(*, prof: _Profile, sol: PylonSolution | None) -> F64:
    """Each pylon of an accepted layout as lon, lat, ground and head height; none without a cable layout."""
    if sol is None:
        return np.zeros((0, 4))
    pts, s, ground = prof.pts, prof.s, prof.ground
    xy = pts[0, :] + sol.s[:, None] * (pts[-1, :] - pts[0, :]) / s.item(-1)
    g = np.interp(sol.s, s, ground)
    return np.column_stack((prof.frame.lonlat_of(xy=xy), g, g + sol.height))


def _line(*, prof: _Profile, sol: PylonSolution | None, ends_z: F64, lift_type: LiftType) -> F64:
    """The 3D line a lift travels: its straight track, or its cable between stations and pylon tops.

    Returns:
        (n, 3) lon, lat, z.
    """
    if lift_type in TRACKED:  # the straight track between the stations, through or on the terrain
        pts = prof.pts
        t = np.linspace(0.0, 1.0, len(prof.s))
        line = prof.frame.lonlat_of(xy=pts[0, :] + t[:, None] * (pts[-1, :] - pts[0, :]))
        return np.column_stack((line, ends_z.item(0) + t * (ends_z.item(1) - ends_z.item(0))))
    if lift_type not in TRACKED:
        return _cable(prof=prof, sol=sol, ends_z=ends_z, sag=LIFT_PARAMS[lift_type].sag)
    msg = "unreachable: a lift is tracked or not"
    raise ValueError(msg)


def _geometry(*, bottom: F64, top: F64, prof: _Profile, sol: PylonSolution | None, lift_type: LiftType) -> LiftGeometry:
    """The 3D cable, its profile and the pylons of an accepted layout.

    Returns:
        The lift geometry.
    """
    p = LIFT_PARAMS[lift_type]
    frame, pts, s, ground = prof.frame, prof.pts, prof.s, prof.ground
    length = s.item(-1)
    rise = top.item(2) - bottom.item(2)
    inclined = float(np.hypot(length, rise))
    ends_z = np.asarray((ground.item(0) + p.station_height, ground.item(-1) + p.station_height), dtype=np.float64)
    cable = _line(prof=prof, sol=sol, ends_z=ends_z, lift_type=lift_type)
    offset = frame.xy_of(lonlat=cable[:, :2]) - pts[0, :]
    cable_along = np.hypot(offset[:, 0], offset[:, 1])
    cable_ground = np.interp(cable_along, s, ground)
    return LiftGeometry(
        lift_type=lift_type,
        bottom=bottom,
        top=top,
        length=length,
        rise=rise,
        inclined_length=inclined,
        ride_time=inclined / p.speed,
        solution=sol,
        cable=cable,
        along=cable_along,
        ground=cable_ground,
        pylons=_pylon_rows(prof=prof, sol=sol),
    )


@dataclass(frozen=True, eq=False)
class LiftLine:
    """A lift to build: its two stations (lon, lat) in either order, its type and where it comes from."""

    a: F64
    b: F64
    lift_type: LiftType
    origin: LiftOrigin


def build(*, line: LiftLine, window: DemWindow, rules: Rules) -> LiftGeometry | Refusal:
    """Build a lift between two stations (lon, lat) in either order; the lower one becomes the bottom.

    Args:
        line: The two stations (lon, lat), the lift type, and the origin that decides what counts as acceptable: a
            user click, the planner, or imported real data.
        window: The loaded DEM window.
        rules: The learned rules.

    Returns:
        The lift geometry, or the refusal of an unacceptable line.
    """
    a, b, lift_type, origin = line.a, line.b, line.lift_type, line.origin
    ends = elevation(
        window=window,
        lon=np.asarray((a.item(0), b.item(0)), dtype=np.float64),
        lat=np.asarray((a.item(1), b.item(1)), dtype=np.float64),
    )
    za, zb = ends.item(0), ends.item(1)
    if not (np.isfinite(za) and np.isfinite(zb)):
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    if za > zb:
        a, b, za, zb = b, a, zb, za
    prof = _profile(window=window, a=a, b=b, rules=rules)
    refusal = _refusal(prof=prof, lift_type=lift_type, origin=origin, rules=rules)
    if refusal is not None:
        return refusal
    sol: PylonSolution | Refusal | None
    if lift_type in TRACKED:
        sol = _track(s=prof.s, ground=prof.ground)
    elif lift_type not in TRACKED:
        sol = _layout(origin=origin, s=prof.s, ground=prof.ground, lift_type=lift_type)
    else:
        msg = "unreachable: a lift is tracked or not"
        raise ValueError(msg)
    if isinstance(sol, Refusal):
        return sol
    bottom = np.asarray((a.item(0), a.item(1), za), dtype=np.float64)
    top = np.asarray((b.item(0), b.item(1), zb), dtype=np.float64)
    return _geometry(bottom=bottom, top=top, prof=prof, sol=sol, lift_type=lift_type)


def fits_extreme(*, lift_type: LiftType, length: float, rise: float, rules: Rules) -> bool:
    """Check length, inclination and vertical against the type's learned p1-p99: a lift real lifts of the type resemble.

    Args:
        lift_type: The lift type.
        length: Horizontal length, m.
        rise: Vertical rise, m.
        rules: The learned rules.

    Returns:
        Whether all three lie inside the extreme range.
    """
    ex = rules.lifts[lift_type].extreme
    incl = 100.0 * rise / length
    return (
        ex.length[0] <= length <= ex.length[1]
        and ex.inclination[0] <= incl <= ex.inclination[1]
        and ex.vertical[0] <= rise <= ex.vertical[1]
    )


@dataclass(frozen=True, eq=False)
class Lines:
    """Straight lift lines from bottom to top, measured as every check of a generated lift measures them."""

    length: F64  # horizontal length in the planning frame, m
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

    Returns:
        The measured lines.
    """
    zb = elevation(window=window, lon=bottom_ll[:, 0], lat=bottom_ll[:, 1])
    zt = elevation(window=window, lon=top_ll[:, 0], lat=top_ll[:, 1])
    xb, xt = frame.xy_of(lonlat=bottom_ll), frame.xy_of(lonlat=top_ll)
    gx, gy = gradient_at(window=window, frame=frame, xy=np.vstack((xb, xt)), h=rules.calibration.learn_gradient_m)
    slope = 100.0 * np.hypot(gx, gy)
    m = len(bottom_ll)
    return Lines(
        length=np.hypot(xt[:, 0] - xb[:, 0], xt[:, 1] - xb[:, 1]),
        rise=zt - zb,
        top_z=zt,
        bottom_slope=slope[:m],
        top_slope=slope[m:],
    )


def typical_mask(*, lines: Lines, lift_type: LiftType, rules: Rules) -> NDArray[np.bool_]:
    """Which lines have the type's learned p10-p90 length, inclination and vertical and both stations in its limits.

    Args:
        lines: The measured lines.
        lift_type: The lift type.
        rules: The learned rules.

    Returns:
        A boolean per line.
    """
    lr = rules.lifts[lift_type]
    incl = 100.0 * lines.rise / np.maximum(lines.length, np.finfo(np.float64).tiny)
    return np.asarray(
        (lines.length >= lr.length[0])
        & (lines.length <= lr.length[1])
        & (incl >= lr.inclination[0])
        & (incl <= lr.inclination[1])
        & (lines.rise >= lr.vertical[0])
        & (lines.rise <= lr.vertical[1])
        & (lines.top_z <= lr.top_elev_max)
        & (lines.top_slope <= lr.top_slope_max)
        & (lines.bottom_slope <= lr.bottom_slope_max),
        dtype=np.bool_,
    )


def profile_steps(*, a: F64, b: F64, rules: Rules) -> NDArray[np.intp]:
    """The profile steps of each line (m, 2) -> (m, 2): its length in its own frame at the resolvable step.

    Args:
        a: Line starts (lon, lat), (m, 2).
        b: Line ends (lon, lat), (m, 2).
        rules: The learned rules.

    Returns:
        The number of steps between the stations, at least PROFILE_MIN_STEPS.
    """
    kx = METRES_PER_DEG * np.cos(np.radians(a[:, 1]))  # each line's own frame sits at its start
    length = np.hypot((b[:, 0] - a[:, 0]) * kx, (b[:, 1] - a[:, 1]) * METRES_PER_DEG)
    n = np.ceil(length / rules.calibration.learn_resample_m).astype(np.intp)
    return np.maximum(n, PROFILE_MIN_STEPS)


def climb_metrics(*, ground: F64) -> tuple[float, float]:
    """How far the ground under a line rises above its top, and how much it descends on the way up.

    Args:
        ground: Terrain height along the line, bottom to top.

    Returns:
        The overshoot and the counter-descent, m.
    """
    return float(np.max(ground) - ground.item(-1)), float(-np.sum(np.minimum(np.diff(ground), 0.0)))


def _chunk_profiles(*, window: DemWindow, bottom_ll: F64, top_ll: F64, n: NDArray[np.intp]) -> tuple[F64, F64]:
    """The overshoot and counter-descent of a chunk of lines with n steps each, padded to its longest profile.

    Returns:
        The overshoot and the counter-descent of each line, m.
    """
    k = np.arange(int(n.max()) + 1)
    valid = k[None, :] <= n[:, None]
    t = np.minimum(k[None, :] / n[:, None].astype(np.float64), 1.0)  # padding repeats the top
    lon = bottom_ll[:, 0, None] + t * (top_ll[:, 0, None] - bottom_ll[:, 0, None])
    lat = bottom_ll[:, 1, None] + t * (top_ll[:, 1, None] - bottom_ll[:, 1, None])
    ground = elevation(window=window, lon=lon.ravel(), lat=lat.ravel()).reshape(lon.shape)
    top = ground[np.arange(len(n)), n]
    peak = np.max(np.where(valid, ground, -np.inf), axis=1)
    down = np.where(valid[:, 1:], np.minimum(np.diff(ground, axis=1), 0.0), 0.0)
    return peak - top, -np.sum(down, axis=1)


def line_profiles(*, window: DemWindow, bottom_ll: F64, top_ll: F64, rules: Rules) -> tuple[F64, F64]:
    """The overshoot and counter-descent of every line, sampled exactly as a lift's own profile.

    Lines go in chunks whose candidate-by-sample matrices stay below the memory budget; each line's values do not
    depend on the chunk.

    Args:
        window: The terrain window.
        bottom_ll: Bottom stations (lon, lat), (m, 2).
        top_ll: Top stations (lon, lat), (m, 2).
        rules: The learned rules.

    Returns:
        The overshoot and the counter-descent of each line, m.
    """
    n = profile_steps(a=bottom_ll, b=top_ll, rules=rules)
    if n.size == 0:
        return np.zeros(0), np.zeros(0)
    rows = max(1, PROFILE_MATRIX_BYTES // (np.dtype(np.float64).itemsize * (int(n.max()) + 1)))
    parts = [
        _chunk_profiles(
            window=window, bottom_ll=bottom_ll[i : i + rows], top_ll=top_ll[i : i + rows], n=n[i : i + rows]
        )
        for i in range(0, n.size, rows)
    ]
    return np.concatenate([o for o, _ in parts]), np.concatenate([c for _, c in parts])


def range_notes(*, geo: LiftGeometry, rules: Rules) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Notes for values outside the typical p10-p90, warnings outside the extreme p1-p99 and for relaxed layouts.

    Args:
        geo: The built lift.
        rules: The learned rules.

    Returns:
        (notes, warnings), each a list of {field, band}.
    """
    lr = rules.lifts[geo.lift_type]
    incl = 100.0 * geo.rise / geo.length
    notes: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    for field, value, typ, ext in (
        ("length", geo.length, lr.length, lr.extreme.length),
        ("inclination", incl, lr.inclination, lr.extreme.inclination),
        ("vertical", geo.rise, lr.vertical, lr.extreme.vertical),
    ):
        if value < ext[0]:
            warnings.append({"field": field, "band": "low"})
        elif value > ext[1]:
            warnings.append({"field": field, "band": "high"})
        elif value < typ[0]:
            notes.append({"field": field, "band": "low"})
        elif value > typ[1]:
            notes.append({"field": field, "band": "high"})
    if geo.solution is None:
        warnings.append({"field": "pylons", "band": "none"})
    elif geo.solution.rung != Rung.STRICT:
        warnings.append({"field": "pylons", "band": geo.solution.rung.value})
    return notes, warnings
