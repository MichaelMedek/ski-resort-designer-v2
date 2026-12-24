# Copyright (c) 2026 Michael Medek
"""Lift build: orientation, minimum length, terrain profile, pylons on the feasibility ladder, the 3D cable.

It also gives the ride time and the typical/extreme notes. The origin decides only what counts as acceptable; capacity
is estimated elsewhere.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore import catenary
from skicore.constants import LIFT_PARAMS, MIN_LIFT_LENGTH_SPANS, PERCENT, PROFILE_MATRIX_BYTES
from skicore.errors import ContractError, Done, Refusal
from skicore.geo import F64, LocalFrame, pair_distance
from skicore.kinds import TRACKED, LiftMeasure, LiftOrigin, LiftType, Outcome, RefusalReason
from skicore.pylons import Ground, PylonSolution, place
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation, gradient_at, patch_edges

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
    ground: F64  # (n,) exact terrain height under each cable vertex, for the profile
    pylons: F64  # (k, 4) lon, lat, z_ground, z_top

    @property
    def n_pylons(self) -> int:
        """The number of pylons."""
        return len(self.pylons)

    @property
    def strict(self) -> bool:
        """Whether the lift has a strict layout; only a short real lift may have none."""
        return self.solution is not None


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
    """The straight line between the stations: local frame, positions, their distance and the terrain under them."""

    frame: LocalFrame
    pts: F64  # (n, 2) local positions, bottom to top
    s: F64  # (n,) horizontal distance from the bottom station, m
    ground: F64  # (n,) terrain height, NaN on no-data
    surface: Ground  # the exact bilinear terrain along the whole line


def _profile(*, window: DemWindow, a: F64, b: F64, rules: Rules) -> _Profile:
    """Sample the line at the resample step of real runs (half the coarser DEM cell side, the terrain resolution).

    The positions place the pylons; the exact bilinear terrain between them, through every patch-edge crossing and
    piece middle, is what the cable must clear. No-data stays NaN and is judged by the lift's origin.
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
    surface = Ground(s=t * length, z=ground, knot_s=knots * length, knot_z=z[: knots.size], mid_z=z[knots.size :])
    return _Profile(frame=frame, pts=xy[0, :] + t[:, None] * d, s=t * length, ground=ground, surface=surface)


def _chord(*, prof: _Profile, ends_z: F64) -> F64:
    """The straight line from station to station: a funicular's track, or a short real lift's cable without a layout.

    Returns:
        (n, 3) lon, lat, z.
    """
    pts = prof.pts
    t = np.linspace(0.0, 1.0, len(prof.s))
    line = prof.frame.lonlat_of(xy=pts[0, :] + t[:, None] * (pts[-1, :] - pts[0, :]))
    return np.column_stack((line, ends_z.item(0) + t * (ends_z.item(1) - ends_z.item(0))))


def _cable(*, prof: _Profile, sol: PylonSolution | None, ends_z: F64, sag: float) -> F64:
    """The 3D cable: catenaries between consecutive attachment points (stations and pylon tops).

    A short real lift without a layout keeps the owner's exception exactly: a straight cable from station to station.

    Returns:
        (n, 3) lon, lat, z.
    """
    if sol is None:
        return _chord(prof=prof, ends_z=ends_z)
    elif isinstance(sol, PylonSolution):
        return _spans(prof=prof, sol=sol, sag=sag)
    else:
        assert_never(sol)


def _spans(*, prof: _Profile, sol: PylonSolution, sag: float) -> F64:
    """The catenaries between consecutive attachments of a layout, one polyline.

    Returns:
        (n, 3) lon, lat, z.
    """
    pts, s = prof.pts, prof.s
    attach_s, attach_z = sol.attach_s, sol.attach_z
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


def _solved(*, sol: PylonSolution | None) -> Done[PylonSolution | None] | Refusal:
    """A pylon layout, or the refusal when none holds."""
    if sol is None:
        return Refusal(reason=RefusalReason.NO_PYLON_SOLUTION, detail={})
    elif isinstance(sol, PylonSolution):
        return Done(value=sol)
    else:
        assert_never(sol)


def _layout(*, origin: LiftOrigin, ground: Ground, lift_type: LiftType) -> Done[PylonSolution | None] | Refusal:
    """Lay out the pylons as the origin demands.

    A placed or generated lift without a strict layout is refused. A real lift is never refused: one shorter than three
    minimum spacings, where no pylon may stand, keeps a straight cable (None); a longer one without it is a defect.

    Returns:
        The layout, None for a short real lift without one, or a refusal.

    Raises:
        ContractError: A real lift of three minimum spacings or more has no strict layout.
    """
    sol = place(ground=ground, lift_type=lift_type)
    if origin in {LiftOrigin.GENERATED, LiftOrigin.PLACED}:
        return _solved(sol=sol)
    elif origin == LiftOrigin.REAL:
        short = float(ground.s[-1]) < min_length(lift_type=lift_type)
        if sol is None and not short:
            msg = f"a real {lift_type} of {float(ground.s[-1]):.0f} m has no strict pylon layout"
            raise ContractError(msg)
        elif sol is not None or short:
            return Done(value=sol)
        else:
            msg = "unreachable: a real lift has a layout, is short, or neither"
            raise ValueError(msg)
    else:
        assert_never(origin)


def _track(*, s: F64, ground: F64) -> PylonSolution:
    """A funicular: no pylons, its straight track joins the two stations at the terrain, through or on it.

    Returns:
        The pylon-free layout.
    """
    return PylonSolution(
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
    """
    if not bool(np.all(np.isfinite(prof.surface.knot_z)) and np.all(np.isfinite(prof.surface.mid_z))):
        return _outside_terrain(origin=origin)
    elif (length := prof.s.item(-1)) <= 0:
        return Refusal(reason=RefusalReason.SAME_STATION, detail={})
    elif origin == LiftOrigin.GENERATED and not climbs(ground=prof.ground, lift_type=lift_type, rules=rules):
        return Refusal(reason=RefusalReason.LINE_PROFILE, detail={})
    elif origin in {LiftOrigin.PLACED, LiftOrigin.GENERATED} and length < min_length(lift_type=lift_type):
        return Refusal(
            reason=RefusalReason.LIFT_TOO_SHORT,
            detail={"length": round(length), "minimum": round(min_length(lift_type=lift_type))},
        )
    elif not (origin in {LiftOrigin.PLACED, LiftOrigin.GENERATED} and length < min_length(lift_type=lift_type)):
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


def _line(*, prof: _Profile, sol: PylonSolution | None, ends_z: F64, lift_type: LiftType) -> F64:
    """The 3D line a lift travels: its straight track, or its cable between stations and pylon tops.

    Returns:
        (n, 3) lon, lat, z.
    """
    if lift_type in TRACKED:  # the straight track between the stations, through or on the terrain
        return _chord(prof=prof, ends_z=ends_z)
    if lift_type not in TRACKED:
        return _cable(prof=prof, sol=sol, ends_z=ends_z, sag=LIFT_PARAMS[lift_type].sag)
    msg = "unreachable: a lift is tracked or not"
    raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class _Built:
    """An accepted line: its stations, profile and layout."""

    bottom: F64
    top: F64
    prof: _Profile
    sol: PylonSolution | None


def _geometry(*, built: _Built, lift_type: LiftType, window: DemWindow, rules: Rules) -> LiftGeometry:
    """The 3D cable, its profile on the exact terrain under every cable vertex, and the pylons of an accepted layout.

    The ride time is the inclined length at the type's learned mean speed between the stations.
    """
    p = LIFT_PARAMS[lift_type]
    prof = built.prof
    length = prof.s.item(-1)
    rise = built.top.item(2) - built.bottom.item(2)
    inclined = float(np.hypot(length, rise))
    ends_z = np.asarray(
        (prof.ground.item(0) + p.station_height, prof.ground.item(-1) + p.station_height), dtype=np.float64
    )
    cable = _line(prof=prof, sol=built.sol, ends_z=ends_z, lift_type=lift_type)
    offset = prof.frame.xy_of(lonlat=cable[:, :2]) - prof.pts[0, :]
    return LiftGeometry(
        lift_type=lift_type,
        bottom=built.bottom,
        top=built.top,
        length=length,
        rise=rise,
        inclined_length=inclined,
        ride_time=inclined / rules.lifts[lift_type].speed,
        solution=built.sol,
        cable=cable,
        along=np.hypot(offset[:, 0], offset[:, 1]),
        ground=elevation(window=window, lon=cable[:, 0], lat=cable[:, 1]),  # the surface the verdict judged
        pylons=_pylon_rows(prof=prof, sol=built.sol),
    )


@dataclass(frozen=True, eq=False)
class LiftLine:
    """A lift to build: its two stations (lon, lat) in either order, its type and where it comes from."""

    a: F64
    b: F64
    lift_type: LiftType
    origin: LiftOrigin


def lower_first(*, z: F64) -> bool:
    """Whether the first of two stations at heights z is the bottom; equal heights keep their order."""
    return bool(z.item(0) <= z.item(1))


def build(*, line: LiftLine, window: DemWindow, rules: Rules) -> Done[LiftGeometry] | Refusal:
    """Build a lift between two stations (lon, lat) in either order; the lower one becomes the bottom.

    Args:
        line: The two stations (lon, lat), the lift type, and the origin that decides what counts as acceptable: a
            user click, the planner, or imported real data.
        window: The loaded DEM window.
        rules: The learned rules.

    Returns:
        The lift geometry, or the refusal of an unacceptable line.
    """
    ends = elevation(
        window=window,
        lon=np.asarray((line.a.item(0), line.b.item(0)), dtype=np.float64),
        lat=np.asarray((line.a.item(1), line.b.item(1)), dtype=np.float64),
    )
    known = bool(np.isfinite(ends.item(0)) and np.isfinite(ends.item(1)))
    if not known:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    elif known:
        return _build_on(line=line, ends=ends, window=window, rules=rules)
    else:
        assert_never(known)


def _build_on(*, line: LiftLine, ends: F64, window: DemWindow, rules: Rules) -> Done[LiftGeometry] | Refusal:
    """Build a lift whose two stations lie on known terrain at the elevations `ends`, the lower one the bottom."""
    a, b, lift_type, origin = line.a, line.b, line.lift_type, line.origin
    za, zb = ends.item(0), ends.item(1)
    if not lower_first(z=ends):
        a, b, za, zb = b, a, zb, za
    elif lower_first(z=ends):
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)
    prof = _profile(window=window, a=a, b=b, rules=rules)
    refusal = _refusal(prof=prof, lift_type=lift_type, origin=origin, rules=rules)
    if isinstance(refusal, Refusal):
        return refusal
    elif refusal is None:
        return _laid(prof=prof, ends=((a, za), (b, zb)), line=line, window=window, rules=rules)
    else:
        assert_never(refusal)


def _laid(
    *,
    prof: _Profile,
    ends: tuple[tuple[F64, float], tuple[F64, float]],
    line: LiftLine,
    window: DemWindow,
    rules: Rules,
) -> Done[LiftGeometry] | Refusal:
    """The geometry of an acceptable lift line from its bottom to its top station, or the refusal of its layout."""
    (a, za), (b, zb) = ends
    lift_type, origin = line.lift_type, line.origin
    sol: Done[PylonSolution | None] | Refusal
    if lift_type in TRACKED:
        sol = Done(value=_track(s=prof.s, ground=prof.ground))
    elif lift_type not in TRACKED:
        sol = _layout(origin=origin, ground=prof.surface, lift_type=lift_type)
    else:
        msg = "unreachable: a lift is tracked or not"
        raise ValueError(msg)
    if sol.kind == Outcome.REFUSED:
        return sol
    elif sol.kind == Outcome.DONE:
        bottom = np.asarray((a.item(0), a.item(1), za), dtype=np.float64)
        top = np.asarray((b.item(0), b.item(1), zb), dtype=np.float64)
        built = _Built(bottom=bottom, top=top, prof=prof, sol=sol.value)
        return Done(value=_geometry(built=built, lift_type=lift_type, window=window, rules=rules))
    else:
        assert_never(sol)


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

    Returns:
        A boolean per line.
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

    Returns:
        One array per measure.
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
    prof = _profile(window=window, a=bottom_ll, b=top, rules=rules)
    k = int(np.argmax(prof.ground))
    while k < prof.ground.size - 1:
        top = prof.frame.lonlat_of(xy=prof.pts[k : k + 1, :])[0, :]
        prof = _profile(window=window, a=bottom_ll, b=top, rules=rules)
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

    Returns:
        The largest depth below the chord as a share of the rise.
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


def range_notes(*, geo: LiftGeometry, rules: Rules) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Notes for values outside the typical p10-p90, warnings outside the extreme p1-p99 and for a missing pylon layout.

    Args:
        geo: The built lift.
        rules: The learned rules.

    Returns:
        (notes, warnings), each a list of {field, band}.
    """
    lr = rules.lifts[geo.lift_type]
    incl = PERCENT * geo.rise / geo.length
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
        elif typ[0] <= value <= typ[1]:
            continue  # typical: neither a note nor a warning
        else:
            msg = f"unreachable: lift {field} {value} lies in no band"
            raise ValueError(msg)
    if geo.solution is None:
        warnings.append({"field": "pylons", "band": "none"})
    elif isinstance(geo.solution, PylonSolution):
        pass  # a lift with its layout carries no warning for it
    else:
        assert_never(geo.solution)
    return notes, warnings
