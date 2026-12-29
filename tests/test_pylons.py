# Copyright (c) 2026 Michael Medek
"""Pylon feasibility judges the whole final cable beyond the stations' boxes; each catenary sags its design share.

Inside a station's fixed box the rope rises over the station's cut; beyond the boxes the cable keeps the clearance, at
and between profile points. Terrain: a ramp, optionally with a ridge next to the bottom station, or a profile quadratic
per piece like bilinear terrain.
"""

import math
import time
import warnings
from dataclasses import replace

import numpy as np
import pytest
from backtest import session_for
from numpy.typing import NDArray
from sets import area, area_json, area_window, learning_set

from skicore.api import Session
from skicore.catenary import fit, height, params
from skicore.constants import (
    BANK_SLOPE,
    DEM_CELL_ARCSEC,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    LIFT_PARAMS,
    STATION_PLAN,
    STATION_ROPE_ANGLE_DEG,
    TRACK_GAUGE_M,
)
from skicore.errors import Done, Refusal
from skicore.geo import F64, LocalFrame, frame_for
from skicore.grading import graded_triangles, track_rows
from skicore.kinds import LiftOrigin, LiftType, Outcome
from skicore.lifts import LiftGeometry, LiftLine, build, min_length
from skicore.pylons import Ground, PylonSolution, lowest_pylon, place, rope_exit, station_boxes
from skicore.rules import Rules
from skicore.ski import rope_heights
from skicore.terrain import DemRect, DemWindow, elevation

ROW0, COL0 = 5000, 10000
# No graded earthwork lies over a line built on its own.
NO_FILLS = np.zeros((0, 4))
BOTTOM_J, TOP_J, RIDGE_J, ROW = 2, 32, 3, 2


def _window(*, ridge: float) -> DemWindow:
    values = np.tile(1000.0 + 10.0 * np.arange(40), (5, 1))
    values[:, RIDGE_J] += ridge
    return DemWindow(rects=(DemRect(values=values.astype(np.float32), row0=ROW0, col0=COL0),))


def _centre(*, i: int, j: int) -> F64:
    lon = (DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (COL0 + j + 0.5)) / 3600.0
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (ROW0 + i + 0.5)) / 3600.0
    return np.asarray((lon, lat), dtype=np.float64)


def _chairlift(*, ridge: float, origin: LiftOrigin, rules: Rules) -> Done[LiftGeometry] | Refusal:
    line = LiftLine(
        a=_centre(i=ROW, j=BOTTOM_J), b=_centre(i=ROW, j=TOP_J), lift_type=LiftType.CHAIRLIFT, origin=origin
    )
    return build(line=line, window=_window(ridge=ridge), rules=rules)


def _built(*, res: Done[LiftGeometry] | Refusal) -> LiftGeometry:
    assert res.kind == Outcome.DONE
    return res.value


def _beyond_boxes(*, geo: LiftGeometry) -> NDArray[np.bool_]:
    """Which cable vertices lie beyond both stations' fixed boxes, where the cable keeps the type's clearance."""
    return np.asarray((geo.along > geo.boxes[0]) & (geo.along < geo.length - geo.boxes[1]))


def _least_clearance_beyond_boxes(*, geo: LiftGeometry) -> float:
    """The least height of the cable above the exact terrain under its vertices beyond the boxes, m."""
    return float(np.min((geo.cable[:, 2] - geo.ground)[_beyond_boxes(geo=geo)]))


@pytest.mark.parametrize("ridge", [0.0, 10.0])
def test_the_displayed_ground_is_the_exact_terrain_under_every_cable_vertex(ridge: float, rules: Rules) -> None:
    # Regression: the profile showed the ground interpolated linearly between the placement samples, so it could not
    # show terrain those samples missed; it is the same bilinear surface the verdict judges, which the cable clears by
    # the clearance beyond the stations' boxes.
    geo = _built(res=_chairlift(ridge=ridge, origin=LiftOrigin.PLACED, rules=rules))
    assert geo.strict
    assert geo.n_pylons > 0
    exact = elevation(window=_window(ridge=ridge), lon=geo.cable[:, 0], lat=geo.cable[:, 1])
    assert np.array_equal(geo.ground, exact)
    assert _least_clearance_beyond_boxes(geo=geo) >= LIFT_PARAMS[LiftType.CHAIRLIFT].clearance - 1e-6


@pytest.mark.parametrize("ridge", [0.0, 10.0, 40.0])
def test_every_rendered_pylon_carries_the_cable_and_stands_on_the_exact_terrain(ridge: float, rules: Rules) -> None:
    # Regression: the rendered pylons stood on ground interpolated from the coarse profile, while the placer checked
    # the exact terrain at more positions, so a rendered head could miss the cable it carries.
    geo = _built(res=_chairlift(ridge=ridge, origin=LiftOrigin.PLACED, rules=rules))
    assert geo.n_pylons > 0
    head = geo.pylons[:, 3]
    assert np.all(np.min(np.abs(head[:, None] - geo.cable[None, :, 2]), axis=1) < 1e-9)
    exact = elevation(window=_window(ridge=ridge), lon=geo.pylons[:, 0], lat=geo.pylons[:, 1])
    assert np.allclose(geo.pylons[:, 2], exact, atol=1e-6)


@pytest.mark.parametrize("ridge", [10.0, 40.0])
def test_a_ridge_next_to_a_station_gets_a_strict_layout_whose_cable_clears_it(ridge: float, rules: Rules) -> None:
    """Owner rule: inside a station's fixed box the rope rises over the cut the station's grading makes under it.

    Regression: the greedy search placed pylons only at the coarse profile positions and never within the minimum
    spacing of a station, so a ridge there left the lift without any layout. The ridge stands in the bottom station's
    box, where the rope rises over the cut and under the natural ground; beyond the boxes the cable keeps the clearance.
    """
    for origin in (LiftOrigin.PLACED, LiftOrigin.REAL):
        geo = _built(res=_chairlift(ridge=ridge, origin=origin, rules=rules))
        assert geo.strict
        assert _least_clearance_beyond_boxes(geo=geo) >= LIFT_PARAMS[LiftType.CHAIRLIFT].clearance - 1e-6
        assert float(np.min((geo.cable[:, 2] - geo.ground)[~_beyond_boxes(geo=geo)])) < 0.0


def test_terrain_no_cable_can_clear_gets_the_layout_keeping_the_greatest_clearance_placed_or_real(rules: Rules) -> None:
    """Owner rule: every lift gets a pylon layout and a resort always loads; no lift is refused for its pylons.

    Regression: a wall beside the bottom station that no pylon height can clear refused a drawn lift and stopped the
    planner for a real lift of three minimum spacings or more; both take the layout keeping the greatest clearance.
    """
    for origin in (LiftOrigin.PLACED, LiftOrigin.REAL):
        geo = _built(res=_chairlift(ridge=600.0, origin=origin, rules=rules))
        assert isinstance(geo.solution, PylonSolution)
        assert not geo.strict
        assert geo.n_pylons > 0
        assert _least_clearance_beyond_boxes(geo=geo) < LIFT_PARAMS[LiftType.CHAIRLIFT].clearance


@pytest.mark.parametrize("rise", [0.0, 0.5, 1.0, -1.5])
def test_the_cable_sags_by_the_design_share_below_its_chord(rise: float) -> None:
    # Regression: a = L / (8 sag) holds only for level spans; a span rising 100 % sagged 41 % more than designed.
    sag, length = LIFT_PARAMS[LiftType.GONDOLA].sag, 300.0
    c = fit(x0=0.0, z0=1000.0, x1=length, z1=1000.0 + rise * length, sag=sag)
    ends = c.z(x=np.asarray((0.0, length)))
    mid = float(c.z(x=np.asarray(length / 2)))
    assert ends.tolist() == pytest.approx([1000.0, 1000.0 + rise * length])
    assert float(np.mean(ends)) - mid == pytest.approx(sag * length, rel=1e-9)


# A surface lift's span from exit to exit, the rope level at the station height out of both stations on ground at 0 m.
_EXIT = rope_exit(lift_type=LiftType.SURFACE_LIFT)
_CABLE = fit(
    x0=_EXIT,
    z0=LIFT_PARAMS[LiftType.SURFACE_LIFT].station_height,
    x1=80.0 - _EXIT,
    z1=LIFT_PARAMS[LiftType.SURFACE_LIFT].station_height,
    sag=LIFT_PARAMS[LiftType.SURFACE_LIFT].sag,
)


def _hugged_profile(*, margin: float, bulge: float) -> Ground:
    """A surface lift whose ground at two neighbouring points beyond the boxes lies `margin` below the pylon-free cable.

    Its hangers ride on the snow from station to station, so that cable only stays above the bare terrain. The exact
    terrain between those two points rises `bulge` above their straight chord in the middle.
    """
    s = np.arange(0.0, 81.0, 10.0)
    z = np.full(s.size, -20.0)  # far below the cable elsewhere, so both boxes end at their exits
    z[0] = z[-1] = 0.0
    z[3:5] = _CABLE.z(x=s[3:5]) - margin
    mid = 0.5 * (z[:-1] + z[1:])
    mid[3] += bulge
    return Ground(s=s, knot_s=s, knot_z=z, mid_z=mid, covers=np.zeros((0, 3)), fills=NO_FILLS)


def test_a_cable_dipping_below_the_ground_between_profile_points_takes_a_pylon() -> None:
    """Owner rule: beyond the stations' boxes the cable clears the exact terrain everywhere in every span.

    Regression: only the profile points were checked, so a convex cable sagging below a straight stretch of ground
    between two points it barely cleared passed the verdict, here the T-bar's station to station span over the snow.
    """
    assert station_boxes(ground=_hugged_profile(margin=1.0, bulge=0.0), lift_type=LiftType.SURFACE_LIFT) == (
        _EXIT,
        _EXIT,
    )
    dipping = place(ground=_hugged_profile(margin=0.02, bulge=0.0), lift_type=LiftType.SURFACE_LIFT)
    assert dipping.full
    assert dipping.s.size > 0
    clear = place(ground=_hugged_profile(margin=1.0, bulge=0.0), lift_type=LiftType.SURFACE_LIFT)
    assert clear.full
    assert clear.s.size == 0


def test_terrain_bulging_through_the_cable_between_profile_points_takes_a_pylon() -> None:
    """Owner rule: beyond the stations' boxes the cable clears the exact terrain everywhere in every span.

    Regression: the verdict took the ground as linear between profile points, so bilinear terrain curving above the
    chord between two points the cable cleared by a metre passed; the exact quadratic piece is judged.
    """
    hugged = _hugged_profile(margin=1.0, bulge=0.0)
    gap = float(_CABLE.z(x=np.asarray(35.0))) - float(hugged.mid_z[3])
    under = place(ground=_hugged_profile(margin=1.0, bulge=gap - 0.05), lift_type=LiftType.SURFACE_LIFT)
    assert under.s.size == 0
    through = place(ground=_hugged_profile(margin=1.0, bulge=gap + 0.05), lift_type=LiftType.SURFACE_LIFT)
    assert through.full
    assert through.s.size > 0


@pytest.mark.parametrize("bulge", [0.0, 1e-300, -1e-300, 5.0, -5.0])
def test_the_verdict_on_straight_concave_and_convex_pieces_never_warns(bulge: float) -> None:
    # Regression: the turning point of every piece was divided by a clipped coefficient, which overflowed on straight
    # pieces; it is computed only on concave pieces, so no piece raises a floating-point warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        place(ground=_hugged_profile(margin=1.0, bulge=bulge), lift_type=LiftType.SURFACE_LIFT)


@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_every_real_lift_of_the_learning_set_gets_a_layout_nine_in_ten_a_strict_one_in_a_split_second(
    rules_text: str,
) -> None:
    """Owner rule: every lift gets a pylon layout and a resort always loads, nine in ten real lifts a strict one.

    Each resort loads whole, so every cable clears the final shown ground, its slopes', tracks' and platforms' graded
    fills included. Only a real lift shorter than three minimum spacings keeps its straight cable, and at least 90 % of
    the real lifts clear fully. Owner bar: a layout takes less than a second at the 99th percentile of the lifts.
    """
    seconds, strict = [], 0
    for row in learning_set():
        a = area(area_id=row.id)
        s = session_for(rules_text=rules_text, areas=[area_json(area_id=row.id)], win=area_window(boxes=(a.bbox,)))
        for geo in (info.geo for info in s.der().lifts.values()):
            assert isinstance(geo.solution, PylonSolution) or geo.length < min_length(lift_type=geo.lift_type)
            strict += int(geo.strict)
            t = time.perf_counter()
            place(ground=geo.surface, lift_type=geo.lift_type)
            seconds.append(time.perf_counter() - t)
    assert strict >= 0.9 * len(seconds)
    assert float(np.percentile(seconds, 99)) < 1.0


def _bowl(*, length: float, step: float) -> Ground:
    """Ground far below every cable between two stations at 0 m: any spacing the type allows holds."""
    s = np.arange(0.0, length + step / 2, step)
    z = np.full(s.size, -500.0)
    z[0] = z[-1] = 0.0
    return Ground(s=s, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:]), covers=np.zeros((0, 3)), fills=NO_FILLS)


def test_a_line_of_twice_the_least_spacing_adds_its_two_spacing_knots_once() -> None:
    # Regression: the knots at the least spacing from either station coincide on such a line and made a zero-length
    # terrain piece, a division by zero in the verdict.
    span_min = LIFT_PARAMS[LiftType.CHAIRLIFT].span_min
    s = np.asarray((0.0, 0.7 * span_min, 2.0 * span_min))
    z = np.asarray((0.0, 30.0, 60.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        place(
            ground=Ground(
                s=s, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:]), covers=np.zeros((0, 3)), fills=NO_FILLS
            ),
            lift_type=LiftType.CHAIRLIFT,
        )


def _flat(*, length: float, step: float) -> Ground:
    """Level ground at 0 m between two stations."""
    s = np.arange(0.0, length + step / 2, step)
    z = np.zeros(s.size)
    return Ground(s=s, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:]), covers=np.zeros((0, 3)), fills=NO_FILLS)


def test_over_a_deep_bowl_every_pylon_stands_at_the_least_height_and_no_more_stand_than_needed() -> None:
    p = LIFT_PARAMS[LiftType.CHAIRLIFT]
    sol = place(ground=_bowl(length=1.5 * p.span_max, step=10.0), lift_type=LiftType.CHAIRLIFT)
    assert sol.full
    assert sol.height.tolist() == [np.ceil(p.clearance)]


def _cable_at(*, sol: PylonSolution, sag: float, x: F64) -> F64:
    """The height of a layout's cable at positions x between its exits, each on the catenary of its span, m."""
    a, x_m, z_c = params(x0=sol.attach_s[:-1], z0=sol.attach_z[:-1], x1=sol.attach_s[1:], z1=sol.attach_z[1:], sag=sag)
    k = np.clip(np.searchsorted(sol.attach_s, x, side="right") - 1, 0, sol.attach_s.size - 2)
    return height(a=a[k], x_m=x_m[k], z_c=z_c[k], x=x)


def test_a_rope_climbs_out_of_its_box_under_the_station_angle_and_clears_the_ground_beyond_it() -> None:
    """Regression (owner, Ischgl Gratbahn): a rope runs level out of its station and never climbs steeper than 30 deg.

    On level ground it leaves at the station height at its exit tower, the first and the last pylon's heads stand under
    the 30 degree line from their exit, and the station's fixed box ends where the line half as steep reaches the top
    of the lowest pylon; beyond the boxes the cable keeps the clearance in every span, the station spans too.
    """
    lift_type = LiftType.CHAIRLIFT
    p = LIFT_PARAMS[lift_type]
    length, exit_ = p.span_max + p.span_min, rope_exit(lift_type=lift_type)
    ground = _flat(length=length, step=10.0)
    angle = math.radians(STATION_ROPE_ANGLE_DEG)
    box = exit_ + (lowest_pylon(lift_type=lift_type) - p.station_height) / math.tan(angle / 2.0)
    assert station_boxes(ground=ground, lift_type=lift_type) == pytest.approx((box, box))
    sol = place(ground=ground, lift_type=lift_type)
    assert sol.full
    assert sol.attach_s[[0, -1]].tolist() == pytest.approx([exit_, length - exit_])
    assert sol.attach_z[[0, -1]].tolist() == pytest.approx([p.station_height, p.station_height])
    run = np.asarray((sol.s[0] - exit_, length - exit_ - sol.s[-1]))
    assert np.all(sol.attach_z[[1, -2]] <= p.station_height + run * math.tan(angle))
    x = np.linspace(box, length - box, 4001)
    assert float(np.min(_cable_at(sol=sol, sag=p.sag, x=x))) >= p.clearance - 1e-9


def test_a_long_tram_over_a_deep_valley_is_laid_out_without_judging_every_pair_of_places() -> None:
    """Owner rule: the layout of least total pylon height, so none at all wherever the cable from exit to exit holds.

    Regression: every pair of places was judged first, quadratic in the places and cubic in the pieces for a tram's
    unlimited span; no pylon costs least, so the span from station to station is judged before any other.
    """
    sol = place(ground=_bowl(length=6000.0, step=2.0), lift_type=LiftType.AERIAL_TRAM)
    assert sol.full
    assert sol.s.size == 0


@pytest.mark.parametrize("lift_type", list(LiftType))
def test_a_line_over_a_station_standing_far_above_its_terrain_still_gets_a_layout(lift_type: LiftType) -> None:
    """Owner rule: every lift gets a pylon layout, so accepting a proposal or loading a resort never stops for one.

    Regression: accepting an Extend proposal crashed, as the search for the best clearance started below the line's
    own terrain only, and no layout held over another station whose top stands higher still. It starts below every
    station top under the line too, and a pylon stands right at the edge of the plan it may not stand in.
    """
    p = LIFT_PARAMS[lift_type]
    s = np.arange(0.0, 401.0, 10.0)
    z = 0.2 * s
    plan = (195.0, 215.0, float(np.max(z)) + p.pylon_height + 100.0)
    ground = Ground(s=s, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:]), covers=np.asarray([plan]), fills=NO_FILLS)
    sol = place(ground=ground, lift_type=lift_type)
    assert not sol.full
    assert not np.any((sol.s > plan[0]) & (sol.s < plan[1]))
    assert plan[0] in sol.s.tolist()


def test_a_short_real_lift_without_a_layout_keeps_a_straight_cable(rules: Rules) -> None:
    # Regression: the owner's exception for a real lift too short for a pylon fell through to a sagging catenary; it
    # allows only the straight cable from station to station.
    line = LiftLine(
        a=_centre(i=ROW, j=BOTTOM_J),
        b=_centre(i=ROW, j=BOTTOM_J + 3),
        lift_type=LiftType.CHAIRLIFT,
        origin=LiftOrigin.REAL,
    )
    geo = _built(res=build(line=line, window=_window(ridge=600.0), rules=rules))
    assert geo.length < min_length(lift_type=LiftType.CHAIRLIFT)
    assert geo.n_pylons == 0
    assert not geo.strict
    z = geo.cable[:, 2]
    assert np.allclose(z, np.linspace(z[0], z[-1], z.size))


@pytest.mark.parametrize("ridge", [0.0, 10.0, 40.0])
def test_every_pylon_stands_as_low_as_its_spans_allow_in_whole_metres(ridge: float, rules: Rules) -> None:
    # Owner decision: chairlift and gondola pylons all stood at one tall height; each now stands at the least
    # whole-metre height from the clearance up at which both its spans still hold, so even ground carries lower pylons
    # than a ridge, and the cable keeps the clearance beyond the stations' boxes.
    p = LIFT_PARAMS[LiftType.CHAIRLIFT]
    geo = _built(res=_chairlift(ridge=ridge, origin=LiftOrigin.PLACED, rules=rules))
    assert geo.strict
    tall = geo.pylons[:, 3] - geo.pylons[:, 2]
    assert np.all(tall >= np.ceil(p.clearance) - 1e-9)
    assert np.all(tall <= p.pylon_height + 1e-9)
    assert np.allclose(tall, np.round(tall), atol=1e-6)
    assert float(np.min(tall)) < p.pylon_height
    assert _least_clearance_beyond_boxes(geo=geo) >= p.clearance - 1e-6


# A fill bank across a level line beyond the boxes: up from the ground to its crest and down again, m along the line.
_BANK_S = (100.0, 125.0, 150.0)
_BANK_CREST_M = 4.0


def _banked(*, length: float) -> tuple[Ground, F64, F64]:
    """Level ground at 0 m with a graded fill bank across it, and the shown surface's corners along the line."""
    a, crest, b = _BANK_S
    fills = np.asarray([[a, crest, 0.0, _BANK_CREST_M], [crest, b, _BANK_CREST_M, 0.0]])
    corners_s = np.asarray([0.0, a, crest, b, length])
    corners_z = np.asarray([0.0, 0.0, _BANK_CREST_M, 0.0, 0.0])
    ground = _flat(length=length, step=10.0)
    return replace(ground, fills=fills), corners_s, corners_z


def test_beyond_the_boxes_the_cable_clears_the_graded_fill_and_every_pylon_stands_on_it() -> None:
    """Owner rule: beyond the boxes the cable keeps the clearance above the final shown surface, its graded fills too.

    Regression (owner, Langeggbahn at Soelden): a run's fill bank lifted the shown snow 9 m around a tower the planner
    laid out over the bare terrain, so the chairs ran under the snow. The layout clears the terrain raised to every
    graded fill, its pylons stand on it, and the boxes and the 30 degree lines stay on the bare terrain.
    """
    lift_type = LiftType.CHAIRLIFT
    p = LIFT_PARAMS[lift_type]
    length = 2.0 * p.span_max
    banked, corners_s, corners_z = _banked(length=length)
    bare = _flat(length=length, step=10.0)
    assert station_boxes(ground=banked, lift_type=lift_type) == station_boxes(ground=bare, lift_type=lift_type)
    lo, hi = station_boxes(ground=banked, lift_type=lift_type)
    x = np.linspace(lo, length - hi, 8001)
    surface = np.interp(x, corners_s, corners_z)
    over_bare = place(ground=bare, lift_type=lift_type)
    assert float(np.min(_cable_at(sol=over_bare, sag=p.sag, x=x) - surface)) < p.clearance
    sol = place(ground=banked, lift_type=lift_type)
    assert sol.full
    assert float(np.min(_cable_at(sol=sol, sag=p.sag, x=x) - surface)) >= p.clearance - 1e-9
    feet = sol.attach_z[1:-1] - sol.height
    assert feet.tolist() == pytest.approx(np.interp(sol.s, corners_s, corners_z).tolist(), abs=1e-9)


def test_the_cable_clears_a_fill_where_it_crosses_the_terrain_inside_a_profile_piece() -> None:
    # Regression: the ground over a fill is the higher of the two, which kinks where a fill crosses the terrain; with
    # no knot there a piece's quadratic cut the kink and the cable could dip below the fill or the terrain beside it.
    lift_type = LiftType.CHAIRLIFT
    p = LIFT_PARAMS[lift_type]
    length = 2.0 * p.span_max
    ground = _flat(length=length, step=10.0)
    rising = replace(ground, knot_z=0.05 * ground.knot_s, mid_z=0.05 * (ground.knot_s[:-1] + 5.0))
    level = 0.05 * 203.0  # the terrain reaches the fill's level 3 m into the piece from 200 to 210 m
    banked = replace(rising, fills=np.asarray([[150.0, 260.0, level, level]]))
    lo, hi = station_boxes(ground=banked, lift_type=lift_type)
    x = np.linspace(lo, length - hi, 8001)
    sol = place(ground=banked, lift_type=lift_type)
    shown = np.where((x >= 150.0) & (x <= 260.0), np.maximum(0.05 * x, level), 0.05 * x)
    assert sol.full
    assert float(np.min(_cable_at(sol=sol, sag=p.sag, x=x) - shown)) >= p.clearance - 1e-9


SOELDEN = "78e5f98d8527df7216b08962f372659abcd4f711"


def _shown_bound(*, geo: LiftGeometry, at: F64, window: DemWindow) -> F64:
    """The bound of the shown ground under a lift at distances along it: its terrain raised to every graded plane."""
    lon, lat = (np.interp(at, geo.along, geo.cable[:, k]) for k in (0, 1))
    f = geo.surface.fills
    covered = (at[:, None] >= f[None, :, 0]) & (at[:, None] <= f[None, :, 1])
    planes = f[None, :, 2] + (f[None, :, 3] - f[None, :, 2]) * (at[:, None] - f[None, :, 0]) / (f[:, 1] - f[:, 0])
    return np.asarray(
        np.maximum(elevation(window=window, lon=lon, lat=lat), np.max(np.where(covered, planes, -np.inf), axis=1))
    )


def test_the_langeggbahn_chairs_clear_the_shown_snow_where_run_11s_fill_bank_lifts_it(rules_text: str) -> None:
    """Owner rule: the cable clears the final shown surface; every pylon stands on it, its head as laid out.

    Regression (owner, Soelden): run 11 crosses a steep side slope beside the Langeggbahn's second tower, and its fill
    lifted the shown snow there, so the tower drew as a stub and the chairs ran under the snow. The layout now stands
    on that fill and the chairs pass above it beyond the stations' boxes. Over the side slope, steeper than the norm
    bank slope, the fill bank stands as a retaining wall at the belt's edge along its whole length (owner rule), the
    belt metres above the terrain and the side slope beyond its edge untouched.
    """
    a = area(area_id=SOELDEN)
    win = area_window(boxes=(a.bbox,))
    s = session_for(rules_text=rules_text, areas=[area_json(area_id=SOELDEN)], win=win)
    info = next(x for x in s.der().lifts.values() if x.name == "Langeggbahn")
    geo, sol = info.geo, info.geo.solution
    assert isinstance(sol, PylonSolution)
    at = np.linspace(250.0, 270.0, 21)
    lon, lat = (np.interp(at, geo.along, geo.cable[:, k]) for k in (0, 1))
    off = _shown_bound(geo=geo, at=at, window=win) - elevation(window=win, lon=lon, lat=lat)
    # The line crosses run 11's belt from 262 m on, and the side slope beside its walled edge before that.
    on_belt = at >= 262.0
    assert float(np.min(off[on_belt])) > 3.0
    assert np.allclose(off[~on_belt], 0.0)
    beyond = (sol.s > geo.boxes[0]) & (sol.s < geo.length - geo.boxes[1])
    feet = (sol.attach_z[1:-1] - sol.height)[beyond]
    assert feet.tolist() == pytest.approx(_shown_bound(geo=geo, at=sol.s[beyond], window=win).tolist(), abs=0.01)
    along = np.arange(geo.boxes[0], geo.length - geo.boxes[1], 1.0)
    chairs = rope_heights(geo=geo, at=along, levels=info.levels) - LIFT_PARAMS[geo.lift_type].station_height
    assert float(np.min(chairs - _shown_bound(geo=geo, at=along, window=win))) > 0.0


def _top_bank(*, lift_type: LiftType, length: float, grade: float) -> tuple[Ground, F64]:
    """A line climbing at a grade to a top station whose platform's end bank runs down it to the terrain.

    Returns:
        The ground with the bank as its fill, and the bank's stretch [toe, front, z0, z1] along the line, m.
    """
    ground = _flat(length=length, step=10.0)
    rising = replace(ground, knot_z=grade * ground.knot_s, mid_z=grade * (ground.knot_s[:-1] + 5.0))
    front = length - STATION_PLAN[lift_type].front
    toe = length - (BANK_SLOPE * STATION_PLAN[lift_type].front) / (BANK_SLOPE - grade)
    bank = np.asarray([[toe, front, grade * toe, grade * length]])
    return replace(rising, fills=bank), bank[0]


def test_a_rope_leaving_its_top_station_over_its_own_platforms_fill_bank_first_rises_to_its_clearance() -> None:
    """Owner rule: a rope leaving its station first rises to its clearance; before that it only stays above the snow.

    Regression (owner, Soelden and Hochzeiger top stations): a top station's own platform bank is still a fill at the
    exit, so the level rope stands only its station height and two thirds of the exit's run above the shown snow
    there, short of the clearance, and no layout was strict. The cable keeps the clearance from twice the distance past
    the exit at which the station's 30 degree line first stands it above the shown ground.
    """
    lift_type = LiftType.CHAIRLIFT
    p = LIFT_PARAMS[lift_type]
    length, grade = 2.0 * p.span_max, 0.3
    banked, bank = _top_bank(lift_type=lift_type, length=length, grade=grade)
    exit_ = length - rope_exit(lift_type=lift_type)
    sol = place(ground=banked, lift_type=lift_type)
    assert sol.full
    x = np.linspace(station_boxes(ground=banked, lift_type=lift_type)[0], exit_, 20001)
    on_bank = (x >= bank[0]) & (x <= bank[1])
    shown = np.maximum(grade * x, np.where(on_bank, bank[3] - BANK_SLOPE * (bank[1] - x), -np.inf))
    run = exit_ - x
    line = sol.attach_z[-1] + run * np.tan(np.arctan(-grade) + math.radians(STATION_ROPE_ANGLE_DEG))
    d30 = float(np.min(run[line - shown >= p.clearance]))
    assert d30 > 0.0
    gap = _cable_at(sol=sol, sag=p.sag, x=x) - shown
    assert float(np.min(gap[run >= 2.0 * d30])) >= p.clearance - 1e-9
    assert float(np.min(gap)) >= -1e-9


def test_where_no_layout_clears_a_stretch_only_that_stretch_runs_close_to_the_ground() -> None:
    """Owner rule: a real lift on terrain no layout clears runs close to the ground once, at worst.

    Regression (Sonnenbahn, Ischgl): the fallback asked the whole line the greatest clearance any layout keeps, so the
    least total height lowered the cable to it everywhere and 319 m of chairs ran under the shown snow; now only the
    pieces no holding span passes over ask less, and every other stretch keeps the full clearance.
    """
    lift_type = LiftType.CHAIRLIFT
    p = LIFT_PARAMS[lift_type]
    length = 2.0 * p.span_max
    # Between two places a pylon may stand, even at half the profile step, and far taller than any pylon.
    wall = (201.0, 204.0, 3.0 * p.pylon_height)
    ground = replace(_flat(length=length, step=10.0), fills=np.asarray([[wall[0], wall[1], wall[2], wall[2]]]))
    sol = place(ground=ground, lift_type=lift_type)
    assert not sol.full
    lo, hi = station_boxes(ground=ground, lift_type=lift_type)
    x = np.linspace(lo, length - hi, 8001)
    away = (x < wall[0] - p.span_min) | (x > wall[1] + p.span_min)
    assert float(np.min(_cable_at(sol=sol, sag=p.sag, x=x[away]))) >= p.clearance - 1e-9


def test_below_a_top_station_on_a_shelf_a_pylon_between_two_profile_places_carries_the_cable_over_the_knee() -> None:
    """Where the profile places hold no full layout, the places halfway between them do.

    Regression (Hochzeiger extension): the top's 30 degree line capped the pylon next to it, and at the profile step no
    pylon stood near enough below that one to carry the cable over the knee under the shelf, so the accepted chairlift
    kept less than its clearance.
    """
    length, knee = 600.0, 555.0
    s = np.linspace(0.0, length, 21)  # every 30 m, below a chairlift's least span
    middle = 0.5 * (s[:-1] + s[1:])
    xs, zs = np.asarray([0.0, knee, length]), np.asarray([0.0, 0.7 * knee, 0.7 * knee + 0.1 * (length - knee)])
    ground = Ground(
        s=s,
        knot_s=s,
        knot_z=np.interp(s, xs, zs),
        mid_z=np.interp(middle, xs, zs),
        covers=np.zeros((0, 3)),
        fills=NO_FILLS,
    )
    sol = place(ground=ground, lift_type=LiftType.CHAIRLIFT)
    assert sol.full
    assert np.any(np.isin(sol.s, middle))


def test_a_top_platforms_fill_bank_past_its_box_lies_under_a_rope_still_rising_to_its_clearance() -> None:
    """Owner rule: the clearance starts where the rope from the exit has risen to it over the final shown surface.

    The cable keeps its clearance from twice the distance at which the 30 degree line first stands it above the final
    shown surface; before that the rope only stays above the snow. Regression (Hochzeiger extension): that distance was
    judged over the bare terrain inside the box, so the clearance began at the box end over the top platform's fill
    bank reaching past it, which no rope out of the station clears.
    """
    grade, length, raised = 0.2, 600.0, 1.0  # the platform 1 m above its terrain, where neighbouring tops share a level
    s = np.linspace(0.0, length, 21)
    level, front = grade * length + raised, STATION_PLAN[LiftType.CHAIRLIFT].front
    run = (raised + grade * front) / (BANK_SLOPE - grade)  # from the plan's front down to where the bank meets terrain
    fills = np.asarray(
        [
            [length - front - run, length - front, level - BANK_SLOPE * run, level],
            [length - front, length, level, level],
        ]
    )
    ground = Ground(
        s=s, knot_s=s, knot_z=grade * s, mid_z=grade * 0.5 * (s[:-1] + s[1:]), covers=np.zeros((0, 3)), fills=fills
    )
    assert place(ground=ground, lift_type=LiftType.CHAIRLIFT).full


def _planes_on(*, tris: F64, frame: LocalFrame, xy: F64) -> F64:
    """The highest plane of the triangles (k, 9) over each local point, minus infinity off them all, m."""
    corners = tris.reshape(-1, 3, 3)
    q = frame.xy_of(lonlat=corners[:, :, :2].reshape(-1, 2)).reshape(-1, 3, 2)
    a, b, c = q[:, 0], q[:, 1], q[:, 2]
    area_ = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    flat = ~((area_ > 0.0) | (area_ < 0.0))
    span = np.divide(1.0, area_, out=np.zeros_like(area_), where=~flat)
    dx, dy = xy[:, None, 0] - a[None, :, 0], xy[:, None, 1] - a[None, :, 1]
    u = (dx * (c[:, 1] - a[:, 1]) - dy * (c[:, 0] - a[:, 0])) * span
    v = ((b[:, 0] - a[:, 0]) * dy - (b[:, 1] - a[:, 1]) * dx) * span
    z = corners[:, 0, 2] + u * (corners[:, 1, 2] - corners[:, 0, 2]) + v * (corners[:, 2, 2] - corners[:, 0, 2])
    held = ~flat & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
    return np.asarray(np.max(np.where(held, z, -np.inf), axis=1))


def _track_excess(*, geo: LiftGeometry, win: DemWindow, step: float) -> float:
    """How far a surface lift's own track stands above the terrain under its ropes beyond what it may, the most, m.

    It may stand the cross slope over half the gauge above it, and its own chord between its samples on its line.
    """
    tris = graded_triangles(rows=[track_rows(geo=geo, on=(win, step))])
    frame = frame_for(lonlat=geo.cable[:, :2])
    at = np.arange(geo.boxes[0], geo.length - geo.boxes[1], 1.0)
    line = frame.xy_of(lonlat=np.column_stack([np.interp(at, geo.along, geo.cable[:, k]) for k in (0, 1)]))
    d = (line[-1] - line[0]) / np.hypot(*(line[-1] - line[0]))
    across = np.asarray([-d[1], d[0]]) * TRACK_GAUGE_M[LiftType.SURFACE_LIFT] / 2.0
    centre = _bare(frame=frame, win=win, xy=line)
    chord = _planes_on(tris=tris, frame=frame, xy=line) - centre
    excess = [
        _planes_on(tris=tris, frame=frame, xy=rope)
        - _bare(frame=frame, win=win, xy=rope)
        - np.abs(_bare(frame=frame, win=win, xy=rope) - centre)
        - chord
        for rope in (line + across, line - across)
    ]
    return float(np.max(excess))


def _bare(*, frame: LocalFrame, win: DemWindow, xy: F64) -> F64:
    """The terrain at local points, m."""
    lon, lat = frame.to_lonlat(x=xy[:, 0], y=xy[:, 1])
    return elevation(window=win, lon=lon, lat=lat)


def test_a_surface_lifts_own_track_lifts_the_shown_ground_under_its_ropes_only_by_its_cross_slope(
    hochzeiger: Session,
) -> None:
    """A track lies level across at its centre line's terrain, so it lifts the ground under a rope by the cross slope.

    Under a rope half the gauge off the line it stands above the terrain by the cross slope over that half gauge at
    most, beyond its own chord between its samples; the cable clears it like any other fill.
    """
    win, step = hochzeiger.win(), hochzeiger.rules.calibration.learn_gradient_m
    surface = [x for x in hochzeiger.der().lifts.values() if x.geo.lift_type == LiftType.SURFACE_LIFT]
    assert surface
    for info in surface:
        assert _track_excess(geo=info.geo, win=win, step=step) <= 1e-3, info.name
