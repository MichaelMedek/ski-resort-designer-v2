# Copyright (c) 2026 Michael Medek
"""Pylon feasibility judges the whole final cable beyond the stations' boxes; each catenary sags its design share.

Inside a station's fixed box the rope rises over the station's cut; beyond the boxes the cable keeps the clearance, at
and between profile points. Terrain: a ramp, optionally with a ridge next to the bottom station, or a profile quadratic
per piece like bilinear terrain.
"""

import math
import time
import warnings

import numpy as np
import pytest
from numpy.typing import NDArray
from sets import area, area_window, learning_set

from skicore.catenary import fit, height, params
from skicore.constants import (
    DEM_CELL_ARCSEC,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    LIFT_PARAMS,
    STATION_ROPE_ANGLE_DEG,
)
from skicore.errors import Done, Refusal
from skicore.geo import F64
from skicore.kinds import LiftOrigin, LiftType, Outcome
from skicore.lifts import LiftGeometry, LiftLine, build, min_length
from skicore.loading import lift_stations
from skicore.pylons import Ground, PylonSolution, lowest_pylon, place, rope_exit, station_boxes
from skicore.rules import Rules
from skicore.terrain import DemRect, DemWindow, elevation

ROW0, COL0 = 5000, 10000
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
    return Ground(s=s, z=z, knot_s=s, knot_z=z, mid_z=mid, covers=np.zeros((0, 3)))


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
    rules: Rules,
) -> None:
    """Owner rule: every lift gets a pylon layout and a resort always loads, nine in ten real lifts a strict one.

    Only a real lift shorter than three minimum spacings keeps its straight cable, and at least 90 % of the real lifts
    clear fully. Owner bar: a layout takes less than a second at the 99th percentile of the lifts.
    """
    seconds, strict = [], 0
    for row in learning_set():
        a = area(area_id=row.id)
        win = area_window(boxes=(a.bbox,))
        for lift in a.lifts:
            st = lift_stations(lift=lift)
            t = time.perf_counter()
            res = build(
                line=LiftLine(a=st[0], b=st[1], lift_type=lift.lift_type, origin=LiftOrigin.REAL),
                window=win,
                rules=rules,
            )
            seconds.append(time.perf_counter() - t)
            geo = _built(res=res)
            assert isinstance(geo.solution, PylonSolution) or geo.length < min_length(lift_type=lift.lift_type)
            strict += int(geo.strict)
    assert strict >= 0.9 * len(seconds)
    assert float(np.percentile(seconds, 99)) < 1.0


def _bowl(*, length: float, step: float) -> Ground:
    """Ground far below every cable between two stations at 0 m: any spacing the type allows holds."""
    s = np.arange(0.0, length + step / 2, step)
    z = np.full(s.size, -500.0)
    z[0] = z[-1] = 0.0
    return Ground(s=s, z=z, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:]), covers=np.zeros((0, 3)))


def test_a_line_of_twice_the_least_spacing_adds_its_two_spacing_knots_once() -> None:
    # Regression: the knots at the least spacing from either station coincide on such a line and made a zero-length
    # terrain piece, a division by zero in the verdict.
    span_min = LIFT_PARAMS[LiftType.CHAIRLIFT].span_min
    s = np.asarray((0.0, 0.7 * span_min, 2.0 * span_min))
    z = np.asarray((0.0, 30.0, 60.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        place(
            ground=Ground(s=s, z=z, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:]), covers=np.zeros((0, 3))),
            lift_type=LiftType.CHAIRLIFT,
        )


def _flat(*, length: float, step: float) -> Ground:
    """Level ground at 0 m between two stations."""
    s = np.arange(0.0, length + step / 2, step)
    z = np.zeros(s.size)
    return Ground(s=s, z=z, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:]), covers=np.zeros((0, 3)))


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
    ground = Ground(s=s, z=z, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:]), covers=np.asarray([plan]))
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
