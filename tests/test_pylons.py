# Copyright (c) 2026 Michael Medek
"""Pylon feasibility judges the whole final cable, not just where a pylon could go; each catenary sags its design share.

Near an anchor the cable skips clearance but never enters the ground, at or between profile points. Terrain: a ramp,
optionally with a ridge too near the bottom station for a pylon, or a profile quadratic per piece like bilinear terrain.
"""

import time
import warnings

import numpy as np
import pytest
from sets import area, area_window, learning_set

from skicore.catenary import fit
from skicore.constants import DEM_CELL_ARCSEC, DEM_TIE_X_ARCSEC, DEM_TIE_Y_ARCSEC, LIFT_PARAMS
from skicore.errors import ContractError, Done, Refusal
from skicore.geo import F64
from skicore.kinds import LiftOrigin, LiftType, Outcome, RefusalReason
from skicore.lifts import LiftGeometry, LiftLine, build, min_length
from skicore.loading import lift_stations
from skicore.pylons import Ground, place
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


@pytest.mark.parametrize("ridge", [0.0, 10.0])
def test_the_displayed_ground_is_the_exact_terrain_under_every_cable_vertex(ridge: float, rules: Rules) -> None:
    # Regression: the profile showed the ground interpolated linearly between the placement samples, so it could not
    # show terrain those samples missed; it is the same bilinear surface the verdict judges.
    geo = _built(res=_chairlift(ridge=ridge, origin=LiftOrigin.PLACED, rules=rules))
    assert geo.strict
    assert geo.n_pylons > 0
    exact = elevation(window=_window(ridge=ridge), lon=geo.cable[:, 0], lat=geo.cable[:, 1])
    assert np.array_equal(geo.ground, exact)
    assert float(np.min(geo.cable[:, 2] - geo.ground)) > 0.0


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
    # Regression: the greedy search placed pylons only at the coarse profile positions and never within the minimum
    # spacing of a station, so a ridge there left the lift without any layout; the exact search finds one whenever a
    # pylon placement over the places one may stand holds, and its cable clears the exact terrain everywhere.
    for origin in (LiftOrigin.PLACED, LiftOrigin.REAL):
        geo = _built(res=_chairlift(ridge=ridge, origin=origin, rules=rules))
        assert geo.strict
        assert float(np.min(geo.cable[:, 2] - geo.ground)) >= 0.0


def test_terrain_no_cable_can_clear_refuses_a_placed_lift_and_is_a_defect_for_a_real_one(rules: Rules) -> None:
    # A wall beside the bottom station that no pylon height can clear: a drawn lift is refused, and a real lift of
    # three minimum spacings or more without a strict layout stops the planner instead of keeping a straight cable.
    placed = _chairlift(ridge=600.0, origin=LiftOrigin.PLACED, rules=rules)
    assert placed.kind == Outcome.REFUSED
    assert placed.reason == RefusalReason.NO_PYLON_SOLUTION
    with pytest.raises(ContractError):
        _chairlift(ridge=600.0, origin=LiftOrigin.REAL, rules=rules)


@pytest.mark.parametrize("rise", [0.0, 0.5, 1.0, -1.5])
def test_the_cable_sags_by_the_design_share_below_its_chord(rise: float) -> None:
    # Regression: a = L / (8 sag) holds only for level spans; a span rising 100 % sagged 41 % more than designed.
    sag, length = LIFT_PARAMS[LiftType.GONDOLA].sag, 300.0
    c = fit(x0=0.0, z0=1000.0, x1=length, z1=1000.0 + rise * length, sag=sag)
    ends = c.z(x=np.asarray((0.0, length)))
    mid = float(c.z(x=np.asarray(length / 2)))
    assert ends.tolist() == pytest.approx([1000.0, 1000.0 + rise * length])
    assert float(np.mean(ends)) - mid == pytest.approx(sag * length, rel=1e-9)


_CABLE = fit(
    x0=0.0,
    z0=LIFT_PARAMS[LiftType.SURFACE_LIFT].station_height,
    x1=80.0,
    z1=LIFT_PARAMS[LiftType.SURFACE_LIFT].station_height,
    sag=LIFT_PARAMS[LiftType.SURFACE_LIFT].sag,
)


def _hugged_profile(*, margin: float, bulge: float) -> Ground:
    """A surface lift whose ground at two neighbouring exempt points lies `margin` below the pylon-free cable.

    The exact terrain between those two points rises `bulge` above their straight chord in the middle.
    """
    s = np.arange(0.0, 81.0, 10.0)
    z = np.full(s.size, -20.0)  # far below the cable where a pylon could stand
    z[0] = z[-1] = 0.0
    z[1:3] = _CABLE.z(x=s[1:3]) - margin
    mid = 0.5 * (z[:-1] + z[1:])
    mid[1] += bulge
    return Ground(s=s, z=z, knot_s=s, knot_z=z, mid_z=mid)


def test_a_cable_dipping_below_the_ground_between_profile_points_is_no_layout() -> None:
    # Regression: only the profile points were checked, so a convex cable sagging below a straight stretch of ground
    # between two points it barely cleared passed the verdict.
    assert place(ground=_hugged_profile(margin=0.02, bulge=0.0), lift_type=LiftType.SURFACE_LIFT) is None
    sol = place(ground=_hugged_profile(margin=1.0, bulge=0.0), lift_type=LiftType.SURFACE_LIFT)
    assert sol is not None
    assert sol.s.size == 0


def test_terrain_bulging_through_the_cable_between_profile_points_is_no_layout() -> None:
    # Regression: the verdict took the ground as linear between profile points, so bilinear terrain curving above the
    # chord between two points the cable cleared by a metre passed; the exact quadratic piece is judged.
    hugged = _hugged_profile(margin=1.0, bulge=0.0)
    gap = float(_CABLE.z(x=np.asarray(15.0))) - float(hugged.mid_z[1])
    assert place(ground=_hugged_profile(margin=1.0, bulge=gap - 0.05), lift_type=LiftType.SURFACE_LIFT)
    assert place(ground=_hugged_profile(margin=1.0, bulge=gap + 0.05), lift_type=LiftType.SURFACE_LIFT) is None


@pytest.mark.parametrize("bulge", [0.0, 1e-300, -1e-300, 5.0, -5.0])
def test_the_verdict_on_straight_concave_and_convex_pieces_never_warns(bulge: float) -> None:
    # Regression: the turning point of every piece was divided by a clipped coefficient, which overflowed on straight
    # pieces; it is computed only on concave pieces, so no piece raises a floating-point warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        place(ground=_hugged_profile(margin=1.0, bulge=bulge), lift_type=LiftType.SURFACE_LIFT)


@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_every_real_lift_of_the_learning_set_gets_a_strict_layout_in_a_split_second(rules: Rules) -> None:
    # Owner decision: only a real lift shorter than three minimum spacings may keep a straight cable; the greedy
    # placer left real lifts with a convex rise before the top station without any layout, the exact search never.
    worst = 0.0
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
            worst = max(worst, time.perf_counter() - t)
            geo = _built(res=res)
            assert geo.strict or geo.length < min_length(lift_type=lift.lift_type), (row.name, lift.name)
    assert worst < 1.0


def _bowl(*, length: float, step: float) -> Ground:
    """Ground far below every cable between two stations at 0 m: any spacing the type allows holds."""
    s = np.arange(0.0, length + step / 2, step)
    z = np.full(s.size, -500.0)
    z[0] = z[-1] = 0.0
    return Ground(s=s, z=z, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:]))


def test_a_line_of_twice_the_least_spacing_adds_its_two_spacing_knots_once() -> None:
    # Regression: the knots at the least spacing from either station coincide on such a line and made a zero-length
    # terrain piece, a division by zero in the verdict.
    span_min = LIFT_PARAMS[LiftType.CHAIRLIFT].span_min
    s = np.asarray((0.0, 0.7 * span_min, 2.0 * span_min))
    z = np.asarray((0.0, 30.0, 60.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        place(ground=Ground(s=s, z=z, knot_s=s, knot_z=z, mid_z=0.5 * (z[:-1] + z[1:])), lift_type=LiftType.CHAIRLIFT)


def test_of_layouts_with_as_few_pylons_the_one_with_the_longest_first_span_is_taken() -> None:
    # Regression: the search took the longest last span, against the theory's longest first span.
    p = LIFT_PARAMS[LiftType.CHAIRLIFT]
    sol = place(ground=_bowl(length=1.5 * p.span_max, step=10.0), lift_type=LiftType.CHAIRLIFT)
    assert sol is not None
    assert sol.s.tolist() == [p.span_max]


def test_a_long_tram_over_a_deep_valley_is_laid_out_without_judging_every_pair_of_places() -> None:
    # Regression: every pair of places was expanded first, quadratic in the places and cubic in the pieces for a
    # tram's unlimited span; the search back from the top judges only the spans a layout can use.
    sol = place(ground=_bowl(length=6000.0, step=2.0), lift_type=LiftType.AERIAL_TRAM)
    assert sol is not None
    assert sol.s.size == 0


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
