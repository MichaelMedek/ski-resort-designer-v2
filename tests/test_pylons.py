# Copyright (c) 2026 Michael Medek
"""Pylon feasibility: the verdict judges the whole final cable, not only where the search could add a pylon.

Next to an anchor the cable is exempt from the line clearance but never runs through the ground, at the profile points
or between them, and every catenary sags by the design share of its span below its chord, level or inclined.

The terrain is a synthetic DEM window: a steady ramp with an optional ridge one cell above the bottom station, closer
to it than a chairlift pylon may stand; the between-points case uses a synthetic profile.
"""

import numpy as np
import pytest

from skicore.catenary import fit
from skicore.constants import DEM_CELL_ARCSEC, DEM_TIE_X_ARCSEC, DEM_TIE_Y_ARCSEC, LIFT_PARAMS
from skicore.errors import Refusal
from skicore.geo import F64
from skicore.kinds import LiftOrigin, LiftType, RefusalReason, Rung
from skicore.lifts import LiftGeometry, LiftLine, build
from skicore.pylons import place
from skicore.rules import Rules
from skicore.terrain import DemWindow

ROW0, COL0 = 5000, 10000
BOTTOM_J, TOP_J, RIDGE_J, ROW = 2, 32, 3, 2


def _window(*, ridge: float) -> DemWindow:
    values = np.tile(1000.0 + 10.0 * np.arange(40), (5, 1))
    values[:, RIDGE_J] += ridge
    return DemWindow(values=values.astype(np.float32), row0=ROW0, col0=COL0)


def _centre(*, i: int, j: int) -> F64:
    lon = (DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (COL0 + j + 0.5)) / 3600.0
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (ROW0 + i + 0.5)) / 3600.0
    return np.asarray((lon, lat), dtype=np.float64)


def _chairlift(*, ridge: float, origin: LiftOrigin, rules: Rules) -> LiftGeometry | Refusal:
    line = LiftLine(
        a=_centre(i=ROW, j=BOTTOM_J), b=_centre(i=ROW, j=TOP_J), lift_type=LiftType.CHAIRLIFT, origin=origin
    )
    return build(line=line, window=_window(ridge=ridge), rules=rules)


def test_a_layout_on_a_clean_ramp_keeps_its_cable_above_the_ground(rules: Rules) -> None:
    geo = _chairlift(ridge=0.0, origin=LiftOrigin.PLACED, rules=rules)
    assert isinstance(geo, LiftGeometry)
    assert geo.solution is not None
    assert geo.n_pylons > 0
    assert float(np.min(geo.cable[:, 2] - geo.ground)) > 0.0


def test_a_low_ridge_next_to_the_station_is_passed_above_the_ground(rules: Rules) -> None:
    geo = _chairlift(ridge=10.0, origin=LiftOrigin.PLACED, rules=rules)
    assert isinstance(geo, LiftGeometry)
    assert geo.strict
    assert float(np.min(geo.cable[:, 2] - geo.ground)) > 0.0


@pytest.mark.parametrize("ridge", [40.0, 80.0])
def test_a_cable_through_the_ground_next_to_a_station_is_no_layout(ridge: float, rules: Rules) -> None:
    # Regression: the ridge sits closer to the station than a pylon may stand, so the search skipped it and the old
    # verdict, reusing the search's filter, accepted a strict layout whose cable ran through the ridge.
    placed = _chairlift(ridge=ridge, origin=LiftOrigin.PLACED, rules=rules)
    assert isinstance(placed, Refusal)
    assert placed.reason == RefusalReason.NO_PYLON_SOLUTION
    real = _chairlift(ridge=ridge, origin=LiftOrigin.REAL, rules=rules)
    assert isinstance(real, LiftGeometry)
    assert real.solution is None
    assert not real.strict


@pytest.mark.parametrize("rise", [0.0, 0.5, 1.0, -1.5])
def test_the_cable_sags_by_the_design_share_below_its_chord(rise: float) -> None:
    # Regression: a = L / (8 sag) holds only for level spans; a span rising 100 % sagged 41 % more than designed.
    sag, length = LIFT_PARAMS[LiftType.GONDOLA].sag, 300.0
    c = fit(x0=0.0, z0=1000.0, x1=length, z1=1000.0 + rise * length, sag=sag)
    ends = c.z(x=np.asarray((0.0, length)))
    mid = float(c.z(x=np.asarray(length / 2)))
    assert ends.tolist() == pytest.approx([1000.0, 1000.0 + rise * length])
    assert float(np.mean(ends)) - mid == pytest.approx(sag * length, rel=1e-9)


def _hugged_profile(*, margin: float) -> tuple[F64, F64]:
    """A surface lift whose ground at two neighbouring exempt points lies `margin` below the pylon-free cable."""
    p = LIFT_PARAMS[LiftType.SURFACE_LIFT]
    s = np.arange(0.0, 81.0, 10.0)
    z = np.full(s.size, -20.0)  # far below the cable where a pylon could stand
    z[0] = z[-1] = 0.0
    cable = fit(x0=0.0, z0=p.station_height, x1=80.0, z1=p.station_height, sag=p.sag)
    z[1:3] = cable.z(x=s[1:3]) - margin
    return s, z


def test_a_cable_dipping_below_the_ground_between_profile_points_is_no_layout() -> None:
    # Regression: only the profile points were checked, so a convex cable sagging below a straight stretch of ground
    # between two points it barely cleared passed the verdict.
    s, z = _hugged_profile(margin=0.02)
    assert place(profile_s=s, profile_z=z, lift_type=LiftType.SURFACE_LIFT, rung=Rung.STRICT) is None
    s, z = _hugged_profile(margin=1.0)
    sol = place(profile_s=s, profile_z=z, lift_type=LiftType.SURFACE_LIFT, rung=Rung.STRICT)
    assert sol is not None
    assert sol.s.size == 0
