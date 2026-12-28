# Copyright (c) 2026 Michael Medek
"""A surface lift's track: a groomed strip as wide as its station along its straight line, graded before the slopes.

Its riders are towed up on groomed snow: the track is a belt graded like a slope's, level across at its centre line's
terrain height, so it equals the terrain under the lift's line, and every slope that crosses it overrides it.
"""

import numpy as np
from conftest import call

from skicore.api import Session
from skicore.constants import STATION_PLAN
from skicore.geo import frame_for
from skicore.kinds import LiftType
from skicore.terrain import elevation


def test_every_surface_lift_has_a_track_as_wide_as_its_station_graded_before_every_slope(hochzeiger: Session) -> None:
    """The ground's first pieces are the tracks, one per surface lift, each level across its station's width."""
    pieces = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["earthwork"].items
    kinds = [p["kind"].text for p in pieces]
    surface = sorted(k for k, lift in hochzeiger.model.lifts.items() if lift.lift_type == LiftType.SURFACE_LIFT)
    assert surface
    assert kinds[: len(surface)] == ["track"] * len(surface)
    assert "track" not in kinds[len(surface) :]
    assert sorted(p["id"].text for p in pieces[: len(surface)]) == surface
    derived = hochzeiger.der()
    for piece in pieces[: len(surface)]:
        rows = np.asarray(piece["rows"].value, dtype=np.float64)
        geo = derived.lifts[piece["id"].text].geo
        frame = frame_for(lonlat=np.vstack((geo.bottom[:2], geo.top[:2])))
        inner = rows[1:-1]
        edges = frame.xy_of(lonlat=inner[:, 1:3, :2].reshape(-1, 2)).reshape(-1, 2, 2)
        width = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
        np.testing.assert_allclose(width, 2 * STATION_PLAN[LiftType.SURFACE_LIFT].half, atol=0.05)
        # Level across, at the terrain under its centre line, which runs straight from station to station.
        np.testing.assert_allclose(inner[:, 1, 2], inner[:, 2, 2], atol=0.01)
        middle = inner[:, 1:3, :2].mean(axis=1)
        z = elevation(window=hochzeiger.win(), lon=middle[:, 0], lat=middle[:, 1])
        np.testing.assert_allclose(inner[:, 1, 2], z, atol=0.05)
        ends = frame.xy_of(lonlat=np.vstack((geo.bottom[:2], geo.top[:2])))
        d = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
        off = frame.xy_of(lonlat=middle) - ends[0]
        np.testing.assert_allclose(off[:, 0] * d[1] - off[:, 1] * d[0], 0.0, atol=0.05)
        np.testing.assert_allclose(
            off[[0, -1]] @ d, np.array([0.0, float(np.linalg.norm(ends[1] - ends[0]))]), atol=0.05
        )
