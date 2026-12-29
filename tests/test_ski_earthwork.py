# Copyright (c) 2026 Michael Medek
"""The ski simulator's earthwork: every slope graded level across its line, every station on a level platform."""

import json
import math
from typing import assert_never

import numpy as np
import pytest
from conftest import J, call, decoded, load_window

from skicore.api import Session
from skicore.constants import BANK_SLOPE, LIFT_PARAMS, STATION_PLAN
from skicore.errors import ContractError
from skicore.geo import F64, frame_for
from skicore.grading import flush_line
from skicore.kinds import LiftType
from skicore.lifts import LiftGeometry
from skicore.ski import platform_levels, rope_heights, ski_signs
from skicore.stations import lifts_frame, plan_gap, station_plan
from skicore.terrain import elevation

# The rows carry heights to a centimetre and positions to about a centimetre.
HEIGHT_TOL_M = 0.011
PLAN_TOL_M = 0.05
# Between two samples of a bank the planner takes the terrain as straight; the bilinear terrain bends a little there.
TOE_TOL_M = 0.5


def _earthwork(*, s: Session) -> list[J]:
    return list(call(session=s, method="ski_signs", args={"water": []}, buf=None)["earthwork"].items)


def _state(*, s: Session) -> J:
    return decoded(text=json.dumps(s.state()), where="state")


def _levels(*, s: Session) -> dict[tuple[str, bool], float]:
    return platform_levels(model=s.model, derived=s.der())


def _metres(*, a: F64, b: F64) -> F64:
    """The horizontal distance between lon/lat points, m."""
    frame = frame_for(lonlat=np.vstack((a[:, :2], b[:, :2])))
    d = frame.xy_of(lonlat=a) - frame.xy_of(lonlat=b)
    return np.asarray(np.hypot(d[:, 0], d[:, 1]))


def test_every_slope_is_graded_level_across_its_width_on_its_centre_line(hochzeiger: Session) -> None:
    slopes = {x["id"].text: x for x in _state(s=hochzeiger)["slopes"]}
    graded = {p["id"].text: p["rows"].floats for p in _earthwork(s=hochzeiger) if p["kind"].text == "slope"}
    assert set(graded) == set(slopes)
    levels = _levels(s=hochzeiger)
    for sid, rows in graded.items():
        coords, width = slopes[sid]["coords"].floats, slopes[sid]["width"].floats
        assert rows.shape == (len(coords) + 2, 4, 3)
        assert np.all(np.isfinite(rows))
        body = rows[1:-1]
        # Level across: both edges at the centre line's height, which stays on the terrain.
        # On its line's height, every vertex at a station node at that station's platform level.
        flush = flush_line(slope=hochzeiger.model.slopes[sid], levels=levels)
        assert np.allclose(body[:, 1, 2], flush[:, 2], atol=HEIGHT_TOL_M + 0.05)
        assert np.allclose(body[:, 1, 2], body[:, 2, 2], atol=HEIGHT_TOL_M)
        assert np.allclose(_metres(a=body[:, 1], b=body[:, 2]), width, atol=PLAN_TOL_M + 0.05)
        assert np.allclose((body[:, 1, :2] + body[:, 2, :2]) / 2, coords[:, :2], atol=1e-6)


def test_every_bank_runs_out_at_the_norm_slope_until_it_meets_the_terrain_or_stands_vertical(
    hochzeiger: Session,
) -> None:
    """A cut rises and a fill falls at 2:3 from the edge of its belt, and its toe lies on the natural terrain.

    Where the terrain beyond the edge is at least as steep, the bank stands vertical at the edge instead (owner rule),
    its toe the terrain there, and an edge on the level of the terrain, or a notch's above it, has no bank.
    """
    window = hochzeiger.win()
    banks = sheer = 0
    for piece in _earthwork(s=hochzeiger):
        rows = piece["rows"].floats[1:-1]
        for edge, toe in ((rows[:, 1], rows[:, 0]), (rows[:, 2], rows[:, 3])):
            run = _metres(a=edge, b=toe)
            has = run > PLAN_TOL_M
            banks += int(np.sum(has))
            # The rounded positions and heights move a short bank's face by a few centimetres at most.
            assert np.allclose(np.abs(toe[has, 2] - edge[has, 2]), BANK_SLOPE * run[has], atol=3 * HEIGHT_TOL_M)
            ground = elevation(window=window, lon=toe[:, 0], lat=toe[:, 1])
            assert np.all(np.abs(ground[has] - toe[has, 2]) < TOE_TOL_M), piece["id"].text
            face = ~has & (np.abs(toe[:, 2] - edge[:, 2]) > HEIGHT_TOL_M)
            sheer += int(np.sum(face))
            assert np.allclose(toe[face, 2], ground[face], atol=HEIGHT_TOL_M), piece["id"].text
    assert banks > 0
    assert sheer > 0


def test_every_station_stands_level_and_its_rope_leaves_through_a_notch_the_station_height_under_it(
    hochzeiger: Session,
) -> None:
    _two_tops_on_a_fall_line(s=hochzeiger, second=LiftType.CHAIRLIFT)
    derived = hochzeiger.der()
    pieces = _earthwork(s=hochzeiger)
    for lift_id, info in derived.lifts.items():
        geo = info.geo
        plan = STATION_PLAN[geo.lift_type]
        platforms = [
            next(p["rows"].floats for p in pieces if p["id"].text == lift_id and p["kind"].text == kind)
            for kind in ("bottom_platform", "top_platform")
        ]
        notches = [p["rows"].floats for p in pieces if p["id"].text == lift_id and p["kind"].text == "notch"]
        assert len(notches) == 2 * int(plan.notch)
        for rows, ground, top in zip(platforms, (geo.bottom.item(2), geo.top.item(2)), (False, True), strict=True):
            belt = rows[1:-1, 1:3]
            level = info.levels[int(top)]
            assert np.allclose(belt[:, :, 2], belt[0, 0, 2], atol=HEIGHT_TOL_M)
            assert np.allclose(_metres(a=belt[:, 0], b=belt[:, 1]), 2 * plan.half, atol=PLAN_TOL_M)
            # Every platform lies level at its resolved level, never in a pit under a rope falling away; a top only
            # rises above its terrain and a bottom only sinks below it, to meet a neighbour.
            assert abs(belt[0, 0, 2] - level) < HEIGHT_TOL_M
            rise = np.interp(float(top), [0.0, 1.0], [ground - level, level - ground])
            assert rise > -HEIGHT_TOL_M
        if plan.notch:
            _assert_notches(geo=geo, notches=notches, levels=info.levels)
        elif not plan.notch:
            assert geo.lift_type == LiftType.SURFACE_LIFT
        else:
            assert_never(plan.notch)


def _assert_notches(*, geo: LiftGeometry, notches: list[F64], levels: tuple[float, float]) -> None:
    """Each notch's floor runs the station height under the drawn rope out to the station's box end (owner rule).

    The box ends where the rope first keeps the clearance, so the rope never runs below the ground it rises over.
    """
    params = LIFT_PARAMS[geo.lift_type]
    for rows, s0, inward, top in zip(notches, (0.0, geo.length), (1.0, -1.0), (False, True), strict=True):
        floor = rows[1:-1, 1, 2]
        reach = min(geo.boxes[int(top)], geo.length / 2)
        s = s0 + inward * np.linspace(0.0, reach, len(floor))
        under = rope_heights(geo=geo, at=s, levels=levels) - params.station_height
        assert np.allclose(floor, under, atol=HEIGHT_TOL_M)


def _two_tops_on_a_fall_line(*, s: Session, second: LiftType) -> tuple[str, str]:
    """A chairlift and a second lift whose tops stand one above the other on a steep fall line, too close for a bank."""
    window = s.win()
    b = window.bounds()
    frame = frame_for(lonlat=np.asarray([[b.west + 0.3 * (b.east - b.west), b.south + 0.3 * (b.north - b.south)]]))
    probe = frame.lonlat_of(xy=np.asarray([[20.0, 0.0], [-20.0, 0.0], [0.0, 20.0], [0.0, -20.0]]))
    z = elevation(window=window, lon=probe[:, 0], lat=probe[:, 1])
    down = -np.asarray([z.item(0) - z.item(1), z.item(2) - z.item(3)])
    down /= np.hypot(*down)
    turn = math.radians(60.0)
    aside = np.asarray([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]) @ down
    # The second top stands just beyond the merge distance down the first lift's line, its line turned aside.
    near = 1.05 * s.rules.hubs.merge_m
    ends = frame.lonlat_of(xy=np.vstack((0.0 * down, 600.0 * down, near * down, near * down + 500.0 * aside)))
    placed = [
        call(session=s, method="place_lift", args={"a": top, "b": bottom, "type": kind}, buf=None)
        for (top, bottom), kind in zip(
            (ends[:2].tolist(), ends[2:].tolist()), (LiftType.CHAIRLIFT, second), strict=True
        )
    ]
    return placed[0]["lift_id"].text, placed[1]["lift_id"].text


@pytest.mark.parametrize("second", [LiftType.CHAIRLIFT, LiftType.AERIAL_TRAM])
def test_every_station_its_rope_its_exit_towers_and_carriers_stand_on_its_platform_level(
    hochzeiger: Session, second: LiftType
) -> None:
    """Regression: a platform raised or lowered to a neighbour's level left its station and rope on its own terrain.

    The rope's ground is the platform's level inside the station's plan, which the simulator stands the station and its
    carriers on; the rope leaves the station the station height above that level, out to its exit tower's head, and a
    tram's rope runs from there onto its cable.
    """
    placed = _two_tops_on_a_fall_line(s=hochzeiger, second=second)
    derived = hochzeiger.der()
    lowest = derived.lifts[placed[1]].geo.top.item(2)
    assert derived.lifts[placed[1]].levels[1] - lowest > 1.0
    ropes = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["ropes"]
    for lift_id, info in derived.lifts.items():
        rope, levels = ropes[lift_id], np.asarray(info.levels)
        height = LIFT_PARAMS[info.geo.lift_type].station_height
        ground, cable, along = rope["ground"].floats, rope["cable"].floats, rope["along"].floats
        reach = STATION_PLAN[info.geo.lift_type].front
        assert np.allclose(ground[along <= reach], levels[0], atol=HEIGHT_TOL_M)
        assert np.allclose(ground[along >= along[-1] - reach], levels[1], atol=HEIGHT_TOL_M)
        assert np.allclose(cable[[0, -1], 2], levels + height, atol=HEIGHT_TOL_M)
        heads = np.asarray([row.floats for row in rope["exit_towers"].items]).reshape(-1, 4)[:, 3]
        assert np.allclose(heads, levels[: heads.size] + height, atol=HEIGHT_TOL_M)


def test_a_slope_on_terrain_that_is_not_loaded_raises(hochzeiger: Session) -> None:
    """Every slope lies on loaded terrain, so grading one on unknown terrain is a broken contract."""
    with pytest.raises(ContractError, match="not loaded"):
        ski_signs(
            model=hochzeiger.model,
            derived=hochzeiger.der(),
            land=(load_window(name="nodata"), []),
            rules=hochzeiger.rules,
            progress=hochzeiger.progress,
        )


def test_neighbouring_platforms_at_the_same_end_share_a_level_where_no_bank_fits_between_them(
    hochzeiger: Session,
) -> None:
    """Two tops within the merge distance, too close for a norm bank between them, stand at the higher, bottoms lower.

    Neighbours are judged by their terrain heights; platforms farther apart keep their own terrain heights.
    """
    _two_tops_on_a_fall_line(s=hochzeiger, second=LiftType.CHAIRLIFT)
    derived = hochzeiger.der()
    lift_ids = list(derived.lifts)
    frame = lifts_frame(geos={k: info.geo for k, info in derived.lifts.items()})
    merge = hochzeiger.rules.hubs.merge_m
    shared = 0
    for top in (False, True):
        plans = {lift_id: station_plan(geo=info.geo, top=top, frame=frame) for lift_id, info in derived.lifts.items()}
        terrain = {k: (info.geo.bottom.item(2), info.geo.top.item(2))[int(top)] for k, info in derived.lifts.items()}
        for i, x in enumerate(lift_ids):
            for y in lift_ids[i + 1 :]:
                gap = plan_gap(a=plans[x], b=plans[y])
                neighbours = gap < min(abs(terrain[x] - terrain[y]) / BANK_SLOPE, merge)
                dz = abs(derived.lifts[x].levels[int(top)] - derived.lifts[y].levels[int(top)])
                assert dz < HEIGHT_TOL_M or not neighbours, (x, y, top)
                shared += int(neighbours)
    assert shared > 0


def test_a_slope_belt_meets_every_station_platform_flush(hochzeiger: Session) -> None:
    """At a station node a slope's graded belt lies at that station's platform level, so no step or pit is there.

    Regression: where one lift's top and another's bottom share a node, a slope leaving it took whichever platform's
    level came last; it leaves out of the top, and a slope reaching it arrives into the bottom.
    """
    pieces = _earthwork(s=hochzeiger)
    levels = _levels(s=hochzeiger)
    checked = 0
    for sid, slope in hochzeiger.model.slopes.items():
        rows = next(p["rows"].floats for p in pieces if p["id"].text == sid and p["kind"].text == "slope")
        at = [
            (k, levels[node, top])
            for j, (k, node) in enumerate(zip(slope.breaks, slope.nodes, strict=True))
            for top in [t for t in (j == 0, j != 0) if (node, t) in levels][:1]
        ]
        checked += len(at)
        assert all(np.allclose(rows[k + 1, 1:3, 2], level, atol=HEIGHT_TOL_M) for k, level in at)
    assert checked > 0
