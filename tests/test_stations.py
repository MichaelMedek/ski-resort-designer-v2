# Copyright (c) 2026 Michael Medek
"""Stations whose protected boxes would overlap stand wall to wall, parted along the line through their centres.

Every pair of overlapping boxes is parted along the line through their centres by the least displacement along it that
parts them, shared equally between the two, each station moving only sideways or forward into its own lift's line and
never back: side by side where lines arrive side by side, each a little short of the node where they meet head on, and
smoothly between. The synthetic lifts run down from one node on an east-west crest, mirror images of each other.
"""

import itertools

import numpy as np
import pytest
from backtest import session_for
from sets import area, area_json, area_window

from skicore.constants import DEM_CELL_ARCSEC, DEM_TIE_X_ARCSEC, DEM_TIE_Y_ARCSEC, STATION_TOUCH_M
from skicore.errors import Done
from skicore.geo import F64, LocalFrame
from skicore.kinds import LiftOrigin, LiftType
from skicore.lifts import LiftGeometry, LiftLine, crossed, straight
from skicore.rules import Rules
from skicore.stations import (
    lifts_frame,
    plan_gap,
    plans_overlap,
    protected_box,
    station_axis,
    station_footprint,
    station_plan,
    station_shifts,
)
from skicore.terrain import DemRect, DemWindow

ROW0, COL0 = 5000, 10000
CREST_I, CREST_J = 15, 20
# The crest's flanks fall this much per metre north and south of it; along it the terrain is level.
FLANK = 0.35
LIFT_M = 700.0
ISCHGL = "af-pin26"


def _centre(*, i: int, j: int) -> F64:
    """The (lon, lat) of a cell centre of the crest window."""
    lon = (DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (COL0 + j + 0.5)) / 3600.0
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (ROW0 + i + 0.5)) / 3600.0
    return np.asarray((lon, lat), dtype=np.float64)


def _crest() -> DemWindow:
    """An east-west crest through the node's cell, its terrain falling evenly to the north and the south."""
    node = _centre(i=CREST_I, j=CREST_J)
    rows = np.asarray([_centre(i=i, j=CREST_J) for i in range(2 * CREST_I + 1)])
    north = LocalFrame(lon0=node.item(0), lat0=node.item(1)).xy_of(lonlat=rows)[:, 1]
    values = np.tile((3000.0 - FLANK * np.abs(north))[:, None], (1, 2 * CREST_J + 1))
    return DemWindow(rects=(DemRect(values=values.astype(np.float32), row0=ROW0, col0=COL0),))


def _gondolas(*, bearings: dict[str, float], rules: Rules) -> dict[str, LiftGeometry]:
    """Gondolas from the crest's node down along compass bearings (degrees clockwise from north), by lift id."""
    window = _crest()
    node = _centre(i=CREST_I, j=CREST_J)
    frame = LocalFrame(lon0=node.item(0), lat0=node.item(1))
    out: dict[str, LiftGeometry] = {}
    for lift_id, bearing in bearings.items():
        towards = LIFT_M * np.asarray([np.sin(np.radians(bearing)), np.cos(np.radians(bearing))])
        bottom = frame.lonlat_of(xy=towards[None, :])[0]
        built = straight(
            line=LiftLine(a=bottom, b=node, lift_type=LiftType.GONDOLA, origin=LiftOrigin.PLACED),
            window=window,
            rules=rules,
        )
        assert isinstance(built, Done), built
        out[lift_id] = built.value
    return out


def _moved_boxes(*, geos: dict[str, LiftGeometry]) -> dict[str, F64]:
    """Each lift's top protected box where station placement moves it, in one frame."""
    shifts = station_shifts(geos=geos)
    frame = lifts_frame(geos=geos)
    return {lift_id: _top_box(geo=geo, frame=frame, shift=shifts[lift_id, True]) for lift_id, geo in geos.items()}


def _top_box(*, geo: LiftGeometry, frame: LocalFrame, shift: tuple[float, float]) -> F64:
    """A lift's top protected box moved by a shift forward into its line and to its left, in a frame."""
    at, d = station_axis(geo=geo, top=True, frame=frame)
    return station_footprint(at=at, d=d, plan=protected_box(geo=geo, top=True), shift=shift)


def _assert_wall_to_wall(*, boxes: dict[str, F64]) -> None:
    """No two boxes overlap, and each stands within the placement's resolution of another."""
    ids = sorted(boxes)
    for a in ids:
        others = [b for b in ids if b != a]
        assert not any(plans_overlap(a=boxes[a], b=boxes[b]) for b in others)
        assert min(plan_gap(a=boxes[a], b=boxes[b]) for b in others) <= STATION_TOUCH_M


def test_two_lifts_arriving_side_by_side_stand_side_by_side_wall_to_wall(rules: Rules) -> None:
    geos = _gondolas(bearings={"east": 178.0, "west": 182.0}, rules=rules)
    shifts = station_shifts(geos=geos)
    (east_forward, east_left), (west_forward, west_left) = shifts["east", True], shifts["west", True]
    # Facing into its line, due south, a lift's left is east: each moves sideways to its own line's side.
    assert east_left > 0.0 > west_left
    assert 0.0 <= east_forward <= 1.0
    assert 0.0 <= west_forward <= 1.0
    assert shifts["east", False] == shifts["west", False] == (0.0, 0.0)
    _assert_wall_to_wall(boxes=_moved_boxes(geos=geos))


def test_two_lifts_meeting_head_on_each_stop_equally_short_and_just_touch(rules: Rules) -> None:
    geos = _gondolas(bearings={"north": 0.0, "south": 180.0}, rules=rules)
    shifts = station_shifts(geos=geos)
    (north_forward, north_left), (south_forward, south_left) = shifts["north", True], shifts["south", True]
    assert north_forward > 1.0
    assert north_forward == pytest.approx(south_forward, abs=0.01)
    assert abs(north_left) < 0.01
    assert abs(south_left) < 0.01
    _assert_wall_to_wall(boxes=_moved_boxes(geos=geos))


def test_the_motion_turns_continuously_from_side_by_side_to_head_on(rules: Rules) -> None:
    halves = np.arange(2.0, 82.0, 5.0)
    moves = []
    for half in halves.tolist():
        geos = _gondolas(bearings={"east": 180.0 - half, "west": 180.0 + half}, rules=rules)
        forward, left = station_shifts(geos=geos)["east", True]
        moves.append((forward, left))
        _assert_wall_to_wall(boxes=_moved_boxes(geos=geos))
    forward, side = np.abs(np.asarray(moves)).T
    share = forward / np.hypot(forward, side)
    # From side by side the forward share of the move only grows as the lines open towards head on, ...
    assert share[0] < 0.1
    assert np.all(np.diff(share) > -0.01)
    # ... at a right angle each moves forward and sideways alike, ...
    right = int(np.argmin(np.abs(halves - 45.0)))
    assert 0.5 < forward.item(right) / side.item(right) < 2.0
    # ... and the move never jumps from one opening to the next.
    assert np.max(np.hypot(np.diff(forward), np.diff(side))) < 1.5


def test_three_stations_at_one_node_all_stand_apart(rules: Rules) -> None:
    geos = _gondolas(bearings={"a": 120.0, "b": 180.0, "c": 240.0}, rules=rules)
    shifts = station_shifts(geos=geos)
    assert all(shifts[lift_id, True][0] >= 0.0 for lift_id in geos)
    _assert_wall_to_wall(boxes=_moved_boxes(geos=geos))


def test_station_placement_depends_on_no_order(rules: Rules) -> None:
    bearings = {"a": 120.0, "b": 178.0, "c": 182.0, "d": 240.0, "e": 0.0}
    geos = _gondolas(bearings=bearings, rules=rules)
    shifts = station_shifts(geos=geos)
    for order in itertools.islice(itertools.permutations(geos), 1, None, 23):
        assert station_shifts(geos={k: geos[k] for k in order}) == shifts
    # Renamed in reverse, each lift still moves as before.
    renamed = {f"z{9 - k}": geos[lift_id] for k, lift_id in enumerate(sorted(geos))}
    moved = station_shifts(geos=renamed)
    for k, lift_id in enumerate(sorted(geos)):
        assert np.allclose(moved[f"z{9 - k}", True], shifts[lift_id, True], atol=1e-6)


def _pardatschgrat(*, rules_text: str) -> tuple[dict[str, LiftGeometry], LocalFrame, F64, tuple[str, str]]:
    """Ischgl loaded as the app loads it: every built lift, their frame, the Pardatschgrat node and its two lifts."""
    a = area(area_id=ISCHGL)
    s = session_for(rules_text=rules_text, areas=[area_json(area_id=ISCHGL)], win=area_window(boxes=(a.bbox,)))
    geos = {k: info.geo for k, info in s.der().lifts.items()}
    pick = {str(lift.name): k for k, lift in s.model.lifts.items()}
    grat, rama = pick["Pardatschgratbahn"], pick["Pardoramabahn"]
    assert s.model.lifts[grat].top == s.model.lifts[rama].top
    frame = lifts_frame(geos=geos)
    node = frame.xy_of(lonlat=s.model.nodes[s.model.lifts[grat].top].lonlat[None, :])[0]
    return geos, frame, node, (grat, rama)


def test_the_pardatschgrat_tops_stand_side_by_side_with_no_rope_over_the_other_hood(rules_text: str) -> None:
    geos, frame, node, (grat, rama) = _pardatschgrat(rules_text=rules_text)
    moves = {}
    for k in (grat, rama):
        at, d = station_axis(geo=geos[k], top=True, frame=frame)
        moves[k] = (float((at - node) @ d), float((at - node) @ np.asarray([-d[1], d[0]])))
    # The Pardoramabahn arrives west of the Pardatschgratbahn: it stands to its own left, the other to its right.
    assert moves[rama][1] > 4.0
    assert moves[grat][1] < -4.0
    assert all(abs(forward) <= 1.0 for forward, _left in moves.values())
    boxes = {k: _top_box(geo=geos[k], frame=frame, shift=(0.0, 0.0)) for k in (grat, rama)}
    assert not plans_overlap(a=boxes[grat], b=boxes[rama])
    for k, other in ((grat, rama), (rama, grat)):
        hood = frame.lonlat_of(xy=station_plan(geo=geos[other], top=True, frame=frame)).ravel()
        assert not crossed(a=geos[k].bottom[:2], b=geos[k].top[:2], covers=np.append(hood, 0.0)[None, :]).item(0)
    keys = [(k, top) for k in sorted(geos) for top in (False, True)]
    plans = {key: station_plan(geo=geos[key[0]], top=key[1], frame=frame) for key in keys}
    assert not [
        (x, y)
        for n, x in enumerate(keys)
        for y in keys[n + 1 :]
        if x[0] != y[0] and plans_overlap(a=plans[x], b=plans[y])
    ]
