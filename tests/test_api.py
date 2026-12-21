# Copyright (c) 2026 Michael Medek
"""The Session behind the worker protocol, with requests through JSON exactly like the worker's.

Every user action returns a state or a refusal and never raises for valid input; refusals and terrain requests leave
the session unchanged.
"""

import json
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from conftest import J, booted_session, call, decoded, load_area, load_window, loaded_session, meta_of, no_progress
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from skicore.api import METHODS, STEPPED, Session, new_session, steps
from skicore.areas import validate
from skicore.capacity import lift_capacity
from skicore.constants import ALPINFANS_DIFFICULTY, SNAP_M, WIDTH_BAND
from skicore.errors import ContractError
from skicore.geo import LocalFrame
from skicore.jsonvalue import Json, json_obj, json_str, load_json
from skicore.kinds import CapacityBasis, LiftType, RunClass
from skicore.propose import Proposal
from skicore.width import terrain_width

if TYPE_CHECKING:
    from collections.abc import Callable

LIFT_TYPES = ["surface_lift", "chairlift", "gondola", "aerial_tram", "funicular"]


def state(*, s: Session) -> J:
    return decoded(text=json.dumps(s.state()), where="state")


@pytest.fixture
def fresh(rules_text: str) -> "Callable[[], Session]":
    """A factory of freshly loaded sessions, so that every generated example starts from the same state."""

    def make() -> Session:
        return loaded_session(
            rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger")
        )

    return make


def two_points(*, s: Session, dy: float) -> tuple[list[float], list[float]]:
    """Two points on the fixture terrain, a little apart from the resort's nodes."""
    b = s.win().bounds()
    lon = b.west + 0.3 * (b.east - b.west)
    lat = b.south + 0.3 * (b.north - b.south)
    return [lon, lat], [lon, lat + dy]


def test_the_protocol_has_exactly_the_documented_methods() -> None:
    assert set(STEPPED) == {"extend", "connect"}
    assert set(METHODS) | set(STEPPED) == {
        "boot",
        "load_areas",
        "set_dem",
        "route_slope",
        "place_lift",
        "change_lift_type",
        "edit",
        "delete_object",
        "move_node",
        "merge_nodes",
        "delete_nodes",
        "cut_connection",
        "insert_node",
        "extend",
        "connect",
        "accept",
        "discard_proposals",
        "route_plan",
        "route_path",
        "undo",
        "save",
        "load_project",
    }


def test_unknown_methods_and_bad_arguments_are_contract_errors(hochzeiger: Session) -> None:
    with pytest.raises(ContractError):
        call(session=hochzeiger, method="fly", args={}, buf=None)
    with pytest.raises(ContractError):
        call(session=hochzeiger, method="edit", args={"object_id": "s1"}, buf=None)


def test_a_loaded_resort_has_real_slopes_and_lifts_with_alpinfans_names(hochzeiger: Session) -> None:
    st_ = state(s=hochzeiger)
    assert st_["slopes"]
    assert st_["lifts"]
    real = [x for x in st_["lifts"] if not x["source_id"].is_null]
    assert real
    assert all(x["name"] for x in real)
    for x in st_["slopes"]:
        # A real run never ends clearly above its start: within the height noise it keeps its mapped direction.
        assert x["coords"][0][2].num >= x["coords"][-1][2].num - hochzeiger.rules.hubs.level_eps_m
        # The profile plots the planner's own distances and grades, never a JS re-measurement.
        assert len(x["along"]) == len(x["coords"])
        assert len(x["grade"]) == len(x["coords"]) - 1


def test_every_hub_link_end_is_one_lon_lat_position_inside_the_window(hochzeiger: Session) -> None:
    # Regression: each end was emitted as [[lon, lat]], one array dimension more than the LineString consumer reads.
    links = state(s=hochzeiger)["hub_links"]
    assert links
    b = hochzeiger.win().bounds()
    for link in links:
        for key in ("a_lonlat", "b_lonlat"):
            end = link[key].floats
            assert end.shape == (2,)
            assert b.west <= end[0] <= b.east
            assert b.south <= end[1] <= b.north


def expected_capacity(*, s: Session, lift_type: LiftType, n: float, ride: float) -> tuple[float, CapacityBasis]:
    """The carrier model written out: n persons per carrier at the learned interval, per cycle, or the type median."""
    rules = s.rules.lifts[lift_type]
    interval = rules.interval
    if lift_type in {LiftType.CHAIRLIFT, LiftType.GONDOLA} and interval is not None:
        return 3600.0 * n / (interval.headway_s + interval.per_person_s * n), CapacityBasis.CARRIERS
    elif lift_type == LiftType.AERIAL_TRAM:
        return 3600.0 * n / (ride + s.rules.tram.dwell_s), CapacityBasis.CARRIERS
    elif lift_type in {LiftType.SURFACE_LIFT, LiftType.FUNICULAR}:
        return rules.capacity.p50, CapacityBasis.TYPE
    else:
        msg = f"unreachable: lift type {lift_type} with interval {interval}"
        raise ValueError(msg)


def assert_type_capacity(*, s: Session, lift: J) -> None:
    """A placed lift has no published carrier: its type's median occupancy in its type's formula, or its median."""
    t = LiftType(lift["type"].text)
    ride = s.der().lifts[lift["id"].text].geo.ride_time
    q, basis = expected_capacity(s=s, lift_type=t, n=s.rules.lifts[t].occupancy.p50, ride=ride)
    assert lift["stats"]["capacity"].num == round(q)
    assert lift["capacity_basis"].text == basis.value
    assert lift_capacity(
        lift_type=t, capacity=None, occupancy=None, ride=ride, rules=s.rules
    ).capacity == pytest.approx(q)


@pytest.mark.parametrize("lift_type", LIFT_TYPES)
def test_a_lift_of_each_type_and_a_type_change_keeps_the_name(hochzeiger: Session, lift_type: str) -> None:
    a, b = two_points(s=hochzeiger, dy=0.012)
    # The top is clicked first.
    out = call(session=hochzeiger, method="place_lift", args={"a": b, "b": a, "type": lift_type}, buf=None)
    assert "state" in out, out.value
    lid = out["lift_id"].text
    lift = next(x for x in out["state"]["lifts"] if x["id"].text == lid)
    assert lift["stats"]["rise"].num > 0
    assert lift["type"].text == lift_type
    assert_type_capacity(s=hochzeiger, lift=lift)
    if lift_type == "funicular":  # a straight track through the terrain: no pylons, no sag
        c = lift["cable"].floats
        t = np.linspace(0.0, 1.0, len(c))[:, None]
        line = c[0] + t * (c[-1] - c[0])
        assert lift["pylons"].value == []
        assert np.allclose(c[:, :2], line[:, :2], atol=1e-5)
        assert np.allclose(c[:, 2], line[:, 2], atol=0.2)  # heights are sent to a decimetre
    # The planner sends the ground under every cable vertex, so the profile never samples terrain itself.
    assert all(g.num <= c[2].num for g, c in zip(lift["ground"], lift["cable"], strict=True))
    assert lift["along"][0].num == 0
    assert abs(lift["along"][-1].num - lift["stats"]["length"].num) <= 1
    assert len(lift["pylon_along"]) == len(lift["pylons"])
    other = next(t for t in ("gondola", "chairlift") if t != lift_type)
    out2 = call(session=hochzeiger, method="change_lift_type", args={"lift_id": lid, "type": other}, buf=None)
    if "state" in out2:
        again = next(x for x in out2["state"]["lifts"] if x["id"].text == lid)
        assert again["name"].text == lift["name"].text
        assert again["type"].text == other
        assert_type_capacity(s=hochzeiger, lift=again)
    elif "refused" in out2:
        assert hochzeiger.model.lifts[lid].lift_type == LiftType(lift_type)  # a refused retype changes nothing
    else:
        msg = f"unreachable: change_lift_type answered {out2.value}"
        raise ValueError(msg)


def test_refused_actions_leave_the_state_unchanged(hochzeiger: Session) -> None:
    before = state(s=hochzeiger)
    a, _ = two_points(s=hochzeiger, dy=0.0)
    near = [a[0], a[1] + 0.0003]
    out = call(session=hochzeiger, method="place_lift", args={"a": a, "b": near, "type": "gondola"}, buf=None)
    assert out["refused"]["reason"].text == "lift_too_short"
    out = call(session=hochzeiger, method="route_slope", args={"sketch": [a]}, buf=None)
    assert out["refused"]["reason"].text == "sketch_too_short"
    assert state(s=hochzeiger).value == before.value


def test_terrain_beyond_the_window_is_requested_and_the_session_is_unchanged(hochzeiger: Session) -> None:
    before = state(s=hochzeiger)
    b = hochzeiger.win().bounds()
    far = [[b.east + 0.05, b.north - 0.01], [b.east + 0.06, b.north - 0.02]]
    out = call(session=hochzeiger, method="route_slope", args={"sketch": far}, buf=None)
    assert out.keys() == {"needs_window"}
    assert state(s=hochzeiger).value == before.value


def test_a_slope_with_two_four_and_eight_points_routes_with_one_class(hochzeiger: Session) -> None:
    b = hochzeiger.win().bounds()
    top = np.asarray([b.west + 0.55 * (b.east - b.west), b.south + 0.25 * (b.north - b.south)])
    bottom = np.asarray([top[0] + 0.004, top[1] + 0.008])
    classes = []
    for n in (2, 4, 8):
        line = []
        for t in cast("list[float]", np.linspace(0, 1, n).tolist()):
            p = top + t * (bottom - top)
            line.append([p.item(0), p.item(1)])
        out = call(session=hochzeiger, method="route_slope", args={"sketch": line}, buf=None)
        if "state" in out:
            sl = next(x for x in out["state"]["slopes"] if x["id"].text == out["slope_id"].text)
            classes.append(sl["class"].text)
            call(session=hochzeiger, method="undo", args={}, buf=None)
    assert len(set(classes)) <= 1


def test_undo_restores_the_previous_state_exactly(hochzeiger: Session) -> None:
    before = state(s=hochzeiger)
    lid = before["lifts"][0]["id"].text
    call(session=hochzeiger, method="delete_object", args={"object_id": lid}, buf=None)
    after = call(session=hochzeiger, method="undo", args={}, buf=None)["state"]
    assert after["lifts"].value == before["lifts"].value
    assert after["slopes"].value == before["slopes"].value
    assert call(session=hochzeiger, method="undo", args={}, buf=None)["refused"]["reason"].text == "nothing_to_undo"


def test_dragging_a_station_rebuilds_its_lift_there_or_is_refused_and_changes_nothing(
    fresh: "Callable[[], Session]",
) -> None:
    moved = 0
    for lift_id in sorted(fresh().model.lifts):
        s = fresh()
        before = state(s=s)
        top = s.model.lifts[lift_id].top
        to = [float(s.model.nodes[top].lonlat[0]) + 0.0006, float(s.model.nodes[top].lonlat[1])]
        out = call(session=s, method="move_node", args={"node_id": top, "to": to}, buf=None)
        if "state" in out:
            moved += 1
            # The top lands where it is dropped or, within the snap distance of another node, merges onto it.
            landed = s.model.nodes[s.model.lifts[lift_id].top].lonlat
            off = LocalFrame(lon0=to[0], lat0=to[1]).xy_of(lonlat=landed[None, :])[0]
            assert float(np.hypot(off[0], off[1])) <= SNAP_M + 1e-6
            assert np.allclose(s.der().lifts[lift_id].geo.top[:2], landed)
        elif "refused" in out:
            assert out["refused"]["reason"].text == "no_pylon_solution"
            assert state(s=s).value == before.value
        else:
            msg = f"unreachable: move_node answered {out.value}"
            raise ValueError(msg)
    assert moved


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@cast(
    "Callable[[Callable[[Callable[[], Session], float, float, int], None]], Callable[[Callable[[], Session]], None]]",
    given(dx=st.floats(-0.003, 0.003), dy=st.floats(-0.003, 0.003), k=st.integers(0, 50)),
)
def test_fuzzed_valid_drags_never_crash(fresh: "Callable[[], Session]", dx: float, dy: float, k: int) -> None:
    """Each example drags on a fresh session: a refusal or a terrain request changes nothing, a move lands the node."""
    s = fresh()
    before = state(s=s)
    node_id = sorted(s.model.nodes)[k % len(s.model.nodes)]
    to = [float(s.model.nodes[node_id].lonlat[0]) + dx, float(s.model.nodes[node_id].lonlat[1]) + dy]
    out = call(session=s, method="move_node", args={"node_id": node_id, "to": to}, buf=None)
    assert out.keys() & {"state", "refused", "needs_window"}
    if "state" in out:
        # The node lands where it is dropped or, dropped within the snap distance of another node, merges onto it.
        if node_id in s.model.nodes:
            frame = LocalFrame(lon0=to[0], lat0=to[1])
            off = frame.xy_of(lonlat=s.model.nodes[node_id].lonlat[None, :])[0]
            assert float(np.hypot(off[0], off[1])) <= SNAP_M + 1e-6
    elif out.keys() & {"refused", "needs_window"}:
        assert state(s=s).value == before.value
    else:
        msg = f"unreachable: move_node answered {out.value}"
        raise ValueError(msg)


def test_save_and_load_give_an_identical_state(hochzeiger: Session, rules_text: str) -> None:
    a, b = two_points(s=hochzeiger, dy=0.012)
    call(session=hochzeiger, method="place_lift", args={"a": a, "b": b, "type": "chairlift"}, buf=None)
    before = state(s=hochzeiger)
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    win = load_window(name="hochzeiger")
    fresh = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=win)
    out = call(
        session=fresh,
        method="load_project",
        args={"project_json": text, "areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.values.ravel(),
    )
    after = out["state"]
    for key in ("nodes", "slopes", "lifts", "summary"):
        assert after[key].value == before[key].value, key


def test_a_project_file_that_breaks_the_schema_is_a_contract_error(hochzeiger: Session) -> None:
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    slopes = json_obj(value=doc["slopes"], where="project.slopes")
    json_obj(value=slopes[next(iter(slopes))], where="project.slopes[0]")["colour"] = "red"
    win = load_window(name="hochzeiger")
    with pytest.raises(ContractError):
        call(
            session=hochzeiger,
            method="load_project",
            args={
                "project_json": json.dumps(doc),
                "areas": [load_area(name="hochzeiger")],
                "dem_meta": meta_of(win=win),
            },
            buf=win.values.ravel(),
        )


def test_the_route_planner_rides_a_lift_from_its_bottom_to_its_top(hochzeiger: Session) -> None:
    st_ = state(s=hochzeiger)
    lift = next(x for x in st_["lifts"] if x["type"].text != "surface_lift")
    out = call(
        session=hochzeiger,
        method="route_plan",
        args={"start": lift["bottom"].text, "end": lift["top"].text},
        buf=None,
    )
    assert out["routes"].keys() == {"novice", "easy", "intermediate", "advanced"}
    for cls in sorted(out["routes"].keys()):
        for criterion in sorted(out["routes"][cls].keys()):
            route = out["routes"][cls][criterion]
            assert route["steps"][0]["kind"].text == "lift"
            assert route["steps"][0]["id"].text == lift["id"].text


def test_merging_two_nodes_of_one_path_is_refused_and_leaves_the_state_unchanged(hochzeiger: Session) -> None:
    slope = max(state(s=hochzeiger)["slopes"], key=lambda x: len(x["coords"]))
    mid = [c.num for c in slope["coords"][len(slope["coords"]) // 2].items[:2]]
    assert "state" in call(
        session=hochzeiger, method="insert_node", args={"object_id": slope["id"].text, "at": mid}, buf=None
    )
    chain = list(hochzeiger.model.slopes[slope["id"].text].nodes)
    before = state(s=hochzeiger)
    out = call(session=hochzeiger, method="merge_nodes", args={"node_ids": [chain[0], chain[2]]}, buf=None)
    assert out["refused"]["reason"].text in {"merge_closes_loop", "merge_span_too_large"}
    assert state(s=hochzeiger).value == before.value


def test_merging_two_stations_of_different_lifts_refuses_or_applies_never_crashes(hochzeiger: Session) -> None:
    """Regression: the first moved lift was rebuilt while the second still pointed at a deleted node."""
    lifts = sorted(hochzeiger.model.lifts.values(), key=lambda x: x.id)
    a, b = lifts[0].top, lifts[1].top
    before = state(s=hochzeiger)
    out = call(session=hochzeiger, method="merge_nodes", args={"node_ids": [a, b]}, buf=None)
    assert "state" in out or "refused" in out
    if "refused" in out:
        assert state(s=hochzeiger).value == before.value


def test_merging_the_two_stations_of_one_lift_is_refused_and_leaves_the_state_unchanged(hochzeiger: Session) -> None:
    lift = min(hochzeiger.model.lifts.values(), key=lambda x: x.id)
    before = state(s=hochzeiger)
    out = call(session=hochzeiger, method="merge_nodes", args={"node_ids": [lift.bottom, lift.top]}, buf=None)
    assert out["refused"]["reason"].text == "merge_lift_stations"
    assert state(s=hochzeiger).value == before.value


def test_an_empty_design_loads_without_terrain(rules_text: str) -> None:
    s = new_session(rules_json=rules_text, progress=no_progress)
    text = call(session=s, method="save", args={}, buf=None)["project_json"].text
    out = call(session=s, method="load_project", args={"project_json": text, "areas": [], "dem_meta": None}, buf=None)
    assert out["state"]["nodes"].value == []
    assert out["state"]["undo_depth"].num == 0


def test_undoing_a_load_forgets_its_areas_so_they_load_again(rules_text: str) -> None:
    """Regression: the main thread kept an undone load's areas as loaded, so the resort could never load again."""
    win = load_window(name="pair")
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="biberwier")], win=win)
    first = state(s=s)
    out = call(
        session=s,
        method="load_areas",
        args={"areas": [load_area(name="lermoos")], "dem_meta": meta_of(win=win)},
        buf=win.values.ravel(),
    )
    lermoos = json_str(value=load_area(name="lermoos")["id"], where="area_lermoos.id")
    assert {x.text for x in out["state"]["area_ids"]} == {x.text for x in first["area_ids"]} | {lermoos}
    undone = call(session=s, method="undo", args={}, buf=None)["state"]
    assert undone["area_ids"].value == first["area_ids"].value
    again = call(
        session=s,
        method="load_areas",
        args={"areas": [load_area(name="lermoos")], "dem_meta": meta_of(win=win)},
        buf=win.values.ravel(),
    )
    assert len(again["state"]["lifts"]) == len(out["state"]["lifts"])


def test_a_chosen_area_whose_features_are_all_loaded_is_recorded_and_adds_no_object_twice(rules_text: str) -> None:
    """Regression: the main thread dropped a chosen resort whose features another loaded area held; it never loaded."""
    win = load_window(name="pair")
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="biberwier")], win=win)
    first = state(s=s)
    twin = {**load_area(name="biberwier"), "id": "twin-of-biberwier", "name": "Twin"}
    out = call(
        session=s, method="load_areas", args={"areas": [twin], "dem_meta": meta_of(win=win)}, buf=win.values.ravel()
    )["state"]
    assert {x.text for x in out["area_ids"]} == {x.text for x in first["area_ids"]} | {"twin-of-biberwier"}
    assert [x.text for x in out["resort_ids"]] == [*(x.text for x in first["resort_ids"]), "twin-of-biberwier"]
    for key in ("nodes", "slopes", "lifts"):
        assert out[key].value == first[key].value, key


def test_work_on_a_blank_map_requests_its_terrain_and_a_later_load_keeps_it(rules_text: str) -> None:
    """Regression: before any resort, a lift click crashed on the missing window, and a load then dropped the design."""
    win = load_window(name="hochzeiger")
    s = booted_session(rules_text=rules_text)
    b = load_window(name="hochzeiger").bounds()
    a = [b.west + 0.3 * (b.east - b.west), b.south + 0.3 * (b.north - b.south)]
    top = [a[0], a[1] + 0.012]
    asked = call(session=s, method="place_lift", args={"a": a, "b": top, "type": "chairlift"}, buf=None)
    assert asked.keys() == {"needs_window"}
    assert "state" in call(session=s, method="set_dem", args={"dem_meta": meta_of(win=win)}, buf=win.values.ravel())
    placed = call(session=s, method="place_lift", args={"a": a, "b": top, "type": "chairlift"}, buf=None)
    lid = placed["lift_id"].text
    out = call(
        session=s,
        method="load_areas",
        args={"areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.values.ravel(),
    )
    assert lid in {x["id"].text for x in out["state"]["lifts"]}
    assert out["state"]["undo_depth"].num == 2


def test_a_route_from_a_node_to_itself_is_refused_naming_the_same_node(hochzeiger: Session) -> None:
    """Regression: a route from a node to itself was refused as "no route connects these two nodes"."""
    before = state(s=hochzeiger)
    node = before["nodes"][0]["id"].text
    out = call(session=hochzeiger, method="route_plan", args={"start": node, "end": node}, buf=None)
    assert out["refused"]["reason"].text == "same_node"
    assert state(s=hochzeiger).value == before.value


def test_work_on_a_blank_map_beyond_the_terrain_coverage_is_refused(rules_text: str) -> None:
    """Regression: a blank-map action wholly outside the DEM asked for a window no download can serve."""
    s = booted_session(rules_text=rules_text)
    paris = {"a": [2.30, 48.80], "b": [2.31, 48.81], "type": "chairlift"}
    out = call(session=s, method="place_lift", args=paris, buf=None)
    assert out["refused"]["reason"].text == "outside_terrain"


def test_two_loaded_resorts_each_keep_their_own_core_area(rules_text: str) -> None:
    """Regression: only the largest network was the core, so a whole neighbouring resort showed as disconnected."""
    s = loaded_session(
        rules_text=rules_text,
        areas=[load_area(name="lermoos"), load_area(name="biberwier")],
        win=load_window(name="pair"),
    )
    lifts = state(s=s)["lifts"]
    for name in ("lermoos", "biberwier"):
        own = {x.source_id for x in validate(geojson=load_area(name=name)).lifts}
        assert all(x["in_core"] for x in lifts if x["source_id"].value in own), name


def test_real_objects_keep_their_published_difficulty_and_capacity(hochzeiger: Session) -> None:
    """Real slopes show their mapped difficulty and real lifts their published capacity, not re-derived values."""
    area = validate(geojson=load_area(name="hochzeiger"))
    mapped = {x.source_id: ALPINFANS_DIFFICULTY[x.diff] for x in area.runs if x.diff in ALPINFANS_DIFFICULTY}
    published = {x.source_id: x.capacity for x in area.lifts if x.capacity > 0}
    st = state(s=hochzeiger)
    slopes = [x for x in st["slopes"] if x["source_id"].value in mapped]
    lifts = [x for x in st["lifts"] if x["source_id"].value in published]
    assert slopes
    assert lifts
    assert all(x["class"].text == mapped[x["source_id"].text].value and x["class_set"] for x in slopes)
    assert all(x["stats"]["capacity"].num == round(published[x["source_id"].text]) for x in lifts)
    assert all(x["capacity_basis"].text == CapacityBasis.SET.value for x in lifts)


def test_an_edit_sets_name_difficulty_and_capacity_and_a_geometry_edit_frees_them(hochzeiger: Session) -> None:
    st = state(s=hochzeiger)
    slope = next(x for x in st["slopes"] if not x["source_id"].is_null)
    other = next(c for c in ("expert", "novice") if c != slope["class"].text)
    out = call(
        session=hochzeiger,
        method="edit",
        args={"object_id": slope["id"].text, "name": "Testpiste", "difficulty": other, "capacity": None},
        buf=None,
    )
    edited = next(x for x in out["state"]["slopes"] if x["id"].text == slope["id"].text)
    assert edited["name"].text == "Testpiste"
    assert edited["class"].text == other
    assert edited["class_set"]
    lift = next(x for x in st["lifts"] if not x["source_id"].is_null)
    out = call(
        session=hochzeiger,
        method="edit",
        args={"object_id": lift["id"].text, "name": lift["name"].text, "difficulty": None, "capacity": 1234},
        buf=None,
    )
    assert next(x for x in out["state"]["lifts"] if x["id"].text == lift["id"].text)["stats"]["capacity"].num == 1234
    # Moving a station rebuilds the lift, so it is estimated again from its type's carriers.
    nodes = {n["id"].text: n for n in out["state"]["nodes"]}
    top = nodes[lift["top"].text]
    moved = call(
        session=hochzeiger,
        method="move_node",
        args={"node_id": lift["top"].text, "to": [top["lon"].num + 0.0002, top["lat"].num]},
        buf=None,
    )
    if "state" in moved:
        x = hochzeiger.model.lifts[lift["id"].text]
        assert (x.capacity, x.occupancy) == (None, None)
        shown = next(y for y in moved["state"]["lifts"] if y["id"].text == lift["id"].text)
        assert shown["capacity_basis"].text != CapacityBasis.SET.value
    elif "refused" in moved:
        assert hochzeiger.model.lifts[lift["id"].text].capacity == 1234  # a refused move changes nothing
    else:
        msg = f"unreachable: move_node answered {moved.value}"
        raise ValueError(msg)


def test_a_capacity_that_is_not_positive_is_refused_and_changes_nothing(hochzeiger: Session) -> None:
    before = state(s=hochzeiger)
    lift = before["lifts"][0]
    out = call(
        session=hochzeiger,
        method="edit",
        args={"object_id": lift["id"].text, "name": lift["name"].text, "difficulty": None, "capacity": 0},
        buf=None,
    )
    assert out["refused"]["reason"].text == "invalid_capacity"
    assert state(s=hochzeiger)["version"].num == before["version"].num


def test_discarding_a_proposal_drops_it_and_the_proposals_built_on_it(rules_text: str) -> None:
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))

    def prop(*, pid: str, on: tuple[str, ...]) -> Proposal:
        return Proposal(id=pid, depends_on=on, nodes={}, runs=(), lifts=(), score=0.0)

    s.proposals = [prop(pid="p1", on=()), prop(pid="p2", on=("p1",)), prop(pid="p3", on=())]
    call(session=s, method="discard_proposals", args={"proposal_ids": ["p1"]}, buf=None)
    assert [p.id for p in s.proposals] == ["p3"]
    with pytest.raises(ContractError):
        call(session=s, method="discard_proposals", args={"proposal_ids": ["p9"]}, buf=None)


def test_a_route_job_of_an_unknown_class_is_a_contract_error(hochzeiger: Session) -> None:
    with pytest.raises(ContractError):
        call(
            session=hochzeiger,
            method="route_path",
            args={"frame": [10.8, 47.1], "sketch": [[0.0, 0.0], [0.0, -500.0]], "run_class": "novice"},
            buf=None,
        )


def test_a_route_batch_answered_with_the_wrong_number_of_paths_is_a_contract_error(rules_text: str) -> None:
    """The worker answers every batch with one result per job, in job order; anything else is a broken message."""
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    b = s.win().bounds()
    w, e = b.west + 0.2 * (b.east - b.west), b.west + 0.8 * (b.east - b.west)
    so, n = b.south + 0.2 * (b.north - b.south), b.south + 0.8 * (b.north - b.south)
    gen = steps(
        session=s, method="extend", args_json=json.dumps({"lasso": [[w, so], [e, so], [e, n], [w, n]]}), buf=None
    )
    batch = next(gen)
    assert batch.jobs
    with pytest.raises(ContractError):
        gen.send("[]")


def test_a_node_dropped_next_to_another_snaps_onto_it_and_connects(hochzeiger: Session) -> None:
    """Regression: a slope end dropped beside a lift station stayed a separate node, so nothing connected."""
    m = hochzeiger.model
    stations = {n for x in m.lifts.values() for n in (x.bottom, x.top)}
    slope = next(x for x in m.slopes.values() if x.nodes[-1] not in stations)
    end = slope.nodes[-1]
    station = next(iter(sorted(stations)))
    target = m.nodes[station]
    out = call(
        session=hochzeiger, method="move_node", args={"node_id": end, "to": [target.lon + 0.0001, target.lat]}, buf=None
    )
    if "state" in out:  # refused only when the slope cannot reach the station; never a crash
        moved = hochzeiger.model.slopes[slope.id]
        assert station in moved.nodes or end not in hochzeiger.model.nodes  # the two nodes became one
        assert len(hochzeiger.model.nodes) < len(m.nodes) + 1


def test_a_lift_on_one_station_a_cut_of_unjoined_nodes_and_an_insert_on_a_node_are_refused(hochzeiger: Session) -> None:
    lift = min(hochzeiger.model.lifts.values(), key=lambda x: x.id)
    top = [float(x) for x in hochzeiger.model.nodes[lift.top].lonlat]
    slope = min(hochzeiger.model.slopes.values(), key=lambda x: x.id)
    start = [float(x) for x in hochzeiger.model.nodes[slope.nodes[0]].lonlat]
    before = state(s=hochzeiger)
    asks = (
        ("place_lift", {"a": top, "b": top, "type": "gondola"}, "same_station"),
        ("cut_connection", {"a": lift.bottom, "b": lift.top}, "not_adjacent"),
        ("insert_node", {"object_id": slope.id, "at": start}, "insert_too_close"),
    )
    for method, args, reason in asks:
        out = call(session=hochzeiger, method=method, args=args, buf=None)
        assert out["refused"]["reason"].text == reason
        assert state(s=hochzeiger).value == before.value


def test_a_non_finite_number_in_a_request_is_a_contract_error(hochzeiger: Session) -> None:
    """Regression: NaN and Infinity parse as JSON numbers in Python, so the boundary must reject them itself."""
    a, b = two_points(s=hochzeiger, dy=0.01)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ContractError):
            call(session=hochzeiger, method="place_lift", args={"a": [bad, a[1]], "b": b, "type": "gondola"}, buf=None)


def test_a_slope_is_never_wider_than_its_terrain_allows(hochzeiger: Session) -> None:
    """Regression: traffic and the class minimum never widen a slope beyond the cut limit."""
    d = hochzeiger.der()
    short = 0
    for info in d.slopes.values():
        limit = terrain_width(cross_slope=info.m.cross)
        assert np.all(info.width <= limit)
        band = WIDTH_BAND[info.run_class]
        short += int(np.any(limit < band.w_min))
    assert short > 0  # the fixture has terrain narrower than a class minimum, where the old rule widened it


def test_a_rename_keeps_the_derivation_and_changes_only_the_name(hochzeiger: Session) -> None:
    """Regression: a name feeds no derived quantity, so a rename reuses the derivation instead of planning again."""
    for kind in ("slopes", "lifts"):
        before = state(s=hochzeiger)
        derived = hochzeiger.der()
        obj = before[kind][0]
        oid = obj["id"].text
        out = call(
            session=hochzeiger,
            method="edit",
            args={"object_id": oid, "name": "Umbenannt", "difficulty": None, "capacity": None},
            buf=None,
        )
        assert hochzeiger.der().graph is derived.graph
        after = out["state"]
        renamed_obj = next(x for x in after[kind] if x["id"].text == oid)
        assert renamed_obj["name"].text == "Umbenannt"
        assert renamed_obj.keys() == obj.keys()
        assert all(renamed_obj[k].value == obj[k].value for k in obj.keys() - {"name"})
        for other in ("slopes", "lifts", "nodes", "hub_links", "summary"):
            if other != kind:
                assert after[other].value == before[other].value
        assert [x.value for x in after[kind] if x["id"].text != oid] == [
            x.value for x in before[kind] if x["id"].text != oid
        ]


def test_no_edit_builds_a_slope_steeper_than_the_expert_cap(fresh: "Callable[[], Session]") -> None:
    """Owner rule: a slope steeper over 300 m than the expert cap is no safe piste, so no edit ever builds one."""
    probe = fresh()
    cap = probe.rules.runs[RunClass.EXPERT].cap300
    steep = sorted(probe.der().slopes, key=lambda k: -probe.der().slopes[k].m.steep300)[:4]
    assert probe.der().slopes[steep[0]].m.steep300 > cap  # the fixture holds a real slope beyond the cap
    for sid in steep:
        for end in (0, -1):
            s = fresh()
            before = state(s=s)
            node = s.model.slopes[sid].nodes[end]
            to = [float(s.model.nodes[node].lonlat[0]) + 0.0004, float(s.model.nodes[node].lonlat[1]) + 0.0002]
            out = call(session=s, method="move_node", args={"node_id": node, "to": to}, buf=None)
            if "state" in out:
                free = [k for k, x in s.model.slopes.items() if x.difficulty is None]
                assert all(s.der().slopes[k].m.steep300 <= cap + 1e-9 for k in free)
            elif "refused" in out:
                assert state(s=s).value == before.value
            else:
                msg = f"unreachable: move_node answered {out.value}"
                raise ValueError(msg)


def test_a_sketch_too_long_to_route_is_refused_and_changes_nothing(hochzeiger: Session) -> None:
    """Regression: the corridor of a long zigzag sketch was built over its whole padded box before any check."""
    b = hochzeiger.win().bounds()
    west, east = b.west + 0.2 * (b.east - b.west), b.west + 0.8 * (b.east - b.west)
    lats = np.linspace(b.south + 0.8 * (b.north - b.south), b.south + 0.2 * (b.north - b.south), 60)
    sketch = [[(west, east)[k % 2], float(lat)] for k, lat in enumerate(lats.tolist())]
    before = state(s=hochzeiger)
    out = call(session=hochzeiger, method="route_slope", args={"sketch": sketch}, buf=None)
    assert out["refused"]["reason"].text == "sketch_too_large"
    assert state(s=hochzeiger).value == before.value


def _reload(*, s: Session, doc: object) -> J:
    win = load_window(name="hochzeiger")
    return call(
        session=s,
        method="load_project",
        args={"project_json": json.dumps(doc), "areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.values.ravel(),
    )


@pytest.mark.parametrize(("key", "value"), [("capacity", 0.0), ("capacity", -5.0), ("occupancy", 0.0)])
def test_a_project_capacity_or_occupancy_that_is_not_positive_is_a_contract_error(
    hochzeiger: Session, key: str, value: float
) -> None:
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    lifts = json_obj(value=doc["lifts"], where="project.lifts")
    json_obj(value=lifts[next(iter(lifts))], where="project.lifts[0]")[key] = value
    with pytest.raises(ContractError):
        _reload(s=hochzeiger, doc=doc)


def hidden_session(*, rules_text: str) -> Session:
    """Hochzeiger with every published lift capacity hidden, as the data contract writes an unpublished one: 0."""
    area = load_area(name="hochzeiger")
    features = cast("list[dict[str, dict[str, object]]]", area["features"])
    hidden: list[dict[str, dict[str, object]]] = []
    for f in features:
        if f["properties"]["kind"] == "lift":
            hidden.append({**f, "properties": {**f["properties"], "capacity": 0}})
        elif f["properties"]["kind"] != "lift":
            hidden.append(f)
        else:
            msg = f"unreachable: feature {f}"
            raise ValueError(msg)
    return loaded_session(
        rules_text=rules_text,
        areas=[cast("dict[str, Json]", {**area, "features": hidden})],
        win=load_window(name="hochzeiger"),
    )


def test_an_unpublished_capacity_is_estimated_from_the_lifts_published_carriers(rules_text: str) -> None:
    """Regression: an unpublished capacity was sized from the flow its runs carry (Zeblasbahn, 6-seat: 3,905 p/h).

    A chairlift or gondola carries 3600 n / (a + b n) with its published occupancy n, an aerial tram one cabin of n
    per cycle, and a surface lift or funicular its type's median.
    """
    s = hidden_session(rules_text=rules_text)
    occupancy = {x.source_id: x.occupancy for x in validate(geojson=load_area(name="hochzeiger")).lifts}
    lifts = {x["id"].text: x for x in state(s=s)["lifts"]}
    assert lifts
    for lid, x in s.model.lifts.items():
        assert x.source is not None
        assert x.capacity is None
        n = occupancy[x.source.id]
        if n > 0:
            assert x.occupancy == n
            carriers = n
        elif n == 0:
            assert x.occupancy is None
            carriers = s.rules.lifts[x.lift_type].occupancy.p50
        else:
            msg = f"unreachable: published occupancy {n}"
            raise ValueError(msg)
        q, basis = expected_capacity(s=s, lift_type=x.lift_type, n=carriers, ride=s.der().lifts[lid].geo.ride_time)
        assert lifts[lid]["stats"]["capacity"].num == round(q)
        assert lifts[lid]["capacity_basis"].text == basis.value
    assert any(x.occupancy is not None for x in s.model.lifts.values())


def test_the_published_occupancy_is_saved_and_a_type_change_drops_it(rules_text: str) -> None:
    s = hidden_session(rules_text=rules_text)
    lid, x = next((k, v) for k, v in sorted(s.model.lifts.items()) if v.occupancy is not None)
    text = call(session=s, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    saved = json_obj(value=json_obj(value=doc["lifts"], where="lifts")[lid], where=lid)
    assert saved["occupancy"] == x.occupancy
    before = state(s=s)["lifts"].value
    assert "state" in _reload(s=s, doc=doc)
    assert s.model.lifts[lid].occupancy == x.occupancy
    assert state(s=s)["lifts"].value == before
    other = next(t for t in (LiftType.CHAIRLIFT, LiftType.GONDOLA) if t != x.lift_type)
    out = call(session=s, method="change_lift_type", args={"lift_id": lid, "type": other.value}, buf=None)
    if "state" in out:
        assert s.model.lifts[lid].occupancy is None
        assert_type_capacity(s=s, lift=next(y for y in out["state"]["lifts"] if y["id"].text == lid))
    elif "refused" in out:
        assert s.model.lifts[lid].occupancy == x.occupancy  # a refused retype changes nothing
    else:
        msg = f"unreachable: change_lift_type answered {out.value}"
        raise ValueError(msg)
