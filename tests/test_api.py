# Copyright (c) 2026 Michael Medek
"""The Session behind the worker protocol, with requests through JSON exactly like the worker's.

Every user action returns a state or a refusal and never raises for valid input; refusals and terrain requests leave
the session unchanged.
"""

import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, assert_never, cast

import numpy as np
import pytest
from conftest import (
    J,
    booted_session,
    call,
    decoded,
    load_area,
    load_window,
    loaded_session,
    meta_of,
    no_progress,
    pair_session,
    spare_resort_ids,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from sets import area_json
from test_graph import FLAT, FRAME, net, terrain

from skicore import edits, landing, router
from skicore.api import METHODS, STEPPED, Session, new_session, steps, still_open
from skicore.areas import AreaData, run_grade, validate
from skicore.capacity import (
    CapacityRange,
    capacity_range,
    carrier_headway,
    carrier_spacing,
    carriers,
    held_carriers,
    held_published,
    imported_persons,
    lift_capacity,
)
from skicore.classify import classify
from skicore.constants import (
    ALPINFANS_DIFFICULTY,
    ALPINFANS_LIFT_TYPE,
    ALPINFANS_TYPE_PERSONS,
    CAPACITY_RANGE_PPH,
    CAPACITY_STEP_PPH,
    CARRIER_HANG_M,
    CARRIER_PERSONS,
    CARRIER_SIZES,
    COORD_DECIMALS,
    COORD_STEP_M,
    EXTENSION_MARGIN_DEG,
    HOOD_PLAN,
    LIFT_PARAMS,
    LINE_SPEED_M_S,
    METRES_PER_DEG,
    PERCENT,
    PROJECT_VERSION,
    STATION_PLAN,
    STATION_TOUCH_M,
    STEEP_LONG_M,
    TRAM_DWELL_S,
    WIDTH_BAND,
    WINDOW_MARGIN_DEG,
)
from skicore.cores import lift_homes
from skicore.derive import skied_as_mapped
from skicore.errors import ContractError
from skicore.geo import F64, LocalFrame, frame_for, pair_distance
from skicore.graph import EdgeKind, build_graph
from skicore.jsonvalue import Json, json_arr, json_num, json_obj, json_str, load_json
from skicore.kinds import RUN_CLASS_ORDER, SHUTTLES, LiftOrigin, LiftType, RefusalReason, RunClass
from skicore.lifts import long_enough, measure_lines
from skicore.loading import landed_on_lines
from skicore.model import Model, Slope, frozen_map, id_number
from skicore.polyline import cumulative_length, points_to_polyline, resample_n
from skicore.progress import Recorder
from skicore.propose import GenLift, Proposal
from skicore.route_plan import Criterion
from skicore.rules import Rules
from skicore.state import ll
from skicore.terrain import Bounds, elevation, to_cell, window_from_meta
from skicore.terrain_file import cache_path, read_window
from skicore.width import terrain_width

if TYPE_CHECKING:
    from collections.abc import Callable
elif not TYPE_CHECKING:
    pass  # the names serve only as annotations, so nothing is imported at run time
else:
    assert_never(TYPE_CHECKING)

LIFT_TYPES = ["surface_lift", "chairlift", "gondola", "three_s", "aerial_tram"]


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


def _unversioned(*, st: J) -> dict[str, Json]:
    """A state without its version, which every change counts on, an undo too."""
    return {k: st[k].value for k in sorted(st.keys() - {"version"})}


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
        "name_objects",
        "discard_proposals",
        "close_proposals",
        "route_plan",
        "ski_signs",
        "route_path",
        "undo",
        "save",
        "design_summary",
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


def test_an_extend_lasso_too_large_to_plan_is_refused_before_any_terrain_is_requested(hochzeiger: Session) -> None:
    # Regression: the lasso's terrain was requested before its size was admitted, so a lasso reaching beyond the
    # window loaded terrain only to be refused; its size needs only its vertices and the rules. Connect plans such a
    # lasso by the lifts a user could place alone, so over one resort it has nothing to connect.
    b = hochzeiger.win().bounds()
    huge = [[b.west - 0.5, b.south - 0.5], [b.east + 0.5, b.south - 0.5], [b.east + 0.5, b.north + 0.5]]
    before = state(s=hochzeiger)
    out = call(session=hochzeiger, method="extend", args={"lasso": huge}, buf=None)
    assert out["refused"]["reason"].text == "lasso_too_large"
    out = call(session=hochzeiger, method="connect", args={"lasso": huge}, buf=None)
    assert out["refused"]["reason"].text == "nothing_to_connect"
    assert state(s=hochzeiger).value == before.value


@pytest.mark.parametrize(
    "key", ["grid_plan_m", "learn_gradient_m", "grid_route_m", "router_w_cross", "escalation_count", "route_edges_max"]
)
def test_a_rules_file_storing_a_value_its_definition_derives_is_a_contract_error(rules_text: str, key: str) -> None:
    # Regression: the planning grid and the gradient step were stored beside the values that define them (twice the
    # routing step, half the resample step), free to disagree; the routing step, the theory weights, the escalation
    # count and the route budget are derived at load alike.
    doc = json_obj(value=load_json(text=rules_text), where="rules.json")
    cal = json_obj(value=doc["calibration"], where="calibration")
    cal[key] = {"value": 1.0, "objective": "stored beside its definition", "fitted_on": "learning set"}
    with pytest.raises(ContractError):
        new_session(rules_json=json.dumps(doc), progress=no_progress)
    rules = new_session(rules_json=rules_text, progress=no_progress).rules.calibration
    assert rules.grid_plan_m == pytest.approx(2.0 * rules.grid_route_m)
    assert rules.learn_gradient_m == pytest.approx(rules.learn_resample_m / 2.0)


@pytest.mark.parametrize("measure", ["length", "inclination", "vertical"])
def test_a_lift_range_that_disagrees_with_its_commonness_table_is_a_contract_error(
    rules_text: str, measure: str
) -> None:
    """Regression: the typical and extreme lift ranges were learned and validated apart from the commonness tables."""
    doc = json_obj(value=load_json(text=rules_text), where="rules.json")
    lifts = json_obj(value=doc["lifts"], where="lifts")
    chair = json_obj(value=lifts[LiftType.CHAIRLIFT.value], where="chairlift")
    typical = json_arr(value=chair[measure], where=measure)
    chair[measure] = [typical[0], json_num(value=typical[1], where=measure) * 0.999]
    with pytest.raises(ContractError, match="commonness"):
        new_session(rules_json=json.dumps(doc), progress=no_progress)


def test_nodes_farther_apart_than_the_walk_distance_are_refused_as_one_place(hochzeiger: Session) -> None:
    # Regression: the merge span was a hand-set 500 m; two nodes farther apart than the longest real walk between two
    # places (the learned walk distance) are no single place, so such a merge is refused and changes nothing.
    s = hochzeiger
    walk = s.rules.hubs.walk_m
    ids = sorted(s.model.nodes)
    xy = s.der().graph.frame.xy_of(lonlat=np.asarray([s.model.nodes[n].lonlat for n in ids]))
    stations = {frozenset((x.bottom, x.top)) for x in s.model.lifts.values()}
    pair = next(
        [a, b]
        for i, a in enumerate(ids)
        for j, b in enumerate(ids[i + 1 :], start=i + 1)
        if walk < float(np.hypot(*(xy[i] - xy[j]))) < 2.0 * walk and frozenset((a, b)) not in stations
    )
    before = state(s=s)
    out = call(session=s, method="merge_nodes", args={"node_ids": pair}, buf=None)
    assert out["refused"]["reason"].text == "merge_span_too_large"
    assert out["refused"]["detail"]["limit"].num == round(walk)
    assert state(s=s).value == before.value


def expected_capacity(*, lift_type: LiftType, ride: float) -> float:
    """The capacity of a lift with none published or set, written out and rounded to the nearest 100 pph, halves up.

    A circulating lift takes the middle of its type's design range, an aerial tram one cabin per ride plus dwell.
    """
    span = capacity_range(lift_type=lift_type)
    if span is None:
        q = 3600.0 * CARRIER_PERSONS[lift_type] / (ride + TRAM_DWELL_S)
    elif isinstance(span, CapacityRange):
        q = (span.least + span.greatest) / 2.0
    else:
        assert_never(span)
    return max(100.0, 100.0 * math.floor(q / 100.0 + 0.5))


def assert_type_capacity(*, s: Session, lift: J) -> None:
    """A placed lift has no published capacity or carrier: its type's default capacity, carrier size and line speed."""
    t = LiftType(lift["type"].text)
    ride = s.der().lifts[lift["id"].text].geo.ride_time
    # The ride time is the inclined length at the type's design line speed, never a learned one.
    assert ride == pytest.approx(s.der().lifts[lift["id"].text].geo.inclined_length / LINE_SPEED_M_S[t])
    assert lift["stats"]["capacity"].num == expected_capacity(lift_type=t, ride=ride)
    assert lift["stats"]["persons"].num == CARRIER_PERSONS[t]
    assert lift["stats"]["line_speed"].num == LINE_SPEED_M_S[t]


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
    # The planner sends the ground under every cable vertex, so the profile never samples terrain itself.
    assert all(g.num <= c[2].num for g, c in zip(lift["ground"], lift["cable"], strict=True))
    assert lift["along"][0].num == 0
    assert abs(lift["along"][-1].num - lift["stats"]["length"].num) <= 1
    assert len(lift["pylon_along"]) == len(lift["pylons"])
    other = next(t for t in ("gondola", "chairlift") if t != lift_type)
    out2 = call(session=hochzeiger, method="change_lift_type", args={"lift_id": lid, "type": other}, buf=None)
    assert "state" in out2, out2.value
    again = next(x for x in out2["state"]["lifts"] if x["id"].text == lid)
    assert again["name"].text == lift["name"].text
    assert again["type"].text == other
    assert_type_capacity(s=hochzeiger, lift=again)


def test_refused_actions_leave_the_state_unchanged(hochzeiger: Session) -> None:
    before = state(s=hochzeiger)
    a, _ = two_points(s=hochzeiger, dy=0.0)
    near = [a[0], a[1] + 0.0003]
    out = call(session=hochzeiger, method="place_lift", args={"a": a, "b": near, "type": "gondola"}, buf=None)
    assert out["refused"]["reason"].text == "lift_too_short"
    out = call(session=hochzeiger, method="route_slope", args={"sketch": [a]}, buf=None)
    assert out["refused"]["reason"].text == "sketch_too_short"
    assert state(s=hochzeiger).value == before.value


def test_a_sketch_beyond_the_loaded_terrain_is_refused_and_the_session_is_unchanged(hochzeiger: Session) -> None:
    # Terrain outside every loaded rectangle is no ground: nothing is requested, the action is refused.
    before = state(s=hochzeiger)
    b = hochzeiger.win().bounds()
    far = [[b.east + 0.05, b.north - 0.01], [b.east + 0.06, b.north - 0.02]]
    out = call(session=hochzeiger, method="route_slope", args={"sketch": far}, buf=None)
    assert out["refused"]["reason"].text == "outside_terrain"
    assert state(s=hochzeiger).value == before.value


@pytest.mark.parametrize("n", [2, 4, 8])
def test_a_slope_with_two_four_and_eight_points_routes_with_one_class(hochzeiger: Session, n: int) -> None:
    # Regression: every sketch of the old test was refused, so it asserted nothing; a sketch along the longest real
    # run is always routed, and the slope carries the one class its terrain gives, within black's cap.
    lines = [src.line for x in hochzeiger.model.slopes.values() for src in x.sources]
    sketch: list[list[float]] = resample_n(xy=max(lines, key=len), n=n).tolist()
    out = call(session=hochzeiger, method="route_slope", args={"sketch": sketch}, buf=None)
    assert "state" in out, out.value
    sid = out["slope_id"].text
    (sl,) = [x for x in out["state"]["slopes"] if x["id"].text == sid]
    info = hochzeiger.der().slopes[sid]
    assert sl["class"].text == info.run_class.value
    assert info.run_class == classify(steep300=info.m.steep300, rules=hochzeiger.rules)
    assert info.m.steep300 <= hochzeiger.rules.runs[RunClass.BLACK].cap300


def test_the_route_job_finds_the_same_path_as_a_search_without_the_potential(
    hochzeiger: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The route search is A* with a potential of the least cost per metre times the distance to the end; a consistent
    # potential changes which states are searched, never the cheapest path, so every class's path along every real
    # run is the one the search without it finds, point for point.
    lines = sorted((src.line for x in hochzeiger.model.slopes.values() for src in x.sources), key=len)[-4:]

    def paths() -> list[J]:
        out: list[J] = []
        for line in lines:
            frame = frame_for(lonlat=line)
            sketch = frame.xy_of(lonlat=line).tolist()
            for cls in RUN_CLASS_ORDER:
                args = {"frame": [frame.lon0, frame.lat0], "sketch": sketch, "run_class": cls.value}
                out.append(call(session=hochzeiger, method="route_path", args=args, buf=None)["path"])
        return out

    with_potential = paths()
    monkeypatch.setattr(router, "potential_rate", lambda **_: 0.0)
    assert [p.value for p in paths()] == [p.value for p in with_potential]
    assert any(p.value is not None for p in with_potential)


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
    refused: dict[str, str] = {}
    for lift_id in sorted(fresh().model.lifts):
        s = fresh()
        before = state(s=s)
        top = s.model.lifts[lift_id].top
        to = [float(s.model.nodes[top].lonlat[0]) + 0.0006, float(s.model.nodes[top].lonlat[1])]
        out = call(session=s, method="move_node", args={"node_id": top, "to": to}, buf=None)
        if "state" in out:
            # The top lands where it is dropped or, within the merge distance of another node, merges onto it; beside a
            # slope's line it lands on the line, or on the slope's node within the merge distance along it from there.
            landed = s.model.nodes[s.model.lifts[lift_id].top].lonlat
            off = LocalFrame(lon0=to[0], lat0=to[1]).xy_of(lonlat=landed[None, :])[0]
            assert float(np.hypot(off[0], off[1])) <= 2 * s.rules.hubs.merge_m + 1e-6
            # Its built station stands at the node, or moved from it forward into its own line or aside, never back.
            frame = LocalFrame(lon0=landed[0], lat0=landed[1])
            built = frame.xy_of(lonlat=s.der().lifts[lift_id].geo.top[None, :2])[0]
            into = frame.xy_of(lonlat=s.model.nodes[s.model.lifts[lift_id].bottom].lonlat[None, :])[0]
            assert float(built @ into) / float(np.hypot(into[0], into[1])) >= -STATION_TOUCH_M
        elif "refused" in out:
            refused[lift_id] = out["refused"]["reason"].text
            assert state(s=s).value == before.value
        else:
            msg = f"unreachable: move_node answered {out.value}"
            raise ValueError(msg)
    # Under the learned router weights every slope at these tops descends to where the top lands; a top dropped onto
    # a shared crossing node of its own slope drops the stretch that would close a loop, and one that leaves a slope
    # steeper over 300 m than black's cap would build no piste of any class, which is refused and changes nothing.
    assert set(refused.values()) <= {"too_steep"}


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@cast(
    "Callable[[Callable[[Callable[[], Session], float, float, int], None]], Callable[[Callable[[], Session]], None]]",
    given(dx=st.floats(-0.003, 0.003), dy=st.floats(-0.003, 0.003), k=st.integers(0, 50)),
)
def test_fuzzed_valid_drags_never_crash(fresh: "Callable[[], Session]", dx: float, dy: float, k: int) -> None:
    """Each example drags on a fresh session: a refusal changes nothing, a move lands the node."""
    s = fresh()
    before = state(s=s)
    node_id = sorted(s.model.nodes)[k % len(s.model.nodes)]
    to = [float(s.model.nodes[node_id].lonlat[0]) + dx, float(s.model.nodes[node_id].lonlat[1]) + dy]
    out = call(session=s, method="move_node", args={"node_id": node_id, "to": to}, buf=None)
    assert out.keys() & {"state", "refused"}
    if "state" in out:
        # The node lands where it is dropped, merges onto a node within the merge distance, or lands on a slope's
        # line within it, or on that slope's node within the merge distance along the line from there.
        if node_id in s.model.nodes:
            frame = LocalFrame(lon0=to[0], lat0=to[1])
            off = frame.xy_of(lonlat=s.model.nodes[node_id].lonlat[None, :])[0]
            assert float(np.hypot(off[0], off[1])) <= 2 * s.rules.hubs.merge_m + 1e-6
        elif node_id not in s.model.nodes:
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
    elif "refused" in out:
        assert state(s=s).value == before.value
    else:
        msg = f"unreachable: move_node answered {out.value}"
        raise ValueError(msg)


def test_a_design_holding_a_lift_shorter_than_its_types_minimum_loads_without_it(
    hochzeiger: Session, rules_text: str
) -> None:
    """Owner rule (Courchevel, La Croisette): no lift shorter than its type's minimum exists in a design.

    The import skips one, placing and proposing refuse one, and a design saved before the rule loads without it.
    """
    lift = min(hochzeiger.model.lifts.values(), key=lambda x: x.id)
    doc = json.loads(call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text)
    win = load_window(name="hochzeiger")
    # The lift's top on a node of its own a few metres from its bottom, so it is far shorter than its type's minimum.
    lon, lat = hochzeiger.model.nodes[lift.bottom].lon + 0.0001, hochzeiger.model.nodes[lift.bottom].lat
    top = f"n{doc['counters']['node'] + 1}"
    z = float(elevation(window=win, lon=np.asarray([lon]), lat=np.asarray([lat])).item(0))
    doc["counters"]["node"] += 1
    doc["nodes"][top] = {"lon": lon, "lat": lat, "z": z}
    doc["lifts"][lift.id]["top"] = top
    fresh = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=win)
    out = call(
        session=fresh,
        method="load_project",
        args={"project_json": json.dumps(doc), "areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
    )
    assert "state" in out, out.value
    assert lift.id not in fresh.model.lifts
    assert all(
        long_enough(
            lift_type=x.lift_type,
            stations=np.vstack([fresh.model.nodes[x.bottom].lonlat, fresh.model.nodes[x.top].lonlat]),
        )
        for x in hochzeiger.model.lifts.values()
    )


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
        buf=win.buffer(),
    )
    after = out["state"]
    for key in ("nodes", "slopes", "lifts", "summary"):
        assert after[key].value == before[key].value, key


def test_a_design_summary_holds_the_resorts_and_every_stored_line_before_any_terrain_loads(
    hochzeiger: Session, rules_text: str
) -> None:
    a, b = two_points(s=hochzeiger, dy=0.012)
    call(session=hochzeiger, method="place_lift", args={"a": a, "b": b, "type": "chairlift"}, buf=None)
    real = next(x.id for x in hochzeiger.model.lifts.values() if x.sources)
    call(session=hochzeiger, method="delete_object", args={"object_id": real}, buf=None)
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    m = hochzeiger.model
    n_real = sum(len(o.sources) for o in m.slopes.values()) + sum(len(o.sources) for o in m.lifts.values())
    assert m.deleted, "the deleted real lift's imported line is part of the summary"
    assert any(not x.sources for x in m.lifts.values()), "the placed lift has no imported line"
    # The file stores every map by sorted id, the order the summary reads it in.
    slopes = [m.slopes[k] for k in sorted(m.slopes)]
    lifts = [m.lifts[k] for k in sorted(m.lifts)]
    expected = [
        *(np.asarray([[m.nodes[k].lon, m.nodes[k].lat]]) for k in sorted(m.nodes)),
        *(line for s in slopes for line in (s.coords[:, :2], s.sketch, *(src.line for src in s.sources))),
        *(line for x in lifts for line in (m.lonlats(ids=(x.bottom, x.top)), *(src.line for src in x.sources))),
        *(d.source.line for d in m.deleted),
    ]
    assert len(expected) == len(m.nodes) + 2 * len(m.slopes) + len(m.lifts) + n_real + len(m.deleted)
    out = call(
        session=new_session(rules_json=rules_text, progress=no_progress),
        method="design_summary",
        args={"project_json": text},
        buf=None,
    )
    assert out.value == {"resort_ids": list(m.resort_ids), "lines": [ll(a=line) for line in expected]}


@pytest.mark.parametrize(
    "broken",
    [
        "not json",
        "unknown key",
        "wrong format",
        "wrong version",
        "node without finite lon",
        "node without lat",
    ],
)
def test_a_design_summary_of_a_broken_file_is_a_contract_error(
    hochzeiger: Session, rules_text: str, broken: str
) -> None:
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    node = json_obj(value=json_obj(value=doc["nodes"], where="nodes")[next(iter(hochzeiger.model.nodes))], where="node")
    if broken == "not json":
        broken_text = text[:-1]
    elif broken == "unknown key":
        doc["colour"] = "red"
        broken_text = json.dumps(doc)
    elif broken == "wrong format":
        doc["format"] = "another"
        broken_text = json.dumps(doc)
    elif broken == "wrong version":
        doc["version"] = -1
        broken_text = json.dumps(doc)
    elif broken == "node without finite lon":
        node["lon"] = math.inf  # serialised as Infinity, which Python's parser reads
        broken_text = json.dumps(doc)
    elif broken == "node without lat":
        del node["lat"]
        broken_text = json.dumps(doc)
    else:
        msg = f"unreachable: unknown breakage {broken}"
        raise ValueError(msg)
    with pytest.raises(ContractError):
        call(
            session=new_session(rules_json=rules_text, progress=no_progress),
            method="design_summary",
            args={"project_json": broken_text},
            buf=None,
        )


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
            buf=win.buffer(),
        )


@pytest.mark.parametrize("version", ["previous", "current"])
def test_a_project_file_naming_a_class_easy_intermediate_or_advanced_is_a_contract_error(
    hochzeiger: Session, rules_text: str, version: str
) -> None:
    """Regression: the classes were stored as easy, intermediate and advanced; only blue, red and black exist.

    A file of the version before the rename fails on its version, one of the current version on the class name.
    """
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    assert doc["version"] == PROJECT_VERSION
    slopes = json_obj(value=doc["slopes"], where="project.slopes")
    json_obj(value=slopes[next(iter(slopes))], where="project.slopes[0]")["difficulty"] = "intermediate"
    if version == "previous":
        doc["version"] = PROJECT_VERSION - 1
        expected = "unknown format or version"
    elif version == "current":
        expected = "expected a run class or null"
    else:
        msg = f"unreachable: unknown version {version}"
        raise ValueError(msg)
    with pytest.raises(ContractError, match=expected):
        call(
            session=new_session(rules_json=rules_text, progress=no_progress),
            method="design_summary",
            args={"project_json": json.dumps(doc)},
            buf=None,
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
    assert out["routes"].keys() == {"blue", "red", "black"}
    for cls in sorted(out["routes"].keys()):
        for criterion in sorted(out["routes"][cls].keys()):
            route = out["routes"][cls][criterion]
            assert route["steps"][0]["kind"].text == "lift"
            assert route["steps"][0]["id"].text == lift["id"].text
            assert route["legs"][0].value == {"kind": "lift", "id": lift["id"].text}


def _leg_parts(*, leg: J) -> list[tuple[str, str]]:
    """The (kind, id) of every step a route leg stands for: a ride itself, a ski leg each of its parts."""
    if leg["kind"].text == "ski":
        return [(p["kind"].text, p["id"].text) for p in leg["parts"]]
    elif leg["kind"].text in {"lift", "lift_down"}:
        return [(leg["kind"].text, leg["id"].text)]
    else:
        msg = f"unreachable: route leg kind {leg['kind'].text}"
        raise ValueError(msg)


def test_a_route_reads_as_its_lift_rides_and_the_slopes_between_two_rides(hochzeiger: Session) -> None:
    """Each ride is a leg of its own; the slopes and walks between two rides are one leg, joined by kind and id."""
    lift = next(x for x in state(s=hochzeiger)["lifts"] if x["type"].text != "surface_lift")
    out = call(
        session=hochzeiger,
        method="route_plan",
        args={"start": lift["top"].text, "end": lift["bottom"].text},
        buf=None,
    )
    routes = [(c, out["routes"][by][c]) for by in sorted(out["routes"].keys()) for c in Criterion]
    planned = [(c, r) for c, r in routes if not r.is_null]
    assert planned, "a skier skis from a lift's top back to its bottom"
    for criterion, route in planned:
        steps = [(s["kind"].text, s["id"].text) for s in route["steps"]]
        joined = [step for step, _ in itertools.groupby(steps)]
        assert [p for leg in route["legs"] for p in _leg_parts(leg=leg)] == joined
        kinds = [leg["kind"].text for leg in route["legs"]]
        assert all(a != "ski" or b != "ski" for a, b in itertools.pairwise(kinds)), "two ski legs are one"
        assert criterion.value in {c.text for c in route["criteria"]}
    for by in sorted(out["routes"].keys()):
        both = [out["routes"][by][c] for c in Criterion]
        same = all(not r.is_null for r in both) and both[0]["coords"].value == both[1]["coords"].value
        # A route that wins both criteria names both, the fewest lifts first, which keys its colour.
        assert not same or all([c.text for c in r["criteria"]] == [c.value for c in Criterion] for r in both)


def test_merging_two_nodes_of_one_path_drops_the_stretch_between_them_and_undo_restores_it(hochzeiger: Session) -> None:
    """Owner rule: the stretch between two merged nodes of one path would close a loop, so it goes.

    The path keeps its parts before and after it at the merged node; farther apart than the walk distance the nodes
    span too far.
    """
    slope = max(hochzeiger.model.slopes.values(), key=lambda x: len(x.coords))
    # Three places two merge distances apart in the middle of the slope's longest stretch between its chain nodes, so
    # each insert makes its own node and the first and third lie within the walk distance.
    cum = cumulative_length(xy=frame_for(lonlat=slope.coords[:, :2]).xy_of(lonlat=slope.coords[:, :2]))
    at_node = cum[list(slope.breaks)]
    g = int(np.argmax(np.diff(at_node)))
    step = 2.0 * hochzeiger.rules.hubs.merge_m
    assert at_node[g + 1] - at_node[g] > 4.0 * step
    middle = 0.5 * (at_node[g] + at_node[g + 1])
    inserted = []
    for arc in (middle - step, middle, middle + step):
        at = slope.coords[int(np.argmin(np.abs(cum - arc)))]
        out = call(
            session=hochzeiger, method="insert_node", args={"object_id": slope.id, "at": at[:2].tolist()}, buf=None
        )
        assert "state" in out, out.value
        inserted.append(out["node_id"].text)
    chain = list(hochzeiger.model.slopes[slope.id].nodes)
    assert chain.index(inserted[2]) - chain.index(inserted[0]) >= 2  # another node of the path lies between them
    before = state(s=hochzeiger)
    out = call(session=hochzeiger, method="merge_nodes", args={"node_ids": [chain[0], chain[-1]]}, buf=None)
    assert out["refused"]["reason"].text == "merge_span_too_large"
    assert out["refused"]["detail"]["limit"].num == round(hochzeiger.rules.hubs.walk_m)
    assert state(s=hochzeiger).value == before.value
    out = call(session=hochzeiger, method="merge_nodes", args={"node_ids": [inserted[0], inserted[2]]}, buf=None)
    assert "state" in out, out.value
    kept, m = min(inserted[0], inserted[2]), hochzeiger.model
    assert not {max(inserted[0], inserted[2]), inserted[1]} & set(m.nodes)
    assert m.slopes[slope.id].nodes[-1] == kept
    # Its part after the stretch is a slope of its own, named anew, from the merged node.
    assert any(x.nodes[0] == kept for x in m.slopes.values())
    assert "state" in call(session=hochzeiger, method="undo", args={}, buf=None)
    # The undo restores the design; only the state's version counts on.
    assert _unversioned(st=state(s=hochzeiger)) == _unversioned(st=before)


def test_merging_two_stations_of_different_lifts_refuses_or_applies_never_crashes(hochzeiger: Session) -> None:
    """Regression: the first moved lift was rebuilt while the second still pointed at a deleted node."""
    lifts = sorted(hochzeiger.model.lifts.values(), key=lambda x: x.id)
    a, b = lifts[0].top, lifts[1].top
    before = state(s=hochzeiger)
    out = call(session=hochzeiger, method="merge_nodes", args={"node_ids": [a, b]}, buf=None)
    assert out["refused"]["reason"].text == "merge_span_too_large"
    assert state(s=hochzeiger).value == before.value


def test_merging_the_two_stations_of_one_lift_deletes_the_lift(hochzeiger: Session) -> None:
    """Owner rule: a lift whose two stations become one node can no longer exist, so the merge deletes it."""
    a, b = two_points(s=hochzeiger, dy=0.0016)
    placed = call(session=hochzeiger, method="place_lift", args={"a": a, "b": b, "type": "surface_lift"}, buf=None)
    assert "lift_id" in placed, placed.value
    lid = placed["lift_id"].text
    lift = hochzeiger.model.lifts[lid]
    out = call(session=hochzeiger, method="merge_nodes", args={"node_ids": [lift.bottom, lift.top]}, buf=None)
    assert "state" in out, out.value
    assert lid not in hochzeiger.model.lifts
    for _ in range(2):
        assert "state" in call(session=hochzeiger, method="undo", args={}, buf=None)


def test_deleting_nodes_takes_their_lifts_and_slope_segments_never_refuses_and_undo_restores_it(
    hochzeiger: Session,
) -> None:
    """Owner rule: a deleted node takes every lift with a station there, and a slope through it keeps its line.

    A delete is never refused, and a node inserted on a slope and deleted again leaves the slope exactly as it was.
    """
    m = hochzeiger.model
    lift = min(m.lifts.values(), key=lambda x: x.id)
    sl = max((x for x in m.slopes.values() if lift.top not in x.nodes), key=lambda x: (len(x.coords), x.id))
    before = state(s=hochzeiger)
    out = call(session=hochzeiger, method="delete_nodes", args={"node_ids": [lift.top]}, buf=None)
    assert "state" in out, out.value
    assert lift.id not in hochzeiger.model.lifts
    assert lift.top not in hochzeiger.model.nodes
    assert "state" in call(session=hochzeiger, method="undo", args={}, buf=None)
    # The undo restores the design; only the state's version counts on.
    assert _unversioned(st=state(s=hochzeiger)) == _unversioned(st=before)
    # A node added on a slope's line, at its vertex farthest along it from every chain node, so it is a node of its
    # own, and deleted again leaves the slope exactly as it was.
    cum = cumulative_length(xy=frame_for(lonlat=sl.coords[:, :2]).xy_of(lonlat=sl.coords[:, :2]))
    away = np.min(np.abs(cum[:, None] - cum[list(sl.breaks)][None, :]), axis=1)
    k = int(np.argmax(away))
    assert away[k] > 2.0 * hochzeiger.rules.hubs.merge_m
    at = sl.coords[k, :2].tolist()
    added = call(session=hochzeiger, method="insert_node", args={"object_id": sl.id, "at": at}, buf=None)
    assert "state" in added, added.value
    out = call(session=hochzeiger, method="delete_nodes", args={"node_ids": [added["node_id"].text]}, buf=None)
    assert "state" in out, out.value
    assert hochzeiger.model.slopes[sl.id].nodes == sl.nodes
    assert np.array_equal(hochzeiger.model.slopes[sl.id].coords, sl.coords)
    for _ in range(2):
        assert "state" in call(session=hochzeiger, method="undo", args={}, buf=None)


def test_an_empty_design_loads_without_terrain(rules_text: str) -> None:
    s = new_session(rules_json=rules_text, progress=no_progress)
    text = call(session=s, method="save", args={}, buf=None)["project_json"].text
    out = call(session=s, method="load_project", args={"project_json": text, "areas": [], "dem_meta": None}, buf=None)
    assert out["state"]["nodes"].value == []
    assert out["state"]["undo_depth"].num == 0


@pytest.mark.parametrize("kind", ["node", "slope", "lift"])
def test_an_empty_project_with_a_negative_counter_is_a_contract_error(rules_text: str, kind: str) -> None:
    """Regression: with no object to compare against, a negative counter loaded and the next id reused a number."""
    s = new_session(rules_json=rules_text, progress=no_progress)
    text = call(session=s, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    json_obj(value=doc["counters"], where="project.counters")[kind] = -1
    with pytest.raises(ContractError):
        call(
            session=s,
            method="load_project",
            args={"project_json": json.dumps(doc), "areas": [], "dem_meta": None},
            buf=None,
        )


def test_undoing_a_load_forgets_its_areas_so_they_load_again(rules_text: str) -> None:
    """Regression: the main thread kept an undone load's areas as loaded, so the resort could never load again."""
    win = load_window(name="pair")
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="biberwier")], win=win)
    first = state(s=s)
    out = call(
        session=s,
        method="load_areas",
        args={"areas": [load_area(name="lermoos")], "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
    )
    lermoos = json_str(value=load_area(name="lermoos")["id"], where="area_lermoos.id")
    assert {x.text for x in out["state"]["area_ids"]} == {x.text for x in first["area_ids"]} | {lermoos}
    undone = call(session=s, method="undo", args={}, buf=None)["state"]
    assert undone["area_ids"].value == first["area_ids"].value
    again = call(
        session=s,
        method="load_areas",
        args={"areas": [load_area(name="lermoos")], "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
    )
    assert len(again["state"]["lifts"]) == len(out["state"]["lifts"])


def test_a_chosen_area_whose_features_are_all_loaded_is_recorded_and_adds_no_object_twice(rules_text: str) -> None:
    """Regression: the main thread dropped a chosen resort whose features another loaded area held; it never loaded."""
    win = load_window(name="pair")
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="biberwier")], win=win)
    first = state(s=s)
    twin_id = spare_resort_ids()[0]  # another resort of the search index, as a search loads only those
    twin = {**load_area(name="biberwier"), "id": twin_id, "name": "Twin"}
    out = call(session=s, method="load_areas", args={"areas": [twin], "dem_meta": meta_of(win=win)}, buf=win.buffer())[
        "state"
    ]
    assert {x.text for x in out["area_ids"]} == {x.text for x in first["area_ids"]} | {twin_id}
    assert [x.text for x in out["resort_ids"]] == [*(x.text for x in first["resort_ids"]), twin_id]
    for key in ("nodes", "slopes", "lifts"):
        assert out[key].value == first[key].value, key


def test_growing_the_terrain_reports_the_derive_stages_the_edge_click_bar_lists_in_order(hochzeiger: Session) -> None:
    """Regression: the edge-click bar listed the download alone and sat full while set_dem derived the design again.

    set_dem reports exactly the derive stages the app's grow list names after the terrain, each up to complete.
    """
    loading = (Path(__file__).parents[1] / "docs" / "js" / "loading.mjs").read_text(encoding="utf-8")
    listed = re.search(r"^export const DERIVE_STAGES = \[(?P<names>[^\]]*)\];$", loading, flags=re.MULTILINE)
    assert listed is not None
    names = re.findall(r'"([a-z_]+)"', listed["names"])
    rec = Recorder(events=[])
    hochzeiger.progress = rec
    win = hochzeiger.win()
    assert "state" in call(session=hochzeiger, method="set_dem", args={"dem_meta": meta_of(win=win)}, buf=win.buffer())
    order = [stage.value for stage, _, _ in rec.events]
    assert list(dict.fromkeys(order)) == names
    assert order == sorted(order, key=names.index)  # each stage reports before the next begins
    assert all(any(e[0] == stage and e[1] == e[2] for e in rec.events) for stage, _, _ in rec.events)


def test_work_on_a_blank_map_is_refused_until_terrain_is_loaded_and_a_later_load_keeps_it(rules_text: str) -> None:
    """Regression: before any resort, a lift click crashed on the missing window, and a load then dropped the design."""
    win = load_window(name="hochzeiger")
    s = booted_session(rules_text=rules_text)
    b = load_window(name="hochzeiger").bounds()
    a = [b.west + 0.3 * (b.east - b.west), b.south + 0.3 * (b.north - b.south)]
    top = [a[0], a[1] + 0.012]
    asked = call(session=s, method="place_lift", args={"a": a, "b": top, "type": "chairlift"}, buf=None)
    assert asked["refused"]["reason"].text == "outside_terrain"
    assert "state" in call(session=s, method="set_dem", args={"dem_meta": meta_of(win=win)}, buf=win.buffer())
    placed = call(session=s, method="place_lift", args={"a": a, "b": top, "type": "chairlift"}, buf=None)
    lid = placed["lift_id"].text
    out = call(
        session=s,
        method="load_areas",
        args={"areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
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
    s = pair_session(rules_text=rules_text)
    lifts = state(s=s)["lifts"]
    for name in ("lermoos", "biberwier"):
        own = {x.source_id for x in validate(geojson=load_area(name=name)).lifts}
        assert all(x["reach"].value == "core" for x in lifts if x["source_id"].value in own), name


def _longest_part(*, slope: Slope) -> str:
    """The alpinfans id of a real slope's longest part by its imported line, the part a joined slope takes after."""
    return max(
        slope.sources,
        key=lambda src: float(cumulative_length(xy=frame_for(lonlat=src.line).xy_of(lonlat=src.line))[-1]),
    ).id


def test_real_objects_keep_their_published_difficulty_and_capacity(hochzeiger: Session) -> None:
    """Real slopes show their mapped difficulty and real lifts their published capacity, not re-derived values.

    Owner rule (nodes stand only where they matter): a slope the import joined at pass-through nodes takes the mapped
    difficulty of its chain's single longest piece, held on the joined line; a real slope that joins nothing keeps its
    own.
    """
    area = validate(geojson=load_area(name="hochzeiger"))
    mapped = {x.source_id: ALPINFANS_DIFFICULTY[run_grade(run=x)] for x in area.runs if x.diff in ALPINFANS_DIFFICULTY}
    published = {x.source_id: x.capacity for x in area.lifts if x.capacity > 0}
    st = state(s=hochzeiger)
    part = {k: _longest_part(slope=x) for k, x in hochzeiger.model.slopes.items() if x.sources}
    slopes = [x for x in st["slopes"] if x["id"].text in part and part[x["id"].text] in mapped]
    lifts = [x for x in st["lifts"] if x["source_id"].value in published]
    parts = sorted(len(hochzeiger.model.slopes[x["id"].text].sources) for x in slopes)
    assert lifts
    assert (parts[0], parts[-1]) == (1, 2)  # slopes that join nothing, and the one joined of two pieces
    assert all(x["class"].text == mapped[part[x["id"].text]].value for x in slopes)
    assert all(hochzeiger.model.slopes[x["id"].text].difficulty == mapped[part[x["id"].text]] for x in slopes)
    for x in lifts:
        held = held_published(lift_type=LiftType(x["type"].text), given=published[x["source_id"].text])
        assert x["stats"]["capacity"].num == held
    # A published capacity spaces a real circulating lift's carriers in the whole metres it gives.
    for x in (y for y in lifts if not y["stats"]["carrier_spacing"].is_null):
        _assert_carriers_deliver(s=hochzeiger, lift=x)


def test_every_lift_rides_at_its_types_design_line_speed_whatever_ride_time_it_publishes(hochzeiger: Session) -> None:
    """Regression: the line speed was learned from published ride times; it is each type's design line speed now.

    Every lift, a real one too, rides its inclined length at that speed.
    """
    assert any(x.duration > 0 for x in validate(geojson=load_area(name="hochzeiger")).lifts)
    for lid, info in sorted(hochzeiger.der().lifts.items()):
        speed = LINE_SPEED_M_S[hochzeiger.model.lifts[lid].lift_type]
        assert info.geo.ride_time == pytest.approx(info.geo.inclined_length / speed), lid


def test_a_default_capacity_is_its_types_middle_in_whole_hundreds_and_a_held_one_stays_as_given() -> None:
    """Owner rule: an unset gondola, chairlift or 3S lift carries 2500 p/h, a surface lift 1300, a held 2378 p/h stays.

    An aerial tram holds no capacity at all: its capacity always follows from its ride.
    """
    defaults = {t: lift_capacity(lift_type=t, capacity=None, ride=300.0) for t in LiftType}
    assert defaults[LiftType.GONDOLA] == defaults[LiftType.CHAIRLIFT] == defaults[LiftType.THREE_S]
    assert defaults[LiftType.GONDOLA] == pytest.approx(2500.0)
    assert defaults[LiftType.SURFACE_LIFT] == pytest.approx(1300.0)
    assert defaults[LiftType.AERIAL_TRAM] == expected_capacity(lift_type=LiftType.AERIAL_TRAM, ride=300.0)
    for t in (LiftType.SURFACE_LIFT, LiftType.CHAIRLIFT, LiftType.GONDOLA, LiftType.THREE_S):
        assert lift_capacity(lift_type=t, capacity=2378.0, ride=300.0) == pytest.approx(2378.0)
    with pytest.raises(ContractError, match="aerial tram"):
        lift_capacity(lift_type=LiftType.AERIAL_TRAM, capacity=2378.0, ride=300.0)


@pytest.mark.parametrize(
    ("lift_type", "given", "held"),
    [
        (LiftType.CHAIRLIFT, 4870.0, 4000.0),
        (LiftType.GONDOLA, 32200.0, 4000.0),
        (LiftType.SURFACE_LIFT, 450.0, 500.0),
        (LiftType.SURFACE_LIFT, 1249.0, 1200.0),
        (LiftType.CHAIRLIFT, 1250.0, 1300.0),
        (LiftType.GONDOLA, 2400.0, 2400.0),
        (LiftType.CHAIRLIFT, None, None),
    ],
)
def test_a_published_capacity_starts_rounded_to_the_nearest_hundred_and_held_to_its_types_range(
    *, lift_type: LiftType, given: float | None, held: float | None
) -> None:
    """Owner rule: a real lift's published capacity starts at the nearest 100 p/h, halves up, in its type's range."""
    assert held_published(lift_type=lift_type, given=given) == held


CIRCULATING_PERSONS: list[tuple[LiftType, int | None]] = [
    *((t, None) for t in LiftType if t not in SHUTTLES),
    *((t, n) for t in LiftType for n in CARRIER_SIZES[t]),
]


@pytest.mark.parametrize(("lift_type", "persons"), CIRCULATING_PERSONS)
def test_the_carrier_spacing_is_the_whole_metres_capacity_persons_and_line_speed_give(
    lift_type: LiftType, persons: int | None
) -> None:
    """Regression: 2 persons every 25 m at 3 m/s showed as 800 p/h; the spacing is round(3600 v n / Q), whole metres.

    Every capacity of the type's range in whole steps, every seat count of a chair and person count of a hanger; a
    drifted spacing crashes.
    """
    least, greatest = CAPACITY_RANGE_PPH[lift_type]
    n = carriers(lift_type=lift_type, persons=persons)
    v = LINE_SPEED_M_S[lift_type]
    for q in (float(x) for x in range(int(least), int(greatest) + 1, int(CAPACITY_STEP_PPH))):
        d = carrier_spacing(lift_type=lift_type, capacity=q, persons=persons)
        assert d == math.floor(3600.0 * v * n / q + 0.5), q
        assert carrier_headway(lift_type=lift_type, spacing=d) == pytest.approx(d / v)
        held_carriers(lift_type=lift_type, capacity=q, persons=n, spacing=d)
        with pytest.raises(ContractError, match="apart"):
            held_carriers(lift_type=lift_type, capacity=q, persons=n, spacing=3600.0 * v * n / q + 1.0)


def test_a_surface_lifts_two_persons_at_800_per_hour_and_3_m_s_run_27_m_apart() -> None:
    """Regression (owner): the details showed 2 persons 25 m apart at 800 p/h, which deliver 864 p/h at 3 m/s.

    A J-bar tows one person, so its hangers at the same capacity run half as far apart, rounded to whole metres.
    """
    assert carrier_spacing(lift_type=LiftType.SURFACE_LIFT, capacity=800.0, persons=None) == pytest.approx(27.0)
    assert carrier_spacing(lift_type=LiftType.SURFACE_LIFT, capacity=800.0, persons=2) == pytest.approx(27.0)
    assert carrier_spacing(lift_type=LiftType.SURFACE_LIFT, capacity=800.0, persons=1) == pytest.approx(14.0)
    assert carrier_spacing(lift_type=LiftType.AERIAL_TRAM, capacity=800.0, persons=None) is None


def test_an_edit_sets_name_difficulty_and_capacity_and_a_geometry_edit_frees_them(hochzeiger: Session) -> None:
    st = state(s=hochzeiger)
    slope = next(x for x in st["slopes"] if not x["source_id"].is_null)
    other = next(c for c in ("black", "blue") if c != slope["class"].text)
    out = call(
        session=hochzeiger,
        method="edit",
        args={
            "object_id": slope["id"].text,
            "name": "Testpiste",
            "difficulty": other,
            "capacity": None,
            "persons": None,
            "rides_down": None,
        },
        buf=None,
    )
    edited = next(x for x in out["state"]["slopes"] if x["id"].text == slope["id"].text)
    assert edited["name"].text == "Testpiste"
    assert edited["class"].text == other
    assert hochzeiger.model.slopes[slope["id"].text].difficulty == RunClass(other)
    lift = next(x for x in st["lifts"] if not x["source_id"].is_null)
    out = call(
        session=hochzeiger,
        method="edit",
        args={
            "object_id": lift["id"].text,
            "name": lift["name"].text,
            "difficulty": None,
            "capacity": 1300,
            "persons": None,
            "rides_down": None,
        },
        buf=None,
    )
    assert next(x for x in out["state"]["lifts"] if x["id"].text == lift["id"].text)["stats"]["capacity"].num == 1300
    # Moving a station rebuilds the lift, so it takes its type's default again, its persons held.
    held = hochzeiger.model.lifts[lift["id"].text].persons
    nodes = {n["id"].text: n for n in out["state"]["nodes"]}
    top = nodes[lift["top"].text]
    moved = call(
        session=hochzeiger,
        method="move_node",
        args={"node_id": lift["top"].text, "to": [top["lon"].num + 0.0002, top["lat"].num]},
        buf=None,
    )
    assert "state" in moved, moved.value
    x = hochzeiger.model.lifts[lift["id"].text]
    assert (x.capacity, x.persons) == (None, held)
    shown = next(y for y in moved["state"]["lifts"] if y["id"].text == lift["id"].text)
    ride = hochzeiger.der().lifts[lift["id"].text].geo.ride_time
    assert shown["stats"]["capacity"].num == expected_capacity(lift_type=x.lift_type, ride=ride)


def test_a_drag_back_onto_its_place_and_a_retype_to_the_same_type_keep_published_values(hochzeiger: Session) -> None:
    """Regression: every station drag or retype cleared the published capacity and persons, even a no-op one."""
    lid, x = next((k, v) for k, v in sorted(hochzeiger.model.lifts.items()) if v.capacity is not None)
    top = hochzeiger.model.nodes[x.top]
    out = call(session=hochzeiger, method="move_node", args={"node_id": x.top, "to": [top.lon, top.lat]}, buf=None)
    assert "state" in out
    assert (hochzeiger.model.lifts[lid].capacity, hochzeiger.model.lifts[lid].persons) == (x.capacity, x.persons)
    out = call(
        session=hochzeiger, method="change_lift_type", args={"lift_id": lid, "type": x.lift_type.value}, buf=None
    )
    assert "state" in out
    assert (hochzeiger.model.lifts[lid].capacity, hochzeiger.model.lifts[lid].persons) == (x.capacity, x.persons)


def _edit_down(*, s: Session, lid: str, name: str | None, rides_down: bool | None) -> J:
    """One edit of a lift's name and riding down, its capacity left as it is."""
    args: dict[str, Json] = {
        "object_id": lid,
        "name": name,
        "difficulty": None,
        "capacity": None,
        "persons": None,
        "rides_down": rides_down,
    }
    return call(session=s, method="edit", args=args, buf=None)


def _rides_down(*, s: Session, lid: str) -> int:
    """How many rides down of one lift the resort graph holds."""
    g = s.der().graph
    return sum(k == EdgeKind.LIFT_DOWN and e == lid for k, e in zip(g.edge_kind, g.edge_entity, strict=True))


def _first_of(*, s: Session, lift_type: LiftType) -> str:
    return next(k for k, x in sorted(s.model.lifts.items()) if x.lift_type == lift_type)


def _way_back(*, s: Session, lid: str) -> bool:
    """Whether a way leads from a lift's top back to its bottom without it, on its design with every lift up only.

    The way skis blue and red runs, walks and rides other lifts up, never a black run and never a lift down.
    """
    m = s.model
    up = replace(m, lifts=frozen_map(d={k: replace(x, rides_down=False) for k, x in m.lifts.items()}))
    g = build_graph(model=up, window=s.win(), rules=s.rules)
    classes = {k: v.run_class for k, v in s.der().slopes.items()}
    keep = np.asarray(
        [
            (k == EdgeKind.SLOPE and classes[e] != RunClass.BLACK)
            or k == EdgeKind.WALK
            or (k == EdgeKind.LIFT and e != lid)
            for k, e in zip(g.edge_kind, g.edge_entity, strict=True)
        ],
        dtype=np.bool_,
    )
    mat = csr_array((np.ones(int(keep.sum())), (g.edge_u[keep], g.edge_v[keep])), shape=(g.n_nodes, g.n_nodes))
    top, bottom = g.index(node_id=m.lifts[lid].top), g.index(node_id=m.lifts[lid].bottom)
    return bool(np.isfinite(dijkstra(mat, directed=True, indices=top)[bottom]))


def test_an_imported_lift_rides_down_exactly_where_no_blue_or_red_way_leads_from_its_top_back_to_its_bottom(
    hochzeiger: Session,
) -> None:
    """Owner rule: the import checks every lift with the route planner's graph, the lift itself left out.

    A lift with a way back over blue and red runs, walks and other lifts ridden up rides up only, so skiers take that
    way; one without, where only a black run or nothing leads back, rides down.
    """
    lifts = {x["id"].text: x for x in state(s=hochzeiger)["lifts"]}
    for lid in sorted(lifts):
        back = _way_back(s=hochzeiger, lid=lid)
        assert hochzeiger.model.lifts[lid].rides_down is (not back), lifts[lid]["name"].text
        assert lifts[lid]["rides_down"].value is (not back)
        assert _rides_down(s=hochzeiger, lid=lid) == int(not back)
        assert "can_ride_down" not in json_obj(value=lifts[lid].value, where="lift")


@pytest.mark.parametrize("lift_type", [LiftType.SURFACE_LIFT, LiftType.CHAIRLIFT, LiftType.GONDOLA])
def test_edit_sets_and_clears_the_riding_down_of_a_lift_of_any_type_and_only_a_retype_resets_it_to_up_only(
    hochzeiger: Session, lift_type: LiftType
) -> None:
    """Owner rule: ✏️ Edit can set any lift of any type to ride down or not, a surface lift too.

    A riding down set with Edit holds through a rename and a station drag, unlike a set capacity, until a type change,
    after which the lift rides up only.
    """
    lid = _first_of(s=hochzeiger, lift_type=lift_type)
    for down in (True, False, True):
        out = _edit_down(s=hochzeiger, lid=lid, name=None, rides_down=down)
        assert "state" in out, out.value
        assert next(x for x in out["state"]["lifts"] if x["id"].text == lid)["rides_down"].value is down
        assert (hochzeiger.model.lifts[lid].rides_down, _rides_down(s=hochzeiger, lid=lid)) == (down, int(down))
    assert "state" in _edit_down(s=hochzeiger, lid=lid, name="Talbahn", rides_down=None)
    top = hochzeiger.model.nodes[hochzeiger.model.lifts[lid].top]
    moved = call(
        session=hochzeiger,
        method="move_node",
        args={"node_id": hochzeiger.model.lifts[lid].top, "to": [top.lon + 0.0002, top.lat]},
        buf=None,
    )
    assert "state" in moved, moved.value
    assert (hochzeiger.model.lifts[lid].rides_down, _rides_down(s=hochzeiger, lid=lid)) == (True, 1)
    other = next(t for t in (LiftType.CHAIRLIFT, LiftType.GONDOLA) if t != lift_type)
    out = call(session=hochzeiger, method="change_lift_type", args={"lift_id": lid, "type": other.value}, buf=None)
    assert "state" in out, out.value
    assert (hochzeiger.model.lifts[lid].rides_down, _rides_down(s=hochzeiger, lid=lid)) == (False, 0)


def test_a_placed_lift_of_any_type_rides_up_only(hochzeiger: Session) -> None:
    """Owner rule: a lift the user places rides up only until ✏️ Edit sets it to ride down; no check runs for it."""
    m = hochzeiger.model
    beside = m.lifts[_first_of(s=hochzeiger, lift_type=LiftType.CHAIRLIFT)]
    ends = [[m.nodes[n].lon + 0.003, m.nodes[n].lat] for n in (beside.bottom, beside.top)]
    for lift_type in LiftType:
        out = call(
            session=hochzeiger,
            method="place_lift",
            args={"a": ends[0], "b": ends[1], "type": lift_type.value},
            buf=None,
        )
        assert "state" in out, out.value
        lid = out["lift_id"].text
        assert (hochzeiger.model.lifts[lid].rides_down, _rides_down(s=hochzeiger, lid=lid)) == (False, 0), lift_type
        assert "state" in call(session=hochzeiger, method="undo", args={}, buf=None)


def test_a_riding_down_is_saved_and_loaded_for_every_lift(hochzeiger: Session) -> None:
    """A surface lift set to ride down and a gondola set not to keep it through a save and a load."""
    tow = _first_of(s=hochzeiger, lift_type=LiftType.SURFACE_LIFT)
    gondola = _first_of(s=hochzeiger, lift_type=LiftType.GONDOLA)
    assert "state" in _edit_down(s=hochzeiger, lid=tow, name=None, rides_down=True)
    assert "state" in _edit_down(s=hochzeiger, lid=gondola, name=None, rides_down=False)
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    assert doc["version"] == PROJECT_VERSION
    lifts = json_obj(value=doc["lifts"], where="project.lifts")
    saved = {k: json_obj(value=v, where=k)["rides_down"] for k, v in lifts.items()}
    assert saved == {k: x.rides_down for k, x in hochzeiger.model.lifts.items()}
    assert (saved[tow], saved[gondola]) == (True, False)
    before = state(s=hochzeiger)["lifts"].value
    assert "state" in _reload(s=hochzeiger, doc=doc)
    assert (hochzeiger.model.lifts[tow].rides_down, _rides_down(s=hochzeiger, lid=tow)) == (True, 1)
    assert (hochzeiger.model.lifts[gondola].rides_down, _rides_down(s=hochzeiger, lid=gondola)) == (False, 0)
    assert state(s=hochzeiger)["lifts"].value == before


@pytest.mark.parametrize(("lift_type", "value"), [(LiftType.SURFACE_LIFT, None), (LiftType.CHAIRLIFT, "yes")])
def test_a_project_riding_down_that_is_no_boolean_is_a_contract_error(
    hochzeiger: Session, lift_type: LiftType, value: Json
) -> None:
    lid = _first_of(s=hochzeiger, lift_type=lift_type)
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    json_obj(value=json_obj(value=doc["lifts"], where="project.lifts")[lid], where=lid)["rides_down"] = value
    with pytest.raises(ContractError):
        _reload(s=hochzeiger, doc=doc)


def test_a_built_lift_and_its_candidate_check_measure_one_station_to_station_length(hochzeiger: Session) -> None:
    """Regression: the build measured in the bottom station's frame and candidate checks in the lasso frame."""
    frame = LocalFrame(lon0=10.7, lat0=47.0)  # a planning frame away from the stations
    for lid, x in sorted(hochzeiger.der().lifts.items()):
        a, b = x.geo.bottom[None, :2], x.geo.top[None, :2]
        pair = pair_distance(a=a, b=b).item(0)
        lines = measure_lines(window=hochzeiger.win(), frame=frame, bottom_ll=a, top_ll=b, rules=hochzeiger.rules)
        assert x.geo.length == pytest.approx(pair, rel=1e-12, abs=1e-9), lid
        assert lines.length.item(0) == pytest.approx(pair, rel=1e-12, abs=1e-9), lid


@pytest.mark.parametrize("capacity", [0, -100, 1234, 1234.5, 100_000])
def test_a_capacity_that_is_no_whole_number_within_its_types_range_is_refused_while_the_new_name_is_kept(
    hochzeiger: Session, capacity: float
) -> None:
    """Regression: a rename typed together with an invalid capacity was lost with the refused capacity."""
    lift = state(s=hochzeiger)["lifts"][0]
    lid = lift["id"].text
    held = hochzeiger.model.lifts[lid].capacity
    out = call(
        session=hochzeiger,
        method="edit",
        args={
            "object_id": lid,
            "name": "Renamed lift",
            "difficulty": None,
            "capacity": capacity,
            "persons": None,
            "rides_down": None,
        },
        buf=None,
    )
    assert out["refused"]["reason"].text == "invalid_capacity"
    assert out["refused"]["detail"]["greatest"].num == lift["capacity_range"]["greatest"].num
    assert next(x for x in out["state"]["lifts"] if x["id"].text == lid)["name"].text == "Renamed lift"
    assert hochzeiger.model.lifts[lid].name == "Renamed lift"
    assert hochzeiger.model.lifts[lid].capacity == held


def _set_capacity(*, s: Session, lid: str, capacity: float) -> J:
    """One edit of a lift's capacity alone."""
    args: dict[str, Json] = {
        "object_id": lid,
        "name": None,
        "difficulty": None,
        "capacity": capacity,
        "persons": None,
        "rides_down": None,
    }
    return call(session=s, method="edit", args=args, buf=None)


def _lift_of(*, out: J, lid: str) -> J:
    return next(x for x in out["state"]["lifts"] if x["id"].text == lid)


def _assert_carriers_deliver(*, s: Session, lift: J) -> None:
    """The carriers run the whole metres apart the capacity shown gives at the line speed: d = round(3600 v n / Q)."""
    stats = lift["stats"]
    v = LINE_SPEED_M_S[LiftType(lift["type"].text)]
    assert stats["line_speed"].num == v
    assert stats["carrier_spacing"].num == math.floor(3600.0 * v * stats["persons"].num / stats["capacity"].num + 0.5)
    assert s.der().lifts[lift["id"].text].carrier_spacing == stats["carrier_spacing"].num


@pytest.mark.parametrize("lift_type", [LiftType.SURFACE_LIFT, LiftType.CHAIRLIFT, LiftType.GONDOLA])
def test_a_capacity_set_within_its_types_range_is_the_capacity_its_carriers_deliver(
    hochzeiger: Session, lift_type: LiftType
) -> None:
    """Regression: the edit showed a set capacity the details did not; now the set capacity spaces the carriers.

    Every value from the type's least to its greatest capacity is set and shown, its carriers spaced in the whole metres
    it gives, and the simulator runs its carriers exactly that far apart; one above the greatest is refused unchanged.
    """
    lid = _first_of(s=hochzeiger, lift_type=lift_type)
    least, greatest = CAPACITY_RANGE_PPH[lift_type]
    for capacity in (least, 1500.0, greatest):
        lift = _lift_of(out=_set_capacity(s=hochzeiger, lid=lid, capacity=capacity), lid=lid)
        assert lift["capacity_range"].value == {"least": least, "greatest": greatest, "step": CAPACITY_STEP_PPH}
        assert lift["stats"]["capacity"].num == capacity
        _assert_carriers_deliver(s=hochzeiger, lift=lift)
    rope = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["ropes"][lid]
    spacing = hochzeiger.der().lifts[lid].carrier_spacing
    assert isinstance(spacing, float)
    # A carrier leaves the bottom station every headway, so at the line speed they run exactly the spacing apart.
    assert rope["headway"].num * LINE_SPEED_M_S[lift_type] == pytest.approx(spacing)
    before = state(s=hochzeiger)
    assert rope["persons"].num == next(x for x in before["lifts"] if x["id"].text == lid)["stats"]["persons"].num
    for capacity in (least - CAPACITY_STEP_PPH, least + CAPACITY_STEP_PPH / 2, greatest + CAPACITY_STEP_PPH):
        out = _set_capacity(s=hochzeiger, lid=lid, capacity=capacity)
        assert out["refused"]["reason"].text == RefusalReason.INVALID_CAPACITY.value
        detail = out["refused"]["detail"]
        assert (detail["least"].num, detail["greatest"].num, detail["step"].num) == (least, greatest, 100)
        assert state(s=hochzeiger).value == before.value


def test_a_3s_lift_carries_thirty_at_eight_metres_a_second_its_capacity_set_in_the_gondolas_range(
    hochzeiger: Session,
) -> None:
    """Owner rule: a 3S lift's cabin carries 30 at 8 m/s, its capacity set like a gondola's and its spacing following.

    It stands on the tram's pylon rules under its own cabins' clearance, its stations' hood is a gondola's scaled up,
    and its line is judged by the lift rules learned from the real 3S lifts, never the gondola's.
    """
    lid = _first_of(s=hochzeiger, lift_type=LiftType.CHAIRLIFT)
    out = call(session=hochzeiger, method="change_lift_type", args={"lift_id": lid, "type": "three_s"}, buf=None)
    lift = _lift_of(out=out, lid=lid)
    assert (lift["stats"]["persons"].num, lift["stats"]["line_speed"].num) == (30, 8.0)
    assert lift["person_sizes"].value == []
    assert_type_capacity(s=hochzeiger, lift=lift)
    least, greatest = CAPACITY_RANGE_PPH[LiftType.GONDOLA]
    assert CAPACITY_RANGE_PPH[LiftType.THREE_S] == (least, greatest)
    for capacity in (least, greatest):
        _assert_carriers_deliver(
            s=hochzeiger, lift=_lift_of(out=_set_capacity(s=hochzeiger, lid=lid, capacity=capacity), lid=lid)
        )
    tram, three_s = LIFT_PARAMS[LiftType.AERIAL_TRAM], LIFT_PARAMS[LiftType.THREE_S]
    assert (three_s.pylon_height, three_s.span_min, three_s.span_max) == (
        tram.pylon_height,
        tram.span_min,
        tram.span_max,
    )
    assert three_s.clearance - CARRIER_HANG_M[LiftType.THREE_S] == tram.clearance - CARRIER_HANG_M[LiftType.AERIAL_TRAM]
    assert hochzeiger.rules.lifts[LiftType.THREE_S] != hochzeiger.rules.lifts[LiftType.GONDOLA]
    assert hochzeiger.rules.lifts[LiftType.THREE_S].n >= 1
    rope = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["ropes"][lid]
    hood = HOOD_PLAN[LiftType.THREE_S]
    assert rope["hood"].value == {"back": hood.back, "front": hood.front, "half": hood.half, "top": hood.top}
    plan = STATION_PLAN[LiftType.THREE_S]
    assert plan.half > hood.half
    assert plan.back > hood.back
    assert plan.front == hood.front


def test_an_aerial_tram_carries_its_cabins_by_its_length_and_has_no_capacity_to_set(hochzeiger: Session) -> None:
    """An aerial tram's 100-person cabins leave once per ride plus dwell; an edit that sets its capacity is refused."""
    lid = _first_of(s=hochzeiger, lift_type=LiftType.CHAIRLIFT)
    out = call(session=hochzeiger, method="change_lift_type", args={"lift_id": lid, "type": "aerial_tram"}, buf=None)
    tram = _lift_of(out=out, lid=lid)
    assert call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["ropes"][lid]["hood"].is_null
    assert tram["capacity_range"].is_null
    assert tram["stats"]["carrier_spacing"].is_null
    assert tram["stats"]["persons"].num == CARRIER_PERSONS[LiftType.AERIAL_TRAM]
    assert_type_capacity(s=hochzeiger, lift=tram)
    before = state(s=hochzeiger).value
    out = _set_capacity(s=hochzeiger, lid=lid, capacity=tram["stats"]["capacity"].num)
    assert out["refused"]["reason"].text == RefusalReason.TRAM_CAPACITY.value
    assert "state" not in out
    assert state(s=hochzeiger).value == before
    assert hochzeiger.model.lifts[lid].capacity is None


def test_a_set_capacity_and_its_carrier_spacing_are_saved_and_loaded(hochzeiger: Session) -> None:
    """A gondola's set capacity comes back from a save and a load with the same carriers."""
    lid = _first_of(s=hochzeiger, lift_type=LiftType.GONDOLA)
    greatest = CAPACITY_RANGE_PPH[LiftType.GONDOLA][1]
    set_lift = _lift_of(out=_set_capacity(s=hochzeiger, lid=lid, capacity=greatest), lid=lid)
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    saved = json_obj(value=json_obj(value=doc["lifts"], where="project.lifts")[lid], where=lid)
    assert saved["capacity"] == greatest
    loaded = _lift_of(out=_reload(s=hochzeiger, doc=doc), lid=lid)
    assert loaded["stats"].value == set_lift["stats"].value


def test_discarding_a_proposal_drops_it_and_the_proposals_built_on_it(rules_text: str) -> None:
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))

    def prop(*, pid: str, on: tuple[str, ...]) -> Proposal:
        return Proposal(id=pid, depends_on=on, nodes={}, runs=(), lifts=(), score=0.0)

    s.proposals = [prop(pid="p1", on=()), prop(pid="p2", on=("p1",)), prop(pid="p3", on=())]
    # The state names, for each proposal, every one its accept takes with it, also through others.
    p4 = prop(pid="p4", on=("p2",))
    s.proposals = [*s.proposals, p4]
    assert [p["depends_on"].value for p in state(s=s)["proposals"]] == [[], ["p1"], [], ["p1", "p2"]]
    call(session=s, method="discard_proposals", args={"proposal_ids": ["p1"]}, buf=None)
    assert [p.id for p in s.proposals] == ["p3"]
    # Accepts and discards queue as fast as they are clicked: one whose proposal is no longer open is refused.
    version = s.version
    for method in ("discard_proposals", "accept"):
        out = call(session=s, method=method, args={"proposal_ids": ["p2"]}, buf=None)
        assert out["refused"]["reason"].text == RefusalReason.PROPOSAL_CLOSED.value
    assert [p.id for p in s.proposals] == ["p3"]
    assert s.version == version


def test_a_route_job_of_an_unknown_class_is_a_contract_error(hochzeiger: Session) -> None:
    with pytest.raises(ContractError):
        call(
            session=hochzeiger,
            method="route_path",
            args={"frame": [10.8, 47.1], "sketch": [[0.0, 0.0], [0.0, -500.0]], "run_class": "freeride"},
            buf=None,
        )


def test_a_route_batch_answered_with_the_wrong_number_of_paths_is_a_contract_error(rules_text: str) -> None:
    """The worker answers every batch with one result per job, in job order; anything else is a broken message."""
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    b = s.win().bounds()
    # A lasso with room for lifts at the learned density beside the resort's own, so the extension routes.
    w, e = b.west + 0.1 * (b.east - b.west), b.west + 0.9 * (b.east - b.west)
    so, n = b.south + 0.1 * (b.north - b.south), b.south + 0.9 * (b.north - b.south)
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
    assert "state" in out, out.value
    # The two nodes became one: the slope now ends at the station and its old end is gone; another slope at the end
    # that could not follow keeps its line on a node of its own there.
    assert hochzeiger.model.slopes[slope.id].nodes[-1] == station
    assert end not in hochzeiger.model.nodes
    # Every other new node is a crossing of a re-routed slope with another, a chain node both share (owner rule).
    after = hochzeiger.model
    added = set(after.nodes) - set(m.nodes)
    shared = {n for n in added if sum(n in x.nodes for x in after.slopes.values()) >= 2}
    assert len(added - shared) <= 1 + len(out["detached"])  # the detached slope's own end, and its old end's place


def test_a_lift_on_one_station_and_a_cut_of_unjoined_nodes_are_refused(hochzeiger: Session) -> None:
    lift = min(hochzeiger.model.lifts.values(), key=lambda x: x.id)
    top = [float(x) for x in hochzeiger.model.nodes[lift.top].lonlat]
    before = state(s=hochzeiger)
    asks = (
        ("place_lift", {"a": top, "b": top, "type": "gondola"}, "same_station"),
        ("cut_connection", {"a": lift.bottom, "b": lift.top}, "not_adjacent"),
    )
    for method, args, reason in asks:
        out = call(session=hochzeiger, method=method, args=args, buf=None)
        assert out["refused"]["reason"].text == reason
        assert state(s=hochzeiger).value == before.value


def test_an_edit_queued_behind_the_one_that_took_its_node_or_object_away_is_refused_and_changes_nothing(
    hochzeiger: Session,
) -> None:
    """Regression (owner): edits queue as fast as they are clicked, so one may name what an edit before it removed.

    Such an edit is refused as gone, never a crash or a silent change, while an id the design never handed out stays a
    broken contract. Every slope of the state names its chain nodes at their vertices, from which a node move's
    stand-in draws its line before the planner has moved it.
    """
    s = hochzeiger
    nodes = {n["id"].text: n for n in state(s=s)["nodes"].items}
    for slope in state(s=s)["slopes"].items:
        for node, at in (row.items for row in slope["chain"].items):
            lon, lat = slope["coords"].items[int(at.num)].items[:2]
            assert [lon.num, lat.num] == [nodes[node.text]["lon"].num, nodes[node.text]["lat"].num]
    a, b = two_points(s=s, dy=0.012)
    lid = call(session=s, method="place_lift", args={"a": a, "b": b, "type": "chairlift"}, buf=None)["lift_id"].text
    bottom, top = s.model.lifts[lid].bottom, s.model.lifts[lid].top
    sid = call(session=s, method="route_slope", args={"sketch": [b, a]}, buf=None)["slope_id"].text
    for gone in (lid, sid):
        call(session=s, method="delete_object", args={"object_id": gone}, buf=None)
    assert not {bottom, top} & set(s.model.nodes)
    before = state(s=s)
    props = {"name": "Gone", "difficulty": None, "capacity": None, "persons": None, "rides_down": None}
    asks = (
        ("change_lift_type", {"lift_id": lid, "type": "gondola"}),
        ("edit", {"object_id": lid, **props}),
        ("delete_object", {"object_id": sid}),
        ("insert_node", {"object_id": sid, "at": a}),
        ("move_node", {"node_id": top, "to": b}),
        ("merge_nodes", {"node_ids": [bottom, top]}),
        ("delete_nodes", {"node_ids": [top]}),
        ("cut_connection", {"a": bottom, "b": top}),
    )
    for method, args in asks:
        out = call(session=s, method=method, args=args, buf=None)
        assert out["refused"]["reason"].text == RefusalReason.GONE.value, method
        assert state(s=s).value == before.value
    with pytest.raises(ContractError, match="never handed out"):
        call(session=s, method="delete_object", args={"object_id": f"l{s.model.counters['lift'] + 1}"}, buf=None)


def test_an_undo_never_hands_out_an_id_again_so_an_edit_queued_behind_it_is_refused_as_gone(
    hochzeiger: Session,
) -> None:
    """Regression: an undo restored the older id counters, so an edit queued behind it naming the undone lift crashed.

    The next placement then reused the id, and a stale queued edit hit the new lift; no undo lowers the counters.
    """
    s = hochzeiger
    a, b = two_points(s=s, dy=0.012)
    lid = call(session=s, method="place_lift", args={"a": a, "b": b, "type": "chairlift"}, buf=None)["lift_id"].text
    call(session=s, method="undo", args={}, buf=None)
    assert lid not in s.model.lifts
    before = state(s=s).value
    out = call(session=s, method="change_lift_type", args={"lift_id": lid, "type": "gondola"}, buf=None)
    assert out["refused"]["reason"].text == RefusalReason.GONE.value
    assert state(s=s).value == before
    again = call(session=s, method="place_lift", args={"a": a, "b": b, "type": "chairlift"}, buf=None)["lift_id"].text
    assert again != lid


def own_slope(*, s: Session) -> tuple[str, str]:
    """A slope routed over open terrain and its bottom node, with no other node or line within two merge distances."""
    a, b = two_points(s=s, dy=0.01)
    slope_id = call(session=s, method="route_slope", args={"sketch": [a, b]}, buf=None)["slope_id"].text
    end = s.model.slopes[slope_id].nodes[-1]
    others = [n.lonlat for k, n in sorted(s.model.nodes.items()) if k != end]
    lines = [o.coords[:, :2] for o in s.model.slopes.values() if o.id != slope_id]
    near = np.vstack([np.asarray(others), *lines])
    here = s.model.nodes[end].lonlat[None, :]
    assert float(np.min(pair_distance(a=np.repeat(here, len(near), axis=0), b=near))) > 2 * s.rules.hubs.merge_m
    return slope_id, end


def beside_line(*, s: Session, slope_id: str, along: float, off: float) -> list[float]:
    """The point `along` metres up the slope's line from its bottom end, `off` metres to the side of it."""
    slope = s.model.slopes[slope_id]
    end = s.model.nodes[slope.nodes[-1]]
    frame = LocalFrame(lon0=end.lon, lat0=end.lat)
    xy = frame.xy_of(lonlat=slope.coords[::-1, :2])
    cum = cumulative_length(xy=xy)
    k = int(np.searchsorted(cum, along))
    d = (xy[k] - xy[k - 1]) / float(np.hypot(*(xy[k] - xy[k - 1])))
    p = xy[k - 1] + (along - cum[k - 1]) * d + off * np.array([-d[1], d[0]])
    lon, lat = frame.to_lonlat(x=p[:1], y=p[1:])
    return [float(lon[0]), float(lat[0])]


@pytest.mark.parametrize("case", ["near", "far"])
def test_a_station_beside_a_slope_near_its_end_node_lands_on_that_node(hochzeiger: Session, case: str) -> None:
    """Regression: a click beside a slope within the merge distance along its line of a chain node was refused.

    By the merge rule a node that close to another is that node, so the station lands on it and the lift is built: a
    click 25 m up the line from the end node and 5 m beside it, and one beyond the merge distance of the node in a
    straight line whose landing vertex still lies within it along the line.
    """
    s = hochzeiger
    merge = s.rules.hubs.merge_m
    slope_id, end = own_slope(s=s)
    if case == "far":  # on the outer side of the line's bend, the side farther from the node
        sides = [beside_line(s=s, slope_id=slope_id, along=0.9 * merge, off=o * merge) for o in (0.7, -0.7)]
        straight = pair_distance(a=np.asarray(sides), b=np.repeat(s.model.nodes[end].lonlat[None, :], 2, axis=0))
        click = sides[int(np.argmax(straight))]
        assert float(np.max(straight)) > merge  # no node is within the merge distance of the click itself
    elif case == "near":
        click = beside_line(s=s, slope_id=slope_id, along=25.0, off=5.0)
    else:
        msg = f"unreachable: case {case}"
        raise ValueError(msg)
    top = s.model.nodes[s.model.slopes[slope_id].nodes[0]]
    out = call(
        session=s, method="place_lift", args={"a": click, "b": [top.lon, top.lat], "type": "chairlift"}, buf=None
    )
    assert "state" in out, out.value
    assert s.model.lifts[out["lift_id"].text].bottom == end
    assert s.model.slopes[slope_id].nodes[-1] == end  # the slope gained no node


def test_an_insert_within_the_merge_distance_of_a_chain_node_is_that_node(hochzeiger: Session) -> None:
    """Regression: an insert beside a chain node was refused; it is that node, and the design and undo stay."""
    s = hochzeiger
    slope_id, end = own_slope(s=s)
    before = state(s=s)
    out = call(
        session=s,
        method="insert_node",
        args={"object_id": slope_id, "at": beside_line(s=s, slope_id=slope_id, along=25.0, off=5.0)},
        buf=None,
    )
    assert out["node_id"].text == end
    assert state(s=s).value == before.value


def test_a_non_finite_number_in_a_request_is_a_contract_error(hochzeiger: Session) -> None:
    """Regression: NaN and Infinity parse as JSON numbers in Python, so the boundary must reject them itself."""
    a, b = two_points(s=hochzeiger, dy=0.01)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ContractError):
            call(session=hochzeiger, method="place_lift", args={"a": [bad, a[1]], "b": b, "type": "gondola"}, buf=None)


def test_a_slope_is_never_wider_than_its_terrain_allows_nor_narrower_than_its_class(hochzeiger: Session) -> None:
    """Regression: neither traffic nor a class width ever widens a slope beyond its class's cut limit.

    Regression: the shown width fell below the class's narrowest piste, which the earthwork was costed at; the width
    shown is the width built, the terrain's within the class band.
    """
    d = hochzeiger.der()
    short = 0
    for info in d.slopes.values():
        band = WIDTH_BAND[info.run_class]
        limit = terrain_width(cross_slope=info.m.cross, band=band, c_ok=hochzeiger.rules.runs[info.run_class].cross_ok)
        assert np.all(info.width <= np.maximum(limit, band.w_min))
        assert np.all(info.width >= band.w_min)
        short += int(np.any(limit < band.w_max))
    assert short > 0  # the fixture has terrain narrower than a class maximum, where the terrain sets the width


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
            args={
                "object_id": oid,
                "name": "Umbenannt",
                "difficulty": None,
                "capacity": None,
                "persons": None,
                "rides_down": None,
            },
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
            elif other == kind:
                pass  # the other case leaves everything as it is
            else:
                msg = "unreachable: the condition holds or not"
                raise ValueError(msg)
        assert [x.value for x in after[kind] if x["id"].text != oid] == [
            x.value for x in before[kind] if x["id"].text != oid
        ]


def _dragged(*, s: Session, node_id: str, east_m: float, north_m: float) -> J:
    """The answer to a drag of a node by metres east and north."""
    at = s.model.nodes[node_id].lonlat
    to = LocalFrame(lon0=float(at[0]), lat0=float(at[1])).lonlat_of(xy=np.asarray([[east_m, north_m]]))[0]
    return call(session=s, method="move_node", args={"node_id": node_id, "to": [float(to[0]), float(to[1])]}, buf=None)


def _slight_drag_keeps(*, s: Session, sid: str) -> bool:
    """Whether a 5 m drag of the slope's top is applied, asserting what either answer must hold.

    Applied, it keeps the mapped class on a line within the class's cap or no steeper than its old line; refused, it
    is refused only as too steep and changes nothing.
    """
    run_class = s.model.slopes[sid].difficulty
    assert isinstance(run_class, RunClass)
    was, before = s.der().slopes[sid].m.steep300, state(s=s)
    out = _dragged(s=s, node_id=s.model.slopes[sid].nodes[0], east_m=5.0, north_m=0.0)
    if "state" in out:
        assert s.model.slopes[sid].difficulty == run_class
        assert s.der().slopes[sid].run_class == run_class
        now = s.der().slopes[sid].m.steep300
        assert now <= s.rules.runs[run_class].cap300 or not edits.steeper(now=now, was=was, rules=s.rules)
        return True
    elif "refused" in out:
        # A slope at the node or linked to it whose re-routed line stays beyond black's cap is no piste.
        assert out["refused"]["reason"].text == "too_steep", out.value
        assert state(s=s).value == before.value
        return False
    else:
        msg = f"unreachable: move_node answered {out.value}"
        raise ValueError(msg)


def test_a_slight_drag_keeps_blue_on_a_real_run_steeper_than_blues_cap(fresh: "Callable[[], Session]") -> None:
    """Regression: a 5 m drag dropped the mapped grade, so a blue run whose real line exceeds blue's cap turned red."""
    probe = fresh()
    cap = probe.rules.runs[RunClass.BLUE].cap300
    steep_blue = [
        k
        for k, x in sorted(probe.model.slopes.items())
        if x.sources and x.difficulty == RunClass.BLUE and probe.der().slopes[k].m.steep300 > cap
    ]
    assert steep_blue
    applied = [_slight_drag_keeps(s=fresh(), sid=sid) for sid in steep_blue]
    assert any(applied)


def test_a_slight_drag_keeps_red_on_a_real_red_run(fresh: "Callable[[], Session]") -> None:
    """Regression: the re-route of a slight drag took the class whose line followed the old one most closely."""
    s = fresh()
    red = [k for k, x in sorted(s.model.slopes.items()) if x.sources and x.difficulty == RunClass.RED]
    assert red
    applied = [_slight_drag_keeps(s=fresh(), sid=sid) for sid in red]
    assert any(applied)


def test_a_drag_re_routes_a_slope_as_its_own_class_and_never_steeper_than_it(fresh: "Callable[[], Session]") -> None:
    """Regression: a 10 m drag of a black run on gentle terrain re-routed it beyond black's cap.

    The steeper line followed the old one more closely; the re-route now keeps its class and that class's cap.
    """
    s = fresh()
    black = RunClass.BLACK
    sid = next(
        k
        for k, x in sorted(s.model.slopes.items())
        if x.sources and x.difficulty == black and s.der().slopes[k].m.steep300 < s.rules.classify300[0]
    )
    out = _dragged(s=s, node_id=s.model.slopes[sid].nodes[-1], east_m=0.0, north_m=-10.0)
    assert "state" in out, out.value
    assert s.model.slopes[sid].difficulty == black
    assert s.der().slopes[sid].run_class == black
    assert s.der().slopes[sid].m.steep300 <= s.rules.runs[black].cap300


def test_no_edit_builds_a_slope_steeper_than_the_black_cap(fresh: "Callable[[], Session]") -> None:
    """Owner rule: a slope steeper over 300 m than black's cap is no piste of any class, so no edit ever builds one.

    A real run already beyond the cap stays a run while an edit makes it no steeper than it was.
    """
    probe = fresh()
    cap = probe.rules.runs[RunClass.BLACK].cap300
    steep = sorted(probe.der().slopes, key=lambda k: -probe.der().slopes[k].m.steep300)[:4]
    assert probe.der().slopes[steep[0]].m.steep300 > cap  # the fixture holds a real slope beyond the cap
    built = 0
    for sid in steep:
        for end in (0, -1):
            s = fresh()
            node = s.model.slopes[sid].nodes[end]
            to = [float(s.model.nodes[node].lonlat[0]) + 0.0004, float(s.model.nodes[node].lonlat[1]) + 0.0002]
            before, was_steep = state(s=s), {k: v.m.steep300 for k, v in s.der().slopes.items()}
            out = call(session=s, method="move_node", args={"node_id": node, "to": to}, buf=None)
            if "state" in out:
                built += 1
                # A slope beyond the cap after the drag was that steep before, or detached and kept its own line.
                kept_line = {x.text for x in out["detached"]}
                now = {k: v.m.steep300 for k, v in s.der().slopes.items()}
                assert all(
                    k in kept_line
                    or (k in was_steep and not edits.steeper(now=now[k], was=was_steep[k], rules=s.rules))
                    for k in now
                    if now[k] > cap
                )
            elif "refused" in out:
                # Refused as too steep, or as a drop whose every slope kept its line: the design stays as it was.
                assert out["refused"]["reason"].text in {"too_steep", "drop_not_followed"}, (sid, end, out.value)
                assert state(s=s).value == before.value
            else:
                msg = f"unreachable: move_node answered {out.value}"
                raise ValueError(msg)
    assert built


def test_a_sketch_only_a_line_steeper_than_black_can_follow_is_refused_and_changes_nothing(rules_text: str) -> None:
    """Owner rule: there is no class above black, so a sketch only a line beyond black's cap can follow is refused.

    The step is twice black's cap over one 300 m window and one cell wide, so no line down it keeps within any cap.
    """
    s = booted_session(rules_text=rules_text)
    cap = s.rules.runs[RunClass.BLACK].cap300
    step = 2.0 * cap * STEEP_LONG_M / PERCENT  # twice black's cap over one 300 m window, a single cell high

    def stepped(x: F64, y: F64) -> F64:
        return np.asarray(1000.0 + 0.05 * y + step * (y > 0.0) + 0.0 * x)

    win = terrain(height=stepped)
    assert "state" in call(session=s, method="set_dem", args={"dem_meta": meta_of(win=win)}, buf=win.buffer())
    sketch = FRAME.lonlat_of(xy=np.asarray([[0.0, 600.0], [0.0, 0.0], [0.0, -600.0]])).tolist()
    before = state(s=s)
    out = call(session=s, method="route_slope", args={"sketch": sketch}, buf=None)
    assert out["refused"]["reason"].text == "no_feasible_class", out.value
    assert state(s=s).value == before.value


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
        buf=win.buffer(),
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [("capacity", 0.0), ("capacity", -5.0), ("persons", 0.0), ("persons", 5.0), ("persons", 3), ("persons", 0)],
)
def test_a_project_capacity_that_is_not_positive_or_persons_of_no_carrier_size_are_a_contract_error(
    hochzeiger: Session, key: str, value: float
) -> None:
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    lifts = json_obj(value=doc["lifts"], where="project.lifts")
    json_obj(value=lifts[next(iter(lifts))], where="project.lifts[0]")[key] = value
    with pytest.raises(ContractError):
        _reload(s=hochzeiger, doc=doc)


# A real lift's published capacity no other number of the state or the project file holds, for the tram regression.
TRAM_PUBLISHED_PPH = 4321.0


def _real_tram_session(*, rules_text: str) -> tuple[Session, str]:
    """Hochzeiger with one real lift published as an aerial tram of TRAM_PUBLISHED_PPH, and that lift's source id."""
    area = load_area(name="hochzeiger")
    features = cast("list[dict[str, dict[str, object]]]", area["features"])
    lifts = [f for f in features if f["properties"]["kind"] == "lift" and f["properties"]["type"] == "chair_lift"]
    sid = str(lifts[0]["properties"]["id"])
    tram = {**lifts[0], "properties": {**lifts[0]["properties"], "type": "cable_car", "capacity": TRAM_PUBLISHED_PPH}}
    at = next(i for i, f in enumerate(features) if f is lifts[0])
    changed = [*features[:at], tram, *features[at + 1 :]]
    s = loaded_session(
        rules_text=rules_text,
        areas=[cast("dict[str, Json]", {**area, "features": changed})],
        win=load_window(name="hochzeiger"),
    )
    return s, sid


def test_a_real_trams_published_capacity_is_never_read_and_it_shows_the_derived_rounded_one(rules_text: str) -> None:
    """Regression: a real aerial tram showed its published capacity; it always shows the tram formula's, rounded.

    The published value appears nowhere: not in the tram's state, not in the project file, which stores no tram
    capacity, and a project file that stores one is a broken contract.
    """
    s, sid = _real_tram_session(rules_text=rules_text)
    tram = next(x for x in state(s=s)["lifts"] if x["source_id"].value == sid)
    assert tram["type"].text == LiftType.AERIAL_TRAM.value
    lid = tram["id"].text
    q = expected_capacity(lift_type=LiftType.AERIAL_TRAM, ride=s.der().lifts[lid].geo.ride_time)
    assert tram["stats"]["capacity"].num == q
    assert s.model.lifts[lid].capacity is None
    assert "4321" not in json.dumps(tram.value)
    text = call(session=s, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    saved = json_obj(value=json_obj(value=doc["lifts"], where="project.lifts")[lid], where=lid)
    assert saved["capacity"] is None
    saved["capacity"] = TRAM_PUBLISHED_PPH
    with pytest.raises(ContractError, match="aerial tram"):
        _reload(s=s, doc=doc)


def test_a_project_capacity_on_a_placed_aerial_tram_is_a_contract_error(hochzeiger: Session) -> None:
    """No edit sets an aerial tram's capacity, which follows from its length, so a placed tram's file holds none."""
    a, b = two_points(s=hochzeiger, dy=0.012)
    placed = call(session=hochzeiger, method="place_lift", args={"a": b, "b": a, "type": "aerial_tram"}, buf=None)
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    lifts = json_obj(value=doc["lifts"], where="project.lifts")
    json_obj(value=lifts[placed["lift_id"].text], where="project.lifts.tram")["capacity"] = 1200.0
    with pytest.raises(ContractError, match="aerial tram"):
        _reload(s=hochzeiger, doc=doc)


@pytest.mark.parametrize("new_id", ["x1", "s²", "s999999"])
def test_a_project_slope_id_without_its_prefix_and_number_or_above_its_counter_is_a_contract_error(
    hochzeiger: Session, new_id: str
) -> None:
    # Regression: an id without its kind's prefix was skipped by the counter check, and a non-ASCII digit passed
    # isdigit only to fail int(); each must be the clear contract error, since the next edit could overwrite it.
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    slopes = json_obj(value=doc["slopes"], where="project.slopes")
    slopes[new_id] = slopes.pop(next(iter(slopes)))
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


def test_an_unpublished_capacity_is_its_types_default_and_its_carriers_hold_their_published_persons(
    rules_text: str,
) -> None:
    """Regression: an unpublished capacity was sized from the flow its runs carry (Zeblasbahn, 6-seat: 3,905 p/h).

    A circulating lift takes the middle of its type's design range and an aerial tram one cabin of its type per cycle;
    a chairlift seats its published occupancy rounded to a chair size, a surface lift's hanger tows the persons of its
    mapped type, one on each of Hochzeiger's button lifts, and the other types never read their occupancy.
    """
    s = hidden_session(rules_text=rules_text)
    real = {x.source_id: x for x in validate(geojson=load_area(name="hochzeiger")).lifts}
    lifts = {x["id"].text: x for x in state(s=s)["lifts"]}
    assert lifts
    for lid, x in s.model.lifts.items():
        (source,) = x.sources
        af = real[source.id]
        assert x.capacity is None
        persons = imported_persons(lift_type=x.lift_type, af_type=af.af_type, occupancy=af.occupancy, where=source.id)
        assert x.persons == persons
        n = carriers(lift_type=x.lift_type, persons=persons)
        q = expected_capacity(lift_type=x.lift_type, ride=s.der().lifts[lid].geo.ride_time)
        assert lifts[lid]["stats"]["capacity"].num == q
        assert lifts[lid]["stats"]["persons"].num == n
        assert lifts[lid]["person_sizes"].floats.tolist() == list(CARRIER_SIZES[x.lift_type])
    towed = [
        (k, real[x.sources[0].id].af_type) for k, x in s.model.lifts.items() if x.lift_type == LiftType.SURFACE_LIFT
    ]
    singles = [lid for lid, af in towed if ALPINFANS_TYPE_PERSONS[af] == 1]
    assert len(singles) == 3
    assert all(lifts[lid]["stats"]["persons"].num == 1 for lid in singles)
    assert any(x.persons is not None for x in s.model.lifts.values() if x.lift_type == LiftType.CHAIRLIFT)


@pytest.mark.parametrize(
    ("af_type", "occupancy", "held", "persons"),
    [
        ("chair_lift", 1.0, 2, 2.0),
        ("chair_lift", 3.0, 4, 4.0),
        ("chair_lift", 5.0, 6, 6.0),
        ("chair_lift", 7.0, 8, 8.0),
        ("chair_lift", 8.0, 8, 8.0),
        ("chair_lift", 12.0, 8, 8.0),
        ("chair_lift", 0.0, None, 6.0),
        ("gondola", 8.0, None, 10.0),
        # A surface lift's hanger by its mapped type alone, whatever it publishes; "platter" is alpinfans' type name.
        ("t-bar", 0.0, 2, 2.0),
        ("t-bar", 1.0, 2, 2.0),
        ("j-bar", 0.0, 1, 1.0),
        ("j-bar", 2.0, 1, 1.0),
        ("platter", 0.0, 1, 1.0),
        ("platter", 2.0, 1, 1.0),
        ("drag_lift", 0.0, 2, 2.0),
        ("drag_lift", 1.0, 2, 2.0),
        ("cable_car", 150.0, None, 100.0),
    ],
)
def test_a_chair_seats_its_occupancy_as_a_chair_size_a_hanger_tows_by_its_mapped_type_and_a_cabin_its_types(
    *, af_type: str, occupancy: float, held: int | None, persons: float
) -> None:
    """A real chairlift seats 2, 4, 6 or 8, halves up, 6 where it publishes none; a J-bar tows one, a T-bar two.

    A gondola and an aerial tram never read their occupancy.
    """
    lift_type = ALPINFANS_LIFT_TYPE[af_type]
    assert imported_persons(lift_type=lift_type, af_type=af_type, occupancy=occupancy, where="test") == held
    assert carriers(lift_type=lift_type, persons=held) == persons


def _edit_persons(*, s: Session, lid: str, persons: int | None) -> J:
    """Edit a lift's persons per carrier, keeping everything else."""
    args = {
        "object_id": lid,
        "name": None,
        "difficulty": None,
        "capacity": None,
        "persons": persons,
        "rides_down": None,
    }
    return call(session=s, method="edit", args=args, buf=None)


@pytest.mark.parametrize("lift_type", [LiftType.CHAIRLIFT, LiftType.SURFACE_LIFT])
def test_an_edit_sets_a_chairs_seats_or_a_hangers_persons_which_space_its_carriers_hold_through_a_drag_and_save(
    rules_text: str, lift_type: LiftType
) -> None:
    """A chair seats 2 to 8 and a hanger tows 1 on a J-bar or 2 on a T-bar, set by one edit; a retype drops it."""
    s = hidden_session(rules_text=rules_text)
    lid = next(k for k, v in sorted(s.model.lifts.items()) if v.lift_type == lift_type)
    before = next(y for y in state(s=s)["lifts"] if y["id"].text == lid)
    assert before["person_sizes"].floats.tolist() == list(CARRIER_SIZES[lift_type])
    persons = next(n for n in reversed(CARRIER_SIZES[lift_type]) if n != before["stats"]["persons"].num)
    out = _edit_persons(s=s, lid=lid, persons=persons)
    assert "state" in out, out.value
    after = next(y for y in out["state"]["lifts"] if y["id"].text == lid)
    assert (s.model.lifts[lid].persons, after["stats"]["persons"].num) == (persons, persons)
    # Other persons per carrier at the same capacity and line speed space the carriers otherwise.
    assert after["stats"]["capacity"].num == before["stats"]["capacity"].num
    assert after["stats"]["carrier_spacing"].num != before["stats"]["carrier_spacing"].num
    _assert_carriers_deliver(s=s, lift=after)
    # The persons hold through a drag of a station and through a save and load.
    top = s.model.nodes[s.model.lifts[lid].top]
    moved = call(session=s, method="move_node", args={"node_id": top.id, "to": [top.lon + 0.0002, top.lat]}, buf=None)
    assert "state" in moved, moved.value
    assert s.model.lifts[lid].persons == persons
    text = call(session=s, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    assert json_obj(value=json_obj(value=doc["lifts"], where="lifts")[lid], where=lid)["persons"] == persons
    assert "state" in _reload(s=s, doc=doc)
    assert s.model.lifts[lid].persons == persons
    # A type change drops them.
    out = call(session=s, method="change_lift_type", args={"lift_id": lid, "type": LiftType.GONDOLA.value}, buf=None)
    assert "state" in out, out.value
    assert s.model.lifts[lid].persons is None
    assert_type_capacity(s=s, lift=next(y for y in out["state"]["lifts"] if y["id"].text == lid))


@pytest.mark.parametrize(
    ("lift_type", "persons"),
    [
        (LiftType.CHAIRLIFT, 5),
        (LiftType.CHAIRLIFT, 10),
        (LiftType.CHAIRLIFT, 1),
        (LiftType.SURFACE_LIFT, 3),
        (LiftType.SURFACE_LIFT, 0),
        (LiftType.SURFACE_LIFT, 4),
        (LiftType.GONDOLA, 8),
        (LiftType.GONDOLA, 2),
    ],
)
def test_persons_of_no_carrier_size_of_the_lifts_type_are_a_contract_error_and_leave_the_design_unchanged(
    rules_text: str, lift_type: LiftType, persons: int
) -> None:
    """Edit offers a chair 2, 4, 6 or 8 seats and a hanger 1 or 2 persons, a gondola none; anything else is broken."""
    s = hidden_session(rules_text=rules_text)
    lid = next(k for k, v in sorted(s.model.lifts.items()) if v.lift_type == lift_type)
    model = s.model
    with pytest.raises(ContractError):
        _edit_persons(s=s, lid=lid, persons=persons)
    assert s.model is model


# The learning runs whose sketch fits the routing budget that a commonness limit on climbing refused: Villaroger in Les
# Arcs (about 49 m of climbs) by the p99 cumulative uphill of real runs, and three runs by the p1 along-grade of a
# single step. Both limits now only rank generated runs; a sketch that descends overall is routed.
CLIMBING_RUNS = (
    ("dec537b602584db89d89ab114a619f1ae356398e", "33e8d63e13c711b4eef0c7768fc6ebc9bf5c30a2"),
    ("f47f7e05cc676b25b6a00f77f0b86a897f03018c", "84d75830388825d2224750c6a31c1d393aedc0dd"),
    ("9d0b2c5e0fcac9deba9c727a834cac4b43a5d2c9", "270e76f41448030b488bd8e19975b46335c070fa"),
    ("efaa82d7ae8e42868f19ed2abb8001f518a404d0", "fe92537ffa23d513e82f76a7c7c1cf4971e315de"),
)


@pytest.mark.parametrize(("area_id", "run_id"), CLIMBING_RUNS)
def test_a_real_run_that_climbs_is_built_when_sketched_along_its_own_line(
    rules_text: str, area_id: str, run_id: str
) -> None:
    """Regression: commonness limits on climbing refused sketches of real runs; climbing now only ranks."""
    area = area_json(area_id=area_id)
    w, s, e, n = cast("list[float]", json_obj(value=area, where="area")["bbox"])
    m = EXTENSION_MARGIN_DEG
    win = read_window(path=cache_path(), bounds=Bounds(west=w - m, south=s - m, east=e + m, north=n + m))
    session = loaded_session(rules_text=rules_text, areas=[cast("dict[str, Json]", area)], win=win)
    features = cast("list[dict[str, dict[str, object]]]", json_obj(value=area, where="area")["features"])
    (run,) = [f for f in features if f["properties"]["id"] == run_id]
    out = call(session=session, method="route_slope", args={"sketch": run["geometry"]["coordinates"]}, buf=None)
    assert "state" in out, out.value


ISCHGL = "af-pin26"
# A chairlift on open ground in the Fimbatal, south-west of every Ischgl station, so it widens the extent of the lifts.
FIMBATAL_LIFT = ([10.262, 46.905], [10.252, 46.895])


def _layouts_of(*, session: Session, method: str, args: dict[str, object]) -> tuple[J, list[str], list[str]]:
    """An edit's reply, the lifts whose geometry it changed, and the type and origin of each layout it made."""
    kept = {k: x.geo for k, x in session.der().lifts.items()}
    known = set(session.cache.lifts)
    out = call(session=session, method=method, args=args, buf=None)
    changed = [k for k, geo in kept.items() if session.der().lifts[k].geo is not geo]
    return out, changed, sorted(kind for kind, _key in set(session.cache.lifts) - known)


def test_a_lift_placed_or_retyped_beside_ischgl_lays_out_only_its_own_pylons(rules_text: str) -> None:
    """Regression (owner): placing one lift took longer than the pylon layouts of all of Ischgl's lifts at its load.

    The edit's own check laid the lift out once more, and every lift crossing another was laid out anew whenever a
    lift widened the design, its crossing measured in a frame of every lift. An edit now lays out only the lift it
    changes, once between its nodes and once over the graded ground, and every other lift keeps its very geometry.
    """
    area = area_json(area_id=ISCHGL)
    w, s, e, n = cast("list[float]", json_obj(value=area, where="area")["bbox"])
    m = WINDOW_MARGIN_DEG
    win = read_window(path=cache_path(), bounds=Bounds(west=w - m, south=s - m, east=e + m, north=n + m))
    session = loaded_session(rules_text=rules_text, areas=[cast("dict[str, Json]", area)], win=win)
    a, b = FIMBATAL_LIFT
    out, changed, made = _layouts_of(
        session=session, method="place_lift", args={"a": a, "b": b, "type": LiftType.CHAIRLIFT.value}
    )
    assert not changed
    assert made == [f"{LiftType.CHAIRLIFT.value}:{LiftOrigin.PLACED.value}"] * 2
    lift_id = out["lift_id"].text
    _, changed, made = _layouts_of(
        session=session, method="change_lift_type", args={"lift_id": lift_id, "type": LiftType.GONDOLA.value}
    )
    assert changed == [lift_id]
    assert made == [f"{LiftType.GONDOLA.value}:{LiftOrigin.PLACED.value}"] * 2


def test_an_edit_matches_no_real_lift_to_its_loaded_resort_again(
    rules_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: every derive matched every real lift to its loaded resorts anew, which slowed each edit.

    The match is kept per set of loaded areas and real lift sources: a type change matches nothing, deleting a real
    lift matches once, and its undo reuses the match before it.
    """
    s = pair_session(rules_text=rules_text)
    calls: list[int] = []

    def counted(*, model: Model, areas: Collection[AreaData], tol: float, merge_m: float) -> dict[str, frozenset[str]]:
        calls.append(1)
        return lift_homes(model=model, areas=areas, tol=tol, merge_m=merge_m)

    monkeypatch.setattr("skicore.derive.lift_homes", counted)
    lid = min((k for k, x in s.model.lifts.items() if x.sources), key=lambda k: id_number(object_id=k))
    other = next(t.value for t in LiftType if t != s.model.lifts[lid].lift_type)
    call(session=s, method="change_lift_type", args={"lift_id": lid, "type": other}, buf=None)
    assert not calls
    call(session=s, method="delete_object", args={"object_id": lid}, buf=None)
    assert len(calls) == 1
    call(session=s, method="undo", args={}, buf=None)
    assert len(calls) == 1


def _between_nodes(*, slope: Slope) -> F64:
    """The vertex of a slope farthest along its line from every chain node."""
    cum = cumulative_length(xy=frame_for(lonlat=slope.coords[:, :2]).xy_of(lonlat=slope.coords[:, :2]))
    gap = np.min(np.abs(cum[:, None] - cum[list(slope.breaks)][None, :]), axis=1)
    return np.asarray(slope.coords[int(np.argmax(gap))], dtype=np.float64)


def test_a_node_dropped_beside_a_slope_line_splits_it_there_and_joins_it(hochzeiger: Session) -> None:
    """Owner rule, regression: a node dropped beside another slope's interior stayed off its line.

    Only a walk could join it; it lands on the line, which a new node splits there, and the two slopes share that node.

    Regression: a drop where the dragged slope could not follow was applied without the connection; such a drop, and
    one a slope cannot take, is refused, and a refused drop changes nothing.
    """
    m = hochzeiger.model
    stations = {n for x in m.lifts.values() for n in (x.bottom, x.top)}
    ends = [x for x in sorted(m.slopes.values(), key=lambda s: s.id) if x.nodes[-1] not in stations]
    refused: dict[str, str] = {}
    for slope in ends[:6]:
        end = slope.nodes[-1]
        other = next(
            x
            for x in sorted(m.slopes.values(), key=lambda s: s.id)
            if end not in x.nodes and len(x.coords) > 8 and x.id != slope.id
        )
        mid = _between_nodes(slope=other)  # crossings are chain nodes, so the drop lies away from every one
        before = state(s=hochzeiger)
        out = call(
            session=hochzeiger, method="move_node", args={"node_id": end, "to": [mid[0] + 0.00002, mid[1]]}, buf=None
        )
        if "state" in out:
            split = hochzeiger.model.slopes[other.id]
            # A drop onto a line is a connection: it is applied only where something at the dragged node follows it,
            # so a node the split adds is a node of another object too (crossings of re-routed slopes add more).
            added = set(split.nodes) - set(other.nodes)
            assert added
            after = hochzeiger.model
            users = [x.id for x in after.slopes.values() if added & set(x.nodes) and x.id != other.id]
            users += [x.id for x in after.lifts.values() if added & {x.bottom, x.top}]
            assert users, (slope.id, other.id)
            call(session=hochzeiger, method="undo", args={}, buf=None)
        elif "refused" in out:
            refused[slope.id] = out["refused"]["reason"].text
            assert state(s=hochzeiger).value == before.value
        else:
            msg = f"unreachable: move_node answered {out.value}"
            raise ValueError(msg)
    # The drops lie away from every chain node now that crossings are chain nodes; one of them is too steep for s11 to
    # follow, refused with the state unchanged, and the dragged slope follows every other one.
    assert set(refused.values()) <= {"too_steep"}
    assert len(refused) <= 1


def test_a_lift_station_clicked_beside_a_slope_line_lands_on_it(hochzeiger: Session) -> None:
    """Owner rule: a station placed beside a slope's line snaps onto it, which a new node splits there."""
    m = hochzeiger.model
    tops = sorted({x.top for x in m.lifts.values()})
    placed = 0
    for slope in sorted(m.slopes.values(), key=lambda s: s.id)[:8]:
        mid = slope.coords[len(slope.coords) // 2]
        top = max((m.nodes[n] for n in tops), key=lambda n: n.z)
        out = call(
            session=hochzeiger,
            method="place_lift",
            args={"a": [mid[0] + 0.00002, mid[1]], "b": [top.lon, top.lat], "type": "chairlift"},
            buf=None,
        )
        assert "state" in out, (slope.id, out.value)
        lift = hochzeiger.model.lifts[out["lift_id"].text]
        assert lift.bottom in hochzeiger.model.slopes[slope.id].nodes
        placed += 1
        call(session=hochzeiger, method="undo", args={}, buf=None)
    assert placed == 8


def test_a_sketch_ending_beside_a_slope_line_lands_on_it(hochzeiger: Session) -> None:
    """Owner rule: a sketch end beside a slope's line lands on the line, split there by a new shared node.

    It snapped only to nodes before and stopped beside the line; drags already landed so.
    """
    m = hochzeiger.model
    top = max((m.nodes[x.top] for x in m.lifts.values()), key=lambda n: n.z)
    below = [
        (slope.id, slope.coords[len(slope.coords) // 2])
        for slope in sorted(m.slopes.values(), key=lambda x: x.id)
        if slope.coords[len(slope.coords) // 2][2] < top.z - 100.0
    ]
    landed = 0
    for sid, mid in below:
        sketch = [[top.lon, top.lat], [mid[0] + 0.00002, mid[1]]]
        out = call(session=hochzeiger, method="route_slope", args={"sketch": sketch}, buf=None)
        routed = "slope_id" in out
        if routed:
            end = hochzeiger.model.slopes[out["slope_id"].text].nodes[-1]
            landed += end in hochzeiger.model.slopes[sid].nodes
            call(session=hochzeiger, method="undo", args={}, buf=None)
        elif not routed:
            pass  # the planner found no realistic slope down to there
        else:
            assert_never(routed)
    assert landed


def test_an_imported_end_beside_a_slope_line_lands_on_it_and_a_lift_never_ends_on_itself(rules: Rules) -> None:
    """Owner rule: a lift station or run end of a loading resort beside another slope's line lands on that line."""
    m, ids = net(
        nodes={
            "a": (0.0, 0.0, 1000.0),
            "b": (0.0, 1000.0, 1400.0),
            "s": (10.0, 500.0, 1200.0),
            "t": (600.0, 900.0, 1600.0),
        },
        slopes=[("b", "a")],
        lifts=[("s", "t", LiftType.CHAIRLIFT)],
    )
    out = landed_on_lines(model=m, nodes=[ids["s"]], window=FLAT, rules=rules)
    (slope,) = out.slopes.values()
    (lift,) = out.lifts.values()
    assert ids["s"] not in out.nodes
    assert lift.bottom in slope.nodes[1:-1]
    assert lift.top == ids["t"]


def _with_lift_beside(*, s: Session, doc: dict[str, Json], mid: NDArray[np.float64]) -> str:
    """Add to a saved design a chairlift from about 15 m beside ``mid`` up to the highest lift top; return its id."""
    top = max((s.model.nodes[x.top] for x in s.model.lifts.values()), key=lambda n: n.z)
    counters = json_obj(value=doc["counters"], where="counters")
    node_id = f"n{int(json_num(value=counters['node'], where='node')) + 1}"
    lift_id = f"l{int(json_num(value=counters['lift'], where='lift')) + 1}"
    nodes = json_obj(value=doc["nodes"], where="nodes")
    lon, lat = float(mid[0]) + 0.0002, float(mid[1])  # about 15 m beside the line
    z = elevation(window=s.win(), lon=np.asarray([lon]), lat=np.asarray([lat])).item(0)
    nodes[node_id] = {"lon": lon, "lat": lat, "z": z}
    lifts = json_obj(value=doc["lifts"], where="lifts")
    top_id = next(k for k, n in s.model.nodes.items() if n is top)
    lifts[lift_id] = {
        "name": None,
        "placeholder": False,
        "sources": [],
        "type": "chairlift",
        "bottom": node_id,
        "top": top_id,
        "capacity": None,
        "persons": None,
        "rides_down": False,
    }
    counters["node"], counters["lift"] = (
        int(json_num(value=counters["node"], where="node")) + 1,
        int(json_num(value=counters["lift"], where="lift")) + 1,
    )
    return lift_id


def test_a_lift_station_beside_a_slope_line_stands_on_it_once_the_design_holds_it(hochzeiger: Session) -> None:
    """Regression (the owner's Turratsch Dadora bottom beside a blue run): a station stood beside a slope line.

    The station lay within the merge distance of the line, a stop of it in the graph, with no node on it.
    Every design the session holds, loaded, edited or accepted, puts such a station on the line as a chain node.
    """
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    slope = max(hochzeiger.model.slopes.values(), key=lambda x: len(x.coords))
    lift_id = _with_lift_beside(s=hochzeiger, doc=doc, mid=slope.coords[len(slope.coords) // 2])
    out = _reload(s=hochzeiger, doc=doc)
    assert "state" in out
    lift = hochzeiger.model.lifts[lift_id]
    assert lift.bottom in hochzeiger.model.slopes[slope.id].nodes[1:-1]


def test_a_run_end_a_walk_took_downhill_to_another_slope_is_a_node_of_it_and_a_drag_moves_both(
    hochzeiger: Session,
) -> None:
    """Owner finding: a run ended at a free node joined to the slope below only by a walk; now the end is on that line.

    The run reaches the other slope at a chain node both hold, so dragging that node moves the junction of both.
    """
    m = hochzeiger.model
    joins = [
        (x.id, y.id, n)
        for x in sorted(m.slopes.values(), key=lambda v: v.id)
        for n in (x.nodes[0], x.nodes[-1])
        for y in sorted(m.slopes.values(), key=lambda v: v.id)
        if y.id != x.id and n in y.nodes[1:-1]
    ]
    assert joins
    moved = 0
    for run, other, node in joins[:8]:
        at = m.nodes[node]
        out = call(
            session=hochzeiger, method="move_node", args={"node_id": node, "to": [at.lon + 0.00005, at.lat]}, buf=None
        )
        applied = "state" in out
        if applied:
            after = hochzeiger.model
            # The two slopes still meet at one node they share (the dropped node, or the node it lands on beside
            # another line); a slope that cannot follow keeps its line on a node of its own.
            shared = set(after.slopes[run].nodes) & set(after.slopes[other].nodes)
            assert shared or len(out["detached"]) > 0, (run, other)
            moved += int(bool(shared))
            call(session=hochzeiger, method="undo", args={}, buf=None)
        elif not applied:
            pass  # a drag no slope there can follow is refused and changes nothing
        else:
            assert_never(applied)
    assert moved


# --- review 2026-12-23 regressions -------------------------------------------------------------------------------


def test_an_edit_of_a_real_lift_whose_line_crosses_unknown_terrain_is_refused_and_changes_nothing(
    hochzeiger: Session,
) -> None:
    """Regression: a retype or drag of a real lift that the planner could not build raised a ContractError.

    The line of an edited real lift is the user's: where it crosses ground without terrain it is refused like a placed
    one, and the session stays unchanged.
    """
    s = hochzeiger
    lid, lift = next((k, x) for k, x in sorted(s.model.lifts.items()) if x.lift_type == LiftType.CHAIRLIFT)
    mid = (s.model.nodes[lift.bottom].lonlat + s.model.nodes[lift.top].lonlat) / 2
    win = s.win()
    rect = win.rects[0]
    col, row = to_cell(lon=mid[None, 0], lat=mid[None, 1])
    r, c = int(row.item(0)) - rect.row0, int(col.item(0)) - rect.col0
    values = rect.values.copy()
    values[r - 2 : r + 3, c - 2 : c + 3] = np.nan  # a no-data hole under the cable, the stations on known ground
    buf = np.concatenate([values.ravel(), *(x.values.ravel() for x in win.rects[1:])])
    s.window = window_from_meta(meta=cast("dict[str, Json]", win.meta()), values=buf)
    before = state(s=s)
    out = call(session=s, method="change_lift_type", args={"lift_id": lid, "type": "gondola"}, buf=None)
    assert out["refused"]["reason"].text == "outside_terrain"
    assert state(s=s).value == before.value


def _beside_longest_segment(*, slope: Slope, off: float) -> F64:
    """The point on the perpendicular through the middle of the slope's longest segment, off metres from it."""
    frame = frame_for(lonlat=slope.coords[:, :2])
    xy = frame.xy_of(lonlat=slope.coords[:, :2])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    k = int(np.argmax(seg))
    d = (xy[k + 1] - xy[k]) / seg.item(k)
    click = frame.lonlat_of(xy=((xy[k] + xy[k + 1]) / 2 + off * np.asarray([-d[1], d[0]]))[None, :])[0]
    return np.asarray(click, dtype=np.float64)


def _longest_half(*, slope: Slope) -> float:
    xy = frame_for(lonlat=slope.coords[:, :2]).xy_of(lonlat=slope.coords[:, :2])
    return float(np.max(np.hypot(*np.diff(xy, axis=0).T))) / 2


def _middle_off_nodes(*, slope: Slope, merge_m: float) -> bool:
    """Whether the middle of the longest segment lies beyond the merge distance along the line from every chain node."""
    xy = frame_for(lonlat=slope.coords[:, :2]).xy_of(lonlat=slope.coords[:, :2])
    seg = np.hypot(*np.diff(xy, axis=0).T)
    k = int(np.argmax(seg))
    cum = cumulative_length(xy=xy)
    return bool(np.min(np.abs(cum[list(slope.breaks)] - (cum.item(k) + seg.item(k) / 2))) > merge_m)


def test_a_station_clicked_beside_a_segment_lands_on_the_segment_not_on_a_far_vertex(hochzeiger: Session) -> None:
    """Regression: a click beside a segment, within the merge distance of it but not of its ends, stayed off the line.

    Snapping measured the distance to the nearest vertex; it measures the distance to the segment and lands on its
    nearest point.
    """
    s = hochzeiger
    merge_m = s.rules.hubs.merge_m
    off = 0.97 * merge_m  # inside the merge distance of the segment
    # Beyond the merge distance from both ends of the segment, so only the segment distance snaps it.
    far = [
        x
        for x in sorted(s.model.slopes.values(), key=lambda x: x.id)
        if _longest_half(slope=x) ** 2 + off**2 > merge_m**2 and _middle_off_nodes(slope=x, merge_m=merge_m)
    ]
    clicks = [(x, _beside_longest_segment(slope=x, off=off)) for x in far]
    clicks = [
        (x, c)
        for x, c in clicks
        if edits.nearest_node(model=s.model, lonlat=c, within=merge_m, besides=frozenset()) is None
        and landing.nearest_slope(model=s.model, lonlat=c, within=merge_m, besides=frozenset()) == x.id
    ]
    top = max((s.model.nodes[x.top] for x in s.model.lifts.values()), key=lambda n: n.z)
    landed = 0
    for slope, click in clicks[:6]:
        before = state(s=s)
        out = call(
            session=s,
            method="place_lift",
            args={"a": click.tolist(), "b": [top.lon, top.lat], "type": "chairlift"},
            buf=None,
        )
        if "state" in out:
            bottom = s.model.lifts[out["lift_id"].text].bottom
            on = s.model.nodes[bottom].lonlat
            frame = frame_for(lonlat=slope.coords[:, :2])
            gap, _ = points_to_polyline(
                points_xy=frame.xy_of(lonlat=on[None, :]), line_xy=frame.xy_of(lonlat=slope.coords[:, :2])
            )
            assert bottom in s.model.slopes[slope.id].nodes
            assert gap.item(0) <= COORD_STEP_M  # on the line
            assert not any(np.array_equal(on, v) for v in slope.coords[:, :2])  # on the segment, no former vertex
            landed += 1
            call(session=s, method="undo", args={}, buf=None)
        elif "refused" in out:
            assert state(s=s).value == before.value
        else:
            msg = f"unreachable: place_lift answered {out.value}"
            raise ValueError(msg)
    assert landed > 0


def _held_proposals(*, s: Session) -> tuple[str, str]:
    """Open proposals beside the design: p1 a lift between a real lift's stations, p2 built on p1, p3 attached nowhere.

    Returns:
        The stations p1 attaches to.
    """
    lid, lift = min(s.model.lifts.items())
    info = s.der().lifts[lid]
    gen = GenLift(bottom=lift.bottom, top=lift.top, geo=info.geo, rides_down=False)

    def prop(*, pid: str, on: tuple[str, ...], lifts: tuple[GenLift, ...]) -> Proposal:
        return Proposal(id=pid, depends_on=on, nodes={}, runs=(), lifts=lifts, score=0.0)

    s.proposals = [
        prop(pid="p1", on=(), lifts=(gen,)),
        prop(pid="p2", on=("p1",), lifts=()),
        prop(pid="p3", on=(), lifts=()),
    ]
    return lift.bottom, lift.top


def test_proposals_survive_an_edit_that_touches_nothing_they_attach_to(hochzeiger: Session) -> None:
    """Regression: every committed edit discarded every open proposal."""
    s = hochzeiger
    _held_proposals(s=s)
    sid = min(s.model.slopes)
    out = call(
        session=s,
        method="edit",
        args={
            "object_id": sid,
            "name": "Kept",
            "difficulty": None,
            "capacity": None,
            "persons": None,
            "rides_down": None,
        },
        buf=None,
    )
    assert "state" in out
    assert [p.id for p in s.proposals] == ["p1", "p2", "p3"]
    a, b = two_points(s=s, dy=0.012)
    out = call(session=s, method="place_lift", args={"a": a, "b": b, "type": "chairlift"}, buf=None)
    assert "state" in out
    assert [p.id for p in s.proposals] == ["p1", "p2", "p3"]


def test_an_accept_leaves_open_proposals_on_the_nodes_its_crossing_merged_theirs_into(hochzeiger: Session) -> None:
    """Regression: an accept's crossing merged a design node into another, and the later proposals kept naming it.

    Accepting one of them then built a lift on a node the design no longer held, a crash; they follow the node it was
    merged into, and one naming a node removed without a successor closes with the proposals built on it.
    """
    s = hochzeiger
    bottom, top = _held_proposals(s=s)
    other = min(set(s.model.nodes) - {bottom, top})
    after = replace(s.model, nodes=frozen_map(d={k: n for k, n in s.model.nodes.items() if k != bottom}))
    kept = still_open(proposals=s.proposals, renames={bottom: other}, after=after, accepted={})
    assert [p.id for p in kept] == ["p1", "p2", "p3"]
    assert (kept[0].lifts[0].bottom, kept[0].lifts[0].top) == (other, top)
    lost = still_open(proposals=s.proposals, renames={}, after=after, accepted={})
    assert [p.id for p in lost] == ["p3"]


def test_an_edit_that_touches_a_proposal_discards_it_unasked_and_undo_brings_it_back(hochzeiger: Session) -> None:
    """Owner rule, regression: an edit at a node a proposal attaches to waited for a yes before it discarded it.

    It applies at once and discards that proposal and the proposals built on it; its undo brings them back.
    """
    s = hochzeiger
    bottom, _ = _held_proposals(s=s)
    node = s.model.nodes[bottom]
    before = state(s=s)
    out = call(session=s, method="move_node", args={"node_id": bottom, "to": [node.lon + 0.0004, node.lat]}, buf=None)
    assert "state" in out
    assert "detached" in out  # the reply of the move itself
    assert [p.id for p in s.proposals] == ["p3"]  # p1, and p2 built on it, went
    assert out["state"]["nodes"].value != before["nodes"].value
    call(session=s, method="undo", args={}, buf=None)
    assert [p.id for p in s.proposals] == ["p1", "p2", "p3"]
    assert state(s=s)["nodes"].value == before["nodes"].value


def test_a_proposal_built_on_another_is_accepted_first_with_that_one_in_one_undo_step(hochzeiger: Session) -> None:
    """Owner rule, regression: a proposal built on another was refused until that one was accepted.

    Any proposal can be accepted first; the proposals it builds on are accepted with it, and one undo reverts both.
    """
    s = hochzeiger
    _held_proposals(s=s)
    lifts, depth = len(s.model.lifts), len(s.undo_stack)
    out = call(session=s, method="accept", args={"proposal_ids": ["p2"]}, buf=None)
    assert "state" in out
    assert len(s.model.lifts) == lifts + 1  # p1's lift, which p2 builds on
    assert [p.id for p in s.proposals] == ["p3"]
    assert len(s.undo_stack) == depth + 1
    call(session=s, method="undo", args={}, buf=None)
    assert len(s.model.lifts) == lifts
    assert [p.id for p in s.proposals] == ["p1", "p2", "p3"]


def test_closing_the_proposals_discards_every_open_one_and_no_undo_brings_one_back(hochzeiger: Session) -> None:
    """Owner rule: proposals live only while their lasso tool is open, so leaving it discards them for good.

    An accept made in the tool stays undoable, its undo restoring the design before it and no proposal.
    """
    s = hochzeiger
    _held_proposals(s=s)
    lifts = len(s.model.lifts)
    call(session=s, method="accept", args={"proposal_ids": ["p1"]}, buf=None)
    out = call(session=s, method="close_proposals", args={}, buf=None)
    assert out["state"]["proposals"].value == []
    assert s.proposals == []
    call(session=s, method="undo", args={}, buf=None)
    assert len(s.model.lifts) == lifts
    assert s.proposals == []
    version = s.version
    call(session=s, method="close_proposals", args={}, buf=None)
    assert s.version == version  # nothing was open or kept for an undo, so the state is the same


def test_discarding_one_proposal_names_how_many_built_on_it_went_with_it(hochzeiger: Session) -> None:
    s = hochzeiger
    _held_proposals(s=s)
    out = call(session=s, method="discard_proposals", args={"proposal_ids": ["p1"]}, buf=None)
    assert out["dependants"].num == 1
    assert [p.id for p in s.proposals] == ["p3"]
    out = call(session=s, method="discard_proposals", args={"proposal_ids": ["p3"]}, buf=None)
    assert out["dependants"].num == 0


def test_a_project_whose_heights_are_not_the_eurodems_is_a_contract_error(hochzeiger: Session, rules_text: str) -> None:
    """Regression: stored heights were taken as they were, never checked against the terrain they claim to lie on."""
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    nodes = json_obj(value=doc["nodes"], where="project.nodes")
    first = json_obj(value=nodes[min(nodes)], where="project.nodes[0]")
    first["z"] = json_num(value=first["z"], where="z") + 1.0
    win = load_window(name="hochzeiger")
    fresh = booted_session(rules_text=rules_text)
    with pytest.raises(ContractError, match="EuroDEM"):
        call(
            session=fresh,
            method="load_project",
            args={
                "project_json": json.dumps(doc),
                "areas": [load_area(name="hochzeiger")],
                "dem_meta": meta_of(win=win),
            },
            buf=win.buffer(),
        )


def test_a_project_whose_slope_ends_or_lift_stations_disagree_with_its_nodes_is_a_contract_error(
    hochzeiger: Session, rules_text: str
) -> None:
    """Regression: a slope's end vertices were never checked against its end nodes, nor a lift's two stations apart."""
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    win = load_window(name="hochzeiger")
    swapped = json_obj(value=load_json(text=text), where="project")
    slopes = json_obj(value=swapped["slopes"], where="project.slopes")
    sid = min(k for k, v in slopes.items() if len(json_arr(value=json_obj(value=v, where=k)["nodes"], where=k)) == 2)
    slope = json_obj(value=slopes[sid], where=sid)
    slope["nodes"] = json_arr(value=slope["nodes"], where=sid)[::-1]
    looped = json_obj(value=load_json(text=text), where="project")
    lifts = json_obj(value=looped["lifts"], where="project.lifts")
    lift = json_obj(value=lifts[min(lifts)], where="lift")
    lift["top"] = lift["bottom"]
    for doc, match in ((swapped, "from its node"), (looped, "bad type or station")):
        fresh = booted_session(rules_text=rules_text)
        with pytest.raises(ContractError, match=match):
            call(
                session=fresh,
                method="load_project",
                args={
                    "project_json": json.dumps(doc),
                    "areas": [load_area(name="hochzeiger")],
                    "dem_meta": meta_of(win=win),
                },
                buf=win.buffer(),
            )


def test_a_saved_design_rebuilds_on_an_empty_map_with_its_names_and_counters_and_no_history(
    hochzeiger: Session, rules_text: str
) -> None:
    """Owner rule: the save file holds everything a fresh, empty map needs to rebuild the working design, no history.

    The next object of the loaded design takes the id it would have taken before the save.
    """
    s = hochzeiger
    a, b = two_points(s=s, dy=0.012)
    lid = call(session=s, method="place_lift", args={"a": a, "b": b, "type": "chairlift"}, buf=None)["lift_id"].text
    call(
        session=s,
        method="edit",
        args={
            "object_id": lid,
            "name": "Saved lift",
            "difficulty": None,
            "capacity": 1300,
            "persons": None,
            "rides_down": None,
        },
        buf=None,
    )
    before = state(s=s)
    text = call(session=s, method="save", args={}, buf=None)["project_json"].text
    doc = json_obj(value=load_json(text=text), where="project")
    assert set(doc) == {
        "format",
        "version",
        "alpinfans_version",
        "resort_ids",
        "nodes",
        "slopes",
        "lifts",
        "deleted_sources",
        "counters",
    }
    win = load_window(name="hochzeiger")
    fresh = booted_session(rules_text=rules_text)
    out = call(
        session=fresh,
        method="load_project",
        args={"project_json": text, "areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
    )
    after = out["state"]
    for key in ("nodes", "slopes", "lifts", "summary", "resort_ids", "area_ids"):
        assert after[key].value == before[key].value, key
    assert after["undo_depth"].num == 0
    assert fresh.model.counters == s.model.counters
    assert fresh.model.lifts[lid].name == "Saved lift"
    assert fresh.model.lifts[lid].capacity == 1300
    c, d = two_points(s=s, dy=-0.012)
    first = call(session=s, method="place_lift", args={"a": c, "b": d, "type": "chairlift"}, buf=None)
    second = call(session=fresh, method="place_lift", args={"a": c, "b": d, "type": "chairlift"}, buf=None)
    assert first["lift_id"].text == second["lift_id"].text


def test_a_set_capacity_is_sent_unchanged_and_a_default_in_whole_hundreds(hochzeiger: Session) -> None:
    """Regression: the protocol rounded a published or set capacity as if it were an estimate."""
    s = hochzeiger
    lid = min(s.model.lifts)
    call(
        session=s,
        method="edit",
        args={
            "object_id": lid,
            "name": "Set",
            "difficulty": None,
            "capacity": 1300,
            "persons": None,
            "rides_down": None,
        },
        buf=None,
    )
    lifts = {x["id"].text: x for x in state(s=s)["lifts"]}
    assert lifts[lid]["stats"]["capacity"].num == 1300
    derived = [x for k, x in lifts.items() if s.model.lifts[k].capacity is None]
    assert all(x["stats"]["capacity"].num % 100 == 0 for x in derived)


def test_an_imported_run_keeps_its_mapped_vertices_as_its_source_line(hochzeiger: Session) -> None:
    """Regression: the source kept the line resampled at the routing step instead of the mapped vertices."""
    area = load_area(name="hochzeiger")
    features = cast("list[dict[str, dict[str, object]]]", area["features"])
    mapped = {
        np.asarray(f["geometry"]["coordinates"], dtype=np.float64).tobytes()
        for f in features
        if f["properties"]["kind"] == "run"
    }
    mapped |= {
        np.asarray(f["geometry"]["coordinates"], dtype=np.float64)[::-1].copy().tobytes()
        for f in features
        if f["properties"]["kind"] == "run"
    }
    real = [x for x in hochzeiger.model.slopes.values() if x.sources]
    assert real
    assert all(np.ascontiguousarray(src.line).tobytes() in mapped for x in real for src in x.sources)
    assert all(skied_as_mapped(slope=x, rules=hochzeiger.rules) for x in real)


def test_a_slopes_segments_between_its_chain_nodes_add_up_to_the_slope(fresh: "Callable[[], Session]") -> None:
    """The slope panel lists every segment between consecutive chain nodes with its own figures and warnings."""
    s = fresh()
    slopes = state(s=s)["slopes"]
    chained = [x for x in slopes if len(x["segments"]) > 1]
    assert chained
    for x in slopes:
        sid = str(x["id"].value)
        info = s.der().slopes[sid]
        assert len(x["segments"]) == len(s.model.slopes[sid].nodes) - 1
        assert sum(g.m.length for g in info.segments) == pytest.approx(info.m.length, rel=1e-12)
        assert sum(g.m.drop for g in info.segments) == pytest.approx(info.m.drop, abs=1e-9)
        assert {g["class"].value for g in x["segments"]} <= {"blue", "red", "black"}


def _place(*, lonlat: tuple[float, float]) -> tuple[float, float]:
    """A position as the state message writes it."""
    return round(lonlat[0], COORD_DECIMALS), round(lonlat[1], COORD_DECIMALS)


def _directed_walks(*, s: Session) -> set[tuple[tuple[float, float], tuple[float, float]]]:
    """Every way a walk of the state leads, as the positions it leads from and to."""
    out: set[tuple[tuple[float, float], tuple[float, float]]] = set()
    for x in state(s=s)["hub_links"]:
        a = _place(lonlat=(x["a_lonlat"][0].num, x["a_lonlat"][1].num))
        b = _place(lonlat=(x["b_lonlat"][0].num, x["b_lonlat"][1].num))
        out.add((a, b))
        both = x["both_ways"].value is True
        if both:
            out.add((b, a))
        elif not both:
            pass  # a walk downhill only leads one way
        else:
            assert_never(both)
    return out


def _fresh_links(*, s: Session) -> set[tuple[str, str, bool]]:
    """The walks a graph built from scratch on the session's design holds, by their node ids."""
    g = build_graph(model=s.model, window=s.win(), rules=s.rules)
    return {(g.node_ids[a], g.node_ids[b], both) for a, b, both in g.hub_links}


def _state_links(*, s: Session) -> set[tuple[str, str, bool]]:
    return {(x["a"].text, x["b"].text, x["both_ways"].value is True) for x in state(s=s)["hub_links"]}


def test_walks_follow_a_dragged_node_at_once(hochzeiger: Session) -> None:
    """Walks are never edited: every move builds them anew, so each one ends where its nodes stand now."""
    s = hochzeiger
    stations = {n for x in s.model.lifts.values() for n in (x.bottom, x.top)}
    walked = sorted({x[k].text for x in state(s=s)["hub_links"] for k in ("a", "b")} & stations)
    assert walked
    step = 0.6 * s.rules.hubs.merge_m / METRES_PER_DEG  # off its place, onto no other node
    for node_id in walked:
        old = s.model.nodes[node_id]
        to = [old.lon + step / math.cos(math.radians(old.lat)), old.lat]
        out = call(session=s, method="move_node", args={"node_id": node_id, "to": to}, buf=None)
        moved = "state" in out and node_id in s.model.nodes
        if moved:
            assert _state_links(s=s) == _fresh_links(s=s)
            places = {_place(lonlat=(n.lon, n.lat)) for n in s.model.nodes.values()}
            assert {end for walk in _directed_walks(s=s) for end in walk} <= places
            assert _place(lonlat=(old.lon, old.lat)) not in places
            return
        elif not moved:
            pass  # a station that cannot move there stays, and the next one is dragged
        else:
            assert_never(moved)
    pytest.fail("no lift station with a walk could be dragged")


def test_walks_come_with_a_placed_lift_at_once(hochzeiger: Session) -> None:
    """A lift placed where a real one stood gets that lift's walks to the slopes around its stations at once."""
    s = hochzeiger
    eps = s.rules.hubs.level_eps_m
    users = Counter(n for x in s.model.lifts.values() for n in (x.bottom, x.top))
    before = _directed_walks(s=s)
    heights = {_place(lonlat=(n.lon, n.lat)): n.z for n in s.model.nodes.values()}
    station_places = {_place(lonlat=(s.model.nodes[n].lon, s.model.nodes[n].lat)) for n in users}
    alone = [x for x in sorted(s.model.lifts.values(), key=lambda x: x.id) if users[x.bottom] == users[x.top] == 1]
    for lift in alone:
        bottom, top = s.model.nodes[lift.bottom], s.model.nodes[lift.top]
        own = {_place(lonlat=(bottom.lon, bottom.lat)), _place(lonlat=(top.lon, top.lat))}
        # The rule walks between its stations and slope nodes: the other end no station, no way climbing.
        walked = {
            (a, b)
            for a, b in before
            if {a, b} & own and not ({a, b} - own) & station_places and heights[b] <= heights[a] + eps
        }
        deleted = bool(walked) and "state" in call(
            session=s, method="delete_object", args={"object_id": lift.id}, buf=None
        )
        placed = deleted and "state" in call(
            session=s,
            method="place_lift",
            args={"a": [bottom.lon, bottom.lat], "b": [top.lon, top.lat], "type": lift.lift_type.value},
            buf=None,
        )
        if placed:
            assert walked <= _directed_walks(s=s)
            assert _state_links(s=s) == _fresh_links(s=s)
            return
        elif deleted:
            call(session=s, method="undo", args={}, buf=None)
        elif not deleted:
            pass  # a lift without such walks stays as it is
        else:
            assert_never(deleted)
    pytest.fail("no real lift with walks to the slopes around it could be placed again")
