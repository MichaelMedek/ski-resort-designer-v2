# Copyright (c) 2026 Michael Medek
"""The ski simulator's signs: per node the ways a guest leaves it, and per junction the nearest lifts of each side."""

import heapq
import json
import math
from dataclasses import replace
from typing import TYPE_CHECKING, assert_never

import numpy as np
import pytest
from backtest import session_for
from conftest import J, call, decoded
from numpy.typing import NDArray
from test_graph import ISCHGL, app_load

from skicore.api import Session
from skicore.capacity import carrier_spacing
from skicore.constants import (
    CARRIER_HANG_M,
    CARRIER_PERSONS,
    EXIT_TOWER_M,
    GLIDE_FRICTION,
    KMH_PER_M_S,
    LEVEL_EXIT,
    LIFT_PARAMS,
    LINE_SPEED_M_S,
    METRES_PER_DEG,
    PERCENT,
    ROPE_ALONG_DECIMALS,
    ROPE_LONLAT_DECIMALS,
    ROPE_STEP_M,
    ROPE_Z_DECIMALS,
    SIGN_LIFTS,
    STATION_PLAN,
    TRAM_DWELL_S,
    TUCK_TOP_BLUE_KMH,
    TUCK_TOP_RED_BLACK_KMH,
)
from skicore.geo import F64, LocalFrame, frame_for
from skicore.glide import DRAG_PER_M
from skicore.graph import EdgeKind
from skicore.junctions import slope_arc
from skicore.kinds import LiftType, RefusalReason, RunClass, Stage
from skicore.lifts import LiftGeometry
from skicore.polyline import points_at
from skicore.progress import Recorder
from skicore.rules import HubRules, Rules
from skicore.signposts import Choice, Ground
from skicore.stations import lifts_frame, plans_overlap, station_plan

if TYPE_CHECKING:
    from skicore.jsonvalue import Json
elif not TYPE_CHECKING:
    pass  # the names serve only as annotations, so nothing is imported at run time
else:
    assert_never(TYPE_CHECKING)

BOARDING = frozenset({EdgeKind.LIFT, EdgeKind.LIFT_DOWN})


def _signs(*, s: Session) -> J:
    return call(session=s, method="ski_signs", args={"water": []}, buf=None)["nodes"]


def test_every_lift_bottom_offers_the_ride_up_to_its_top(hochzeiger: Session) -> None:
    signs = _signs(s=hochzeiger)
    for lift in decoded(text=json.dumps(hochzeiger.state()), where="state")["lifts"]:
        rides = [w for w in signs[lift["bottom"].text]["ways"] if w["kind"].text == "lift"]
        assert (lift["id"].text, lift["top"].text) in [(w["id"].text, w["to"].text) for w in rides]


def _junction_signs(*, s: Session) -> J:
    return call(session=s, method="ski_signs", args={"water": []}, buf=None)["signs"]


def test_a_sign_stands_only_where_slopes_part_and_splits_them_into_a_left_and_a_right_side(
    hochzeiger: Session,
) -> None:
    """Every sign's node has slopes leading on to different nodes; its two sides share no run and hold them all."""
    nodes, signs = _signs(s=hochzeiger), _junction_signs(s=hochzeiger)
    assert signs.keys(), "Hochzeiger has signs"
    for node in sorted(signs.keys()):
        skied = [w for w in nodes[node]["ways"] if w["kind"].text == "slope"]
        assert len({w["to"].text for w in skied}) > 1
        left, right = ([x.text for x in signs[node][side]["runs"].items] for side in ("left", "right"))
        assert left
        assert right
        assert not set(left) & set(right)
        assert sorted(left + right) == sorted(w["id"].text for w in skied)


def test_every_sign_names_a_lift_the_skier_reaches_without_riding_one(hochzeiger: Session) -> None:
    """Each listed lift is cross-checked with the route planner: a route with no lift ride leads to its bottom."""
    signs = _junction_signs(s=hochzeiger)
    bottoms = {
        x["id"].text: x["bottom"].text for x in decoded(text=json.dumps(hochzeiger.state()), where="state")["lifts"]
    }
    pairs = [
        (node, bottoms[x.text])
        for node in sorted(signs.keys())[:5]
        for side in ("left", "right")
        for x in signs[node][side]["lifts"].items[:2]
    ]
    assert pairs, "some sign names a lift"
    for start, end in [(a, b) for a, b in pairs if a != b]:
        out = call(session=hochzeiger, method="route_plan", args={"start": start, "end": end}, buf=None)
        route = out["routes"]["black"]["fewest_lifts"]
        assert not route.is_null
        assert route["n_lifts"].num == 0


def _relax(*, dist: dict[int, float], heap: list[tuple[float, int]], node: int, d: float) -> None:
    """Shorten a node's distance and queue it where d is shorter than its best so far."""
    shorter = d < dist.get(node, math.inf)
    if shorter:
        dist[node] = d
        heapq.heappush(heap, (d, node))
    elif not shorter:
        return
    else:
        assert_never(shorter)


def _lift_distances(*, s: Session) -> dict[tuple[str, str], dict[str, float]]:
    """Per node and slope leaving it, the least slope and walk length to each lift it reaches.

    A plain Dijkstra over the same graph, independent of the planner's search, that never passes the node again.
    """
    g = s.der().graph
    ground = [e for e in range(g.edge_u.size) if g.edge_kind[e] in {EdgeKind.SLOPE, EdgeKind.WALK}]
    out_edges: dict[int, list[tuple[int, float]]] = {}
    for e in ground:
        out_edges.setdefault(g.edge_u.item(e), []).append((g.edge_v.item(e), g.edge_length.item(e)))
    boards = [(g.edge_u.item(e), g.edge_entity[e]) for e in range(g.edge_u.size) if g.edge_kind[e] in BOARDING]
    ways: dict[tuple[str, str], dict[str, float]] = {}
    for e in (e for e in ground if g.edge_kind[e] == EdgeKind.SLOPE):
        junction = g.edge_u.item(e)
        dist = {g.edge_v.item(e): g.edge_length.item(e)}
        heap = [(g.edge_length.item(e), g.edge_v.item(e))]
        while heap:
            d, v = heapq.heappop(heap)
            # Parallel edges to one node relax it one at a time, so the shorter one always stands.
            for w, length in (x for x in out_edges.get(v, []) if x[0] != junction):
                _relax(dist=dist, heap=heap, node=w, d=d + length)
        lifts: dict[str, float] = {}
        for node, lift in ((n, x) for n, x in boards if n in dist):
            lifts[lift] = min(lifts.get(lift, math.inf), dist[node])
        key = (g.node_ids[g.edge_u.item(e)], g.edge_entity[e])
        assert key not in ways, "one slope leaves a node once"
        ways[key] = lifts
    return ways


def test_a_sign_side_lists_its_nearest_distinct_lifts_in_increasing_slope_distance(hochzeiger: Session) -> None:
    """Up to SIGN_LIFTS distinct lifts per side, each at its least distance along the run its top board names.

    That is the side's innermost run, the left side's last and the right side's first. Checked against an independent
    Dijkstra over the same slope and walk edges, never a lift edge and never back through the junction.
    """
    signs = _junction_signs(s=hochzeiger)
    truth = _lift_distances(s=hochzeiger)
    counts = []
    for node in sorted(signs.keys()):
        for side, onto in ((signs[node]["left"], -1), (signs[node]["right"], 0)):
            reach = truth[node, side["runs"].items[onto].text]
            lifts = [x.text for x in side["lifts"].items]
            listed = [reach[x] for x in lifts]
            assert len(lifts) == len(set(lifts)) <= SIGN_LIFTS
            assert listed == sorted(listed)
            assert listed == pytest.approx(sorted(reach.values())[:SIGN_LIFTS])
            counts.append(len(lifts))
    assert SIGN_LIFTS in counts, "some side reaches the full count of lifts"


@pytest.fixture(scope="module")
def ischgl(rules_text: str) -> Session:
    load = app_load(area_id=ISCHGL)
    return session_for(rules_text=rules_text, areas=load.areas, win=load.window)


def test_the_pardatschgrat_sign_lists_under_each_run_the_lifts_that_run_leads_to(ischgl: Session) -> None:
    """Regression (owner, Ischgl): where runs 5a and 4 part at the Pardatschgrat top, run 4 led to the Velillbahn.

    Run 4 leads to the Velilleckbahn; the Velillbahn and the Idalp's practice lifts were reached by the side's outer
    runs 6, 7 and the Vesulferner run, and the gondolas' rides down by walking back into the junction's own station.
    The Silvrettabahn I rides up only, as its valley runs lead from its top back to its bottom, so its top boards no
    guest and its valley station lies beyond the five nearest lifts.
    """
    signs = _junction_signs(s=ischgl)
    m = ischgl.model
    runs = {
        n: [[m.slopes[x.text].name for x in signs[n][side]["runs"].items] for side in ("left", "right")]
        for n in sorted(signs.keys())
    }
    node = next(n for n in sorted(runs) if runs[n][0][-1] == "5a" and runs[n][1][0] == "4")
    assert node == next(x.top for x in m.lifts.values() if x.name == "Pardatschgratbahn")
    listed = {side: [m.lifts[x.text].name for x in signs[node][side]["lifts"].items] for side in ("left", "right")}
    assert listed == {
        "left": ["Pardoramabahn", "Silvrettabahn II", "Fimbabahn II", "Fimbabahn I", "Pardatschgratbahn"],
        "right": ["Velilleckbahn", "Pardoramabahn", "Silvrettabahn II", "Fimbabahn II", "Fimbabahn I"],
    }


def _downstream(*, s: Session, node: str, sid: str) -> tuple[F64, F64]:
    """A slope's line from a node on to its end every quarter metre in the graph's frame, and its width there, m."""
    g = s.der().graph
    u = g.node_ids.index(node)
    edge = next(
        e
        for e in range(g.edge_u.size)
        if g.edge_kind[e] == EdgeKind.SLOPE and g.edge_u.item(e) == u and g.edge_entity[e] == sid
    )
    slope = s.model.slopes[sid]
    cum = slope_arc(slope=slope)
    at = np.arange(g.edge_s0.item(edge), cum[-1], 0.25)
    xy = frame_for(lonlat=g.lonlat).xy_of(lonlat=points_at(xy=slope.coords, arc=cum, at=at))
    return xy, np.interp(at, cum, s.der().slopes[sid].width)


def _turn(*, a: F64, b: F64) -> float:
    """The turn from direction a to direction b, radians."""
    return abs(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]))


def _carried_on(*, s: Session, node: str, sid: str) -> F64:
    """A run's line from a node on, carried on from each slope's end along the straightest slope leading on, m.

    An independent reference of how a sign's branch runs on beyond a short slope: it stops where no slope leads on or
    a node comes round again.
    """
    g = s.der().graph
    xy, _width = _downstream(s=s, node=node, sid=sid)
    seen, end = {node}, s.model.slopes[sid].nodes[-1]
    while end not in seen:
        seen.add(end)
        u = g.node_ids.index(end)
        on = [
            g.edge_entity[e] for e in range(g.edge_u.size) if g.edge_kind[e] == EdgeKind.SLOPE and g.edge_u.item(e) == u
        ]
        lines = [(k, _downstream(s=s, node=end, sid=k)[0]) for k in on]
        lines = [(k, x) for k, x in lines if x.shape[0] > 1]
        heading = xy[-1] - xy[-2]
        best = min(lines, key=lambda kx: _turn(a=heading, b=kx[1][1] - kx[1][0]), default=None)
        if best is None:
            return xy
        elif isinstance(best, tuple):
            xy = np.vstack((xy, best[1]))
            end = s.model.slopes[best[0]].nodes[-1]
        else:
            assert_never(best)
    return xy


def test_a_sign_stands_in_its_fork_off_every_piste_its_left_runs_to_the_left_and_its_right_runs_to_the_right(
    hochzeiger: Session,
) -> None:
    """A skier reading the sign stands just before the split, the post never in the middle of a piste it names.

    The post stands about at the pistes' edges, never nearer a run's centre line than a quarter of its width, and
    between its innermost left run on the left and its innermost right run on the right, as each run runs on.
    """
    signs = _junction_signs(s=hochzeiger)
    frame = frame_for(lonlat=hochzeiger.der().graph.lonlat)
    for node in sorted(signs.keys()):
        sign = signs[node]
        foot = frame.xy_of(lonlat=sign["at"].floats[None, :2])[0]
        runs = [[x.text for x in sign[side]["runs"].items] for side in ("left", "right")]
        for sid in runs[0] + runs[1]:
            xy, width = _downstream(s=hochzeiger, node=node, sid=sid)
            assert float(np.min(np.hypot(*(xy - foot).T) - width / 4.0)) > 0.0, (node, sid)
        # The post lies to the right of the left run's direction (a negative cross product) and left of the right's
        # wherever it stands beside that run as the run carries on beyond a short slope; a run parting so sharply that
        # the post stands behind its start is judged by the other. Regression: every sign past a short slope went
        # unjudged, so each sign is now judged by at least one of its two innermost runs.
        judged = 0
        for sid, sense in ((runs[0][-1], -1.0), (runs[1][0], 1.0)):
            xy = _carried_on(s=hochzeiger, node=node, sid=sid)
            start, step = xy[:-1], np.diff(xy, axis=0)
            share = np.einsum("sc,sc->s", foot - start, step) / np.maximum(np.einsum("sc,sc->s", step, step), 1e-9)
            k = int(np.argmin(np.hypot(*(start + np.clip(share, 0.0, 1.0)[:, None] * step - foot).T)))
            beside = [k for k in [k] if 0.0 < share[k] < 1.0]
            crosses = [float(step[k][0] * (foot - start[k])[1] - step[k][1] * (foot - start[k])[0]) for k in beside]
            assert all(cross * sense > 0.0 for cross in crosses), (node, sid)
            judged += len(crosses)
        assert judged > 0, node


def test_a_guest_rides_a_two_way_lift_down_as_designed_any_other_lift_down_apart_and_never_walks(
    hochzeiger: Session,
) -> None:
    """The ways a design allows ride a lift down at its top only where it rides down, as the import or Edit set it.

    Every other lift's ride down leaves its top apart, which a guest may ride all the same. One chairlift set to ride
    down and the gondola set not to; every other lift keeps the one it was imported with.
    """
    chair, gondola = (
        next(k for k, x in sorted(hochzeiger.model.lifts.items()) if x.lift_type == t)
        for t in (LiftType.CHAIRLIFT, LiftType.GONDOLA)
    )
    expected = {k: x.rides_down for k, x in hochzeiger.model.lifts.items()} | {chair: True, gondola: False}
    for lid, down in ((chair, True), (gondola, False)):
        args: dict[str, Json] = {
            "object_id": lid,
            "name": None,
            "difficulty": None,
            "capacity": None,
            "persons": None,
            "rides_down": down,
        }
        assert "state" in call(session=hochzeiger, method="edit", args=args, buf=None)
    signs = _signs(s=hochzeiger)
    kinds = {w["kind"].text for node in sorted(signs.keys()) for w in signs[node]["ways"]}
    assert kinds <= {"slope", "lift", "lift_down"}
    assert {w["kind"].text for node in sorted(signs.keys()) for w in signs[node]["against"]} == {"lift_down"}
    for lift in decoded(text=json.dumps(hochzeiger.state()), where="state")["lifts"]:
        top = signs[lift["top"].text]
        downs = [w for w in top["ways"] if w["kind"].text == "lift_down" and w["id"].text == lift["id"].text]
        apart = [w for w in top["against"] if w["id"].text == lift["id"].text]
        assert lift["rides_down"].value is expected[lift["id"].text]
        assert len(downs) == int(lift["rides_down"].value is True)
        assert len(apart) == int(lift["rides_down"].value is False)
        assert all(w["to"].text == lift["bottom"].text for w in downs + apart)
        up = next(w for w in signs[lift["bottom"].text]["ways"] if w["id"].text == lift["id"].text)
        assert all(np.array_equal(w["coords"].floats, up["coords"].floats[::-1]) for w in downs + apart)


def test_the_guest_skis_by_the_glide_model_and_poles_at_a_surface_lifts_design_line_speed(
    hochzeiger: Session, rules: Rules
) -> None:
    glide = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["glide"]
    assert glide["friction"].num == GLIDE_FRICTION
    assert glide["drag"].num == pytest.approx(DRAG_PER_M)
    assert glide["push"].num == LINE_SPEED_M_S[LiftType.SURFACE_LIFT]
    board = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["board_m"]
    assert board.num == rules.hubs.merge_m


def test_the_signs_report_their_progress_step_by_step_up_to_their_end(hochzeiger: Session) -> None:
    """The ski scene's loading bar moves through the signs: one step per fork signed and per further part, to 100 %.

    Regression: the signs reported nothing, so the bar stood still through the longest step of a large resort's entry.
    """
    rec = Recorder(events=[])
    hochzeiger.progress = rec
    signs = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["signs"]
    steps = [(done, total) for stage, done, total in rec.events if stage == Stage.SIGNS]
    (total,) = {total for _, total in steps}
    assert [done for done, _ in steps] == list(range(1, total + 1))
    assert total > len(signs) > 1


def test_a_tucked_guest_tops_out_at_the_owner_speeds_on_the_typical_grades(hochzeiger: Session, rules: Rules) -> None:
    """Where gravity balances friction and the tuck's drag, about 80 km/h on a blue and 120 km/h on a red or black."""
    glide = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["glide"]
    assert glide["tuck"].num < glide["drag"].num
    red_black = (rules.runs[RunClass.RED].target + rules.runs[RunClass.BLACK].target) / 2.0
    for grade, top in ((rules.runs[RunClass.BLUE].target, TUCK_TOP_BLUE_KMH), (red_black, TUCK_TOP_RED_BLACK_KMH)):
        angle = math.atan(grade / PERCENT)
        pull = glide["gravity"].num * (math.sin(angle) - glide["friction"].num * math.cos(angle))
        assert math.sqrt(2.0 * pull / glide["tuck"].num) * KMH_PER_M_S == pytest.approx(top, abs=5.0)


def test_carriers_hang_as_far_apart_as_their_persons_need_at_the_capacity() -> None:
    """D = round(v 3600 n / Q): a double chair at its 6 m/s carrying 1200 persons per hour hangs every 36 m."""
    spacing = carrier_spacing(lift_type=LiftType.CHAIRLIFT, capacity=1200.0, persons=2)
    assert spacing == pytest.approx(36.0)
    tram = carrier_spacing(lift_type=LiftType.AERIAL_TRAM, capacity=1200.0, persons=None)
    assert tram is None


def test_every_lift_of_the_state_carries_its_spacing(hochzeiger: Session) -> None:
    for lift in decoded(text=json.dumps(hochzeiger.state()), where="state")["lifts"]:
        spacing = lift["stats"]["carrier_spacing"]
        shuttles = lift["type"].text == "aerial_tram"
        assert spacing.is_null == shuttles
        assert shuttles or spacing.num > 0
        assert lift["stats"]["gauge"].num > 0


def test_a_way_carries_the_piste_width_at_every_point(hochzeiger: Session) -> None:
    signs = _signs(s=hochzeiger)
    ways = [w for node in sorted(signs.keys()) for w in signs[node]["ways"]]
    for way in ways:
        width = way["width"].floats
        assert width.shape == (len(way["coords"]),)
        assert (way["kind"].text == "slope") == bool(np.all(width > 0))


def test_every_rope_is_sampled_densely_on_its_cable_through_every_pylon_head(hochzeiger: Session) -> None:
    """The simulator draws a smooth sag: its rope points lie at most the rope step apart, evenly between vertices.

    Every vertex of the state's cable and every pylon head is a point of the rope.
    """
    ropes = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["ropes"]
    lifts = decoded(text=json.dumps(hochzeiger.state()), where="state")["lifts"]
    assert {lift["id"].text for lift in lifts} == set(ropes.keys())
    for lift in lifts:
        rope = ropes[lift["id"].text]
        cable, along, ground = rope["cable"].floats, rope["along"].floats, rope["ground"].floats
        assert cable.shape == (along.size, 3)
        assert ground.shape == (along.size,)
        assert rope["persons"].num >= 1
        assert np.all(np.diff(along) > 0)
        assert np.array_equal(along, np.round(along, ROPE_ALONG_DECIMALS))
        assert np.array_equal(cable[:, 2], np.round(cable[:, 2], ROPE_Z_DECIMALS))
        # Points lie evenly between every two cable vertices, at most the rope step apart, to the centimetre kept.
        assert float(np.max(np.diff(along))) <= ROPE_STEP_M + 10.0**-ROPE_ALONG_DECIMALS
        state_along, state_z = lift["along"].floats, lift["cable"].floats[:, 2]
        # The state rounds its distances and heights to a decimetre.
        at = np.argmin(np.abs(along[:, None] - state_along[None, :]), axis=0)
        assert np.allclose(along[at], state_along, atol=0.06)
        # A levelled rope leaves the cable only from each station out to its first pylon.
        inner = _on_cable(lift=lift, rope=rope, along=state_along)
        assert np.allclose(cable[at, 2][inner], state_z[inner], atol=0.06)
        heads = [row.items[3].num for row in lift["pylons"].items]
        assert all(float(np.min(np.abs(cable[:, 2] - h))) < 0.06 for h in heads)


def _on_cable(*, lift: J, rope: J, along: F64) -> NDArray[np.bool_]:
    """Where the drawn rope runs on the planner's cable: everywhere, or for a levelled rope from pylon to pylon.

    Every Hochzeiger station stands on its own terrain, so no shared platform level moves a rope's ends.
    """
    exits = rope["exit_along"].floats
    levelled = exits.size > 0
    if levelled:
        pylons = lift["pylon_along"].floats
        start, end = np.min(np.append(pylons, exits[1])), np.max(np.insert(pylons, 0, exits[0]))
        return np.asarray((along >= start - 0.06) & (along <= end + 0.06))
    elif not levelled:
        return np.ones(along.size, dtype=bool)
    else:
        assert_never(levelled)


def _ropes_and_lifts(*, s: Session) -> tuple[J, list[J]]:
    ropes = call(session=s, method="ski_signs", args={"water": []}, buf=None)["ropes"]
    return ropes, list(decoded(text=json.dumps(s.state()), where="state")["lifts"].items)


def test_every_rope_carries_its_lift_line_speed_of_length_over_ride_time(hochzeiger: Session) -> None:
    """The line speed v = L / T, the very speed the carrier spacing holds; the state rounds T to a second."""
    ropes, lifts = _ropes_and_lifts(s=hochzeiger)
    for lift in lifts:
        stats = lift["stats"]
        speed = ropes[lift["id"].text]["speed"].num
        assert speed == pytest.approx(stats["length"].num / stats["ride_time"].num, rel=0.01)


def test_circulating_carriers_run_exactly_their_spacing_apart_and_shuttles_have_none(hochzeiger: Session) -> None:
    """Regression: the simulator spread a rounded carrier count round the loop, so its carriers ran another spacing.

    One carrier leaves the bottom station every headway, so at the line speed they run the state's spacing apart.
    """
    ropes, lifts = _ropes_and_lifts(s=hochzeiger)
    for lift in lifts:
        headway, spacing = ropes[lift["id"].text]["headway"], lift["stats"]["carrier_spacing"]
        assert headway.is_null == spacing.is_null
        speed = LINE_SPEED_M_S[LiftType(lift["type"].text)]
        assert headway.is_null or headway.num * speed == pytest.approx(spacing.num)


def test_a_trams_cabins_wait_its_design_dwell_in_its_capacity_and_its_rope_and_only_a_shuttle_waits(
    hochzeiger: Session,
) -> None:
    """Regression: the tram dwell was learned; its cabins wait exactly the design dwell, 60 s, in each station.

    The same dwell sizes the tram's capacity, one 100-person cabin per ride plus dwell, and stands in its rope data.
    """
    assert pytest.approx(60.0) == TRAM_DWELL_S
    lid = next(k for k, x in sorted(hochzeiger.model.lifts.items()) if x.lift_type == LiftType.CHAIRLIFT)
    out = call(session=hochzeiger, method="change_lift_type", args={"lift_id": lid, "type": "aerial_tram"}, buf=None)
    assert "state" in out, out.value
    ropes, lifts = _ropes_and_lifts(s=hochzeiger)
    for lift in lifts:
        rope = ropes[lift["id"].text]
        assert rope["dwell"].is_null == (not rope["headway"].is_null)
    assert ropes[lid]["dwell"].num == TRAM_DWELL_S
    ride = hochzeiger.der().lifts[lid].geo.ride_time
    q = 3600.0 * CARRIER_PERSONS[LiftType.AERIAL_TRAM] / (ride + TRAM_DWELL_S)
    tram = next(x for x in lifts if x["id"].text == lid)
    assert tram["stats"]["capacity"].num == pytest.approx(100.0 * math.floor(q / 100.0 + 0.5))


def test_a_tram_seats_the_cabin_its_panel_shows_and_its_capacity_is_never_set(hochzeiger: Session) -> None:
    """Regression: the rope seated another cabin than the panel showed; a placed tram carries 100 per cabin."""
    b = hochzeiger.win().bounds()
    a = [b.west + 0.3 * (b.east - b.west), b.south + 0.3 * (b.north - b.south)]
    top = [a[0], a[1] + 0.012]
    placed = call(session=hochzeiger, method="place_lift", args={"a": top, "b": a, "type": "aerial_tram"}, buf=None)
    lid = placed["lift_id"].text
    out = call(
        session=hochzeiger,
        method="edit",
        args={
            "object_id": lid,
            "name": "Tram",
            "difficulty": None,
            "capacity": 2400,
            "persons": None,
            "rides_down": None,
        },
        buf=None,
    )
    assert out["refused"]["reason"].text == RefusalReason.TRAM_CAPACITY.value
    cabin = next(x for x in out["state"]["lifts"] if x["id"].text == lid)["stats"]["persons"].num
    assert cabin == CARRIER_PERSONS[LiftType.AERIAL_TRAM]
    ropes = call(session=hochzeiger, method="ski_signs", args={"water": []}, buf=None)["ropes"]
    assert ropes[lid]["persons"].num == cabin


def test_a_tram_cabin_floats_as_high_over_its_hall_as_a_gondola_cabin_over_its_hood_platform(
    hochzeiger: Session,
) -> None:
    """Owner rule: a chair's and a cabin's rod is 3 m, so they board above the platform, and a tram's rope rises along.

    The ropes hand every lift's hang below its rope to the simulator, and a tram's station height less its cabin's hang
    is the height a gondola cabin's floor and a chair's point stand above their platform.
    """
    b = hochzeiger.win().bounds()
    a = [b.west + 0.3 * (b.east - b.west), b.south + 0.3 * (b.north - b.south)]
    call(
        session=hochzeiger,
        method="place_lift",
        args={"a": [a[0], a[1] + 0.012], "b": a, "type": "aerial_tram"},
        buf=None,
    )
    heights = decoded(text=json.dumps(hochzeiger.state()), where="state")["station_heights"]
    ropes, lifts = _ropes_and_lifts(s=hochzeiger)
    floors: dict[LiftType, float] = {}
    for lift in lifts:
        kind = LiftType(lift["type"].text)
        hang = ropes[lift["id"].text]["hang"].num
        assert hang == CARRIER_HANG_M[kind]
        floors[kind] = heights[kind.value].num - hang
    assert {LiftType.CHAIRLIFT, LiftType.GONDOLA, LiftType.AERIAL_TRAM} <= set(floors)
    gap = floors[LiftType.GONDOLA]
    assert gap > 0
    assert floors[LiftType.CHAIRLIFT] == gap
    assert floors[LiftType.AERIAL_TRAM] == pytest.approx(gap)


def test_a_rope_leaves_each_station_level_to_its_exit_tower_and_a_tram_runs_on_its_cable(
    hochzeiger: Session,
) -> None:
    """A surface lift's, chairlift's or gondola's rope runs at its station's rope height out to an exit tower.

    The tower stands the exit-tower distance beyond the station front and holds the level rope on its head; beyond the
    first pylon the rope is the planner's cable. An aerial tram's rope is the cable throughout.
    """
    ropes, lifts = _ropes_and_lifts(s=hochzeiger)
    levelled = 0
    for lift in lifts:
        rope = ropes[lift["id"].text]
        along, z = rope["along"].floats, rope["cable"].floats[:, 2]
        kind, exits = LiftType(lift["type"].text), rope["exit_along"].floats
        towers = np.asarray([row.floats for row in rope["exit_towers"].items]).reshape(-1, 4)
        on_cable = np.allclose(np.interp(lift["along"].floats, along, z), lift["cable"].floats[:, 2], atol=0.06)
        if kind in LEVEL_EXIT and exits.size > 0:
            levelled += 1
            reach = STATION_PLAN[kind].front + EXIT_TOWER_M
            assert np.allclose(exits, [reach, along[-1] - reach], atol=0.06)
            assert np.allclose(z[along <= exits[0]], z[0], atol=0.01)
            assert np.allclose(z[along >= exits[1]], z[-1], atol=0.01)
            assert np.allclose(towers[:, 3], [z[0], z[-1]], atol=0.01)
            assert np.all(towers[:, 2] < towers[:, 3])
        elif kind == LiftType.AERIAL_TRAM:
            assert exits.size == 0
            assert on_cable
        elif kind in LEVEL_EXIT:
            assert on_cable
        else:
            msg = "unreachable: a lift type outside the table"
            raise ValueError(msg)
    assert levelled > 0


def test_no_two_stations_overlap_where_the_planner_builds_their_lifts(hochzeiger: Session) -> None:
    """The planner moves every station sideways or forward from its node, its lift built from there, clear of others."""
    derived = hochzeiger.der()
    frame = lifts_frame(geos={k: info.geo for k, info in derived.lifts.items()})
    boxes = {
        (lift_id, top): station_plan(geo=info.geo, top=top, frame=frame)
        for lift_id, info in derived.lifts.items()
        for top in (False, True)
    }
    for key, mine in boxes.items():
        assert not any(plans_overlap(a=mine, b=box) for other, box in boxes.items() if other != key)


def _place(*, s: Session, ends: F64, kind: LiftType) -> str:
    """Place a lift between two points (lon, lat) and return its id."""
    a, b = ends.tolist()
    return call(session=s, method="place_lift", args={"a": a, "b": b, "type": kind}, buf=None)["lift_id"].text


def _over_plan(*, geo: LiftGeometry, plan: F64, frame: LocalFrame) -> tuple[F64, NDArray[np.bool_]]:
    """A lift's line every metre, and which of its points lie over a station's plan (its corners in a frame)."""
    s = np.arange(0.0, geo.length, 1.0)
    rel = frame.xy_of(lonlat=np.column_stack([np.interp(s, geo.along, geo.cable[:, k]) for k in (0, 1)])) - plan[0]
    inside = np.ones(s.size, dtype=np.bool_)
    for corner in (1, 2):
        axis = plan[corner] - plan[0]
        t = rel @ axis / (axis @ axis)
        inside &= (t >= 0.0) & (t <= 1.0)
    return s, inside


def test_a_cable_clears_the_top_of_another_lifts_station_it_crosses(hochzeiger: Session) -> None:
    """Owner rule: beyond its stations' boxes a cable keeps its clearance above every other lift's station it crosses.

    Regression: a chairlift's cable ran through the station of a lift it crossed, the Nachtweidebahn at Ischgl. Both of
    the gondola's clicks lie clear of every slope, so its line runs over the chairlift's bottom station.
    """
    b = hochzeiger.win().bounds()
    frame = frame_for(lonlat=np.asarray([[b.west + 0.4 * (b.east - b.west), b.south + 0.4 * (b.north - b.south)]]))
    under = _place(
        s=hochzeiger, ends=frame.lonlat_of(xy=np.asarray([[0.0, 0.0], [0.0, 700.0]])), kind=LiftType.CHAIRLIFT
    )
    xy = frame.xy_of(lonlat=hochzeiger.der().lifts[under].geo.bottom[None, :2])[0]
    over = _place(
        s=hochzeiger,
        ends=frame.lonlat_of(xy=xy + np.asarray([[-600.0, 40.0], [600.0, -40.0]])),
        kind=LiftType.GONDOLA,
    )
    station, geo = hochzeiger.der().lifts[under], hochzeiger.der().lifts[over].geo
    s, inside = _over_plan(geo=geo, plan=station_plan(geo=station.geo, top=False, frame=frame), frame=frame)
    beyond = (s > geo.boxes[0]) & (s < geo.length - geo.boxes[1])
    assert np.any(inside & beyond)
    assert geo.strict
    top = station.levels[0] + STATION_PLAN[station.geo.lift_type].top
    cable = np.interp(s, geo.along, geo.cable[:, 2])
    assert np.all(cable[inside & beyond] >= top + LIFT_PARAMS[geo.lift_type].clearance - 0.01)


def _every_fork_matters(*, choice: Choice, ground: Ground, hubs: HubRules) -> bool:
    """Every fork's choice taken to matter, so every fork's sign stands and its placement is judged."""
    del choice, ground, hubs
    return True


def test_no_sign_of_ischgl_stands_on_any_slopes_belt(ischgl: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    """Owner rule: a signpost stands in its fork at the pistes' edges and never on a run.

    Regression (Ischgl, Greitspitz): judged only against the junction's own runs, 7 of 122 signs stood 1 to 19 m inside
    another slope's belt, 17.5 m inside run 70 and 19 m inside the Salaaser Kopf run. Every fork's sign is judged, each
    fork's choice taken to matter.
    """
    monkeypatch.setattr("skicore.ski.matters", _every_fork_matters)
    signs = _junction_signs(s=ischgl)
    m, d = ischgl.model, ischgl.der()
    frame = frame_for(lonlat=d.graph.lonlat)
    feet = frame.xy_of(lonlat=np.asarray([signs[n]["at"].floats[:2] for n in sorted(signs.keys())]))
    assert len(feet) > 100, "Ischgl has its signs"
    for sid, slope in m.slopes.items():
        xy, width = frame.xy_of(lonlat=slope.coords), d.slopes[sid].width
        start, step = xy[:-1], np.diff(xy, axis=0)
        rel = feet[:, None, :] - start[None]
        t = np.clip(np.einsum("psc,sc->ps", rel, step) / np.maximum(np.einsum("sc,sc->s", step, step), 1e-9), 0, 1)
        gap = np.hypot(*np.moveaxis(rel - t[..., None] * step, -1, 0))
        half = (width[:-1] + t * (width[1:] - width[:-1])) / 2.0
        # The foot is sent to the protocol's decimals of a degree, about a centimetre.
        assert np.all(gap > half - METRES_PER_DEG * 10.0**-ROPE_LONLAT_DECIMALS), (sid, slope.name)


def test_a_detached_carrier_changes_speed_inside_its_station_between_the_round_pillar_and_the_front(
    hochzeiger: Session,
) -> None:
    """Owner rule: a chair and a gondola cabin change to the line speed inside the station, at one station speed.

    Both pass their stations at about 1 m/s (Wikipedia Detachable chairlift) from the line's end to the hood's round
    pillar, between half and two thirds of the way from the station's back to its front, and change to the line speed
    between the pillar and the front.

    Regression (Sölden, Seiterkar): a chair sped up only once it had left its hood, and a gondola cabin crept through
    its station at a quarter of a chair's speed.
    """
    ropes, lifts = _ropes_and_lifts(s=hochzeiger)
    seen = set()
    for lift in lifts:
        rope, kind = ropes[lift["id"].text], LiftType(lift["type"].text)
        seen.add(kind)
        pillar, front = rope["speed_change"].floats
        if kind in {LiftType.CHAIRLIFT, LiftType.GONDOLA, LiftType.THREE_S}:
            # A detached carrier changes speed along its hood, a 3S lift's inside its hall.
            back, ahead = rope["hood"]["back"].num, rope["hood"]["front"].num
            assert rope["station_speed"].num == pytest.approx(1.0)
            assert rope["speed"].num > rope["station_speed"].num
            assert front == pytest.approx(ahead)
            assert 1.0 / 2.0 <= (back + pillar) / (back + ahead) <= 2.0 / 3.0
        elif kind in {LiftType.SURFACE_LIFT, LiftType.AERIAL_TRAM}:
            assert rope["station_speed"].num == pytest.approx(rope["speed"].num)
            assert (pillar, front) == (0.0, 0.0)
            assert rope["hood"].is_null
        else:
            assert_never(kind)
    assert {LiftType.CHAIRLIFT, LiftType.GONDOLA} <= seen


def _bends(*, rope: J, at: F64) -> F64:
    """The rise of a sampled rope's slope across points along it, read a metre either side."""
    along, z = rope["along"].floats, rope["cable"].floats[:, 2]
    head = np.interp(at, along, z)
    return np.asarray((np.interp(at + 1.0, along, z) - head) - (head - np.interp(at - 1.0, along, z)))


def test_every_tower_holds_its_rope_by_the_sign_of_its_bend_a_compression_tower_where_the_rope_bends_up(
    ischgl: Session,
) -> None:
    """A rope bending up over a head is held down from above; bending down it rests on it.

    Regression: every head held its rope from below, though a gondola's rope bends up over a pylon in a hollow, the
    Fimbabahn II's (the Pardatschgratbahn's before it imported as a 3S lift on three lattice towers, all of them
    bending its rope down). A level rope rising from a bottom exit tower is held down there.
    """
    ropes, lifts = _ropes_and_lifts(s=ischgl)
    bottoms: list[str] = []
    for lift in lifts:
        rope = ropes[lift["id"].text]
        pylon_holds = [x.text for x in rope["pylon_holds"].items]
        exit_holds = [x.text for x in rope["exit_holds"].items]
        assert len(pylon_holds) == len(lift["pylons"].items)
        assert len(exit_holds) == len(rope["exit_towers"].items)
        bottoms.extend(exit_holds[:1])
        at = np.concatenate((lift["pylon_along"].floats, rope["exit_along"].floats))
        # The sampled rope, to a centimetre a point, reads the bend's sign where it bends by more than a few percent.
        bends = zip(pylon_holds + exit_holds, _bends(rope=rope, at=at).tolist(), strict=True)
        clear = [(hold, bend) for hold, bend in bends if abs(bend) > 0.05]
        assert all((hold == "compression") == (bend > 0.0) for hold, bend in clear), lift["name"].text
        assert all((hold == "support") == (bend < 0.0) for hold, bend in clear), lift["name"].text
    fimba = next(x for x in lifts if x["name"].text == "Fimbabahn II")
    assert "compression" in [x.text for x in ropes[fimba["id"].text]["pylon_holds"].items]
    assert bottoms.count("compression") > len(bottoms) / 2


def _slope_ways(*, nodes: J, node: str, frame: LocalFrame) -> list[tuple[float, float]]:
    """The length of each slope way out of a node and its half width at the node, m."""
    ways = [w for w in nodes[node]["ways"].items if w["kind"].text == "slope"]
    lines = [frame.xy_of(lonlat=np.asarray([p.floats[:2] for p in w["coords"].items])) for w in ways]
    return [
        (float(np.sum(np.hypot(*np.diff(xy, axis=0).T))), w["width"].floats.item(0) / 2.0)
        for w, xy in zip(ways, lines, strict=True)
    ]


def test_a_fork_whose_slope_ends_before_its_runs_part_gets_its_sign_where_they_part_beyond(
    ischgl: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (Ischgl): where two runs part, one left the junction for 4 m only and the fork got no sign.

    The fork was sought no farther than the shorter slope; each run now leads on along the straightest slope from its
    end, and the sign stands where they part, beyond that slope's end. The forks are found by their geometry, every
    fork with a slope that ends within its own half width of the junction, on the junction's own snow, as the
    generated run names they were once found by change with the design's naming.
    """
    monkeypatch.setattr("skicore.ski._one_per_fork", lambda *, signs: signs)
    monkeypatch.setattr("skicore.ski.matters", _every_fork_matters)
    nodes, signs = _signs(s=ischgl), _junction_signs(s=ischgl)
    frame = frame_for(lonlat=ischgl.der().graph.lonlat)
    ways = {node: _slope_ways(nodes=nodes, node=node, frame=frame) for node in sorted(_forks(s=ischgl))}
    short = {
        node: min(length for length, half in out if length < half)
        for node, out in ways.items()
        if any(length < half for length, half in out)
    }
    assert short, "Ischgl has forks with a slope that ends on the junction's own snow"
    for node, length in short.items():
        at = frame.xy_of(lonlat=np.asarray([nodes[node]["at"].floats[:2], signs[node]["at"].floats[:2]]))
        assert float(np.hypot(*(at[1] - at[0]))) > length, node


def _depths(*, points: F64, xy: F64, width: F64) -> F64:
    """How deep each point lies inside a slope's belt, m: its half width there less its distance from the line."""
    start, step = xy[:-1], np.diff(xy, axis=0)
    rel = points[:, None, :] - start[None]
    t = np.clip(np.einsum("psc,sc->ps", rel, step) / np.maximum(np.einsum("sc,sc->s", step, step), 1e-9), 0, 1)
    gap = np.hypot(*np.moveaxis(rel - t[..., None] * step, -1, 0))
    return np.asarray(np.max((width[:-1] + t * (width[1:] - width[:-1])) / 2.0 - gap, axis=1))


def _deepest(*, s: Session, points: F64, but: str | None) -> F64:
    """How deep each point lies inside the belt of any slope but one, m, in the graph's frame; negative outside all."""
    m, d = s.model, s.der()
    frame = frame_for(lonlat=d.graph.lonlat)
    lo, hi = points.min(axis=0, initial=np.inf), points.max(axis=0, initial=-np.inf)
    lines = [(frame.xy_of(lonlat=m.slopes[k].coords), d.slopes[k].width) for k in m.slopes if k != but]
    near = [
        (xy, w) for xy, w in lines if np.all(xy.min(axis=0) - w.max() <= hi) and np.all(xy.max(axis=0) + w.max() >= lo)
    ]
    return np.asarray(
        np.max([np.full(len(points), -np.inf)] + [_depths(points=points, xy=xy, width=w) for xy, w in near], axis=0)
    )


def _forks(*, s: Session) -> set[str]:
    """Every node where slopes leave towards different nodes, as the guest's ways out of it name them."""
    nodes = _signs(s=s)
    named = sorted(nodes.keys())
    ends = {n: {w["to"].text for w in nodes[n]["ways"].items if w["kind"].text == "slope"} for n in named}
    return {n for n, to in ends.items() if len(to) > 1}


def _feet(*, s: Session, signs: J) -> F64:
    """Every sign's foot in the graph's frame, in node order, m."""
    frame = frame_for(lonlat=s.der().graph.lonlat)
    return frame.xy_of(lonlat=np.asarray([signs[n]["at"].floats[:2] for n in sorted(signs.keys())]))


@pytest.mark.parametrize("resort", ["hochzeiger", "ischgl"])
def test_every_fork_whose_choice_matters_has_a_sign_that_stands_on_no_slope_and_in_no_station_plan(
    resort: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner rule (Ischgl): every fork whose choice matters has its sign, never on a run; signs too close still merge.

    Regression: 9 of 152 Ischgl forks and 2 of 48 Hochzeiger forks got no sign, where the branches never part (Alp
    Bella and run 76, the two Samnaun Dorf to Ravaisch runs) or the snow between them is always another slope's. Each
    fork's choice is taken to matter here, so every fork's sign is judged.
    """
    s = request.getfixturevalue(resort)
    assert set(_junction_signs(s=s).keys()) < _forks(s=s), "only forks whose choice matters keep a sign"
    monkeypatch.setattr("skicore.ski.matters", _every_fork_matters)
    merged = _junction_signs(s=s)
    monkeypatch.setattr("skicore.ski._one_per_fork", lambda *, signs: signs)
    every = _junction_signs(s=s)
    forks = _forks(s=s)
    assert set(every.keys()) == forks, "every fork whose choice matters has its sign"
    assert set(merged.keys()) <= forks
    feet, kept = _feet(s=s, signs=every), _feet(s=s, signs=merged)
    # The foot is sent to the protocol's decimals of a degree, about a centimetre.
    assert float(np.max(_deepest(s=s, points=feet, but=None))) < METRES_PER_DEG * 10.0**-ROPE_LONLAT_DECIMALS
    d = s.der()
    frame = frame_for(lonlat=d.graph.lonlat)
    for info in d.lifts.values():
        for top in (False, True):
            corners = station_plan(geo=info.geo, top=top, frame=frame)
            rel, axes = feet - corners[0], (corners[1] - corners[0], corners[2] - corners[0])
            share = [np.einsum("pc,c->p", rel, a) / float(a @ a) for a in axes]
            assert not np.any((share[0] > 0) & (share[0] < 1) & (share[1] > 0) & (share[1] < 1)), info.name
    # A fork whose sign merged into another's shares that sign, standing within a piste width of it.
    widest = max(float(w.width.max()) for w in d.slopes.values())
    named = set(merged.keys())
    gone = np.asarray([n not in named for n in sorted(every.keys())])
    assert all(float(np.min(np.hypot(*(kept - foot).T))) <= widest for foot in feet[gone])


IDALP = "Idalp - Mittelstation Silvrettabahn A1"


def _forks_left_by(*, s: Session, runs: set[str]) -> list[str]:
    """Every fork that slopes of all these names leave, by node id."""
    nodes, names = _signs(s=s), {sid: info.name for sid, info in s.der().slopes.items()}
    leaving = {
        n: {names[w["id"].text] for w in nodes[n]["ways"].items if w["kind"].text == "slope"} for n in _forks(s=s)
    }
    return sorted(n for n, left in leaving.items() if runs <= left)


def test_a_sign_stands_at_every_fork_whose_choice_matters_and_at_no_other(ischgl: Session) -> None:
    """Owner rule (Ischgl): a sign stands where a wrong turn misses a lift or the two ways differ in difficulty.

    Kept: the Nachtweidebahn fork, where 2b leaves the run to the Silvrettabahn mid station; the forks of 7 and 7a and
    of Brand Run and 1a, as the Velilleckbahn and Fimbabahn I valley stations stand beyond the merge distance; the fork
    of the two Ischgl valley runs, where a wrong turn misses the Silvrettabahn I; and the fork where a red and a black
    1a part, a choice of difficulty. Removed: the Rauher Kopf stub, a few metres to the Gratbahn and back onto the
    Idalp, and the forks at the Fimbabahn II and Silvrettabahn II tops, pistes of one groomed area that all reach each
    other.
    """
    signs = set(_junction_signs(s=ischgl).keys())
    kept = [
        {"2b", IDALP},
        {"7", "7a"},
        {"Brand Run", "1a"},
        {"Mittelstation Silvrettabahn A1 - Ischgl", "Idalpe, Mittelstation Silvrettabahn A1 - Ischgl"},
    ]
    for runs in kept:
        forks = _forks_left_by(s=ischgl, runs=runs)
        assert len(forks) == 1, runs
        assert forks[0] in signs, runs
    stub = _forks_left_by(s=ischgl, runs={"Rauher Kopf Run", "6"})
    assert stub, "the Rauher Kopf stub leaves a fork"
    assert not set(stub) & signs
    tops = {x.name: x.top for x in ischgl.model.lifts.values()}
    tangle = {tops["Fimbabahn II"], tops["Silvrettabahn II"]}
    assert tangle <= _forks(s=ischgl)
    assert not tangle & signs
    nodes, d = _signs(s=ischgl), ischgl.der()
    choice = [
        n
        for n in _forks(s=ischgl)
        if {
            (d.slopes[w["id"].text].name, d.slopes[w["id"].text].run_class)
            for w in nodes[n]["ways"].items
            if w["kind"].text == "slope"
        }
        >= {("1a", RunClass.RED), ("1a", RunClass.BLACK)}
    ]
    assert choice, "a red and a black 1a part"
    assert set(choice) <= signs


def test_a_lift_whose_station_stands_within_the_merge_distance_of_the_fork_makes_no_sign(
    ischgl: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner rule (Ischgl): a wrong turn that misses a lift counts unless its boarding station stands at the fork.

    At the fork of the Rumsla-Egg Run and run 40 only the Piz Val Grondabahn makes the choice matter, its valley
    station farther from the fork than the learned merge distance and nearer than the link distance: the fork keeps
    its sign. With the merge distance widened past that station, the same station stands at the fork and the sign
    goes; the two ways run on beyond the link distance either way.
    """
    fork = _forks_left_by(s=ischgl, runs={"Rumsla-Egg Run", "40"})
    assert len(fork) == 1
    g = ischgl.der().graph
    frame = frame_for(lonlat=g.lonlat)
    lift = next(x for x in ischgl.der().lifts.values() if x.name == "Piz Val Grondabahn")
    at = frame.xy_of(lonlat=g.lonlat[[g.index(node_id=fork[0])]])[0]
    away = float(np.hypot(*(station_plan(geo=lift.geo, top=False, frame=frame).mean(axis=0) - at)))
    hubs = ischgl.rules.hubs
    assert hubs.merge_m < away < hubs.link_m
    assert fork[0] in _junction_signs(s=ischgl)
    widened = replace(hubs, merge_m=(away + hubs.link_m) / 2.0)
    monkeypatch.setattr(ischgl, "rules", replace(ischgl.rules, hubs=widened))
    assert fork[0] not in _junction_signs(s=ischgl)


def test_every_sign_faces_the_skiers_arriving_down_a_run_into_its_fork(ischgl: Session) -> None:
    """Owner rule (Ischgl, Rauher Kopf): each sign faces the skiers arriving from above, never read looking back.

    Wherever runs arrive at a sign's fork, its reader looks within a quarter turn of the direction one of them arrives
    in over its last metres, so a skier coming down reads its boards.
    """
    nodes, signs = _signs(s=ischgl), _junction_signs(s=ischgl)
    frame = frame_for(lonlat=ischgl.der().graph.lonlat)
    ways = [w for n in sorted(nodes.keys()) for w in nodes[n]["ways"].items if w["kind"].text == "slope"]
    ends = [(w["to"].text, np.diff(frame.xy_of(lonlat=w["coords"].floats[-2:, :2]), axis=0)[0]) for w in ways]
    judged = 0
    for n in sorted(signs.keys()):
        heading = math.radians(signs[n]["heading"].num)
        face = np.asarray([math.sin(heading), math.cos(heading)])
        runs = [d for to, d in ends if to == n]
        assert not runs or max(float(face @ d) for d in runs) > 0.0, n
        judged += bool(runs)
    assert judged > len(signs) // 2, "most signs stand where runs arrive"


def _edge(*, s: Session, sid: str, at: F64, sense: float) -> F64:
    """The points of a slope's left (-1) or right (+1) edge, looking downhill, at distances along it, graph frame, m."""
    m, d = s.model, s.der()
    slope = m.slopes[sid]
    xy, arc = frame_for(lonlat=d.graph.lonlat).xy_of(lonlat=slope.coords), slope_arc(slope=slope)
    k = np.clip(np.searchsorted(arc, at, side="right") - 1, 0, len(arc) - 2)
    ahead = (xy[k + 1] - xy[k]) / np.hypot(*(xy[k + 1] - xy[k]).T)[:, None]
    half = np.interp(at, arc, d.slopes[sid].width)[:, None] / 2.0
    return np.asarray(points_at(xy=xy, arc=arc, at=at) + sense * half * np.column_stack((ahead[:, 1], -ahead[:, 0])))


@pytest.mark.parametrize("resort", ["hochzeiger", "ischgl"])
def test_piste_markers_stand_only_at_the_outer_edges_of_the_groomed_area(
    resort: str, request: pytest.FixtureRequest
) -> None:
    """Owner rule: a marker on another slope's belt is left out, so a merged piste is marked at its outer edges only.

    Regression (Ischgl, Pardatschgrat): two blue plates stood in the middle of a merged piste. Every stretch the
    planner sends lies off every other slope's belt, and every place of an edge clearly off them lies on a stretch.
    """
    s = request.getfixturevalue(resort)
    markers = call(session=s, method="ski_signs", args={"water": []}, buf=None)["markers"]
    m = s.model
    assert set(markers.keys()) == set(m.slopes)
    inside = 0
    for sid in sorted(m.slopes):
        length = float(slope_arc(slope=m.slopes[sid])[-1])
        for side, sense in (("left", -1.0), ("right", 1.0)):
            stretches = [r.floats for r in markers[sid][side].items]
            # Each stretch sampled just inside its ends, which lie on the planner's free places.
            inner = [np.append(np.arange(a + 0.05, b - 0.05, 2.0), b - 0.05) for a, b in stretches]
            depths = [_deepest(s=s, points=_edge(s=s, sid=sid, at=at, sense=sense), but=sid) for at in inner]
            assert max((float(x.max()) for x in depths), default=-math.inf) < 0.01, (sid, m.slopes[sid].name, side)
            # A place clearly off them, and so a metre either way along the edge, lies on a stretch; at a vertex the
            # edge swings round the bend, so places that near one are judged by the stretches' own test above only.
            arc = slope_arc(slope=m.slopes[sid])
            every = np.arange(0.0, length, 5.0)
            every = every[np.min(np.abs(every[:, None] - arc[None, :]), axis=1) > 2.0]
            near = [np.clip(every + shift, 0.0, length) for shift in np.arange(-1.0, 1.01, 0.25)]
            deep = [_deepest(s=s, points=_edge(s=s, sid=sid, at=at, sense=sense), but=sid) for at in near]
            free = np.all(np.asarray(deep) < -0.5, axis=0)
            covered = np.zeros(every.size, dtype=np.bool_)
            for a, b in stretches:
                covered |= (every >= a - 1.0) & (every <= b + 1.0)
            assert np.all(covered[free]), (sid, m.slopes[sid].name, side)
            inside += int(np.sum(~free))
    assert inside > 0, "slopes merge or run side by side somewhere, where markers are left out"


def test_every_rope_carries_its_types_clearance_for_the_tree_lane(hochzeiger: Session) -> None:
    """Owner rule: trees give way in every lift's lane, its carriers' width plus its type's clearance either side."""
    ropes, lifts = _ropes_and_lifts(s=hochzeiger)
    for lift in lifts:
        clearance = ropes[lift["id"].text]["clearance"].num
        assert clearance == LIFT_PARAMS[LiftType(lift["type"].text)].clearance
