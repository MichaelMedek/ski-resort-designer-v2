# Copyright (c) 2026 Michael Medek
"""Automatic extension and resort connection on the fixture resorts (one extension per module, shared)."""

from dataclasses import replace
from typing import assert_never

import numpy as np
import pytest
from conftest import J, call, load_area, load_window, loaded_session

from skicore import edits
from skicore.api import Session
from skicore.areas import validate
from skicore.capacity import lift_capacity
from skicore.constants import (
    DEM_CELL_ARCSEC,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    MERGE_SPAN_MAX_M,
    OPPOSITE_ANGLE_DEG,
)
from skicore.derive import new_cache
from skicore.errors import Refusal
from skicore.fields import plan_grid
from skicore.geo import (
    LocalFrame,
    frame_for,
    points_in_polygon,
    polyline_inside_polygon,
    segment_distances,
    segment_inside_polygon,
    side_by_side_opposite,
)
from skicore.graph import build_graph, scc_labels, skiable_labels
from skicore.kinds import GENERATABLE, CapacityBasis, LiftOrigin, LiftType, RefusalReason, Stage
from skicore.lifts import LiftLine, Lines, build, measure_lines
from skicore.model import Model, Node
from skicore.polyline import measure
from skicore.progress import Recorder
from skicore.propose import (
    Ctx,
    Proposal,
    System,
    admit,
    depends,
    design_networks,
    gate_run,
    generated_capacity,
    generated_lift,
    lasso_networks,
    lift_id,
    network,
    networks_kept,
    node_of,
    preferred_masks,
    preferred_types,
    quota_ok,
    reaches_network,
    retyped,
    scc_gate,
    score,
    snapped_run,
    working_model,
)
from skicore.router import RoutedRun
from skicore.rules import Rules, generated_share
from skicore.terrain import DemWindow


def lasso_of(*, name: str, shrink: float) -> list[list[float]]:
    b = load_window(name=name).bounds()
    dx, dy = (b.east - b.west) * shrink, (b.north - b.south) * shrink
    return [
        [b.west + dx, b.south + dy],
        [b.east - dx, b.south + dy],
        [b.east - dx, b.north - dy],
        [b.west + dx, b.north - dy],
    ]


@pytest.fixture(scope="module")
def extended(rules_text: str) -> tuple[Session, J, list[list[float]], Recorder]:
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    rec = Recorder(events=[])
    s.progress = rec
    lasso = lasso_of(name="hochzeiger", shrink=0.10)
    return s, call(session=s, method="extend", args={"lasso": lasso}, buf=None), lasso, rec


def test_every_generated_element_lies_strictly_inside_the_lasso(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    _, out, lasso, _ = extended
    assert out["state"]["proposals"]
    assert_inside(out=out, lasso=lasso)


def assert_inside(*, out: J, lasso: list[list[float]]) -> None:
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    poly = frame.xy_of(lonlat=np.asarray(lasso, dtype=np.float64))
    for p in out["state"]["proposals"]:
        for sl in p["slopes"]:
            line = frame.xy_of(lonlat=sl["coords"].floats[:, :2])
            assert polyline_inside_polygon(line_xy=line, polygon_xy=poly), sl["id"].value
        for lift in p["lifts"]:
            ends = frame.xy_of(lonlat=lift["cable"].floats[[0, -1], :2])
            assert segment_inside_polygon(a=ends[0], b=ends[1], polygon_xy=poly), lift["id"].value


def test_generated_lifts_are_typical_real_types_within_the_quota(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, out, _, _ = extended
    types = [lift["type"].text for p in out["state"]["proposals"] for lift in p["lifts"]]
    assert set(types) <= {t.value for t in GENERATABLE}
    assert LiftType.SURFACE_LIFT.value not in types
    for p in out["state"]["proposals"]:
        for lift in p["lifts"]:
            assert lift["warnings"].value == []  # inside p1-p99 of real lifts of its type, with a strict layout
    for t in GENERATABLE:
        # The learned mix within one lift (the documented bar), whatever the terrain favours.
        assert types.count(t.value) <= generated_share(rules=s.rules, lift_type=t) * len(types) + 1


def test_extension_progress_is_monotonic_and_ends_at_its_total(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    _, _, _, rec = extended
    rounds = [e for e in rec.events if e[0] == Stage.ROUNDS]
    assert rounds
    assert rounds[-1][1] == rounds[-1][2]
    assert [e[1] for e in rounds] == sorted(e[1] for e in rounds)


def test_accepting_respects_dependencies_and_is_one_undo_step(
    rules_text: str, extended: tuple[Session, J, list[list[float]], Recorder]
) -> None:
    _, _, lasso, _ = extended
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out2 = call(session=s, method="extend", args={"lasso": lasso}, buf=None)
    props = out2["state"]["proposals"]
    dependent = [p for p in props if p["depends_on"]]
    if dependent:
        assert (
            call(session=s, method="accept", args={"proposal_ids": [dependent[0]["id"].text]}, buf=None)["refused"][
                "reason"
            ].text
            == "proposal_depends"
        )
    before = len(s.model.lifts)
    depth = len(s.undo_stack)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in props]}, buf=None)
    assert len(s.model.lifts) > before
    assert len(s.undo_stack) == depth + 1
    call(session=s, method="undo", args={}, buf=None)
    assert len(s.model.lifts) == before


def test_every_accepted_system_is_in_the_core(
    rules_text: str, extended: tuple[Session, J, list[list[float]], Recorder]
) -> None:
    _, _, lasso, _ = extended
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    before = set(s.model.lifts)
    out = call(session=s, method="extend", args={"lasso": lasso}, buf=None)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    d = s.der()
    labels = scc_labels(graph=d.graph)
    core = int(np.argmax(np.bincount(labels)))
    for lid, x in s.model.lifts.items():
        if lid not in before:
            assert labels[d.graph.index(node_id=x.bottom)] == core
            assert labels[d.graph.index(node_id=x.top)] == core


def test_a_lasso_without_room_has_no_valid_extension(hochzeiger: Session) -> None:
    node = next(iter(hochzeiger.model.nodes.values()))
    d = 0.0008
    tiny = [
        [node.lon - d, node.lat - d],
        [node.lon + d, node.lat - d],
        [node.lon + d, node.lat + d],
        [node.lon - d, node.lat + d],
    ]
    before = hochzeiger.state()
    assert (
        call(session=hochzeiger, method="extend", args={"lasso": tiny}, buf=None)["refused"]["reason"].text
        == "no_valid_extension"
    )
    assert hochzeiger.state() == before


def test_a_connect_lasso_over_two_resorts_joins_every_network_it_touches_by_slopes(rules_text: str) -> None:
    """The owner's rule: the networks a connect lasso holds end as one a skier crosses without riding a lift down."""
    s = loaded_session(
        rules_text=rules_text,
        areas=[load_area(name="lermoos"), load_area(name="biberwier")],
        win=load_window(name="pair"),
    )
    lasso = lasso_of(name="pair", shrink=0.15)
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    poly = frame.xy_of(lonlat=np.asarray(lasso, dtype=np.float64))

    def touched() -> set[int]:
        g = build_graph(model=s.model, window=s.win(), rules=s.rules)
        labels = skiable_labels(graph=g)
        with_lift = {
            int(labels[g.index(node_id=x.bottom)])
            for x in s.model.lifts.values()
            if labels[g.index(node_id=x.bottom)] == labels[g.index(node_id=x.top)]
        }
        ids = g.node_ids[: g.n_model]
        ll = np.asarray([s.model.nodes[k].lonlat for k in ids], dtype=np.float64)
        inside = points_in_polygon(points_xy=frame.xy_of(lonlat=ll), polygon_xy=poly)
        return {int(labels[i]) for i in range(len(ids)) if inside[i]} & with_lift

    assert len(touched()) >= 2
    out = call(session=s, method="connect", args={"lasso": lasso}, buf=None)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    assert len(touched()) == 1


def test_a_connect_lasso_over_one_resort_has_nothing_to_connect(hochzeiger: Session) -> None:
    b = hochzeiger.win().bounds()
    w, e = b.west + 0.2 * (b.east - b.west), b.west + 0.8 * (b.east - b.west)
    so, n = b.south + 0.2 * (b.north - b.south), b.south + 0.8 * (b.north - b.south)
    before = hochzeiger.state()
    out = call(session=hochzeiger, method="connect", args={"lasso": [[w, so], [e, so], [e, n], [w, n]]}, buf=None)
    assert out["refused"]["reason"].text == "nothing_to_connect"
    assert hochzeiger.state() == before


def pair_session(*, rules_text: str) -> Session:
    return loaded_session(
        rules_text=rules_text,
        areas=[load_area(name="lermoos"), load_area(name="biberwier")],
        win=load_window(name="pair"),
    )


@pytest.fixture(scope="module")
def connected(rules_text: str) -> tuple[Session, J, list[list[float]]]:
    s = pair_session(rules_text=rules_text)
    lasso = lasso_of(name="pair", shrink=0.15)
    return s, call(session=s, method="connect", args={"lasso": lasso}, buf=None), lasso


def closest_stations(*, s: Session) -> tuple[tuple[float, float], tuple[float, float]]:
    """The closest pair of stations of the two fixture resorts, Lermoos first."""
    ends: list[list[tuple[float, float]]] = []
    for name in ("lermoos", "biberwier"):
        own = {x.source_id for x in validate(geojson=load_area(name=name)).lifts}
        stations = [n for x in s.model.lifts.values() if x.source_id in own for n in (x.bottom, x.top)]
        ends.append([(s.model.nodes[n].lon, s.model.nodes[n].lat) for n in stations])
    pairs = [(p, q) for p in ends[0] for q in ends[1]]
    frame = LocalFrame(lon0=pairs[0][0][0], lat0=pairs[0][0][1])

    def gap(pq: tuple[tuple[float, float], tuple[float, float]]) -> float:
        xy = frame.xy_of(lonlat=np.asarray(pq, dtype=np.float64))
        return float(np.hypot(xy.item(0, 0) - xy.item(1, 0), xy.item(0, 1) - xy.item(1, 1)))

    return min(pairs, key=gap)


def box_around(*, a: tuple[float, float], b: tuple[float, float], pad: float) -> list[list[float]]:
    w, e = min(a[0], b[0]) - pad, max(a[0], b[0]) + pad
    so, n = min(a[1], b[1]) - pad, max(a[1], b[1]) + pad
    return [[w, so], [e, so], [e, n], [w, n]]


def test_a_connect_lasso_too_tight_for_any_lift_is_refused_and_changes_nothing(rules_text: str) -> None:
    """Regression: a lasso where no station pair passes the lift rules must refuse, never raise."""
    s = pair_session(rules_text=rules_text)
    a, b = closest_stations(s=s)
    before = s.state()
    out = call(session=s, method="connect", args={"lasso": box_around(a=a, b=b, pad=0.0005)}, buf=None)
    assert out["refused"]["reason"].text in {"no_connection", "nothing_to_connect"}
    assert s.state() == before


def test_a_connect_lasso_over_part_of_each_network_joins_them(rules_text: str) -> None:
    """Regression: a part of a network beyond the lasso is not a network to join, so it never makes connect refuse."""
    s = pair_session(rules_text=rules_text)
    a, b = closest_stations(s=s)
    lasso = box_around(a=a, b=b, pad=0.015)
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    ll = np.asarray([x.lonlat for x in s.model.nodes.values()], dtype=np.float64)
    poly = frame.xy_of(lonlat=np.asarray(lasso, dtype=np.float64))
    inside = points_in_polygon(points_xy=frame.xy_of(lonlat=ll), polygon_xy=poly)
    assert inside.any()
    assert not inside.all()
    out = call(session=s, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out, out.value
    assert out["state"]["proposals"]


def hand_ctx(*, s: Session, lasso: list[list[float]], n_generated: dict[LiftType, int]) -> Ctx:
    """The extension context of a lasso, with the generated lifts admitted so far."""
    ll = np.asarray(lasso, dtype=np.float64)
    frame = frame_for(lonlat=ll)
    lasso_xy = frame.xy_of(lonlat=ll)
    networks = design_networks(model=s.model, window=s.win(), rules=s.rules)
    return Ctx(
        model=s.model,
        window=s.win(),
        rules=s.rules,
        frame=frame,
        lasso_xy=lasso_xy,
        pg=plan_grid(window=s.win(), frame=frame, lasso_xy=lasso_xy, rules=s.rules),
        cache=s.cache,
        proposals=[],
        n_generated=n_generated,
        routed={},
        anchors=lasso_networks(model=s.model, networks=networks, frame=frame, lasso_xy=lasso_xy),
        networks=networks,
    )


def test_the_hops_of_a_joining_chain_count_each_other_in_the_type_mix(
    connected: tuple[Session, J, list[list[float]]],
) -> None:
    """Regression: a joining lift takes the first type the mix admits counting the earlier hops of its chain.

    Else it takes the first fitting type with a layout; the mix never blocks a join.
    """
    s, out, lasso = connected
    assert "state" in out, out.value
    assert s.proposals
    n_generated = dict.fromkeys(GENERATABLE, 0)
    for p in s.proposals:
        ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict(n_generated))
        extra = dict.fromkeys(GENERATABLE, 0)
        for g in p.lifts:
            bottom, top = (node_of(nodes=p.nodes, model=s.model, ref=n) for n in (g.bottom, g.top))
            fit = preferred_types(ctx=ctx, bottom_ll=bottom.lonlat, top_ll=top.lonlat)
            admitted = [t for t in fit if quota_ok(ctx=ctx, lift_type=t, fitting=fit, extra=extra)]
            order = [*admitted, *(t for t in fit if t not in admitted)]
            built = [
                t
                for t in order
                if generated_lift(ctx=ctx, bottom_ll=bottom.lonlat, top_ll=top.lonlat, lift_type=t) is not None
            ]
            assert built
            assert g.geo.lift_type == built[0], (p.id, fit, admitted)
            extra[g.geo.lift_type] += 1
        for t in GENERATABLE:
            n_generated[t] += extra[t]


Line = tuple[tuple[float, float], tuple[float, float]]


def lift_lines(*, s: Session, out: J) -> tuple[list[Line], int]:
    """Every lift as (bottom, top) lon/lat, the model's first, then the proposed ones; and the model's count."""
    nodes = s.model.nodes
    lines = [
        ((nodes[x.bottom].lon, nodes[x.bottom].lat), (nodes[x.top].lon, nodes[x.top].lat))
        for x in s.model.lifts.values()
    ]
    n_real = len(lines)
    for p in out["state"]["proposals"]:
        for lift in p["lifts"]:
            cable = lift["cable"].floats
            lines.append(((cable.item(0, 0), cable.item(0, 1)), (cable.item(-1, 0), cable.item(-1, 1))))
    return lines, n_real


def assert_no_close_side_by_side(*, s: Session, out: J) -> None:
    """No proposed lift runs beside another lift closer than real lifts do, in either direction."""
    cal = s.rules.calibration
    frame = s.der().graph.frame
    lines, n_real = lift_lines(s=s, out=out)
    bottoms = frame.xy_of(lonlat=np.asarray([b for b, _ in lines], dtype=np.float64))
    tops = frame.xy_of(lonlat=np.asarray([t for _, t in lines], dtype=np.float64))
    for k in range(n_real, len(lines)):
        others = np.arange(len(lines)) != k
        b0, b1, a0, a1 = bottoms[others], tops[others], bottoms[k], tops[k]
        dist = segment_distances(a0=a0, a1=a1, b0=b0, b1=b1)
        against = side_by_side_opposite(a0=a0, a1=a1, b0=b0, b1=b1, max_angle_deg=OPPOSITE_ANGLE_DEG)
        along = side_by_side_opposite(a0=a0, a1=a1, b0=b1, b1=b0, max_angle_deg=OPPOSITE_ANGLE_DEG)
        assert not (against & (dist < cal.ext_opposite_gap_m)).any(), k
        assert not (along & (dist < cal.ext_parallel_gap_m)).any(), k


def test_no_extended_lift_runs_beside_another_closer_than_real_lifts_do(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, out, _, _ = extended
    assert out["state"]["proposals"]
    assert_no_close_side_by_side(s=s, out=out)


def test_no_joining_lift_runs_beside_another_closer_than_real_lifts_do(
    connected: tuple[Session, J, list[list[float]]],
) -> None:
    s, out, _ = connected
    assert out["state"]["proposals"]
    assert_no_close_side_by_side(s=s, out=out)


def test_a_generated_lift_over_a_crest_is_refused_and_the_same_line_placed_by_hand_is_built(rules: Rules) -> None:
    """The climb rule binds only the planner: a hand-placed lift may cross a crest, a proposed one may not."""
    n = 60
    crest = 40
    cols = np.mgrid[0:n, 0:n][1]
    ridge = np.where(cols <= crest, 1000.0 + 25.0 * cols, 2000.0 - 25.0 * (cols - crest))
    win = DemWindow(values=ridge.astype(np.float32), row0=5000, col0=10000)
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (win.row0 + n / 2)) / 3600.0
    a, b = (np.asarray([(DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (win.col0 + j + 0.5)) / 3600.0, lat]) for j in (2, 55))
    generated = build(
        line=LiftLine(a=a, b=b, lift_type=LiftType.GONDOLA, origin=LiftOrigin.GENERATED), window=win, rules=rules
    )
    assert isinstance(generated, Refusal)
    assert generated.reason == RefusalReason.LINE_PROFILE
    placed = build(
        line=LiftLine(a=a, b=b, lift_type=LiftType.GONDOLA, origin=LiftOrigin.PLACED), window=win, rules=rules
    )
    assert not isinstance(placed, Refusal)


def test_a_snapped_generated_run_carries_the_measures_of_its_final_line(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: snapping moved a run's ends while its length, heights and grades stayed those of the routed line."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    p = s.proposals[0]
    r = p.runs[0]
    xy = ctx.frame.xy_of(lonlat=r.lonlat)
    moved = ctx.frame.lonlat_of(xy=(xy[:1, :] + xy[3:4, :]) / 2.0)[0, :]  # a start a few metres down the line
    start = Node(id="start", lon=moved.item(0), lat=moved.item(1), z=0.0)
    end = node_of(nodes=p.nodes, model=s.model, ref=r.end)
    gen = snapped_run(ctx=ctx, run=r.run, start=start, end=end)
    assert gen is not None
    assert np.array_equal(gen.lonlat[0, :], start.lonlat)
    assert np.array_equal(gen.lonlat[-1, :], end.lonlat)
    fresh = measure(
        window=ctx.window,
        frame=ctx.frame,
        xy=ctx.frame.xy_of(lonlat=gen.lonlat),
        gradient_h=s.rules.calibration.learn_gradient_m,
    )
    for name in ("length", "drop", "uphill", "steep100", "steep300", "sinuosity"):
        assert getattr(gen.run.m, name) == getattr(fresh, name), name
    for name in ("xy", "z", "grade", "steepness", "cross"):
        assert np.array_equal(getattr(gen.run.m, name), getattr(fresh, name)), name
    assert np.array_equal(gen.run.xy, fresh.xy)
    assert gen.run.m.length < r.run.m.length  # the start really moved


def test_every_proposed_run_ends_on_its_nodes_with_the_heights_of_its_final_line(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, _, _, _ = extended
    for p in s.proposals:
        for r in p.runs:
            for ref, k in ((r.start, 0), (r.end, -1)):
                node = node_of(nodes=p.nodes, model=s.model, ref=ref)
                assert np.array_equal(r.lonlat[k, :], node.lonlat), (p.id, ref)
            assert len(r.run.m.z) == len(r.lonlat)
            assert r.run.m.length == pytest.approx(float(np.sum(np.hypot(*np.diff(r.run.m.xy, axis=0).T))))


def test_a_retyped_system_carries_the_score_of_its_final_type(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: the quota retyped a system but it kept the score of its first type, pylons and vertical."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = network(ctx=ctx, model=working_model(base=s.model, proposals=[]))
    p = s.proposals[0]
    lift = p.lifts[0]
    ends = [node_of(nodes=p.nodes, model=s.model, ref=n).lonlat for n in (lift.bottom, lift.top)]
    fresh_xy = ctx.frame.xy_of(lonlat=ends[1][None, :])[0, :]
    others = [
        t
        for t in GENERATABLE
        if t != lift.geo.lift_type
        and generated_lift(ctx=ctx, bottom_ll=ends[0], top_ll=ends[1], lift_type=t) is not None
    ]
    assert others
    first = System(
        fresh_xy=fresh_xy,
        network_xy=ctx.frame.xy_of(lonlat=ends[0][None, :])[0, :],
        nodes=p.nodes,
        runs=p.runs,
        lift=lift,
        score=score(ctx=ctx, net=net, runs=list(p.runs), geo=lift.geo, fresh_xy=fresh_xy),
        fitting=(others[0],),  # the quota admits only this other type
    )
    typed = retyped(ctx=ctx, net=net, sys=first, extra=dict.fromkeys(GENERATABLE, 0), memo={})
    assert typed is not None
    assert typed.lift.geo.lift_type == others[0]
    assert typed.score == score(ctx=ctx, net=net, runs=list(p.runs), geo=typed.lift.geo, fresh_xy=fresh_xy)
    assert typed.score != first.score
    assert typed.lift.capacity == generated_capacity(geo=typed.lift.geo, rules=s.rules)


def first_merge_moving_a_kept_node(*, s: Session) -> tuple[Model, str, str]:
    """The first merge of two nearby nodes that moves the kept node, which has a slope the other node is not on."""
    model = s.model
    ids = sorted(model.nodes)
    xy = s.der().graph.frame.xy_of(lonlat=np.asarray([model.nodes[n].lonlat for n in ids]))
    for i, a in enumerate(ids):
        d = np.hypot(*(xy - xy[i]).T)
        for j in np.argsort(d).tolist()[1:6]:
            target, other = min(a, ids[j]), max(a, ids[j])
            if d.item(j) <= 0 or all(other in sl.nodes for sl in model.slopes.values() if target in sl.nodes):
                continue
            res = edits.merge_nodes(
                model=model,
                node_ids=[a, ids[j]],
                ctx=edits.EditContext(window=s.win(), rules=s.rules, cache=new_cache()),
            )
            if not isinstance(res, Refusal):
                return res, target, other
    msg = "no merge of two nearby nodes applies"
    raise AssertionError(msg)


def test_a_merge_that_moves_the_kept_node_moves_every_slope_attached_to_it(hochzeiger: Session) -> None:
    """Regression: a slope through the kept node whose chain did not change kept its old end beside the moved node."""
    merged, target, other = first_merge_moving_a_kept_node(s=hochzeiger)
    node = merged.nodes[target]
    assert other not in merged.nodes
    assert not np.array_equal(node.lonlat, hochzeiger.model.nodes[target].lonlat)
    touching = [sl for sl in merged.slopes.values() if target in sl.nodes]
    assert touching
    for sl in touching:
        k = sl.breaks[sl.nodes.index(target)]
        assert np.array_equal(sl.coords[k, :2], node.lonlat), sl.id
        assert sl.coords[k, 2] == node.z, sl.id
        assert all(seg[0, 2] > seg[-1, 2] for seg in edits.segments(slope=sl)), sl.id  # re-routed, still descending


def test_an_extension_whose_routes_reach_past_the_terrain_asks_for_it_and_changes_nothing(rules_text: str) -> None:
    """Regression: a route job's needs_window answer crashed the batch instead of asking for the terrain."""
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    before = s.state()
    out = call(session=s, method="extend", args={"lasso": lasso_of(name="hochzeiger", shrink=0.02)}, buf=None)
    assert "needs_window" in out
    assert s.state() == before
    assert not s.proposals


def test_the_run_gate_holds_the_final_line_to_the_routers_admission(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: the gate after snapping skipped the descent, uphill and steep300 checks the router applies."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    r = s.proposals[0].runs[0].run
    assert gate_run(ctx=ctx, run=r)
    back = measure(
        window=ctx.window, frame=ctx.frame, xy=r.xy[::-1].copy(), gradient_h=s.rules.calibration.learn_gradient_m
    )
    assert back.drop < 0
    # The same line skied the wrong way: length, sinuosity, band, cross-slope, label and lasso all pass unchanged.
    climbing = RoutedRun(routed_as=r.routed_as, label=r.label, xy=back.xy, m=back, deviation=r.deviation)
    assert not gate_run(ctx=ctx, run=climbing)


def test_a_merge_a_slope_cannot_descend_to_is_refused_and_changes_nothing(hochzeiger: Session) -> None:
    """Regression: a merge moved slope ends onto the merged node without re-routing, so a slope could climb."""
    s = hochzeiger
    model = s.model
    ids = sorted(model.nodes)
    xy = s.der().graph.frame.xy_of(lonlat=np.asarray([model.nodes[n].lonlat for n in ids]))
    at = {n: xy[i] for i, n in enumerate(ids)}

    def gap(a: str, b: str) -> float:
        return float(np.hypot(*(at[a] - at[b])))

    group: list[str] | None = None
    for sl in sorted(model.slopes.values(), key=lambda x: x.id):
        top, bottom = sl.nodes[0], sl.nodes[-1]
        drop = model.nodes[top].z - model.nodes[bottom].z
        # A node so far above the slope's top that the median of it and the bottom lies above the top too.
        above = [n for n in ids if n not in sl.nodes and model.nodes[n].z > model.nodes[top].z + drop]
        near = [n for n in above if gap(n, bottom) < MERGE_SPAN_MAX_M]
        if not near:
            continue
        pair = [bottom, min(near, key=lambda n: gap(n, bottom))]
        res = edits.merge_nodes(
            model=model, node_ids=pair, ctx=edits.EditContext(window=s.win(), rules=s.rules, cache=new_cache())
        )
        if isinstance(res, Refusal) and res.reason == RefusalReason.MERGE_NO_DESCENT:
            group = pair
            break
    assert group is not None
    before = s.state()
    out = call(session=s, method="merge_nodes", args={"node_ids": group}, buf=None)
    assert out["refused"]["reason"].text == "merge_no_descent"
    assert s.state() == before


def test_lasso_containment_excludes_the_boundary() -> None:
    """Regression: boundary endpoints, a vertex touching a segment and overlaps along an edge counted as inside."""
    square = np.asarray([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
    notch = np.asarray([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [50.0, 50.0], [0.0, 100.0]])

    def seg(
        polygon: np.ndarray[tuple[int, int], np.dtype[np.float64]], a: tuple[float, float], b: tuple[float, float]
    ) -> bool:
        return segment_inside_polygon(a=np.asarray(a), b=np.asarray(b), polygon_xy=polygon)

    assert seg(square, (10.0, 10.0), (90.0, 20.0))
    assert not seg(square, (0.0, 50.0), (50.0, 50.0))  # an end on an edge
    assert not seg(square, (50.0, 40.0), (100.0, 100.0))  # an end on a vertex
    assert seg(notch, (10.0, 40.0), (90.0, 40.0))
    assert not seg(notch, (10.0, 50.0), (90.0, 50.0))  # the reflex vertex touches the segment's interior
    along = np.asarray([[50.0, 50.0], [10.0, 0.0], [90.0, 0.0], [50.0, 50.0]])
    assert not polyline_inside_polygon(line_xy=along, polygon_xy=square)  # a stretch along an edge
    assert not polyline_inside_polygon(
        line_xy=np.asarray([[10.0, 10.0], [110.0, 50.0], [10.0, 90.0]]), polygon_xy=square
    )
    assert polyline_inside_polygon(line_xy=np.asarray([[10.0, 10.0], [90.0, 50.0], [10.0, 90.0]]), polygon_xy=square)


def test_extend_admits_nothing_that_joins_two_networks(connected: tuple[Session, J, list[list[float]]]) -> None:
    """Regression: the gate asked only for a component holding a starting network, so a join of two passed it."""
    s, out, lasso = connected
    assert "state" in out, out.value
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    assert len([net for net in ctx.networks if net <= ctx.anchors]) >= 2
    assert scc_gate(ctx=replace(ctx, networks=()), proposals=list(s.proposals))  # what the gate saw before
    assert not scc_gate(ctx=ctx, proposals=list(s.proposals))


def system_of(*, ctx: Ctx, p: Proposal, fitting: tuple[LiftType, ...], value: float) -> System:
    """A proposal's system as it stood before admission, with the types that fit it and a given score."""
    lift = p.lifts[0]
    ends = [node_of(nodes=p.nodes, model=ctx.model, ref=n).lonlat for n in (lift.bottom, lift.top)]
    return System(
        fresh_xy=ctx.frame.xy_of(lonlat=ends[1][None, :])[0, :],
        network_xy=ctx.frame.xy_of(lonlat=ends[0][None, :])[0, :],
        nodes=p.nodes,
        runs=p.runs,
        lift=lift,
        score=value,
        fitting=fitting,
    )


def test_admission_ranks_every_pending_system_by_its_score_under_the_current_quota(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: pending systems kept the score of their first type, so a stale low score never ranked first."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = network(ctx=ctx, model=working_model(base=s.model, proposals=[]))
    a = next(p for p in s.proposals if not p.depends_on)
    ends = [node_of(nodes=a.nodes, model=s.model, ref=n).lonlat for n in (a.lifts[0].bottom, a.lifts[0].top)]
    other = next(
        t
        for t in GENERATABLE
        if t != a.lifts[0].geo.lift_type
        and generated_lift(ctx=ctx, bottom_ll=ends[0], top_ll=ends[1], lift_type=t) is not None
    )
    stale = system_of(ctx=ctx, p=a, fitting=(other,), value=0.0)  # its own type is no longer admitted
    true = retyped(ctx=ctx, net=net, sys=stale, extra=dict.fromkeys(GENERATABLE, 0), memo={})
    assert true is not None
    assert true.score > 0
    # The same line as its own type, ranked above the stale score but below the true one; one of the two is built.
    rival = system_of(ctx=ctx, p=a, fitting=(a.lifts[0].geo.lift_type,), value=true.score / 2)
    assert admit(ctx=ctx, net=net, systems=[rival, stale]) == 1
    lift = ctx.proposals[0].lifts[0]
    assert lift.geo.lift_type == other
    assert (lift.bottom, lift.top) == (a.lifts[0].bottom, a.lifts[0].top)


def twin_of(*, p: Proposal, pid: str, keep: frozenset[str]) -> Proposal:
    """A proposal on exactly the lines of p under its own id, sharing only the stations of p named in `keep`."""

    def m(ref: str) -> str:
        own = ref in p.nodes and ref not in keep
        if own:
            return f"{pid}:{ref.split(':', 1)[1]}"
        elif not own:
            return ref
        else:
            assert_never(own)

    return Proposal(
        id=pid,
        depends_on=(),
        nodes={m(k): Node(id=m(k), lon=v.lon, lat=v.lat, z=v.z) for k, v in p.nodes.items() if k not in keep},
        runs=tuple(replace(r, start=m(r.start), end=m(r.end)) for r in p.runs),
        lifts=tuple(replace(x, bottom=m(x.bottom), top=m(x.top)) for x in p.lifts),
        score=p.score,
    )


def test_a_proposal_depends_on_the_stations_it_uses_never_on_a_piste_it_merely_passes(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: an earlier proposal's piste within the link distance made a proposal depend on it, needed or not."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    p = next(p for p in s.proposals if not p.depends_on)
    assert p.nodes
    ctx.proposals.append(p)
    # On exactly the same lines under stations of its own, as near as a piste can pass: it needs nothing of p.
    alone = twin_of(p=p, pid="p8", keep=frozenset())
    assert reaches_network(ctx=ctx, proposals=[alone])
    assert depends(ctx=ctx, prop=alone) == ()
    shared = twin_of(p=p, pid="p9", keep=frozenset({min(p.nodes)}))
    assert depends(ctx=ctx, prop=shared) == (p.id,)


def test_a_network_split_or_joined_through_any_of_its_nodes_fails_the_gate(
    connected: tuple[Session, J, list[list[float]]],
) -> None:
    """Regression: the gate compared one node per network, so a split network's other part could join another."""
    s, _, lasso = connected
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    graph = build_graph(model=s.model, window=s.win(), rules=s.rules)
    labels = scc_labels(graph=graph)
    nets = ctx.networks
    assert networks_kept(graph=graph, labels=labels, networks=nets)
    a, b = sorted(nets, key=len, reverse=True)[:2]
    member = graph.index(node_id=max(a))  # not the node that stood for its network
    joined = labels.copy()
    joined[member] = labels.item(graph.index(node_id=min(b)))
    assert not networks_kept(graph=graph, labels=joined, networks=nets)
    split = labels.copy()
    split[member] = int(labels.max()) + 1
    assert not networks_kept(graph=graph, labels=split, networks=nets)


def test_a_sketch_whose_ends_snap_to_one_node_is_refused_as_a_loop(hochzeiger: Session) -> None:
    """Regression: a loop sketch was refused as a sketch without two distinct points."""
    s = hochzeiger
    node = s.model.nodes[next(iter(sorted(s.model.slopes.values(), key=lambda x: x.id))).nodes[0]]
    d = 0.0001  # about 10 m, inside the snap distance
    sketch = [[node.lon + d, node.lat], [node.lon + 20 * d, node.lat - 20 * d], [node.lon, node.lat - d]]
    before = s.state()
    out = call(session=s, method="route_slope", args={"sketch": sketch}, buf=None)
    assert out["refused"]["reason"].text == "sketch_loop"
    assert s.state() == before


def one_line(*, length: float, inclination: float) -> Lines:
    """One straight lift line on level station terrain at a low top, of a length and an inclination."""
    one = np.ones(1)
    return Lines(
        length=length * one,
        rise=length * inclination / 100.0 * one,
        top_z=1500.0 * one,
        bottom_slope=0 * one,
        top_slope=0 * one,
    )


def test_a_line_within_the_chairlift_extremes_is_never_an_aerial_tram(rules: Rules) -> None:
    """Owner rule: generated lifts are chairlifts and gondolas; atypical is fine within the p1-p99 extremes."""
    chair, tram = rules.lifts[LiftType.CHAIRLIFT], rules.lifts[LiftType.AERIAL_TRAM]
    incl = (chair.inclination[1] + chair.extreme.inclination[1]) / 2  # steeper than typical, within the extremes
    length = (chair.length[0] + chair.length[1]) / 2
    lines = one_line(length=length, inclination=incl)
    assert chair.extreme.vertical[0] <= lines.rise.item(0) <= chair.extreme.vertical[1]
    assert tram.inclination[0] <= incl <= tram.inclination[1]  # a tram would be typical here
    masks = preferred_masks(lines=lines, rules=rules)
    assert masks[LiftType.CHAIRLIFT].item(0)
    assert not masks[LiftType.AERIAL_TRAM].item(0)


def test_an_aerial_tram_serves_only_a_line_beyond_the_chairlift_and_gondola_extremes(rules: Rules) -> None:
    chair, gondola, tram = (rules.lifts[t] for t in (LiftType.CHAIRLIFT, LiftType.GONDOLA, LiftType.AERIAL_TRAM))
    beyond = max(chair.extreme.inclination[1], gondola.extreme.inclination[1])
    incl = (beyond + tram.inclination[1]) / 2
    assert incl < tram.inclination[1]
    length = tram.vertical[1] / incl * 100.0 * 0.9  # a vertical inside the tram's typical range
    lines = one_line(length=length, inclination=incl)
    assert tram.length[0] <= length <= tram.length[1]
    masks = preferred_masks(lines=lines, rules=rules)
    assert [t for t in GENERATABLE if masks[t].item(0)] == [LiftType.AERIAL_TRAM]


def test_every_generated_aerial_tram_has_a_line_no_chairlift_or_gondola_may_serve(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    for p in s.proposals:
        for g in p.lifts:
            ends = [node_of(nodes=p.nodes, model=s.model, ref=n).lonlat[None, :] for n in (g.bottom, g.top)]
            lines = measure_lines(window=ctx.window, frame=ctx.frame, bottom_ll=ends[0], top_ll=ends[1], rules=s.rules)
            assert preferred_masks(lines=lines, rules=s.rules)[g.geo.lift_type].item(0), (p.id, g.geo.lift_type)


def _carrier_capacities(*, s: Session, out: J) -> None:
    """Every proposed lift, shown and accepted, carries its type's carrier capacity, whatever its runs."""
    assert "state" in out, out.value
    assert s.proposals
    shown = {x["id"].text: x["stats"] for p in out["state"]["proposals"] for x in p["lifts"]}
    for p in s.proposals:
        for k, g in enumerate(p.lifts):
            want = lift_capacity(
                lift_type=g.geo.lift_type, capacity=None, occupancy=None, ride=g.geo.ride_time, rules=s.rules
            )
            assert g.capacity == want
            assert want.basis == CapacityBasis.CARRIERS
            assert shown[lift_id(proposal_id=p.id, k=k)]["capacity"].num == round(want.capacity)


def test_an_extension_lift_carries_its_types_carrier_capacity_never_its_runs_flow(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: a lift was sized from the flow its runs carry, up to the type's p99 whatever its carriers."""
    s, out, _, _ = extended
    _carrier_capacities(s=s, out=out)


def test_a_join_lift_carries_its_types_carrier_capacity_never_its_runs_flow(
    connected: tuple[Session, J, list[list[float]]],
) -> None:
    """Regression: each join was sized from the flow every join's runs carry, in the design with all of them."""
    s, out, _ = connected
    _carrier_capacities(s=s, out=out)


def test_two_independent_joins_never_depend_on_each_other(connected: tuple[Session, J, list[list[float]]]) -> None:
    """A join needs an earlier one only for a station it uses or to reach the networks, never for being nearby."""
    s, out, lasso = connected
    assert "state" in out, out.value
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    first = s.proposals[0]
    ctx.proposals.append(first)
    second = twin_of(p=first, pid="p9", keep=frozenset())
    assert reaches_network(ctx=ctx, proposals=[second])
    assert depends(ctx=ctx, prop=second) == ()
    if first.nodes:
        assert depends(ctx=ctx, prop=twin_of(p=first, pid="p8", keep=frozenset({min(first.nodes)}))) == (first.id,)
