# Copyright (c) 2026 Michael Medek
"""Automatic extension and resort connection on the fixture resorts (one extension per module, shared)."""

import itertools
import json
import math
from collections import Counter
from collections.abc import Generator, Iterator
from dataclasses import fields, replace
from typing import TypeVar, assert_never, cast

import numpy as np
import pytest
from backtest import mix_most, proposed_shared_pistes
from conftest import J, call, decoded, load_area, load_window, loaded_session, shared_fixture
from numpy.typing import NDArray
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree

from skicore import edits
from skicore.api import Session, renamed_nodes
from skicore.areas import validate
from skicore.capacity import lift_capacity
from skicore.commonness import log_lower, log_two_sided, log_type_posterior, log_upper
from skicore.constants import (
    BANK_SLOPE,
    COMMON_TAIL_PCT,
    COORD_STEP_M,
    DEM_CELL_ARCSEC,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    PERCENT,
    TYPICAL_PCT,
)
from skicore.derive import measure_slope, new_cache
from skicore.errors import Done, Refusal
from skicore.extension import design_black
from skicore.fields import cells_near, local_maxima, plan_grid
from skicore.geo import (
    F64,
    LocalFrame,
    common_stretch_separation,
    frame_for,
    points_in_polygon,
    polyline_inside_polygon,
    project_onto_segments,
    segment_inside_polygon,
)
from skicore.glide import AT_REST, CRUISE_HEAD_M, entry_heads, new_glide_memo, node_head, push_head
from skicore.graph import EdgeKind, SkiGraph, adjacency, build_graph, reached, scc_labels, skiable_labels
from skicore.junctions import crossings, node_stops, runs_of, search_of
from skicore.kinds import (
    GENERATABLE,
    RUN_CLASS_ORDER,
    TWO_WAY_JOIN,
    CapacityBasis,
    LiftMeasure,
    LiftOrigin,
    LiftType,
    Outcome,
    RefusalReason,
    Stage,
)
from skicore.lifts import LiftLine, Lines, build, crest_top, measure_lines, straight
from skicore.loading import landed_on_lines
from skicore.model import Builder, Lift, Model, Node, Slope
from skicore.patterns import edge_adjacency, non_black_edges, ski_edges
from skicore.pistes import run_half
from skicore.polyline import measure
from skicore.progress import Recorder
from skicore.propose import (
    LEADS_SOMEWHERE,
    PREFERRED_TYPES,
    Ctx,
    GenRun,
    Merging,
    Network,
    Proposal,
    RouteBatch,
    System,
    admit,
    beside_runs,
    braid_of,
    depends,
    design_networks,
    distinct_within,
    gate_run,
    gated,
    generated_capacity,
    generated_lift,
    grown_design,
    lasso_networks,
    lift_id,
    log_mix,
    network,
    networks_kept,
    node_entry,
    node_of,
    one_piste,
    onto_run,
    piste_gauge,
    preferred_masks,
    preferred_types,
    prune_dead_ends,
    ranked_types,
    reaches_network,
    reaches_on_skis,
    retyped,
    runs_serve,
    scc_gate,
    score,
    segments_of,
    served_by,
    skis_to_a_bottom,
    snapped_run,
    stop_places,
    unbraided,
    ways_on,
    with_crossings,
    with_runs,
    working_model,
)
from skicore.router import RoutedRun, class_path
from skicore.rules import Quantiles, Rules, generated_share
from skicore.terrain import DemRect, DemWindow, elevation

T = TypeVar("T")


def lasso_of(*, name: str, shrink: float) -> list[list[float]]:
    b = load_window(name=name).bounds()
    dx, dy = (b.east - b.west) * shrink, (b.north - b.south) * shrink
    return [
        [b.west + dx, b.south + dy],
        [b.east - dx, b.south + dy],
        [b.east - dx, b.north - dy],
        [b.west + dx, b.north - dy],
    ]


@shared_fixture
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


def test_every_proposal_brings_runs_to_terrain_no_earlier_run_serves(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: once percentile gates ranked, Extend stacked every valid system; one that serves nothing new goes.

    Served is within the learned serving radius of a run; each proposal, in order, serves a cell that neither the
    design's runs nor an earlier proposal's runs serve.
    """
    s, out, lasso, _ = extended
    ll = np.asarray(lasso, dtype=np.float64)
    frame = frame_for(lonlat=ll)
    pg = plan_grid(window=s.win(), frame=frame, lasso_xy=frame.xy_of(lonlat=ll), rules=s.rules)
    radius = s.rules.commonness.serve_radius_m
    design = [frame.xy_of(lonlat=x.coords[:, :2]) for x in s.model.slopes.values()]
    served = cells_near(pg=pg, xy=np.vstack(design), radius=radius)
    assert out["state"]["proposals"]
    for p in out["state"]["proposals"]:
        runs = np.vstack([frame.xy_of(lonlat=sl["coords"].floats[:, :2]) for sl in p["slopes"]])
        near = cells_near(pg=pg, xy=runs, radius=radius)
        assert np.any(near & ~served), p["id"].text
        served |= near


def test_generated_lifts_are_typical_real_types_within_the_quota(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, out, _, _ = extended
    types = [lift["type"].text for p in out["state"]["proposals"] for lift in p["lifts"]]
    assert set(types) <= {t.value for t in GENERATABLE}
    assert LiftType.SURFACE_LIFT.value not in types
    for p in out["state"]["proposals"]:
        for lift in p["lifts"]:
            assert lift["warnings"].value == []  # inside p1-p99 of real lifts of its type
    for t in GENERATABLE:
        # The learned mix within its extreme binomial room (the documented bar), whatever the terrain favours.
        assert types.count(t.value) <= mix_most(rules=s.rules, lift_type=t, n=len(types))


def test_no_two_generated_runs_of_any_classes_are_one_piste(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression (owner review of the Fimbatal Extend): runs piled up side by side, a red a few metres from a blue.

    One piste per run, whatever the classes: no generated run lies beside another generated run or a design slope as
    one piste longer than the short window, the same rule and measure Connect merges its runs by (backtest bar: 0).
    """
    s, _, lasso, _ = extended
    assert s.proposals
    assert proposed_shared_pistes(s=s, lasso=[[np.float64(x) for x in v] for v in lasso]) == 0


def test_a_system_whose_own_run_rides_a_design_piste_wholly_is_no_system(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression (browser crash in Extend): an own run merged wholly onto a piste left a system with no run to score.

    One piste per run merges a run lying on a design piste into that piste; an own run that does so from its top to
    its bottom leaves its lift no slope of its own, so there is no system, and nothing raises.
    """
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    p = s.proposals[0]
    design = grown_design(ctx=ctx, proposals=[p])
    net = network(ctx=ctx, design=design, report=unwatched)
    assert net is not None
    merged = in_process(
        ctx=ctx,
        steps=with_crossings(
            ctx=ctx,
            make=lambda missing: one_piste(ctx=ctx, model=design.model, net=net, nodes={}, runs=([p.runs[0]], missing)),
            report=unwatched,
        ),
    )
    assert merged[0] is None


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
    # Regression: the refusal was checked only if the extension happened to deliver a dependent proposal. A proposal
    # built on another is arranged here, so its acceptance alone is always refused and changes nothing at all.
    base = s.proposals[0]
    s.proposals = [*s.proposals, replace(base, id="dependent", depends_on=(base.id,))]
    model, stable = s.model, s.state()
    out = call(session=s, method="accept", args={"proposal_ids": ["dependent"]}, buf=None)
    assert out["refused"]["reason"].text == "proposal_depends"
    assert out["refused"]["detail"]["proposal"].text == "dependent"
    assert s.model is model
    assert s.state() == stable
    s.proposals = s.proposals[:-1]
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
        elif not (lid not in before):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)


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


def test_a_connect_lasso_over_two_resorts_joins_every_network_it_touches(rules_text: str) -> None:
    """The owner's rule: the networks a connect lasso holds end as one, by slopes where the bounded search finds one.

    Where Connect's search, bounded by the route rounds its time limit allows, finds no chain by slopes inside the
    lasso, two-way lifts skiers ride down join the networks, and then no slope crosses between them.
    """
    # Not a must-join pair: about 90 % of its slopelines get no router path, and the search without a budget needed
    # about 1,091 route jobs to find a chain, far beyond the time limit's rounds, so it may take the two-way exception.
    s = loaded_session(
        rules_text=rules_text,
        areas=[load_area(name="lermoos"), load_area(name="biberwier")],
        win=load_window(name="pair"),
    )
    lasso = lasso_of(name="pair", shrink=0.15)
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    poly = frame.xy_of(lonlat=np.asarray(lasso, dtype=np.float64))

    def touched(*, riding_down: bool) -> set[int]:
        g = build_graph(model=s.model, window=s.win(), rules=s.rules)
        labels = components(graph=g, riding_down=riding_down)
        with_lift = {
            int(labels[g.index(node_id=x.bottom)])
            for x in s.model.lifts.values()
            if labels[g.index(node_id=x.bottom)] == labels[g.index(node_id=x.top)]
        }
        ids = g.node_ids[: g.n_model]
        ll = np.asarray([s.model.nodes[k].lonlat for k in ids], dtype=np.float64)
        inside = points_in_polygon(points_xy=frame.xy_of(lonlat=ll), polygon_xy=poly)
        return {int(labels[i]) for i in range(len(ids)) if inside[i]} & with_lift

    apart = len(touched(riding_down=False))
    assert apart >= 2
    out = call(session=s, method="connect", args={"lasso": lasso}, buf=None)
    ridden = any(p.ridden_down for p in s.proposals)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    assert len(touched(riding_down=True)) == 1
    if ridden:
        assert len(touched(riding_down=False)) == apart  # the two-way lifts carry skiers across, no slope does
    elif not ridden:
        assert len(touched(riding_down=False)) == 1
    else:
        assert_never(ridden)


def components(*, graph: SkiGraph, riding_down: bool) -> NDArray[np.int32]:
    """The strongly connected components of a graph, with the lifts ridden down or without."""
    if riding_down:
        return scc_labels(graph=graph)
    elif not riding_down:
        return skiable_labels(graph=graph)
    else:
        assert_never(riding_down)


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


@shared_fixture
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

    def gap(*, pq: tuple[tuple[float, float], tuple[float, float]]) -> float:
        xy = frame.xy_of(lonlat=np.asarray(pq, dtype=np.float64))
        return float(np.hypot(xy.item(0, 0) - xy.item(1, 0), xy.item(0, 1) - xy.item(1, 1)))

    return min(pairs, key=lambda pq: gap(pq=pq))


def box_around(*, a: tuple[float, float], b: tuple[float, float], pad: float) -> list[list[float]]:
    w, e = min(a[0], b[0]) - pad, max(a[0], b[0]) + pad
    so, n = min(a[1], b[1]) - pad, max(a[1], b[1]) + pad
    return [[w, so], [e, so], [e, n], [w, n]]


def strip_between(*, a: tuple[float, float], b: tuple[float, float], half_width_m: float) -> list[list[float]]:
    """A thin rectangle along the segment from a to b, reaching just past both ends."""
    frame = LocalFrame(lon0=a[0], lat0=a[1])
    pa, pb = frame.xy_of(lonlat=np.asarray([a, b], dtype=np.float64))
    along = (pb - pa) / float(np.hypot(*(pb - pa)))
    side = np.asarray([-along[1], along[0]]) * half_width_m
    lo, hi = pa - along * half_width_m, pb + along * half_width_m
    corners = np.asarray([lo - side, hi - side, hi + side, lo + side])
    rows: list[list[float]] = frame.lonlat_of(xy=corners).tolist()
    return rows


def test_a_connect_lasso_too_tight_for_any_lift_is_refused_and_changes_nothing(rules_text: str) -> None:
    """Regression: a lasso where not even a two-way lift fits must refuse, never raise.

    A strip a few metres wide between the closest stations of the two resorts holds both networks, no run and only
    their straight line, whose ground no generated lift of any type climbs.
    """
    s = pair_session(rules_text=rules_text)
    a, b = closest_stations(s=s)
    before = s.state()
    out = call(session=s, method="connect", args={"lasso": strip_between(a=a, b=b, half_width_m=5.0)}, buf=None)
    assert out["refused"]["reason"].text == "no_lift_fits"
    assert s.state() == before


def test_a_connect_lasso_no_system_fits_joins_by_two_way_lifts_ridden_down(rules_text: str) -> None:
    """Owner rule: a lasso over two resorts always joins them; where no lift with its own slope fits, by two-way lifts.

    A 100 m strip between the closest stations fits no system with its own run: the flagged proposal holds only gondolas
    or aerial trams and no run, and once accepted the resorts are one network ridden down, two without.
    """
    s = pair_session(rules_text=rules_text)
    a, b = closest_stations(s=s)
    out = call(session=s, method="connect", args={"lasso": strip_between(a=a, b=b, half_width_m=100.0)}, buf=None)
    assert "state" in out, out.value
    props = out["state"]["proposals"]
    assert len(props) == 1
    assert props[0]["ridden_down"].value is True
    assert not props[0]["slopes"]
    assert {LiftType(x["type"].text) for x in props[0]["lifts"]} <= TWO_WAY_JOIN
    # Owner rule: the way-back check finds no way back from a top of such a join, so each of its lifts rides down.
    assert all(x.rides_down for p in s.proposals for x in p.lifts)
    before = set(s.model.lifts)
    call(session=s, method="accept", args={"proposal_ids": [props[0]["id"].text]}, buf=None)
    assert all(x.rides_down for k, x in s.model.lifts.items() if k not in before)
    graph = build_graph(model=s.model, window=s.win(), rules=s.rules)
    ends = [n.id for n in s.model.nodes.values() if (n.lon, n.lat) in {a, b}]
    rides, skis = scc_labels(graph=graph), skiable_labels(graph=graph)
    assert len({int(rides.item(graph.index(node_id=n))) for n in ends}) == 1
    assert len({int(skis.item(graph.index(node_id=n))) for n in ends}) == len(ends)


def lifts_without_own_way_down(*, s: Session) -> list[str]:
    """The proposed lifts whose top does not reach their bottom by runs and walks alone, riding no lift."""
    model = working_model(base=s.model, proposals=s.proposals)
    graph = build_graph(model=model, window=s.win(), rules=s.rules)
    skied = np.asarray([k not in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN} for k in graph.edge_kind], dtype=np.bool_)
    adj = adjacency(n=graph.n_nodes, u=graph.edge_u[skied], v=graph.edge_v[skied])
    proposed = [x for lid, x in model.lifts.items() if lid not in s.model.lifts]
    tops = [graph.index(node_id=x.top) for x in proposed]
    hops = shortest_path(adj, indices=tops, unweighted=True)
    return [x.id for k, x in enumerate(proposed) if not np.isfinite(hops[k, graph.index(node_id=x.bottom)])]


def test_every_proposed_lift_has_its_own_way_down_riding_no_lift(
    extended: tuple[Session, J, list[list[float]], Recorder], connected: tuple[Session, J, list[list[float]]]
) -> None:
    """Owner rule, non-negotiable: every lift Extend or Connect proposes leads from its top to its bottom on skis.

    Its top reaches its bottom over runs and walks alone, never riding another lift up or any lift down; only a
    two-way lift of Connect's exception has no way down of its own, and the way-back check sets it to ride down.
    """
    for s, out in ((extended[0], extended[1]), (connected[0], connected[1])):
        assert "state" in out, out.value
        assert any(p.lifts for p in s.proposals)
        down = {lift_id(proposal_id=p.id, k=k) for p in s.proposals for k, x in enumerate(p.lifts) if x.rides_down}
        assert set(lifts_without_own_way_down(s=s)) <= down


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
    pg = plan_grid(window=s.win(), frame=frame, lasso_xy=lasso_xy, rules=s.rules)
    return Ctx(
        model=s.model,
        window=s.win(),
        rules=s.rules,
        frame=frame,
        lasso_xy=lasso_xy,
        pg=pg,
        cache=s.cache,
        proposals=[],
        n_generated=n_generated,
        routed={},
        searches={},
        snapped={},
        lifts={},
        types={},
        gates={},
        entries={},
        grown={},
        connectors={},
        pistes={},
        braids={},
        served_before=runs_serve(pg=pg, frame=frame, model=s.model, rules=s.rules),
        anchors=lasso_networks(model=s.model, networks=networks, frame=frame, lasso_xy=lasso_xy),
        networks=networks,
        black=design_black(model=s.model, window=s.win(), rules=s.rules, cache=s.cache),
    )


def test_the_entry_heads_of_a_proposal_set_follow_its_proposals_not_their_ids(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: the heads were kept per tuple of proposal ids, and backtracking reuses an id for another design.

    The end of a proposed run carries the head its run brings; the same id without that run leaves the end at rest.
    """
    s, _, lasso, _ = extended
    p = next(x for x in s.proposals if x.runs)
    ctx = hand_ctx(s=s, lasso=lasso, n_generated={})
    ctx.proposals = [p]
    ends = [r.end for r in p.runs]
    with_runs = [node_entry(ctx=ctx, node_id=n) for n in ends]
    assert max(with_runs) > 0.0
    ctx.proposals = [replace(p, runs=())]
    assert [node_entry(ctx=ctx, node_id=n) for n in ends] == [0.0] * len(ends)


def test_every_proposed_run_glides_from_the_head_its_start_has_in_the_design_with_every_proposal(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: a new lift's run was gated with the head its top had before, though a lift top is left at rest.

    In the design grown by every proposal, each proposed run glides from the head its start node carries there.
    """
    s, _, _, _ = extended
    model = working_model(base=s.model, proposals=s.proposals)
    measures = {
        k: measure_slope(slope=v, window=s.win(), rules=s.rules, cache=s.cache) for k, v in model.slopes.items()
    }
    graph = build_graph(model=model, window=s.win(), rules=s.rules)
    heads = entry_heads(model=model, graph=graph, measures=measures, memo=new_glide_memo())
    proposed = [k for k in model.slopes if k not in s.model.slopes]
    assert proposed
    for k in proposed:
        entry = node_head(heads=heads, node=model.slopes[k].nodes[0])
        assert push_head(m=measures[k], entry_head=entry) <= s.rules.hubs.level_eps_m, k


def test_the_hops_of_a_joining_chain_count_each_other_in_the_type_mix(
    connected: tuple[Session, J, list[list[float]]],
) -> None:
    """Regression: a joining lift takes the best-ranked type its line checks admit, counting its chain's earlier hops.

    The types rank by the line's posterior times the mix's commonness; the mix never blocks a join.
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
            fit = list(preferred_types(ctx=ctx, bottom_ll=bottom.lonlat, top_ll=top.lonlat))
            order = ranked_types(ctx=ctx, ends=(bottom.lonlat, top.lonlat), types=fit, extra=extra)
            built = [
                t
                for t in order
                if generated_lift(ctx=ctx, bottom_ll=bottom.lonlat, top_ll=top.lonlat, lift_type=t) is not None
            ]
            assert built
            assert g.geo.lift_type == built[0], (p.id, fit, order)
            extra[g.geo.lift_type] += 1
        for t in GENERATABLE:
            n_generated[t] += extra[t]


Line = tuple[tuple[float, float], tuple[float, float]]


def lift_lines(*, s: Session) -> tuple[list[Line], int]:
    """Every lift as (bottom, top) lon/lat, the model's first, then the proposed ones; and the model's count.

    The proposed lifts are read from the planner's own proposals: the answer rounds coordinates, so a station shared
    with a real lift would no longer touch it exactly and seem a short stretch beside it.
    """
    nodes = s.model.nodes
    lines = [
        ((nodes[x.bottom].lon, nodes[x.bottom].lat), (nodes[x.top].lon, nodes[x.top].lat))
        for x in s.model.lifts.values()
    ]
    n_real = len(lines)
    lines += [
        ((x.geo.bottom.item(0), x.geo.bottom.item(1)), (x.geo.top.item(0), x.geo.top.item(1)))
        for p in s.proposals
        for x in p.lifts
    ]
    return lines, n_real


def assert_no_close_side_by_side(*, s: Session) -> None:
    """No proposed lift runs beside another lift closer than real lifts do, in either direction."""
    cal = s.rules.calibration
    frame = s.der().graph.frame
    lines, n_real = lift_lines(s=s)
    bottoms = frame.xy_of(lonlat=np.asarray([b for b, _ in lines], dtype=np.float64))
    tops = frame.xy_of(lonlat=np.asarray([t for _, t in lines], dtype=np.float64))
    for k in range(n_real, len(lines)):
        others = np.arange(len(lines)) != k
        b0, b1, a0, a1 = bottoms[others], tops[others], bottoms[k], tops[k]
        sep, same = common_stretch_separation(a0=a0, a1=a1, b0=b0, b1=b1)
        assert not ((~same) & (sep < cal.ext_opposite_gap_m)).any(), k
        assert not (same & (sep < cal.ext_parallel_gap_m)).any(), k


def test_no_extended_lift_runs_beside_another_closer_than_real_lifts_do(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, out, _, _ = extended
    assert out["state"]["proposals"]
    assert_no_close_side_by_side(s=s)


def test_no_joining_lift_runs_beside_another_closer_than_real_lifts_do(
    connected: tuple[Session, J, list[list[float]]],
) -> None:
    s, out, _ = connected
    assert out["state"]["proposals"]
    assert_no_close_side_by_side(s=s)


def test_a_generated_lift_over_a_crest_is_refused_and_the_same_line_placed_by_hand_is_built(rules: Rules) -> None:
    """The climb rule binds only the planner: a hand-placed lift may cross a crest, a proposed one may not."""
    n = 60
    crest = 40
    cols = np.mgrid[0:n, 0:n][1]
    ridge = np.where(cols <= crest, 1000.0 + 25.0 * cols, 2000.0 - 25.0 * (cols - crest))
    win = DemWindow(rects=(DemRect(values=ridge.astype(np.float32), row0=5000, col0=10000),))
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (5000 + n / 2)) / 3600.0
    a, b = (np.asarray([(DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (10000 + j + 0.5)) / 3600.0, lat]) for j in (2, 55))
    generated = straight(
        line=LiftLine(a=a, b=b, lift_type=LiftType.GONDOLA, origin=LiftOrigin.GENERATED), window=win, rules=rules
    )
    assert generated.kind == Outcome.REFUSED
    assert generated.reason == RefusalReason.LINE_PROFILE
    placed = build(
        line=LiftLine(a=a, b=b, lift_type=LiftType.GONDOLA, origin=LiftOrigin.PLACED), window=win, rules=rules
    )
    assert placed.kind == Outcome.DONE


def test_a_generated_chairlift_whose_top_lies_beyond_the_crest_of_its_line_stands_on_the_crest(rules: Rules) -> None:
    """Real chairlift tops are the highest ground of their line: a top two cells past a ridge moves back onto it."""
    n = 60
    crest = 40
    cols = np.mgrid[0:n, 0:n][1]
    ridge = np.where(cols <= crest, 1000.0 + 10.0 * cols, 1400.0 - 10.0 * (cols - crest))
    win = DemWindow(rects=(DemRect(values=ridge.astype(np.float32), row0=5000, col0=10000),))
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (5000 + n / 2)) / 3600.0

    def col_of(*, lon: float) -> float:
        return lon * 3600.0 / DEM_CELL_ARCSEC - DEM_TIE_X_ARCSEC / DEM_CELL_ARCSEC - 10000.5

    a, b = (np.asarray([(DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (10000 + j + 0.5)) / 3600.0, lat]) for j in (2, 42))
    chair = LiftType.CHAIRLIFT
    beyond = straight(line=LiftLine(a=a, b=b, lift_type=chair, origin=LiftOrigin.GENERATED), window=win, rules=rules)
    assert beyond.kind == Outcome.REFUSED
    assert beyond.reason == RefusalReason.LINE_PROFILE
    top = crest_top(window=win, bottom_ll=a, top_ll=b, rules=rules)
    assert top.item(1) == lat
    assert crest - 1 < col_of(lon=top.item(0)) <= crest
    on = straight(line=LiftLine(a=a, b=top, lift_type=chair, origin=LiftOrigin.GENERATED), window=win, rules=rules)
    assert on.kind == Outcome.DONE
    assert np.array_equal(crest_top(window=win, bottom_ll=a, top_ll=top, rules=rules), top)  # the crest stays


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
    gen = snapped_run(ctx=ctx, run=r.run, start=start, end=end, entry_head=AT_REST)
    assert gen is not None
    assert np.array_equal(gen.lonlat[0, :], start.lonlat)
    assert np.array_equal(gen.lonlat[-1, :], end.lonlat)
    fresh = measure(
        window=ctx.window,
        frame=ctx.frame,
        xy=ctx.frame.xy_of(lonlat=gen.lonlat),
        gradient_h=s.rules.calibration.learn_gradient_m,
    )
    # Every measure of the line, read from the measure itself, so a measure added later is held to it too.
    for f in fields(fresh):
        assert np.array_equal(np.asarray(getattr(gen.run.m, f.name)), np.asarray(getattr(fresh, f.name))), f.name
    assert np.array_equal(gen.run.xy, fresh.xy)
    assert gen.run.m.length < r.run.m.length  # the start really moved


def test_a_branch_off_a_kept_piste_whose_entry_head_cannot_be_measured_is_refused_not_entered_at_rest(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: a branch leaving a kept piste whose top lies on unknown terrain was entered at rest, an assumed head.

    The same run parting from the same piste on known terrain keeps its branch; with the piste's top beyond the loaded
    terrain no head is measured, so the branch is refused and the run noted refused.
    """
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated={})
    p, r = next((p, r) for p in s.proposals for r in p.runs if len(r.run.xy) >= 12)
    xy = r.run.xy
    shared = xy[: int(0.6 * len(xy))]  # the piste the run rides down from its start and then parts from
    up = (xy[0, :] - xy[1, :]) / np.hypot(*(xy[0, :] - xy[1, :]))
    off = xy[0, :] + up * 1e6  # far beyond any loaded terrain
    half = run_half(run=r, rules=s.rules)

    def merged(kept: NDArray[np.float64]) -> tuple[int, int]:
        state = Merging(
            model=s.model,
            nodes=dict(p.nodes),
            merges={},
            belts=[(kept, np.full(len(kept), half.max()))],
            gauge=piste_gauge(ctx=ctx),
            prefix="m:",
            refused=[],
            missing=[],
        )
        braid = braid_of(ctx=ctx, state=state, run=r)[1]
        assert braid is not None
        assert braid.leaves
        assert not braid.rejoins
        return len(unbraided(ctx=ctx, state=state, run=r)), len(state.refused)

    assert merged(kept=shared) == (1, 0)
    assert merged(kept=np.vstack((off[None, :], shared))) == (0, 1)


def test_every_proposed_run_ends_on_its_nodes_with_the_heights_of_its_final_line(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, _, _, _ = extended
    grown = working_model(base=s.model, proposals=s.proposals)  # a run may end at an earlier proposal's station
    for p in s.proposals:
        for r in p.runs:
            for ref, k in ((r.start, 0), (r.end, -1)):
                node = grown.nodes[ref]
                assert np.array_equal(r.lonlat[k, :], node.lonlat), (p.id, ref)
            assert len(r.run.m.z) == len(r.lonlat)
            assert r.run.m.length == pytest.approx(float(np.sum(np.hypot(*np.diff(r.run.m.xy, axis=0).T))))


def other_types(*, ctx: Ctx, s: Session, p: Proposal) -> list[LiftType]:
    """The other types the type rule admits on the line of a proposal's lift and whose line checks admit it."""
    lift = p.lifts[0]
    ends = [node_of(nodes=p.nodes, model=s.model, ref=n).lonlat for n in (lift.bottom, lift.top)]
    return [
        t
        for t in preferred_types(ctx=ctx, bottom_ll=ends[0], top_ll=ends[1])
        if t != lift.geo.lift_type
        and generated_lift(ctx=ctx, bottom_ll=ends[0], top_ll=ends[1], lift_type=t) is not None
    ]


def test_a_retyped_system_carries_the_lift_and_score_of_its_final_type(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: a system retyped for the mix kept the lift and capacity of its first type."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = design_network(ctx=ctx)
    p, others = next((q, o) for q in s.proposals if not q.depends_on and (o := other_types(ctx=ctx, s=s, p=q)))
    lift = p.lifts[0]
    near = served_by(ctx=ctx, net=net, runs=list(p.runs))
    opens = int(np.count_nonzero(near & ~net.served))
    first = System(
        nodes=p.nodes,
        runs=p.runs,
        own=1,
        lift=lift,
        score=score(ctx=ctx, runs=list(p.runs), geo=lift.geo, opens=opens, weight=1.0),
        weight=1.0,
        fitting=(others[0],),  # only this other type fits
        opens=opens,
        near=near,
    )
    typed = retyped(ctx=ctx, sys=first, extra=dict.fromkeys(GENERATABLE, 0), memo={})
    assert typed is not None
    assert typed.lift.geo.lift_type == others[0]
    assert typed.score == score(ctx=ctx, runs=list(p.runs), geo=typed.lift.geo, opens=opens, weight=first.weight)
    assert typed.lift.capacity == generated_capacity(geo=typed.lift.geo, rules=s.rules)


def test_a_system_serves_the_strip_beside_its_runs_and_not_the_caps_beyond_their_ends(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: a short system in fresh terrain counted the half discs beyond its runs' ends as served.

    Real domains, whose runs overlap at their ends, serve as much per metre with short lifts as with long ones, so a
    cell within the serving radius of a run counts only where its nearest vertex of that run is not one of its ends.
    """
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = design_network(ctx=ctx)
    radius = s.rules.commonness.serve_radius_m
    capped = 0
    for p in s.proposals:
        runs = [ctx.frame.xy_of(lonlat=r.lonlat[:, :2]) for r in p.runs]
        served = served_by(ctx=ctx, net=net, runs=list(p.runs))
        disc = cells_near(pg=ctx.pg, xy=np.vstack(runs), radius=radius) & net.skiable
        assert not np.any(served & ~disc)
        cells = np.flatnonzero(disc & ~served)
        xy = ctx.pg.xy(cells=cells)
        for run in runs:
            d, i = cKDTree(run).query(xy, distance_upper_bound=radius)
            assert np.all(~np.isfinite(d) | (i == 0) | (i == len(run) - 1))  # left out only beyond an end
        capped += cells.size
    assert capped > 0


def kept_node_merges(*, s: Session) -> Iterator[tuple[Done[Model] | Refusal, str, str]]:
    """Each merge of a node with one of its five nearest nodes where the kept node has a slope the other is not on."""
    model = s.model
    ids = sorted(model.nodes)
    xy = s.der().graph.frame.xy_of(lonlat=np.asarray([model.nodes[n].lonlat for n in ids]))
    for i, a in enumerate(ids):
        d = np.hypot(*(xy - xy[i]).T)
        near = [
            j
            for j in np.argsort(d).tolist()[1:6]
            if d.item(j) > 0
            and not all(max(a, ids[j]) in sl.nodes for sl in model.slopes.values() if min(a, ids[j]) in sl.nodes)
        ]
        for j in near:
            res = edits.merge_nodes(
                model=model,
                node_ids=[a, ids[j]],
                ctx=edits.EditContext(window=s.win(), rules=s.rules, cache=new_cache()),
            )
            yield res, min(a, ids[j]), max(a, ids[j])


def first_merge_moving_a_kept_node(*, s: Session) -> tuple[Model, str, str]:
    """The first merge of two nearby nodes that moves the kept node, which has a slope the other node is not on."""
    found = next(
        ((res.value, target, other) for res, target, other in kept_node_merges(s=s) if res.kind == Outcome.DONE), None
    )
    if found is None:
        msg = "no merge of two nearby nodes applies"
        raise AssertionError(msg)
    elif isinstance(found, tuple):
        return found
    else:
        assert_never(found)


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
        # The segments at the moved node are re-routed and still descend; a mapped slope's others stay as mapped.
        at = sl.nodes.index(target)
        moved = edits.segments(slope=sl)[max(at - 1, 0) : at + 1]
        assert all(seg[0, 2] > seg[-1, 2] for seg in moved), sl.id


def test_an_extension_whose_corridors_reach_past_the_loaded_terrain_plans_on_the_loaded_terrain_only(
    rules_text: str,
) -> None:
    """Regression: a route job past the loaded terrain asked for more; terrain outside the mosaic is no ground at all.

    Every generated element then lies on loaded terrain, so every height it carries is a finite height of the mosaic.
    """
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out = call(session=s, method="extend", args={"lasso": lasso_of(name="hochzeiger", shrink=0.02)}, buf=None)
    assert out.keys() & {"state", "refused"}
    for p in s.proposals:
        for r in p.runs:
            assert np.isfinite(r.run.m.z).all(), p.id


def test_the_run_gate_holds_the_final_line_to_the_routers_admission(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: the gate after snapping skipped the descent, uphill and steep300 checks the router applies."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    r = s.proposals[0].runs[0].run
    assert gate_run(ctx=ctx, run=r, entry_head=CRUISE_HEAD_M)
    back = measure(
        window=ctx.window, frame=ctx.frame, xy=r.xy[::-1].copy(), gradient_h=s.rules.calibration.learn_gradient_m
    )
    assert back.drop < 0
    # The same line skied the wrong way: length, sinuosity, band, cross-slope and lasso all pass unchanged.
    climbing = RoutedRun(routed_as=r.routed_as, label=r.label, xy=back.xy, m=back, deviation=r.deviation)
    assert not gate_run(ctx=ctx, run=climbing, entry_head=CRUISE_HEAD_M)


def test_a_merge_a_slope_cannot_descend_to_is_refused_and_changes_nothing(hochzeiger: Session) -> None:
    """Regression: a merge moved slope ends onto the merged node without re-routing, so a slope could climb."""
    s = hochzeiger
    model = s.model
    ids = sorted(model.nodes)
    xy = s.der().graph.frame.xy_of(lonlat=np.asarray([model.nodes[n].lonlat for n in ids]))
    at = {n: xy[i] for i, n in enumerate(ids)}

    def gap(*, a: str, b: str) -> float:
        return float(np.hypot(*(at[a] - at[b])))

    def near_above(*, sl: Slope) -> list[str]:
        """The nodes so far above the slope's top that the median of each and the bottom lies above the top too."""
        top, bottom = sl.nodes[0], sl.nodes[-1]
        drop = model.nodes[top].z - model.nodes[bottom].z
        above = [n for n in ids if n not in sl.nodes and model.nodes[n].z > model.nodes[top].z + drop]
        return [n for n in above if gap(a=n, b=bottom) < s.rules.hubs.walk_m]

    def no_descent(*, pair: list[str]) -> bool:
        res = edits.merge_nodes(
            model=model, node_ids=pair, ctx=edits.EditContext(window=s.win(), rules=s.rules, cache=new_cache())
        )
        return res.kind == Outcome.REFUSED and res.reason == RefusalReason.MERGE_NO_DESCENT

    # Lazily, slope by slope, so the merges run in the order and number the first refused one needs.
    nears = ((sl, near_above(sl=sl)) for sl in sorted(model.slopes.values(), key=lambda x: x.id))
    pairs = ([sl.nodes[-1], min(near, key=lambda n: gap(a=n, b=sl.nodes[-1]))] for sl, near in nears if near)
    group = next((pair for pair in pairs if no_descent(pair=pair)), None)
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
        *, polygon: np.ndarray[tuple[int, int], np.dtype[np.float64]], a: tuple[float, float], b: tuple[float, float]
    ) -> bool:
        return segment_inside_polygon(a=np.asarray(a), b=np.asarray(b), polygon_xy=polygon)

    assert seg(polygon=square, a=(10.0, 10.0), b=(90.0, 20.0))
    assert not seg(polygon=square, a=(0.0, 50.0), b=(50.0, 50.0))  # an end on an edge
    assert not seg(polygon=square, a=(50.0, 40.0), b=(100.0, 100.0))  # an end on a vertex
    assert seg(polygon=notch, a=(10.0, 40.0), b=(90.0, 40.0))
    assert not seg(polygon=notch, a=(10.0, 50.0), b=(90.0, 50.0))  # the reflex vertex touches the segment's interior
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


def unwatched(*, done: int, total: int) -> None:
    """The progress of fields nobody watches."""
    del done, total


def in_process(*, ctx: Ctx, steps: Generator[RouteBatch, list[F64 | None], T]) -> T:
    """What planning steps give with every route batch they hand out routed in this process."""

    def paths(*, batch: RouteBatch) -> list[F64 | None]:
        w, f, r = ctx.window, ctx.frame, ctx.rules
        return [
            class_path(window=w, frame=f, sketch_xy=j.sketch_xy, run_class=j.run_class, rules=r) for j in batch.jobs
        ]

    try:
        batch = next(steps)
        while True:
            batch = steps.send(paths(batch=batch))
    except StopIteration as stop:
        return cast("T", stop.value)


def design_network(*, ctx: Ctx) -> Network:
    """The design's own networks on the extension's planning grid, before any proposal."""
    net = network(ctx=ctx, design=grown_design(ctx=ctx, proposals=[]), report=unwatched)
    assert net is not None
    return net


def system_of(*, ctx: Ctx, net: Network, p: Proposal, fitting: tuple[LiftType, ...], value: float) -> System:
    """A proposal's system as it stood before admission, with the types that fit it and a given score.

    It serves every planning cell, so it opens more than real lifts serve per length and admission ranks it. Its own
    way down is every run it holds: the one-piste rule may leave the own run in pieces with the pistes they ride
    between them, and every run of an admitted proposal passed the SCC gate with them.
    """
    lift = p.lifts[0]
    return System(
        nodes=p.nodes,
        runs=p.runs,
        own=len(p.runs),
        lift=lift,
        score=value,
        weight=1.0,
        fitting=fitting,
        opens=int(np.count_nonzero(~net.served)),
        near=np.ones(ctx.pg.n, dtype=np.bool_),
    )


def test_admission_ranks_every_pending_system_by_its_score_under_the_current_quota(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: pending systems kept the score of their first type, so a stale low score never ranked first."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = design_network(ctx=ctx)
    a, other = next((p, o[0]) for p in s.proposals if not p.depends_on and (o := other_types(ctx=ctx, s=s, p=p)))
    stale = system_of(ctx=ctx, net=net, p=a, fitting=(other,), value=0.0)  # its own type is no longer admitted
    true = retyped(ctx=ctx, sys=stale, extra=dict.fromkeys(GENERATABLE, 0), memo={})
    assert true is not None
    assert true.score > 0
    # The same line as its own type, ranked above the stale score but below the true one; one of the two is built.
    rival = system_of(ctx=ctx, net=net, p=a, fitting=(a.lifts[0].geo.lift_type,), value=true.score / 2)
    assert admit(ctx=ctx, net=net, systems=[rival, stale]) == 1
    lift = ctx.proposals[0].lifts[0]
    assert lift.geo.lift_type == other
    assert (lift.bottom, lift.top) == (a.lifts[0].bottom, a.lifts[0].top)


def twin_of(*, p: Proposal, pid: str, keep: frozenset[str]) -> Proposal:
    """A proposal on exactly the lines of p under its own id, sharing only the stations of p named in `keep`."""

    def m(*, ref: str) -> str:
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
        nodes={m(ref=k): Node(id=m(ref=k), lon=v.lon, lat=v.lat, z=v.z) for k, v in p.nodes.items() if k not in keep},
        runs=tuple(replace(r, start=m(ref=r.start), end=m(ref=r.end)) for r in p.runs),
        lifts=tuple(replace(x, bottom=m(ref=x.bottom), top=m(ref=x.top)) for x in p.lifts),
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
        rise=length * inclination / PERCENT * one,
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
    length = tram.vertical[1] / incl * PERCENT * 0.9  # a vertical inside the tram's typical range
    lines = one_line(length=length, inclination=incl)
    assert tram.length[0] <= length <= tram.length[1]
    masks = preferred_masks(lines=lines, rules=rules)
    assert [t for t in GENERATABLE if masks[t].item(0)] == [LiftType.AERIAL_TRAM]


def test_a_long_line_rising_as_long_chairlifts_do_is_a_chairlift_first(rules: Rules) -> None:
    """Regression: the separate tails made a long line near the chairlift p95 vertical a gondola.

    Long lines rise more, so a vertical rare among all chairlifts is common among long ones; the joint density of
    length and vertical, not the least common marginal, picks the type.
    """
    q = rules.commonness.lifts[LiftType.CHAIRLIFT]
    length = np.asarray([q[LiftMeasure.LENGTH].values[TYPICAL_PCT]])
    vertical = np.asarray([q[LiftMeasure.VERTICAL].values[COMMON_TAIL_PCT]])
    lines = one_line(length=length.item(0), inclination=PERCENT * vertical.item(0) / length.item(0))
    masks = preferred_masks(lines=lines, rules=rules)
    assert masks[LiftType.CHAIRLIFT].item(0)
    assert masks[LiftType.GONDOLA].item(0)
    post = {
        t: log_type_posterior(lift_type=t, length=lines.length, vertical=lines.rise, rules=rules).item(0)
        for t in PREFERRED_TYPES
    }
    assert post[LiftType.CHAIRLIFT] > post[LiftType.GONDOLA]
    marginal = {
        t: math.log(generated_share(rules=rules, lift_type=t))
        + min(
            log_two_sided(x=x, q=rules.commonness.lifts[t][m]).item(0)
            for m, x in (
                (LiftMeasure.LENGTH, length),
                (LiftMeasure.VERTICAL, vertical),
                (LiftMeasure.INCLINATION, PERCENT * vertical / length),
            )
        )
        for t in PREFERRED_TYPES
    }
    assert marginal[LiftType.CHAIRLIFT] < marginal[LiftType.GONDOLA]  # the old rule's choice


def test_a_line_shorter_than_every_real_tram_is_no_aerial_tram_however_steep(rules: Rules) -> None:
    """Regression: a tram took every steep line beyond the chairlift and gondola extremes, so 60 m trams appeared."""
    chair, gondola, tram = (rules.lifts[t] for t in (LiftType.CHAIRLIFT, LiftType.GONDOLA, LiftType.AERIAL_TRAM))
    beyond = max(chair.extreme.inclination[1], gondola.extreme.inclination[1])
    lines = one_line(length=tram.extreme.length[0] / 2, inclination=(beyond + tram.extreme.inclination[1]) / 2)
    masks = preferred_masks(lines=lines, rules=rules)
    assert not any(masks[t].item(0) for t in GENERATABLE)


def test_each_plateau_of_equal_maxima_is_one_peak() -> None:
    """Regression: equal maxima made every cell of a lake or a flat summit a station.

    A flat summit, a sharp summit and the flat plain around them, beyond the radius of both, are three peaks.
    """
    grid = np.full((20, 30), 1000.0)
    grid[2:8, 2:10] = 1500.0  # a flat summit of 48 equal cells
    grid[14, 25] = 1400.0  # a sharp summit far from it
    peaks = local_maxima(grid=grid, radius=3)
    assert int(np.count_nonzero(peaks)) == 3
    assert int(np.count_nonzero(peaks[2:8, 2:10])) == 1
    assert peaks[14, 25]


def test_every_generated_aerial_tram_has_a_line_no_chairlift_or_gondola_may_serve(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    grown = working_model(base=s.model, proposals=s.proposals)  # a lift may start at an earlier proposal's station
    for p in s.proposals:
        for g in p.lifts:
            ends = [grown.nodes[n].lonlat[None, :] for n in (g.bottom, g.top)]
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
                lift_type=g.geo.lift_type, capacity=None, seats=None, ride=g.geo.ride_time, rules=s.rules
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
    elif not (first.nodes):
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)


def test_station_terrain_and_top_elevation_rank_a_line_and_never_gate_it(rules: Rules) -> None:
    """Regression: the p75 station slopes and the p95 top elevation gated chairlifts and gondolas, so trams won."""
    chair = rules.lifts[LiftType.CHAIRLIFT]
    lines = one_line(length=(chair.length[0] + chair.length[1]) / 2, inclination=sum(chair.inclination) / 2)
    harsh = replace(
        lines, top_z=lines.top_z + 2000.0, top_slope=lines.top_slope + 80.0, bottom_slope=lines.top_slope + 80.0
    )
    masks = preferred_masks(lines=harsh, rules=rules)
    assert masks[LiftType.CHAIRLIFT].item(0)
    assert not masks[LiftType.AERIAL_TRAM].item(0)


def test_a_tail_probability_has_its_defining_share(rules: Rules) -> None:
    """At the median of a measure the two-sided tail probability is 1, at its p10 and p90 it is 0.2."""
    q = rules.commonness.lifts[LiftType.CHAIRLIFT][LiftMeasure.LENGTH]
    at = np.asarray([q.values[50], q.values[10], q.values[90]], dtype=np.float64)
    assert np.allclose(np.exp(log_two_sided(x=at, q=q)), [1.0, 0.2, 0.2], atol=0.02)


def test_every_extended_lift_leads_somewhere(extended: tuple[Session, J, list[list[float]], Recorder]) -> None:
    """Owner rule, regression: short lifts ended on open slope with nothing but their own run at the top.

    A lift through which a later proposal reaches the network leads to that proposal whatever its top holds.
    """
    s, out, lasso, _ = extended
    assert "state" in out, out.value
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    model = working_model(base=s.model, proposals=s.proposals)
    needed = {d for p in s.proposals for d in p.depends_on}
    for p in s.proposals:
        for k in range(len(p.lifts)):
            ways = ways_on(ctx=ctx, model=model, lift=model.lifts[lift_id(proposal_id=p.id, k=k)])
            assert ways >= LEADS_SOMEWHERE or p.id in needed, p.id


def test_the_common_stretch_separation_needs_no_angle() -> None:
    """Parallel lines keep their gap, a slanted pair its mean, a perpendicular pair a wide one, a disjoint pair none."""
    a0, a1 = np.asarray([0.0, 0.0]), np.asarray([1000.0, 0.0])
    b0 = np.asarray([[0.0, 100.0], [0.0, 50.0], [2000.0, 0.0], [500.0, 100.0]])
    b1 = np.asarray([[1000.0, 100.0], [1000.0, 150.0], [3000.0, 0.0], [500.0, 900.0]])
    sep, same = common_stretch_separation(a0=a0, a1=a1, b0=b0, b1=b1)
    assert np.isclose(sep.item(0), 100.0)
    assert 95.0 < sep.item(1) < 105.0
    assert np.isinf(sep.item(2))
    assert sep.item(3) > 250.0
    assert same.tolist() == [True, True, True, False]
    # Regression: two lifts of a zigzag that only touch at their shared station measured a separation of 0.
    touch, _ = common_stretch_separation(a0=a0, a1=a1, b0=np.asarray([[1900.0, 450.0]]), b1=np.asarray([[1000.0, 0.0]]))
    assert np.isinf(touch.item(0))


def test_a_further_line_several_classes_find_counts_once_and_is_routed_as_each(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: of a further line every class found only the first class was routed.

    A frontier top whose line the gates refused as that class so kept no further run, and its own slopelines filled
    the budget as if each were a run even where they are one run once routed.
    """
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    xy = ctx.pg.xy(cells=np.arange(ctx.pg.n))
    order = np.argsort(xy[:, 0])
    line, far = order[:12], order[-12:]  # cells at the two ends of the lasso, far apart
    length = 1000.0
    offered = [(length, (line, c)) for c in RUN_CLASS_ORDER]
    kept = distinct_within(ctx=ctx, kept=[xy[far]], held=0.0, offered=offered, budget=2 * length)
    assert [c for _, c in kept] == list(RUN_CLASS_ORDER)
    # The station's own routed runs count toward the budget: a station that holds it takes no further line.
    assert not distinct_within(ctx=ctx, kept=[xy[far]], held=2 * length, offered=offered, budget=2 * length)
    # Regression: a kept line's other classes offered after the budget filled were dropped; they are one candidate.
    middle = order[order.size // 2 - 6 : order.size // 2 + 6]
    first, second = RUN_CLASS_ORDER[0], RUN_CLASS_ORDER[1]
    late = [(length, (line, first)), (length, (middle, first)), (length, (line, second))]
    assert [c for _, c in distinct_within(ctx=ctx, kept=[xy[far]], held=0.0, offered=late, budget=length)] == [
        first,
        second,
    ]


JITTERS = 2  # lassos whose vertices each move by up to one planning cell; each extension is one Hochzeiger Extend
JITTER_SEED = 15
STABLE_BAND = 0.2  # every jittered lift count within this share of the mean count, the owner's stability bar


@pytest.mark.timeout(1800)  # its JITTERS + 1 Hochzeiger Extends, each minutes on a 4-core test runner
def test_lassos_that_differ_by_a_planning_cell_give_extensions_of_about_as_many_lifts(rules_text: str) -> None:
    """Regression: a share switch and a per-system stop made a sub-pixel lasso change give 4 to 32 lifts.

    The extension holds the number of lifts real domains hold per skiable area, so a lasso whose vertices move by up
    to one planning cell holds about as many lifts as the drawn one.
    """
    base = lasso_of(name="hochzeiger", shrink=0.10)
    ll = np.asarray(base, dtype=np.float64)
    frame = frame_for(lonlat=ll)
    rng = np.random.default_rng(JITTER_SEED)
    counts: list[int] = []
    for k in range(JITTERS + 1):
        s = loaded_session(
            rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger")
        )
        step = s.rules.calibration.grid_plan_m
        moved = frame.xy_of(lonlat=ll) + rng.uniform(-step, step, size=ll.shape) * int(k > 0)
        lasso = frame.lonlat_of(xy=moved).tolist()
        out = call(session=s, method="extend", args={"lasso": lasso}, buf=None)
        counts.append(sum(len(p["lifts"]) for p in out["state"]["proposals"]))
    assert min(counts) > 0
    mean = float(np.mean(counts))
    assert all(abs(c - mean) <= max(1.0, STABLE_BAND * mean) for c in counts), counts


def test_the_extension_holds_as_many_lifts_as_real_domains_hold_per_skiable_area(rules_text: str) -> None:
    """Regression: a learned bar on what a system serves per length of lift rejected systems, then a retry relaxed it.

    No learned measure rejects a system: every round admits its best one while the lift count real domains hold per
    skiable area leaves room for another lift, so no room proposes nothing and ample room still proposes.
    """
    lasso = lasso_of(name="hochzeiger", shrink=0.10)
    out = {}
    for density in (1e-9, 1e9):
        d = json.loads(rules_text)
        d["commonness"]["lifts_per_km2"] = density
        s = loaded_session(
            rules_text=json.dumps(d), areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger")
        )
        out[density] = call(session=s, method="extend", args={"lasso": lasso}, buf=None)
    assert out[1e-9]["refused"]["reason"].text == "no_valid_extension"
    assert out[1e9]["state"]["proposals"]
    assert_inside(out=out[1e9], lasso=lasso)


def off_the_network(*, ctx: Ctx, s: Session, p: Proposal) -> tuple[Node, GenRun]:
    """A run from the top of p's lift to a new station beyond the walk distance of every slope, and that station.

    Its measures are those of p's own run, which the gate never reads: only where its ends lie.
    """
    grown = working_model(base=s.model, proposals=[p])
    taken = np.vstack([ctx.frame.xy_of(lonlat=sl.coords[:, :2]) for sl in grown.slopes.values()])
    cells = ctx.pg.xy(cells=np.arange(ctx.pg.n))
    gap = np.asarray(cKDTree(taken).query(cells)[0], dtype=np.float64)
    assert gap.max() > s.rules.hubs.walk_m
    far_ll = ctx.frame.lonlat_of(xy=cells[int(np.argmax(gap))][None, :])[0, :]
    start = node_of(nodes=p.nodes, model=s.model, ref=p.lifts[0].top)
    stray = Node(id="new:stray", lon=far_ll.item(0), lat=far_ll.item(1), z=start.z)
    t = np.linspace(0.0, 1.0, len(p.runs[0].lonlat))[:, None]
    line = start.lonlat[None, :] * (1.0 - t) + stray.lonlat[None, :] * t
    return stray, GenRun(start=start.id, end=stray.id, lonlat=line, run=p.runs[0].run)


def test_a_system_the_gate_refuses_only_for_a_further_run_keeps_its_own_runs_and_is_admitted(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: a system whose one further run ended off the network failed the SCC gate whole and was lost.

    The further run ends at a station beyond the walk distance of everything, from which no way leads back.
    """
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = design_network(ctx=ctx)
    p = next(q for q in s.proposals if not q.depends_on)
    own = with_runs(
        ctx=ctx,
        net=net,
        sys=system_of(ctx=ctx, net=net, p=p, fitting=(p.lifts[0].geo.lift_type,), value=0.0),
        runs=p.runs,
    )
    stray, off = off_the_network(ctx=ctx, s=s, p=p)
    sys = with_runs(ctx=ctx, net=net, sys=replace(own, nodes={**own.nodes, stray.id: stray}), runs=(*own.runs, off))
    whole = Proposal(id="p1", depends_on=(), nodes=sys.nodes, runs=sys.runs, lifts=(sys.lift,), score=0.0)
    assert not scc_gate(ctx=ctx, proposals=[whole])
    held = gated(ctx=ctx, net=net, sys=sys)
    assert held is not None
    assert held.runs == own.runs
    assert admit(ctx=ctx, net=net, systems=[sys]) == 1
    assert [(r.start, r.end) for r in ctx.proposals[0].runs] == [(r.start, r.end) for r in own.runs]


# The accepted design's session, the design before, the lasso and the extension's answer that showed the proposals.
Accepted = tuple[Session, Model, list[list[float]], J]


@shared_fixture
def accepted(rules_text: str) -> Accepted:
    """The hochzeiger design with every proposal of its extension accepted, the design before, the lasso and the answer.

    One Extend serves every test that only reads the accepted design, as each Hochzeiger Extend takes minutes.
    """
    lasso = lasso_of(name="hochzeiger", shrink=0.10)
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    before = s.model
    out = call(session=s, method="extend", args={"lasso": lasso}, buf=None)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    return s, before, lasso, out


def test_a_proposal_draws_its_lifts_straight_and_accepting_lays_out_their_pylons(accepted: Accepted) -> None:
    """Owner rule: a proposal computes no pylons; they are laid out once it is accepted, as for a lift the user places.

    Regression (owner): a proposed lift drawn as the straight chord between its stations passed through a ridge. Each
    proposed lift lies straight in plan between its stations, at the station height over the terrain under it, so it
    never passes through the ground, and carries no pylons; each accepted one is built with its full layout.
    """
    s, before, _, shown = accepted
    window = s.win()
    proposed = [x for p in shown["state"]["proposals"] for x in p["lifts"]]
    assert proposed
    for x in proposed:
        assert "pylons" not in x
        assert "n_pylons" not in x["stats"]
        cable = x["cable"].floats
        plan = frame_for(lonlat=cable[:, :2]).xy_of(lonlat=cable[:, :2])
        chord = plan[-1, :] - plan[0, :]
        across = np.abs(np.cross(chord, plan - plan[0, :])) / np.hypot(*chord)
        assert across.max() < 1.0, x["id"].text  # straight in plan to the rounding of the answer
        ground = elevation(window=window, lon=cable[:, 0], lat=cable[:, 1])
        assert np.all(cable[:, 2] > ground), x["id"].text  # never through the ground
    built = [x for x in decoded(text=json.dumps(s.state()), where="state")["lifts"] if x["id"].text not in before.lifts]
    assert len(built) == len(proposed)
    for x in built:
        assert x["strict"].value is True, x["id"].text
        assert len(x["pylons"]) == len(x["pylon_along"]) == x["stats"]["n_pylons"].num
    assert sum(len(x["pylons"]) for x in built) > 0


def test_an_accepted_lifts_platforms_stand_on_their_own_terrain_not_on_a_far_station_level(accepted: Accepted) -> None:
    """Owner rule: only neighbouring platforms within the merge distance share a level, never chained beyond it.

    Regression (owner): the Hochzeiger extension's top stations chained over two kilometres onto the highest top, so
    platforms stood up to 1.3 km above their own terrain on fill banks falling to the valley, and no cable cleared
    them; every platform now stands within a norm bank across the merge distance of its own terrain.
    """
    s, before, _, _ = accepted
    reach = BANK_SLOPE * s.rules.hubs.merge_m
    for key, info in s.der().lifts.items():
        terrain = (info.geo.bottom.item(2), info.geo.top.item(2))
        assert all(abs(level - z) <= reach for level, z in zip(info.levels, terrain, strict=True)), key
        assert info.geo.strict or key in before.lifts, key


def stations_beside_runs(*, ctx: Ctx, s: Session) -> list[Node]:
    """Stations halfway between the merge and the link distance beside the middle of each run in the lasso."""
    hubs = s.rules.hubs
    out: list[Node] = []
    for slope in s.model.slopes.values():
        xy = ctx.frame.xy_of(lonlat=slope.coords[:, :2])
        mid = len(xy) // 2
        inside = len(xy) >= 3 and bool(points_in_polygon(points_xy=xy[mid : mid + 1], polygon_xy=ctx.lasso_xy).all())
        if inside:
            tangent = xy[mid + 1] - xy[mid - 1]
            normal = np.asarray([-tangent[1], tangent[0]]) / np.hypot(*tangent)
            for side in (1.0, -1.0):
                ll = ctx.frame.lonlat_of(xy=(xy[mid] + side * normal * (hubs.merge_m + hubs.link_m) / 2)[None, :])[0, :]
                z = elevation(window=s.win(), lon=ll[:1], lat=ll[1:]).item(0)
                out.append(Node(id="new:n0", lon=ll.item(0), lat=ll.item(1), z=z))
        elif not inside:
            continue
        else:
            assert_never(inside)
    return out


def test_a_station_beside_a_run_it_cannot_be_reached_from_moves_onto_that_run(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression (the owner's Höllkar 11): a station close to a slope snaps onto it, so skiers on the slope reach it.

    A bottom within the link distance of a run moves onto the run, since no walk joins a station to a run passing by;
    there it is a stop of that run, which then joins it.
    """
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = design_network(ctx=ctx)
    lines = [ctx.frame.xy_of(lonlat=x.coords[:, :2]) for x in s.model.slopes.values()]
    moved = [m for n in stations_beside_runs(ctx=ctx, s=s) if (m := onto_run(ctx=ctx, net=net, node=n))]
    assert moved
    for m in moved:
        at = ctx.frame.xy_of(lonlat=m.lonlat[None, :])
        gaps = [project_onto_segments(points_xy=at, a=line[:-1], b=line[1:])[0].min() for line in lines]
        k = int(np.argmin(gaps))
        assert gaps[k] < 1.0  # on a run


def station_on_run(*, model: Model, slope: Slope) -> tuple[Model, Node]:
    """The design with a new station at the middle vertex of a run, the top of a lift from a bottom no run is near.

    The lift only keeps the station a node of the model; it is no ski edge, and its bottom lies far from every run.
    """
    lon, lat, z = slope.coords[len(slope.coords) // 2].tolist()
    node = Node(id="new:n0", lon=lon, lat=lat, z=z)
    b = Builder.of(model=model)
    b.nodes[node.id] = node
    b.nodes["new:n1"] = Node(id="new:n1", lon=lon + 0.2, lat=lat + 0.2, z=z - 100.0)
    b.lifts["new:l0"] = Lift(
        id="new:l0",
        name=None,
        placeholder=False,
        sources=(),
        lift_type=LiftType.CHAIRLIFT,
        bottom="new:n1",
        top=node.id,
        capacity=None,
        seats=None,
        rides_down=False,
    )
    return b.done(), node


def ski_reach(*, graph: SkiGraph, node_id: str) -> NDArray[np.bool_]:
    """Per graph node whether a skier reaches it on runs and walks from a node."""
    ski = edge_adjacency(graph=graph, edges=ski_edges(graph=graph), reverse=False)
    return reached(adj=ski, sources=np.asarray([graph.index(node_id=node_id)], dtype=np.intp))


def test_a_new_station_on_a_run_reaches_on_skis_what_the_grown_graph_gives_it(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression (round 21, the Fimbatal reach): a new station on a run counted as reaching nothing on skis.

    A frontier lift whose bottom splits a run was scored as a lift that connects nowhere, so the room went to infill.
    The grown graph makes such a station a stop of the run: it skis on down the run and the run's skiers reach it, and
    a system's purposes read it so wherever no walk joins it to anything else.
    """
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = design_network(ctx=ctx)
    checked: list[bool] = []
    splittable = [x for x in s.model.slopes.values() if len(x.coords) >= 3 and len(x.coords) // 2 not in x.breaks]
    for slope in splittable:
        grown, node = station_on_run(model=s.model, slope=slope)
        graph = build_graph(model=grown, window=s.win(), rules=s.rules)
        k = graph.index(node_id=node.id)
        walked = any(
            kind == EdgeKind.WALK and k in {u, v}
            for kind, u, v in zip(graph.edge_kind, graph.edge_u.tolist(), graph.edge_v.tolist(), strict=True)
        )
        if not walked:
            bottoms = np.asarray([graph.index(node_id=x.bottom) for x in s.model.lifts.values()], dtype=np.intp)
            to_bottom = skis_to_a_bottom(ctx=ctx, net=net, nodes={node.id: node}, ref=node.id)
            assert to_bottom == bool(ski_reach(graph=graph, node_id=node.id)[bottoms].any())
            reached_from_start = ski_reach(graph=graph, node_id=slope.nodes[0]).item(k)
            assert (
                reaches_on_skis(ctx=ctx, net=net, nodes={node.id: node}, start=slope.nodes[0], end=node.id)
                == reached_from_start
            )
            checked.append(to_bottom)
        elif walked:
            continue
        else:
            assert_never(walked)
    assert any(checked)


def test_two_new_stations_on_one_stretch_of_a_run_reach_each_other_downhill_only(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: two new stations on one sub-edge of a run were each reduced to its ends, neither reaching the other.

    The upper one skis down the run to the lower one; the lower one never reaches the upper one.
    """
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = design_network(ctx=ctx)
    sub_edges = Counter(
        e for e, k in zip(net.graph.edge_entity, net.graph.edge_kind, strict=True) if k == EdgeKind.SLOPE
    )
    whole = [x for x in s.model.slopes.values() if sub_edges[x.id] == 1 and len(x.coords) >= 7]
    assert whole
    checked = 0
    for slope in whole:
        n = len(slope.coords)
        upper, lower = (
            Node(id=f"t:{name}", lon=float(c[0]), lat=float(c[1]), z=float(c[2]))
            for name, c in (("upper", slope.coords[n // 3]), ("lower", slope.coords[2 * n // 3]))
        )
        nodes = {upper.id: upper, lower.id: lower}
        on_this = [set(stop_places(ctx=ctx, net=net, node=x)[0].tolist()) for x in (upper, lower)]
        if on_this[0] == on_this[1] and len(on_this[0]) == 1:
            assert reaches_on_skis(ctx=ctx, net=net, nodes=nodes, start=upper.id, end=lower.id)
            assert not reaches_on_skis(ctx=ctx, net=net, nodes=nodes, start=lower.id, end=upper.id)
            checked += 1
        elif not (on_this[0] == on_this[1] and len(on_this[0]) == 1):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
    assert checked


def test_every_generated_bottom_is_reached_from_the_runs_beside_it(
    accepted: Accepted,
) -> None:
    """Regression (the owner's Höllkar 11 and 13): no new bottom stands beside a run its skiers cannot board it from.

    No walk joins a station to a run passing by, so every run within the link distance of a new bottom is one it stands
    on or one a connecting slope joins to it, never one left beside it.
    """
    s, before, lasso, _ = accepted
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    net = design_network(ctx=ctx)
    for lid, x in s.model.lifts.items():
        if lid not in before.lifts and x.bottom not in before.nodes:
            assert not beside_runs(ctx=ctx, segs=net.segs, node=s.model.nodes[x.bottom]).linked
        elif not (lid not in before.lifts and x.bottom not in before.nodes):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)


def test_accepting_an_extension_lands_no_node_of_its_proposals_anywhere_else(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: accept landed proposal nodes beside a slope onto its line, so a station had unjoined runs beside it.

    Every node a proposal makes stands where accept's landing leaves it: landing the proposals' stations and run ends
    on the lines beside them, up to the merge distance away, keeps each of them, or the node it becomes, in its place.
    """
    s, _, _, _ = extended
    model = working_model(base=s.model, proposals=s.proposals)
    own = {n for p in s.proposals for n in p.nodes}
    ends = {n for x in model.slopes.values() for n in (x.nodes[0], x.nodes[-1])}
    stations = {n for x in model.lifts.values() for n in (x.bottom, x.top)}
    refs = sorted(own & (ends | stations))
    landed = landed_on_lines(model=model, nodes=refs, window=s.win(), rules=s.rules)
    now = {**{n: n for n in refs}, **renamed_nodes(before=model, after=landed)}
    frame = frame_for(lonlat=model.lonlats(ids=refs))
    after = frame.xy_of(lonlat=landed.lonlats(ids=[now[n] for n in refs]))
    moved = np.hypot(*(after - frame.xy_of(lonlat=model.lonlats(ids=refs))).T)
    assert float(moved.max()) <= COORD_STEP_M, [
        n for n, d in zip(refs, moved.tolist(), strict=True) if d > COORD_STEP_M
    ]


def test_every_new_station_is_skied_to_from_the_runs_above_it_and_skis_to_the_runs_below(
    accepted: Accepted,
) -> None:
    """Owner rule (the Bidnerspitze case): no dead end stays beside a new station.

    A run within the longest walk that a skier skis down from to a new station, or down to from a new top, is joined to
    it on skis, by a walk or a connecting slope; a skier leaves a bottom station by its lift, never walking out of it.
    """
    s, before, lasso, _ = accepted
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    graph = build_graph(model=s.model, window=s.win(), rules=s.rules)
    adj = edge_adjacency(graph=graph, edges=ski_edges(graph=graph), reverse=False)
    new = [
        ref
        for lid, x in s.model.lifts.items()
        if lid not in before.lifts
        for ref in (x.bottom, x.top)
        if ref not in before.nodes
    ]
    tops = {x.top for x in s.model.lifts.values()}
    pairs = [
        (
            ref,
            slope,
            beside_runs(
                ctx=ctx,
                segs=segments_of(lines=[ctx.frame.xy_of(lonlat=slope.coords[:, :2])]),
                node=s.model.nodes[ref],
            ),
        )
        for ref in new
        for slope in s.model.slopes.values()
        if ref not in slope.nodes
    ]
    for ref, slope, near in pairs:
        k = graph.index(node_id=ref)
        start, end = graph.index(node_id=slope.nodes[0]), graph.index(node_id=slope.nodes[-1])
        assert not len(near.down_from) or reached(adj=adj, sources=np.asarray([start], dtype=np.intp)).item(k), slope.id
        left = ref in tops and len(near.down_to)
        assert not left or reached(adj=adj, sources=np.asarray([k], dtype=np.intp)).item(end), slope.id


def test_accepting_an_extension_shares_one_node_at_every_crossing_and_no_vertex_holds_two(
    accepted: Accepted,
) -> None:
    """Regression: accept crashed with a slope whose breaks (0, 1, 1, ...) repeated a vertex.

    A crossing on a vertex that already holds a chain node is that node; accepted runs that cross the design's runs
    share one node with them, and every slope still has one chain node per vertex at most.
    """
    s, _, _, _ = accepted
    assert all(list(x.breaks) == sorted(set(x.breaks)) for x in s.model.slopes.values())
    ids = sorted(s.model.nodes)
    runs = runs_of(model=s.model, index={n: k for k, n in enumerate(ids)})
    search = search_of(runs=runs, nodes=s.model.lonlats(ids=ids))
    merge_m = s.rules.hubs.merge_m
    left = crossings(
        search=search,
        spacing=s.rules.calibration.grid_route_m,
        stops=node_stops(search=search, merge_m=merge_m),
        merge_m=merge_m,
    )
    assert left.on_a.run.size == 0


def test_no_generated_lift_top_is_reached_only_over_black_runs(
    accepted: Accepted,
) -> None:
    """Owner rule (never black-only connections): every proposed lift's top is reached without skiing a black run."""
    s, before, _, _ = accepted
    graph = build_graph(model=s.model, window=s.win(), rules=s.rules)
    black = design_black(model=s.model, window=s.win(), rules=s.rules, cache=s.cache)
    adj = edge_adjacency(graph=graph, edges=non_black_edges(graph=graph, black=black), reverse=False)
    # The design's objects keep their ids through the accept; a station beside a slope now stands on its line.
    design = {n for k, sl in s.model.slopes.items() if k in before.slopes for n in sl.nodes}
    design |= {n for k, x in s.model.lifts.items() if k in before.lifts for n in (x.bottom, x.top)}
    at = reached(adj=adj, sources=np.asarray([graph.index(node_id=n) for n in sorted(design)], dtype=np.intp))
    for lid, x in s.model.lifts.items():
        if lid not in before.lifts:
            assert at[graph.index(node_id=x.top)]
        elif not (lid not in before.lifts):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)


def test_a_lift_whose_top_only_a_black_run_leads_to_fails_the_gate(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Owner rule: the same proposal passes when the run to its lift is blue or red and fails when that run is black."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    every = frozenset(s.model.slopes)
    found = any(
        scc_gate(ctx=replace(ctx, anchors=frozenset({a}), black=frozenset(), gates={}), proposals=[p])
        and not scc_gate(ctx=replace(ctx, anchors=frozenset({a}), black=every, gates={}), proposals=[p])
        for p in s.proposals
        for a in sorted(ctx.anchors)
    )
    if found:
        return
    elif not found:
        pytest.fail("no proposal is reached from a node of its network over runs alone")
    else:
        assert_never(found)


def test_every_new_station_is_a_place_of_its_own(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: every new station lies beyond the merge distance of every other station, each end at its own place.

    The spacing check once put both new stations of a system at its fresh one and skipped the network station, new too
    where it splits a run. Only the merge distance bounds the spacing; the learned median separation only ranks.
    """
    s, out, lasso, _ = extended
    assert "state" in out, out.value
    model = working_model(base=s.model, proposals=s.proposals)
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    ids = sorted({n for x in model.lifts.values() for n in (x.bottom, x.top)})
    xy = frame.xy_of(lonlat=model.lonlats(ids=ids))
    new = np.asarray([n not in s.model.nodes for n in ids], dtype=np.bool_)
    gaps = np.hypot(*(xy[new][:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    gaps[np.arange(int(new.sum())), np.flatnonzero(new)] = np.inf  # a station is no neighbour of itself
    assert bool(np.all(gaps > s.rules.hubs.merge_m)), float(np.min(gaps, initial=np.inf))


def test_the_mix_quantile_holds_for_any_number_of_lifts(rules: Rules) -> None:
    """Regression: the binomial coefficients of many lifts overflowed a float, so the mix raised past about 1000."""
    for t in GENERATABLE:
        counts = [mix_most(rules=rules, lift_type=t, n=n) for n in (0, 1, 10, 100, 5000)]
        assert counts[0] == 0
        assert all(0 <= c <= n for c, n in zip(counts, (0, 1, 10, 100, 5000), strict=True))
        assert counts == sorted(counts)


def test_a_type_further_above_its_learned_share_ranks_lower_and_is_never_refused(rules: Rules) -> None:
    """Owner rule: the type mix ranks and never gates; it replaced a cap at the binomial p99 room.

    The commonness of the mix with one more lift of a type is 1 while the type stays at its share and falls with every
    further lift of it, however many there are, and never reaches 0.
    """
    for t in GENERATABLE:
        logs = [log_mix(rules=rules, lift_type=t, counts={u: k * (u == t) for u in GENERATABLE}) for k in range(40)]
        assert logs[0] <= 0.0
        assert all(b < a for a, b in itertools.pairwise(logs[2:]))
        assert all(math.isfinite(x) for x in logs)
    below = {LiftType.CHAIRLIFT: 10, LiftType.GONDOLA: 3, LiftType.AERIAL_TRAM: 7}  # both below their shares of 20
    assert all(log_mix(rules=rules, lift_type=t, counts=below) >= 0.0 for t in (LiftType.CHAIRLIFT, LiftType.GONDOLA))


def test_the_finished_extension_is_a_fixed_point_of_the_prune(
    extended: tuple[Session, J, list[list[float]], Recorder],
) -> None:
    """Regression: a lift removed after the last prune could leave a dead end behind; the finish is a fixed point."""
    s, _, lasso, _ = extended
    ctx = hand_ctx(s=s, lasso=lasso, n_generated=dict.fromkeys(GENERATABLE, 0))
    ctx.proposals[:] = list(s.proposals)
    assert not prune_dead_ends(ctx=ctx)
    assert [p.id for p in ctx.proposals] == [p.id for p in s.proposals]


def test_a_tail_joins_the_interior_and_only_falls_where_percentiles_tie() -> None:
    """Regression: a tail started at the fixed extreme mass, so tied top percentiles made S rise beyond p99.

    With p99 == p100 the interior leaves half a percent at p99, and the tail starts there; a degenerate table without
    a spread from p95 to p99 has nothing beyond p99.
    """
    values = [float(k) for k in range(99)] + [99.0, 99.0]
    q = Quantiles(values=tuple(values))
    x = np.linspace(90.0, 140.0, 501)
    upper = log_upper(x=x, q=q)
    assert bool(np.all(np.diff(upper) <= 0.0))
    assert math.isclose(math.exp(log_upper(x=np.asarray([99.0 + 1e-9]), q=q).item(0)), 0.005, rel_tol=1e-6)
    lower = log_lower(x=-x + 99.0, q=Quantiles(values=tuple(99.0 - v for v in reversed(values))))
    assert bool(np.all(np.diff(lower) <= 0.0))
    flat = Quantiles(values=tuple([float(k) for k in range(95)] + [95.0] * 6))
    assert np.isneginf(log_upper(x=np.asarray([96.0]), q=flat).item(0))
