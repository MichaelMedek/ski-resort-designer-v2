# Copyright (c) 2026 Michael Medek
"""The glide rule: the energy balance of a skier on a run, its gate on generated runs and its warning on sketches."""

import math
from dataclasses import replace

import numpy as np
import pytest
from backtest import CONNECT_CASES, call, case_tops, connect_session, tops_and_lasso
from conftest import J, load_area, load_window, loaded_session
from conftest import call as call_api

from skicore.api import Session
from skicore.constants import GLIDE_FRICTION, GRAVITY_M_S2, KMH_PER_M_S, METRES_PER_DEG
from skicore.derive import Loaded, derive, measure_slope, new_cache, skied_as_mapped
from skicore.geo import F64, LocalFrame, frame_for
from skicore.glide import (
    AT_REST,
    CRUISE_HEAD_M,
    DRAG_PER_M,
    NO_JOINS,
    Joins,
    entry_heads,
    glide,
    joins_of,
    new_glide_memo,
    node_head,
    profile_key,
    push_head,
    slope_passes,
)
from skicore.graph import EdgeKind, SkiGraph, build_graph, skiable_labels
from skicore.jsonvalue import json_arr, json_obj, json_str
from skicore.junctions import slope_arc
from skicore.kinds import LiftType
from skicore.loading import same_object_tol
from skicore.model import Builder, Lift, Model, Node, Slope, Source, frozen_map
from skicore.polyline import LineMeasure
from skicore.rules import Rules

TINY = 1e-12


def _line(*, s: F64, z: F64) -> LineMeasure:
    """A straight line along x with the given heights; only its length and heights enter the glide rule."""
    n = len(s)
    zeros = np.zeros(n)
    return LineMeasure(
        xy=np.column_stack([s, zeros]),
        z=z,
        s=s,
        grade=np.zeros(n - 1),
        steepness=zeros,
        cross=zeros,
        bend=zeros,
        fall_bearing=zeros,
    )


def _integrated_push(*, s: F64, z: F64, dl: float) -> float:
    """The push by a fine explicit integration of the energy balance, cap and push included, as a check."""
    h = 0.0
    push = 0.0
    for k in range(len(s) - 1):
        ds, dz = s[k + 1] - s[k], z[k + 1] - z[k]
        slope_len = math.hypot(ds, dz)
        a = (-dz - GLIDE_FRICTION * ds) / slope_len
        for _ in range(round(slope_len / dl)):
            h += (a - DRAG_PER_M * h) * dl
            if h < 0.0:
                push += -h
                h = 0.0
            elif not (h < 0.0):
                pass  # the other case leaves everything as it is
            else:
                msg = "unreachable: the condition holds or not"
                raise ValueError(msg)
            h = min(h, CRUISE_HEAD_M)
    return push


def test_a_skier_at_rest_on_a_level_line_pushes_against_friction_all_the_way() -> None:
    s = np.linspace(0.0, 500.0, 17)
    level = _line(s=s, z=np.full_like(s, 2000.0))
    assert push_head(m=level, entry_head=AT_REST) == pytest.approx(GLIDE_FRICTION * 500.0)


def test_a_steep_line_glides_and_its_speed_is_capped_at_the_cruising_speed() -> None:
    s = np.linspace(0.0, 600.0, 21)
    assert push_head(m=_line(s=s, z=2000.0 - 0.3 * s), entry_head=AT_REST) < TINY
    assert math.sqrt(2.0 * GRAVITY_M_S2 * CRUISE_HEAD_M) * KMH_PER_M_S == pytest.approx(44.5)


def test_the_exact_step_agrees_with_a_fine_integration_of_the_energy_balance() -> None:
    """A steep start, a long flat, a counter-climb and a gentle finish: only the flat and the climb need a push."""
    s = np.asarray([0.0, 100.0, 200.0, 300.0, 600.0, 900.0, 950.0, 1000.0, 1300.0])
    z = np.asarray([2000.0, 1970.0, 1940.0, 1910.0, 1905.0, 1900.0, 1906.0, 1910.0, 1890.0])
    exact = push_head(m=_line(s=s, z=z), entry_head=AT_REST)
    assert exact > 0.0
    assert exact == pytest.approx(_integrated_push(s=s, z=z, dl=0.01), rel=1e-3)


def test_a_flat_stretch_after_a_long_steep_descent_still_pushes_because_skiers_brake() -> None:
    """Regression: the drop of a long steep section carried a skier over any flat; real skiers brake to cruise."""
    s = np.asarray([0.0, 1500.0, 1800.0])
    z = np.asarray([2600.0, 2150.0, 2150.0])
    flat_push = GLIDE_FRICTION * 300.0 - CRUISE_HEAD_M  # drag only adds to it
    assert push_head(m=_line(s=s, z=z), entry_head=AT_REST) > flat_push > 0.0


def _node(*, nid: str, x: float, z: float) -> Node:
    return Node(id=nid, lon=10.0 + x / 76000.0, lat=47.0, z=z)


def _straight(*, n: int) -> F64:
    """N vertices about 7 m apart along a parallel, the line of a synthetic slope."""
    return np.column_stack((10.0 + 1e-4 * np.arange(n), np.full(n, 47.0), np.zeros(n)))


def _slope(*, sid: str, nodes: tuple[str, str], n: int) -> Slope:
    return Slope(
        id=sid,
        name=None,
        placeholder=False,
        sources=(),
        nodes=nodes,
        breaks=(0, n - 1),
        coords=_straight(n=n),  # the glide reads the measures given; the line only needs real segments
        sketch=_straight(n=2)[:, :2],
        difficulty=None,
    )


def chain_graph(*, model: Model) -> SkiGraph:
    """The resort graph of a synthetic design without terrain: one sub-edge per segment between chain nodes."""
    ids = tuple(sorted(model.nodes))
    at = {n: k for k, n in enumerate(ids)}
    rows = [
        (at[a], at[b], x.id, slope_arc(slope=x)[i], slope_arc(slope=x)[j])
        for x in model.slopes.values()
        for a, b, i, j in zip(x.nodes[:-1], x.nodes[1:], x.breaks[:-1], x.breaks[1:], strict=True)
    ]
    lonlat = np.asarray([model.nodes[n].lonlat for n in ids], dtype=np.float64)
    frame = LocalFrame(lon0=float(lonlat[0, 0]), lat0=float(lonlat[0, 1]))
    return SkiGraph(
        frame=frame,
        node_ids=ids,
        n_model=len(ids),
        lonlat=lonlat,
        xy=frame.xy_of(lonlat=lonlat),
        z=np.asarray([model.nodes[n].z for n in ids], dtype=np.float64),
        edge_u=np.asarray([r[0] for r in rows], dtype=np.int64),
        edge_v=np.asarray([r[1] for r in rows], dtype=np.int64),
        edge_kind=tuple(EdgeKind.SLOPE for _ in rows),
        edge_entity=tuple(r[2] for r in rows),
        edge_s0=np.asarray([r[3] for r in rows], dtype=np.float64),
        edge_s1=np.asarray([r[4] for r in rows], dtype=np.float64),
        edge_length=np.asarray([r[4] - r[3] for r in rows], dtype=np.float64),
        edge_drop=np.zeros(len(rows)),
        hub_links=(),
        hub_kinds=(),
        positions=at,
    )


def _valley() -> tuple[Model, dict[str, LineMeasure]]:
    """A lift top A, a steep run A-B, then a 60 m flat B-C to the lift's bottom C, and a flat C-D beyond."""
    steep_s = np.linspace(0.0, 600.0, 21)
    flat_s = np.linspace(0.0, 60.0, 5)
    measures = {
        "s1": _line(s=steep_s, z=2400.0 - 0.3 * steep_s),
        "s2": _line(s=flat_s, z=np.full_like(flat_s, 2220.0)),
        "s3": _line(s=flat_s, z=np.full_like(flat_s, 2220.0)),
    }
    nodes = {
        "A": _node(nid="A", x=0.0, z=2400.0),
        "B": _node(nid="B", x=600.0, z=2220.0),
        "C": _node(nid="C", x=660.0, z=2220.0),
        "D": _node(nid="D", x=720.0, z=2220.0),
    }
    b = Builder(
        alpinfans_version="test",
        resort_ids=[],
        nodes=nodes,
        slopes={
            "s1": _slope(sid="s1", nodes=("A", "B"), n=21),
            "s2": _slope(sid="s2", nodes=("B", "C"), n=5),
            "s3": _slope(sid="s3", nodes=("C", "D"), n=5),
        },
        lifts={
            "l1": Lift(
                id="l1",
                name=None,
                placeholder=False,
                sources=(),
                lift_type=LiftType.CHAIRLIFT,
                bottom="C",
                top="A",
                capacity=None,
                persons=None,
                rides_down=False,
            )
        },
        deleted=[],
        counters=dict(frozen_map(d={"node": 4, "slope": 3, "lift": 1})),
    )
    return b.done(), measures


def test_a_run_starting_where_another_arrives_carries_its_speed_and_a_lift_top_starts_at_rest() -> None:
    """The owner's entry speed: a flat run fed by a steep one glides where it would stall from a standstill."""
    model, measures = _valley()
    heads = entry_heads(model=model, graph=chain_graph(model=model), measures=measures, memo=new_glide_memo())
    assert node_head(heads=heads, node="A") < TINY  # a lift top is left at rest
    assert node_head(heads=heads, node="B") == pytest.approx(CRUISE_HEAD_M)  # braked to cruise at the bottom
    flat = measures["s2"]
    assert push_head(m=flat, entry_head=AT_REST) == pytest.approx(GLIDE_FRICTION * 60.0)
    assert push_head(m=flat, entry_head=node_head(heads=heads, node="B")) < TINY
    # Along the chain the flat beyond carries what reaches the end of the first flat, less than the cruising head.
    carried = glide(m=flat, entry_head=CRUISE_HEAD_M, joins=NO_JOINS).heads.item(-1)
    assert 0.0 < carried < CRUISE_HEAD_M
    assert node_head(heads=heads, node="C") == pytest.approx(carried)


def _steep_with_stop() -> tuple[Model, dict[str, LineMeasure]]:
    """A steep run A-C and a flat run from N, a node beside its middle, on to D."""
    steep_s = np.linspace(0.0, 600.0, 21)
    flat_s = np.linspace(0.0, 60.0, 5)
    measures = {
        "s1": _line(s=steep_s, z=2400.0 - 0.3 * steep_s),
        "s2": _line(s=flat_s, z=np.full_like(flat_s, 2310.0)),
    }
    xy = np.column_stack((steep_s, np.zeros(steep_s.size)))
    coords = np.column_stack((10.0 + xy[:, 0] / 76000.0, np.full(steep_s.size, 47.0), measures["s1"].z))
    steep = Slope(
        id="s1",
        name=None,
        placeholder=False,
        sources=(),
        nodes=("A", "C"),
        breaks=(0, 20),
        coords=coords,
        sketch=coords[[0, -1], :2],
        difficulty=None,
    )
    model = Builder(
        alpinfans_version="test",
        resort_ids=[],
        nodes={
            "A": _node(nid="A", x=0.0, z=2400.0),
            "C": _node(nid="C", x=600.0, z=2220.0),
            "N": _node(nid="N", x=300.0, z=2310.0),
            "D": _node(nid="D", x=360.0, z=2310.0),
        },
        slopes={"s1": steep, "s2": _slope(sid="s2", nodes=("N", "D"), n=5)},
        lifts={},
        deleted=[],
        counters=dict(frozen_map(d={"node": 4, "slope": 2, "lift": 0})),
    ).done()
    return model, measures


def test_a_run_starting_at_a_stop_of_a_steep_run_is_entered_with_that_runs_speed() -> None:
    """Regression: heads travelled only between chain nodes, so a run from a stop the graph makes started at rest.

    The flat run starts at N, which lies beside the steep run's middle and is a stop of it, not one of its chain nodes.
    """
    model, measures = _steep_with_stop()
    steep = model.slopes["s1"]
    chain = chain_graph(model=model)
    arc = slope_arc(slope=steep)
    k = chain.edge_entity.index("s1")
    at = {n: i for i, n in enumerate(chain.node_ids)}
    # The graph splits the steep run at its stop N, halfway down.
    graph = replace(
        chain,
        edge_u=np.concatenate((chain.edge_u, [at["N"]])),
        edge_v=np.concatenate((np.where(np.arange(chain.edge_v.size) == k, at["N"], chain.edge_v), [at["C"]])),
        edge_kind=(*chain.edge_kind, EdgeKind.SLOPE),
        edge_entity=(*chain.edge_entity, "s1"),
        edge_s0=np.concatenate((chain.edge_s0, [arc[10]])),
        edge_s1=np.concatenate((np.where(np.arange(chain.edge_s1.size) == k, arc[10], chain.edge_s1), [arc[20]])),
        edge_length=np.concatenate((chain.edge_length, [arc[20] - arc[10]])),
        edge_drop=np.zeros(chain.edge_drop.size + 1),
    )
    heads = entry_heads(model=model, graph=graph, measures=measures, memo=new_glide_memo())
    arriving = glide(m=measures["s1"], entry_head=AT_REST, joins=NO_JOINS).heads.item(10)
    assert node_head(heads=heads, node="N") == pytest.approx(arriving)
    assert arriving > 0.0
    flat = measures["s2"]
    assert push_head(m=flat, entry_head=node_head(heads=heads, node="N")) < push_head(m=flat, entry_head=AT_REST)
    # Without the stop the run starts at rest, as it did before.
    at_rest = entry_heads(model=model, graph=chain, measures=measures, memo=new_glide_memo())
    assert node_head(heads=at_rest, node="N") < TINY


def test_a_cycle_of_runs_that_gains_head_on_every_lap_is_walked_once_per_run_and_never_crashes() -> None:
    """Regression: Villars crashed on load, its entry heads still growing after one pass per run.

    Two of its mapped runs join two nodes both ways and each samples the shared node's height on its own line, so
    every lap gains head and the heads settle only in the limit.
    """
    up_s = np.asarray([0.0, 11.5])
    down_s = np.asarray([0.0, 18.4])
    measures = {
        "c1": _line(s=up_s, z=np.asarray([1331.19, 1331.20])),
        "c2": _line(s=down_s, z=np.asarray([1333.13, 1331.19])),
    }
    model = Builder(
        alpinfans_version="test",
        resort_ids=[],
        nodes={"P": _node(nid="P", x=0.0, z=1331.9), "Q": _node(nid="Q", x=12.0, z=1331.2)},
        slopes={"c1": _slope(sid="c1", nodes=("P", "Q"), n=2), "c2": _slope(sid="c2", nodes=("Q", "P"), n=2)},
        lifts={},
        deleted=[],
        counters=dict(frozen_map(d={"node": 2, "slope": 2, "lift": 0})),
    ).done()
    heads = entry_heads(model=model, graph=chain_graph(model=model), measures=measures, memo=new_glide_memo())
    # The head at P holds at least the lap from rest at Q, and no head reaches the cruising head.
    from_rest = glide(m=measures["c2"], entry_head=AT_REST, joins=NO_JOINS).heads.item(-1)
    assert 0.0 < from_rest <= node_head(heads=heads, node="P") < CRUISE_HEAD_M
    assert node_head(heads=heads, node="Q") < CRUISE_HEAD_M


def test_the_heads_of_a_mapped_cycle_do_not_depend_on_runs_it_shares_no_node_with() -> None:
    """Regression: the walk was bounded by the whole design's run count, so loading another resort changed the heads.

    The cycle gains head on every lap; ten unrelated runs elsewhere add no lap to it.
    """
    up_s, down_s = np.asarray([0.0, 11.5]), np.asarray([0.0, 18.4])
    measures = {
        "c1": _line(s=up_s, z=np.asarray([1331.19, 1331.20])),
        "c2": _line(s=down_s, z=np.asarray([1333.13, 1331.19])),
    }
    nodes = {"P": _node(nid="P", x=0.0, z=1331.9), "Q": _node(nid="Q", x=12.0, z=1331.2)}
    slopes = {"c1": _slope(sid="c1", nodes=("P", "Q"), n=2), "c2": _slope(sid="c2", nodes=("Q", "P"), n=2)}

    def heads_with(*, far: int) -> dict[str, float]:
        more_nodes = {f"F{k}": _node(nid=f"F{k}", x=5000.0 + 100.0 * k, z=1000.0 - k) for k in range(far + 1)}
        more = {f"f{k}": _slope(sid=f"f{k}", nodes=(f"F{k}", f"F{k + 1}"), n=2) for k in range(far)}
        model = Builder(
            alpinfans_version="test",
            resort_ids=[],
            nodes={**nodes, **more_nodes},
            slopes={**slopes, **more},
            lifts={},
            deleted=[],
            counters=dict(frozen_map(d={"node": 2 + far + 1, "slope": 2 + far, "lift": 0})),
        ).done()
        flat = {k: _line(s=np.asarray([0.0, 100.0]), z=np.asarray([1000.0, 999.0])) for k in more}
        heads = entry_heads(
            model=model, graph=chain_graph(model=model), measures={**measures, **flat}, memo=new_glide_memo()
        )
        return {n: node_head(heads=heads, node=n) for n in nodes}

    assert heads_with(far=10) == heads_with(far=0)


# A sketch over the fixture's gentle valley side: the router builds a run that a skier has to push down.
_FLAT_SKETCH = [
    [10.751379707575353, 47.16345731469475],
    [10.755287456896696, 47.16862080764365],
    [10.759195206218038, 47.17378430059255],
]


def _slope_json(*, out: J, sid: str) -> J:
    (sl,) = [x for x in out["state"]["slopes"] if x["id"].text == sid]
    return sl


def test_a_sketch_a_skier_must_push_down_is_built_with_how_far_it_needs_pushing(rules_text: str) -> None:
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out = call_api(session=s, method="route_slope", args={"sketch": _FLAT_SKETCH}, buf=None)
    assert "state" in out, out.value
    sid = out["slope_id"].text
    sl = _slope_json(out=out, sid=sid)
    measures = {
        k: measure_slope(slope=v, window=s.win(), rules=s.rules, cache=s.cache) for k, v in s.model.slopes.items()
    }
    entry = node_head(
        heads=entry_heads(model=s.model, graph=s.der().graph, measures=measures, memo=new_glide_memo()),
        node=s.model.slopes[sid].nodes[0],
    )
    push = push_head(m=s.der().slopes[sid].m, entry_head=entry)
    assert push > s.rules.hubs.level_eps_m
    assert sl["push"].value == round(push)
    # Real slopes are skied as mapped and never carry it, however flat they are.
    assert all(x["push"].is_null for x in out["state"]["slopes"] if not x["source_id"].is_null)


def _joined_arlberg_kappl(*, rules_text: str) -> tuple[Session, bool]:
    """The second must-join pair connected with every proposal accepted, and whether its two tops are joined."""
    case = CONNECT_CASES[1]
    s = connect_session(rules_text=rules_text, case=case)
    _, lasso = tops_and_lasso(s=s, case=case)
    out = call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out, out
    props = json_arr(value=json_obj(value=out["state"], where="state")["proposals"], where="proposals")
    ids = [json_str(value=json_obj(value=p, where="proposal")["id"], where="id") for p in props]
    call(s=s, method="accept", args={"proposal_ids": ids}, buf=None)
    g = build_graph(model=s.model, window=s.win(), rules=s.rules)
    labels = skiable_labels(graph=g)
    after = case_tops(s=s, case=case)
    return s, bool(labels[g.index(node_id=after[0])] == labels[g.index(node_id=after[1])])


@pytest.mark.timeout(900)
def test_the_arlberg_kappl_join_holds_no_run_a_skier_has_to_push(rules_text: str) -> None:
    """Owner finding: the join proposed a 3.6 km run whose flats a skier coming from the top could only pole across.

    The join still joins both ways, and every proposed run glides from its start within the height noise.
    """
    s, joined = _joined_arlberg_kappl(rules_text=rules_text)
    assert joined
    measures = {
        k: measure_slope(slope=v, window=s.win(), rules=s.rules, cache=s.cache) for k, v in s.model.slopes.items()
    }
    heads = entry_heads(model=s.model, graph=s.der().graph, measures=measures, memo=new_glide_memo())
    proposed = [x for x in s.model.slopes.values() if not x.sources]
    assert proposed
    for x in proposed:
        entry = node_head(heads=heads, node=x.nodes[0])
        assert push_head(m=measures[x.id], entry_head=entry) <= s.rules.hubs.level_eps_m, x.name


def test_a_derive_after_a_one_node_drag_re_glides_only_the_affected_slopes_with_unchanged_results(
    hochzeiger: Session,
) -> None:
    """Regression: every derive re-walked the scalar glide of every slope up to once per slope.

    The memo keys each glide by the exact profile, joining heads and entry head, so after a drag only the slopes whose
    line, joins or entry head changed are walked again, or a slope reading a node a changed slope passes, walked on the
    way to its group's final heads, and every push equals the one an empty cache's derive gives.
    """
    s = hochzeiger

    def measures_of() -> dict[str, LineMeasure]:
        return {k: s.der().slopes[k].m for k in s.model.slopes}

    def glide_keys() -> dict[str, tuple[bytes, bytes, float]]:
        """Per slope what its glide is computed from: its profile, the heads joining it and its entry head."""
        ms = measures_of()
        heads = entry_heads(model=s.model, graph=s.der().graph, measures=ms, memo=new_glide_memo())
        passes = slope_passes(graph=s.der().graph, slopes=list(s.model.slopes.values()), measures=ms)
        joins = {k: joins_of(passes=passes[k], heads=heads) for k in ms}
        return {
            k: (
                profile_key(m=m),
                np.stack((joins[k].at, joins[k].heads)).tobytes(),
                node_head(heads=heads, node=s.model.slopes[k].nodes[0]),
            )
            for k, m in ms.items()
        }

    keys0 = glide_keys()
    known = set(s.cache.glides.table)
    ends = [x.nodes[-1] for x in sorted(s.model.slopes.values(), key=lambda x: x.id)]
    # Ends land on the slope lines beside them, so most end nodes join several slopes: those joining fewest first.
    single = sorted(ends, key=lambda n: sum(n in x.nodes for x in s.model.slopes.values()))
    # The first such end that moves; `any` stops there, as the loop's break did.
    moved = any(
        "state"
        in call_api(
            session=s,
            method="move_node",
            args={"node_id": node, "to": [float(s.model.nodes[node].lon) + 0.0002, float(s.model.nodes[node].lat)]},
            buf=None,
        )
        for node in single
    )
    assert moved
    keys1 = glide_keys()
    walked = {line for line, _, _ in set(s.cache.glides.table) - known}
    # A slope is walked again where its profile, the heads joining it along the way or its entry head changed.
    changed = {k for k in keys1 if k not in keys0 or keys0[k] != keys1[k]}
    passes = slope_passes(graph=s.der().graph, slopes=list(s.model.slopes.values()), measures=measures_of())
    reads = {k: {x.nodes[0], *passes[k].nodes} for k, x in s.model.slopes.items()}
    touched = {n for k in changed for n in reads[k]}
    assert walked
    assert {k for k, key in keys1.items() if key[0] in walked} <= changed | {k for k in keys1 if reads[k] & touched}
    assert len(walked) < len(keys1)
    fresh = derive(
        model=s.model, loaded=Loaded(window=s.win(), homes={}), rules=s.rules, cache=new_cache(), progress=s.progress
    )
    assert {k: v.push for k, v in s.der().slopes.items()} == {k: v.push for k, v in fresh.slopes.items()}


def _beside_its_middle(*, slope: Slope, by: float) -> Slope:
    """The slope with one more vertex square to the segment in its middle, between two vertices on its mapped line."""
    k = len(slope.coords) // 2
    frame = frame_for(lonlat=slope.coords[:, :2])
    a, c = frame.xy_of(lonlat=slope.coords[k : k + 2, :2])
    square = np.asarray([c[1] - a[1], a[0] - c[0]]) / np.hypot(c[0] - a[0], c[1] - a[1])
    beside = frame.lonlat_of(xy=((a + c) / 2 + by * square)[None, :])
    mid = np.concatenate((beside[0], [(slope.coords[k, 2] + slope.coords[k + 1, 2]) / 2]))
    return replace(
        slope,
        breaks=tuple(j + int(j > k) for j in slope.breaks),
        coords=np.vstack((slope.coords[: k + 1], mid, slope.coords[k + 1 :])),
    )


def test_a_real_slope_whose_line_an_edit_changed_can_need_pushing_and_one_on_its_mapped_line_never(
    hochzeiger: Session,
) -> None:
    """Regression: every slope with a source was exempt from the push warning, an edited real slope too.

    The real slope that needs the most pushing is shown as mapped; the same slope with one more vertex beyond the
    same-object tolerance beside its line, which keeps its source, is no longer on its mapped line and needs pushing.
    Regression: a vertex beside the mapped line within the end tolerance counted as a stretch carried on to a station
    even between two vertices on the mapped line.
    """
    s = hochzeiger
    ms = {k: v.m for k, v in s.der().slopes.items()}
    heads = entry_heads(model=s.model, graph=s.der().graph, measures=ms, memo=new_glide_memo())
    passes = slope_passes(graph=s.der().graph, slopes=list(s.model.slopes.values()), measures=ms)
    # The push a skier needs on each slope, momentum joining at the nodes it passes counted, as the derivation does.
    pushes = {
        k: glide(
            m=v.m,
            entry_head=node_head(heads=heads, node=s.model.slopes[k].nodes[0]),
            joins=joins_of(passes=passes[k], heads=heads),
        ).push
        for k, v in s.der().slopes.items()
    }
    sid = max(pushes, key=lambda k: pushes[k])
    assert pushes[sid] > s.rules.hubs.level_eps_m
    x = s.model.slopes[sid]
    assert skied_as_mapped(slope=x, rules=s.rules)
    assert s.der().slopes[sid].push is None
    b = Builder.of(model=s.model)
    b.slopes[sid] = _beside_its_middle(slope=x, by=2.0 * same_object_tol(rules=s.rules))
    edited = b.done()
    assert not skied_as_mapped(slope=edited.slopes[sid], rules=s.rules)
    d = derive(
        model=edited, loaded=Loaded(window=s.win(), homes={}), rules=s.rules, cache=new_cache(), progress=s.progress
    )
    push = d.slopes[sid].push
    assert push is not None
    assert push > s.rules.hubs.level_eps_m


def test_momentum_arriving_in_a_runs_middle_carries_on_down_it() -> None:
    """Regression: momentum arriving in a run's middle was lost there.

    Every run was walked whole from its first node's head, so the head a steep run brought to a node in another run's
    middle was lost, and the flat beyond pushed as if the skier had come from a standstill. A flat run A-C passes N,
    60 m above its end, where a steep run from E arrives.
    """
    flat_s = np.linspace(0.0, 600.0, 21)
    steep_s = np.linspace(0.0, 300.0, 11)
    measures = {
        "s1": _line(s=flat_s, z=np.full_like(flat_s, 2310.0)),
        "s2": _line(s=steep_s, z=2400.0 - 0.3 * steep_s),
    }
    model = Builder(
        alpinfans_version="test",
        resort_ids=[],
        nodes={
            "A": _node(nid="A", x=0.0, z=2310.0),
            "C": _node(nid="C", x=600.0, z=2310.0),
            "E": _node(nid="E", x=240.0, z=2400.0),
            "N": _node(nid="N", x=540.0, z=2310.0),
        },
        slopes={"s1": _slope(sid="s1", nodes=("A", "C"), n=21), "s2": _slope(sid="s2", nodes=("E", "N"), n=11)},
        lifts={},
        deleted=[],
        counters=dict(frozen_map(d={"node": 4, "slope": 2, "lift": 0})),
    ).done()
    chain = chain_graph(model=model)
    arc = slope_arc(slope=model.slopes["s1"])
    k = chain.edge_entity.index("s1")
    at = {n: i for i, n in enumerate(chain.node_ids)}
    graph = replace(  # the graph splits the flat run at N, where the steep run ends
        chain,
        edge_u=np.concatenate((chain.edge_u, [at["N"]])),
        edge_v=np.concatenate((np.where(np.arange(chain.edge_v.size) == k, at["N"], chain.edge_v), [at["C"]])),
        edge_kind=(*chain.edge_kind, EdgeKind.SLOPE),
        edge_entity=(*chain.edge_entity, "s1"),
        edge_s0=np.concatenate((chain.edge_s0, [arc[18]])),
        edge_s1=np.concatenate((np.where(np.arange(chain.edge_s1.size) == k, arc[18], chain.edge_s1), [arc[20]])),
        edge_length=np.concatenate((chain.edge_length, [arc[20] - arc[18]])),
        edge_drop=np.zeros(chain.edge_drop.size + 1),
    )
    heads = entry_heads(model=model, graph=graph, measures=measures, memo=new_glide_memo())
    arriving = node_head(heads=heads, node="N")
    assert arriving == pytest.approx(glide(m=measures["s2"], entry_head=AT_REST, joins=NO_JOINS).heads.item(-1))
    beyond = _line(s=flat_s[18:] - flat_s[18], z=measures["s1"].z[18:])
    carried = glide(m=beyond, entry_head=arriving, joins=NO_JOINS).heads.item(-1)
    assert node_head(heads=heads, node="C") == pytest.approx(carried)
    assert carried > 0.0
    # The flat run itself pushes less: past N the skier carries the steep run's head.
    joined = glide(m=measures["s1"], entry_head=AT_REST, joins=Joins(at=flat_s[18:19], heads=np.asarray([arriving])))
    alone = glide(m=measures["s1"], entry_head=AT_REST, joins=NO_JOINS)
    assert joined.push < alone.push
    assert joined.heads.item(-1) == pytest.approx(carried)


def test_a_real_slope_without_a_vertex_between_its_ends_is_mapped_only_while_its_ends_are() -> None:
    """Regression: a real slope of two vertices always counted as mapped, wherever an edit had put its ends.

    Only the vertices between a slope's ends were judged; the whole line is judged now, each end within its own
    tolerance.
    """
    mapped = np.asarray([[10.0, 47.0], [10.0005, 47.0]])
    tol, end_tol = 18.0, 60.0
    base = Slope(
        id="s1",
        name="Real",
        placeholder=False,
        sources=(Source(id="r1", line=mapped),),
        nodes=("A", "B"),
        breaks=(0, 1),
        coords=np.column_stack((mapped, np.zeros(2))),
        sketch=mapped,
        difficulty=None,
    )
    assert base.on_mapped_line(tol=tol, end_tol=end_tol, node_tol=tol)
    far = mapped + np.asarray([[0.0, 0.0], [0.0, 2.0 * end_tol / METRES_PER_DEG]])
    moved = replace(base, coords=np.column_stack((far, np.zeros(2))))
    assert not moved.on_mapped_line(tol=tol, end_tol=end_tol, node_tol=tol)


def test_only_a_stretch_beyond_a_mapped_end_counts_as_carried_on_to_a_station() -> None:
    """Regression: any vertex within the end tolerance of the mapped line counted as carried on, mid-line too.

    A leg carried straight on beyond the mapped end keeps the slope on its mapped line; the same distance beside the
    middle of the line, between two vertices on it, is an edit.
    """
    lat = 47.0
    east = 1.0 / (METRES_PER_DEG * math.cos(math.radians(lat)))  # one metre east, in degrees
    mapped = np.column_stack((10.0 + np.linspace(0.0, 200.0, 5) * east, np.full(5, lat)))
    tol, end_tol = 18.0, 60.0
    leg = np.asarray([[10.0 + 225.0 * east, lat], [10.0 + 250.0 * east, lat]])
    carried = np.vstack((mapped, leg))
    base = Slope(
        id="s1",
        name="Real",
        placeholder=False,
        sources=(Source(id="r1", line=mapped),),
        nodes=("A", "B"),
        breaks=(0, len(carried) - 1),
        coords=np.column_stack((carried, np.zeros(len(carried)))),
        sketch=carried,
        difficulty=None,
    )
    assert base.on_mapped_line(tol=tol, end_tol=end_tol, node_tol=tol)
    beside = carried + np.asarray([0.0, 2.0 * tol / METRES_PER_DEG]) * (np.arange(len(carried)) == 2)[:, None]
    edited = replace(base, coords=np.column_stack((beside, np.zeros(len(carried)))))
    assert not edited.on_mapped_line(tol=tol, end_tol=end_tol, node_tol=tol)


def test_a_real_slope_a_meeting_leads_through_a_node_beside_it_stays_on_its_mapped_line(rules: Rules) -> None:
    """Owner rule: slopes that meet share a node, and a real slope led through one is no edit and stays skied as mapped.

    A meeting moves the one chain vertex at the node off the mapped line, by up to the merge distance; the same offset
    at a vertex holding no chain node is an edit.
    """
    lat = 47.0
    east = 1.0 / (METRES_PER_DEG * math.cos(math.radians(lat)))  # one metre east, in degrees
    mapped = np.column_stack((10.0 + np.linspace(0.0, 300.0, 11) * east, np.full(11, lat)))
    off = mapped + np.asarray([0.0, rules.hubs.merge_m / METRES_PER_DEG]) * (np.arange(11) == 5)[:, None]
    led = Slope(
        id="s1",
        name="Real",
        placeholder=False,
        sources=(Source(id="r1", line=mapped),),
        nodes=("A", "M", "B"),
        breaks=(0, 5, 10),
        coords=np.column_stack((off, np.zeros(11))),
        sketch=mapped[[0, -1]],
        difficulty=None,
    )
    assert rules.hubs.merge_m > same_object_tol(rules=rules)
    assert skied_as_mapped(slope=led, rules=rules)
    assert not skied_as_mapped(slope=replace(led, nodes=("A", "B"), breaks=(0, 10)), rules=rules)
