# Copyright (c) 2026 Michael Medek
"""The network on small synthetic designs and on real resorts: junctions, walks, components and routes."""

import itertools
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, assert_never, cast

import numpy as np
import pytest
from backtest import session_for
from conftest import ROOT, J, booted_session, call, load_area, load_window, meta_of, spare_resort_ids
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from sets import area_json, index

from skicore import edits
from skicore.api import Session
from skicore.areas import AreaData, RealLift, RealRun, importable
from skicore.constants import (
    DEM_CELL_ARCSEC,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    METRES_PER_DEG,
    PERCENT,
    WIDTH_BAND,
    WINDOW_MARGIN_DEG,
)
from skicore.cores import ResortCore, line_gaps, numbered, resort_core
from skicore.derive import new_cache
from skicore.geo import F64, LocalFrame, frame_for, pair_distance
from skicore.graph import EdgeKind, SkiGraph, build_graph, core, runless_station_nodes, scc_labels, skiable_labels
from skicore.joining import with_joining
from skicore.jsonvalue import Json, json_arr, json_nums, json_obj, json_rows
from skicore.kinds import LiftType, Outcome, Reach, RefusalReason, RunClass, Stage
from skicore.landing import insert_node
from skicore.loading import AreaLoad, Ends, end_clusters, import_areas, landed_on_lines, with_inner_stations
from skicore.model import Builder, Lift, Model, Slope, Source, empty_model, frozen_map, id_number
from skicore.passes import pass_nodes
from skicore.patterns import no_way_back
from skicore.polyline import points_to_polyline, resample
from skicore.route_plan import Criterion, NoRoute, plan, walk_cost
from skicore.rules import Rules, load_rules
from skicore.terrain import ARCSEC_PER_DEG, Bounds, DemRect, DemWindow, to_cell
from skicore.terrain_file import cache_path, read_window
from skicore.walks import WalkKind, ground_climbs
from skicore.width import slope_width, terrain_width

if TYPE_CHECKING:
    from collections.abc import Callable

    from hypothesis.strategies import SearchStrategy
    from numpy.typing import NDArray
elif not TYPE_CHECKING:
    pass  # the other case leaves everything as it is
else:
    assert_never(TYPE_CHECKING)

FRAME = LocalFrame(lon0=10.8, lat0=47.1)
# Half the side of a synthetic DEM window around the frame, in degrees: it holds every synthetic network.
WINDOW_HALF_DEG = 0.05


def terrain(*, height: "Callable[[F64, F64], F64]") -> DemWindow:
    """A DEM window around the frame whose cell centres carry height(x, y) of their local metres."""
    c0, r0 = to_cell(lon=np.asarray(FRAME.lon0 - WINDOW_HALF_DEG), lat=np.asarray(FRAME.lat0 + WINDOW_HALF_DEG))
    c1, r1 = to_cell(lon=np.asarray(FRAME.lon0 + WINDOW_HALF_DEG), lat=np.asarray(FRAME.lat0 - WINDOW_HALF_DEG))
    col0, row0 = int(c0), int(r0)
    cols, rows = np.arange(col0, int(c1) + 1), np.arange(row0, int(r1) + 1)
    lon = (DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (cols + 0.5)) / ARCSEC_PER_DEG
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (rows + 0.5)) / ARCSEC_PER_DEG
    glon, glat = np.meshgrid(lon, lat)
    xy = FRAME.xy_of(lonlat=np.column_stack([glon.ravel(), glat.ravel()]))
    values = height(xy[:, 0].reshape(glon.shape), xy[:, 1].reshape(glon.shape))
    return DemWindow(rects=(DemRect(values=np.asarray(values, dtype=np.float32), row0=row0, col0=col0),))


def flat_height(x: F64, y: F64) -> F64:
    """Level ground: every walk between two nodes crosses no ridge."""
    return np.asarray(np.full_like(x + y, 1000.0))


FLAT = terrain(height=flat_height)
# The ground rises northwards by this share of a metre per metre.
RAMP_RISE = 0.5


def ramp_height(x: F64, y: F64) -> F64:
    """Ground rising evenly to the north."""
    return np.asarray(1000.0 + RAMP_RISE * y + 0.0 * x)


RAMP = terrain(height=ramp_height)


def on_ramp(*, x: float, y: float) -> tuple[float, float, float]:
    """A node at local (x, y) at the ramp's height there."""
    return x, y, 1000.0 + RAMP_RISE * y


def cells(*, height: "Callable[[NDArray[np.int64], NDArray[np.int64]], F64]") -> tuple[DemWindow, int, int]:
    """A DEM window around the frame whose cells carry height(col, row) of their own cell indices.

    Returns:
        The window and the cell at the frame's origin.
    """
    c0, r0 = to_cell(lon=np.asarray(FRAME.lon0 - WINDOW_HALF_DEG), lat=np.asarray(FRAME.lat0 + WINDOW_HALF_DEG))
    c1, r1 = to_cell(lon=np.asarray(FRAME.lon0 + WINDOW_HALF_DEG), lat=np.asarray(FRAME.lat0 - WINDOW_HALF_DEG))
    cols, rows = np.arange(int(c0), int(c1) + 1), np.arange(int(r0), int(r1) + 1)
    values = height(cols[None, :] + 0 * rows[:, None], rows[:, None] + 0 * cols[None, :])
    cm, rm = to_cell(lon=np.asarray(FRAME.lon0), lat=np.asarray(FRAME.lat0))
    window = DemWindow(rects=(DemRect(values=np.asarray(values, dtype=np.float32), row0=int(r0), col0=int(c0)),))
    return window, int(cm), int(rm)


def cell_xy(*, col: float, row: float) -> tuple[float, float]:
    """The local metres of a fractional (col, row) of the DEM grid; a cell centre sits at col + 0.5, row + 0.5."""
    lon = (DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * col) / ARCSEC_PER_DEG
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * row) / ARCSEC_PER_DEG
    xy = FRAME.xy_of(lonlat=np.asarray([[lon, lat]], dtype=np.float64))
    return float(xy[0, 0]), float(xy[0, 1])


# Each stretch of a synthetic slope between two of its nodes, as shares of the way from one to the next.
STRETCH = np.linspace(0, 1, 11)


def net(
    *,
    nodes: dict[str, tuple[float, float, float]],
    slopes: list[tuple[str, ...]],
    lifts: list[tuple[str, str, LiftType]],
) -> tuple[Model, dict[str, str]]:
    """Nodes at local (x, y, z) metres; lifts straight between two, slopes straight from node to node of a chain."""
    b = Builder.of(model=empty_model(alpinfans_version="t"))
    ids = {}
    for name, (x, y, z) in nodes.items():
        ll = FRAME.lonlat_of(xy=np.asarray([[x, y]]))[0]
        ids[name] = b.new_node(lon=float(ll[0]), lat=float(ll[1]), z=z)
    for chain in slopes:
        ends = [np.asarray(nodes[n]) for n in chain]
        pts = np.vstack([*(pa + (pc - pa) * STRETCH[:-1, None] for pa, pc in itertools.pairwise(ends)), ends[-1]])
        ll = FRAME.lonlat_of(xy=pts[:, :2])
        breaks = tuple(range(0, len(pts), STRETCH.size - 1))
        for n, at in zip(chain, breaks, strict=True):
            ll[at] = b.nodes[ids[n]].lonlat
        sid = b.new_slope_id()
        b.slopes[sid] = Slope(
            id=sid,
            name=None,
            placeholder=False,
            sources=(),
            nodes=tuple(ids[n] for n in chain),
            breaks=breaks,
            coords=np.column_stack([ll, pts[:, 2]]),
            sketch=ll,
            difficulty=None,
        )
    for a, c, kind in lifts:
        lid = b.new_lift_id()
        b.lifts[lid] = Lift(
            id=lid,
            name=None,
            placeholder=False,
            sources=(),
            lift_type=kind,
            bottom=ids[a],
            top=ids[c],
            capacity=None,
            persons=None,
            rides_down=False,
        )
    return b.done(), ids


def ridden_down(*, model: Model) -> Model:
    """The design with every lift set to ride down, as ✏️ Edit or the way-back check sets it."""
    return replace(model, lifts=frozen_map(d={k: replace(x, rides_down=True) for k, x in model.lifts.items()}))


def reach(*, g: SkiGraph, start: str) -> "NDArray[np.bool_]":
    """Every graph node a skier reaches from a node, along any edge."""
    mat = csr_array((np.ones(g.edge_u.size), (g.edge_u, g.edge_v)), shape=(g.n_nodes, g.n_nodes))
    return np.asarray(np.isfinite(dijkstra(mat, indices=g.index(node_id=start))))


def walks(*, g: SkiGraph) -> set[tuple[str, str]]:
    """Every walk of the graph as (from, to) node ids."""
    return {(g.node_ids[g.edge_u[e]], g.node_ids[g.edge_v[e]]) for e, k in enumerate(g.edge_kind) if k == EdgeKind.WALK}


def flat_at(x: float, y: float) -> float:
    """The flat ground's height anywhere."""
    del x, y
    return 1000.0


def ends(
    *,
    places: dict[str, tuple[float, float, float]],
    ground: "Callable[[float, float], float]",
    stations: frozenset[str],
) -> tuple[Model, dict[str, str]]:
    """Each place is the top of its own run 1 km south; each named one is also a lift's bottom and another lift's top.

    Walks lead only down from a top or down into a bottom, so a named place, both, walks to and from the places around
    it as the ground allows; two stations among them within the link distance transfer.
    """
    bottoms = {f"{k}_end": (x, y - 1000.0, ground(x, y - 1000.0)) for k, (x, y, _) in places.items()}
    tops = {f"{k}_top": (x, y + 2000.0, z + 500.0) for k, (x, y, z) in places.items() if k in stations}
    lows = {f"{k}_low": (x, y - 3000.0, z - 500.0) for k, (x, y, z) in places.items() if k in stations}
    return net(
        nodes={**places, **bottoms, **tops, **lows},
        slopes=[(k, f"{k}_end") for k in places],
        lifts=[
            *((k, f"{k}_top", LiftType.CHAIRLIFT) for k in places if k in stations),
            *((f"{k}_low", k, LiftType.CHAIRLIFT) for k in places if k in stations),
        ],
    )


LOOP = {"bot": (0.0, 0.0, 1000.0), "top": (0.0, 1500.0, 1500.0)}


def test_one_lift_and_one_run_form_one_component_and_a_dead_end_is_one_way(rules: Rules) -> None:
    m, ids = net(
        nodes={**LOOP, "end": (900.0, 400.0, 900.0)},
        slopes=[("top", "bot"), ("top", "end")],
        lifts=[("bot", "top", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    labels = scc_labels(graph=g)
    assert labels[g.index(node_id=ids["bot"])] == labels[g.index(node_id=ids["top"])]
    assert labels[g.index(node_id=ids["end"])] != labels[g.index(node_id=ids["top"])]


def test_a_feeder_lift_leading_into_a_core_is_one_way_never_disconnected(rules: Rules) -> None:
    """Regression (owner: the Riffelbahn II): a lift whose top skis into a core, reached by no way, was disconnected.

    A way into a core from an object's end makes it a one-way trip, as a way from a core to its start does.
    """
    m, _ = net(
        nodes={**LOOP, "f_bot": (2000.0, -600.0, 600.0), "f_top": (2000.0, 0.0, 1100.0)},
        slopes=[("top", "bot"), ("f_top", "bot")],
        lifts=[("bot", "top", LiftType.CHAIRLIFT), ("f_bot", "f_top", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    lengths = dict.fromkeys([*m.slopes, *m.lifts], 1000.0)
    rc = resort_core(model=m, graph=g, core=core(graph=g, model=m), lengths=lengths, homes={})
    assert [rc.reaches[k] for k in m.lifts] == [Reach.CORE, Reach.DEAD_END]


@pytest.mark.parametrize(
    ("end", "reach"), [((420.0, 890.0, 1150.0), Reach.CORE), ((1500.0, 300.0, 900.0), Reach.DEAD_END)]
)
def test_a_slope_is_judged_by_its_longest_stretch_between_two_of_its_nodes(
    rules: Rules, end: tuple[float, float, float], reach: Reach
) -> None:
    """Regression (owner, Wildkogel's Talabfahrt Bramberg): a run that feeds its lift through a branch was one-way.

    Owner rule: a slope is Disconnected or a One-way trip exactly where its longest stretch between two of its nodes
    is. Its 762 m from the top to the branch lie in the core: a 150 m tail beyond the branch to a village end, which no
    walk joins back, leaves it without a warning, while a 1300 m tail makes it a One-way trip.
    """
    m, ids = net(
        nodes={**LOOP, "mid": (300.0, 800.0, 1200.0), "end": end},
        slopes=[("top", "bot"), ("top", "mid", "end"), ("mid", "bot")],
        lifts=[("bot", "top", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    rc = resort_core(
        model=m, graph=g, core=core(graph=g, model=m), lengths=dict.fromkeys([*m.slopes, *m.lifts], 1.0), homes={}
    )
    (run,) = [k for k, x in m.slopes.items() if len(x.nodes) == len(("top", "mid", "end"))]
    assert rc.reaches[run] == reach
    labels = scc_labels(graph=g)
    assert labels[g.index(node_id=ids["end"])] != labels[g.index(node_id=ids["top"])]  # the tail is a dead end


@pytest.mark.parametrize("kind", list(LiftType))
def test_a_lift_ridden_down_is_never_one_way(rules: Rules, kind: LiftType) -> None:
    m, ids = net(nodes=LOOP, slopes=[], lifts=[("bot", "top", kind)])
    g = build_graph(model=ridden_down(model=m), window=FLAT, rules=rules)
    labels = scc_labels(graph=g)
    assert labels[g.index(node_id=ids["bot"])] == labels[g.index(node_id=ids["top"])]
    assert EdgeKind.LIFT_DOWN in g.edge_kind


def test_a_gondola_ridden_down_joins_strongly_but_not_for_a_skier(rules: Rules) -> None:
    m, ids = net(nodes=LOOP, slopes=[], lifts=[("bot", "top", LiftType.GONDOLA)])
    g = build_graph(model=ridden_down(model=m), window=FLAT, rules=rules)
    bot, top = g.index(node_id=ids["bot"]), g.index(node_id=ids["top"])
    assert scc_labels(graph=g)[bot] == scc_labels(graph=g)[top]
    assert skiable_labels(graph=g)[bot] != skiable_labels(graph=g)[top]
    m, ids = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[("bot", "top", LiftType.GONDOLA)])
    g = build_graph(model=ridden_down(model=m), window=FLAT, rules=rules)
    assert skiable_labels(graph=g)[g.index(node_id=ids["bot"])] == skiable_labels(graph=g)[g.index(node_id=ids["top"])]


@pytest.mark.parametrize(("kind", "rides_down"), [(kind, down) for kind in LiftType for down in (False, True)])
def test_a_lift_of_any_type_is_ridden_down_exactly_where_it_is_set_so(
    *, rules: Rules, kind: LiftType, rides_down: bool
) -> None:
    """Owner rule: every lift of every type rides up only unless it is set to ride down, a surface lift too.

    A ride down makes the lift's bottom a station riders leave and its top one they board, so both join strongly.
    """
    down = rides_down
    m, ids = net(nodes=LOOP, slopes=[], lifts=[("bot", "top", kind)])
    m = replace(m, lifts=frozen_map(d={k: replace(x, rides_down=rides_down) for k, x in m.lifts.items()}))
    g = build_graph(model=m, window=FLAT, rules=rules)
    assert [k for k in g.edge_kind if k in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN}] == [EdgeKind.LIFT] + [
        EdgeKind.LIFT_DOWN
    ] * down
    labels = scc_labels(graph=g)
    assert (labels[g.index(node_id=ids["bot"])] == labels[g.index(node_id=ids["top"])]) == down


def _no_way_back(*, m: Model, black: frozenset[str], rules: Rules) -> frozenset[str]:
    """The lifts of a design the way-back check sets to ride down, every lift decided."""
    graph = build_graph(model=m, window=FLAT, rules=rules)
    return no_way_back(graph=graph, black=black, lifts=list(m.lifts.values()))


@pytest.mark.parametrize("kind", list(LiftType))
def test_a_lift_with_a_blue_or_red_way_back_rides_up_only_and_one_whose_way_back_is_black_or_none_rides_down(
    rules: Rules, kind: LiftType
) -> None:
    """Owner rule: the way-back check; a way that needs a black run counts as none, whatever the lift's type."""
    m, _ = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[("bot", "top", kind)])
    assert _no_way_back(m=m, black=frozenset(), rules=rules) == frozenset()
    assert _no_way_back(m=m, black=frozenset(m.slopes), rules=rules) == frozenset(m.lifts)
    alone, _ = net(nodes=LOOP, slopes=[], lifts=[("bot", "top", kind)])
    assert _no_way_back(m=alone, black=frozenset(), rules=rules) == frozenset(alone.lifts)


def test_a_way_back_may_ride_other_lifts_up_but_never_a_lift_down(rules: Rules) -> None:
    """Owner rule: the way back skis blue and red runs, walks and rides other lifts up; a ride down is no way back.

    Both lifts of a circuit of two lifts and one run lead back over each other, so both ride up only; a lift beside one
    that rides down has no way back of its own and rides down too.
    """
    circuit, _ = net(
        nodes={**LOOP, "low": (2000.0, 0.0, 800.0)},
        slopes=[("top", "low")],
        lifts=[("bot", "top", LiftType.CHAIRLIFT), ("low", "bot", LiftType.SURFACE_LIFT)],
    )
    assert _no_way_back(m=circuit, black=frozenset(), rules=rules) == frozenset()
    pair, _ = net(nodes=LOOP, slopes=[], lifts=[("bot", "top", LiftType.CHAIRLIFT), ("bot", "top", LiftType.GONDOLA)])
    gondola = next(k for k, x in pair.lifts.items() if x.lift_type == LiftType.GONDOLA)
    down = replace(pair, lifts=frozen_map(d={k: replace(x, rides_down=k == gondola) for k, x in pair.lifts.items()}))
    assert _no_way_back(m=down, black=frozenset(), rules=rules) == frozenset(pair.lifts)


def test_one_lift_with_its_own_run_is_a_core_area(rules: Rules) -> None:
    """A core area is a circuit only a lift closes: one lift and its way back are a resort, a run alone is none."""
    m, _ = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[("bot", "top", LiftType.CHAIRLIFT)])
    assert core(graph=build_graph(model=m, window=FLAT, rules=rules), model=m).exists
    run_only, _ = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[])
    assert not core(graph=build_graph(model=run_only, window=FLAT, rules=rules), model=run_only).exists


def test_a_core_is_named_by_its_lift_of_the_lowest_number_not_the_first_id_in_text_order(rules: Rules) -> None:
    """Regression: "l10" sorts before "l2" as text, so adding a tenth lift renamed the core anchored by l2."""
    m, _ = net(
        nodes={**LOOP, "far": (20_000.0, 0.0, 1000.0), "far_top": (20_000.0, 1500.0, 1500.0)},
        slopes=[("top", "bot")],
        lifts=[("far", "far_top", LiftType.CHAIRLIFT), *[("bot", "top", LiftType.CHAIRLIFT)] * 9],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    lengths = dict.fromkeys([*m.slopes, *m.lifts], 1000.0)
    groups = resort_core(model=m, graph=g, core=core(graph=g, model=m), lengths=lengths, homes={}).groups
    assert [x.id for x in groups] == ["core-l2"]
    assert "l10" in groups[0].lifts


def _islands(*, rules: Rules, second_m: float, loose_m: float) -> tuple[Model, SkiGraph, ResortCore]:
    """One loaded resort of three lift circuits apart, each of one lift and its run, a run apart, and its core areas.

    The main circuit's lift and run count 1000 m each, the second's `second_m` each, the third's 10 m each and the run
    that no way joins to any circuit `loose_m`.
    """
    m, _ = net(
        nodes={
            **LOOP,
            "b2": (5000.0, 0.0, 1000.0),
            "t2": (5000.0, 1500.0, 1500.0),
            "b3": (10_000.0, 0.0, 1000.0),
            "t3": (10_000.0, 1500.0, 1500.0),
            "d1": (15_000.0, 1500.0, 1500.0),
            "d2": (15_000.0, 0.0, 1000.0),
        },
        slopes=[("top", "bot"), ("t2", "b2"), ("t3", "b3"), ("d1", "d2")],
        lifts=[("bot", "top", LiftType.CHAIRLIFT), ("b2", "t2", LiftType.CHAIRLIFT), ("b3", "t3", LiftType.CHAIRLIFT)],
    )
    m = replace(m, resort_ids=("r",))
    g = build_graph(model=m, window=FLAT, rules=rules)
    sizes = (1000.0, second_m, 10.0)
    lengths = dict(zip(m.slopes, (*sizes, loose_m), strict=True)) | dict(zip(m.lifts, sizes, strict=True))
    homes = dict.fromkeys(m.lifts, frozenset({"r"}))
    return m, g, resort_core(model=m, graph=g, core=core(graph=g, model=m), lengths=lengths, homes=homes)


@pytest.mark.parametrize(("second_m", "loose_m", "parts"), [(200.0, 10.0, 2), (80.0, 10.0, 1), (200.0, 1000.0, 2)])
def test_a_further_island_of_a_resort_is_a_part_of_it_only_where_its_own_share_is_above_a_tenth(
    rules: Rules, second_m: float, loose_m: float, parts: int
) -> None:
    """Owner design: an island, judged alone, is a numbered part where its own share of the resort is above 10 %.

    Of 2430 m, the second island's 400 m is a part and its 160 m of 2190 m is not. The third island's 20 m never is,
    not even where a run apart from every circuit already holds more than a tenth of the resort: it is no resort, and
    its lift and run are disconnected objects of the design.
    """
    m, _, rc = _islands(rules=rules, second_m=second_m, loose_m=loose_m)
    assert [x.resorts for x in rc.groups] == [("r",)] * parts
    third = max(m.lifts, key=lambda k: id_number(object_id=k))
    assert rc.reaches[third] == Reach.DISCONNECTED


def test_a_name_several_cores_hold_is_numbered_in_each_so_no_two_cores_share_a_name() -> None:
    """Regression: two loaded resorts of one name gave two equal entries; a name several cores hold is numbered."""
    assert numbered(names=[["X"], ["A", "X"], ["X"], ["B"]]) == ("X 1", "A + X 2", "X 3", "B")
    # Regression: a numbered name equal to another core's own name raised; it takes the next number free instead.
    assert numbered(names=[["X 1"], ["X"], ["X"]]) == ("X 1", "X 1 2", "X 2")


def test_a_node_beside_a_run_interior_is_a_stop_of_that_run(rules: Rules) -> None:
    """A lift bottom half the merge distance beside a run splits the run there: the run leads into it, no walk."""
    beside = 0.5 * rules.hubs.merge_m
    m, ids = net(
        nodes={
            "a": on_ramp(x=0.0, y=1000.0),
            "b": on_ramp(x=0.0, y=0.0),
            "c": on_ramp(x=beside, y=500.0),
            "d": on_ramp(x=beside + 900.0, y=900.0),
        },
        slopes=[("a", "b")],
        lifts=[("c", "d", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=RAMP, rules=rules)
    run = {(g.node_ids[g.edge_u[e]], g.node_ids[g.edge_v[e]]) for e, k in enumerate(g.edge_kind) if k == EdgeKind.SLOPE}
    assert run == {(ids["a"], ids["c"]), (ids["c"], ids["b"])}
    assert not any(ids["c"] in w for w in walks(g=g))


def test_a_run_end_beside_a_run_interior_gets_no_walk(rules: Rules) -> None:
    """Regression (owner screenshots): a run's end walked onto a run passing by, away from any lift station.

    Owner rule: walks exist only at lift stations; two runs join only by a shared node, otherwise they stay apart.
    """
    beside = 0.5 * (rules.hubs.merge_m + rules.hubs.link_m)
    m, ids = net(
        nodes={
            "a": (0.0, 1000.0, 1000.0),
            "b": (0.0, 0.0, 1000.0),
            "c": (-beside - 900.0, 500.0, 1000.0),
            "d": (-beside, 500.0, 1000.0),
        },
        slopes=[("a", "b"), ("c", "d")],
        lifts=[],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    assert g.n_nodes == g.n_model  # no place on the run's interior
    assert not walks(g=g)
    assert not reach(g=g, start=ids["d"])[g.index(node_id=ids["b"])]


def test_a_lift_station_beside_a_run_passing_by_gets_no_walk(rules: Rules) -> None:
    """Regression (the Fuorcla da Val Gronda bottom): a run passing a new lift's bottom was linked to it by a walk.

    Owner rule: only a run ending there walks to a station; a run passing by lands on it within the merge distance or
    stays apart.
    """
    beside = 0.5 * (rules.hubs.merge_m + rules.hubs.link_m)
    m, ids = net(
        nodes={
            "a": (0.0, 1000.0, 1000.0),
            "b": (0.0, 0.0, 1000.0),
            "c": (-beside, 500.0, 1000.0),
            "d": (-beside - 900.0, 500.0, 1300.0),
        },
        slopes=[("a", "b")],
        lifts=[("c", "d", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    assert g.n_nodes == g.n_model  # no place on the run's interior
    assert not any(ids["c"] in w for w in walks(g=g))


def test_a_long_walk_joins_a_station_to_the_nodes_around_it_and_never_two_runs(rules: Rules) -> None:
    """Owner rule: a lift station is left or reached on foot from the nodes around it, a run end or a run's node.

    The run end and the passing run's node both walk to the station; the two runs never walk to each other.
    """
    far = 0.5 * (rules.hubs.link_m + rules.hubs.walk_m)
    m, ids = net(
        nodes={
            "c": (0.0, 0.0, 1000.0),
            "d": (900.0, 0.0, 1300.0),
            "a": (0.0, 1000.0, 1000.0),
            "e": (0.0, far, 1000.0),
            "p": (-far, 1000.0, 1000.0),
            "q": (-far, -1000.0, 1000.0),
        },
        slopes=[("a", "e"), ("p", "q")],
        lifts=[("c", "d", LiftType.CHAIRLIFT)],
    )
    passing = next(k for k, x in m.slopes.items() if x.nodes[0] == ids["p"])
    split = insert_node(model=m, slope_id=passing, at=m.nodes[ids["c"]].lonlat, merge_m=rules.hubs.merge_m, window=FLAT)
    got = walks(g=build_graph(model=split.model, window=FLAT, rules=rules))
    assert (ids["e"], ids["c"]) in got
    assert (split.new_id, ids["c"]) in got
    assert all(ids["c"] in w for w in got)


def test_a_station_beside_two_runs_lands_on_both_so_landing_again_changes_nothing(rules: Rules) -> None:
    """Regression: a station within the merge distance of two runs landed on the nearer only, the other on reload.

    A saved design then loaded with one more node than it was saved with.
    """
    gap = 0.4 * rules.hubs.merge_m
    m, ids = net(
        nodes={
            "a": (-gap, 1000.0, 1000.0),
            "b": (-gap, 0.0, 1000.0),
            "e": (gap, 1000.0, 1000.0),
            "f": (gap, 0.0, 1000.0),
            "c": (0.0, 500.0, 1000.0),
            "d": (900.0, 500.0, 1300.0),
        },
        slopes=[("a", "b"), ("e", "f")],
        lifts=[("c", "d", LiftType.CHAIRLIFT)],
    )
    once = landed_on_lines(model=m, nodes=[ids["c"]], window=FLAT, rules=rules)
    assert all(len(x.nodes) == 3 for x in once.slopes.values())  # each run holds a node beside the station
    again = landed_on_lines(
        model=once, nodes=sorted({n for x in once.lifts.values() for n in (x.bottom, x.top)}), window=FLAT, rules=rules
    )
    assert set(again.nodes) == set(once.nodes)
    assert all(again.slopes[k].nodes == x.nodes for k, x in once.slopes.items())


def test_two_slopes_that_cross_share_one_node_at_the_terrain_height_and_join_both_ways(rules: Rules) -> None:
    """Regression: slope b's own heights pass the crossing 75 m above slope a's; the terrain decides the one height."""
    m, ids = net(
        nodes={
            "a_top": on_ramp(x=0.0, y=1000.0),
            "a_bot": on_ramp(x=0.0, y=-1000.0),
            "b_top": (-1000.0, 0.0, 1100.0),
            "b_bot": (1000.0, 0.0, 1050.0),
        },
        slopes=[("a_top", "a_bot"), ("b_top", "b_bot")],
        lifts=[],
    )
    g = build_graph(model=m, window=RAMP, rules=rules)
    assert g.n_nodes == g.n_model + 1
    assert g.z[g.n_model] == pytest.approx(1000.0)
    assert reach(g=g, start=ids["a_top"])[g.index(node_id=ids["b_bot"])]
    assert reach(g=g, start=ids["b_top"])[g.index(node_id=ids["a_bot"])]
    assert not reach(g=g, start=ids["a_top"])[g.index(node_id=ids["b_top"])]


def test_a_lift_passing_over_a_run_makes_no_junction(rules: Rules) -> None:
    m, ids = net(
        nodes={
            "a_top": (0.0, 1000.0, 1500.0),
            "a_bot": (0.0, -1000.0, 1100.0),
            "l_bot": (-1000.0, 0.0, 1000.0),
            "l_top": (1000.0, 0.0, 1600.0),
        },
        slopes=[("a_top", "a_bot")],
        lifts=[("l_bot", "l_top", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    assert g.n_nodes == g.n_model
    assert not reach(g=g, start=ids["l_bot"])[g.index(node_id=ids["a_bot"])]


def test_two_runs_sharing_a_node_join_again_where_they_cross_elsewhere(rules: Rules) -> None:
    """A crossing is left out only where the runs meet at the very node they share."""
    m, _ = net(
        nodes={"top": (0.0, 0.0, 1500.0), "p": (-400.0, -800.0, 1200.0), "q": (400.0, -800.0, 1200.0)},
        slopes=[("top", "p"), ("top", "q")],
        lifts=[],
    )
    assert build_graph(model=m, window=FLAT, rules=rules).n_nodes == len(m.nodes)  # they meet only at "top"
    b = Builder.of(model=m)
    x = b.slopes["s1"]
    xy = FRAME.xy_of(lonlat=x.coords[:, :2])
    xy[1:-1, 0] += 600.0 * np.sin(np.linspace(0.0, np.pi, xy.shape[0])[1:-1])  # swings across the other run
    ll = FRAME.lonlat_of(xy=xy)
    b.slopes["s1"] = Slope(
        id=x.id,
        name=x.name,
        placeholder=False,
        sources=x.sources,
        nodes=x.nodes,
        breaks=x.breaks,
        coords=np.column_stack([ll, x.coords[:, 2]]),
        sketch=ll,
        difficulty=x.difficulty,
    )
    g = build_graph(model=b.done(), window=FLAT, rules=rules)
    assert any(n.startswith("x") for n in g.node_ids)


def test_a_long_segment_hides_no_crossing_and_no_junction(rules: Rules) -> None:
    """Regression: a two-vertex run 3 km long still meets the run that crosses it and the station beside it."""
    m, ids = net(
        nodes={
            "a_top": on_ramp(x=0.0, y=1500.0),
            "a_bot": on_ramp(x=0.0, y=-1500.0),
            "b_top": on_ramp(x=-400.0, y=800.0),
            "b_bot": on_ramp(x=400.0, y=500.0),
            "c": on_ramp(x=0.5 * rules.hubs.merge_m, y=-700.0),
            "d": on_ramp(x=900.0, y=-300.0),
        },
        slopes=[("a_top", "a_bot"), ("b_top", "b_bot")],
        lifts=[("c", "d", LiftType.CHAIRLIFT)],
    )
    b = Builder.of(model=m)
    x = b.slopes["s1"]
    b.slopes["s1"] = Slope(
        id=x.id,
        name=x.name,
        placeholder=False,
        sources=x.sources,
        nodes=x.nodes,
        breaks=(0, 1),
        coords=x.coords[[0, -1]],
        sketch=x.sketch[[0, -1]],
        difficulty=x.difficulty,
    )
    g = build_graph(model=b.done(), window=RAMP, rules=rules)
    assert sum(1 for n in g.node_ids if n.startswith("x")) == 1
    assert reach(g=g, start=ids["a_top"])[g.index(node_id=ids["c"])]  # the station is a stop of the long run


@pytest.mark.parametrize("bump", [50.0, -50.0])
def test_a_ridge_or_ravine_between_level_ends_gives_no_walk(rules: Rules, bump: float) -> None:
    half = 0.45 * rules.hubs.link_m
    m, ids = ends(
        places={"w": (-half, 0.0, 1000.0), "e": (half, 0.0, 1000.0)}, ground=flat_at, stations=frozenset({"w"})
    )
    assert (ids["w"], ids["e"]) in walks(g=build_graph(model=m, window=FLAT, rules=rules))

    def ridge(x: F64, y: F64) -> F64:
        return np.asarray(1000.0 + bump * (np.abs(x) < 0.5 * half) + 0.0 * y)

    assert not walks(g=build_graph(model=m, window=terrain(height=ridge), rules=rules))


def test_a_hump_inside_one_terrain_cell_gives_no_walk(rules: Rules) -> None:
    """Regression: the diagonal of a saddle patch peaks in its middle at the mean of its four corners."""
    lift = 5.0 * rules.hubs.transfer_dz_m

    def saddle(col: "NDArray[np.int64]", row: "NDArray[np.int64]") -> F64:
        return np.asarray(1000.0 + lift * ((col + row) % 2), dtype=np.float64)

    window, c0, r0 = cells(height=saddle)
    c0 += (c0 + r0) % 2  # a patch whose first corner is low
    w, e = cell_xy(col=c0 + 0.6, row=r0 + 0.6), cell_xy(col=c0 + 1.4, row=r0 + 1.4)
    end = 1000.0 + lift * 2 * 0.1 * 0.9  # the bilinear height at both ends

    def level(x: float, y: float) -> float:
        del x, y
        return end

    m, ids = ends(places={"w": (*w, end), "e": (*e, end)}, ground=level, stations=frozenset({"w"}))
    pair = {(ids["e"], ids["w"])}  # e lies on w's run within the merge distance, so w skis there and walks nowhere
    assert pair <= walks(
        g=build_graph(model=m, window=terrain(height=lambda x, y: np.full_like(x + y, end)), rules=rules)
    )
    assert not pair & walks(g=build_graph(model=m, window=window, rules=rules))


def test_the_climb_on_the_way_is_exact_on_the_bilinear_ground(rules: Rules) -> None:
    """A walk that dips and climbs on its way climbs exactly the bilinear rise, however its ends lie."""
    eps = rules.hubs.level_eps_m
    _, c0, r0 = cells(height=lambda col, row: np.asarray(0.0 * (col + row)))
    profile = np.asarray([1000.0, 1000.0 - 1.8 * eps, 1000.0 + 0.9 * eps, 1000.0 - 0.9 * eps])

    def valley_then_hill(col: "NDArray[np.int64]", row: "NDArray[np.int64]") -> F64:
        return np.asarray(profile[np.clip(col - c0, 0, 3)] + 0.0 * row, dtype=np.float64)

    window, _, _ = cells(height=valley_then_hill)
    w, e = cell_xy(col=c0 + 0.5, row=r0 + 0.5), cell_xy(col=c0 + 3.5, row=r0 + 0.5)
    known, up_ab, up_ba = ground_climbs(
        window=window, a=FRAME.lonlat_of(xy=np.asarray([w])), b=FRAME.lonlat_of(xy=np.asarray([e]))
    )
    assert known[0]
    assert up_ab[0] == pytest.approx(2.7 * eps, rel=1e-4)
    assert up_ba[0] == pytest.approx(1.8 * eps, rel=1e-4)
    deep = np.asarray(
        [1000.0, 1000.0 - 1.2 * rules.hubs.transfer_dz_m, 1000.0 - 1.2 * rules.hubs.transfer_dz_m, 1000.0]
    )

    def valley(col: "NDArray[np.int64]", row: "NDArray[np.int64]") -> F64:
        return np.asarray(deep[np.clip(col - c0, 0, 3)] + 0.0 * row, dtype=np.float64)

    window, _, _ = cells(height=valley)
    m, ids = ends(places={"w": (*w, 1000.0), "e": (*e, 1000.0)}, ground=flat_at, stations=frozenset({"w"}))
    assert not {(ids["w"], ids["e"]), (ids["e"], ids["w"])} & walks(g=build_graph(model=m, window=window, rules=rules))


def test_unknown_terrain_on_the_way_gives_no_walk(rules: Rules) -> None:
    """Two level ends within the link distance with a strip of unknown terrain between them get no walk either way.

    The strip is wider than one post spacing of the terrain grid, so it always holds a column of posts without a
    height and the line between the ends crosses truly unknown terrain, whatever the learned link distance.
    """
    half = 0.45 * rules.hubs.link_m

    def hole(x: F64, y: F64) -> F64:
        return np.asarray(np.where(np.abs(x) < 0.5 * half, np.nan, 1000.0) + 0.0 * y)

    m, ids = ends(
        places={"w": (-half, 0.0, 1000.0), "e": (half, 0.0, 1000.0)}, ground=flat_at, stations=frozenset({"w"})
    )
    got = walks(g=build_graph(model=m, window=terrain(height=hole), rules=rules))
    assert not got & {(ids["w"], ids["e"]), (ids["e"], ids["w"])}


def test_a_steep_step_between_two_close_ends_is_no_cliff_within_the_noise(rules: Rules) -> None:
    """Regression: a run starting a few metres beside and below another run's end was cut off as a cliff.

    The height difference over 5 m is steeper than black's cap, but within the height noise of the terrain.
    """
    d, eps, cap = 5.0, rules.hubs.level_eps_m, rules.runs[RunClass.BLACK].cap100
    step = 0.9 * eps
    assert PERCENT * step > cap * d
    m, ids = ends(
        places={"a": (0.0, 0.0, 1000.0 + step), "b": (d, 0.0, 1000.0)}, ground=flat_at, stations=frozenset({"a"})
    )
    assert (ids["a"], ids["b"]) in walks(g=build_graph(model=m, window=FLAT, rules=rules))
    cliff = eps + 2.0 * cap * d / PERCENT
    m, ids = ends(
        places={"a": (0.0, 0.0, 1000.0 + cliff), "b": (d, 0.0, 1000.0)}, ground=flat_at, stations=frozenset({"a"})
    )
    assert (ids["a"], ids["b"]) not in walks(g=build_graph(model=m, window=FLAT, rules=rules))


def stations(*, places: dict[str, tuple[float, float, float]]) -> tuple[Model, dict[str, str]]:
    """Each place is the bottom station of its own chairlift up 1 km north and 500 m higher."""
    tops = {f"{k}_top": (x, y + 1000.0, z + 500.0) for k, (x, y, z) in places.items()}
    return net(nodes={**places, **tops}, slopes=[], lifts=[(k, f"{k}_top", LiftType.CHAIRLIFT) for k in places])


def _ramp(*, rise: float) -> "Callable[[F64, F64], F64]":
    """Terrain rising by rise over the 105 m between two stations, bound per call instead of by a default."""

    def rising(x: F64, y: F64) -> F64:
        return np.asarray(1000.0 + rise * x / 105.0 + 0.0 * y)

    return rising


def test_two_stations_walk_both_ways_within_the_noise_and_downhill_only_beyond_it(rules: Rules) -> None:
    """Two valley stations 105 m apart walk both ways while the higher lies within the height noise, else only down.

    Owner rule: a walk leads both ways, except that no direction climbs more than the height noise; drawn lifts never
    get a completing transfer, so nothing climbs back up.
    """
    hubs = rules.hubs
    for rise in (0.5 * hubs.level_eps_m, 0.9 * hubs.transfer_dz_m, 2.0 * hubs.transfer_dz_m):
        m, ids = stations(places={"a": (0.0, 0.0, 1000.0), "b": (105.0, 0.0, 1000.0 + rise)})

        g = build_graph(model=m, window=terrain(height=_ramp(rise=rise)), rules=rules)
        got = walks(g=g)
        assert (ids["b"], ids["a"]) in got
        assert ((ids["a"], ids["b"]) in got) == (rise <= hubs.level_eps_m)
        assert WalkKind.TRANSFER not in g.hub_kinds


def test_a_walk_beyond_the_link_distance_leads_over_gentle_ground_only_up_to_the_longest_walk(rules: Rules) -> None:
    """Owner rule: beyond the link distance a walk leads only over gentle ground, both ways within the height noise.

    A gentle walk there falling beyond the noise leads downhill only; a steeper one is no walk, as a skier skis there.
    """
    hubs, target = rules.hubs, rules.runs[RunClass.BLUE].target
    far = 0.5 * (hubs.link_m + hubs.walk_m)
    for drop in (0.9 * hubs.level_eps_m, 0.9 * target * far / PERCENT):
        m, ids = ends(
            places={"a": (0.0, 0.0, 1000.0 + drop), "b": (far, 0.0, 1000.0)}, ground=flat_at, stations=frozenset({"a"})
        )
        got = walks(g=build_graph(model=m, window=FLAT, rules=rules))
        assert (ids["a"], ids["b"]) in got
        assert ((ids["b"], ids["a"]) in got) == (drop <= hubs.level_eps_m)
    steep = 2.0 * target * far / PERCENT
    m, ids = ends(
        places={"a": (0.0, 0.0, 1000.0 + steep), "b": (far, 0.0, 1000.0)}, ground=flat_at, stations=frozenset({"a"})
    )
    assert not {(ids["a"], ids["b"]), (ids["b"], ids["a"])} & walks(g=build_graph(model=m, window=FLAT, rules=rules))
    m, ids = ends(
        places={"a": (0.0, 0.0, 1000.0), "b": (1.01 * hubs.walk_m, 0.0, 1000.0)},
        ground=flat_at,
        stations=frozenset({"a"}),
    )
    assert not {(ids["a"], ids["b"]), (ids["b"], ids["a"])} & walks(g=build_graph(model=m, window=FLAT, rules=rules))


@cast(
    "Callable[[Callable[[list[float], float], None]], Callable[[], None]]",
    given(
        heights=cast("SearchStrategy[list[float]]", st.lists(st.floats(1000.0, 1030.0), min_size=6, max_size=6)),
        spacing=st.floats(3.0, 130.0),
    ),
)
@settings(max_examples=60, deadline=None)
def test_every_walk_leads_both_ways_but_where_a_direction_climbs_beyond_the_noise(
    heights: list[float], spacing: float
) -> None:
    """Property: among run tops around one station, every walk keeps the walk rule, and none climbs beyond the noise."""
    rules = load_rules(text=(ROOT / "rules.json").read_text(encoding="utf-8"))
    places = {f"k{i}": (spacing * (i % 3), spacing * (i // 3), h) for i, h in enumerate(heights)}
    m, _ = ends(places=places, ground=flat_at, stations=frozenset({"k0"}))
    g = build_graph(model=m, window=FLAT, rules=rules)
    assert WalkKind.TRANSFER not in g.hub_kinds  # drawn lifts only
    for e in (e for e, k in enumerate(g.edge_kind) if k == EdgeKind.WALK):
        assert g.z[g.edge_v[e]] <= g.z[g.edge_u[e]] + rules.hubs.level_eps_m
        assert g.edge_length[e] <= rules.hubs.walk_m
    assert_walk_rule(graph=g, model=m, rules=rules, window=FLAT)


def test_walks_depend_on_the_geometry_alone_not_on_the_order_of_the_nodes(rules: Rules) -> None:
    """Regression: a chain bound kept climbing walks greedily in an order; each walk is decided on its own."""
    eps = rules.hubs.level_eps_m
    step = 1.1 * rules.hubs.merge_m  # no place lies on another's run, so only the walks join them
    places = {f"k{i}": (step * (i % 4), step * (i // 4), 1000.0 + 0.45 * eps * ((3 * i) % 7)) for i in range(8)}
    m1, _ = ends(places=places, ground=flat_at, stations=frozenset({"k0", "k5"}))
    m2, _ = ends(places=dict(reversed(list(places.items()))), ground=flat_at, stations=frozenset({"k0", "k5"}))

    def by_place(*, m: Model) -> set[tuple[tuple[float, ...], tuple[float, ...]]]:
        g = build_graph(model=m, window=FLAT, rules=rules)
        at = {n: tuple(g.lonlat[k].round(9)) for k, n in enumerate(g.node_ids)}
        return {(at[a], at[b]) for a, b in walks(g=g)}

    assert by_place(m=m1) == by_place(m=m2)


def test_loading_a_distant_resort_leaves_local_walks_unchanged(rules: Rules) -> None:
    """Regression: a resort two degrees south shifts the graph frame, which must not flip a walk near the threshold."""
    places = {"w": (0.0, 0.0, 1000.0), "e": (0.995 * rules.hubs.link_m, 0.0, 1000.0)}
    alone, _ = ends(places=places, ground=flat_at, stations=frozenset({"w"}))
    both, _ = ends(places={**places, "f": (0.0, -222_640.0, 1500.0)}, ground=flat_at, stations=frozenset({"w"}))

    def near(*, m: Model) -> set[tuple[tuple[float, ...], tuple[float, ...]]]:
        g = build_graph(model=m, window=FLAT, rules=rules)
        return {
            (tuple(m.nodes[a].lonlat.round(9)), tuple(m.nodes[b].lonlat.round(9)))
            for a, b in walks(g=g)
            if a in m.nodes and b in m.nodes and abs(m.nodes[a].lat - FRAME.lat0) < 1.0
        }

    assert near(m=alone)
    assert near(m=alone) == near(m=both)


class _Quiet:
    """A progress sink nobody watches."""

    @staticmethod
    def advance(*, stage: Stage, done: int, total: int) -> None:
        del stage, done, total


def test_a_run_keeps_its_mapped_direction_unless_its_ends_say_clearly_otherwise(rules: Rules) -> None:
    """Regression: a level piece mapped into a station was turned round by a metre of height noise."""
    level = 0.5 * rules.hubs.level_eps_m / RAMP_RISE  # the mapped end lies within the noise above the start
    clear = 4.0 * rules.hubs.level_eps_m / RAMP_RISE
    mapped = {"level": np.asarray([[0.0, 0.0], [0.0, level]]), "uphill": np.asarray([[500.0, 0.0], [500.0, clear]])}
    area = AreaData(
        id="t",
        name="t",
        bbox=(FRAME.lon0 - 0.01, FRAME.lat0 - 0.01, FRAME.lon0 + 0.01, FRAME.lat0 + 0.01),
        lifts=(),
        runs=tuple(
            RealRun(
                source_id=k,
                name=k,
                diff="easy",
                use="downhill",
                groom="",
                status="operating",
                lonlat=FRAME.lonlat_of(xy=xy),
            )
            for k, xy in mapped.items()
        ),
        excluded=(),
        places=(),
        children=(),
        mapped=(),
        joining_runs=(),
        joining_lifts=(),
    )
    m = import_areas(
        model=empty_model(alpinfans_version="t"),
        load=AreaLoad(areas=[area], loaded=[]),
        window=RAMP,
        rules=rules,
        progress=_Quiet(),
    )
    by = {s.source_id: s for s in m.slopes.values()}
    assert m.nodes[by["level"].nodes[0]].z < m.nodes[by["level"].nodes[-1]].z  # as mapped
    assert m.nodes[by["uphill"].nodes[0]].z > m.nodes[by["uphill"].nodes[-1]].z  # turned downhill


def test_end_clusters_are_bounded_across_and_share_stations_of_different_lifts(rules: Rules) -> None:
    """Regression: near ends chained into one node of any size, and two lifts' stations 1 m apart stayed two nodes.

    Owner rule: lifts ending close together share one station.
    """
    r = rules.hubs.merge_m
    xy = np.asarray([[0.0, 0.0], [0.6 * r, 0.0], [1.2 * r, 0.0], [5 * r, 0.0], [5 * r + 1.0, 0.0]])
    ends = Ends(
        lonlat=FRAME.lonlat_of(xy=xy),
        owner=np.asarray([0, 1, 2, 3, 4], dtype=np.intp),
        station=np.asarray([False, False, False, True, True]),
    )
    assert end_clusters(ends=ends, radius=r).tolist() == [0, 0, 2, 3, 3]


def test_end_clusters_never_join_both_ends_of_one_object_nor_two_existing_nodes(rules: Rules) -> None:
    """A lift whose two stations lie within the merge distance keeps two nodes; two existing nodes never merge."""
    r = rules.hubs.merge_m
    xy = np.asarray([[0.0, 0.0], [0.5 * r, 0.0], [9 * r, 0.0], [9 * r + 1.0, 0.0]])
    ends = Ends(
        lonlat=FRAME.lonlat_of(xy=xy),
        owner=np.asarray([7, 7, -1, -1], dtype=np.intp),
        station=np.asarray([True, True, False, False]),
    )
    assert end_clusters(ends=ends, radius=r).tolist() == [0, 1, 2, 3]


def test_a_run_end_joins_the_station_node_it_lies_within_the_merge_distance_of(rules: Rules) -> None:
    """Regression (owner review of Ischgl): run 4 started 41.5 m from the shared top of two gondolas, its own node.

    The two stations lie 0.8 merge distances apart, so the run end lay farther than the merge distance from one of them;
    the node is their median, and an end within the merge distance of it is that node, while one beyond stays apart.
    """
    r = rules.hubs.merge_m
    xy = np.asarray([[0.0, -0.4 * r], [0.0, 0.4 * r], [0.9 * r, -0.3 * r], [0.0, -1.3 * r]])
    ends = Ends(
        lonlat=FRAME.lonlat_of(xy=xy),
        owner=np.asarray([0, 1, 2, 3], dtype=np.intp),
        station=np.asarray([True, True, False, False]),
    )
    assert end_clusters(ends=ends, radius=r).tolist() == [0, 0, 0, 3]


def test_the_shortest_slope_route_skis_rather_than_riding_a_gondola_down(rules: Rules) -> None:
    """Regression: the least-skiing route rode the gondola down, 0 m skied, instead of skiing the run beside it."""
    m, ids = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[("bot", "top", LiftType.GONDOLA)])
    m = ridden_down(model=m)
    g = build_graph(model=m, window=FLAT, rules=rules)
    res = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.RED), start=ids["top"], end=ids["bot"])
    assert res.kind == Outcome.DONE
    out = res.value
    route = out[RunClass.RED][Criterion.SHORTEST_SLOPE]
    assert route is not None
    assert [g.edge_kind[e] for e in route.edges] == [EdgeKind.SLOPE]
    easy = out[RunClass.BLUE][Criterion.SHORTEST_SLOPE]
    assert easy is not None
    assert [g.edge_kind[e] for e in easy.edges] == [EdgeKind.LIFT_DOWN]  # the red run lies above the cap


@pytest.mark.parametrize("kind", list(LiftType))
def test_a_route_rides_a_lift_down_only_where_it_rides_down(rules: Rules, kind: LiftType) -> None:
    """Owner rule: a slope is skied downhill only and a lift ridden down only where it is set to ride down."""
    m, ids = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[("bot", "top", kind)])
    g = build_graph(model=m, window=FLAT, rules=rules)
    res = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.RED), start=ids["top"], end=ids["bot"])
    assert res.kind == Outcome.DONE
    assert res.value[RunClass.BLUE][Criterion.SHORTEST_SLOPE] is None  # up only: no way down below the red run
    assert EdgeKind.LIFT_DOWN not in g.edge_kind
    up = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.RED), start=ids["bot"], end=ids["top"])
    assert up.kind == Outcome.DONE
    climb = up.value[RunClass.BLUE][Criterion.FEWEST_LIFTS]
    assert climb is not None
    assert [g.edge_kind[e] for e in climb.edges] == [EdgeKind.LIFT]  # the run is never skied uphill


def test_the_shortest_slope_route_takes_the_least_distance_before_the_gentlest(rules: Rules) -> None:
    """Regression: length plus a drop penalty chose a longer route; least distance comes first, gentleness second.

    The direct run is 1050 m long and drops 500 m; the route over a lift skis 1000 m but drops 1100 m.
    """
    m, ids = net(
        nodes={
            "s": (0.0, 0.0, 1500.0),
            "e": (1050.0, 0.0, 1000.0),
            "low": (300.0, -float(np.sqrt(600.0**2 - 300.0**2)), 700.0),
            "high": (750.0, float(np.sqrt(400.0**2 - 300.0**2)), 1300.0),
        },
        slopes=[("s", "e"), ("s", "low"), ("high", "e")],
        lifts=[("low", "high", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    res = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.BLUE), start=ids["s"], end=ids["e"])
    assert res.kind == Outcome.DONE
    out = res.value
    route = out[RunClass.RED][Criterion.SHORTEST_SLOPE]
    assert route is not None
    assert route.slope_length == pytest.approx(1000.0, rel=1e-3)
    assert route.n_lifts == 1
    fewest = out[RunClass.BLUE][Criterion.FEWEST_LIFTS]
    assert fewest is not None
    assert fewest.n_lifts == 0


def bent(*, model: Model, paths: dict[str, list[tuple[float, float]]]) -> Model:
    """The design with each named slope laid along its local (x, y) polyline on the ramp, densified every 25 m."""
    b = Builder.of(model=model)
    for sid, path in paths.items():
        xy = np.asarray(path, dtype=np.float64)
        arc = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))))
        at = np.linspace(0.0, arc[-1], int(arc[-1] // 25.0) + 2)
        pts = np.column_stack((np.interp(at, arc, xy[:, 0]), np.interp(at, arc, xy[:, 1])))
        ll = FRAME.lonlat_of(xy=pts)
        x = b.slopes[sid]
        ll[0], ll[-1] = b.nodes[x.nodes[0]].lonlat, b.nodes[x.nodes[1]].lonlat
        b.slopes[sid] = Slope(
            id=x.id,
            name=x.name,
            placeholder=False,
            sources=x.sources,
            nodes=x.nodes,
            breaks=(0, at.size - 1),
            coords=np.column_stack([ll, 1000.0 + RAMP_RISE * pts[:, 1]]),
            sketch=ll,
            difficulty=x.difficulty,
        )
    return b.done()


def test_a_route_that_may_not_zigzag_takes_the_least_way_that_stays_on_its_slopes(rules: Rules) -> None:
    """Regression: the detour off a bulging slope was replaced by the bulge after the search, 2497 m long.

    The least route left the bulge for a crossing run and rejoined it below; a run beside it reaches the end in 2236 m
    without any detour, so that run is the least route that stays on its slopes.
    """
    m, ids = net(
        nodes={
            "top": on_ramp(x=0.0, y=0.0),
            "bot": on_ramp(x=0.0, y=-2000.0),
            "t_top": on_ramp(x=200.0, y=-300.0),
            "t_bot": on_ramp(x=200.0, y=-1700.0),
        },
        slopes=[("top", "bot"), ("t_top", "t_bot"), ("top", "bot")],
        lifts=[],
    )
    bulge = [(0.0, 0.0), (0.0, -400.0), (600.0, -1000.0), (0.0, -1600.0), (0.0, -2000.0)]
    beside = [(0.0, 0.0), (-500.0, -1000.0), (0.0, -2000.0)]
    model = bent(model=m, paths={"s1": bulge, "s3": beside})
    g = build_graph(model=model, window=RAMP, rules=rules)
    assert sum(1 for n in g.node_ids if n.startswith("x")) == 2  # the straight run crosses the bulge twice
    res = plan(graph=g, classes=dict.fromkeys(model.slopes, RunClass.BLUE), start=ids["top"], end=ids["bot"])
    assert res.kind == Outcome.DONE
    for c in Criterion:
        route = res.value[RunClass.BLUE][c]
        assert route is not None
        assert {g.edge_entity[e] for e in route.edges} == {"s3"}, c
        assert route.slope_length == pytest.approx(2236.0, rel=1e-3)


def test_no_route_names_its_cause_from_the_components(rules: Rules) -> None:
    m, ids = net(
        nodes={**LOOP, "far": (20_000.0, 0.0, 1000.0), "far_top": (20_000.0, 1500.0, 1500.0)},
        slopes=[("top", "bot")],
        lifts=[("far", "far_top", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    classes = dict.fromkeys(m.slopes, RunClass.BLUE)
    up = plan(graph=g, classes=classes, start=ids["bot"], end=ids["top"])
    assert up.kind == Outcome.REFUSED
    assert up.reason == RefusalReason.NO_ROUTE
    assert up.detail == {"why": NoRoute.DIRECTION.value}
    apart = plan(graph=g, classes=classes, start=ids["bot"], end=ids["far"])
    assert apart.kind == Outcome.REFUSED
    assert apart.detail == {"why": NoRoute.SEPARATE.value}


def test_no_route_claims_the_way_back_only_where_one_exists(rules: Rules) -> None:
    """Regression: two nodes of one network without a route were said to be reached the other way, never checked.

    Two runs end at one valley node, so their tops share a network that leads from neither top to the other.
    """
    m, ids = net(
        nodes={"a": (0.0, 1500.0, 1500.0), "b": (1000.0, 1500.0, 1500.0), "v": (500.0, 0.0, 1000.0)},
        slopes=[("a", "v"), ("b", "v")],
        lifts=[],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    res = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.BLUE), start=ids["a"], end=ids["b"])
    assert res.kind == Outcome.REFUSED
    assert res.detail == {"why": NoRoute.NEITHER.value}


def test_an_empty_design_on_a_terrain_window_builds_an_empty_network(rules_text: str) -> None:
    """Regression: a route worker set its window before any resort was loaded and crashed on the empty network."""
    s = booted_session(rules_text=rules_text)
    win = load_window(name="hochzeiger")
    out = call(session=s, method="set_dem", args={"dem_meta": meta_of(win=win)}, buf=win.buffer())
    assert "state" in out
    g = s.der().graph
    assert g.n_nodes == 0
    assert not g.hub_links


def _shortest(*, s: Session, start: str, end: str) -> J:
    """The shortest easy route between two nodes."""
    return call(session=s, method="route_plan", args={"start": start, "end": end}, buf=None)["routes"]["blue"][
        "shortest_slope"
    ]


def test_a_walk_only_route_shows_its_walk(hochzeiger: Session) -> None:
    """Regression: a walk is a visible leg of a route, with both its ends on the route line, never dropped."""
    g = hochzeiger.der().graph
    skied = {
        (u, v) for u, v, k in zip(g.edge_u.tolist(), g.edge_v.tolist(), g.edge_kind, strict=True) if k != EdgeKind.WALK
    }
    pairs = [(a, b) for a, b, _ in g.hub_links if a < g.n_model and b < g.n_model and (a, b) not in skied]
    # The first walked pair whose shortest route is that walk alone: a route may also walk on and ski the rest.
    routes = ((a, b, _shortest(s=hochzeiger, start=g.node_ids[a], end=g.node_ids[b])) for a, b in pairs)
    a, b, route = next((a, b, r) for a, b, r in routes if [x["kind"].text for x in r["steps"]] == ["walk"])
    leg = route["steps"][0]["coords"].floats
    np.testing.assert_allclose(leg[:, :2], g.lonlat[[a, b]], atol=1e-6)  # the dataset precision
    np.testing.assert_allclose(leg[:, 2], g.z[[a, b]], atol=0.05)  # heights to a decimetre
    np.testing.assert_allclose(route["coords"].floats, leg)


@cast(
    "Callable[[Callable[[list[float]], None]], Callable[[], None]]",
    given(cross=cast("SearchStrategy[list[float]]", st.lists(st.floats(-150.0, 150.0), min_size=1, max_size=50))),
)
def test_a_width_is_the_terrain_limit_between_its_class_minimum_and_maximum(cross: list[float]) -> None:
    """Regression: a width is the terrain-feasible width within the class band, the one width shown and built.

    Regression: the shown width fell below the class minimum while the earthwork took the minimum, two width models.
    """
    c = np.asarray(cross, dtype=np.float64)
    c_ok = 12.0
    for band in WIDTH_BAND.values():
        w = slope_width(cross_slope=c, band=band, c_ok=c_ok)
        limit = terrain_width(cross_slope=c, band=band, c_ok=c_ok)
        assert np.all((w >= band.w_min) & (w <= band.w_max))
        assert np.all((w == band.w_max) | (w == band.w_min) | (w == limit))
        assert np.all(w[limit < band.w_min] == band.w_min)  # never narrower than the class's narrowest piste
        assert np.all(w[np.abs(c) <= c_ok] == band.w_max)  # full width up to the class's median cross-slope


def _load_twin(*, session: Session, shift_m: float) -> bool:
    """Delete a real piste, then load another area holding a copy of it under a new id shifted east by shift_m.

    Returns:
        Whether the copy was imported.
    """
    area = load_area(name="hochzeiger")
    slope = next(x for x in session.model.slopes.values() if x.source_id is not None)
    feats = [json_obj(value=f, where="feature") for f in json_arr(value=area["features"], where="features")]
    feat = next(f for f in feats if json_obj(value=f["properties"], where="properties")["id"] == slope.source_id)
    assert "state" in call(session=session, method="delete_object", args={"object_id": slope.id}, buf=None)
    line = json_rows(value=json_obj(value=feat["geometry"], where="geometry")["coordinates"], where="coordinates")
    lat = float(np.mean([p[1] for p in line]))
    east = shift_m / (METRES_PER_DEG * float(np.cos(np.radians(lat))))
    twin: dict[str, Json] = {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [[round(p[0] + east, 6), p[1]] for p in line]},
        "properties": {**json_obj(value=feat["properties"], where="properties"), "id": "rebuilt", "area": "other"},
    }
    win = load_window(name="hochzeiger")
    out = call(
        session=session,
        method="load_areas",
        # An extra loaded resort of the search index, as a search loads only resorts.
        args={
            "areas": [{**area, "id": spare_resort_ids()[0], "name": "Other", "features": [twin]}],
            "dem_meta": meta_of(win=win),
        },
        buf=win.buffer(),
    )
    assert "state" in out
    return any(x.source_id == "rebuilt" for x in session.model.slopes.values())


def test_a_piste_on_a_deleted_one_under_another_id_is_imported(hochzeiger: Session) -> None:
    """Regression: the deleted piste stays loaded and keeps its deletion; another feature on its line is imported."""
    assert _load_twin(session=hochzeiger, shift_m=0.0)


def test_a_distinct_piste_beside_a_deleted_one_is_imported(hochzeiger: Session) -> None:
    """Regression: a deleted real piste is matched by its whole geometry, not by the endpoint merge distance."""
    assert _load_twin(session=hochzeiger, shift_m=25.0)


# --- real resorts, loaded as the app loads them (slow: the cached DEM and the local data build) -------------------


@dataclass(frozen=True)
class AppLoad:
    """One resort as the app loads it: its own area alone, and the terrain window of its box plus the window margin."""

    areas: list[Json]
    window: DemWindow


def app_load(*, area_id: str) -> AppLoad:
    """The area as a search loads it: only the features alpinfans assigns it, on its box plus the window margin.

    Args:
        area_id: The alpinfans area id.

    Returns:
        The load.
    """
    doc = json_obj(value=area_json(area_id=area_id), where=area_id)
    w, s, e, n = json_nums(value=doc["bbox"], where="bbox")
    m = WINDOW_MARGIN_DEG
    bounds = Bounds(west=w - m, south=s - m, east=e + m, north=n + m)
    return AppLoad(areas=[doc], window=read_window(path=cache_path(), bounds=bounds))


ISCHGL = "af-pin26"
SOELDEN = "78e5f98d8527df7216b08962f372659abcd4f711"
# The Samnaun ski-bus returns, valley runs into Laret and Compatsch with no lift or walk back, real incompleteness;
# and the runs whose mapped end only lies beside another run, without a shared node: walks exist only at lift stations.
# Ends a hair from another run's node share it (three runs lay 0.1 to 2 m off and joined by no walk). The run that
# starts beside the Musellalift bottom, which a walk joins to it both ways, lies in the core. Each run is named by the
# prefix of its alpinfans id, as slope ids renumber whenever the loaded features change.
ISCHGL_GENUINE = frozenset(
    {
        "35f4f4f1e2",  # Alp Trida-Samnaun Laret
        "650fd7c310",  # Skiweg Laret-West
        "6a3cb89d12",  # the Laret run
        "7b48c8c115",  # Skiweg Compatsch
        "dc44ce3941",  # 61
        "156c5dcc32",  # the run named after its place, unnamed in the data
        "26d4e07a90",  # Mittelstation Silvrettabahn A1 - Ischgl
        "b642268301",  # Samnaun Dorf - Talstation Ravaisch
    }
)


def apart_sources(*, s: Session) -> set[str]:
    """The alpinfans id prefixes, as ISCHGL_GENUINE names them, of every slope outside the core areas."""
    apart = [sid for sid, info in s.der().slopes.items() if info.in_core is False]
    return {src.id[:10] for sid in apart for src in s.model.slopes[sid].sources}


def _resort(*, area_id: str, rules_text: str) -> Session:
    load = app_load(area_id=area_id)
    return session_for(rules_text=rules_text, areas=load.areas, win=load.window)


def _station(*, s: Session, lift: str, end: str) -> str:
    x = next(x for x in s.model.lifts.values() if x.name == lift)
    return {"bottom": x.bottom, "top": x.top}[end]


def rejoined_slopes(*, graph: SkiGraph, edges: tuple[int, ...]) -> list[str]:
    """The slopes a route leaves and comes back to farther down, the zigzag of a skier between two slopes."""
    stretches: list[list[object]] = []  # [entity, is a slope, from, to] per run of edges on one object
    for e in edges:
        entity = graph.edge_entity[e]
        if stretches and stretches[-1][0] == entity:
            stretches[-1][3] = graph.edge_s1.item(e)
        elif not stretches or stretches[-1][0] != entity:
            stretches.append(
                [entity, graph.edge_kind[e] == EdgeKind.SLOPE, graph.edge_s0.item(e), graph.edge_s1.item(e)]
            )
        else:
            msg = "unreachable: an edge continues the last stretch or not"
            raise ValueError(msg)
    return [
        str(b[0])
        for i, a in enumerate(stretches)
        for b in stretches[i + 1 :]
        if a[1] and b[0] == a[0] and cast("float", b[2]) >= cast("float", a[3])
    ]


@pytest.mark.slow
def test_no_planned_route_leaves_a_slope_to_rejoin_it_farther_down(rules_text: str) -> None:
    """Regression: a route zigzagged between two slopes that cross or touch, leaving one and rejoining it farther down.

    481 of 1222 Ischgl routes from lift tops to lift bottoms did so to save a few metres; such a detour is skied on the
    slope itself.
    """
    s = _resort(area_id=ISCHGL, rules_text=rules_text)
    d = s.der()
    classes = {sid: info.run_class for sid, info in d.slopes.items()}
    lifts = list(s.model.lifts.values())
    routes = 0
    for a, b in itertools.islice(itertools.product(lifts, lifts), 0, None, 7):
        res = plan(graph=d.graph, classes=classes, start=a.top, end=b.bottom)
        if a.top != b.bottom and res.kind == Outcome.DONE:
            for by in res.value.values():
                for route in by.values():
                    if route is not None:
                        routes += 1
                        assert not rejoined_slopes(graph=d.graph, edges=route.edges), (a.name, b.name)
                    elif route is None:
                        pass  # the other case leaves everything as it is
                    else:
                        assert_never(route)
        elif a.top == b.bottom or res.kind == Outcome.REFUSED:
            continue
        else:
            msg = "unreachable: a pair is the same station, refused or planned"
            raise ValueError(msg)
    assert routes > 1000


# Ski Arlberg queries whose search for a route that stays on its slopes took routes in cost order for over 11 minutes:
# a dense web of walks gave thousands of near-least routes with one detour, from one lift's top to another's bottom.
ARLBERG_SLOW_ROUTES = (("Nassereinbahn", "Galzigbahn"), ("Galzigbahn", "Rendlbahn"))
# The CPU time a route query may take, s: well under the time a user waits for an answer.
ROUTE_QUERY_MAX_S = 1.0


def test_a_route_through_a_web_of_walks_answers_at_once_and_stays_on_its_slopes(rules_text: str) -> None:
    """Regression: the route planner never answered on Ski Arlberg from the Zugerbergbahn top to the Madlochbahn bottom.

    Every least route rejoined a slope it had left, and the routes were taken in cost order until one did not; the
    search now remembers each edge a least route left a slope by, so a few searches find the least route that stays.
    """
    arlberg = max((r for r in index() if r.name == "Ski Arlberg"), key=lambda r: r.km)
    s = _resort(area_id=arlberg.id, rules_text=rules_text)
    d = s.der()
    classes = {sid: info.run_class for sid, info in d.slopes.items()}
    for top, bottom in ARLBERG_SLOW_ROUTES:
        t = time.process_time()
        res = plan(
            graph=d.graph,
            classes=classes,
            start=_station(s=s, lift=top, end="top"),
            end=_station(s=s, lift=bottom, end="bottom"),
        )
        assert time.process_time() - t < ROUTE_QUERY_MAX_S, (top, bottom)
        assert res.kind == Outcome.DONE, (top, bottom)
        routes = [r for by in res.value.values() for r in by.values() if r is not None]
        assert routes, (top, bottom)
        assert not any(rejoined_slopes(graph=d.graph, edges=r.edges) for r in routes), (top, bottom)


@pytest.mark.slow
def test_ischgl_flags_exactly_its_samnaun_bus_returns(rules_text: str) -> None:
    s = _resort(area_id=ISCHGL, rules_text=rules_text)
    assert apart_sources(s=s) == ISCHGL_GENUINE


@pytest.mark.slow
def test_the_silvrettabahn_mid_station_skis_to_the_fimbabahn_mid_station(rules_text: str) -> None:
    """The owner's named case: the mid-stations 178 m apart and 46 m apart in height are joined by the red run."""
    s = _resort(area_id=ISCHGL, rules_text=rules_text)
    start = _station(s=s, lift="Silvrettabahn II", end="bottom")
    end = _station(s=s, lift="Fimbabahn II", end="bottom")
    out = call(session=s, method="route_plan", args={"start": start, "end": end}, buf=None)
    for crit in ("fewest_lifts", "shortest_slope"):
        steps = {x["kind"].text for x in out["routes"]["red"][crit]["steps"]}
        assert "slope" in steps
        assert not {"lift", "lift_down"} & steps


@pytest.mark.slow
def test_the_samnaun_village_run_and_the_ravaisch_valley_run_share_no_walk(rules_text: str) -> None:
    """Owner rule: walks exist only at lift stations, so two runs whose ends only lie near each other stay apart."""
    s = _resort(area_id=ISCHGL, rules_text=rules_text)
    by = {x.name: x for x in s.model.slopes.values()}
    start = by["80"].nodes[0]
    end = by["Samnaun Dorf \u2013 Talstation Ravaisch"].nodes[0]
    out = call(session=s, method="route_plan", args={"start": start, "end": end}, buf=None)
    assert out["refused"]["reason"].text == "no_route"


@pytest.mark.slow
def test_the_soelden_glacier_valley_stations_walk_both_ways(rules_text: str) -> None:
    """Regression (owner): the Gletscherexpress and Schwarze Schneid I valley stations, 96 m apart, walked down only.

    Owner rule: on site a skier walks up from the Gletscherexpress to the Schwarze Schneid I valley station at the
    Rettenbach car park, so the second pass builds that climbing transfer, the only way from the town onto the glacier.
    """
    s = _resort(area_id=SOELDEN, rules_text=rules_text)
    g = s.der().graph
    low = g.index(node_id=_station(s=s, lift="Gletscherexpress", end="bottom"))
    high = g.index(node_id=_station(s=s, lift="Schwarze Schneid I", end="bottom"))
    got = set(zip(g.edge_u.tolist(), g.edge_v.tolist(), strict=True))
    assert (high, low) in got
    assert (low, high) in got


# 4 Vallées as the search index names it, its Tortin chairlift, and a lift of each of the two sides it joins:
# Siviez on the Nendaz side, where the chairlift starts, and Médran above Verbier.
FOUR_VALLEES = "4 Vallées \u2013 Verbier/La Tzoumaz/Nendaz/Veysonnaz/Thyon"
TORTIN = "Tortin"
NENDAZ = ("Siviez",)
VERBIER = ("Médran 2",)


@pytest.mark.slow
def test_the_tortin_chairlift_rides_down_so_the_nendaz_side_joins_verbier(rules_text: str) -> None:
    """Regression (owner): 4 Vallées' Tortin chairlift, Siviez up to Tortin, rode up only, so Nendaz stayed apart.

    No blue or red run leads from its top back to Siviez, only freeride routes and a connector mapped uphill, so the
    import's way-back check sets it to ride down, and its ride down joins the Nendaz side with Verbier.
    """
    row = max((r for r in index() if r.name == FOUR_VALLEES), key=lambda r: r.km)
    s = _resort(area_id=row.id, rules_text=rules_text)
    tortin = [x for x in s.model.lifts.values() if x.name == TORTIN]
    assert tortin
    assert all(x.rides_down for x in tortin)
    g = s.der().graph
    labels = scc_labels(graph=g)
    sides = {name: labels[g.index(node_id=_station(s=s, lift=name, end="bottom"))] for name in (*NENDAZ, *VERBIER)}
    assert len(set(sides.values())) == 1, sides


@pytest.mark.slow
def test_soeldens_glacier_and_town_are_one_resort_in_which_every_lift_lies_in_the_core(
    rules_text: str,
) -> None:
    """Owner rule: every real resort is one network; the Rettenbach transfer joins Sölden's glacier and town.

    Skiers board the Seiterjöchl T-bar at an entrance halfway along its line that the data does not map, and no run
    reaches its valley station, so no way leads from its top back to its bottom: the import's way-back check sets it
    to ride down (owner rule), and its ride down holds it in the core.
    """
    s = _resort(area_id=SOELDEN, rules_text=rules_text)
    apart = {str(s.model.lifts[k].name) for k, info in s.der().lifts.items() if not info.in_core}
    assert apart == set()
    assert all(x.rides_down for x in s.model.lifts.values() if x.name == "Seiterjöchl")
    # Run 21a ends only beside another run, with no shared node and no lift station there: it stays apart.
    assert apart_sources(s=s) == {"932b7055ac"}


def test_a_loose_line_crossing_a_core_line_between_their_vertices_lies_at_no_distance_from_it() -> None:
    # Regression: the gap was measured from vertices to segments only, so two lines that cross between their vertices
    # stood as far apart as their nearest vertex, and a crossing loose run could count to a farther core.
    loose = [np.asarray([[-1000.0, 0.0], [1000.0, 0.0]])]
    own = [np.asarray([[0.0, -1000.0], [0.0, 1000.0]]), np.asarray([[5000.0, 0.0], [5000.0, 10.0]])]
    assert line_gaps(loose=loose, own=own).tolist() == [0.0]
    apart = [np.asarray([[-1000.0, 2000.0], [1000.0, 2000.0]])]
    assert line_gaps(loose=apart, own=own).tolist() == [1000.0]


def as_real(*, model: Model) -> Model:
    """The design with every lift imported: a real lift's source is its own station line."""
    lifts = {
        k: replace(x, sources=(Source(id=f"real-{k}", line=model.lonlats(ids=(x.bottom, x.top))),))
        for k, x in model.lifts.items()
    }
    return replace(model, lifts=frozen_map(d=lifts))


def _stations_of(*, graph: SkiGraph, lifts: list[Lift]) -> tuple[set[int], set[int]]:
    """Where riders leave the given lifts and where they board them."""
    down = [x for x in lifts if x.rides_down]
    leave = {graph.index(node_id=x.top) for x in lifts} | {graph.index(node_id=x.bottom) for x in down}
    board = {graph.index(node_id=x.bottom) for x in lifts} | {graph.index(node_id=x.top) for x in down}
    return leave, board


def assert_walk_rule(*, graph: SkiGraph, model: Model, rules: Rules, window: DemWindow) -> None:
    """Owner rule: every automatic walk joins a lift station to a node and leads both ways but where a way climbs.

    Both ends are model nodes, at least one a lift station, never the two stations of one lift nor a place on a slope's
    line, and the slopes alone never already lead from its start to its end. A pair walked one way only climbs beyond
    the height noise the other way, or the slopes alone lead it there. A walk climbing beyond the noise is a completing
    transfer between two real lifts: out of a station riders leave into one they board within the link distance, and
    without it no way leads from its start to its end.
    """
    eps = rules.hubs.level_eps_m
    stations = {graph.index(node_id=n) for x in model.lifts.values() for n in (x.bottom, x.top)}
    own = {frozenset((graph.index(node_id=x.bottom), graph.index(node_id=x.top))) for x in model.lifts.values()}
    slope = [e for e, k in enumerate(graph.edge_kind) if k == EdgeKind.SLOPE]
    mat = csr_array((np.ones(len(slope)), (graph.edge_u[slope], graph.edge_v[slope])), shape=(graph.n_nodes,) * 2)
    walk = [e for e, k in enumerate(graph.edge_kind) if k == EdgeKind.WALK]
    pairs = {(int(graph.edge_u[e]), int(graph.edge_v[e])) for e in walk}
    skied = np.isfinite(dijkstra(mat, directed=True))
    for u, v in sorted(pairs):
        at = (graph.node_ids[u], graph.node_ids[v])
        assert u < graph.n_model, at
        assert v < graph.n_model, at
        assert u in stations or v in stations, at
        assert frozenset((u, v)) not in own, at  # another lift's station, never the own lift's other end
        assert not skied[u, v], at
    one_way = sorted((u, v) for u, v in pairs if (v, u) not in pairs)
    back = np.asarray([(v, u) for u, v in one_way], dtype=np.intp).reshape(-1, 2)
    _, climb, _ = ground_climbs(window=window, a=graph.lonlat[back[:, 0]], b=graph.lonlat[back[:, 1]])
    rise = graph.z[back[:, 1]] - graph.z[back[:, 0]]
    for (u, v), c, r in zip(one_way, climb.tolist(), rise.tolist(), strict=True):
        assert max(c, r) > eps or skied[v, u], (graph.node_ids[u], graph.node_ids[v])
    _assert_completing_transfers(graph=graph, model=model, rules=rules)


def _transfer_ends(*, graph: SkiGraph, model: Model, link_m: float) -> tuple[set[int], set[int], dict[int, int]]:
    """Where a completing transfer may start and end, and per real station no slope holds the run node it walks to."""
    real = [x for x in model.lifts.values() if x.sources]
    leave, board = _stations_of(graph=graph, lifts=real)
    runs = [x.nodes for x in model.slopes.values() if x.sources]
    starts = {graph.index(node_id=nodes[0]) for nodes in runs}
    out_of = leave | {graph.index(node_id=nodes[-1]) for nodes in runs}
    own = runless_station_nodes(model=model, link_m=link_m)
    runless = {graph.index(node_id=k): graph.index(node_id=n) for k, n in own.items()}
    return out_of, board | ((leave | board) & starts), runless


def _mapped_gap(*, graph: SkiGraph, model: Model, ends: tuple[int, int], merge_m: float) -> float:
    """The least distance of two nodes' places: each node, and its real lifts' mapped stations within merge_m of it."""
    mapped = [(n, s.line[k]) for x in model.lifts.values() for s in x.sources for k, n in ((0, x.bottom), (-1, x.top))]
    places = []
    for node in ends:
        here = graph.lonlat[node][None, :]
        own = [ll[None, :] for n, ll in mapped if n == graph.node_ids[node]]
        places.append(np.vstack([here, *(ll for ll in own if pair_distance(a=ll, b=here).item(0) <= merge_m)]))
    a, b = places
    return float(np.amin(pair_distance(a=np.repeat(a, len(b), axis=0), b=np.tile(b, (len(a), 1)))))


def _assert_completing_transfers(*, graph: SkiGraph, model: Model, rules: Rules) -> None:
    """Every walk climbing beyond the noise is a completing transfer of the second pass between real objects.

    It leads within the link distance out of a station riders leave a real lift at, or the end of a real run, into a
    station riders board a real lift at or a real run starts at, or either way between a real station no slope holds
    and its own run node, the one the import gave it, and without it no way leads from its start to its end.
    """
    out_of, into, runless = _transfer_ends(graph=graph, model=model, link_m=rules.hubs.link_m)
    eps = rules.hubs.level_eps_m
    walk = [e for e, k in enumerate(graph.edge_kind) if k == EdgeKind.WALK]
    every = np.arange(graph.edge_u.size)
    for e in [e for e in walk if graph.z[graph.edge_v[e]] > graph.z[graph.edge_u[e]] + eps]:
        u, v = int(graph.edge_u[e]), int(graph.edge_v[e])
        at = (graph.node_ids[u], graph.node_ids[v])
        to_runless = v in runless and runless[v] == u and v in into
        from_runless = u in runless and runless[u] == v and u in out_of
        assert (u in out_of and v in into) or to_runless or from_runless, at
        assert _mapped_gap(graph=graph, model=model, ends=(u, v), merge_m=rules.hubs.merge_m) <= rules.hubs.link_m, at
        other = every[every != e]
        rest = csr_array((np.ones(other.size), (graph.edge_u[other], graph.edge_v[other])), shape=(graph.n_nodes,) * 2)
        assert not np.isfinite(dijkstra(rest, directed=True, indices=u)[v]), at


@pytest.mark.slow
@pytest.mark.parametrize("name", ["Ischgl/Samnaun \u2013 Silvretta Arena", "Ski Arlberg", "Serfaus Fiss Ladis"])
def test_every_walk_of_a_real_resort_keeps_the_walk_rule(rules_text: str, name: str) -> None:
    """Regression (owner screenshots): dashed walks joined slopes away from any station, or a slope passing by.

    Walks also ran beside slopes that lead there.
    """
    row = max((r for r in index() if r.name == name), key=lambda r: r.km)
    s = _resort(area_id=row.id, rules_text=rules_text)
    assert_walk_rule(graph=s.der().graph, model=s.model, rules=s.rules, window=s.win())


def test_every_walk_of_a_loaded_resort_keeps_the_walk_rule(hochzeiger: Session) -> None:
    assert_walk_rule(
        graph=hochzeiger.der().graph, model=hochzeiger.model, rules=hochzeiger.rules, window=hochzeiger.win()
    )


@pytest.mark.parametrize(("below", "both"), [(0.5, True), (2.0, False)])
def test_a_slope_node_beside_a_top_station_walks_both_ways_within_the_noise_and_down_to_it_beyond(
    *, rules: Rules, below: float, both: bool
) -> None:
    """Owner rule: a walk leads both ways, except that no direction climbs more than the height noise.

    A slope's middle node half the noise below a lift top is walked both ways; one twice the noise below only downhill.
    """
    eps = rules.hubs.level_eps_m
    beside = 0.5 * (rules.hubs.merge_m + rules.hubs.link_m)  # off the run, within the link distance
    m, ids = net(
        nodes={
            "bot": (0.0, -1500.0, 1000.0),
            "top": (0.0, 0.0, 1500.0),
            "a": (beside, 400.0, 1550.0),
            "n": (beside, 0.0, 1500.0 - below * eps),
            "b": (beside, -400.0, 1400.0),
        },
        slopes=[("a", "n"), ("n", "b")],
        lifts=[("bot", "top", LiftType.CHAIRLIFT)],
    )
    got = walks(g=build_graph(model=m, window=FLAT, rules=rules))
    assert (ids["top"], ids["n"]) in got
    assert ((ids["n"], ids["top"]) in got) == both


def test_a_station_no_way_reaches_but_a_climb_from_another_lifts_station_gets_that_walk_and_a_slope_node_never(
    rules: Rules,
) -> None:
    """Regression (owner, Sölden): the town reached the glacier only by the walk up between two valley stations.

    Owner rule: after the walk rule, a second pass for the import of real resorts builds a climbing walk out of a
    station riders leave a real lift at into another real lift's station riders board within the link distance where
    no other way leads there; a slope node never gets one, and a lift drawn beside a real station never takes part.
    """
    eps = rules.hubs.level_eps_m
    near = 0.5 * rules.hubs.link_m
    m, ids = net(
        nodes={
            "a0": (0.0, -1500.0, 1000.0),
            "a1": (0.0, 0.0, 1500.0),
            "b0": (near, 0.0, 1500.0 + 2.0 * eps),
            "b1": (near, 1500.0, 2000.0),
            "n": (-near, 0.0, 1500.0 + 2.0 * eps),
        },
        slopes=[("b1", "a0"), ("n", "a0")],
        lifts=[("a0", "a1", LiftType.CHAIRLIFT), ("b0", "b1", LiftType.CHAIRLIFT)],
    )
    real = as_real(model=m)
    graph = build_graph(model=real, window=FLAT, rules=rules)
    got = walks(g=graph)
    assert (ids["a1"], ids["b0"]) in got
    assert (ids["a1"], ids["n"]) not in got
    assert_walk_rule(graph=graph, model=real, rules=rules, window=FLAT)
    # The same lift placed by hand beside the real station climbs to it beyond the noise and gets no transfer.
    placed = {k: x for k, x in real.lifts.items() if x.bottom != ids["b0"]}
    drawn = next(k for k, x in m.lifts.items() if x.bottom == ids["b0"])
    mixed = replace(real, lifts=frozen_map(d={**placed, drawn: m.lifts[drawn]}))
    graph = build_graph(model=mixed, window=FLAT, rules=rules)
    assert (ids["a1"], ids["b0"]) not in walks(g=graph)
    assert WalkKind.TRANSFER not in graph.hub_kinds
    assert_walk_rule(graph=graph, model=mixed, rules=rules, window=FLAT)


def _all_real(*, model: Model) -> Model:
    """The design with every lift and slope imported: each real object's source is its own line."""
    slopes = {k: replace(x, sources=(Source(id=f"real-{k}", line=x.coords[:, :2]),)) for k, x in model.slopes.items()}
    return replace(as_real(model=model), slopes=frozen_map(d=slopes))


@pytest.mark.parametrize(
    ("way_on", "target"),
    [
        # the target is a valley station riders board, its lift leading back over a run
        ((("b1", "a0"),), (("b0", "b1"),)),
        # the target is a top station riders leave but where a real run starts
        ((("b0", "a0"),), (("b1", "b0"),)),
    ],
)
def test_a_climbing_transfer_leaves_a_real_runs_end_into_a_station_riders_board_or_a_real_run_starts(
    *, rules: Rules, way_on: tuple[tuple[str, str], ...], target: tuple[tuple[str, str], ...]
) -> None:
    """Regression (owner, Monterosa's Mont Cavallo Run, Artesina, Parsenn): a real run ended just below a station.

    Owner rule: the second walk pass also leaves the end of a real run, and also enters a real station where a real run
    starts; the same run drawn by hand ends at a slope node like any other and gets no transfer.
    """
    eps = rules.hubs.level_eps_m
    near = 0.5 * rules.hubs.link_m
    m, ids = net(
        nodes={
            "a0": (0.0, -1500.0, 1000.0),
            "a1": (0.0, 0.0, 1500.0),
            "e": (0.0, 600.0, 1400.0),
            "b0": (near, 600.0, 1400.0 + 2.0 * eps),
            "b1": (near, 2100.0, 900.0),
        },
        slopes=[("a1", "e"), *way_on],
        lifts=[("a0", "a1", LiftType.CHAIRLIFT), *((a, c, LiftType.CHAIRLIFT) for a, c in target)],
    )
    real = _all_real(model=m)
    graph = build_graph(model=real, window=FLAT, rules=rules)
    assert (ids["e"], ids["b0"]) in walks(g=graph)
    assert_walk_rule(graph=graph, model=real, rules=rules, window=FLAT)
    drawn = replace(real, slopes=m.slopes)
    assert (ids["e"], ids["b0"]) not in walks(g=build_graph(model=drawn, window=FLAT, rules=rules))


def _vee_height(x: F64, y: F64) -> F64:
    """A valley along the north axis, its flanks rising evenly east and west."""
    return np.asarray(1000.0 + RAMP_RISE * np.abs(x) + 0.0 * y)


def _real_lift(*, source_id: str, xy: F64) -> RealLift:
    """A mapped operating chairlift along the local line, publishing nothing."""
    return RealLift(
        source_id=source_id,
        name=source_id,
        af_type="chair_lift",
        lift_type=LiftType.CHAIRLIFT,
        status="operating",
        capacity=0.0,
        duration=0.0,
        occupancy=0.0,
        length=0.0,
        parts=(FRAME.lonlat_of(xy=xy),),
    )


def _real_run(*, source_id: str, name: str, diff: str, xy: F64) -> RealRun:
    """A mapped operating downhill run along the local line."""
    return RealRun(
        source_id=source_id,
        name=name,
        diff=diff,
        use="downhill",
        groom="",
        status="operating",
        lonlat=FRAME.lonlat_of(xy=xy),
    )


def _test_area(*, lifts: tuple[RealLift, ...], runs: tuple[RealRun, ...]) -> AreaData:
    return AreaData(
        id="t",
        name="t",
        bbox=(FRAME.lon0 - 0.01, FRAME.lat0 - 0.01, FRAME.lon0 + 0.01, FRAME.lat0 + 0.01),
        lifts=lifts,
        runs=runs,
        excluded=(),
        places=(),
        children=(),
        mapped=lifts,
        joining_runs=(),
        joining_lifts=(),
    )


def test_a_lift_line_dipping_into_a_valley_between_its_stations_is_two_lifts_up_from_the_valley(rules: Rules) -> None:
    """Regression (owner, Monterosa's Lago Ciarcerio - Belvedere and Zermatt's Matterhorn Glacier Ride II).

    Owner rule (data contracts): a lift line whose inner vertex lies below both its ends beyond the height noise and at
    which a real run of its resort ends within the merge distance is two lifts, each up from that valley station to
    one end, each with its own source id#k; a line that only dips across a valley stays one, as does one up a flank.
    """
    vee = terrain(height=_vee_height)
    area = _test_area(
        lifts=(
            _real_lift(source_id="v", xy=np.asarray([[-800.0, 0.0], [0.0, 0.0], [800.0, 0.0]])),
            _real_lift(source_id="dip", xy=np.asarray([[-800.0, -1500.0], [0.0, -1500.0], [800.0, -1500.0]])),
            _real_lift(source_id="f", xy=np.asarray([[-800.0, 900.0], [-600.0, 900.0], [-200.0, 900.0]])),
        ),
        runs=(_real_run(source_id="in", name="in", diff="easy", xy=np.asarray([[-300.0, 600.0], [0.0, 0.0]])),),
    )
    (split,) = with_inner_stations(areas=[area], loaded=[], window=vee, rules=rules)
    assert [x.source_id for x in split.lifts] == ["v#1", "v#2", "dip", "f"]
    m = import_areas(
        model=empty_model(alpinfans_version="t"),
        load=AreaLoad(areas=[split], loaded=[]),
        window=vee,
        rules=rules,
        progress=_Quiet(),
    )
    halves = [x for x in m.lifts.values() if x.source_id in {"v#1", "v#2"}]
    assert len(halves) == len({x.top for x in halves}) == 2
    assert {x.bottom for x in halves} == {min((x.bottom for x in halves), key=lambda n: m.nodes[n].z)}
    assert m.nodes[halves[0].bottom].z < min(m.nodes[x.top].z for x in halves) - rules.hubs.level_eps_m


def test_a_valley_station_is_the_lowest_vertex_a_run_ends_at_never_the_lines_lowest_one(rules: Rules) -> None:
    """Regression: a line whose lowest vertex no run reaches hid the valley station a run ends at above it.

    Owner rule (data contracts): a valley station is the lowest inner vertex below both ends beyond the height noise at
    which a real run of its resort ends within the merge distance, not the line's lowest vertex alone.
    """
    vee = terrain(height=_vee_height)
    y = -2500.0
    area = _test_area(
        lifts=(_real_lift(source_id="side", xy=np.asarray([[-800.0, y], [-150.0, y], [0.0, y], [800.0, y]])),),
        runs=(_real_run(source_id="in", name="in", diff="easy", xy=np.asarray([[-450.0, y + 300.0], [-150.0, y]])),),
    )
    (split,) = with_inner_stations(areas=[area], loaded=[], window=vee, rules=rules)
    assert [x.source_id for x in split.lifts] == ["side#1", "side#2"]


def _ridge_height(x: F64, y: F64) -> F64:
    """A crest along the north axis, its flanks falling evenly east and west."""
    return np.asarray(1500.0 - RAMP_RISE * np.abs(x) + 0.0 * y)


def test_a_lift_line_over_a_summit_a_run_starts_at_is_two_lifts_up_to_the_summit(rules: Rules) -> None:
    """Owner rule (data contracts), the mirror of the valley station: a summit station needs a run starting there.

    A lift line whose inner vertex lies above both its ends beyond the height noise and at which a real run of its
    resort starts within the merge distance is two lifts, each up from one end to that summit station; a line that only
    crosses a crest stays one lift.
    """
    ridge = terrain(height=_ridge_height)
    area = _test_area(
        lifts=(
            _real_lift(source_id="s", xy=np.asarray([[-800.0, 0.0], [0.0, 0.0], [800.0, 0.0]])),
            _real_lift(source_id="crest", xy=np.asarray([[-800.0, -1500.0], [0.0, -1500.0], [800.0, -1500.0]])),
        ),
        runs=(_real_run(source_id="out", name="out", diff="easy", xy=np.asarray([[0.0, 0.0], [-300.0, 600.0]])),),
    )
    (split,) = with_inner_stations(areas=[area], loaded=[], window=ridge, rules=rules)
    assert [x.source_id for x in split.lifts] == ["s#1", "s#2", "crest"]
    m = import_areas(
        model=empty_model(alpinfans_version="t"),
        load=AreaLoad(areas=[split], loaded=[]),
        window=ridge,
        rules=rules,
        progress=_Quiet(),
    )
    halves = [x for x in m.lifts.values() if x.source_id in {"s#1", "s#2"}]
    assert len({x.bottom for x in halves}) == len({x.top for x in halves}) + 1 == 2
    assert m.nodes[halves[0].top].z > max(m.nodes[x.bottom].z for x in halves) + rules.hubs.level_eps_m


def _surface_lift(*, source_id: str, xy: F64) -> RealLift:
    """A mapped operating T-bar along the local line."""
    return replace(_real_lift(source_id=source_id, xy=xy), af_type="t-bar", lift_type=LiftType.SURFACE_LIFT)


def _imported(*, area: AreaData, window: DemWindow, rules: Rules) -> Model:
    """The design an area imports onto, its lifts split at their inner stations first, as a load does."""
    (split,) = with_inner_stations(areas=[area], loaded=[], window=window, rules=rules)
    return import_areas(
        model=empty_model(alpinfans_version="t"),
        load=AreaLoad(areas=[split], loaded=[]),
        window=window,
        rules=rules,
        progress=_Quiet(),
    )


def _stations_x(*, m: Model) -> dict[str, list[float]]:
    """Every lift's two design stations' local x, sorted, by its source id."""
    return {
        x.source_id: sorted(FRAME.xy_of(lonlat=m.lonlats(ids=(x.bottom, x.top)))[:, 0].tolist())
        for x in m.lifts.values()
        if isinstance(x.source_id, str)
    }


LOPSIDED_EAST_RISE = 0.04  # the gentle flank's rise per metre, a tenth of a fifth of the steep one's


def _lopsided_height(x: F64, y: F64) -> F64:
    """A valley along the north axis, its west flank steep and its east flank gentle."""
    return np.asarray(1000.0 + np.where(x < 0.0, -RAMP_RISE, LOPSIDED_EAST_RISE) * x + 0.0 * y)


def test_a_ropeway_line_bent_at_a_run_tip_has_an_angle_station_there_judged_again_on_each_section(
    rules: Rules,
) -> None:
    """Owner rule (data contracts): a rope runs straight between its stations, so a bend is an angle station.

    A chairlift or gondola line whose vertex lies beyond the merge distance off the straight line between its ends,
    where a run starts or ends, is two lifts there, each section judged again; a bend no run starts or ends at stays
    one lift, and so does every aerial tram's and surface lift's, as only chairlifts and gondolas get mid stations.
    """
    bent = np.asarray([[0.0, 0.0], [600.0, 1000.0], [600.0, 2000.0], [0.0, 3000.0]])
    shift = np.asarray([1500.0, 0.0])
    area = _test_area(
        lifts=(
            _real_lift(source_id="g", xy=bent),
            _real_lift(source_id="bare", xy=bent - shift),
            _surface_lift(source_id="t", xy=bent + shift),
            replace(
                _real_lift(source_id="tram", xy=bent - 2.0 * shift), af_type="cable_car", lift_type=LiftType.AERIAL_TRAM
            ),
        ),
        runs=tuple(
            _real_run(
                source_id=f"r{k}{side}", name="r", diff="easy", xy=np.vstack((tip, tip + np.asarray([900.0, -900.0])))
            )
            for k, bend in enumerate(bent[1:3])
            for side, tip in (("g", bend), ("t", bend + shift), ("tram", bend - 2.0 * shift))
        ),
    )
    (split,) = with_inner_stations(areas=[area], loaded=[], window=RAMP, rules=rules)
    assert [x.source_id for x in split.lifts] == ["g#1", "g#2", "g#3", "bare", "t", "tram"]


def test_a_level_run_piece_runs_from_where_its_neighbours_arrive_to_where_they_leave(rules: Rules) -> None:
    """Regression (owner, Zinal/Grimentz's Forêt): a level piece kept its mapped way into a node every run ends at.

    Owner rule (real resorts stay whole): once every other piece runs its way, a piece whose ends lie level within the
    height noise runs from the end its oriented neighbours arrive at to the end they leave from.
    """
    runs = {
        "in1": [[-300.0, 600.0], [0.0, 0.0]],
        "in2": [[-100.0, 800.0], [0.0, 0.0]],
        "on": [[500.0, 600.0], [500.0, 0.0]],
        "out1": [[500.0, 0.0], [400.0, -600.0]],
        "out2": [[500.0, 0.0], [600.0, -600.0]],
        "level": [[500.0, 0.0], [0.0, 0.0]],
    }
    area = _test_area(
        lifts=(),
        runs=tuple(_real_run(source_id=k, name=k, diff="easy", xy=np.asarray(xy)) for k, xy in runs.items()),
    )
    m = _imported(area=area, window=RAMP, rules=rules)
    (level,) = [x for x in m.slopes.values() if x.source_id == "level"]
    assert FRAME.xy_of(lonlat=m.nodes[level.nodes[0]].lonlat[None, :])[0] == pytest.approx([0.0, 0.0], abs=0.5)


def test_a_level_run_piece_at_a_lift_top_leaves_it_as_the_lifts_riders_do(rules: Rules) -> None:
    """Regression: a level piece mapped into a lift's top kept that way, as only runs counted as its neighbours.

    Owner rule (real resorts stay whole): a lift is a neighbour like a run, its riders arriving at its top, so a level
    piece whose other end no other piece reaches runs away from the top.
    """
    area = _test_area(
        lifts=(_real_lift(source_id="up", xy=np.asarray([[500.0, -600.0], [500.0, 0.0]])),),
        runs=(_real_run(source_id="level", name="level", diff="easy", xy=np.asarray([[0.0, 0.0], [500.0, 0.0]])),),
    )
    m = _imported(area=area, window=RAMP, rules=rules)
    (level,) = [x for x in m.slopes.values() if x.source_id == "level"]
    (lift,) = m.lifts.values()
    assert level.nodes[0] == lift.top


def test_a_lift_splits_only_where_each_section_holds_a_fifth_of_the_length_and_of_the_other_ones_rise(
    rules: Rules,
) -> None:
    """Owner rule (data contracts): both sections of a split hold the section share of the length and of the rise.

    A split needs each section to hold the section share of the line's length and to rise at least that share of what
    the other rises (the Sonnenbahn Ladis-Fiss), else the line stays one lift (the Matterhorn Express 1).
    """
    lop = terrain(height=_lopsided_height)
    lines = {"both": (-600.0, 2000.0, -3000.0), "short": (-100.0, 900.0, 0.0), "flat": (-500.0, 500.0, 3000.0)}
    area = _test_area(
        lifts=tuple(
            _real_lift(source_id=k, xy=np.asarray([[w, y], [0.0, y], [e, y]])) for k, (w, e, y) in lines.items()
        ),
        runs=tuple(
            _real_run(source_id=f"in-{k}", name=k, diff="easy", xy=np.asarray([[0.0, y + 300.0], [0.0, y]]))
            for k, (_, _, y) in lines.items()
        ),
    )
    (split,) = with_inner_stations(areas=[area], loaded=[], window=lop, rules=rules)
    assert [x.source_id for x in split.lifts] == ["both#1", "both#2", "short", "flat"]


def test_a_surface_lifts_inner_station_within_a_fifth_of_one_end_ends_it_there(rules: Rules) -> None:
    """Regression (owner, Portes du Soleil's Djeu des Têtes): its line ran on past the summit its runs start at.

    Owner rule (data contracts): a surface lift whose inner station lies within the section share of its line's length
    from one end ends at that station, its shorter side dropped by the cut that moves a station along its line; it is
    not split, and its source keeps the mapped stations.
    """
    ridge = terrain(height=_ridge_height)
    area = _test_area(
        lifts=(_surface_lift(source_id="t", xy=np.asarray([[-900.0, 0.0], [0.0, 0.0], [100.0, 0.0]])),),
        runs=(_real_run(source_id="out", name="o", diff="easy", xy=np.asarray([[0.0, 0.0], [-300.0, 600.0]])),),
    )
    m = _imported(area=area, window=ridge, rules=rules)
    assert _stations_x(m=m) == {"t": pytest.approx([-900.0, 0.0], abs=0.5)}
    (lift,) = m.lifts.values()
    assert sorted(FRAME.xy_of(lonlat=lift.sources[0].line)[:, 0].tolist()) == pytest.approx([-900.0, 100.0])


def test_a_surface_lifts_station_moves_to_the_first_point_a_slope_passes_or_stays(rules: Rules) -> None:
    """Regression (owner, Sölden's Karleskogl): its top stood a little beyond where its slope comes into reach.

    Owner rule (data contracts): a real surface lift's station that no slope passes within the merge distance of moves
    along its own line to the first point a slope passes within it; a station a slope passes stays, and so does one
    whose move would take more than the section share of its lift's length (the Seiterjöchl's bottom).
    """
    merge_m = rules.hubs.merge_m
    reach = float(np.sqrt(merge_m**2 - 20.0**2))  # how far along the line a run start 20 m beside it is in reach
    area = _test_area(
        lifts=(
            _surface_lift(source_id="moves", xy=np.asarray([[0.0, 0.0], [1000.0, 0.0]])),
            _surface_lift(source_id="far", xy=np.asarray([[0.0, 4000.0], [1000.0, 4000.0]])),
        ),
        runs=(
            _real_run(source_id="touch", name="a", diff="easy", xy=np.asarray([[0.0, 0.0], [0.0, -300.0]])),
            _real_run(source_id="beside", name="b", diff="easy", xy=np.asarray([[900.0, 20.0], [900.0, 400.0]])),
            _real_run(source_id="middle", name="e", diff="easy", xy=np.asarray([[700.0, 4020.0], [700.0, 4400.0]])),
            _real_run(source_id="touch3", name="f", diff="easy", xy=np.asarray([[1000.0, 4000.0], [1000.0, 3700.0]])),
        ),
    )
    got = _stations_x(m=_imported(area=area, window=FLAT, rules=rules))
    assert got == {
        "moves": pytest.approx([0.0, 900.0 + reach], abs=0.5),
        "far": pytest.approx([0.0, 1000.0], abs=0.5),
    }


def test_a_freeride_route_joins_only_where_it_makes_at_least_its_own_length_of_the_resort_whole(rules: Rules) -> None:
    """Regression (owner, Crans-Montana's Les Bosses): the route from a chairlift whose runs below were dead ends.

    Owner rule (import): a freeride route joins, as black whatever use it is mapped for, where, judged alone against the
    resort without any of them, it takes slopes and lifts at least as long as itself out of Disconnected and Dead ends;
    one that makes nothing whole stays out.
    """
    area = _test_area(
        lifts=(_real_lift(source_id="lift", xy=np.asarray([[0.0, 0.0], [0.0, 1500.0]])),),
        runs=(
            _real_run(source_id="main", name="m", diff="easy", xy=np.asarray([[0.0, 1500.0], [0.0, 0.0]])),
            _real_run(source_id="dead", name="d", diff="easy", xy=np.asarray([[0.0, 1500.0], [1500.0, 600.0]])),
            replace(
                _real_run(source_id="back", name="b", diff="freeride", xy=np.asarray([[1500.0, 600.0], [0.0, 0.0]])),
                use="backcountry",
            ),
            _real_run(source_id="away", name="a", diff="freeride", xy=np.asarray([[0.0, 1500.0], [-1500.0, 500.0]])),
        ),
    )
    (joined,) = with_joining(areas=[area], loaded=[], on=(RAMP, rules), progress=_Quiet())
    assert [x.source_id for x in joined.joining_runs] == ["back"]
    m = _imported(area=joined, window=RAMP, rules=rules)
    assert {s.source_id: s.difficulty for s in m.slopes.values()}["back"] == RunClass.BLACK


def test_a_freeride_route_is_judged_against_the_areas_that_list_it_and_nothing_else(rules: Rules) -> None:
    """Regression: a route two areas share judged every route of both on both, so one the second lists alone joined.

    Owner rule (import): a candidate is judged on its own against the areas that list it, so every load and reload
    decides the same; the second area's own route makes nothing of it whole and stays out, loaded after or with it.
    """
    away = _real_run(source_id="away", name="a", diff="freeride", xy=np.asarray([[0.0, 1500.0], [-1500.0, 500.0]]))
    resort = _test_area(
        lifts=(_real_lift(source_id="lift", xy=np.asarray([[0.0, 0.0], [0.0, 1500.0]])),),
        runs=(
            _real_run(source_id="main", name="m", diff="easy", xy=np.asarray([[0.0, 1500.0], [0.0, 0.0]])),
            _real_run(source_id="dead", name="d", diff="easy", xy=np.asarray([[0.0, 1500.0], [1500.0, 600.0]])),
            away,
        ),
    )
    back = _real_run(source_id="back", name="b", diff="freeride", xy=np.asarray([[1500.0, 600.0], [0.0, 0.0]]))
    routes = replace(_test_area(lifts=(), runs=(back, away)), id="u", name="u")
    for loaded, areas in (([], [resort, routes]), ([resort], [routes])):
        joined = with_joining(areas=areas, loaded=loaded, on=(RAMP, rules), progress=_Quiet())
        assert [(a.id, x.source_id) for a in joined for x in a.joining_runs] == []


def test_a_real_station_no_run_reaches_gets_a_node_on_the_nearest_run_and_a_walk_both_ways(rules: Rules) -> None:
    """Regression (owner, Folgarida-Marilleva): the Pinzolo gondola's top stood beside 5 Laghi, joined to no run.

    Owner rule (real resorts stay whole): a real station at which no run ends gets a node on the nearest real run of its
    resort within the link distance, at its closest approach, the run's line unchanged; a walk joins them both ways
    and the pass-node cleanup keeps that node.
    """
    off = 0.5 * (rules.hubs.merge_m + rules.hubs.link_m)
    run_xy = np.asarray([[-600.0, 0.0], [600.0, 0.0]])
    area = _test_area(
        lifts=(_real_lift(source_id="g", xy=np.asarray([[0.0, off + 1500.0], [0.0, off]])),),
        runs=(_real_run(source_id="r", name="r", diff="easy", xy=run_xy),),
    )
    m = import_areas(
        model=empty_model(alpinfans_version="t"),
        load=AreaLoad(areas=[area], loaded=[]),
        window=FLAT,
        rules=rules,
        progress=_Quiet(),
    )
    (slope,) = m.slopes.values()
    (lift,) = m.lifts.values()
    assert len(slope.nodes) == 3
    node = slope.nodes[1]
    assert FRAME.xy_of(lonlat=slope.coords[:, :2])[:, 1] == pytest.approx(0.0, abs=1e-6)  # the line is unchanged
    assert FRAME.xy_of(lonlat=m.nodes[node].lonlat[None, :])[0] == pytest.approx([0.0, 0.0], abs=0.5)
    got = walks(g=build_graph(model=m, window=FLAT, rules=rules))
    assert {(lift.top, node), (node, lift.top)} <= got
    assert node not in pass_nodes(model=m, among=frozenset(m.nodes), link_m=rules.hubs.link_m)


def test_an_unclassified_piece_continuing_a_graded_piste_of_its_name_is_imported_with_the_terrains_class(
    rules: Rules,
) -> None:
    """Regression (owner, Livigno's upper Stambecco): the unclassified top of a red piste was left out.

    Owner rule (import): never an unclassified route, except an unclassified piece that continues an imported graded
    piste of the same name, sharing its end within the merge distance, which takes its class from the terrain.
    """
    graded = _real_run(source_id="red", name="S", diff="intermediate", xy=np.asarray([[0.0, 600.0], [0.0, 0.0]]))
    on = _real_run(source_id="on", name="S", diff="other", xy=np.asarray([[0.0, 1200.0], [0.0, 600.0]]))
    apart = _real_run(source_id="apart", name="S", diff="other", xy=np.asarray([[900.0, 1200.0], [900.0, 700.0]]))
    other = _real_run(source_id="other", name="T", diff="other", xy=np.asarray([[-900.0, 1200.0], [0.0, 0.0]]))
    area = _test_area(lifts=(), runs=(graded, on, apart, other))
    assert [x.source_id for x in importable(area=area, merge_m=rules.hubs.merge_m).runs] == ["red", "on"]
    m = import_areas(
        model=empty_model(alpinfans_version="t"),
        load=AreaLoad(areas=[area], loaded=[]),
        window=RAMP,
        rules=rules,
        progress=_Quiet(),
    )
    assert {s.source_id: s.difficulty for s in m.slopes.values()} == {"red": RunClass.RED, "on": None}


def test_no_walk_runs_beside_a_slope_that_already_leads_there(rules: Rules) -> None:
    """Regression (owner, Ischgl): dashed walks ran parallel to slopes joining the same two nodes.

    A gentle walk from a top down to a node and from a node down into a bottom exists only where no slope leads.
    """
    far = 0.5 * (rules.hubs.link_m + rules.hubs.walk_m)
    gentle = 0.25 * rules.runs[RunClass.BLUE].target * far / PERCENT
    nodes = {
        "low": (0.0, -1500.0, 1000.0),
        "top": (0.0, 0.0, 1500.0),
        "mid": (far, 0.0, 1500.0 - gentle),
        "bot": (2.0 * far, 0.0, 1500.0 - 2.0 * gentle),
        "high": (2.0 * far, 1500.0, 2000.0),
        "south": (far, -1000.0, 1000.0),
    }
    lifts = [("low", "top", LiftType.CHAIRLIFT), ("bot", "high", LiftType.CHAIRLIFT)]
    alone, ids = net(nodes=nodes, slopes=[("mid", "south")], lifts=lifts)
    pair = {(ids["top"], ids["mid"]), (ids["mid"], ids["bot"])}
    assert pair <= walks(g=build_graph(model=alone, window=FLAT, rules=rules))
    sloped, ids = net(nodes=nodes, slopes=[("mid", "south"), ("top", "mid"), ("mid", "bot")], lifts=lifts)
    pair = {(ids["top"], ids["mid"]), (ids["mid"], ids["bot"])}
    assert not pair & walks(g=build_graph(model=sloped, window=FLAT, rules=rules))


def test_dragging_a_slope_node_beside_a_station_moves_none_of_the_station_slopes(rules: Rules) -> None:
    """Regression (owner): a node dragged beside a lift station took the station's slopes along, walked to it.

    A drag moves only the slopes through the dragged node; a walk between the node and the station joins nothing.
    """

    def ramp(x: F64, y: F64) -> F64:
        return np.asarray(1000.0 - 0.25 * y + 0.0 * x)

    window = terrain(height=ramp)
    m, ids = net(
        nodes={
            "above": (0.0, -800.0, 1200.0),
            "station": (0.0, 0.0, 1000.0),
            "top": (800.0, 0.0, 1400.0),
            "p": (70.0, -800.0, 1200.0),
            "n": (70.0, 0.0, 1000.0),
            "q": (70.0, 800.0, 800.0),
        },
        slopes=[("above", "station"), ("p", "n"), ("n", "q")],
        lifts=[("station", "top", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=window, rules=rules)
    assert (ids["n"], ids["station"]) in walks(g=g)  # the dragged node walks to the station
    held = {k: x.nodes for k, x in m.slopes.items() if ids["station"] in x.nodes}
    ctx = edits.EditContext(window=window, rules=rules, cache=new_cache())
    to = FRAME.lonlat_of(xy=np.asarray([[75.0, 0.0]]))[0]
    res = edits.move_node(model=m, node_id=ids["n"], to=to, ctx=ctx)
    assert res.kind == Outcome.DONE
    assert {k: res.value.model.slopes[k].nodes for k in held} == held


# The Fimbatal lasso of the guide's Extend, south of Ischgl, cut at the loaded terrain's southern edge.
FIMBATAL = (
    (10.268, 46.963),
    (10.3, 46.963),
    (10.3, 46.945),
    (10.296, 46.922),
    (10.288, 46.905),
    (10.29, 46.89),
    (10.276, 46.879),
    (10.258, 46.873),
    (10.235, 46.873),
    (10.233, 46.88),
    (10.231, 46.9),
    (10.238, 46.92),
    (10.243, 46.94),
    (10.25, 46.956),
)
# Two lines closer than this lie on each other, m: a metre is far below every piste width.
ON_EACH_OTHER_M = 1.0


def _lying_on(*, a: F64, b: F64, step: float) -> float:
    """How far line a lies on line b, both (n, 2) in one frame, m, sampled every step along a."""
    pts = resample(xy=a, step=step)
    d, _ = points_to_polyline(points_xy=pts, line_xy=b)
    return float(np.count_nonzero(d <= ON_EACH_OTHER_M)) * step


@pytest.mark.slow
def test_no_two_slopes_lie_on_each_other_after_the_fimbatal_extend_is_accepted(rules_text: str) -> None:
    """Regression (owner review of Ischgl): at the bottom of the Paulcketurm Lift many slope segments lay stacked.

    Every commit stretched free slope ends up to the longest walk onto the slopes beside them; a slope now joins
    another only by a shared node, so no two slopes lie on each other farther than ends that meet within the merge
    distance of their shared node.
    """
    s = _resort(area_id=ISCHGL, rules_text=rules_text)
    out = call(session=s, method="extend", args={"lasso": [list(v) for v in FIMBATAL]}, buf=None)
    ids = [p["id"].text for p in out["state"]["proposals"]]
    assert ids
    call(session=s, method="accept", args={"proposal_ids": ids}, buf=None)
    frame = frame_for(lonlat=np.asarray(FIMBATAL, dtype=np.float64))
    lines = {k: frame.xy_of(lonlat=x.coords[:, :2]) for k, x in s.model.slopes.items()}
    new = [k for k, x in s.model.slopes.items() if not x.sources]
    assert new
    step = 0.5 * ON_EACH_OTHER_M
    for k in new:
        for other in (o for o in lines if o != k):
            assert _lying_on(a=lines[k], b=lines[other], step=step) <= s.rules.hubs.merge_m, (k, other)


# One lift of each village of Ski Arlberg: St. Anton, Zürs, Lech and Warth.
ARLBERG_VILLAGE_LIFTS = ("Galzigbahn", "Seekopfbahn", "Schlegelkopfbahn I", "Steffisalp-Express")


@pytest.mark.slow
def test_ski_arlberg_is_one_core_with_walks_at_its_stations_only(rules_text: str) -> None:
    """Regression: without walks between runs, Lech and Warth fell apart from St. Anton and Zürs into a core apart.

    Real run ends a few centimetres to metres from another run's node were left apart by a push rise within the height
    noise and joined only by walks of no length; such an end now shares the node, so the four villages stay one core.
    """
    arlberg = max((r for r in index() if r.name == "Ski Arlberg"), key=lambda r: r.km)
    s = _resort(area_id=arlberg.id, rules_text=rules_text)
    d = s.der()
    assert_walk_rule(graph=d.graph, model=s.model, rules=s.rules, window=s.win())
    at = [d.graph.index(node_id=_station(s=s, lift=x, end="bottom")) for x in ARLBERG_VILLAGE_LIFTS]
    labels = {int(d.core.labels[k]) for k in at}
    assert len(labels) == 1
    assert labels <= d.core.core_labels


@cast(
    "Callable[[Callable[[list[float], float, int, int], None]], Callable[[], None]]",
    given(
        heights=cast("SearchStrategy[list[float]]", st.lists(st.floats(1000.0, 1030.0), min_size=6, max_size=6)),
        spacing=st.floats(3.0, 130.0),
        bottom_at=st.integers(0, 5),
        top_at=st.integers(0, 5),
    ),
)
@settings(max_examples=40, deadline=None)
def test_every_walk_of_a_random_design_keeps_the_walk_rule(
    heights: list[float], spacing: float, bottom_at: int, top_at: int
) -> None:
    """Property: among run tops, one a real lift's bottom and one a real lift's top, every walk keeps the walk rule."""
    rules = load_rules(text=(ROOT / "rules.json").read_text(encoding="utf-8"))
    places = {f"k{i}": (spacing * (i % 3), spacing * (i // 3), h) for i, h in enumerate(heights)}
    bottoms = {f"{k}_end": (x, y - 1000.0, 900.0) for k, (x, y, _) in places.items()}
    far = {
        "up": (spacing * (bottom_at % 3) + 900.0, spacing * (bottom_at // 3), 1400.0),
        "down": (spacing * (top_at % 3) - 900.0, spacing * (top_at // 3), 600.0),
    }
    m, _ = net(
        nodes={**places, **bottoms, **far},
        slopes=[(k, f"{k}_end") for k in places],
        lifts=[(f"k{bottom_at}", "up", LiftType.CHAIRLIFT), ("down", f"k{top_at}", LiftType.CHAIRLIFT)],
    )
    real = as_real(model=m)
    graph = build_graph(model=real, window=FLAT, rules=rules)
    assert_walk_rule(graph=graph, model=real, rules=rules, window=FLAT)


def test_a_walk_weighs_twice_its_length_downhill_and_five_times_uphill_against_skiing(rules: Rules) -> None:
    """Owner rule: the route planner weighs a metre walked downhill as two skied, and one walked uphill as five.

    From a lift top to a slope node 150 m away and 10 m lower, the straight walk weighs 300 m; the 60 m walk to a level
    slope start and the 162 m slope from there weigh 282 m, so the route skis, where unweighted it would walk 150 m.
    """
    assert walk_cost(length=np.asarray([100.0, 100.0, 100.0]), drop=np.asarray([5.0, 0.0, -5.0])).tolist() == [
        2.0 * 100.0,
        2.0 * 100.0,
        5.0 * 100.0,
    ]
    m, ids = net(
        nodes={
            "bot": (0.0, -1500.0, 500.0),
            "top": (0.0, 0.0, 1000.0),
            "s": (60.0, 0.0, 1000.0),
            "e": (0.0, -150.0, 990.0),
        },
        slopes=[("s", "e")],
        lifts=[("bot", "top", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    assert {(ids["top"], ids["e"]), (ids["top"], ids["s"])} <= walks(g=g)
    res = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.BLUE), start=ids["top"], end=ids["e"])
    assert res.kind == Outcome.DONE
    route = res.value[RunClass.BLUE][Criterion.SHORTEST_SLOPE]
    assert route is not None
    assert [g.edge_kind[e] for e in route.edges] == [EdgeKind.WALK, EdgeKind.SLOPE]
