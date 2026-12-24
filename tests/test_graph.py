# Copyright (c) 2026 Michael Medek
"""The network on small synthetic designs and on real resorts: junctions, walks, components and routes."""

import itertools
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never, cast

import numpy as np
import pytest
from backtest import session_for
from conftest import ROOT, booted_session, call, load_area, load_window, meta_of, spare_resort_ids
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from sets import area_json, index

from skicore.api import Session
from skicore.areas import AreaData, RealRun
from skicore.constants import (
    DEM_CELL_ARCSEC,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    METRES_PER_DEG,
    PERCENT,
    WIDTH_BAND,
    WINDOW_MARGIN_DEG,
)
from skicore.cores import core_groups, line_gaps
from skicore.geo import F64, LocalFrame
from skicore.graph import EdgeKind, SkiGraph, build_graph, core, scc_labels, skiable_labels
from skicore.jsonvalue import Json, json_arr, json_nums, json_obj, json_rows
from skicore.kinds import LiftType, Outcome, RefusalReason, RunClass, Stage
from skicore.landing import insert_node
from skicore.loading import AreaLoad, end_clusters, import_areas, landed_on_lines
from skicore.model import Builder, Lift, Model, Slope, empty_model
from skicore.route_plan import Criterion, NoRoute, plan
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


def net(
    *,
    nodes: dict[str, tuple[float, float, float]],
    slopes: list[tuple[str, str]],
    lifts: list[tuple[str, str, LiftType]],
) -> tuple[Model, dict[str, str]]:
    """Nodes at local (x, y, z) metres; straight slopes and lifts between them."""
    b = Builder.of(model=empty_model(alpinfans_version="t"))
    ids = {}
    for name, (x, y, z) in nodes.items():
        ll = FRAME.lonlat_of(xy=np.asarray([[x, y]]))[0]
        ids[name] = b.new_node(lon=float(ll[0]), lat=float(ll[1]), z=z)
    for a, c in slopes:
        pa, pc = np.asarray(nodes[a]), np.asarray(nodes[c])
        pts = pa + (pc - pa) * np.linspace(0, 1, 11)[:, None]
        ll = FRAME.lonlat_of(xy=pts[:, :2])
        ll[0], ll[-1] = b.nodes[ids[a]].lonlat, b.nodes[ids[c]].lonlat
        sid = b.new_slope_id()
        b.slopes[sid] = Slope(
            id=sid,
            name=None,
            placeholder=False,
            source=None,
            nodes=(ids[a], ids[c]),
            breaks=(0, 10),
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
            source=None,
            lift_type=kind,
            bottom=ids[a],
            top=ids[c],
            capacity=None,
            occupancy=None,
        )
    return b.done(), ids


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
    *, places: dict[str, tuple[float, float, float]], ground: "Callable[[float, float], float]"
) -> tuple[Model, dict[str, str]]:
    """Each place is the top of its own run 1 km south: no lift station, so no walk between them is a transfer."""
    bottoms = {f"{k}_end": (x, y - 1000.0, ground(x, y - 1000.0)) for k, (x, y, _) in places.items()}
    return net(nodes={**places, **bottoms}, slopes=[(k, f"{k}_end") for k in places], lifts=[])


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


@pytest.mark.parametrize("kind", [LiftType.GONDOLA, LiftType.AERIAL_TRAM, LiftType.FUNICULAR])
def test_a_bidirectional_lift_is_never_one_way(rules: Rules, kind: LiftType) -> None:
    m, ids = net(nodes=LOOP, slopes=[], lifts=[("bot", "top", kind)])
    g = build_graph(model=m, window=FLAT, rules=rules)
    labels = scc_labels(graph=g)
    assert labels[g.index(node_id=ids["bot"])] == labels[g.index(node_id=ids["top"])]
    assert EdgeKind.LIFT_DOWN in g.edge_kind


def test_a_gondola_ridden_down_joins_strongly_but_not_for_a_skier(rules: Rules) -> None:
    m, ids = net(nodes=LOOP, slopes=[], lifts=[("bot", "top", LiftType.GONDOLA)])
    g = build_graph(model=m, window=FLAT, rules=rules)
    bot, top = g.index(node_id=ids["bot"]), g.index(node_id=ids["top"])
    assert scc_labels(graph=g)[bot] == scc_labels(graph=g)[top]
    assert skiable_labels(graph=g)[bot] != skiable_labels(graph=g)[top]
    m, ids = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[("bot", "top", LiftType.GONDOLA)])
    g = build_graph(model=m, window=FLAT, rules=rules)
    assert skiable_labels(graph=g)[g.index(node_id=ids["bot"])] == skiable_labels(graph=g)[g.index(node_id=ids["top"])]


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
    groups = core_groups(model=m, graph=g, core=core(graph=g, model=m), lift_length=dict.fromkeys(m.lifts, 1000.0))
    assert [x.id for x in groups] == ["core-l2"]
    assert "l10" in groups[0].lifts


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


def test_a_walk_onto_a_run_interior_skis_on_only_downhill(rules: Rules) -> None:
    """A run end within the link distance of a run's interior walks onto it and skis down from there, never up."""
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
    assert g.n_nodes == g.n_model + 1  # one place on the run's interior
    seen = reach(g=g, start=ids["d"])
    assert seen[g.index(node_id=ids["b"])]
    assert not seen[g.index(node_id=ids["a"])]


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


def test_a_long_walk_joins_a_station_to_a_run_end_never_to_a_node_of_a_run_passing_by(rules: Rules) -> None:
    """Regression (the Fuorcla da Val Gronda bottom): a node in the middle of a passing run walked 175 m to a station.

    Owner rule: beyond the link distance a walk joins stations and the ends and starts of runs only.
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
    assert not any(split.new_id in w for w in got)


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
        source=x.source,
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
        source=x.source,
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
    m, ids = ends(places={"w": (-half, 0.0, 1000.0), "e": (half, 0.0, 1000.0)}, ground=flat_at)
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

    m, ids = ends(places={"w": (*w, end), "e": (*e, end)}, ground=level)
    pair = {(ids["w"], ids["e"]), (ids["e"], ids["w"])}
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
    m, ids = ends(places={"w": (*w, 1000.0), "e": (*e, 1000.0)}, ground=flat_at)
    assert not {(ids["w"], ids["e"]), (ids["e"], ids["w"])} & walks(g=build_graph(model=m, window=window, rules=rules))


def test_unknown_terrain_on_the_way_gives_no_walk(rules: Rules) -> None:
    """Two level ends within the link distance with a strip of unknown terrain between them get no walk either way.

    The strip is wider than one post spacing of the terrain grid, so it always holds a column of posts without a
    height and the line between the ends crosses truly unknown terrain, whatever the learned link distance.
    """
    half = 0.45 * rules.hubs.link_m

    def hole(x: F64, y: F64) -> F64:
        return np.asarray(np.where(np.abs(x) < 0.5 * half, np.nan, 1000.0) + 0.0 * y)

    m, ids = ends(places={"w": (-half, 0.0, 1000.0), "e": (half, 0.0, 1000.0)}, ground=flat_at)
    got = walks(g=build_graph(model=m, window=terrain(height=hole), rules=rules))
    assert not got & {(ids["w"], ids["e"]), (ids["e"], ids["w"])}


def test_a_steep_step_between_two_close_ends_is_no_cliff_within_the_noise(rules: Rules) -> None:
    """Regression: a run starting a few metres beside and below another run's end was cut off as a cliff.

    The height difference over 5 m is steeper than black's cap, but within the height noise of the terrain.
    """
    d, eps, cap = 5.0, rules.hubs.level_eps_m, rules.runs[RunClass.ADVANCED].cap100
    step = 0.9 * eps
    assert PERCENT * step > cap * d
    m, ids = ends(places={"a": (0.0, 0.0, 1000.0 + step), "b": (d, 0.0, 1000.0)}, ground=flat_at)
    assert (ids["a"], ids["b"]) in walks(g=build_graph(model=m, window=FLAT, rules=rules))
    cliff = eps + 2.0 * cap * d / PERCENT
    m, ids = ends(places={"a": (0.0, 0.0, 1000.0 + cliff), "b": (d, 0.0, 1000.0)}, ground=flat_at)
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


def test_two_stations_of_a_station_complex_transfer_both_ways_up_to_the_transfer_height(rules: Rules) -> None:
    """Regression (the Soelden glacier): two valley stations 105 m apart and 13 m apart in height were one-way."""
    for rise, both in ((0.9 * rules.hubs.transfer_dz_m, True), (2.0 * rules.hubs.transfer_dz_m, False)):
        m, ids = stations(places={"a": (0.0, 0.0, 1000.0), "b": (105.0, 0.0, 1000.0 + rise)})

        g = build_graph(model=m, window=terrain(height=_ramp(rise=rise)), rules=rules)
        got = walks(g=g)
        assert (ids["b"], ids["a"]) in got
        assert ((ids["a"], ids["b"]) in got) == both
        assert WalkKind.TRANSFER in g.hub_kinds


def test_a_gentle_village_walk_beyond_the_link_distance_joins_and_a_steep_one_does_not(rules: Rules) -> None:
    hubs, target = rules.hubs, rules.runs[RunClass.EASY].target
    far = 0.5 * (hubs.link_m + hubs.walk_m)
    gentle = min(0.5 * target * far / PERCENT, 0.9 * hubs.level_eps_m)
    m, ids = ends(places={"a": (0.0, 0.0, 1000.0), "b": (far, 0.0, 1000.0 - gentle)}, ground=flat_at)
    assert {(ids["a"], ids["b"]), (ids["b"], ids["a"])} <= walks(g=build_graph(model=m, window=FLAT, rules=rules))
    steep = 2.0 * target * far / PERCENT
    m, ids = ends(places={"a": (0.0, 0.0, 1000.0 + steep), "b": (far, 0.0, 1000.0)}, ground=flat_at)
    assert not {(ids["a"], ids["b"]), (ids["b"], ids["a"])} & walks(g=build_graph(model=m, window=FLAT, rules=rules))
    m, ids = ends(places={"a": (0.0, 0.0, 1000.0), "b": (1.01 * hubs.walk_m, 0.0, 1000.0)}, ground=flat_at)
    assert not {(ids["a"], ids["b"]), (ids["b"], ids["a"])} & walks(g=build_graph(model=m, window=FLAT, rules=rules))


def _walk_kinds(*, g: SkiGraph) -> dict[tuple[int, int], WalkKind]:
    kind = {(a, b): k for (a, b, _), k in zip(g.hub_links, g.hub_kinds, strict=True)}
    return kind | {(b, a): k for (a, b), k in kind.items()}


def chain_climb(*, g: SkiGraph, rules: Rules) -> float:
    """The most any chain of walks through a climbing walk over steeper ground climbs, from its start to its end.

    Transfers and gentle walks are free of the bound themselves, but a chain through a bounded climbing walk may use
    them too.
    """
    kind = _walk_kinds(g=g)
    target = rules.runs[RunClass.EASY].target
    walk = [e for e, k in enumerate(g.edge_kind) if k == EdgeKind.WALK]
    bounded = [
        e
        for e in walk
        if kind[int(g.edge_u[e]), int(g.edge_v[e])] != WalkKind.TRANSFER
        and PERCENT * abs(g.z[g.edge_u[e]] - g.z[g.edge_v[e]]) > target * g.edge_length[e]
        and g.z[g.edge_v[e]] > g.z[g.edge_u[e]]
    ]
    mat = csr_array((np.ones(len(walk)), (g.edge_u[walk], g.edge_v[walk])), shape=(g.n_nodes, g.n_nodes))
    seen = np.isfinite(dijkstra(mat, directed=True))
    np.fill_diagonal(seen, val=True)
    climbs = [float(np.amax(g.z[seen[g.edge_v[e]]]) - np.amin(g.z[seen[:, g.edge_u[e]]])) for e in bounded]
    return max([0.0, *climbs])


def test_a_staircase_of_steep_level_walks_never_climbs_more_than_the_noise(rules: Rules) -> None:
    """Regression: each step is level within the noise, but the whole staircase would climb far beyond it."""
    eps = rules.hubs.level_eps_m
    step = 0.3 * rules.hubs.link_m
    assert PERCENT * 0.7 * eps > rules.runs[RunClass.EASY].target * step  # every step is steep
    m, ids = ends(places={f"k{i}": (step * i, 0.0, 1000.0 + 0.7 * eps * i) for i in range(6)}, ground=flat_at)
    g = build_graph(model=m, window=FLAT, rules=rules)
    assert chain_climb(g=g, rules=rules) <= eps
    assert {(ids[f"k{i + 1}"], ids[f"k{i}"]) for i in range(5)} <= walks(g=g)  # every step keeps its way down


@cast(
    "Callable[[Callable[[list[float], float], None]], Callable[[], None]]",
    given(
        heights=cast("SearchStrategy[list[float]]", st.lists(st.floats(1000.0, 1030.0), min_size=6, max_size=6)),
        spacing=st.floats(3.0, 130.0),
    ),
)
@settings(max_examples=60, deadline=None)
def test_no_walk_ever_leads_uphill_beyond_its_rule_and_no_steep_chain_climbs_more_than_the_noise(
    heights: list[float], spacing: float
) -> None:
    rules = load_rules(text=(ROOT / "rules.json").read_text(encoding="utf-8"))
    places = {f"k{i}": (spacing * (i % 3), spacing * (i // 3), h) for i, h in enumerate(heights)}
    m, _ = ends(places=places, ground=flat_at)
    g = build_graph(model=m, window=FLAT, rules=rules)
    kind = _walk_kinds(g=g)
    for e in (e for e, k in enumerate(g.edge_kind) if k == EdgeKind.WALK):
        u, v = int(g.edge_u[e]), int(g.edge_v[e])
        assert kind[u, v] != WalkKind.TRANSFER  # no station here
        assert g.z[v] <= g.z[u] + rules.hubs.level_eps_m
        assert g.edge_length[e] <= rules.hubs.walk_m
    assert chain_climb(g=g, rules=rules) <= rules.hubs.level_eps_m


def test_walks_depend_on_the_geometry_alone_not_on_the_order_of_the_nodes(rules: Rules) -> None:
    """Regression: the chain bound kept climbing walks greedily in an order; now each is decided on its own."""
    eps = rules.hubs.level_eps_m
    places = {f"k{i}": (40.0 * (i % 4), 40.0 * (i // 4), 1000.0 + 0.45 * eps * ((3 * i) % 7)) for i in range(8)}
    m1, _ = ends(places=places, ground=flat_at)
    m2, _ = ends(places=dict(reversed(list(places.items()))), ground=flat_at)

    def by_place(*, m: Model) -> set[tuple[tuple[float, ...], tuple[float, ...]]]:
        g = build_graph(model=m, window=FLAT, rules=rules)
        at = {n: tuple(g.lonlat[k].round(9)) for k, n in enumerate(g.node_ids)}
        return {(at[a], at[b]) for a, b in walks(g=g)}

    assert by_place(m=m1) == by_place(m=m2)


def test_loading_a_distant_resort_leaves_local_walks_unchanged(rules: Rules) -> None:
    """Regression: a resort two degrees south shifts the graph frame, which must not flip a walk near the threshold."""
    places = {"w": (0.0, 0.0, 1000.0), "e": (0.995 * rules.hubs.link_m, 0.0, 1000.0)}
    alone, _ = ends(places=places, ground=flat_at)
    both, _ = ends(places={**places, "f": (0.0, -222_640.0, 1500.0)}, ground=flat_at)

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
    root = end_clusters(lonlat=FRAME.lonlat_of(xy=xy), owner=np.asarray([0, 1, 2, 3, 4], dtype=np.intp), radius=r)
    assert root.tolist() == [0, 0, 2, 3, 3]


def test_end_clusters_never_join_both_ends_of_one_object_nor_two_existing_nodes(rules: Rules) -> None:
    """A lift whose two stations lie within the merge distance keeps two nodes; two existing nodes never merge."""
    r = rules.hubs.merge_m
    xy = np.asarray([[0.0, 0.0], [0.5 * r, 0.0], [9 * r, 0.0], [9 * r + 1.0, 0.0]])
    root = end_clusters(lonlat=FRAME.lonlat_of(xy=xy), owner=np.asarray([7, 7, -1, -1], dtype=np.intp), radius=r)
    assert root.tolist() == [0, 1, 2, 3]


def test_the_shortest_slope_route_skis_rather_than_riding_a_gondola_down(rules: Rules) -> None:
    """Regression: the least-skiing route rode the gondola down, 0 m skied, instead of skiing the run beside it."""
    m, ids = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[("bot", "top", LiftType.GONDOLA)])
    g = build_graph(model=m, window=FLAT, rules=rules)
    res = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.INTERMEDIATE), start=ids["top"], end=ids["bot"])
    assert res.kind == Outcome.DONE
    out = res.value
    route = out[RunClass.INTERMEDIATE][Criterion.SHORTEST_SLOPE]
    assert route is not None
    assert [g.edge_kind[e] for e in route.edges] == [EdgeKind.SLOPE]
    easy = out[RunClass.EASY][Criterion.SHORTEST_SLOPE]
    assert easy is not None
    assert [g.edge_kind[e] for e in easy.edges] == [EdgeKind.LIFT_DOWN]  # the red run lies above the cap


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
    res = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.EASY), start=ids["s"], end=ids["e"])
    assert res.kind == Outcome.DONE
    out = res.value
    route = out[RunClass.INTERMEDIATE][Criterion.SHORTEST_SLOPE]
    assert route is not None
    assert route.slope_length == pytest.approx(1000.0, rel=1e-3)
    assert route.n_lifts == 1
    fewest = out[RunClass.EASY][Criterion.FEWEST_LIFTS]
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
            source=x.source,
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
    res = plan(graph=g, classes=dict.fromkeys(model.slopes, RunClass.EASY), start=ids["top"], end=ids["bot"])
    assert res.kind == Outcome.DONE
    for c in Criterion:
        route = res.value[RunClass.EASY][c]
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
    classes = dict.fromkeys(m.slopes, RunClass.EASY)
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
    res = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.EASY), start=ids["a"], end=ids["b"])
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


def test_a_walk_only_route_shows_its_walk(hochzeiger: Session) -> None:
    """Regression: a walk is a visible leg of a route, with both its ends on the route line, never dropped."""
    g = hochzeiger.der().graph
    skied = {
        (u, v) for u, v, k in zip(g.edge_u.tolist(), g.edge_v.tolist(), g.edge_kind, strict=True) if k != EdgeKind.WALK
    }
    a, b = next((a, b) for a, b, _ in g.hub_links if a < g.n_model and b < g.n_model and (a, b) not in skied)
    out = call(session=hochzeiger, method="route_plan", args={"start": g.node_ids[a], "end": g.node_ids[b]}, buf=None)
    route = out["routes"]["easy"]["shortest_slope"]
    assert [x["kind"].text for x in route["steps"]] == ["walk"]
    leg = route["steps"][0]["coords"].floats
    np.testing.assert_allclose(leg[:, :2], g.lonlat[[a, b]], atol=1e-6)  # the dataset precision
    np.testing.assert_allclose(leg[:, 2], g.z[[a, b]], atol=0.05)  # heights to a decimetre
    np.testing.assert_allclose(route["coords"].floats, leg)


@cast(
    "Callable[[Callable[[list[float]], None]], Callable[[], None]]",
    given(cross=cast("SearchStrategy[list[float]]", st.lists(st.floats(-150.0, 150.0), min_size=1, max_size=50))),
)
def test_a_width_never_exceeds_its_terrain_limit_or_its_class_maximum(cross: list[float]) -> None:
    """Regression: a width is the terrain-feasible width or the class maximum, whichever is smaller."""
    c = np.asarray(cross, dtype=np.float64)
    c_ok = 12.0
    for band in WIDTH_BAND.values():
        w = slope_width(cross_slope=c, band=band, c_ok=c_ok)
        limit = terrain_width(cross_slope=c, band=band, c_ok=c_ok)
        assert np.all(w <= limit)
        assert np.all(w <= band.w_max)
        assert np.all((w == band.w_max) | (w == limit))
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
# The Samnaun ski-bus returns: valley runs into Laret and Compatsch with no lift or walk back, real incompleteness.
ISCHGL_GENUINE = frozenset({"s51", "s94", "s100", "s113", "s209", "s247"})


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
ARLBERG_SLOW_ROUTES = (("Zugerbergbahn", "Madlochbahn"), ("Nassereinbahn", "Galzigbahn"), ("Galzigbahn", "Rendlbahn"))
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
    assert {sid for sid, info in s.der().slopes.items() if info.in_core is False} == ISCHGL_GENUINE


@pytest.mark.slow
def test_the_silvrettabahn_mid_station_skis_to_the_fimbabahn_mid_station(rules_text: str) -> None:
    """The owner's named case: the mid-stations 178 m apart and 46 m apart in height are joined by the red run."""
    s = _resort(area_id=ISCHGL, rules_text=rules_text)
    start = _station(s=s, lift="Silvrettabahn II", end="bottom")
    end = _station(s=s, lift="Fimbabahn II", end="bottom")
    out = call(session=s, method="route_plan", args={"start": start, "end": end}, buf=None)
    for crit in ("fewest_lifts", "shortest_slope"):
        steps = {x["kind"].text for x in out["routes"]["intermediate"][crit]["steps"]}
        assert "slope" in steps
        assert not {"lift", "lift_down"} & steps


@pytest.mark.slow
def test_samnaun_dorf_walks_from_the_village_run_to_the_ravaisch_valley_run(rules_text: str) -> None:
    """Regression: the village street up to the start of 80b climbs more than the noise on its way, at 3.7 %."""
    s = _resort(area_id=ISCHGL, rules_text=rules_text)
    by = {x.name: x for x in s.model.slopes.values()}
    start = by["80"].nodes[0]
    end = by["Samnaun Dorf \u2013 Talstation Ravaisch"].nodes[0]
    out = call(session=s, method="route_plan", args={"start": start, "end": end}, buf=None)
    steps = [x["kind"].text for x in out["routes"]["intermediate"]["shortest_slope"]["steps"]]
    assert steps[0] == "slope"
    assert steps[-1] == "walk"
    assert not {"lift", "lift_down"} & set(steps)


@pytest.mark.slow
def test_the_soelden_glacier_stations_transfer_both_ways(rules_text: str) -> None:
    """Regression: the Gletscherexpress and Schwarze Schneid I valley stations, 105 m and 13 m apart, split the core."""
    s = _resort(area_id=SOELDEN, rules_text=rules_text)
    g = s.der().graph
    labels = skiable_labels(graph=g)
    a = g.index(node_id=_station(s=s, lift="Gletscherexpress", end="bottom"))
    b = g.index(node_id=_station(s=s, lift="Schwarze Schneid I", end="bottom"))
    assert labels[a] == labels[b]
    assert sum(1 for info in s.der().slopes.values() if info.in_core is False) <= 1


def test_a_loose_line_crossing_a_core_line_between_their_vertices_lies_at_no_distance_from_it() -> None:
    # Regression: the gap was measured from vertices to segments only, so two lines that cross between their vertices
    # stood as far apart as their nearest vertex, and a crossing loose run could count to a farther core.
    loose = [np.asarray([[-1000.0, 0.0], [1000.0, 0.0]])]
    own = [np.asarray([[0.0, -1000.0], [0.0, 1000.0]]), np.asarray([[5000.0, 0.0], [5000.0, 10.0]])]
    assert line_gaps(loose=loose, own=own).tolist() == [0.0]
    apart = [np.asarray([[-1000.0, 2000.0], [1000.0, 2000.0]])]
    assert line_gaps(loose=apart, own=own).tolist() == [1000.0]
