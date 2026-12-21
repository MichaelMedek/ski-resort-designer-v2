# Copyright (c) 2026 Michael Medek
"""The network on small synthetic designs and on real resorts: junctions, walks, components and routes."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from backtest import session_for
from conftest import ROOT, booted_session, call, load_area, load_window, meta_of
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from sets import HF_DIR, area_json

from skicore.api import Session
from skicore.areas import AreaData, RealRun
from skicore.constants import (
    DEM_CELL_ARCSEC,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    EXTENSION_MARGIN_DEG,
    METRES_PER_DEG,
    WIDTH_BAND,
    WINDOW_MARGIN_DEG,
)
from skicore.errors import Refusal
from skicore.geo import F64, LocalFrame
from skicore.graph import EdgeKind, SkiGraph, build_graph, core, scc_labels, skiable_labels
from skicore.jsonvalue import Json, json_arr, json_nums, json_obj, json_rows, json_str, load_json
from skicore.kinds import LiftOrigin, LiftType, RefusalReason, RunClass, Stage
from skicore.loading import AreaLoad, end_clusters, import_areas
from skicore.model import Builder, Lift, Model, Slope, empty_model
from skicore.route_plan import Criterion, NoRoute, plan
from skicore.rules import Rules, load_rules
from skicore.terrain import ARCSEC_PER_DEG, Bounds, DemWindow, to_cell
from skicore.terrain_file import cache_path, read_window
from skicore.walks import WalkKind, ground_climbs
from skicore.width import slope_width, terrain_width

if TYPE_CHECKING:
    from collections.abc import Callable

    from hypothesis.strategies import SearchStrategy
    from numpy.typing import NDArray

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
    x, y = FRAME.to_xy(lon=lon[None, :], lat=lat[:, None])
    values = height(np.broadcast_to(x, (rows.size, cols.size)), np.broadcast_to(y, (rows.size, cols.size)))
    return DemWindow(values=np.asarray(values, dtype=np.float32), row0=row0, col0=col0)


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
    window = DemWindow(values=np.asarray(values, dtype=np.float32), row0=int(r0), col0=int(c0))
    return window, int(cm), int(rm)


def cell_xy(*, col: float, row: float) -> tuple[float, float]:
    """The local metres of a fractional (col, row) of the DEM grid; a cell centre sits at col + 0.5, row + 0.5."""
    lon = (DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * col) / ARCSEC_PER_DEG
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * row) / ARCSEC_PER_DEG
    x, y = FRAME.to_xy(lon=np.asarray(lon), lat=np.asarray(lat))
    return float(x), float(y)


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
            source=None,
            lift_type=kind,
            origin=LiftOrigin.PLACED,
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
    assert not core(graph=g, model=m).one_way(u=g.index(node_id=ids["bot"]), v=g.index(node_id=ids["top"]))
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


def test_no_flags_below_the_core_lift_threshold(rules: Rules) -> None:
    m, _ = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[("bot", "top", LiftType.CHAIRLIFT)])
    assert not core(graph=build_graph(model=m, window=FLAT, rules=rules), model=m).exists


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
    half = 0.45 * rules.hubs.link_m

    def hole(x: F64, y: F64) -> F64:
        return np.asarray(np.where(np.abs(x) < 0.3 * half, np.nan, 1000.0) + 0.0 * y)

    m, ids = ends(places={"w": (-half, 0.0, 1000.0), "e": (half, 0.0, 1000.0)}, ground=flat_at)
    got = walks(g=build_graph(model=m, window=terrain(height=hole), rules=rules))
    assert not got & {(ids["w"], ids["e"]), (ids["e"], ids["w"])}


def test_a_steep_step_between_two_close_ends_is_no_cliff_within_the_noise(rules: Rules) -> None:
    """Regression: a run starting a few metres beside and below another run's end was cut off as a cliff.

    The height difference over 5 m is steeper than the expert cap, but within the height noise of the terrain.
    """
    d, eps, cap = 5.0, rules.hubs.level_eps_m, rules.runs[RunClass.EXPERT].cap100
    step = 0.9 * eps
    assert 100.0 * step > cap * d
    m, ids = ends(places={"a": (0.0, 0.0, 1000.0 + step), "b": (d, 0.0, 1000.0)}, ground=flat_at)
    assert (ids["a"], ids["b"]) in walks(g=build_graph(model=m, window=FLAT, rules=rules))
    cliff = eps + 2.0 * cap * d / 100.0
    m, ids = ends(places={"a": (0.0, 0.0, 1000.0 + cliff), "b": (d, 0.0, 1000.0)}, ground=flat_at)
    assert (ids["a"], ids["b"]) not in walks(g=build_graph(model=m, window=FLAT, rules=rules))


def stations(*, places: dict[str, tuple[float, float, float]]) -> tuple[Model, dict[str, str]]:
    """Each place is the bottom station of its own chairlift up 1 km north and 500 m higher."""
    tops = {f"{k}_top": (x, y + 1000.0, z + 500.0) for k, (x, y, z) in places.items()}
    return net(nodes={**places, **tops}, slopes=[], lifts=[(k, f"{k}_top", LiftType.CHAIRLIFT) for k in places])


def test_two_stations_of_a_station_complex_transfer_both_ways_up_to_the_transfer_height(rules: Rules) -> None:
    """Regression (the Soelden glacier): two valley stations 105 m apart and 13 m apart in height were one-way."""
    for rise, both in ((0.9 * rules.hubs.transfer_dz_m, True), (2.0 * rules.hubs.transfer_dz_m, False)):
        m, ids = stations(places={"a": (0.0, 0.0, 1000.0), "b": (105.0, 0.0, 1000.0 + rise)})

        def slope(x: F64, y: F64, rise: float = rise) -> F64:
            return np.asarray(1000.0 + rise * x / 105.0 + 0.0 * y)

        g = build_graph(model=m, window=terrain(height=slope), rules=rules)
        got = walks(g=g)
        assert (ids["b"], ids["a"]) in got
        assert ((ids["a"], ids["b"]) in got) == both
        assert WalkKind.TRANSFER in g.hub_kinds


def test_a_gentle_village_walk_beyond_the_link_distance_joins_and_a_steep_one_does_not(rules: Rules) -> None:
    hubs, target = rules.hubs, rules.runs[RunClass.NOVICE].target
    far = 0.5 * (hubs.link_m + hubs.walk_m)
    gentle = min(0.5 * target * far / 100.0, 0.9 * hubs.level_eps_m)
    m, ids = ends(places={"a": (0.0, 0.0, 1000.0), "b": (far, 0.0, 1000.0 - gentle)}, ground=flat_at)
    assert {(ids["a"], ids["b"]), (ids["b"], ids["a"])} <= walks(g=build_graph(model=m, window=FLAT, rules=rules))
    steep = 2.0 * target * far / 100.0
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
    target = rules.runs[RunClass.NOVICE].target
    walk = [e for e, k in enumerate(g.edge_kind) if k == EdgeKind.WALK]
    bounded = [
        e
        for e in walk
        if kind[int(g.edge_u[e]), int(g.edge_v[e])] != WalkKind.TRANSFER
        and 100.0 * abs(g.z[g.edge_u[e]] - g.z[g.edge_v[e]]) > target * g.edge_length[e]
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
    assert 100.0 * 0.7 * eps > rules.runs[RunClass.NOVICE].target * step  # every step is steep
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
    for e, k in enumerate(g.edge_kind):
        if k == EdgeKind.WALK:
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

    def by_place(m: Model) -> set[tuple[tuple[float, ...], tuple[float, ...]]]:
        g = build_graph(model=m, window=FLAT, rules=rules)
        at = {n: tuple(g.lonlat[k].round(9)) for k, n in enumerate(g.node_ids)}
        return {(at[a], at[b]) for a, b in walks(g=g)}

    assert by_place(m1) == by_place(m2)


def test_loading_a_distant_resort_leaves_local_walks_unchanged(rules: Rules) -> None:
    """Regression: a resort two degrees south shifts the graph frame, which must not flip a walk near the threshold."""
    places = {"w": (0.0, 0.0, 1000.0), "e": (0.995 * rules.hubs.link_m, 0.0, 1000.0)}
    alone, _ = ends(places=places, ground=flat_at)
    both, _ = ends(places={**places, "f": (0.0, -222_640.0, 1500.0)}, ground=flat_at)

    def near(m: Model) -> set[tuple[tuple[float, ...], tuple[float, ...]]]:
        g = build_graph(model=m, window=FLAT, rules=rules)
        return {
            (tuple(m.nodes[a].lonlat.round(9)), tuple(m.nodes[b].lonlat.round(9)))
            for a, b in walks(g=g)
            if a in m.nodes and b in m.nodes and abs(m.nodes[a].lat - FRAME.lat0) < 1.0
        }

    assert near(alone)
    assert near(alone) == near(both)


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


def test_end_clusters_are_bounded_across_and_hold_one_station_at_most(rules: Rules) -> None:
    """Regression: ends each within the merge distance of the next chained into one node of any size."""
    r = rules.hubs.merge_m
    xy = np.asarray([[0.0, 0.0], [0.6 * r, 0.0], [1.2 * r, 0.0], [5 * r, 0.0], [5 * r + 1.0, 0.0]])
    root = end_clusters(
        lonlat=FRAME.lonlat_of(xy=xy),
        owner=np.asarray([0, 1, 2, 3, 4], dtype=np.intp),
        anchor=np.asarray([False, False, False, True, True]),
        radius=r,
    )
    assert root.tolist() == [0, 0, 2, 3, 4]


def test_the_shortest_slope_route_skis_rather_than_riding_a_gondola_down(rules: Rules) -> None:
    """Regression: the least-skiing route rode the gondola down, 0 m skied, instead of skiing the run beside it."""
    m, ids = net(nodes=LOOP, slopes=[("top", "bot")], lifts=[("bot", "top", LiftType.GONDOLA)])
    g = build_graph(model=m, window=FLAT, rules=rules)
    out = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.EASY), start=ids["top"], end=ids["bot"])
    assert isinstance(out, dict)
    route = out[RunClass.EASY][Criterion.SHORTEST_SLOPE]
    assert route is not None
    assert [g.edge_kind[e] for e in route.edges] == [EdgeKind.SLOPE]
    novice = out[RunClass.NOVICE][Criterion.SHORTEST_SLOPE]
    assert novice is not None
    assert [g.edge_kind[e] for e in novice.edges] == [EdgeKind.LIFT_DOWN]  # the easy run lies above the cap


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
    out = plan(graph=g, classes=dict.fromkeys(m.slopes, RunClass.EASY), start=ids["s"], end=ids["e"])
    assert isinstance(out, dict)
    route = out[RunClass.EASY][Criterion.SHORTEST_SLOPE]
    assert route is not None
    assert route.slope_length == pytest.approx(1000.0, rel=1e-3)
    assert route.n_lifts == 1
    fewest = out[RunClass.EASY][Criterion.FEWEST_LIFTS]
    assert fewest is not None
    assert fewest.n_lifts == 0


def test_no_route_names_its_cause_from_the_components(rules: Rules) -> None:
    m, ids = net(
        nodes={**LOOP, "far": (20_000.0, 0.0, 1000.0), "far_top": (20_000.0, 1500.0, 1500.0)},
        slopes=[("top", "bot")],
        lifts=[("far", "far_top", LiftType.CHAIRLIFT)],
    )
    g = build_graph(model=m, window=FLAT, rules=rules)
    classes = dict.fromkeys(m.slopes, RunClass.EASY)
    up = plan(graph=g, classes=classes, start=ids["bot"], end=ids["top"])
    assert isinstance(up, Refusal)
    assert up.reason == RefusalReason.NO_ROUTE
    assert up.detail == {"why": NoRoute.DIRECTION.value}
    apart = plan(graph=g, classes=classes, start=ids["bot"], end=ids["far"])
    assert isinstance(apart, Refusal)
    assert apart.detail == {"why": NoRoute.SEPARATE.value}


def test_an_empty_design_on_a_terrain_window_builds_an_empty_network(rules_text: str) -> None:
    """Regression: a route worker set its window before any resort was loaded and crashed on the empty network."""
    s = booted_session(rules_text=rules_text)
    win = load_window(name="hochzeiger")
    out = call(session=s, method="set_dem", args={"dem_meta": meta_of(win=win)}, buf=win.values.ravel())
    assert "state" in out
    g = s.der().graph
    assert g.n_nodes == 0
    assert not g.hub_links


def test_a_walk_only_route_shows_its_walk(hochzeiger: Session) -> None:
    """Regression: a walk is a visible leg of a route, with both its ends on the route line, never dropped."""
    g = hochzeiger.der().graph
    a, b = next((a, b) for a, b, _ in g.hub_links if a < g.n_model and b < g.n_model)
    out = call(session=hochzeiger, method="route_plan", args={"start": g.node_ids[a], "end": g.node_ids[b]}, buf=None)
    route = out["routes"]["novice"]["shortest_slope"]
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
    """Regression: the class minimum never raises a width above what the cut limit allows."""
    c = np.asarray(cross, dtype=np.float64)
    for band in WIDTH_BAND.values():
        w = slope_width(cross_slope=c, band=band)
        assert np.all(w <= terrain_width(cross_slope=c))
        assert np.all(w <= band.w_max)
        assert np.all((w == band.w_max) | (w == terrain_width(cross_slope=c)))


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
        args={"areas": [{**area, "id": "other", "name": "Other", "features": [twin]}], "dem_meta": meta_of(win=win)},
        buf=win.values.ravel(),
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

Box = tuple[float, float, float, float]


def _segments_meet_box(*, line: F64, box: Box) -> bool:
    """Whether any segment of a lon/lat line meets the box (Liang-Barsky clipping, vectorised over the segments)."""
    a, b = line[:-1], line[1:]
    lo = np.asarray(box[:2])
    hi = np.asarray(box[2:])
    d = b - a
    with np.errstate(divide="ignore", invalid="ignore"):  # an axis-parallel segment has no crossing on that axis
        t1, t2 = (lo - a) / d, (hi - a) / d
    inside_axis = (a >= lo) & (a <= hi)
    enter = np.where(d == 0, np.where(inside_axis, 0.0, np.inf), np.minimum(t1, t2))
    leave = np.where(d == 0, np.where(inside_axis, 1.0, -np.inf), np.maximum(t1, t2))
    first = np.maximum(np.amax(enter, axis=1), 0.0)
    last = np.minimum(np.amin(leave, axis=1), 1.0)
    return bool(np.any(first <= last))


def _lines(*, feature: Json) -> list[F64]:
    geometry = json_obj(value=json_obj(value=feature, where="feature")["geometry"], where="geometry")
    kind = json_str(value=geometry["type"], where="geometry type")
    coords = geometry["coordinates"]
    if kind == "LineString":
        return [np.asarray(json_rows(value=coords, where="coordinates"), dtype=np.float64)]
    elif kind == "MultiLineString":
        return [
            np.asarray(json_rows(value=p, where="part"), dtype=np.float64)
            for p in json_arr(value=coords, where="parts")
        ]
    else:
        msg = f"unreachable: geometry {kind}"
        raise ValueError(msg)


@dataclass(frozen=True)
class AppLoad:
    """One resort as the app loads it: its area, the clipped unassigned cells it touches, and the terrain window."""

    areas: list[Json]
    window: DemWindow


def _touched_cells(*, box: Box) -> list[str]:
    """The unassigned cells whose box touches the given one."""
    w, s, e, n = box
    rows = [
        json_arr(value=r, where="cell")
        for r in json_arr(value=load_json(text=(HF_DIR / "unassigned.json").read_text()), where="unassigned.json")
    ]
    boxes = [(json_str(value=r[0], where="cell id"), json_nums(value=r[1], where="cell box")) for r in rows]
    return [cell for cell, (cw, cs, ce, cn) in boxes if cw <= e and ce >= w and cs <= n and cn >= s]


def _clipped_cell(*, cell_id: str, pad: Box) -> dict[str, Json]:
    """One unassigned cell with only the features that have a segment inside the padded area box."""
    cell = json_obj(value=load_json(text=(HF_DIR / "unassigned" / f"{cell_id}.geojson").read_text()), where=cell_id)
    features = [
        f
        for f in json_arr(value=cell["features"], where="features")
        if any(_segments_meet_box(line=ln, box=pad) for ln in _lines(feature=f))
    ]
    return {**cell, "features": features}


def app_load(*, area_id: str) -> AppLoad:
    """The area plus the unassigned cells its box touches, clipped to the area box plus the window margin.

    The window holds that padded box and the kept cell features plus the extension margin.

    Args:
        area_id: The alpinfans area id.

    Returns:
        The load.
    """
    doc = json_obj(value=area_json(area_id=area_id), where=area_id)
    w, s, e, n = json_nums(value=doc["bbox"], where="bbox")
    pad: Box = (w - WINDOW_MARGIN_DEG, s - WINDOW_MARGIN_DEG, e + WINDOW_MARGIN_DEG, n + WINDOW_MARGIN_DEG)
    cells = [_clipped_cell(cell_id=c, pad=pad) for c in _touched_cells(box=(w, s, e, n))]
    kept = [ln for c in cells for f in json_arr(value=c["features"], where="features") for ln in _lines(feature=f)]
    points = np.vstack([np.zeros((0, 2)), *kept])
    lo = np.minimum(np.asarray(pad[:2]), np.amin(points, axis=0, initial=np.inf) - EXTENSION_MARGIN_DEG)
    hi = np.maximum(np.asarray(pad[2:]), np.amax(points, axis=0, initial=-np.inf) + EXTENSION_MARGIN_DEG)
    bounds = Bounds(west=float(lo[0]), south=float(lo[1]), east=float(hi[0]), north=float(hi[1]))
    return AppLoad(areas=[doc, *cells], window=read_window(path=cache_path(), bounds=bounds))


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
