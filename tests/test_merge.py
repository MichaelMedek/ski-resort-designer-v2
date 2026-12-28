# Copyright (c) 2026 Michael Medek
"""Real ends near a node are that node, and runs along one line meet once: the owner's Pardatschgrat top.

At the shared top of the Pardatschgratbahn and the Pardoramabahn six nodes lay within 90 m of the station: two runs
carried on to it along one leg were split at every vertex of it, a run's end vertex stayed 17 m off its node, and a
run starting 41.5 m from the station kept a node of its own.
"""

import numpy as np
import pytest
from backtest import session_for
from conftest import booted_session, call, meta_of
from test_graph import FLAT, FRAME, ISCHGL, app_load, net

from skicore.api import Session
from skicore.geo import pair_distance
from skicore.graph import build_graph
from skicore.landing import shared_crossings
from skicore.model import Builder, Slope, Source
from skicore.rules import Rules

TOP_LIFTS = frozenset({"Pardatschgratbahn", "Pardoramabahn"})
TOP_RUNS = frozenset({"4", "5a", "6", "7"})
# Resorts whose load left a crossing node within the merge distance of a real station beside both runs.
STATION_BESIDE_CROSSING = {
    "Wildkogel": "df2bd5abc7c60af896261373af4d7b9d6085e5bf",
    "Villars": "b63d5d59b7283cde4430ef60dc439bd31b07214d",
    "Villard de Lans": "92676053fdc889afa65b91206f5158532b3fafcc",
}


@pytest.fixture(scope="module")
def ischgl(rules_text: str) -> Session:
    load = app_load(area_id=ISCHGL)
    return session_for(rules_text=rules_text, areas=load.areas, win=load.window)


def test_the_pardatschgrat_top_is_one_node_that_its_runs_start_at(ischgl: Session) -> None:
    """Regression (owner, Ischgl): no other node lies within the merge distance of the shared top station.

    Runs 4, 5a, 6 and 7 and the run mapped from the Pardoramabahn's top start at the station's node.
    """
    m = ischgl.model
    lifts = [x for x in m.lifts.values() if x.name in TOP_LIFTS]
    tops = {x.top for x in lifts}
    assert len(lifts) == len(TOP_LIFTS)
    assert len(tops) == 1
    top = next(iter(tops))
    at = m.nodes[top].lonlat[None, :]
    near = sorted(
        n for n, x in m.nodes.items() if pair_distance(a=at, b=x.lonlat[None, :]).item(0) <= ischgl.rules.hubs.merge_m
    )
    assert near == [top]
    (pardorama,) = next(x for x in lifts if x.name == "Pardoramabahn").sources
    assert isinstance(pardorama, Source)
    mapped_there = [
        x for x in m.slopes.values() if any(np.array_equal(src.line[0], pardorama.line[1]) for src in x.sources)
    ]
    assert mapped_there
    starts = [x for x in m.slopes.values() if x.nodes[0] == top]
    assert {x.name for x in starts} >= TOP_RUNS
    assert all(x.nodes[0] == top for x in mapped_there)


def test_every_slope_line_of_a_loaded_resort_ends_on_its_nodes(ischgl: Session) -> None:
    """Regression (owner, Ischgl): a run's first vertex stayed where it was mapped, 17 m from the station it starts at.

    Its line then crossed the runs beside it right next to the station, each crossing another node.
    """
    m = ischgl.model
    off = [x.id for x in m.slopes.values() if not np.array_equal(x.coords[list(x.breaks), :2], m.lonlats(ids=x.nodes))]
    assert not off


def test_two_runs_along_one_leg_meet_only_where_they_meet_first(rules: Rules) -> None:
    """Regression (owner, Ischgl): runs 6 and 7, carried on to the station along one leg, got a node at every vertex.

    Where two runs coincide they are one piste, met at the upper end of the stretch; the vertices along it and its lower
    end, where the runs part, make no node in the design nor in the graph.
    """
    m, ids = net(
        nodes={"top": (0.0, 0.0, 1500.0), "p": (-400.0, -1000.0, 1200.0), "q": (400.0, -1000.0, 1200.0)},
        slopes=[("top", "p"), ("top", "q")],
        lifts=[],
    )
    # One leg of four vertices 0.6 merge distances apart, the same coordinates in both runs, then each its own way.
    y = -0.6 * rules.hubs.merge_m * np.arange(5.0)
    leg = np.column_stack((FRAME.lonlat_of(xy=np.column_stack((np.zeros(5), y))), 1500.0 + 0.2 * y))
    leg[0] = (*m.nodes[ids["top"]].lonlat, 1500.0)
    b = Builder.of(model=m)
    for x in m.slopes.values():
        end = np.asarray((*m.nodes[x.nodes[-1]].lonlat, m.nodes[x.nodes[-1]].z))
        coords = np.vstack((leg, leg[-1] + (end - leg[-1]) * np.linspace(0.0, 1.0, 6)[1:, None]))
        coords[-1] = end
        b.slopes[x.id] = Slope(
            id=x.id,
            name=x.name,
            placeholder=False,
            sources=x.sources,
            nodes=x.nodes,
            breaks=(0, len(coords) - 1),
            coords=coords,
            sketch=coords[:, :2].copy(),
            difficulty=x.difficulty,
        )
    along = b.done()
    assert (
        shared_crossings(model=along, window=FLAT, spacing=rules.calibration.grid_route_m, merge_m=rules.hubs.merge_m)
        is along
    )
    g = build_graph(model=along, window=FLAT, rules=rules)
    assert not any(n.startswith("x") for n in g.node_ids)


@pytest.mark.slow
@pytest.mark.parametrize("area_id", STATION_BESIDE_CROSSING.values(), ids=STATION_BESIDE_CROSSING.keys())
def test_a_loaded_resort_saved_and_loaded_again_is_the_same_design(rules_text: str, area_id: str) -> None:
    """Regression (Wildkogel, Villars, Villard de Lans): one landing and crossing pass was no fixpoint.

    A crossing of two runs 23 to 30 m from a real station beside both got a node of its own, and the next pass, on any
    load or accept, moved the station onto it; a meeting within the merge distance of a node beside both runs is that
    node, so landing and crossing again changes nothing.
    """
    load = app_load(area_id=area_id)
    meta = meta_of(win=load.window)
    s = booted_session(rules_text=rules_text)
    call(session=s, method="load_areas", args={"areas": load.areas, "dem_meta": meta}, buf=load.window.buffer())
    saved = call(session=s, method="save", args={}, buf=None)["project_json"].text
    fresh = booted_session(rules_text=rules_text)
    call(
        session=fresh,
        method="load_project",
        args={"project_json": saved, "areas": load.areas, "dem_meta": meta},
        buf=load.window.buffer(),
    )
    assert call(session=fresh, method="save", args={}, buf=None)["project_json"].text == saved
