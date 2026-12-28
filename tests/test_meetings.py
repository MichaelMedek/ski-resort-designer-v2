# Copyright (c) 2026 Michael Medek
"""Slopes that meet share a node: two slope lines that pass within the merge distance are joined there, both ways.

The owner's Sölden case: run 40 beside the Mini Tiefenbach T-bar passes 2 m from run 39 and shared no node with it, so
a skier on either could not switch to the other.
"""

import itertools

import numpy as np
import pytest
from backtest import session_for
from conftest import booted_session, call, meta_of
from test_graph import FRAME, SOELDEN, app_load, terrain

from skicore.api import Session
from skicore.geo import F64, pair_distance
from skicore.model import Builder, Model, Slope, empty_model
from skicore.project import save
from skicore.terrain import elevation

# The ground rises northwards by this share of a metre per metre, about a red run's grade: every slope skis south.
RISE = 0.2
GROUND = terrain(height=lambda x, y: np.asarray(1000.0 + RISE * y + 0.0 * x))
# Local metres of every line: a straight run, and runs that bend towards it and away again.
STRAIGHT = ((0.0, 600.0), (0.0, -600.0))
NEAR = ((60.0, 600.0), (15.0, 0.0), (60.0, -600.0))  # 15 m from the straight run at its closest
FAR = ((110.0, 600.0), (50.0, 0.0), (110.0, -600.0))  # beyond the merge distance everywhere
STEP_M = 30.0  # the vertex spacing of every line, about the routing step real lines are resampled at
ANCHOR = (0.0, 24.0)  # an inner chain node of the straight run within the merge distance of the closest approach


def _line(*, corners: tuple[tuple[float, float], ...]) -> F64:
    """A polyline through the corners at local metres, a vertex every step, on the ground: lon, lat, z rows."""
    pieces = [
        np.linspace(a, b, int(np.ceil(np.hypot(b[0] - a[0], b[1] - a[1]) / STEP_M)) + 1)
        for a, b in itertools.pairwise(corners)
    ]
    ll = FRAME.lonlat_of(xy=np.vstack([pieces[0], *(p[1:] for p in pieces[1:])]))
    return np.column_stack((ll, elevation(window=GROUND, lon=ll[:, 0], lat=ll[:, 1])))


def _design(*, lines: list[tuple[tuple[float, float], ...]], anchored: bool) -> Model:
    """Drawn slopes s1, s2, ... along the lines between nodes at their ends, s1 also at its vertex at the anchor."""
    b = Builder.of(model=empty_model(alpinfans_version="test"))
    for k, corners in enumerate(lines):
        coords = _line(corners=corners)
        at = FRAME.xy_of(lonlat=coords[:, :2])
        inner = [int(np.argmin(np.hypot(at[:, 0] - ANCHOR[0], at[:, 1] - ANCHOR[1])))] * int(anchored and k == 0)
        breaks = (0, *inner, len(coords) - 1)
        sid = b.new_slope_id()
        b.slopes[sid] = Slope(
            id=sid,
            name=None,
            placeholder=False,
            sources=(),
            nodes=tuple(b.new_node(lon=coords[i, 0], lat=coords[i, 1], z=coords[i, 2]) for i in breaks),
            breaks=breaks,
            coords=coords,
            sketch=coords[[0, -1], :2],
            difficulty=None,
        )
    return b.done()


def _loaded(*, rules_text: str, project_json: str) -> Session:
    """A design file loaded into a fresh session on the synthetic ground, by the one path every design loads by."""
    s = booted_session(rules_text=rules_text)
    args = {"project_json": project_json, "areas": [], "dem_meta": meta_of(win=GROUND)}
    out = call(session=s, method="load_project", args=args, buf=GROUND.buffer())
    assert "state" in out, out.value
    return s


def _shared(*, m: Model) -> set[str]:
    return set(m.slopes["s1"].nodes) & set(m.slopes["s2"].nodes)


def _skied(*, s: Session, start: str, end: str) -> list[list[str]]:
    """The slopes, in order, of every route the planner finds from one node to another."""
    out = call(session=s, method="route_plan", args={"start": start, "end": end}, buf=None)
    routes = [out["routes"][by][c] for by in sorted(out["routes"].keys()) for c in sorted(out["routes"][by].keys())]
    return [[x["id"].text for x in r["steps"] if x["kind"].text == "slope"] for r in routes if not r.is_null]


def test_two_lines_passing_within_the_merge_distance_share_one_new_node_midway_at_their_closest_approach(
    rules_text: str,
) -> None:
    """The lines stay within the merge distance along some 760 m and meet once, midway where they come closest.

    A skier on either slope switches to the other there, both ways.
    """
    design = _design(lines=[STRAIGHT, NEAR], anchored=False)
    s = _loaded(rules_text=rules_text, project_json=save(model=design))
    m = s.model
    (node,) = _shared(m=m)
    assert set(m.nodes) == {*design.nodes, node}
    midway = FRAME.lonlat_of(xy=np.asarray([[7.5, 0.0]]))
    assert pair_distance(a=m.nodes[node].lonlat[None, :], b=midway).item(0) < 1.0
    at = m.nodes[node]
    assert at.z == elevation(window=GROUND, lon=np.asarray([at.lon]), lat=np.asarray([at.lat])).item(0)
    one, two = m.slopes["s1"], m.slopes["s2"]
    assert ["s1", "s2"] in _skied(s=s, start=one.nodes[0], end=two.nodes[-1])
    assert ["s2", "s1"] in _skied(s=s, start=two.nodes[0], end=one.nodes[-1])


def test_two_lines_farther_apart_than_the_merge_distance_share_no_node(rules_text: str) -> None:
    design = _design(lines=[STRAIGHT, FAR], anchored=False)
    s = _loaded(rules_text=rules_text, project_json=save(model=design))
    assert not _shared(m=s.model)
    assert set(s.model.nodes) == set(design.nodes)


def test_a_node_one_line_holds_beside_the_closest_approach_is_the_shared_node(rules_text: str) -> None:
    """No second node arises within the merge distance of a node either slope holds: the other is led through it."""
    design = _design(lines=[STRAIGHT, NEAR], anchored=True)
    anchor = design.slopes["s1"].nodes[1]
    s = _loaded(rules_text=rules_text, project_json=save(model=design))
    assert _shared(m=s.model) == {anchor}
    assert set(s.model.nodes) == set(design.nodes)
    assert s.model.nodes[anchor] == design.nodes[anchor]  # the shared node stays where it was


@pytest.mark.parametrize("anchored", [False, True])
def test_a_design_joined_at_its_near_meetings_saves_and_loads_unchanged(*, rules_text: str, anchored: bool) -> None:
    """Meeting once more changes nothing: a joined design saved and loaded again is the same design."""
    first = _loaded(rules_text=rules_text, project_json=save(model=_design(lines=[STRAIGHT, NEAR], anchored=anchored)))
    saved = call(session=first, method="save", args={}, buf=None)["project_json"].text
    again = _loaded(rules_text=rules_text, project_json=saved)
    assert call(session=again, method="save", args={}, buf=None)["project_json"].text == saved


@pytest.mark.slow
def test_soeldens_run_40_and_run_39_share_a_node_and_a_skier_switches_between_them_both_ways(rules_text: str) -> None:
    """Regression (owner, Sölden): run 40 passes 2 m from run 39 beside the Mini Tiefenbach T-bar and shared no node.

    From run 39 a skier reaches the T-bar's valley station along run 40, and from the T-bar's top along run 40 back
    onto run 39 below the place they share.
    """
    load = app_load(area_id=SOELDEN)
    s = session_for(rules_text=rules_text, areas=load.areas, win=load.window)
    m = s.model
    tbar = next(x for x in m.lifts.values() if x.name == "Mini Tiefenbach")
    (forty,) = (x for x in m.slopes.values() if x.name == "40" and x.nodes[0] == tbar.top)
    (thirty_nine,) = (x for x in m.slopes.values() if x.name == "39" and set(x.nodes) & set(forty.nodes))
    (shared,) = set(forty.nodes) & set(thirty_nine.nodes)
    k = thirty_nine.nodes.index(shared)
    assert forty.nodes[-1] == tbar.bottom
    down = _skied(s=s, start=thirty_nine.nodes[k - 1], end=tbar.bottom)
    assert [thirty_nine.id, forty.id] in down
    back = call(session=s, method="route_plan", args={"start": tbar.bottom, "end": thirty_nine.nodes[k + 1]}, buf=None)
    routes = [back["routes"][by][c] for by in sorted(back["routes"].keys()) for c in sorted(back["routes"][by].keys())]
    steps = [[x["id"].text for x in r["steps"]] for r in routes if not r.is_null]
    assert [tbar.id, forty.id, thirty_nine.id] in steps
