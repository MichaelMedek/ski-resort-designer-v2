# Copyright (c) 2026 Michael Medek
"""A proposed station beside a run is joined to it: the owner's Bidnerspitze case on the Fimbatal Extend.

The blue run from the new top by the Bidnerspitze bent past the top of a new lift from the Gampenbahn valley, 187 m
from it and 55 m above it, and joined it by nothing; a skier on that run could not reach the lift's runs.
"""

from dataclasses import replace

import numpy as np
import pytest
from backtest import CONNECT_CASES, call, connect_session
from conftest import load_window
from test_propose import hand_ctx

from skicore.constants import COORD_STEP_M
from skicore.errors import ContractError
from skicore.geo import pair_distance
from skicore.junctions import Crossings, crossings, node_stops, runs_of, search_of
from skicore.kinds import GENERATABLE, SiteMeasure, StationRole
from skicore.landing import shared_crossings
from skicore.loading import AreaLoad, import_areas
from skicore.model import Model, Node, empty_model
from skicore.pistes import design_belts
from skicore.progress import Recorder
from skicore.propose import beside_runs, joins_of, segments_of
from skicore.rules import Rules
from skicore.sites import Sites, site_feasible, site_measures
from skicore.terrain import elevation

GAMPEN_VALLEY = [10.281224, 46.956098]  # the new lift's bottom beside the Gampenbahn's valley station
NEW_TOP = [10.262632, 46.947159]  # its top, 2329 m
BLUE = [  # the blue run from the new top by the Bidnerspitze, 2829 m, as the review design holds it
    [10.24718, 46.944936],
    [10.249187, 46.944441],
    [10.248569, 46.943151],
    [10.250378, 46.94351],
    [10.252207, 46.944567],
    [10.25397, 46.944648],
    [10.252989, 46.946011],
    [10.253262, 46.947302],
    [10.255059, 46.947014],
    [10.256783, 46.946368],
    [10.25819, 46.947398],
    [10.259399, 46.947781],
    [10.260223, 46.946284],
    [10.26081, 46.944712],
    [10.261352, 46.943124],
    [10.261443, 46.941473],
    [10.261443, 46.939812],
    [10.261443, 46.938152],
    [10.262444, 46.936646],
    [10.264549, 46.936991],
    [10.266736, 46.937713],
    [10.267376, 46.937621],
]
LASSO = [[10.24, 46.93], [10.29, 46.93], [10.29, 46.962], [10.24, 46.962]]


def test_a_run_bending_past_a_new_top_above_it_gets_a_connecting_slope_down_to_the_top(rules_text: str) -> None:
    """Regression (the owner's Bidnerspitze case): no walk joins the run to the top, so a connecting slope does.

    The run passes the top beyond the link distance and well above it, where the walk rules walk gentle ground only;
    a slope from the run's nearest place down to the top, gated as every generated run, joins them.
    """
    s = connect_session(rules_text=rules_text, case=CONNECT_CASES[0])
    before = set(s.model.lifts)
    out = call(s=s, method="place_lift", args={"a": GAMPEN_VALLEY, "b": NEW_TOP, "type": "chairlift"}, buf=None)
    assert "state" in out
    (lid,) = set(s.model.lifts) - before
    top = s.model.nodes[s.model.lifts[lid].top]
    ctx = hand_ctx(s=s, lasso=LASSO, n_generated=dict.fromkeys(GENERATABLE, 0))
    blue = np.asarray(BLUE, dtype=np.float64)
    near = beside_runs(ctx=ctx, segs=segments_of(lines=[ctx.frame.xy_of(lonlat=blue)]), node=top)
    assert not near.linked
    assert len(near.down_from) == 1
    assert len(near.down_to) == 0
    gap = pair_distance(a=near.down_from, b=top.lonlat[None, :]).item(0)
    assert s.rules.hubs.link_m < gap <= s.rules.hubs.walk_m  # beyond every walk on steeper ground
    nodes: dict[str, Node] = {}
    joins = joins_of(
        ctx=ctx,
        grown=(s.model, design_belts(model=s.model, window=ctx.window, rules=s.rules, cache=s.cache, frame=ctx.frame)),
        nodes=nodes,
        station=top,
        near=near,
    )
    assert joins is not None
    (slope,) = joins
    assert slope.end == top.id
    assert slope.lonlat[0, :].tolist() != top.lonlat.tolist()
    assert slope.run.m.z[0] > slope.run.m.z[-1]  # it skis down to the top
    assert pair_distance(a=slope.lonlat[:1, :], b=near.down_from).item(0) < 1.0


RUNS_TOP = [10.28874, 46.94322]  # a generated lift's top on the Fimbatal Extend, where two of its runs start
RUNS_FROM_TOP = ([[10.28874, 46.94322], [10.29276, 46.9491]], [[10.28874, 46.94322], [10.29693, 46.94035]])
LOWER_TOP = Node(id="new:n0", lon=10.2863, lat=46.94322, z=2393.2)  # the next lift's new top, 186 m west, below it


def test_runs_meeting_at_a_node_beside_a_station_join_it_by_one_connecting_slope(rules_text: str) -> None:
    """Regression (owner review of the Fimbatal Extend): five identical slopes joined two tops 186 m apart.

    Both runs from the upper top have their nearest place to the lower top at the upper top itself; the place is that
    one node, and one connecting slope joins it to the station, never one per run that meets there.
    """
    s = connect_session(rules_text=rules_text, case=CONNECT_CASES[0])
    ctx = hand_ctx(s=s, lasso=LASSO, n_generated=dict.fromkeys(GENERATABLE, 0))
    lines = [ctx.frame.xy_of(lonlat=np.asarray(line, dtype=np.float64)) for line in RUNS_FROM_TOP]
    near = beside_runs(ctx=ctx, segs=segments_of(lines=lines), node=LOWER_TOP)
    assert len(near.down_from) == len(RUNS_FROM_TOP)  # each run's nearest place, the same point twice
    nodes: dict[str, Node] = {LOWER_TOP.id: LOWER_TOP}
    joins = joins_of(
        ctx=ctx,
        grown=(s.model, design_belts(model=s.model, window=ctx.window, rules=s.rules, cache=s.cache, frame=ctx.frame)),
        nodes=nodes,
        station=LOWER_TOP,
        near=near,
    )
    assert joins is not None
    (slope,) = joins
    assert slope.end == LOWER_TOP.id
    assert pair_distance(a=slope.lonlat[:1, :], b=np.asarray([RUNS_TOP])).item(0) < 1.0
    assert len(nodes) == len([LOWER_TOP, slope.start])  # the place is one new node, however many runs meet there


def test_a_site_beyond_every_real_station_of_its_role_or_on_unloaded_ground_is_not_buildable(rules_text: str) -> None:
    """Owner rule: a proposed station stands only where some real station of its role stands.

    The support is the observed maximum of each learned site measure, and a site whose ground is not loaded is never
    buildable; the share of rock has no learned table, so it gates nothing.
    """
    s = connect_session(rules_text=rules_text, case=CONNECT_CASES[0])
    for role in StationRole:
        top = {m: q.values[-1] for m, q in s.rules.sites.tables[role].items()}
        at = Sites(
            steepest=np.asarray([top[SiteMeasure.STEEPEST], top[SiteMeasure.STEEPEST] + 1.0, np.nan]),
            relief=np.asarray([top[SiteMeasure.RELIEF], 0.0, np.nan]),
            rock=np.asarray([1.0, 0.0, np.nan]),
        )
        assert site_feasible(sites=at, role=role, rules=s.rules).tolist() == [True, False, False]


def test_slopes_that_cross_share_one_node_there_and_stay_one_slope_each(rules_text: str) -> None:
    """Regression (owner review of Ischgl): crossing slopes had no node at their crossings, which the graph joined.

    Each crossing becomes one node of both slopes' chains, with its height from the terrain; no slope is split into
    two, and every slope keeps its name.
    """
    s = connect_session(rules_text=rules_text, case=CONNECT_CASES[0])
    before = import_areas(
        model=empty_model(alpinfans_version=s.model.alpinfans_version),
        load=AreaLoad(areas=list(s.areas.values()), loaded=[]),
        window=s.win(),
        rules=s.rules,
        progress=Recorder(events=[]),
    )
    found = _crossings(model=before, rules=s.rules)
    assert found.on_a.run.size > 0
    after = shared_crossings(
        model=before, window=s.win(), spacing=s.rules.calibration.grid_route_m, merge_m=s.rules.hubs.merge_m
    )
    assert {k: x.name for k, x in after.slopes.items()} == {k: x.name for k, x in before.slopes.items()}
    assert _crossings(model=after, rules=s.rules).on_a.run.size == 0
    assert _crossings(model=s.model, rules=s.rules).on_a.run.size == 0  # the session holds the shared nodes
    for k in range(found.on_a.run.size):
        at = found.on_a.lonlat[k : k + 1, :]
        near = [n for n in after.nodes if pair_distance(a=at, b=after.nodes[n].lonlat[None, :]).item(0) <= COORD_STEP_M]
        held = {sid for sid, x in after.slopes.items() if set(near) & set(x.nodes)}
        assert len(near) == 1
        assert {_ids(model=before)[found.on_a.run.item(k)], _ids(model=before)[found.on_b.run.item(k)]} <= held


def _ids(*, model: Model) -> tuple[str, ...]:
    return runs_of(model=model, index={n: k for k, n in enumerate(sorted(model.nodes))}).ids


def _crossings(*, model: Model, rules: Rules) -> Crossings:
    ids = sorted(model.nodes)
    runs = runs_of(model=model, index={n: k for k, n in enumerate(ids)})
    search = search_of(runs=runs, nodes=model.lonlats(ids=ids))
    merge_m = rules.hubs.merge_m
    return crossings(
        search=search,
        spacing=rules.calibration.grid_route_m,
        stops=node_stops(search=search, merge_m=merge_m),
        merge_m=merge_m,
    )


def test_a_crossing_on_a_vertex_reuses_it_and_no_chain_segment_has_zero_length(rules_text: str) -> None:
    """Regression: the Connect backtest crashed after accept on a chain segment of no length (a mean grade of 0 / 0).

    A crossing or landing within the coordinate step of a vertex is that vertex; a slope whose chain segment has no
    length breaks the slope's contract.
    """
    s = connect_session(rules_text=rules_text, case=CONNECT_CASES[0])
    for x in s.model.slopes.values():
        for i, j in zip(x.breaks[:-1], x.breaks[1:], strict=True):
            assert not np.all(x.coords[i : j + 1, :2] == x.coords[i, :2]), x.id
    x = next(iter(s.model.slopes.values()))
    twice = np.vstack((x.coords[:1], x.coords))
    with pytest.raises(ContractError):
        replace(
            x, coords=twice, breaks=(0, 1, *(k + 1 for k in x.breaks[1:])), nodes=(x.nodes[0], "n_extra", *x.nodes[1:])
        )


def test_ski_arlberg_and_kappl_load_with_every_free_end_on_its_own_chain_once(rules_text: str) -> None:
    """Regression: loading Ski Arlberg and Kappl crashed when a free run end landed on a node its own slope holds.

    A free end never lands on its own slope or on its own place, so every slope joins distinct nodes in turn.
    """
    s = connect_session(rules_text=rules_text, case=CONNECT_CASES[1])
    assert s.model.slopes
    for x in s.model.slopes.values():
        assert all(a != b for a, b in zip(x.nodes[:-1], x.nodes[1:], strict=True)), x.id


def test_a_sites_measures_depend_on_the_station_alone_never_on_the_stations_measured_with_it() -> None:
    # Regression: every site of a batch was read at the batch's mean latitude, so a station's steepest ground, relief
    # and rock changed with the stations measured beside it; a singleton and a batch now give the same site.
    win = load_window(name="hochzeiger")
    b = win.bounds()
    here = np.asarray([[(b.west + b.east) / 2, (b.south + b.north) / 2]])
    far = here + np.asarray([[0.0, 5.0]])  # no terrain there, but a latitude that moved the batch's mean
    z = elevation(window=win, lon=here[:, 0], lat=here[:, 1])
    alone = site_measures(window=win, lonlat=here, z=z, radius=150.0, rock_grade=100.0)
    both = np.vstack((here, far))
    batch = site_measures(window=win, lonlat=both, z=np.append(z, 2000.0), radius=150.0, rock_grade=100.0)
    for measure in SiteMeasure:
        assert alone.of(measure=measure).item(0) == batch.of(measure=measure).item(0), measure
    assert alone.rock.item(0) == batch.rock.item(0)
    assert np.isnan(batch.of(measure=SiteMeasure.STEEPEST).item(1))  # unloaded ground stays unknown
