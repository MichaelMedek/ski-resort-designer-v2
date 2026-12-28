# Copyright (c) 2026 Michael Medek
"""The must-join pairs on the local data build and the cached DEM, in the default suite, and the chain search.

A lasso around a named top station of each resort makes them one network a skier crosses both ways by skiing, walking
and riding lifts up, never down. A missing data build or DEM fails the test; it is never skipped.
"""

import time
from dataclasses import dataclass
from itertools import permutations
from typing import assert_never

import numpy as np
import pytest
from backtest import (
    CONNECT_CASES,
    ConnectCase,
    call,
    connect_areas,
    connect_case,
    connect_session,
    jittered_lasso,
    proposed_shared_pistes,
    session_for,
    tops_and_lasso,
)
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from sets import area_json, area_window, index
from test_graph import rejoined_slopes
from test_propose import hand_ctx, lasso_of, lifts_without_own_way_down, pair_session

from skicore.api import Session
from skicore.connect import (
    ChainSearch,
    SystemEdges,
    SystemOrder,
    components,
    measured_pairs,
    stations,
    systems_of,
)
from skicore.constants import CONNECT_ROUNDS_MAX, COORD_STEP_M, STEEP_SHORT_M, VALID_CONNECT_SEEDS
from skicore.fields import PLAN_VALUES, STEPS, lasso_fits
from skicore.geo import F64, LocalFrame, frame_for
from skicore.glide import can_glide
from skicore.graph import build_graph, skiable_labels
from skicore.jsonvalue import json_arr, json_num, json_obj, json_str
from skicore.kinds import GENERATABLE, TWO_WAY_JOIN, LiftType, Outcome, RefusalReason, RunClass, StationRole
from skicore.model import Slope
from skicore.patterns import is_black
from skicore.pistes import FrameGround, PisteGauge, design_belts, run_belts, run_half, shared_pistes
from skicore.polyline import cumulative_length, mean_deviation, points_to_polyline
from skicore.propose import PREFERRED_TYPES, Proposal, horizon
from skicore.route_plan import plan
from skicore.rules import load_rules
from skicore.terrain import CELL_NS_M, DemRect, DemWindow, elevation


@pytest.mark.timeout(1800)
def test_a_lasso_between_two_top_stations_joins_every_pair_by_slopes(rules_text: str) -> None:
    """Owner rule: the must-join pairs join by lifts with their own slopes, never by the two-way lifts ridden down.

    A skier crosses each both ways on blue and red: black serves only as a further slope, never as the only way across.
    """
    for case in CONNECT_CASES:
        pair = connect_case(rules_text=rules_text, case=case, seed=None)
        assert pair["joined"], case
        assert not pair["ridden_down"], case
        assert pair["shared_pistes"] == 0, case
        assert pair["short_runs"] == 0, case  # no piece shorter than the short window
        crossed = pair["crossed"]
        assert isinstance(crossed, str), case
        assert not is_black(run_class=RunClass(crossed)), case


@pytest.mark.slow
@pytest.mark.timeout(5400)
def test_every_pair_joins_within_bounded_route_rounds_on_every_jittered_lasso(rules_text: str) -> None:
    """Regression: a 13 m shift of the Ischgl-Scuol lasso took its connect from 6 route rounds to 99.

    Every run not routed yet ranked as the best a run can be, so on a plateau of joins of equally many lifts the search
    routed alternative after alternative as each routed run turned out worse; now an unrouted run ranks as the worst.
    """
    for case in CONNECT_CASES:
        for seed in range(VALID_CONNECT_SEEDS):
            pair = connect_case(rules_text=rules_text, case=case, seed=seed)
            assert pair["joined"], (case, seed)
            assert not pair["ridden_down"], (case, seed)
            assert pair["shared_pistes"] == 0, (case, seed)
            assert pair["rounds"] <= CONNECT_ROUNDS_MAX, (case, seed, pair["rounds"])
            # Every test connection but the Zugspitze to Ehrwald joins by built blue and red slopes, on every lasso.
            crossed = pair["crossed"]
            assert isinstance(crossed, str), (case, seed)
            assert not is_black(run_class=RunClass(crossed)), (case, seed)


def test_a_jittered_arlberg_kappl_join_braids_with_no_piste_of_the_design(rules_text: str) -> None:
    """Regression: on the seed-2 lasso a new run braided with a real run below the new Kappl gondola top.

    Two overlaps of 116 m and 118 m, parted for about 75 m, each passed alone under the short window and its ends were
    taken at vertices 31 m apart; summed and exact, the braid is one piste and the run ends where it meets the other.
    """
    pair = connect_case(rules_text=rules_text, case=CONNECT_CASES[1], seed=2)
    assert pair["joined"]
    assert pair["shared_pistes"] == 0


def test_a_jittered_see_serfaus_join_keeps_no_run_beside_a_piste_of_the_design(rules_text: str) -> None:
    """Regression (owner rule, strict): on the seed-2 lasso a red ran 146 m beside Furglerblick and its own junction.

    Furglerblick lies uphill of it there, so no crossing to it holds and the run was kept whole beside it. Now a run
    that is one piste with another along its approach to its junction too meets the other where that stretch begins,
    a run no crossing joins is left out, and a join that then fails is none, so the search takes the next chain.
    """
    pair = connect_case(rules_text=rules_text, case=CONNECT_CASES[2], seed=2)
    assert pair["joined"]
    assert not pair["ridden_down"]
    assert pair["shared_pistes"] == 0


def test_a_jittered_ischgl_scuol_join_meets_a_piste_at_its_end_node_and_never_at_a_run_of_its_own(
    rules_text: str,
) -> None:
    """Regression: on the seed-2 lasso a meet node snapped onto the run's own end, a slope from a node to itself.

    A meet or part node within the merge distance of an end of the kept piste is that end's node, a point that is the
    run's own end leaves its stretch no line and is skipped, and a station move that would make two runs one piste
    does not hold, so the join builds, crossed on red, with one run per piste.
    """
    pair = connect_case(rules_text=rules_text, case=CONNECT_CASES[0], seed=2)
    assert pair["joined"]
    assert not pair["ridden_down"]
    assert pair["crossed"] == RunClass.RED.value
    assert pair["shared_pistes"] == 0


def test_every_run_of_the_jittered_ischgl_scuol_join_starts_and_ends_on_its_own_nodes(rules_text: str) -> None:
    """Regression: on the seed-2 lasso a run started at meet node p1:m1, 4.7 km from the first point of its line.

    The join drops the merge nodes no run uses any more, and numbering new ones by their count then named a new meet
    node like a kept one; accepting built a slope whose first vertex lay kilometres from its node. A merge node now
    takes a number no kept one holds, and the lasso tools hand out no run off its nodes.
    """
    case = CONNECT_CASES[0]
    s = connect_session(rules_text=rules_text, case=case)
    _, base = tops_and_lasso(s=s, case=case)
    jittered = [[float(lon), float(lat)] for lon, lat in jittered_lasso(lasso=base, pad=case.pad_deg, seed=2)]
    call(s=s, method="connect", args={"lasso": jittered}, buf=None)
    nodes = {**s.model.nodes, **{k: v for p in s.proposals for k, v in p.nodes.items()}}
    runs = [r for p in s.proposals for r in p.runs]
    assert runs
    for r in runs:
        assert np.array_equal(r.lonlat[0, :2], nodes[r.start].lonlat)
        assert np.array_equal(r.lonlat[-1, :2], nodes[r.end].lonlat)
    new = set(s.model.slopes)
    call(s=s, method="accept", args={"proposal_ids": [p.id for p in s.proposals]}, buf=None)
    built = [(k, x) for k, x in s.model.slopes.items() if k not in new]
    assert built
    for k, x in built:
        ends = np.asarray([s.model.nodes[x.nodes[0]].lonlat, s.model.nodes[x.nodes[-1]].lonlat])
        assert np.array_equal(x.coords[[0, -1], :2], ends), k


def test_a_jittered_ischgl_scuol_join_spends_no_budget_on_joins_crossed_only_on_black(rules_text: str) -> None:
    """Regression: on the seed-0 lasso every join the search built skied across one black run, and it fell back.

    Each join was none, crossed only on black, yet the search built chain after chain over the same black run until
    its budget was spent, and the two-way lifts joined the pair. The black runs of such a join now leave the search at
    once, and the pair joins on slopes a skier crosses both ways on blue and red.
    """
    pair = connect_case(rules_text=rules_text, case=CONNECT_CASES[0], seed=0)
    assert pair["joined"]
    assert not pair["ridden_down"]
    assert pair["crossed"] in {RunClass.BLUE.value, RunClass.RED.value}
    assert pair["rounds"] <= CONNECT_ROUNDS_MAX


@pytest.mark.timeout(900)
def test_the_arlberg_kappl_join_has_one_run_per_line_and_every_lift_its_own_way_down(rules_text: str) -> None:
    """Regression: runs of the join shared their line or braided, crossing up to every bend, and the way down zigzagged.

    Now no run trails a longer one from its start to within the merge distance of its end, every proposed lift is skied
    from its top to its bottom, and no such way leaves a slope to rejoin it farther down.
    """
    case = CONNECT_CASES[1]
    s = connect_session(rules_text=rules_text, case=case)
    _, lasso = tops_and_lasso(s=s, case=case)
    out = call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out
    assert not lifts_without_own_way_down(s=s)
    gap, merge = s.rules.calibration.ext_run_gap_m, s.rules.hubs.merge_m
    trailing = [
        (short, long)
        for p in s.proposals
        for short, long in permutations(p.runs, 2)
        if short.start == long.start and long.run.m.length > short.run.m.length
    ]
    for short, long in trailing:
        end_gap = points_to_polyline(points_xy=short.run.xy[-1:], line_xy=long.run.xy)[0].item(0)
        assert mean_deviation(line_xy=short.run.xy, ref_xy=long.run.xy) > gap or end_gap > merge
    before = set(s.model.lifts)
    call(s=s, method="accept", args={"proposal_ids": [p.id for p in s.proposals]}, buf=None)
    d = s.der()
    classes = {sid: info.run_class for sid, info in d.slopes.items()}
    for lid in set(s.model.lifts) - before:
        lift = s.model.lifts[lid]
        res = plan(graph=d.graph, classes=classes, start=lift.top, end=lift.bottom)
        assert res.kind == Outcome.DONE
        for by in res.value.values():
            for route in by.values():
                assert route is None or not rejoined_slopes(graph=d.graph, edges=route.edges), lift.name


def _chain_search(
    *, edges: SystemEdges, xy: F64, z: F64, between: tuple[NDArray[np.intp], NDArray[np.intp]]
) -> ChainSearch:
    """A search over every join of a start station and an end station, on its own order of the systems."""
    return ChainSearch.ordered(edges=edges, order=SystemOrder.of(edges=edges, xy=xy, z=z), between=between)


def _search(
    *, systems: list[tuple[int, int]], xy: list[tuple[float, float]], z: list[float], tram_only: frozenset[int]
) -> ChainSearch:
    """A search over the systems (bottom, top) from station 0 to the highest station; some only a tram may serve."""
    low = np.asarray([lo for lo, _ in systems], dtype=np.intp)
    high = np.asarray([hi for _, hi in systems], dtype=np.intp)
    zz = np.asarray(z, dtype=np.float64)
    end = int(np.argmax(zz))
    return _chain_search(
        edges=SystemEdges(
            low=low,
            high=high,
            liftable=np.ones(len(systems), dtype=np.bool_),
            preferred=np.asarray([k not in tram_only for k in range(len(systems))]),
            rarity=np.zeros(len(systems)),
        ),
        xy=np.asarray(xy, dtype=np.float64),
        z=zz,
        between=(np.asarray([0], dtype=np.intp), np.asarray([end], dtype=np.intp)),
    )


def _square() -> ChainSearch:
    """Stations 0 to 3: systems A 0-1, B 1-2, C 0-3 and D 3-1, each the strongest of its groups; only B reaches 2."""
    return _search(
        systems=[(0, 1), (1, 2), (0, 3), (3, 1)],
        xy=[(0.0, 0.0), (0.0, 1000.0), (0.0, 2000.0), (1000.0, 0.0)],
        z=[0.0, 300.0, 600.0, 100.0],
        tram_only=frozenset(),
    )


def _found(*, search: ChainSearch, banned: set[int]) -> tuple[list[int], frozenset[int]] | None:
    found = search.next(banned=banned, liftless=set())
    if found is None:
        return None
    elif isinstance(found, tuple):
        return found[0].systems, found[1]
    else:
        assert_never(found)


def test_two_conflicting_systems_exclude_only_the_chains_that_hold_both() -> None:
    """Regression: a lift in conflict with an earlier lift of its chain took itself out of every later chain."""
    search = _square()
    assert _found(search=search, banned=set()) == ([0, 1], frozenset())
    # The old search banned B for its conflict with A, which left no chain at all.
    assert search.cheapest_of(gone=search.mask_of(systems={1}), no_lift=search.mask_of(systems=set())) is None
    search.forbidden.append(frozenset({0, 1}))
    assert _found(search=search, banned=set()) == ([1, 2, 3], frozenset({0}))


def test_a_lift_excluded_for_a_conflict_keeps_its_run_in_the_search() -> None:
    """Regression: a lift excluded for its conflict with another lift of its chain lost its run down as well.

    Start 0 (300 m) skis A's run to 1 (0 m), B rides to 2, B's run back, C to 3, D's run home. A and B conflict, so A's
    lift is out but not its run; the old search banned it with its run and rode D, C and B: three lifts where two join.
    """
    search = _search(
        systems=[(1, 0), (1, 2), (1, 3), (0, 3)],
        xy=[(0.0, 0.0), (0.0, 1000.0), (0.0, 2000.0), (1000.0, 1000.0)],
        z=[300.0, 0.0, 600.0, 400.0],
        tram_only=frozenset(),
    )
    search.forbidden.append(frozenset({0, 1}))
    found = search.next(banned=set(), liftless=set())
    assert found is not None
    assert (found[0].systems, found[1]) == ([1, 2], frozenset({0}))
    assert 0 in found[0].slopes


def test_a_pair_no_lift_may_serve_still_offers_its_run_down(rules_text: str) -> None:
    """Regression: only station pairs a generated lift could serve offered a run down.

    So slope eligibility hung on the lift type and climb checks of a reverse lift no join would ride.
    """
    s = pair_session(rules_text=rules_text)
    ctx = hand_ctx(s=s, lasso=lasso_of(name="pair", shrink=0.15), n_generated=dict.fromkeys(GENERATABLE, 0))
    st = stations(ctx=ctx, model=s.model, nets=components(ctx=ctx, model=s.model))
    measured = measured_pairs(ctx=ctx, st=st, r=horizon(rules=ctx.rules))
    edges = systems_of(ctx=ctx, st=st, measured=measured, gliding=True)
    tree = cKDTree(st.xy)
    pairs = tree.query_pairs(r=horizon(rules=ctx.rules), output_type="ndarray")
    dz = np.abs(st.z[pairs[:, 0]] - st.z[pairs[:, 1]])
    flat = np.hypot(*(st.xy[pairs[:, 0]] - st.xy[pairs[:, 1]]).T)
    # Every descending pair a gliding run could join is a candidate, whether a lift may serve it or not.
    gliding = int(np.count_nonzero((dz > 0) & can_glide(drop=dz, horizontal=flat, rules=ctx.rules)))
    assert abs(edges.low.size - gliding) <= 0.01 * gliding
    assert bool(np.any(~edges.liftable))
    assert bool(np.all(st.z[edges.high] > st.z[edges.low]))
    assert not bool(np.any(edges.preferred & ~edges.liftable))


def test_the_lines_whose_run_cannot_glide_serve_only_the_two_way_lifts_and_are_measured_once_they_are_needed(
    rules_text: str,
) -> None:
    """Regression: the pairs failing the glide bound were dropped before the two-way graph was built from the rest.

    A line only a gondola ridden down could serve never reached the last resort: the pairs whose run cannot glide are
    exactly those the systems leave out, kept apart for the two-way lifts, and some of them a two-way lift may serve.
    """
    s = pair_session(rules_text=rules_text)
    ctx = hand_ctx(s=s, lasso=lasso_of(name="pair", shrink=0.15), n_generated=dict.fromkeys(GENERATABLE, 0))
    st = stations(ctx=ctx, model=s.model, nets=components(ctx=ctx, model=s.model))
    r = horizon(rules=ctx.rules)
    measured = measured_pairs(ctx=ctx, st=st, r=r)
    systems = systems_of(ctx=ctx, st=st, measured=measured, gliding=True)
    drifts = systems_of(ctx=ctx, st=st, measured=measured, gliding=False)
    tree = cKDTree(st.xy)
    pairs = tree.query_pairs(r=r, output_type="ndarray")
    descending = int(np.count_nonzero(st.z[pairs[:, 0]] != st.z[pairs[:, 1]]))
    assert systems.low.size + drifts.low.size == descending
    kept = set(zip(systems.low.tolist(), systems.high.tolist(), strict=True))
    assert not kept & set(zip(drifts.low.tolist(), drifts.high.tolist(), strict=True))
    assert bool(np.any(drifts.liftable))


def test_the_run_of_a_pair_no_lift_may_serve_joins_only_where_lifts_leave_no_join() -> None:
    """The slope-only runs come last: a join of lifts with their own runs is taken while one exists.

    However many lifts it rides; only without one does a run no lift may serve join, as the run skied back down.
    """
    systems = [(0, 1), (1, 2), (2, 3), (0, 3)]
    z = np.asarray([0.0, 300.0, 600.0, 900.0])
    xy = np.asarray([(0.0, 0.0), (0.0, 1000.0), (0.0, 2000.0), (0.0, 3000.0)], dtype=np.float64)

    def search(*, liftable: list[bool]) -> ChainSearch:
        return _chain_search(
            edges=SystemEdges(
                low=np.asarray([lo for lo, _ in systems], dtype=np.intp),
                high=np.asarray([hi for _, hi in systems], dtype=np.intp),
                liftable=np.asarray(liftable, dtype=np.bool_),
                preferred=np.asarray(liftable, dtype=np.bool_),
                rarity=np.zeros(len(systems)),
            ),
            xy=xy,
            z=z,
            between=(np.asarray([0], dtype=np.intp), np.asarray([3], dtype=np.intp)),
        )

    no_lift = {3}
    found = search(liftable=[True, True, True, False]).next(banned=set(), liftless=no_lift)
    assert found is not None
    assert (found[0].systems, found[0].slopes) == ([0, 1, 2], [])
    found = search(liftable=[True, True, True, False]).next(banned={2}, liftless=no_lift)
    assert found is None
    alone = search(liftable=[False, True, True, True]).next(banned=set(), liftless={0})
    assert alone is not None
    assert alone[0].systems == [3]


def test_a_chain_search_ends_when_every_chain_holds_a_forbidden_combination() -> None:
    search = _square()
    search.forbidden.append(frozenset({0, 1}))
    search.forbidden.append(frozenset({1, 3}))
    assert search.next(banned=set(), liftless=set()) is None


# Stations: 0 the start, 3 the end. A 0-1 hides its weaker sibling W 0-2 (same bottom and sector, lower top), and X
# 4-2 hides W from the other side (same top and sector, lower bottom); B 1-3 and C 2-3 lead on to the end, and A2 0-5
# is the second strongest from station 0, a dead end. W is in view only once A and A2 are out, or one rank deeper.
_XY = [(0.0, 0.0), (0.0, 1000.0), (10.0, 800.0), (5.0, 2000.0), (20.0, -200.0), (-10.0, 900.0)]
_Z = [0.0, 500.0, 400.0, 1000.0, -100.0, 450.0]
_A, _W, _X, _B, _C, _A2 = (0, 1), (0, 2), (4, 2), (1, 3), (2, 3), (0, 5)


def test_a_branch_whose_strongest_systems_join_nothing_stays_in_the_search() -> None:
    """Regression: a branch without a chain among the systems in view was dropped for good.

    So after a failed lift left the strongest systems without a chain, no weaker one was ever tried.
    """
    search = _search(systems=[_A, _W, _X, _B, _C, _A2], xy=_XY, z=_Z, tram_only=frozenset())
    assert _found(search=search, banned=set()) == ([0, 3], frozenset())
    found = search.next(banned={3}, liftless=set())  # B fails: A2 and X stay the strongest, and they join nothing
    assert found is not None
    assert (found[0].systems, found[0].depth) == ([1, 4], 1)


def test_excluding_a_conflicting_strong_system_brings_its_weaker_sibling_into_view() -> None:
    """Regression: only systems out of every chain exposed their groups.

    So a branch that excludes a conflicting strong lift never saw its weaker same-sector sibling, and strongest
    systems that joined nothing ended the search.
    """
    search = _search(systems=[_A, _W, _X, _B, _C], xy=_XY, z=_Z, tram_only=frozenset())
    search.forbidden.append(frozenset({0, 3}))
    found = search.next(banned=set(), liftless=set())
    assert found is not None
    assert (found[0].systems, found[0].depth, found[1]) == ([1, 4], 0, frozenset({0}))
    disconnected = _search(systems=[_A, _W, _X, _C], xy=_XY, z=_Z, tram_only=frozenset())
    found = disconnected.next(banned=set(), liftless=set())
    assert found is not None
    assert (found[0].systems, found[0].depth) == ([1, 3], 1)


def test_a_line_only_a_tram_may_serve_comes_into_view_after_those_a_chairlift_or_gondola_may() -> None:
    """The owner's rule: chairlifts and gondolas first, an aerial tram only where they leave no chain.

    T 0-1 reaches higher than G 0-2 from station 0 in the same sector, and P 3-1 ends lower than T at station 1, so
    T leads its bottom group unless only a tram may serve it; U 1-4 and V 2-4 lead on to the end.
    """
    systems = [(0, 1), (0, 2), (3, 1), (1, 4), (2, 4)]
    xy = [(0.0, 0.0), (0.0, 1000.0), (5.0, 800.0), (5.0, -200.0), (0.0, 3000.0)]
    z = [0.0, 1000.0, 800.0, -100.0, 2000.0]
    found = _search(systems=systems, xy=xy, z=z, tram_only=frozenset({0})).next(banned=set(), liftless=set())
    assert found is not None
    assert found[0].systems == [1, 4]
    assert not found[0].visible.item(0)
    found = _search(systems=systems, xy=xy, z=z, tram_only=frozenset()).next(banned=set(), liftless=set())
    assert found is not None
    assert found[0].visible.item(0)
    # With G gone a tram serves after all: only the tram line still joins the stations.
    found = _search(systems=systems, xy=xy, z=z, tram_only=frozenset({0})).next(banned={1}, liftless=set())
    assert found is not None
    assert found[0].systems == [0, 3]


def test_two_network_nodes_in_one_routing_cell_stay_two_stations(rules_text: str) -> None:
    """Regression: stations were cells, so of two networks' nodes in one cell only one stayed a start or an end."""
    s = pair_session(rules_text=rules_text)
    ctx = hand_ctx(s=s, lasso=lasso_of(name="pair", shrink=0.15), n_generated=dict.fromkeys(GENERATABLE, 0))
    ids = sorted(s.model.nodes)
    xy = ctx.frame.xy_of(lonlat=np.asarray([s.model.nodes[n].lonlat for n in ids], dtype=np.float64))
    cells = ctx.pg.cells_of(xy=xy).tolist()
    first: dict[int, str] = {}
    for n, c in zip(ids, cells, strict=True):
        first.setdefault(c, n)
    shared = [(first[c], n) for n, c in zip(ids, cells, strict=True) if c >= 0 and first[c] != n]
    assert shared, "the fixture holds two nodes in one routing cell"
    a, b = shared[0]
    st = stations(ctx=ctx, model=s.model, nets=[{a}, {b}])
    assert st.of[a] != st.of[b]
    assert st.cells.item(st.of[a]) == st.cells.item(st.of[b])
    assert st.ll[st.of[a]].tolist() == s.model.nodes[a].lonlat.tolist()
    assert st.ll[st.of[b]].tolist() == s.model.nodes[b].lonlat.tolist()


def _arlberg_kappl(*, rules_text: str) -> tuple[Session, tuple[float, float, float, float]]:
    """The Ski Arlberg and Kappl session of the second must-join pair, and its window's bounds."""
    s = connect_session(rules_text=rules_text, case=CONNECT_CASES[1])
    b = s.win().bounds()
    return s, (b.west, b.south, b.east, b.north)


def _refusal(*, s: Session, method: str, lasso: list[list[float]]) -> str:
    out = call(s=s, method=method, args={"lasso": lasso}, buf=None)
    return json_str(value=json_obj(value=out["refused"], where="refused")["reason"], where="reason")


@pytest.mark.timeout(600)
def _square_beyond_one_array(*, s: Session, bounds: tuple[float, float, float, float]) -> list[list[float]]:
    """A box inside the terrain whose skiing graph fits but whose candidate lift lines fill several arrays."""
    w, so, e, n = bounds
    inset = 0.1 * min(e - w, n - so)
    square = [[w + inset, so + inset], [e - inset, so + inset], [e - inset, n - inset], [w + inset, n - inset]]
    corners = np.asarray(square, dtype=np.float64)
    assert lasso_fits(lasso_xy=frame_for(lonlat=corners).xy_of(lonlat=corners), rules=s.rules)
    ctx = hand_ctx(s=s, lasso=square, n_generated=dict.fromkeys(GENERATABLE, 0))
    st = stations(ctx=ctx, model=s.model, nets=components(ctx=ctx, model=s.model))
    longest = max(s.rules.lifts[t].extreme.length[1] for t in GENERATABLE)
    tree = cKDTree(st.xy)
    assert (int(tree.count_neighbors(tree, r=longest)) - len(st.xy)) // 2 * 2 * st.xy.shape[1] > PLAN_VALUES
    return square


@pytest.mark.timeout(600)
def test_only_a_planning_grid_beyond_the_memory_budget_is_refused(rules_text: str) -> None:
    """Regression: a large lasso ran the planner out of memory, the crash screen instead of a refusal.

    Only the planning grid, which cannot be split, refuses a lasso; candidate lift lines beyond one planning array
    are evaluated in chunks, so a lasso whose grid fits is always planned.
    """
    s, (w, so, e, n) = _arlberg_kappl(rules_text=rules_text)
    before = s.state()
    # A square over the terrain whose planning grid holds more cells per side than the whole budget's square root.
    side = 1.5 * np.sqrt(PLAN_VALUES / len(STEPS)) * s.rules.calibration.grid_plan_m
    centre = frame_for(lonlat=np.asarray([[w, so], [e, n]], dtype=np.float64))
    corners = centre.lonlat_of(xy=np.asarray([[-side, -side], [side, -side], [side, side], [-side, side]]) / 2.0)
    huge: list[list[float]] = corners.tolist()
    frame = frame_for(lonlat=np.asarray(huge, dtype=np.float64))
    assert not lasso_fits(lasso_xy=frame.xy_of(lonlat=np.asarray(huge, dtype=np.float64)), rules=s.rules)
    for method in ("connect", "extend"):
        assert _refusal(s=s, method=method, lasso=huge) == RefusalReason.LASSO_TOO_LARGE
        assert s.state() == before
    square = _square_beyond_one_array(s=s, bounds=(w, so, e, n))
    out = call(s=s, method="connect", args={"lasso": square}, buf=None)
    assert "state" in out, out
    assert s.proposals


def test_a_run_skied_alone_joins_where_no_lift_with_its_own_run_could() -> None:
    """Owner finding: a crawling valley gondola where a lift to a higher top and slopes down are the expert design.

    A sits at 500 m, a peak S at 1000 m, B at 0 m; the lifts A-S and B-A fail on their own, only their runs remain.
    A system-only chain has no way from A to B, but the lift B-S with the runs S-A and A-B joins them both ways.
    """
    systems = [(0, 1), (2, 1), (2, 0)]
    z = np.asarray([500.0, 1000.0, 0.0])
    search = _chain_search(
        edges=SystemEdges(
            low=np.asarray([lo for lo, _ in systems], dtype=np.intp),
            high=np.asarray([hi for _, hi in systems], dtype=np.intp),
            liftable=np.ones(len(systems), dtype=np.bool_),
            preferred=np.ones(len(systems), dtype=np.bool_),
            rarity=np.zeros(len(systems)),
        ),
        xy=np.asarray([(0.0, 0.0), (0.0, 1000.0), (1000.0, 0.0)], dtype=np.float64),
        z=z,
        between=(np.asarray([0], dtype=np.intp), np.asarray([2], dtype=np.intp)),
    )
    found = search.next(banned=set(), liftless={0, 2})
    assert found is not None
    assert (found[0].systems, found[0].slopes) == ([1], [0, 2])
    assert search.next(banned={0}, liftless={0, 2}) is None  # without the run S-A no skier gets back to A


def test_a_more_common_lift_decides_between_joins_of_equally_many_lifts() -> None:
    """The rarity of a line, not its vertical, breaks the tie between joins of as many lifts."""
    systems = [(0, 1), (0, 2), (1, 3), (2, 3)]
    z = np.asarray([0.0, 500.0, 450.0, 1000.0])
    xy = np.asarray([(0.0, 0.0), (0.0, 1500.0), (1500.0, 0.0), (1000.0, 2500.0)], dtype=np.float64)
    for rarity, want in (([5.0, 1.0, 5.0, 1.0], [1, 3]), ([1.0, 5.0, 1.0, 5.0], [0, 2])):
        search = _chain_search(
            edges=SystemEdges(
                low=np.asarray([lo for lo, _ in systems], dtype=np.intp),
                high=np.asarray([hi for _, hi in systems], dtype=np.intp),
                liftable=np.ones(len(systems), dtype=np.bool_),
                preferred=np.ones(len(systems), dtype=np.bool_),
                rarity=np.asarray(rarity),
            ),
            xy=xy,
            z=z,
            between=(np.asarray([0], dtype=np.intp), np.asarray([3], dtype=np.intp)),
        )
        found = search.next(banned=set(), liftless=set())
        assert found is not None
        assert found[0].systems == want


def test_a_join_crossed_on_blue_and_red_wins_over_one_that_needs_black_and_a_lift_more_never_does() -> None:
    """Owner rule: of joins of as many lifts, the one a skier crosses on blue and red, black only as a further slope.

    A at 500 m and B at 0 m join over the peak P (systems A-P and B-P, the most common), over Q (A-Q and B-Q) or over
    the shoulder R (A-R, R-Q and B-Q); the run P-B is black, so a join over P that rides B-P up still crosses on blue.
    """
    systems = [(0, 1), (2, 1), (0, 4), (4, 3), (2, 3), (0, 3)]
    z = np.asarray([500.0, 1000.0, 0.0, 1000.0, 600.0])
    xy = np.asarray([(0.0, 0.0), (0.0, 1500.0), (1500.0, 0.0), (1500.0, 1500.0), (750.0, 750.0)], dtype=np.float64)

    def first(*, hard: list[float], banned: set[int]) -> tuple[list[int], list[int]]:
        search = _chain_search(
            edges=SystemEdges(
                low=np.asarray([lo for lo, _ in systems], dtype=np.intp),
                high=np.asarray([hi for _, hi in systems], dtype=np.intp),
                liftable=np.ones(len(systems), dtype=np.bool_),
                preferred=np.ones(len(systems), dtype=np.bool_),
                rarity=np.asarray([1.0, 1.0, 5.0, 5.0, 5.0, 5.0]),
            ),
            xy=xy,
            z=z,
            between=(np.asarray([0], dtype=np.intp), np.asarray([2], dtype=np.intp)),
        )
        search.hard[:] = hard
        found = search.next(banned=banned, liftless=set())
        assert found is not None
        return found[0].systems, found[0].skied

    blue = [0.0] * len(systems)
    black = [float(k == 1) for k in range(len(systems))]
    assert first(hard=blue, banned=set())[0] == [0, 1]
    lifts, skied = first(hard=black, banned=set())
    assert lifts == [1, 5]
    assert 1 not in skied
    # Without A-Q every join crossed on blue rides a lift more than the one over P, so its black run across stands.
    assert first(hard=black, banned={5}) == ([0, 1], [0, 1])


# The two saddles of the place layer between which the Arlberg-Kappl join crosses the crest, the Rossfallscharte.
_SADDLES = ("N\u00f6rdliche Rossfallscharte", "S\u00fcdliche Rossfallscharte")


def _at_place_m(*, s: Session) -> float:
    """How near a station lies to a place to stand at it, m.

    Half the station separation: the farthest any point of a lasso lies from its nearest station of the connect
    lattice.
    """
    return s.rules.calibration.ext_station_sep_m / 2.0


def _crest_m(*, s: Session, saddles: NDArray[np.float64]) -> float:
    """The highest ground of the crest between two saddles, along their line at the DEM's cell size, m."""
    frame = frame_for(lonlat=saddles[:, :2])
    steps = int(np.ceil(float(np.linalg.norm(np.diff(frame.xy_of(lonlat=saddles[:, :2]), axis=0))) / CELL_NS_M))
    line = saddles[0, :2] + np.linspace(0.0, 1.0, steps + 1)[:, None] * (saddles[1, :2] - saddles[0, :2])
    return float(np.max(elevation(window=s.win(), lon=line[:, 0], lat=line[:, 1])))


def _saddles(*, case: ConnectCase) -> NDArray[np.float64]:
    """The Rossfallscharte saddles (lon, lat, ele) of the place layer of a case's two resorts, each once."""
    found: dict[str, list[float]] = {}
    for area in connect_areas(case=case):
        for row in json_arr(value=json_obj(value=area, where="area")["places"], where="places"):
            name, kind, lon, lat, ele = json_arr(value=row, where="place")
            named = json_str(value=name, where="name") in _SADDLES and json_str(value=kind, where="kind") == "saddle"
            if named:
                found[json_str(value=name, where="name")] = [json_num(value=v, where="place") for v in (lon, lat, ele)]
            elif not named:
                pass  # another place of the layer
            else:
                assert_never(named)
    assert sorted(found) == sorted(_SADDLES), found
    return np.asarray([found[n] for n in _SADDLES], dtype=np.float64)


# The exact lasso the app sends for the Arlberg-Kappl showcase, its corners rounded to the screen pixels clicked.
_BROWSER_LASSO = (
    (10.267209201823732, 47.07470071189033),
    (10.34849708978561, 47.07464158934704),
    (10.348502143582039, 47.12101304605204),
    (10.267181482422927, 47.12102917299532),
)
# The lassos the owner's review checks: the app's, the case's own, its validation seeds and the seeds that failed.
_SADDLE_LASSOS = ("browser", "own", *(f"seed {k}" for k in (*range(VALID_CONNECT_SEEDS), 13, 15, 28)))


def _review_lasso(*, s: Session, which: str) -> list[list[float]]:
    """One of the review lassos of the Arlberg-Kappl case."""
    case = CONNECT_CASES[1]
    _, lasso = tops_and_lasso(s=s, case=case)
    if which == "browser":
        return [[lon, lat] for lon, lat in _BROWSER_LASSO]
    elif which == "own":
        return [[float(lon), float(lat)] for lon, lat in lasso]
    elif which.startswith("seed "):
        seed = int(which.removeprefix("seed "))
        return [[float(lon), float(lat)] for lon, lat in jittered_lasso(lasso=lasso, pad=case.pad_deg, seed=seed)]
    else:
        msg = f"unreachable: unknown review lasso {which!r}"
        raise ValueError(msg)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("which", _SADDLE_LASSOS)
def test_the_arlberg_kappl_join_tops_out_at_the_saddle_where_its_runs_part(rules_text: str, which: str) -> None:
    """Regression (owner rules): lifts of the 3-lift join climbed to peaks the join does not need.

    A lift climbed to the crest below the Vordere Rendlspitze with a long run along its flank, and both gondolas then
    climbed to the Riffelspitze, whose runs ran down together to the Rossfallscharte before they parted east and west.
    Of the joins of equally many lifts the easiest and then the shortest is the join, and each new top sits where its
    runs split, so on every review lasso every new top stands at the Rossfallscharte, between its northern and its
    southern saddle and no higher than the crest between them, and the resorts stay one network both ways.
    """
    case = CONNECT_CASES[1]
    s = connect_session(rules_text=rules_text, case=case)
    tops, _ = tops_and_lasso(s=s, case=case)
    out = call(s=s, method="connect", args={"lasso": _review_lasso(s=s, which=which)}, buf=None)
    assert "state" in out
    new_tops = np.asarray([x.geo.top for p in s.proposals for x in p.lifts if x.top in p.nodes], dtype=np.float64)
    assert new_tops.size
    assert not any(p.ridden_down for p in s.proposals)
    saddles = _saddles(case=case)
    frame = frame_for(lonlat=np.vstack([new_tops[:, :2], saddles[:, :2]]))
    off, _ = points_to_polyline(
        points_xy=frame.xy_of(lonlat=new_tops[:, :2]), line_xy=frame.xy_of(lonlat=saddles[:, :2])
    )
    assert float(np.max(off)) <= _at_place_m(s=s), new_tops
    assert float(np.max(new_tops[:, 2])) <= _crest_m(s=s, saddles=saddles) + s.rules.hubs.level_eps_m, new_tops
    call(s=s, method="accept", args={"proposal_ids": [p.id for p in s.proposals]}, buf=None)
    g = build_graph(model=s.model, window=s.win(), rules=s.rules)
    labels = skiable_labels(graph=g)
    assert labels[g.index(node_id=tops[0])] == labels[g.index(node_id=tops[1])]


@pytest.mark.timeout(900)
def test_a_station_moved_to_where_its_runs_meet_never_turns_a_gondola_into_a_tram(rules_text: str) -> None:
    """Regression (owner rule): on Ischgl's own lasso a bottom moved up to where its runs meet made a gondola a tram.

    An aerial tram serves only where neither a chairlift nor a gondola can; a move that would make one steps back
    towards the station until a gondola or chairlift serves the line, so every lift stays one and every new bottom
    is where the join's arriving runs end.
    """
    case = CONNECT_CASES[0]
    s = connect_session(rules_text=rules_text, case=case)
    _, lasso = tops_and_lasso(s=s, case=case)
    out = call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out
    lifts = [x for p in s.proposals for x in p.lifts]
    assert lifts
    assert all(x.geo.lift_type in PREFERRED_TYPES for x in lifts)
    ends = {r.end for p in s.proposals for r in p.runs}
    assert all(x.bottom in ends for p in s.proposals for x in p.lifts if x.bottom in p.nodes)


# The exact lasso the app sends for the See-Serfaus showcase, and the Furgler top its approved join climbs to.
_SEE_BROWSER_LASSO = (
    (10.484355761962348, 47.00008316770109),
    (10.533200397098454, 47.00008328797102),
    (10.53321342243754, 47.07684119847784),
    (10.484320912364893, 47.076891773324405),
)
_FURGLER_TOP = (10.5112, 47.0401)


@pytest.mark.timeout(900)
def test_the_see_serfaus_join_of_the_browser_lasso_keeps_its_approved_shape_without_a_braid(rules_text: str) -> None:
    """Regression (owner finding): on the app's lasso the join grew a tangle of runs splitting and rejoining at its top.

    The approved join climbs to the Furgler from both sides, a gondola from See below it and one from Serfaus above
    it, and its runs are distinct pistes: no two share a belt and none is a piece shorter than the short window.
    """
    case = CONNECT_CASES[2]
    s = connect_session(rules_text=rules_text, case=case)
    lasso = [[lon, lat] for lon, lat in _SEE_BROWSER_LASSO]
    out = call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out
    lifts = [x for p in s.proposals for x in p.lifts]
    assert len(lifts) == len(case.ends)
    assert all(x.geo.lift_type in PREFERRED_TYPES for x in lifts)
    top = np.asarray([_FURGLER_TOP], dtype=np.float64)
    tops = np.asarray([x.geo.top[:2] for x in lifts], dtype=np.float64)
    frame = frame_for(lonlat=np.vstack([tops, top]))
    assert float(np.max(np.linalg.norm(frame.xy_of(lonlat=tops) - frame.xy_of(lonlat=top), axis=1))) <= _at_place_m(s=s)
    sides = {bool(x.geo.bottom[1] < _FURGLER_TOP[1]) for x in lifts}
    assert sides == {True, False}
    _no_braid(s=s, lasso=lasso)
    # Owner finding: lifts ending close together share one station, so both gondolas top out at one Furgler station,
    # in the proposal and in the design once accepted.
    assert len({x.top for x in lifts}) == 1, [x.top for x in lifts]
    before = set(s.model.lifts)
    call(s=s, method="accept", args={"proposal_ids": [p.id for p in s.proposals]}, buf=None)
    assert len({s.model.lifts[k].top for k in set(s.model.lifts) - before}) == 1


def _no_braid(*, s: Session, lasso: list[list[float]]) -> None:
    """Assert that the proposed runs are distinct pistes: no two share a belt, none is shorter than the short window."""
    runs = [r for p in s.proposals for r in p.runs]
    assert all(r.run.m.length >= STEEP_SHORT_M for r in runs), [round(r.run.m.length) for r in runs]
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    design = design_belts(model=s.model, window=s.win(), rules=s.rules, cache=s.cache, frame=frame)
    belts = run_belts(runs=runs, rules=s.rules, frame=frame)
    merge = s.rules.hubs.merge_m
    gauge = PisteGauge(merge=merge, eps=s.rules.hubs.level_eps_m, ground=FrameGround(window=s.win(), frame=frame))
    assert shared_pistes(belts=belts, design=design, gauge=gauge) == 0


# The approved Ischgl-Scuol join on the case's own lasso (lon, lat of bottom and top): from Ischgl's Piz Val Gronda
# side two gondolas climb from one bottom, to the Piz Val Gronda top and to a top shared with the Scuol side, and two
# gondolas climb from one bottom on the Scuol side, to that shared top and to Champatsch.
_ISCHGL_SCUOL_APPROVED = (
    ((10.2929, 46.8718), (10.269, 46.8434)),
    ((10.2929, 46.8718), (10.2677, 46.8784)),
    ((10.2612, 46.9084), (10.2677, 46.8784)),
    ((10.2612, 46.9084), (10.2912, 46.9235)),
)


@pytest.mark.timeout(900)
def test_the_ischgl_scuol_join_keeps_its_approved_shape_without_a_braid(rules_text: str) -> None:
    """Shape guard (owner review): the approved join is four gondolas, each with its own run, two from each bottom.

    Every lift's stations stand where the approved lift's do, one lift each, and its four runs are distinct pistes: no
    braid and no piece shorter than the short window.
    """
    case = CONNECT_CASES[0]
    s = connect_session(rules_text=rules_text, case=case)
    _, lasso = tops_and_lasso(s=s, case=case)
    ring = [[float(lon), float(lat)] for lon, lat in lasso]
    out = call(s=s, method="connect", args={"lasso": ring}, buf=None)
    assert "state" in out
    lifts = [x for p in s.proposals for x in p.lifts]
    assert [x.geo.lift_type for x in lifts] == [LiftType.GONDOLA] * len(_ISCHGL_SCUOL_APPROVED)
    assert len([r for p in s.proposals for r in p.runs]) == len(_ISCHGL_SCUOL_APPROVED)
    approved = np.asarray(_ISCHGL_SCUOL_APPROVED, dtype=np.float64)
    frame = frame_for(lonlat=np.asarray(ring, dtype=np.float64))
    want = frame.xy_of(lonlat=approved.reshape(-1, 2)).reshape(-1, 4)
    got = np.asarray(
        [frame.xy_of(lonlat=np.asarray([x.geo.bottom[:2], x.geo.top[:2]], dtype=np.float64)).ravel() for x in lifts]
    )
    off = np.maximum(
        np.linalg.norm(got[:, None, :2] - want[None, :, :2], axis=2),
        np.linalg.norm(got[:, None, 2:] - want[None, :, 2:], axis=2),
    )
    at = off <= _at_place_m(s=s)
    assert bool(np.all(at.any(axis=0)) and np.all(at.any(axis=1))), np.round(off)
    _no_braid(s=s, lasso=ring)


def _overlap_end(
    *, a: tuple[NDArray[np.float64], NDArray[np.float64]], b: tuple[NDArray[np.float64], NDArray[np.float64]]
) -> float:
    """The arc along line a, from its start on, of its last vertex whose belt still overlaps line b's, m."""
    d, _ = points_to_polyline(points_xy=a[0], line_xy=b[0])
    _, k = cKDTree(b[0]).query(a[0])
    apart = np.flatnonzero(d > a[1] + b[1][k])
    arc = cumulative_length(xy=a[0])
    parted = bool(apart.size)
    if parted:
        return float(arc[max(int(apart[0]) - 1, 0)])
    elif not parted:
        return float(arc[-1])
    else:
        assert_never(parted)


def _station_ways(
    *, s: Session, lasso: list[list[float]], at: tuple[str, StationRole]
) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """The proposed runs leaving a top or reaching a bottom, each line and belt half-width oriented away from it."""
    ref, role = at
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    runs = [r for p in s.proposals for r in p.runs]
    if role == StationRole.TOP:
        return [(frame.xy_of(lonlat=r.lonlat), run_half(run=r, rules=s.rules)) for r in runs if r.start == ref]
    elif role == StationRole.BOTTOM:
        return [
            (frame.xy_of(lonlat=r.lonlat)[::-1], run_half(run=r, rules=s.rules)[::-1]) for r in runs if r.end == ref
        ]
    else:
        assert_never(role)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("k", range(len(CONNECT_CASES)))
def test_every_new_station_of_a_must_join_sits_where_its_runs_part_or_meet(rules_text: str, k: int) -> None:
    """Owner rule: every new top moves down to where its runs split and every new bottom up to where its runs meet.

    At every new station that two runs or more leave (top) or reach (bottom), the runs part within the merge distance
    of it: a station farther above its split would leave them running down from it as one piste.
    """
    case = CONNECT_CASES[k]
    s = connect_session(rules_text=rules_text, case=case)
    _, lasso = tops_and_lasso(s=s, case=case)
    ring = [[float(lon), float(lat)] for lon, lat in lasso]
    out = call(s=s, method="connect", args={"lasso": ring}, buf=None)
    assert "state" in out
    stations = {
        (ref, role)
        for p in s.proposals
        for x in p.lifts
        for ref, role in ((x.top, StationRole.TOP), (x.bottom, StationRole.BOTTOM))
        if ref in p.nodes
    }
    ways = {at: _station_ways(s=s, lasso=ring, at=at) for at in sorted(stations)}
    parting = {at: w for at, w in ways.items() if len(w) >= 2}
    assert parting
    splits = {at: min(_overlap_end(a=a, b=b) for a, b in permutations(w, 2)) for at, w in parting.items()}
    assert max(splits.values()) <= s.rules.hubs.merge_m, splits


def _nodes_moved(*, s: Session, frame: LocalFrame, props: list[Proposal]) -> list[tuple[str, float]]:
    """The proposals' nodes no node of the accepted design stands at, each with the distance to the nearest one, m."""
    own = {n: v.lonlat for p in props for n, v in p.nodes.items()}
    refs = sorted(own)
    at = frame.xy_of(lonlat=np.asarray([own[n] for n in refs], dtype=np.float64))
    near = cKDTree(frame.xy_of(lonlat=s.model.lonlats(ids=sorted(s.model.nodes)))).query(at)[0]
    gap: list[float] = np.asarray(near, dtype=np.float64).tolist()
    return [(n, round(d, 1)) for n, d in zip(refs, gap, strict=True) if d > COORD_STEP_M]


def _runs_led_elsewhere(*, s: Session, frame: LocalFrame, props: list[Proposal], before: set[str]) -> list[float]:
    """The proposals' runs no accepted slope lies on, each with how far the line nearest it strays from it, m.

    Owner rule (slopes that meet share a node): accept leads an accepted run through a node it shares with a slope of
    the design it passes close beside, by at most the merge distance; that alone may move it.
    """
    new = sorted(set(s.model.slopes) - before)
    design = {n for k, x in s.model.slopes.items() if k in before for n in x.nodes}
    runs = [r.lonlat for p in props for r in p.runs]
    assert len(new) == len(runs)
    apart = [min(_strays_m(s=s, frame=frame, slope=s.model.slopes[k], run=r, met=design) for k in new) for r in runs]
    return [round(d, 1) for d in apart if d > COORD_STEP_M]


def _strays_m(*, s: Session, frame: LocalFrame, slope: Slope, run: NDArray[np.float64], met: set[str]) -> float:
    """How far a slope strays from a run, m: beyond the merge distance at a node a meeting led it to, else at all."""
    merge = s.rules.hubs.merge_m
    xs, xr = frame.xy_of(lonlat=slope.coords[:, :2]), frame.xy_of(lonlat=run[:, :2])
    at = np.zeros(len(xs), dtype=np.bool_)
    at[[b for b, n in zip(slope.breaks[1:-1], slope.nodes[1:-1], strict=True) if n in met]] = True
    ds, _ = points_to_polyline(points_xy=xs, line_xy=xr)
    dr, _ = points_to_polyline(points_xy=xr, line_xy=xs)
    beside = np.zeros(len(xr), dtype=np.bool_)
    for p in xs[at]:
        beside |= np.hypot(*(xr - p).T) <= merge
    strays = np.concatenate((ds[~at], ds[at] - merge, dr[~beside], np.zeros(1)))
    return float(np.max(strays))


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("k", range(len(CONNECT_CASES)))
def test_accepting_a_must_join_lands_no_node_of_it_elsewhere_and_leads_none_of_its_lines_elsewhere(
    rules_text: str, k: int
) -> None:
    """Regression: accept landed new Connect stations and merge nodes beside a slope onto its line, moving them.

    Every node a join makes stands where accept's landing and crossing leave it: after accepting the join a node of the
    design still stands at every node of it, and every run of it is the line of one accepted slope, never led elsewhere
    but through a node it shares with a slope of the design it passes close beside (owner rule: slopes that meet share
    a node), by at most the merge distance.
    """
    case = CONNECT_CASES[k]
    s = connect_session(rules_text=rules_text, case=case)
    _, lasso = tops_and_lasso(s=s, case=case)
    ring = [[float(lon), float(lat)] for lon, lat in lasso]
    out = call(s=s, method="connect", args={"lasso": ring}, buf=None)
    assert "state" in out
    props = list(s.proposals)
    before = set(s.model.slopes)
    call(s=s, method="accept", args={"proposal_ids": [p.id for p in props]}, buf=None)
    frame = frame_for(lonlat=np.asarray(ring, dtype=np.float64))
    moved = _nodes_moved(s=s, frame=frame, props=props)
    assert not moved, moved
    led = _runs_led_elsewhere(s=s, frame=frame, props=props, before=before)
    assert not led, led


@pytest.mark.timeout(900)
def test_lifts_of_a_join_ending_close_together_share_one_station(rules_text: str) -> None:
    """Regression (owner rule): lifts ending close together share one station.

    On the Ischgl-Scuol lasso of seed 28 two lifts of the join topped out one lattice step apart, a short walk between
    them; the later one's top moves onto the earlier one's, so no two stations of the join's lifts lie within the link
    distance of each other and the two lifts share their top.
    """
    case = CONNECT_CASES[0]
    s = connect_session(rules_text=rules_text, case=case)
    _, lasso = tops_and_lasso(s=s, case=case)
    ring = [[float(lon), float(lat)] for lon, lat in jittered_lasso(lasso=lasso, pad=case.pad_deg, seed=28)]
    out = call(s=s, method="connect", args={"lasso": ring}, buf=None)
    assert "state" in out
    lifts = [x for p in s.proposals for x in p.lifts]
    ends = {ref: end[:2] for x in lifts for ref, end in ((x.bottom, x.geo.bottom), (x.top, x.geo.top))}
    frame = frame_for(lonlat=np.asarray(ring, dtype=np.float64))
    xy = frame.xy_of(lonlat=np.asarray(list(ends.values()), dtype=np.float64))
    gaps = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)[np.triu_indices(len(ends), k=1)]
    assert float(np.min(gaps)) > s.rules.hubs.link_m, sorted(np.round(gaps))
    tops = [x.top for x in lifts]
    assert len(set(tops)) < len(tops), tops


# The terrain the app loads for the Arlberg-Kappl showcase: Ski Arlberg's box, then Kappl's parts beside it.
_BROWSER_RECTS = ((2124, 9964, 496, 570), (2451, 10534, 169, 154), (2620, 10411, 64, 277))


def _proposal_key(*, s: Session) -> list[tuple[str, bytes]]:
    """Every run and lift of a session's proposals as its kind and exact geometry."""
    runs = [("run", np.asarray(r.lonlat).tobytes()) for p in s.proposals for r in p.runs]
    lifts = [("lift", np.asarray([x.geo.bottom, x.geo.top]).tobytes()) for p in s.proposals for x in p.lifts]
    return runs + lifts


@pytest.mark.timeout(900)
def test_a_connect_does_not_depend_on_the_terrain_loaded_beyond_its_lasso(rules_text: str) -> None:
    """Regression (owner finding): the browser and CPython seemed to join Arlberg and Kappl over different tops.

    Everything Connect builds lies inside the lasso, so the same lasso on the app's mosaic of three rectangles and on
    one rectangle over both resorts gives the identical proposal.
    """
    case = CONNECT_CASES[1]
    lasso = [[lon, lat] for lon, lat in _BROWSER_LASSO]
    whole = connect_session(rules_text=rules_text, case=case)
    out = call(s=whole, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out
    one = whole.win().rects[0]
    mosaic = DemWindow(
        rects=tuple(
            DemRect(
                values=np.ascontiguousarray(
                    one.values[row0 - one.row0 : row0 - one.row0 + rows, col0 - one.col0 : col0 - one.col0 + cols]
                ),
                row0=row0,
                col0=col0,
            )
            for row0, col0, rows, cols in _BROWSER_RECTS
        )
    )
    tiled = session_for(rules_text=rules_text, areas=connect_areas(case=case), win=mosaic)
    out = call(s=tiled, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out
    assert _proposal_key(s=tiled) == _proposal_key(s=whole)


def test_the_arlberg_kappl_join_holds_no_two_runs_side_by_side_and_tops_out_where_its_pistes_part(
    rules_text: str,
) -> None:
    """Owner finding: two runs of the join ran side by side as one piste, touching and braiding, down to two stations.

    Two runs whose built belts overlap longer than the short window anywhere along them are one piste, never two
    pistes side by side. Owner rule: a new top sits where its runs split, so the shared piste above the split belongs
    to no lift and goes, and the runs leave the new top as distinct pistes, at least two of them.
    """
    case = CONNECT_CASES[1]
    s = connect_session(rules_text=rules_text, case=case)
    _, lasso = tops_and_lasso(s=s, case=case)
    out = call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    runs = [r for p in s.proposals for r in p.runs]
    design = design_belts(model=s.model, window=s.win(), rules=s.rules, cache=s.cache, frame=frame)
    belts = run_belts(runs=runs, rules=s.rules, frame=frame)
    merge = s.rules.hubs.merge_m
    gauge = PisteGauge(merge=merge, eps=s.rules.hubs.level_eps_m, ground=FrameGround(window=s.win(), frame=frame))
    assert shared_pistes(belts=belts, design=design, gauge=gauge) == 0
    new_tops = {x.top for p in s.proposals for x in p.lifts if x.top in p.nodes}
    assert new_tops
    for top in new_tops:
        assert sum(r.start == top for r in runs) >= 2, top


def test_runs_side_by_side_anywhere_are_one_piste_and_a_branch_or_a_fan_from_one_top_two(rules_text: str) -> None:
    """Two runs whose belts overlap beyond the short window anywhere along them are one piste; a branch is two.

    A run doubled beside a run from its start, or meeting it mid-way and running beside it, is one piste; a run
    branching off it where they part near its end, or fanning out from the same top, is two.
    """
    hubs = load_rules(text=rules_text).hubs
    flat = PisteGauge(merge=hubs.merge_m, eps=hubs.level_eps_m, ground=_Ground(hill=0.0))
    line = np.column_stack((np.zeros(41), -np.linspace(0.0, 1000.0, 41)))
    half = np.full(41, 15.0)
    away = np.concatenate((np.zeros(30), np.linspace(0.0, 400.0, 11)))[:, None] * [1.0, 0.0]
    beside = line + np.asarray([10.0, 0.0]) + away
    branch = (line + away)[29:]
    side = np.abs(np.linspace(-1.0, 1.0, 41))[:, None] * [300.0, 0.0]
    mid_way = line + np.asarray([10.0, 0.0]) + np.maximum(side - 120.0, 0.0)
    fan = line + np.linspace(0.0, 400.0, 41)[:, None] * [1.0, 0.0]
    assert shared_pistes(belts=[(line, half), (beside, half)], design=[], gauge=flat) == 1
    assert shared_pistes(belts=[(line, half), (branch, half[29:])], design=[], gauge=flat) == 0
    assert shared_pistes(belts=[(line, half)], design=[(mid_way, half)], gauge=flat) == 1
    assert shared_pistes(belts=[(line, half), (fan, half)], design=[], gauge=flat) == 0


@dataclass(frozen=True)
class _Ground:
    """Flat ground with a ridge of the given height along x = 0, two cells wide."""

    hill: float

    @property
    def cell_m(self) -> float:
        """A terrain cell's side, m."""
        return 10.0

    def __call__(self, *, xy: NDArray[np.float64]) -> NDArray[np.float64]:
        """The elevation of each point."""
        return np.asarray(self.hill * (np.abs(xy[:, 0]) < self.cell_m), dtype=np.float64)


@pytest.mark.timeout(900)
def test_a_braided_lift_run_whose_branch_the_gates_refuse_keeps_its_lift_a_way_down(rules_text: str) -> None:
    """Review finding: one piste per run deleted a lift's own descent on the Arlberg-Kappl seed-2 lasso.

    The lift's own run braided with an easier run of the join, and the branch back to the lift's bottom failed the run
    gates; ending the run on the easier one left the lift's top no way down to its bottom. A join of one piste per run
    is taken only where every proposed lift still leads from its top to its bottom on skis, and the join joins.
    """
    case = CONNECT_CASES[1]
    s = connect_session(rules_text=rules_text, case=case)
    tops, lasso = tops_and_lasso(s=s, case=case)
    jittered = [[float(lon), float(lat)] for lon, lat in jittered_lasso(lasso=lasso, pad=case.pad_deg, seed=2)]
    out = call(s=s, method="connect", args={"lasso": jittered}, buf=None)
    assert "state" in out
    assert not lifts_without_own_way_down(s=s)
    frame = frame_for(lonlat=np.asarray(jittered, dtype=np.float64))
    gauge = PisteGauge(
        merge=s.rules.hubs.merge_m, eps=s.rules.hubs.level_eps_m, ground=FrameGround(window=s.win(), frame=frame)
    )
    belts = run_belts(runs=[r for p in s.proposals for r in p.runs], rules=s.rules, frame=frame)
    design = design_belts(model=s.model, window=s.win(), rules=s.rules, cache=s.cache, frame=frame)
    assert shared_pistes(belts=belts, design=design, gauge=gauge) == 0
    call(s=s, method="accept", args={"proposal_ids": [p.id for p in s.proposals]}, buf=None)
    g = build_graph(model=s.model, window=s.win(), rules=s.rules)
    labels = skiable_labels(graph=g)
    assert labels[g.index(node_id=tops[0])] == labels[g.index(node_id=tops[1])]


def test_two_runs_that_braid_a_few_metres_apart_are_one_piste_unless_they_part_around_a_hill(rules_text: str) -> None:
    """Owner finding: two generated runs split and rejoin a few metres apart, crossing each other, on one route.

    Overlaps each shorter than the short window, parted for less than it, are one braid summed from first contact to
    last, and so one piste; the same partings around a hill higher than the terrain's noise are two routes. Two runs
    running into one end side by side for longer than the short window are one piste too, measured between vertices.
    """
    hubs = load_rules(text=rules_text).hubs
    flat = PisteGauge(merge=hubs.merge_m, eps=hubs.level_eps_m, ground=_Ground(hill=0.0))
    ridge = PisteGauge(merge=hubs.merge_m, eps=hubs.level_eps_m, ground=_Ground(hill=10.0 * hubs.level_eps_m + 1.0))
    y = -np.linspace(0.0, 1000.0, 51)
    line = np.column_stack((np.full(51, -30.0), y))
    half = np.full(51, 15.0)
    # Beside for 90 m, apart across x = 0 for 40 m, beside for 100 m, then apart: neither overlap exceeds the window.
    apart = ((y < -60.0) & (y > -160.0)) | (y < -200.0)
    braid = np.column_stack((-25.0 + 60.0 * apart, y))
    assert shared_pistes(belts=[(line, half), (braid, half)], design=[], gauge=flat) == 1
    assert shared_pistes(belts=[(line, half), (braid, half)], design=[], gauge=ridge) == 0
    # Into the same end over 110 m, its vertices 100 m apart: the stretch is measured between them, not cut at them.
    coarse = line[::5]
    into = np.column_stack((np.concatenate((np.full(9, 300.0), [20.0, 0.0])), coarse[:, 1])) - np.asarray([30.0, 0.0])
    assert shared_pistes(belts=[(coarse, half[::5]), (into, half[::5])], design=[], gauge=flat) == 1


@pytest.mark.slow
@pytest.mark.timeout(900)
def test_a_joined_core_counts_every_lift_of_both_resorts_and_names_them_both(rules_text: str) -> None:
    """Regression (owner): after See and Serfaus Fiss Ladis were joined, the one core bore Serfaus's name alone."""
    case = next(c for c in CONNECT_CASES if "See" in [e[0] for e in c.ends])
    s = connect_session(rules_text=rules_text, case=case)
    before = {g.id: len(g.lifts) for g in s.der().cores}
    assert len(before) == 2  # the two resorts are two cores before the join
    _, lasso = tops_and_lasso(s=s, case=case)
    call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    new = sum(len(p.lifts) for p in s.proposals)
    out = call(s=s, method="accept", args={"proposal_ids": [p.id for p in s.proposals]}, buf=None)
    summary = json_obj(value=json_obj(value=out["state"], where="state")["summary"], where="summary")
    cores = [json_obj(value=c, where="core") for c in json_arr(value=summary["cores"], where="cores")]
    assert [c["name"] for c in cores] == ["Serfaus Fiss Ladis + See"]
    figures = json_obj(value=cores[0]["figures"], where="figures")
    assert figures["n_lifts"] == sum(before.values()) + new == len(s.model.lifts)


@pytest.mark.timeout(900)
def test_a_new_top_of_a_join_opens_further_blue_and_red_runs_each_a_piste_of_its_own(rules_text: str) -> None:
    """With the fewest lifts, the runs vary as much as the terrain offers, blue or red wherever possible.

    The Ski Arlberg and Kappl join is a reference design: its new top at the saddle opens two runs, each a piste of its
    own; a third would share the trunk below the split beyond the short window. No run of it is black, and no run of the
    join lies beside another or a piste of the design. Regression: every slopeline from one top left it along its run.
    """
    case = CONNECT_CASES[1]
    s = connect_session(rules_text=rules_text, case=case)
    _, base = tops_and_lasso(s=s, case=case)
    lasso = [[float(lon), float(lat)] for lon, lat in base]
    call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    tops = {x.top for p in s.proposals for x in p.lifts if x.top in p.nodes}
    runs = [r for p in s.proposals for r in p.runs]
    opened = max(([r for r in runs if r.start == top] for top in tops), key=len)
    assert len(opened) == 2
    assert not any(is_black(run_class=r.run.label) for r in opened)
    assert proposed_shared_pistes(s=s, lasso=[[np.float64(a), np.float64(b)] for a, b in lasso]) == 0


# Zugspitze and Ehrwald: the Zugspitzplatt lies in a bowl that, inside these lassos, rock walls close on every side
# but the lasso's, so no slope comes down from it to Ehrwald. The app's box, one tight round the Zugspitzplatt rim, one
# wide and three shifted west, east and south, each (west, south, east, north).
_ZUGSPITZE_EHRWALD = ("9e8a091097aeb5af7c87b5f53922e3db043a9849", "f0287cd7d10f61a4bdce90120aa9055593b0f55f")
_ZUGSPITZE_LASSOS = (
    (10.915, 47.39, 11.012, 47.462),
    (10.94, 47.40, 10.995, 47.45),
    (10.90, 47.38, 11.03, 47.47),
    (10.905, 47.395, 10.99, 47.46),
    (10.93, 47.39, 11.02, 47.455),
    (10.915, 47.385, 11.005, 47.445),
)
# CHOICE protocol: the CPU seconds one of these connects may take in CPython, which routes every job on one core
# where the browser spreads them over its route workers.
_ZUGSPITZE_CPU_S = 120.0


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("box", _ZUGSPITZE_LASSOS)
def test_no_lasso_round_the_zugspitze_and_ehrwald_ever_proposes_a_slope_between_them(
    rules_text: str, box: tuple[float, float, float, float]
) -> None:
    """Owner rule: from the high Zugspitzplatt nothing comes down by slope across the Zugspitze's rock face to Ehrwald.

    Regression: Connect searched every chain of slopes across the walls before the two-way lifts and never finished.
    Within the bounded search it ends, and its only join is the two-way gondola or tram skiers ride down.
    """
    rows = {r.id: r for r in index()}
    s = session_for(
        rules_text=rules_text,
        areas=[area_json(area_id=i) for i in _ZUGSPITZE_EHRWALD],
        win=area_window(boxes=tuple(rows[i].bbox for i in _ZUGSPITZE_EHRWALD)),
    )
    west, south, east, north = box
    lasso = [[west, south], [east, south], [east, north], [west, north]]
    started = time.process_time()
    out = call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    spent = time.process_time() - started
    proposed = [(p.ridden_down, [str(x.geo.lift_type) for x in p.lifts], len(p.runs)) for p in s.proposals]
    assert "state" in out, (box, out)
    assert proposed, box
    # Hard: a single proposed slope of any join, a join of slopes and uphill lifts, fails at once.
    assert all(ridden and runs == 0 for ridden, _, runs in proposed), (box, proposed)
    assert all(x.geo.lift_type in TWO_WAY_JOIN for p in s.proposals for x in p.lifts), (box, proposed)
    # Owner rule: the way-back check finds no way back for a join without slopes, so each of its lifts rides down.
    assert all(x.rides_down for p in s.proposals for x in p.lifts), (box, proposed)
    assert spent <= _ZUGSPITZE_CPU_S, (box, spent, proposed)
