# Copyright (c) 2026 Michael Medek
"""The must-join pairs on the local data build and the cached DEM, in the default suite, and the chain search.

A lasso around a named top station of each resort makes them one network a skier crosses both ways by skiing, walking
and riding lifts up, never down. A missing data build or DEM fails the test; it is never skipped.
"""

from dataclasses import dataclass
from itertools import permutations
from typing import assert_never

import numpy as np
import pytest
from backtest import (
    CONNECT_CASES,
    CONNECT_ROUNDS_MAX,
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
    all_system_edges,
    components,
    stations,
)
from skicore.constants import STEEP_SHORT_M, VALID_CONNECT_SEEDS
from skicore.fields import PLAN_VALUES, STEPS, lasso_fits
from skicore.geo import frame_for
from skicore.glide import can_glide
from skicore.graph import build_graph, skiable_labels
from skicore.jsonvalue import json_arr, json_obj, json_str
from skicore.kinds import GENERATABLE, Outcome, RefusalReason, RunClass
from skicore.patterns import is_black
from skicore.pistes import FrameGround, PisteGauge, design_belts, run_belts, shared_pistes
from skicore.polyline import mean_deviation, points_to_polyline
from skicore.propose import PREFERRED_TYPES, horizon
from skicore.route_plan import plan
from skicore.rules import load_rules
from skicore.terrain import DemRect, DemWindow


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


def test_a_jittered_arlberg_kappl_join_braids_with_no_piste_of_the_design(rules_text: str) -> None:
    """Regression: on the seed-2 lasso a new run braided with a real run below the new Kappl gondola top.

    Two overlaps of 116 m and 118 m, parted for about 75 m, each passed alone under the short window and its ends were
    taken at vertices 31 m apart; summed and exact, the braid is one piste and the run ends where it meets the other.
    """
    pair = connect_case(rules_text=rules_text, case=CONNECT_CASES[1], seed=2)
    assert pair["joined"]
    assert pair["shared_pistes"] == 0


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


def _search(
    *, systems: list[tuple[int, int]], xy: list[tuple[float, float]], z: list[float], tram_only: frozenset[int]
) -> ChainSearch:
    """A search over the systems (bottom, top) from station 0 to the highest station; some only a tram may serve."""
    low = np.asarray([lo for lo, _ in systems], dtype=np.intp)
    high = np.asarray([hi for _, hi in systems], dtype=np.intp)
    zz = np.asarray(z, dtype=np.float64)
    end = int(np.argmax(zz))
    return ChainSearch.of(
        edges=SystemEdges(
            low=low,
            high=high,
            rise=zz[high] - zz[low],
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
    assert search.cheapest(banned={1}, liftless=set()) is None
    search.forbid(systems=frozenset({0, 1}))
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
    search.forbid(systems=frozenset({0, 1}))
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
    edges = all_system_edges(ctx=ctx, st=st, r=horizon(rules=ctx.rules), gliding=True)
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
    systems = all_system_edges(ctx=ctx, st=st, r=r, gliding=True)
    drifts = all_system_edges(ctx=ctx, st=st, r=r, gliding=False)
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
        return ChainSearch.of(
            edges=SystemEdges(
                low=np.asarray([lo for lo, _ in systems], dtype=np.intp),
                high=np.asarray([hi for _, hi in systems], dtype=np.intp),
                rise=np.asarray([z[hi] - z[lo] for lo, hi in systems]),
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
    search.forbid(systems=frozenset({0, 1}))
    search.forbid(systems=frozenset({1, 3}))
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
    search.forbid(systems=frozenset({0, 3}))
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
    case = CONNECT_CASES[1]
    rows = [
        max((r for r in index() if r.name == name and (r.n_lifts > 0 or r.km > 0)), key=lambda r: r.km)
        for name, _ in case.ends
    ]
    box = (
        min(r.bbox[0] for r in rows),
        min(r.bbox[1] for r in rows),
        max(r.bbox[2] for r in rows),
        max(r.bbox[3] for r in rows),
    )
    win = area_window(boxes=(box,))
    s = session_for(rules_text=rules_text, areas=[area_json(area_id=r.id) for r in rows], win=win)
    b = win.bounds()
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
    search = ChainSearch.of(
        edges=SystemEdges(
            low=np.asarray([lo for lo, _ in systems], dtype=np.intp),
            high=np.asarray([hi for _, hi in systems], dtype=np.intp),
            rise=np.asarray([z[hi] - z[lo] for lo, hi in systems]),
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
        search = ChainSearch.of(
            edges=SystemEdges(
                low=np.asarray([lo for lo, _ in systems], dtype=np.intp),
                high=np.asarray([hi for _, hi in systems], dtype=np.intp),
                rise=np.asarray([z[hi] - z[lo] for lo, hi in systems]),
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
        search = ChainSearch.of(
            edges=SystemEdges(
                low=np.asarray([lo for lo, _ in systems], dtype=np.intp),
                high=np.asarray([hi for _, hi in systems], dtype=np.intp),
                rise=np.asarray([z[hi] - z[lo] for lo, hi in systems]),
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


# The peaks no Arlberg-Kappl join needs (lon, lat): the crest below the Vordere Rendlspitze and the Riffelspitze; the
# owner's review bar around them, m, and the highest top the Rossfallscharte crossing needs, m.
_UNNEEDED_PEAKS = ((10.2892, 47.0977), (10.299, 47.0857))
_PEAK_BAR_M = 300.0
_SADDLE_TOP_MAX_M = 2760.0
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
    runs split, so on every review lasso no top climbs above the saddle crossing or near either peak, and the resorts
    stay one network both ways.
    """
    case = CONNECT_CASES[1]
    s = connect_session(rules_text=rules_text, case=case)
    tops, _ = tops_and_lasso(s=s, case=case)
    out = call(s=s, method="connect", args={"lasso": _review_lasso(s=s, which=which)}, buf=None)
    assert "state" in out
    lift_tops = np.asarray([x.geo.top for p in s.proposals for x in p.lifts], dtype=np.float64)
    assert lift_tops.size
    assert not any(p.ridden_down for p in s.proposals)
    assert float(np.max(lift_tops[:, 2])) <= _SADDLE_TOP_MAX_M, lift_tops
    peaks = np.asarray(_UNNEEDED_PEAKS, dtype=np.float64)
    frame = frame_for(lonlat=np.vstack([lift_tops[:, :2], peaks]))
    at = frame.xy_of(lonlat=lift_tops[:, :2])
    near = np.linalg.norm(at[:, None, :] - frame.xy_of(lonlat=peaks)[None, :, :], axis=2)
    assert float(np.min(near)) > _PEAK_BAR_M, lift_tops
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
    assert float(np.max(np.linalg.norm(frame.xy_of(lonlat=tops) - frame.xy_of(lonlat=top), axis=1))) <= _PEAK_BAR_M
    sides = {bool(x.geo.bottom[1] < _FURGLER_TOP[1]) for x in lifts}
    assert sides == {True, False}
    runs = [r for p in s.proposals for r in p.runs]
    assert all(r.run.m.length >= STEEP_SHORT_M for r in runs), [round(r.run.m.length) for r in runs]
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    design = design_belts(model=s.model, window=s.win(), rules=s.rules, cache=s.cache, frame=frame)
    belts = run_belts(runs=runs, rules=s.rules, frame=frame)
    merge = s.rules.hubs.merge_m
    gauge = PisteGauge(merge=merge, eps=s.rules.hubs.level_eps_m, ground=FrameGround(window=s.win(), frame=frame))
    assert shared_pistes(belts=belts, design=design, gauge=gauge) == 0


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
    """Owner rule: with the fewest lifts, the runs vary as much as the terrain offers, blue or red wherever possible.

    Regression: every slopeline from one top came from one least-cost search and so left the top along its run, and a
    slopeline to a node far below followed the design's pistes down, so every further run braided or lay beside one.
    Now on the seed-1 Arlberg and Kappl lasso, whose new top has two lifts with a run each, that top opens a third,
    no run of it is black, and no run of the join lies beside another or a piste of the design.
    """
    case = CONNECT_CASES[1]
    s = connect_session(rules_text=rules_text, case=case)
    _, base = tops_and_lasso(s=s, case=case)
    lasso = [[float(lon), float(lat)] for lon, lat in jittered_lasso(lasso=base, pad=case.pad_deg, seed=1)]
    call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    tops = {x.top for p in s.proposals for x in p.lifts if x.top in p.nodes}
    runs = [r for p in s.proposals for r in p.runs]
    opened = max(([r for r in runs if r.start == top] for top in tops), key=len)
    assert len(opened) >= 3
    assert not any(is_black(run_class=r.run.label) for r in opened)
    assert proposed_shared_pistes(s=s, lasso=[[np.float64(a), np.float64(b)] for a, b in lasso]) == 0
