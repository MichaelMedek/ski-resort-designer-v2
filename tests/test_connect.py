# Copyright (c) 2026 Michael Medek
"""The must-join pairs on the local data build and the cached DEM, in the default suite, and the chain search.

A lasso around a named top station of each resort makes them one network a skier crosses both ways by skiing, walking
and riding lifts up, never down. A missing data build or DEM fails the test; it is never skipped.
"""

import numpy as np
import pytest
from backtest import CONNECT_CASES, call, connect_case, session_for, window_for
from scipy.spatial import cKDTree
from sets import area_json, index
from test_propose import hand_ctx, lasso_of, pair_session

from skicore.api import Session
from skicore.connect import ChainSearch, SystemEdges, components, stations
from skicore.fields import PLAN_VALUES, STEPS, lasso_fits
from skicore.geo import frame_for
from skicore.jsonvalue import json_obj, json_str
from skicore.kinds import GENERATABLE, RefusalReason


@pytest.mark.timeout(1800)
def test_a_lasso_between_two_top_stations_joins_every_pair_by_slopes(rules_text: str) -> None:
    for case in CONNECT_CASES:
        assert connect_case(rules_text=rules_text, case=case)["joined"], case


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
            preferred=np.asarray([k not in tram_only for k in range(len(systems))]),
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
    found = search.next(banned=banned)
    if found is None:
        return None
    return found[0].systems, found[1]


def test_two_conflicting_systems_exclude_only_the_chains_that_hold_both() -> None:
    """Regression: a lift in conflict with an earlier lift of its chain took itself out of every later chain."""
    search = _square()
    assert _found(search=search, banned=set()) == ([0, 1], frozenset())
    # The old search banned B for its conflict with A, which left no chain at all.
    assert search.cheapest(banned={1}) is None
    search.forbid(systems=frozenset({0, 1}))
    assert _found(search=search, banned=set()) == ([2, 3, 1], frozenset({0}))


def test_a_chain_search_ends_when_every_chain_holds_a_forbidden_combination() -> None:
    search = _square()
    search.forbid(systems=frozenset({0, 1}))
    search.forbid(systems=frozenset({1, 3}))
    assert search.next(banned=set()) is None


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
    found = search.next(banned={3})  # B fails: A2 and X stay the strongest, and they join nothing
    assert found is not None
    assert (found[0].systems, found[0].depth) == ([1, 4], 1)


def test_excluding_a_conflicting_strong_system_brings_its_weaker_sibling_into_view() -> None:
    """Regression: only systems out of every chain exposed their groups.

    So a branch that excludes a conflicting strong lift never saw its weaker same-sector sibling, and strongest
    systems that joined nothing ended the search.
    """
    search = _search(systems=[_A, _W, _X, _B, _C], xy=_XY, z=_Z, tram_only=frozenset())
    search.forbid(systems=frozenset({0, 3}))
    found = search.next(banned=set())
    assert found is not None
    assert (found[0].systems, found[0].depth, found[1]) == ([1, 4], 0, frozenset({0}))
    disconnected = _search(systems=[_A, _W, _X, _C], xy=_XY, z=_Z, tram_only=frozenset())
    found = disconnected.next(banned=set())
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
    found = _search(systems=systems, xy=xy, z=z, tram_only=frozenset({0})).next(banned=set())
    assert found is not None
    assert found[0].systems == [1, 4]
    assert not found[0].visible.item(0)
    found = _search(systems=systems, xy=xy, z=z, tram_only=frozenset()).next(banned=set())
    assert found is not None
    assert found[0].visible.item(0)
    # With G gone a tram serves after all: only the tram line still joins the stations.
    found = _search(systems=systems, xy=xy, z=z, tram_only=frozenset({0})).next(banned={1})
    assert found is not None
    assert found[0].systems == [0, 3]


def test_two_network_nodes_in_one_routing_cell_stay_two_stations(rules_text: str) -> None:
    """Regression: stations were cells, so of two networks' nodes in one cell only one stayed a start or an end."""
    s = pair_session(rules_text=rules_text)
    ctx = hand_ctx(s=s, lasso=lasso_of(name="pair", shrink=0.15), n_generated=dict.fromkeys(GENERATABLE, 0))
    ids = sorted(s.model.nodes)
    xy = ctx.frame.xy_of(lonlat=np.asarray([s.model.nodes[n].lonlat for n in ids], dtype=np.float64))
    cells = ctx.pg.cells_of(xy=xy).tolist()
    seen: dict[int, str] = {}
    pair: tuple[str, str] | None = None
    for n, c in zip(ids, cells, strict=True):
        if c >= 0 and c in seen and pair is None:
            pair = (seen[c], n)
        seen[c] = n
    assert pair is not None, "the fixture holds two nodes in one routing cell"
    a, b = pair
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
    win = window_for((box,))
    s = session_for(rules_text=rules_text, areas=[area_json(area_id=r.id) for r in rows], win=win)
    b = win.bounds()
    return s, (b.west, b.south, b.east, b.north)


def _refusal(*, s: Session, method: str, lasso: list[list[float]]) -> str:
    out = call(s=s, method=method, args={"lasso": lasso}, buf=None)
    return json_str(value=json_obj(value=out["refused"], where="refused")["reason"], where="reason")


@pytest.mark.timeout(600)
def _square_beyond_one_array(*, s: Session) -> list[list[float]]:
    """A square around both named tops whose skiing graph fits but whose candidate lift lines fill several arrays."""
    side = 0.7 * np.sqrt(PLAN_VALUES / len(STEPS)) * s.rules.calibration.grid_plan_m
    tops = [
        s.model.nodes[x.top].lonlat for x in s.model.lifts.values() if x.name in {e[1] for e in CONNECT_CASES[1].ends}
    ]
    centre = frame_for(lonlat=np.asarray(tops, dtype=np.float64))
    corners = centre.lonlat_of(xy=np.asarray([[-side, -side], [side, -side], [side, side], [-side, side]]) / 2.0)
    square: list[list[float]] = corners.tolist()
    assert lasso_fits(lasso_xy=centre.xy_of(lonlat=corners), rules=s.rules)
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
    inset = 0.1 * min(e - w, n - so)
    huge = [[w + inset, so + inset], [e - inset, so + inset], [e - inset, n - inset], [w + inset, n - inset]]
    frame = frame_for(lonlat=np.asarray(huge, dtype=np.float64))
    assert not lasso_fits(lasso_xy=frame.xy_of(lonlat=np.asarray(huge, dtype=np.float64)), rules=s.rules)
    for method in ("connect", "extend"):
        assert _refusal(s=s, method=method, lasso=huge) == RefusalReason.LASSO_TOO_LARGE
        assert s.state() == before
    square = _square_beyond_one_array(s=s)
    out = call(s=s, method="connect", args={"lasso": square}, buf=None)
    assert "state" in out, out
    assert s.proposals
