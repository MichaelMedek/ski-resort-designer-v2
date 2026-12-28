# Copyright (c) 2026 Michael Medek
"""The must-join pairs on the local data build and the cached DEM, in the default suite, and the chain search.

A lasso around a named top station of each resort makes them one network a skier crosses both ways by skiing, walking
and riding lifts up, never down. A missing data build or DEM fails the test; it is never skipped.
"""

import time
import warnings
from dataclasses import dataclass
from itertools import permutations
from typing import assert_never

import numpy as np
import pytest
from backtest import (
    CONNECT_CASES,
    ConnectCase,
    call,
    case_tops,
    connect_areas,
    connect_rounds,
    connect_session,
    crossing,
    jittered_lasso,
    proposed_shared_pistes,
    proposed_short_runs,
    session_for,
    tops_and_lasso,
)
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from test_propose import assert_no_close_side_by_side, lifts_without_own_way_down

from skicore.api import Session
from skicore.connect import (
    ChainSearch,
    SystemEdges,
    SystemOrder,
)
from skicore.constants import CONNECT_ROUNDS_MAX, COORD_STEP_M, VALID_CONNECT_SEEDS
from skicore.geo import F64, LocalFrame, frame_for
from skicore.graph import build_graph, scc_labels
from skicore.kinds import TWO_WAY_JOIN, RunClass, StationRole
from skicore.model import Slope
from skicore.patterns import is_black
from skicore.pistes import PisteGauge, run_half, shared_pistes
from skicore.polyline import cumulative_length, points_to_polyline
from skicore.propose import Proposal
from skicore.rules import load_rules
from skicore.terrain import DemRect, DemWindow


def warn_if_black(*, crossed: object, where: object) -> None:
    """Owner rule: a must-join a skier crosses only on black passes with a warning, one on blue or red silently.

    A must-join fails only where it joins by a lift ridden down or by no slope; the caller asserts that.
    """
    assert isinstance(crossed, str), where
    black = is_black(run_class=RunClass(crossed))
    if black:
        warnings.warn(f"a must-join crossed only on black: {where}", UserWarning, stacklevel=2)
    elif not black:
        return
    else:
        assert_never(black)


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


_A, _W, _X, _B, _C, _A2 = (0, 1), (0, 2), (4, 2), (1, 3), (2, 3), (0, 5)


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


def _proposal_key(*, s: Session) -> list[tuple[str, bytes]]:
    """Every run and lift of a session's proposals as its kind and exact geometry."""
    runs = [("run", np.asarray(r.lonlat).tobytes()) for p in s.proposals for r in p.runs]
    lifts = [("lift", np.asarray([x.geo.bottom, x.geo.top]).tobytes()) for p in s.proposals for x in p.lifts]
    return runs + lifts


def _proposed(*, s: Session) -> list[tuple[bool, list[str], int]]:
    """Each open proposal as whether skiers ride a lift of it down, its lift types and its number of runs."""
    return [(p.ridden_down, [str(x.geo.lift_type) for x in p.lifts], len(p.runs)) for p in s.proposals]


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


def _station_splits(*, s: Session, lasso: list[list[float]]) -> dict[tuple[str, StationRole], float]:
    """At every new station that two runs or more leave or reach, how far they run on together before they part, m."""
    stations = {
        (ref, role)
        for p in s.proposals
        for x in p.lifts
        for ref, role in ((x.top, StationRole.TOP), (x.bottom, StationRole.BOTTOM))
        if ref in p.nodes
    }
    ways = {at: _station_ways(s=s, lasso=lasso, at=at) for at in sorted(stations)}
    return {at: min(_overlap_end(a=a, b=b) for a, b in permutations(w, 2)) for at, w in ways.items() if len(w) >= 2}


# The one Connect scenario that joins by no slope: from the high Zugspitzplatt nothing comes down by slope across the
# rock face of the Zugspitze to Ehrwald, so its join is the two-way gondola or tram skiers ride down.
_ZUGSPITZE_EHRWALD_CASE = ConnectCase(
    ends=(
        ("Gletscher-Skigebiet Zugspitze, Ski resort Zugspitze", "Wetterwandeckbahn"),
        ("Skigebiet Ehrwalder Wettersteinbahnen", "Wettersteinbahn"),
    ),
    pad_deg=0.02,
)
# Owner rule: every Connect scenario runs the very same assertions; only whether it joins by slopes differs, true for
# every must-join pair and false for the Zugspitze and Ehrwald alone.
_SCENARIOS = (*((case, True) for case in CONNECT_CASES), (_ZUGSPITZE_EHRWALD_CASE, False))
# CHOICE protocol: the CPU seconds one connect may take in CPython, which routes every job on one core where the
# browser spreads them over its route workers.
_CONNECT_CPU_S = 120.0


def _scenario_id(*, case: ConnectCase, seed: int | None) -> str:
    """A scenario lasso's test id: the case's two lifts, and its own lasso or the validation seed's jittered one."""
    if isinstance(seed, int):
        return f"{case.ends[0][1]}-{case.ends[1][1]}-seed{seed}"
    elif seed is None:
        return f"{case.ends[0][1]}-{case.ends[1][1]}-own"
    else:
        assert_never(seed)


# Every scenario on its own lasso and on every jittered lasso of the validation seeds, each its own test.
_SCENARIO_LASSOS = [
    pytest.param(k, seed, id=_scenario_id(case=case, seed=seed))
    for k, (case, _) in enumerate(_SCENARIOS)
    for seed in [None, *range(VALID_CONNECT_SEEDS)]
]


def _scenario_lasso(*, s: Session, case: ConnectCase, seed: int | None) -> list[list[float]]:
    """A scenario's own lasso round its two named tops, or that lasso jittered by a validation seed."""
    _, base = tops_and_lasso(s=s, case=case)
    if isinstance(seed, int):
        return [[float(lon), float(lat)] for lon, lat in jittered_lasso(lasso=base, pad=case.pad_deg, seed=seed)]
    elif seed is None:
        return [[float(lon), float(lat)] for lon, lat in base]
    else:
        assert_never(seed)


def _proposed_join(*, s: Session, lasso: list[list[float]], slopes: bool) -> list[Proposal]:
    """Connect on a lasso, asserting every rule its proposals keep before the accept, and the proposals."""
    ring = [[np.float64(lon), np.float64(lat)] for lon, lat in lasso]
    started = time.process_time()
    out, rounds, _ = connect_rounds(s=s, lasso=ring)
    assert time.process_time() - started <= _CONNECT_CPU_S
    assert "state" in out, out
    assert rounds <= CONNECT_ROUNDS_MAX, rounds
    props = list(s.proposals)
    shape = _proposed(s=s)
    assert props, shape
    # A join of slopes: every proposal has runs and rides no lift down; a join of no slope: no proposal has a run.
    assert all(bool(p.runs) == slopes and p.ridden_down != slopes for p in props), shape
    assert all(x.geo.lift_type in TWO_WAY_JOIN for p in props if p.ridden_down for x in p.lifts), shape
    assert all(x.rides_down for p in props if p.ridden_down for x in p.lifts), shape
    assert sum(len(p.runs) for p in props) >= int(slopes) * sum(len(p.lifts) for p in props), shape
    assert bool(lifts_without_own_way_down(s=s)) != slopes, shape
    assert proposed_shared_pistes(s=s, lasso=ring) == 0, shape
    assert proposed_short_runs(s=s) == 0, shape
    assert_no_close_side_by_side(s=s)
    splits = _station_splits(s=s, lasso=lasso)
    assert max(splits.values(), default=0.0) <= s.rules.hubs.merge_m, splits
    return props


def _joined_riding_any_lift(*, s: Session, tops: list[str]) -> bool:
    """Whether a skier gets between two nodes both ways, riding lifts down where they run both ways."""
    g = build_graph(model=s.model, window=s.win(), rules=s.rules)
    labels = scc_labels(graph=g)
    return bool(labels[g.index(node_id=tops[0])] == labels[g.index(node_id=tops[1])])


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(("k", "seed"), _SCENARIO_LASSOS)
def test_every_connect_scenario_on_every_lasso_keeps_every_connect_rule(
    rules_text: str, k: int, seed: int | None
) -> None:
    """Owner rules on Connect, the very same for every scenario and every lasso.

    A join of slopes builds lifts each with its own way down and at least as many slopes, never a lift ridden down; a
    join of no slope builds only two-way lifts skiers ride down. Either stays within the bounded route rounds, its runs
    are pistes of their own, none shorter than the short window, every new station stands where its runs part or meet,
    accepting it moves none of its nodes and leads none of its runs elsewhere, and it joins the two tops both ways; a
    join of slopes does so riding no lift down, a crossing only on black warning, never failing.
    """
    case, slopes = _SCENARIOS[k]
    s = connect_session(rules_text=rules_text, case=case)
    lasso = _scenario_lasso(s=s, case=case, seed=seed)
    props = _proposed_join(s=s, lasso=lasso, slopes=slopes)
    before = set(s.model.slopes)
    call(s=s, method="accept", args={"proposal_ids": [p.id for p in props]}, buf=None)
    frame = frame_for(lonlat=np.asarray(lasso, dtype=np.float64))
    moved = _nodes_moved(s=s, frame=frame, props=props)
    assert not moved, moved
    led = _runs_led_elsewhere(s=s, frame=frame, props=props, before=before)
    assert not led, led
    tops = case_tops(s=s, case=case)
    assert _joined_riding_any_lift(s=s, tops=tops), case
    if slopes:
        joined, crossed = crossing(s=s, tops=tops)
        assert joined, case
        warn_if_black(crossed=crossed, where=(case, seed))
    elif not slopes:
        return
    else:
        assert_never(slopes)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("k", range(len(_SCENARIOS)))
def test_every_connect_scenario_gives_the_same_join_however_its_terrain_is_tiled(rules_text: str, k: int) -> None:
    """Regression (owner finding): the browser and CPython seemed to join a pair over different tops.

    The browser holds its terrain as a mosaic of rectangles, CPython as one: the same lasso on one rectangle and on the
    same terrain cut into four gives the identical proposal.
    """
    case, _ = _SCENARIOS[k]
    whole = connect_session(rules_text=rules_text, case=case)
    lasso = _scenario_lasso(s=whole, case=case, seed=None)
    assert "state" in call(s=whole, method="connect", args={"lasso": lasso}, buf=None)
    assert len(whole.win().rects) == 1
    one = whole.win().rects[0]
    rows, cols = one.values.shape
    half_r, half_c = rows // 2, cols // 2
    quads = ((0, 0, half_r, half_c), (0, half_c, half_r, cols), (half_r, 0, rows, half_c), (half_r, half_c, rows, cols))
    mosaic = DemWindow(
        rects=tuple(
            DemRect(values=np.ascontiguousarray(one.values[r0:r1, c0:c1]), row0=one.row0 + r0, col0=one.col0 + c0)
            for r0, c0, r1, c1 in quads
        )
    )
    tiled = session_for(rules_text=rules_text, areas=connect_areas(case=case), win=mosaic)
    assert "state" in call(s=tiled, method="connect", args={"lasso": lasso}, buf=None)
    assert _proposal_key(s=tiled) == _proposal_key(s=whole)
