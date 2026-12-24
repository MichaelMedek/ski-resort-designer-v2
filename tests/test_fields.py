# Copyright (c) 2026 Michael Medek
"""The bounded slopeline searches of automatic extension and the memory their memo retains."""

import numpy as np
import pytest
from conftest import load_window
from numpy.typing import NDArray

from skicore import fields
from skicore.fields import PlanGrid, Searches, bounded_slopelines, plan_grid
from skicore.geo import frame_for
from skicore.kinds import RunClass
from skicore.rules import Rules

Paths = list[list[NDArray[np.intp] | None]]


def _grid(*, rules: Rules) -> PlanGrid:
    b = load_window(name="hochzeiger").bounds()
    dx, dy = 0.2 * (b.east - b.west), 0.2 * (b.north - b.south)
    w, s, e, n = b.west + dx, b.south + dy, b.east - dx, b.north - dy
    ll = np.asarray([[w, s], [e, s], [e, n], [w, n]])
    frame = frame_for(lonlat=ll)
    return plan_grid(window=load_window(name="hochzeiger"), frame=frame, lasso_xy=frame.xy_of(lonlat=ll), rules=rules)


def _ask(*, pg: PlanGrid, searches: Searches) -> Paths:
    """Slopelines from the five highest cells to the lowest ones, each start asked twice, interleaved."""
    order = np.argsort(pg.z(cells=np.arange(pg.n, dtype=np.intp)))
    tops, lows = order[-5:], order[:: max(pg.n // 40, 1)][:20]
    return [
        bounded_slopelines(pg=pg, run_class=RunClass.BLUE, source=int(top), targets=lows, searches=searches)
        for top in (*tops, *tops[::-1])
    ]


def test_the_search_memo_stays_within_its_bound_and_answers_as_an_unbounded_one(
    rules: Rules, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the memo kept a full distance and predecessor array per start cell, 12 bytes a cell, unbounded."""
    pg = _grid(rules=rules)
    free: Searches = {}
    expected = _ask(pg=pg, searches=free)
    assert any(p is not None for ps in expected for p in ps)
    assert all(s.cells.size <= pg.n and s.nbytes == 8 * s.cells.size for s in free.values())
    assert sum(s.nbytes for s in free.values()) <= fields.SEARCH_MEMO_BYTES
    bound = max(s.nbytes for s in free.values())
    monkeypatch.setattr(fields, "SEARCH_MEMO_BYTES", bound)
    tight: Searches = {}
    got = _ask(pg=pg, searches=tight)
    assert sum(s.nbytes for s in tight.values()) <= bound
    assert len(tight) < len(free)
    for a, b in zip(expected, got, strict=True):
        assert len(a) == len(b)
        for p, q in zip(a, b, strict=True):
            assert (p is None and q is None) or (p is not None and q is not None and np.array_equal(p, q))
