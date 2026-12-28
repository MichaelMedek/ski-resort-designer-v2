# Copyright (c) 2026 Michael Medek
"""Run measures on draped polylines: the steepest window is the exact maximum over every window position."""

import tracemalloc
from itertools import starmap
from typing import TYPE_CHECKING, assert_never, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from skicore.areas import RealLift
from skicore.constants import PERCENT, PLAN_ARRAY_BYTES
from skicore.geo import crossing_pairs, segments_cross_many
from skicore.kinds import LiftType
from skicore.loading import lift_stations
from skicore.polyline import cumulative_length, points_to_polyline, steepest_window

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    from skicore.geo import F64
elif not TYPE_CHECKING:
    pass  # the other case leaves everything as it is
else:
    assert_never(TYPE_CHECKING)


def test_the_steepest_window_ending_at_a_vertex_is_found() -> None:
    """Regression: only windows starting at a vertex were checked, missing the steeper one ending at the last vertex."""
    s = np.asarray([0.0, 100.0, 200.0, 350.0])
    z = np.asarray([100.0, 100.0, 100.0, 0.0])
    assert steepest_window(s=s, z=z, w=300.0) == pytest.approx(100.0 / 3.0)


@settings(max_examples=60, deadline=None)
@cast(
    "Callable[[Callable[[list[float], list[float]], None]], Callable[[], None]]",
    given(
        steps=st.lists(st.floats(min_value=5.0, max_value=200.0), min_size=3, max_size=12),
        drops=st.lists(st.floats(min_value=-30.0, max_value=80.0), min_size=12, max_size=12),
    ),
)
def test_the_steepest_window_is_never_below_any_sampled_window(steps: list[float], drops: list[float]) -> None:
    s = np.concatenate([[0.0], np.cumsum(steps)])
    z = 2000.0 - np.concatenate([[0.0], np.cumsum(drops[: len(steps)])])
    w = 0.6 * float(s[-1])
    starts = np.linspace(0.0, float(s[-1]) - w, 4001)
    sampled = float(np.max(PERCENT * (np.interp(starts, s, z) - np.interp(starts + w, s, z)) / w))
    assert steepest_window(s=s, z=z, w=w) >= sampled - 1e-9


def _peak_bytes(*, run: "Callable[[], object]") -> int:
    tracemalloc.start()
    try:
        run()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_projecting_many_points_onto_a_long_line_stays_within_the_planning_array_bound() -> None:
    """Regression: the projection built every point-by-segment array at once, about 2 GB for this line."""
    line = np.column_stack([np.linspace(0.0, 5000.0, 2001), np.zeros(2001)])
    pts = np.column_stack([np.linspace(0.0, 5000.0, 16000), np.full(16000, 10.0)])
    out: list[tuple[F64, F64]] = []
    peak = _peak_bytes(run=lambda: out.append(points_to_polyline(points_xy=pts, line_xy=line)))
    assert peak < 4 * PLAN_ARRAY_BYTES
    d, s = out[0]
    assert np.allclose(d, 10.0)
    assert np.allclose(s, pts[:, 0])


def test_a_point_beyond_a_line_ending_in_a_tiny_segment_lies_at_its_end_never_past_it() -> None:
    """An arc along a line takes the line's own segment lengths, so it never lies beyond the line's end.

    Regression: an arc took the projection's floored segment length, so past a last segment shorter than the floor's
    root it lay beyond the line's end, and Extend crashed on a branch parting there with no place on the kept piste.
    """
    line = np.asarray([[0.0, 0.0], [100.0, 0.0], [100.0 + 1e-10, 0.0]])
    _, s = points_to_polyline(points_xy=np.asarray([[150.0, 5.0]]), line_xy=line)
    assert s.item(0) == cumulative_length(xy=line).item(-1)


def test_the_stations_of_a_densely_mapped_loop_lift_are_found_within_the_planning_array_bound() -> None:
    """Regression: the farthest pair compared every vertex with every hull vertex at once, quadratic in a round loop."""
    a = np.linspace(0.0, 2.0 * np.pi, 12001)
    loop = np.column_stack([10.0 + 0.01 * np.cos(a), 47.0 + 0.01 * np.sin(a)])
    loop[-1] = loop[0]
    lift = RealLift(
        source_id="loop",
        name="",
        af_type="chair_lift",
        lift_type=LiftType.CHAIRLIFT,
        status="operating",
        capacity=0.0,
        duration=0.0,
        occupancy=0.0,
        length=0.0,
        parts=(loop,),
    )
    out: list[F64] = []
    peak = _peak_bytes(run=lambda: out.append(lift_stations(lift=lift)))
    assert peak < 4 * PLAN_ARRAY_BYTES
    assert np.linalg.norm(out[0][0] - out[0][1]) == pytest.approx(0.02, rel=1e-6)


def test_the_crossings_of_two_long_lines_stay_within_the_planning_array_bound_and_match_the_dense_test() -> None:
    """Regression: braid detection compared every segment of a run with every segment of another, an (n, m) matrix.

    A zigzag of 20000 segments across a straight line of 20000 crosses it once per segment; the blocked search finds
    exactly those, and on short random lines exactly the pairs the dense test finds.
    """
    x = np.linspace(0.0, 20000.0, 20001)
    zig = np.column_stack([x, np.where(np.arange(x.size) % 2 == 0, -1.0, 1.0)])
    flat = np.column_stack([x + 0.25, np.zeros(x.size)])
    out: list[tuple[NDArray[np.intp], NDArray[np.intp]]] = []
    peak = _peak_bytes(run=lambda: out.append(crossing_pairs(a0=zig[:-1], a1=zig[1:], b0=flat[:-1], b1=flat[1:])))
    assert peak < 4 * PLAN_ARRAY_BYTES
    i, j = out[0]
    assert i.tolist() == list(range(20000))
    assert np.array_equal(j, np.floor(np.arange(20000) + 0.25).astype(np.intp))
    rng = np.random.default_rng(seed=7)
    for _ in range(50):
        a = np.cumsum(rng.normal(size=(int(rng.integers(2, 40)), 2)), axis=0)
        b = np.cumsum(rng.normal(size=(int(rng.integers(2, 40)), 2)), axis=0)
        dense = np.nonzero(segments_cross_many(a0=a[:-1], a1=a[1:], b0=b[:-1], b1=b[1:]))
        sparse = crossing_pairs(a0=a[:-1], a1=a[1:], b0=b[:-1], b1=b[1:])
        assert all(starmap(np.array_equal, zip(dense, sparse, strict=True)))
