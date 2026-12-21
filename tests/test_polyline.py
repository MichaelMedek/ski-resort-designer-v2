# Copyright (c) 2026 Michael Medek
"""Run measures on draped polylines: the steepest window is the exact maximum over every window position."""

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from skicore.polyline import steepest_window

if TYPE_CHECKING:
    from collections.abc import Callable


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
    sampled = float(np.max(100.0 * (np.interp(starts, s, z) - np.interp(starts + w, s, z)) / w))
    assert steepest_window(s=s, z=z, w=w) >= sampled - 1e-9
