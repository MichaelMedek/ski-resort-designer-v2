# Copyright (c) 2026 Michael Medek
"""Slope width: the terrain-feasible width (belt model, cut limit) up to the class's maximum, never wider.

Traffic never widens a slope: demand does not make larger earthworks feasible.
"""

from collections.abc import Mapping

import numpy as np

from skicore.constants import CUT_LIMIT_M, WIDTH_BAND, WidthBand
from skicore.geo import F64
from skicore.kinds import RunClass


def terrain_width(*, cross_slope: F64) -> F64:
    """W = 200 H / |c|: the width whose edges need at most the cut limit; infinite on level ground."""
    c = np.abs(np.asarray(cross_slope, dtype=np.float64))
    with np.errstate(divide="ignore", over="ignore"):  # level or near-level ground has no cut limit
        return np.asarray(np.where(c > 0, 200.0 * CUT_LIMIT_M / c, np.inf))


def slope_width(*, cross_slope: F64, band: WidthBand) -> F64:
    """Per-vertex width: the terrain-feasible width, bounded above by the class's maximum and never raised.

    Args:
        cross_slope: Cross-slope per vertex, %.
        band: The class's width band.

    Returns:
        The width per vertex, m, at most the terrain-feasible width.
    """
    return np.asarray(np.minimum(terrain_width(cross_slope=cross_slope), band.w_max))


def run_widths(*, cross: Mapping[str, F64], classes: Mapping[str, RunClass]) -> dict[str, F64]:
    """Every slope's per-vertex width, from its cross-slope and its class.

    Args:
        cross: Each slope's cross-slope per vertex, %.
        classes: Each slope's class.

    Returns:
        Each slope's width per vertex, m.
    """
    return {sid: slope_width(cross_slope=c, band=WIDTH_BAND[classes[sid]]) for sid, c in cross.items()}
