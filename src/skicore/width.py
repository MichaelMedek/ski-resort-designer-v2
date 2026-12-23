# Copyright (c) 2026 Michael Medek
"""Slope width: the terrain-feasible width (belt model, the class's cut limit) up to its maximum, never wider.

Traffic never widens a slope: demand does not make larger earthworks feasible.
"""

from collections.abc import Mapping

import numpy as np

from skicore.constants import PERCENT, WIDTH_BAND, WidthBand
from skicore.geo import F64
from skicore.kinds import RunClass
from skicore.rules import RunRules

# The two halves of a piste: each edge lies half its width from the centreline, which stays on the terrain.
HALVES = 2.0


def cut_limit(*, band: WidthBand, c_ok: float) -> float:
    """H_th = c_ok W_max / 200: the edge cut of a full-width piste of the class on its median cross-slope, m."""
    return c_ok * band.w_max / (HALVES * PERCENT)


def terrain_width(*, cross_slope: F64, band: WidthBand, c_ok: float) -> F64:
    """W = W_max c_ok / |c|: edges cut no more than a full-width piste on the class's median cross-slope.

    Args:
        cross_slope: Cross-slope per vertex, %.
        band: The class's width band.
        c_ok: The class's learned median cross-slope, %, which fixes its cut limit c_ok W_max / 200.

    Returns:
        The terrain-feasible width per vertex, m, infinite on level ground.
    """
    c = np.abs(np.asarray(cross_slope, dtype=np.float64))
    with np.errstate(divide="ignore", over="ignore"):  # level or near-level ground has no cut limit
        return np.asarray(np.where(c > 0, band.w_max * c_ok / c, np.inf))


def slope_width(*, cross_slope: F64, band: WidthBand, c_ok: float) -> F64:
    """Per-vertex width: the terrain-feasible width, bounded above by the class's maximum and never raised.

    Args:
        cross_slope: Cross-slope per vertex, %.
        band: The class's width band.
        c_ok: The class's learned median cross-slope, %.

    Returns:
        The width per vertex, m, at most the terrain-feasible width.
    """
    return np.asarray(np.minimum(terrain_width(cross_slope=cross_slope, band=band, c_ok=c_ok), band.w_max))


def built_width(*, cross_slope: F64, band: WidthBand, c_ok: float) -> F64:
    """B = max(W, W_min) per vertex: the width a piste is built at, never narrower than the class minimum, m.

    Args:
        cross_slope: Cross-slope per vertex, %.
        band: The class's width band.
        c_ok: The class's learned median cross-slope, %.
    """
    return np.asarray(np.maximum(slope_width(cross_slope=cross_slope, band=band, c_ok=c_ok), band.w_min))


def run_widths(
    *, cross: Mapping[str, F64], classes: Mapping[str, RunClass], runs: Mapping[RunClass, RunRules]
) -> dict[str, F64]:
    """Every slope's per-vertex width, from its cross-slope and its class.

    Args:
        cross: Each slope's cross-slope per vertex, %.
        classes: Each slope's class.
        runs: The learned run rules per class, holding each class's median cross-slope.

    Returns:
        Each slope's width per vertex, m.
    """
    return {
        sid: slope_width(cross_slope=c, band=WIDTH_BAND[classes[sid]], c_ok=runs[classes[sid]].cross_ok)
        for sid, c in cross.items()
    }


def belt_half(*, cross_slope: F64, run_class: RunClass, runs: Mapping[RunClass, RunRules]) -> F64:
    """Half the built width B = max(W, W_min) per vertex: how far a piste's belt reaches from its centreline, m.

    Args:
        cross_slope: Cross-slope per vertex, %.
        run_class: The slope's class.
        runs: The learned run rules per class, holding each class's median cross-slope.
    """
    band = WIDTH_BAND[run_class]
    return built_width(cross_slope=cross_slope, band=band, c_ok=runs[run_class].cross_ok) / HALVES
