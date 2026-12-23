# Copyright (c) 2026 Michael Medek
"""Earthwork: the excavation a piste needs beyond its class's cut limit (the original app's belt model).

A level piste whose centreline stays on the terrain cuts its inner edge and fills its outer edge by c W / 200; where the
terrain allows less than the class's narrowest piste, building that piste cuts deeper than the limit.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from skicore.constants import PERCENT, STEEP_SHORT_M, WIDTH_BAND, WidthBand
from skicore.geo import F64
from skicore.kinds import RunClass
from skicore.polyline import LineMeasure
from skicore.rules import Rules
from skicore.width import HALVES, built_width, cut_limit


def _wedge(*, width: F64 | float, depth: F64 | float) -> F64:
    """The cross-section of the cut wedge of one half: a triangle of half the width and the edge depth, m^2."""
    return np.asarray(np.multiply(width, depth) / (2.0 * HALVES))


def edge_cut(*, cross_slope: F64, bend: F64, band: WidthBand, c_ok: float) -> F64:
    """H per point: the deeper of the two edges of the level piste as built, B = max(W, W_min), against the terrain, m.

    The terrain across the line is z + c x / 100 + k x^2 / 2, so the edges at x = +-B/2 lie |c| B / 200 + |k| B^2 / 8
    from the level belt at the deeper one: the cut on a planar sidehill, the fill of both edges on a crest and the cut
    of both in a gully.

    Args:
        cross_slope: Cross-slope per point, %.
        bend: The terrain's curvature across the line per point, 1/m.
        band: The class's width band.
        c_ok: The class's learned median cross-slope, %.
    """
    c = np.abs(np.asarray(cross_slope, dtype=np.float64))
    built = built_width(cross_slope=c, band=band, c_ok=c_ok)
    return np.asarray(c * built / (HALVES * PERCENT) + np.abs(bend) * built**2 / (4.0 * HALVES))


def excess_ratio(*, cross_slope: F64, bend: F64, band: WidthBand, c_ok: float) -> F64:
    """E = V / V_ok per point: the excavation beyond the cut limit in metres of normally graded piste per metre.

    The piste is built at its width, never narrower than the class minimum; V is the part of its cut wedge deeper than
    the limit, B (H - H_th)^2 / (4 H), and V_ok the cut wedge of a full-width piste at the limit, H_th W_max / 4.

    Args:
        cross_slope: Cross-slope per point, %.
        bend: The terrain's curvature across the line per point, 1/m.
        band: The class's width band.
        c_ok: The class's learned median cross-slope, %.

    Returns:
        e per point, zero wherever the edge cut keeps within the limit.
    """
    c = np.abs(np.asarray(cross_slope, dtype=np.float64))
    built = built_width(cross_slope=c, band=band, c_ok=c_ok)
    h_th = cut_limit(band=band, c_ok=c_ok)
    depth = edge_cut(cross_slope=c, bend=bend, band=band, c_ok=c_ok)
    beyond = np.maximum(depth - h_th, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):  # level ground cuts nothing
        deep = np.where(depth > 0, beyond**2 / depth, 0.0)
    return np.asarray(_wedge(width=built, depth=deep) / _wedge(width=band.w_max, depth=h_th))


def class_excess(*, cross_slope: F64, bend: F64, run_class: RunClass, rules: Rules) -> F64:
    """E per point for a run of a class, by its width band and learned median cross-slope."""
    return excess_ratio(
        cross_slope=cross_slope, bend=bend, band=WIDTH_BAND[run_class], c_ok=rules.runs[run_class].cross_ok
    )


def _segments(*, m: LineMeasure, per_point: F64) -> F64:
    """A per-point quantity integrated over each segment by the trapezoid rule."""
    return np.asarray(0.5 * (per_point[1:] + per_point[:-1]) * np.diff(m.s))


def equivalent_length(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> float:
    """L_e = the integral of e: the run's earthwork beyond the cut limit as a length of normally graded piste, m."""
    return float(
        np.sum(
            _segments(m=m, per_point=class_excess(cross_slope=m.cross, bend=m.bend, run_class=run_class, rules=rules))
        )
    )


def graded_share(*, runs: Sequence[tuple[LineMeasure, RunClass]], rules: Rules) -> float:
    """L / (L + L_e): the share of the runs' building effort that is normal grading, 1 where none is beyond the limit.

    Args:
        runs: Each run's measured line and class.
        rules: The planner rules.

    Returns:
        The share, in (0, 1].
    """
    length = sum(m.length for m, _ in runs)
    extra = sum(equivalent_length(m=m, run_class=k, rules=rules) for m, k in runs)
    return length / (length + extra)


# Unrealistic earthwork: the excavation beyond the cut limit exceeds the whole cut of a metre of normal piste (e > 1).
WHOLE_GRADING = 1.0


def _unrealistic(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> NDArray[np.bool_]:
    """Per point, whether its excavation beyond the cut limit exceeds a whole normal grading: the earthwork doubles."""
    return np.asarray(class_excess(cross_slope=m.cross, bend=m.bend, run_class=run_class, rules=rules) > WHOLE_GRADING)


def needs_unrealistic(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> bool:
    """Whether any point of the line needs unrealistic earthwork, the heavy-earthwork warning's condition."""
    return bool(np.any(_unrealistic(m=m, run_class=run_class, rules=rules)))


@dataclass(frozen=True)
class SideCut:
    """What the heavy-earthwork warning names: the deepest vertical side cut where it is needed, and over how long."""

    height: float  # the largest edge cut H at a point that needs unrealistic earthwork, m
    length: float  # the length of the segments that touch such a point, m


def side_cut(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> SideCut:
    """The side cut of a line that needs unrealistic earthwork somewhere, at the piste width the class builds.

    Args:
        m: The measured line, with at least one point that needs unrealistic earthwork.
        run_class: The class the line is a run of.
        rules: The planner rules.
    """
    bad = _unrealistic(m=m, run_class=run_class, rules=rules)
    h = edge_cut(cross_slope=m.cross, bend=m.bend, band=WIDTH_BAND[run_class], c_ok=rules.runs[run_class].cross_ok)
    touched = bad[1:] | bad[:-1]
    return SideCut(height=float(np.max(h[bad])), length=float(np.sum(np.diff(m.s)[touched])))


def longest_unrealistic(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> float:
    """The longest stretch on which the earthwork beyond the limit exceeds a whole normal grading (e > 1), m.

    Args:
        m: The measured line.
        run_class: The class the line is a run of.
        rules: The planner rules.

    Returns:
        The length of the longest run of consecutive segments whose both ends are unrealistic.
    """
    bad = _unrealistic(m=m, run_class=run_class, rules=rules)
    on = bad[1:] & bad[:-1]
    ds = np.where(on, np.diff(m.s), 0.0)
    total = np.cumsum(ds)
    # Each stretch's length is the running total minus the total where it began, the last segment that was off.
    began = np.maximum.accumulate(np.where(on, 0.0, total))
    return float(np.max(total - began, initial=0.0))


def buildable(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> bool:
    """Whether a generated line needs unrealistic earthwork only on stretches within the short window (100 m, ENG).

    A stretch within the short window is a local pitch the planner judges inside one window; a longer one is a sidehill
    no piste is built across.
    """
    return longest_unrealistic(m=m, run_class=run_class, rules=rules) <= STEEP_SHORT_M
