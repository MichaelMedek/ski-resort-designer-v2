# Copyright (c) 2026 Michael Medek
"""The calibration entries of rules.json and the protocol's jittered sketches (laptop only).

Every calibration value is a statistic of the real runs and lifts or a theory value that learn.py writes in its one
pass; nothing here runs the planner, so no value is ever fitted to what the planner makes of another.
"""

import numpy as np

from skicore.constants import RESAMPLE_SKETCH_POINTS, VALID_SKETCH_JITTER_M
from skicore.geo import F64
from skicore.jsonvalue import Json
from skicore.polyline import resample_n

WORKERS = 8  # the backtest's process pool
DECIMALS = 4

Entry = dict[str, Json]  # one calibration value with its objective and provenance
Calibration = dict[str, Entry]


def r(*, x: float) -> float:
    """Round a learned value to the published precision."""
    return round(float(x), DECIMALS)


def entry(*, value: float, objective: str) -> Entry:
    """One calibration entry learned on the learning set.

    Returns:
        The rounded value with its objective and provenance.
    """
    return {"value": r(x=value), "objective": objective, "fitted_on": "learning set"}


def derived(*, value: float, objective: str) -> Entry:
    """One calibration entry derived from theory, from the published values its derivation names.

    Returns:
        The rounded value with its derivation and provenance.
    """
    return {"value": r(x=value), "objective": objective, "fitted_on": "derived from theory"}


def jittered_sketch(*, xy: F64, rng: np.random.Generator) -> F64:
    """6 points of the real run with the inner 4 jittered by up to the protocol distance."""
    sk = resample_n(xy=xy, n=RESAMPLE_SKETCH_POINTS)
    sk[1:-1] += rng.uniform(-VALID_SKETCH_JITTER_M, VALID_SKETCH_JITTER_M, size=(RESAMPLE_SKETCH_POINTS - 2, 2))
    return sk


__all__ = ["WORKERS", "Calibration", "Entry", "derived", "entry", "jittered_sketch", "r"]
