# Copyright (c) 2026 Michael Medek
"""Difficulty from the steepest 300 m window against the learned class boundaries."""

from skicore.kinds import RUN_CLASS_ORDER, RunClass
from skicore.rules import Rules


def classify(*, steep300: float, rules: Rules) -> RunClass:
    """A run exactly at a boundary belongs to the harder class.

    Black, the steepest class, has no upper boundary here: a built run is held within black's cap by its emitter.
    """
    below = (cls for cls, bound in zip(RUN_CLASS_ORDER, rules.classify300, strict=False) if steep300 < bound)
    return next(below, RunClass.ADVANCED)
