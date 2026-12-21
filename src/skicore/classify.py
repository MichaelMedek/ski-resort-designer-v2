# Copyright (c) 2026 Michael Medek
"""Difficulty from the steepest 300 m window against the learned class boundaries."""

from skicore.kinds import RUN_CLASS_ORDER, RunClass
from skicore.rules import Rules


def classify(*, steep300: float, rules: Rules) -> RunClass:
    """A run exactly at a boundary belongs to the harder class.

    Every run it labels is built within the expert cap, the steepest class cap, so expert is its last class.
    """
    for cls, bound in zip(RUN_CLASS_ORDER, rules.classify300, strict=False):
        if steep300 < bound:
            return cls
    return RunClass.EXPERT
