# Copyright (c) 2026 Michael Medek
"""Difficulty from the steepest 300 m window against the learned class boundaries."""

from skicore.kinds import RUN_CLASS_ORDER, RunClass
from skicore.rules import Rules


def classify(*, steep300: float, rules: Rules) -> RunClass:
    """The class whose index counts the boundaries the run reaches, one fewer than the classes; at one, the harder.

    Black, the steepest class, has no upper boundary here: a built run is held within black's cap by its emitter.
    """
    reached = sum(steep300 >= bound for bound in rules.classify300)
    return RUN_CLASS_ORDER[reached]
