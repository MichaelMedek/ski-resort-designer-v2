# Copyright (c) 2026 Michael Medek
"""The two failure kinds: a broken contract crashes the app, a refused user action changes nothing."""

from dataclasses import dataclass, field
from typing import Generic, Literal, TypeVar

from skicore.kinds import Outcome, RefusalReason

T = TypeVar("T")


class ContractError(Exception):
    """A broken data contract or an internal invariant violation; the app shows the crash screen."""


class NeedsWindowError(Exception):
    """Terrain outside the loaded window but inside the DEM coverage is needed; the session stays unchanged."""

    def __init__(self, *, west: float, south: float, east: float, north: float) -> None:
        """Name the bounding box whose terrain is needed.

        Args:
            west: Western bound, degrees.
            south: Southern bound, degrees.
            east: Eastern bound, degrees.
            north: Northern bound, degrees.
        """
        super().__init__(f"terrain needed for [{west}, {south}, {east}, {north}]")
        self.bbox = (west, south, east, north)


@dataclass(frozen=True)
class Done(Generic[T]):
    """A user action the planner carried out; with Refusal one result discriminated by `kind`, never by class."""

    value: T
    kind: Literal[Outcome.DONE] = field(default=Outcome.DONE, init=False)


@dataclass(frozen=True)
class Refusal:
    """A valid user action the planner cannot carry out: the state stays unchanged and the panel names why."""

    reason: RefusalReason
    detail: dict[str, float | str]
    kind: Literal[Outcome.REFUSED] = field(default=Outcome.REFUSED, init=False)
