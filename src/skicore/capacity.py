# Copyright (c) 2026 Michael Medek
"""Lift capacity and carrier spacing: a published or set capacity, else its type's default, never from the runs.

A circulating lift without a published or set capacity takes the middle of its type's design range, an aerial tram one
cabin per ride plus dwell, both rounded. Capacity Q, persons per carrier n and line speed v fix the one free quantity,
the carrier spacing d = v 3600 n / Q in whole metres, which the simulator runs its carriers at.
"""

import math
from dataclasses import dataclass
from typing import assert_never

from skicore.constants import (
    ALPINFANS_TYPE_PERSONS,
    CAPACITY_RANGE_PPH,
    CAPACITY_STEP_PPH,
    CARRIER_PERSONS,
    CARRIER_SIZES,
    LINE_SPEED_M_S,
    TRAM_DWELL_S,
)
from skicore.errors import ContractError
from skicore.kinds import SHUTTLES, LiftType

SECONDS_PER_HOUR = 3600.0


def derived_capacity(*, value: float) -> float:
    """A capacity the planner derives, as the owner states it: the nearest capacity step, halves up, at least one step.

    Args:
        value: The capacity of a tram's cabins or the middle of a type's design range, persons per hour.

    Returns:
        The rounded capacity, persons per hour.
    """
    return max(CAPACITY_STEP_PPH, CAPACITY_STEP_PPH * math.floor(value / CAPACITY_STEP_PPH + 0.5))


def published_valid(*, value: float) -> bool:
    """Whether a published or set capacity is a finite positive number.

    Args:
        value: Persons per hour.
    """
    return math.isfinite(value) and value > 0


@dataclass(frozen=True)
class CapacityRange:
    """The capacities a circulating lift holds: the design range in whole capacity steps, persons per hour."""

    least: float
    greatest: float
    step: float


def capacity_range(*, lift_type: LiftType) -> CapacityRange | None:
    """The capacities a lift holds and an edit may set: its type's design range; none for a shuttle.

    An aerial tram's capacity follows from its length, line speed and dwell, so no edit sets it.

    Args:
        lift_type: The lift type.
    """
    shuttles = lift_type in SHUTTLES
    if shuttles:
        return None
    elif not shuttles:
        least, greatest = CAPACITY_RANGE_PPH[lift_type]
        return CapacityRange(least=least, greatest=greatest, step=CAPACITY_STEP_PPH)
    else:
        assert_never(shuttles)


def default_capacity(*, lift_type: LiftType) -> float:
    """A circulating lift's capacity where none is published or set: the middle of its type's design range, rounded.

    Args:
        lift_type: A circulating lift type.
    """
    least, greatest = CAPACITY_RANGE_PPH[lift_type]
    return derived_capacity(value=(least + greatest) / 2.0)


def published_capacity(*, lift_type: LiftType, value: float, where: str) -> float | None:
    """The capacity a real lift starts with: a circulating lift's as it publishes it; none for an aerial tram.

    A tram's published capacity is never read, as its capacity always follows from its length.

    Args:
        lift_type: The lift's type.
        value: The published number.
        where: The feature, for errors.
    """
    shuttles = lift_type in SHUTTLES
    if shuttles:
        return None
    elif not shuttles:
        return held_published(lift_type=lift_type, given=published(value=value, where=where))
    else:
        assert_never(shuttles)


def held_published(*, lift_type: LiftType, given: float | None) -> float | None:
    """A circulating lift's published capacity as it starts with it: rounded to the capacity step, held to its range.

    Args:
        lift_type: A circulating lift type.
        given: The published capacity, None when unpublished.
    """
    if given is None:
        return None
    elif isinstance(given, float):
        least, greatest = CAPACITY_RANGE_PPH[lift_type]
        return min(max(derived_capacity(value=given), least), greatest)
    else:
        assert_never(given)


def published(*, value: float, where: str) -> float | None:
    """A capacity or occupancy as the data publishes it: a positive number, or 0 for unpublished.

    Args:
        value: The published number.
        where: The feature, for errors.

    Returns:
        The value, or None when unpublished.

    Raises:
        ContractError: A negative value or one that is no number.
    """
    if value > 0:
        return value
    elif value == 0:
        return None
    elif value < 0:
        msg = f"{where}: a published value of {value} is negative"
        raise ContractError(msg)
    elif math.isnan(value):
        msg = f"{where}: a published value is no number"
        raise ContractError(msg)
    else:
        msg = f"unreachable: {where}: a published value of {value}"
        raise ValueError(msg)


def imported_persons(*, lift_type: LiftType, af_type: str, occupancy: float, where: str) -> int | None:
    """The persons a real lift's carriers hold as the import reads them, a stored fact like a set capacity.

    A lift whose mapped type fixes its persons holds them whatever it publishes, as every surface lift does, a J-bar's
    one and a T-bar's two; every other lift holds its published occupancy rounded to its type's carrier sizes, as a
    chairlift its seats, and none where it publishes none or its type has none, as a gondola or an aerial tram.

    Args:
        lift_type: The lift's type.
        af_type: Its mapped alpinfans type.
        occupancy: The published persons per carrier as the data writes it, 0 for unpublished.
        where: The feature, for errors.
    """
    fixed = af_type in ALPINFANS_TYPE_PERSONS
    if fixed:
        return ALPINFANS_TYPE_PERSONS[af_type]
    elif not fixed:
        return _nearest_size(lift_type=lift_type, occupancy=published(value=occupancy, where=where))
    else:
        assert_never(fixed)


def _nearest_size(*, lift_type: LiftType, occupancy: float | None) -> int | None:
    """A published persons per carrier as the nearest carrier size of its type, halves up and beyond the most to it.

    The one rounding of every carrier whose type is built with several sizes; None where none is published or the type
    is built with one carrier, so its lift carries its type's.

    Args:
        lift_type: The lift's type.
        occupancy: The published persons per carrier, or None.
    """
    sizes = CARRIER_SIZES[lift_type]
    if occupancy is None or not sizes:
        return None
    elif isinstance(occupancy, float):
        return min(sizes, key=lambda size: (abs(size - occupancy), -size))
    else:
        assert_never(occupancy)


def checked_persons(*, lift_type: LiftType, persons: int | None, where: str) -> int | None:
    """A lift's published or set persons per carrier as it holds them: none, or one of its type's carrier sizes.

    The one check of a chair's seats and a hanger's persons, wherever they are imported, edited, stored or loaded.

    Args:
        lift_type: The lift type.
        persons: Its published or set persons per carrier, or None for its type's.
        where: The lift, the edit or the file, for errors.

    Raises:
        ContractError: Persons of none of its type's carrier sizes, any on a gondola or an aerial tram.
    """
    held = persons is None or persons in CARRIER_SIZES[lift_type]
    if held:
        return persons
    elif not held:
        msg = f"{where}: a {lift_type} carries no {persons} per carrier, only one of {CARRIER_SIZES[lift_type]} or none"
        raise ContractError(msg)
    else:
        assert_never(held)


def carriers(*, lift_type: LiftType, persons: int | None) -> int:
    """The persons each carrier carries: a chairlift's or surface lift's published or set persons, else its type's.

    A gondola and an aerial tram always carry their type's, so they never hold persons of their own; persons of none of
    its type's carrier sizes are a broken contract, as checked_persons states.

    Args:
        lift_type: The lift type.
        persons: Its published or set persons per carrier, or None.

    Returns:
        Persons per chair, cabin or hanger, a whole number.
    """
    held = checked_persons(lift_type=lift_type, persons=persons, where="carriers")
    if held is None:
        return CARRIER_PERSONS[lift_type]
    elif isinstance(held, int):
        return held
    else:
        assert_never(held)


def _tram_capacity(*, ride: float) -> float:
    """A reversible tram, a real one too: one cabin per ride plus the design dwell, rounded as every derived capacity.

    Args:
        ride: The ride time, s.
    """
    n = carriers(lift_type=LiftType.AERIAL_TRAM, persons=None)
    return derived_capacity(value=SECONDS_PER_HOUR * n / (ride + TRAM_DWELL_S))


def lift_capacity(*, lift_type: LiftType, capacity: float | None, ride: float) -> float:
    """The lift's capacity, persons per hour: as published or set, else its type's default.

    An aerial tram's always follows from its ride, so a tram that holds a capacity is a broken contract.

    Args:
        lift_type: The lift type.
        capacity: The published or user-set capacity of a circulating lift, or None; an aerial tram's is always None.
        ride: The ride time, s.

    Raises:
        ContractError: An aerial tram that holds a capacity.
    """
    shuttles = lift_type in SHUTTLES
    if shuttles and capacity is None:
        return _tram_capacity(ride=ride)
    elif shuttles:
        msg = f"an aerial tram holds no capacity, as its capacity follows from its length; it holds {capacity}"
        raise ContractError(msg)
    elif capacity is not None:
        return capacity
    elif capacity is None:
        return default_capacity(lift_type=lift_type)
    else:
        assert_never(capacity)


def whole_spacing(*, capacity: float, persons: int, speed: float) -> float:
    """The spacing d = v 3600 n / Q at which carriers of n persons at the line speed v carry Q, whole metres, halves up.

    Args:
        capacity: The capacity Q, persons per hour.
        persons: The persons per carrier n.
        speed: The line speed v along the rope, m/s.

    Raises:
        ContractError: A capacity so large that its carriers would follow each other closer than half a metre.
    """
    d = float(math.floor(speed * SECONDS_PER_HOUR * persons / capacity + 0.5))
    spaced = d >= 1.0
    if spaced:
        return d
    elif not spaced:
        msg = f"a capacity of {capacity} p/h spaces carriers of {persons} persons at {speed} m/s under half a metre"
        raise ContractError(msg)
    else:
        assert_never(spaced)


def carrier_spacing(*, lift_type: LiftType, capacity: float, persons: int | None) -> float | None:
    """The distance between two carriers along the rope, at which the lift's carriers carry its capacity, whole metres.

    An aerial tram shuttles two cabins and has none.

    Args:
        lift_type: The lift type.
        capacity: The capacity, persons per hour.
        persons: A chairlift's or surface lift's published or set persons per carrier, or None.

    Returns:
        The spacing in metres, None for a shuttle.
    """
    shuttles = lift_type in SHUTTLES
    if shuttles:
        return None
    elif not shuttles:
        n = carriers(lift_type=lift_type, persons=persons)
        return whole_spacing(capacity=capacity, persons=n, speed=LINE_SPEED_M_S[lift_type])
    else:
        assert_never(shuttles)


def carrier_headway(*, lift_type: LiftType, spacing: float | None) -> float | None:
    """The time between two carriers passing one point of the rope, s: the spacing over the line speed; none shuttles.

    Args:
        lift_type: The lift type.
        spacing: The carrier spacing along the rope, m, None for a shuttle.
    """
    if spacing is None:
        return None
    elif isinstance(spacing, float):
        return spacing / LINE_SPEED_M_S[lift_type]
    else:
        assert_never(spacing)


def held_carriers(*, lift_type: LiftType, capacity: float, persons: int, spacing: float | None) -> None:
    """Hold a lift's capacity, persons, spacing and line speed to one another, so its details never drift apart.

    A circulating lift's spacing is the whole metres its capacity, persons and line speed give; a shuttle has none.

    Args:
        lift_type: The lift type.
        capacity: The capacity it shows, persons per hour.
        persons: The persons per carrier it shows.
        spacing: The spacing it shows, m, None for a shuttle.

    Raises:
        ContractError: They drifted apart.
    """
    shuttles = lift_type in SHUTTLES
    if shuttles:
        held = spacing is None
    elif not shuttles:
        held = spacing == whole_spacing(capacity=capacity, persons=persons, speed=LINE_SPEED_M_S[lift_type])
    else:
        assert_never(shuttles)
    if not held:
        msg = f"a {lift_type} of {capacity} p/h and {persons} persons per carrier shows its carriers {spacing} m apart"
        raise ContractError(msg)
    elif held:
        return
    else:
        assert_never(held)
