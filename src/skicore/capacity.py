# Copyright (c) 2026 Michael Medek
"""Lift capacity from the carrier, never from the runs: a published or set capacity, else carriers per hour.

Q = 3600 n / tau per hour, n a chairlift's seats or the type's carrier size; tau is a learned headway plus boarding
time per person (chairlift, gondola) or a tram's cabin cycle; surface lifts, which no carrier attribute predicts, take
the type's median, all rounded. A circulating lift's derived capacity is held to its type's design range, and its
capacity spaces its carriers, so they carry exactly that capacity.
"""

import math
from dataclasses import dataclass
from typing import assert_never

import numpy as np

from skicore.constants import CAPACITY_RANGE_PPH, CAPACITY_STEP_PPH, CARRIER_PERSONS, CHAIR_SEATS, TRAM_DWELL_S
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.kinds import CARRIER, SHUTTLES, CapacityBasis, Carrier, LiftType
from skicore.rules import Rules

SECONDS_PER_HOUR = 3600.0


def derived_capacity(*, value: float) -> float:
    """A capacity the planner derives, as the owner states it: the nearest capacity step, halves up, at least one step.

    Args:
        value: The capacity of the carrier model or the type median, persons per hour.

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


def interval_capacity(*, n: F64, headway_s: float, per_person_s: float) -> F64:
    """Persons per hour of circulating carriers of n persons each, one leaving every headway plus n boarding times.

    Args:
        n: Persons per carrier, any shape.
        headway_s: The interval's fixed part, s.
        per_person_s: The interval's part per person, s.
    """
    out: F64 = SECONDS_PER_HOUR * n / (headway_s + per_person_s * n)
    return out


def cycle_capacity(*, n: F64, cycle: F64) -> F64:
    """Persons per hour of a reversible lift: one cabin of n persons leaves uphill every cycle (ride plus dwell).

    Args:
        n: Persons per cabin.
        cycle: Ride time plus dwell, s, of the same shape.
    """
    out: F64 = SECONDS_PER_HOUR * n / cycle
    return out


@dataclass(frozen=True)
class LiftCapacity:
    """A lift's capacity, its aerial-tram cabin and what it rests on."""

    capacity: float  # persons per hour
    cabin: int | None  # persons per aerial-tram cabin; None for every other type
    basis: CapacityBasis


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


def held_to_design_range(*, lift_type: LiftType, value: float) -> float:
    """A circulating lift's derived capacity held to its type's design range, below the least the least.

    Above the greatest it is the greatest; a published capacity is never held, as the lift publishes it.

    Args:
        lift_type: A circulating lift type.
        value: The derived capacity, persons per hour, a whole number of capacity steps.
    """
    least, greatest = CAPACITY_RANGE_PPH[lift_type]
    return min(greatest, max(least, value))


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
        return published(value=value, where=where)
    else:
        assert_never(shuttles)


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


def imported_seats(*, lift_type: LiftType, occupancy: float, where: str) -> int | None:
    """The seats a real lift's chairs hold as the import reads them, a stored fact like a set capacity.

    Only a chairlift's published occupancy is read: every other type carries its type's persons whatever it
    publishes, so it holds none.

    Args:
        lift_type: The lift's type.
        occupancy: The published persons per carrier as the data writes it, 0 for unpublished.
        where: The feature, for errors.
    """
    chair = lift_type == LiftType.CHAIRLIFT
    if not chair:
        return None
    elif chair:
        return _nearest_chair(occupancy=published(value=occupancy, where=where))
    else:
        assert_never(chair)


def _nearest_chair(*, occupancy: float | None) -> int | None:
    """A chairlift's published occupancy rounded to the nearest chair size, halves up and beyond the largest to it.

    None where it publishes none, so it seats its type's.

    Args:
        occupancy: The published persons per chair, or None.
    """
    if occupancy is None:
        return None
    elif isinstance(occupancy, float):
        return min(CHAIR_SEATS, key=lambda size: (abs(size - occupancy), -size))
    else:
        assert_never(occupancy)


def carriers(*, lift_type: LiftType, seats: int | None) -> float:
    """Persons per carrier: a chairlift's published or set seats, else its type's carrier size.

    A gondola, a surface lift and an aerial tram always carry their type's, so they never hold seats.

    Args:
        lift_type: The lift type.
        seats: A chairlift's published or set seats per chair, or None.

    Returns:
        Persons per chair, cabin or hanger.

    Raises:
        ContractError: Seats on another type than a chairlift, or seats of no chair size.
    """
    chair = lift_type == LiftType.CHAIRLIFT
    if seats is None:
        return CARRIER_PERSONS[lift_type]
    elif chair and seats in CHAIR_SEATS:
        return float(seats)
    elif isinstance(seats, int):
        msg = f"a {lift_type} seats no {seats} per carrier: only a chairlift seats one of {CHAIR_SEATS}"
        raise ContractError(msg)
    else:
        assert_never(seats)


def carrier_persons(*, lift_type: LiftType, seats: int | None) -> int:
    """The persons each carrier seats, as the panel names and the simulator draws it.

    Args:
        lift_type: The lift type.
        seats: A chairlift's published or set seats per chair, or None.
    """
    return math.ceil(carriers(lift_type=lift_type, seats=seats))


def _tram_capacity(*, ride: float) -> LiftCapacity:
    """A reversible tram, a real one too: one cabin per ride plus the design dwell, rounded as every derived capacity.

    Args:
        ride: The ride time, s.
    """
    n = np.asarray([carriers(lift_type=LiftType.AERIAL_TRAM, seats=None)])
    rate = cycle_capacity(n=n, cycle=np.asarray([ride + TRAM_DWELL_S]))
    return LiftCapacity(
        capacity=derived_capacity(value=rate.item(0)),
        cabin=carrier_persons(lift_type=LiftType.AERIAL_TRAM, seats=None),
        basis=CapacityBasis.CARRIERS,
    )


def _estimate(*, lift_type: LiftType, seats: int | None, rules: Rules) -> LiftCapacity:
    """A circulating lift without a set capacity: its carriers at the learned interval, or its type's median.

    Either is held to its type's design range.

    Args:
        lift_type: A lift type other than the aerial tram.
        seats: A chairlift's published or set seats per chair, or None.
        rules: The learned rules.

    Raises:
        ContractError: An interval type has no learned interval.
        ValueError: A carrier model outside the closed set.
    """
    model = CARRIER[lift_type]
    interval = rules.lifts[lift_type].interval
    if model == Carrier.INTERVAL and interval is not None:
        persons = np.asarray([carriers(lift_type=lift_type, seats=seats)])
        rate = interval_capacity(n=persons, headway_s=interval.headway_s, per_person_s=interval.per_person_s)
        held = held_to_design_range(lift_type=lift_type, value=derived_capacity(value=rate.item(0)))
        return LiftCapacity(capacity=held, cabin=None, basis=CapacityBasis.CARRIERS)
    elif model == Carrier.INTERVAL and interval is None:
        msg = f"lift type {lift_type} has no learned carrier interval"
        raise ContractError(msg)
    elif model == Carrier.MEDIAN:
        return _median_capacity(lift_type=lift_type, median=rules.lifts[lift_type].capacity)
    else:
        msg = f"unreachable: carrier model {model} of lift type {lift_type}"
        raise ValueError(msg)


def _median_capacity(*, lift_type: LiftType, median: float | None) -> LiftCapacity:
    """A median carrier type's capacity: its learned median, rounded and held to its design range.

    Raises:
        ContractError: The type has no learned median.
    """
    if median is None:
        msg = f"lift type {lift_type} has no learned median capacity"
        raise ContractError(msg)
    elif isinstance(median, float):
        held = held_to_design_range(lift_type=lift_type, value=derived_capacity(value=median))
        return LiftCapacity(capacity=held, cabin=None, basis=CapacityBasis.TYPE)
    else:
        assert_never(median)


def carrier_spacing(*, lift_type: LiftType, capacity: float, seats: int | None, speed: float) -> float | None:
    """The distance between two carriers along the line, at which the lift's carriers carry exactly its capacity.

    d = v 3600 n / Q, so that n persons per carrier at the line speed v carry the capacity Q; an aerial tram shuttles
    two cabins and has none.

    Args:
        lift_type: The lift type.
        capacity: The capacity, persons per hour.
        seats: A chairlift's published or set seats per chair, or None.
        speed: The horizontal line speed, m/s.

    Returns:
        The horizontal spacing in metres, None for a shuttle.
    """
    shuttles = lift_type in SHUTTLES
    if shuttles:
        return None
    elif not shuttles:
        n = carriers(lift_type=lift_type, seats=seats)
        return speed * SECONDS_PER_HOUR * n / capacity
    else:
        assert_never(shuttles)


def carrier_count(*, length: float, spacing: float | None) -> int | None:
    """The circulating carriers of a lift: its loop up and down the line over the spacing, halves up, at least one.

    Args:
        length: The horizontal length of the line, m.
        spacing: The carrier spacing, m, None for a shuttle of two cabins.

    Returns:
        The count, None for a shuttle.
    """
    if spacing is None:
        return None
    elif isinstance(spacing, float):
        return max(1, math.floor(2.0 * length / spacing + 0.5))
    else:
        assert_never(spacing)


def lift_capacity(
    *, lift_type: LiftType, capacity: float | None, seats: int | None, ride: float, rules: Rules
) -> LiftCapacity:
    """The lift's capacity: as published or set, else estimated from its carriers or as its type's median.

    An aerial tram's always follows from its carriers, so a tram that holds a capacity is a broken contract.

    Args:
        lift_type: The lift type.
        capacity: The published or user-set capacity of a circulating lift, or None; an aerial tram's is always None.
        seats: A chairlift's published or set seats per chair, or None.
        ride: The ride time, s.
        rules: The learned rules.

    Raises:
        ContractError: An aerial tram that holds a capacity.
    """
    model = CARRIER[lift_type]
    if model == Carrier.CYCLE and capacity is None:
        return _tram_capacity(ride=ride)
    elif model == Carrier.CYCLE:
        msg = f"an aerial tram holds no capacity, as its capacity follows from its length; it holds {capacity}"
        raise ContractError(msg)
    elif capacity is not None:
        return LiftCapacity(capacity=capacity, cabin=None, basis=CapacityBasis.SET)
    elif capacity is None:
        return _estimate(lift_type=lift_type, seats=seats, rules=rules)
    else:
        assert_never(capacity)
