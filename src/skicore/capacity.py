# Copyright (c) 2026 Michael Medek
"""Lift capacity from the carrier, never from the runs: a published or set capacity, else carriers per hour.

Q = 3600 n / tau per hour, n the published occupancy or the type's carrier size; tau is a learned headway plus boarding
time per person (chairlift, gondola) or a tram's cabin cycle; surface lifts, which no carrier attribute predicts, take
the type's median, all rounded. A circulating lift's capacity spaces its carriers, so they carry exactly that capacity.
"""

import math
from dataclasses import dataclass
from typing import assert_never

import numpy as np

from skicore.constants import CAPACITY_STEP_PPH, CARRIER_PERSONS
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
    """Whether a published or set capacity or occupancy is a finite positive number.

    Args:
        value: Persons per hour, or persons per carrier.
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
    """The whole capacities an edit may set on a circulating lift: its type's least to greatest, persons per hour."""

    least: int
    greatest: int


def capacity_range(*, lift_type: LiftType, rules: Rules) -> CapacityRange | None:
    """The capacities an edit may set, the type's p1 to p99 of published capacities; none for a shuttle.

    An aerial tram's capacity follows from its length, line speed and dwell, so no edit sets it.

    Args:
        lift_type: The lift type.
        rules: The learned rules.
    """
    shuttles = lift_type in SHUTTLES
    if shuttles:
        return None
    elif not shuttles:
        q = rules.lifts[lift_type].capacity
        return CapacityRange(least=math.ceil(q.p1), greatest=math.floor(q.p99))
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


def carriers(*, lift_type: LiftType, occupancy: float | None) -> float:
    """Persons per carrier: the published occupancy, else the carrier size of the type.

    Args:
        lift_type: The lift type.
        occupancy: The published occupancy, or None.

    Returns:
        Persons per chair, cabin or hanger.
    """
    if occupancy is None:
        return CARRIER_PERSONS[lift_type]
    elif isinstance(occupancy, float):
        return occupancy
    else:
        assert_never(occupancy)


def carrier_persons(*, lift_type: LiftType, occupancy: float | None) -> int:
    """The persons each carrier seats, as the panel names and the simulator draws it: its persons rounded up.

    Args:
        lift_type: The lift type.
        occupancy: The published occupancy, or None.
    """
    return math.ceil(carriers(lift_type=lift_type, occupancy=occupancy))


def _tram_capacity(*, capacity: float | None, occupancy: float | None, ride: float, rules: Rules) -> LiftCapacity:
    """A reversible tram: its published capacity, else one cabin per ride plus dwell.

    Args:
        capacity: The published capacity of a real tram, or None.
        occupancy: The published persons per cabin, or None.
        ride: The ride time, s.
        rules: The learned rules.
    """
    cabin = carrier_persons(lift_type=LiftType.AERIAL_TRAM, occupancy=occupancy)
    if capacity is None:
        n = np.asarray([carriers(lift_type=LiftType.AERIAL_TRAM, occupancy=occupancy)])
        rate = cycle_capacity(n=n, cycle=np.asarray([ride + rules.tram.dwell_s]))
        return LiftCapacity(capacity=derived_capacity(value=rate.item(0)), cabin=cabin, basis=CapacityBasis.CARRIERS)
    elif isinstance(capacity, float):
        return LiftCapacity(capacity=capacity, cabin=cabin, basis=CapacityBasis.SET)
    else:
        assert_never(capacity)


def _estimate(*, lift_type: LiftType, occupancy: float | None, rules: Rules) -> LiftCapacity:
    """A circulating lift without a set capacity: its carriers at the learned interval, or its type's median.

    Args:
        lift_type: A lift type other than the aerial tram.
        occupancy: The published persons per carrier, or None.
        rules: The learned rules.

    Raises:
        ContractError: An interval type has no learned interval.
        ValueError: A carrier model outside the closed set.
    """
    model = CARRIER[lift_type]
    interval = rules.lifts[lift_type].interval
    if model == Carrier.INTERVAL and interval is not None:
        persons = np.asarray([carriers(lift_type=lift_type, occupancy=occupancy)])
        rate = interval_capacity(n=persons, headway_s=interval.headway_s, per_person_s=interval.per_person_s)
        return LiftCapacity(capacity=derived_capacity(value=rate.item(0)), cabin=None, basis=CapacityBasis.CARRIERS)
    elif model == Carrier.INTERVAL and interval is None:
        msg = f"lift type {lift_type} has no learned carrier interval"
        raise ContractError(msg)
    elif model == Carrier.MEDIAN:
        median = rules.lifts[lift_type].capacity.p50
        return LiftCapacity(capacity=derived_capacity(value=median), cabin=None, basis=CapacityBasis.TYPE)
    else:
        msg = f"unreachable: carrier model {model} of lift type {lift_type}"
        raise ValueError(msg)


def carrier_spacing(*, lift_type: LiftType, capacity: float, occupancy: float | None, speed: float) -> float | None:
    """The distance between two carriers along the line, at which the lift's carriers carry exactly its capacity.

    d = v 3600 n / Q, so that n persons per carrier at the line speed v carry the capacity Q; an aerial tram shuttles
    two cabins and has none.

    Args:
        lift_type: The lift type.
        capacity: The capacity, persons per hour.
        occupancy: The published persons per carrier, or None.
        speed: The horizontal line speed, m/s.

    Returns:
        The horizontal spacing in metres, None for a shuttle.
    """
    shuttles = lift_type in SHUTTLES
    if shuttles:
        return None
    elif not shuttles:
        n = carriers(lift_type=lift_type, occupancy=occupancy)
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
    *, lift_type: LiftType, capacity: float | None, occupancy: float | None, ride: float, rules: Rules
) -> LiftCapacity:
    """The lift's capacity: as published or set, else estimated from its carriers or as its type's median.

    Args:
        lift_type: The lift type.
        capacity: The published or user-set capacity, or None; an aerial tram's only as published.
        occupancy: The published persons per carrier, or None.
        ride: The ride time, s.
        rules: The learned rules.
    """
    model = CARRIER[lift_type]
    if model == Carrier.CYCLE:
        return _tram_capacity(capacity=capacity, occupancy=occupancy, ride=ride, rules=rules)
    elif capacity is not None:
        return LiftCapacity(capacity=capacity, cabin=None, basis=CapacityBasis.SET)
    elif capacity is None:
        return _estimate(lift_type=lift_type, occupancy=occupancy, rules=rules)
    else:
        assert_never(capacity)
