# Copyright (c) 2026 Michael Medek
"""Closed sets of the planner as reload-safe StrEnums, with import-time bijection checks."""

from collections.abc import Iterable
from enum import StrEnum
from itertools import combinations


class Kind(StrEnum):
    """The kinds of object the planner and the map address."""

    SLOPE = "slope"
    LIFT = "lift"
    NODE = "node"
    HUB_LINK = "hub_link"
    PROPOSAL = "proposal"


class Reach(StrEnum):
    """How an object stands to the core areas: inside one, a dead end with no way back into one, or disconnected."""

    CORE = "core"
    DEAD_END = "dead_end"
    DISCONNECTED = "disconnected"


class RunClass(StrEnum):
    """The five run classes, novice to expert."""

    NOVICE = "novice"
    EASY = "easy"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


RUN_CLASS_ORDER: tuple[RunClass, ...] = tuple(RunClass)

# The classes automatic extension generates: blue, red and black.
EXTENSION_CLASSES: tuple[RunClass, ...] = (RunClass.EASY, RunClass.INTERMEDIATE, RunClass.ADVANCED)

# The classes a skier who skis no black run uses: novice, blue and red.
NON_BLACK: frozenset[RunClass] = frozenset({RunClass.NOVICE, RunClass.EASY, RunClass.INTERMEDIATE})
assert set(RunClass) > NON_BLACK


class Purpose(StrEnum):
    """What a lift is for: a learned design pattern of real lifts, any number of which one lift holds."""

    REPEAT = "repeat"  # its top serves runs of several classes back to its own bottom
    CONNECT = "connect"  # its top reaches another lift's bottom on skis
    SUMMIT = "summit"  # its top is a local terrain maximum
    VALLEY = "valley"  # its bottom is a local terrain minimum, a valley-floor station


# Every set of purposes a lift can hold, by its key: the purposes in enum order joined by "+", "none" for no purpose.
NO_PURPOSE = "none"


def profile_key(*, purposes: Iterable[Purpose]) -> str:
    """The key of a set of purposes.

    Args:
        purposes: The purposes a lift holds.

    Returns:
        The purposes in enum order joined by "+", or "none".
    """
    held = set(purposes)
    keys = [p.value for p in Purpose if p in held]
    if keys:
        return "+".join(keys)
    elif not keys:
        return NO_PURPOSE
    else:
        msg = "unreachable: a profile holds purposes or none"
        raise ValueError(msg)


PROFILES: tuple[str, ...] = tuple(
    profile_key(purposes=c) for k in range(len(Purpose) + 1) for c in combinations(tuple(Purpose), k)
)
assert len(set(PROFILES)) == 2 ** len(Purpose)


class LiftType(StrEnum):
    """The planner's lift types."""

    SURFACE_LIFT = "surface_lift"
    CHAIRLIFT = "chairlift"
    GONDOLA = "gondola"
    AERIAL_TRAM = "aerial_tram"
    FUNICULAR = "funicular"  # a straight track through the terrain, often in a tunnel: no pylons, no cable


BIDIRECTIONAL: frozenset[LiftType] = frozenset({LiftType.GONDOLA, LiftType.AERIAL_TRAM, LiftType.FUNICULAR})
# A lift without a cable span: its track runs straight between the stations, through or on the terrain.
TRACKED: frozenset[LiftType] = frozenset({LiftType.FUNICULAR})
# Generated lift types, in the typing order of the extension's lift rule.
GENERATABLE: tuple[LiftType, ...] = (LiftType.CHAIRLIFT, LiftType.GONDOLA, LiftType.AERIAL_TRAM)


class LiftMeasure(StrEnum):
    """The measures of a lift line whose learned distribution ranks how common a generated line is."""

    LENGTH = "length"  # horizontal, m
    INCLINATION = "inclination"  # rise over length, %
    VERTICAL = "vertical"  # rise, m
    TOP_SLOPE = "top_slope"  # terrain steepness at the top station, %
    BOTTOM_SLOPE = "bottom_slope"  # terrain steepness at the bottom station, %
    TOP_ELEV = "top_elev"  # top-station elevation, m
    SAG = "sag"  # the largest depth of the ground below the chord, as a share of the rise


# Length, inclination and vertical are rare at both ends; every other measure only where it is large.
RANGE_MEASURES: tuple[LiftMeasure, ...] = (LiftMeasure.LENGTH, LiftMeasure.INCLINATION, LiftMeasure.VERTICAL)


class Carrier(StrEnum):
    """How a lift type's capacity is estimated where none is set: from its carriers or as the type's median."""

    INTERVAL = "interval"  # circulating carriers at a learned headway plus a boarding time per person
    CYCLE = "cycle"  # one reversible cabin per ride plus dwell
    MEDIAN = "median"  # the type's median published capacity: no carrier attribute predicts it


CARRIER: dict[LiftType, Carrier] = {
    LiftType.SURFACE_LIFT: Carrier.MEDIAN,
    LiftType.CHAIRLIFT: Carrier.INTERVAL,
    LiftType.GONDOLA: Carrier.INTERVAL,
    LiftType.AERIAL_TRAM: Carrier.CYCLE,
    LiftType.FUNICULAR: Carrier.MEDIAN,
}
assert set(CARRIER) == set(LiftType)


class CapacityBasis(StrEnum):
    """What a lift's capacity rests on, as the panel names it."""

    SET = "set"  # published or set by the user
    CARRIERS = "carriers"  # estimated from its carriers: persons per carrier and the interval between them
    TYPE = "type"  # the median published capacity of its type


class LiftOrigin(StrEnum):
    """What counts as acceptable for a lift build: a user click, the planner, or imported real data."""

    PLACED = "placed"
    GENERATED = "generated"
    REAL = "real"


class Pattern(StrEnum):
    """Extension patterns: a new lift brings skiers up to a new top, or back up from a new valley station."""

    NEW_TOP = "new_top"
    NEW_VALLEY = "new_valley"


class Compass(StrEnum):
    """The eight compass directions, clockwise from north."""

    N = "N"
    NE = "NE"
    E = "E"
    SE = "SE"
    S = "S"
    SW = "SW"
    W = "W"
    NW = "NW"


COMPASS_ORDER: tuple[Compass, ...] = tuple(Compass)


class Stage(StrEnum):
    """Progress stages of loading and of the long planner calls."""

    RUNS = "runs"
    CLASSIFY = "classify"
    LIFTS = "lifts"
    NETWORK = "network"
    FIELDS = "fields"
    CANDIDATES = "candidates"
    ROUNDS = "rounds"
    CONNECT = "connect"


class Outcome(StrEnum):
    """The two results of a user action: carried out, or refused with the state unchanged."""

    DONE = "done"
    REFUSED = "refused"


class RefusalReason(StrEnum):
    """Why a valid user action was refused; the right panel names it."""

    NO_FEASIBLE_CLASS = "no_feasible_class"
    SKETCH_TOO_SHORT = "sketch_too_short"
    LIFT_TOO_SHORT = "lift_too_short"
    SAME_STATION = "same_station"
    NO_PYLON_SOLUTION = "no_pylon_solution"
    OUTSIDE_TERRAIN = "outside_terrain"
    MERGE_SPAN_TOO_LARGE = "merge_span_too_large"
    MERGE_CLOSES_LOOP = "merge_closes_loop"
    NODE_NOT_DELETABLE = "node_not_deletable"
    NOT_ADJACENT = "not_adjacent"
    NO_ROUTE = "no_route"
    NO_VALID_EXTENSION = "no_valid_extension"
    PROPOSAL_DEPENDS = "proposal_depends"
    NOTHING_TO_UNDO = "nothing_to_undo"
    INVALID_CAPACITY = "invalid_capacity"
    LINE_PROFILE = "line_profile"
    NOTHING_TO_CONNECT = "nothing_to_connect"
    NO_LIFT_FITS = "no_lift_fits"
    MERGE_LIFT_STATIONS = "merge_lift_stations"
    MERGE_NO_DESCENT = "merge_no_descent"
    SKETCH_LOOP = "sketch_loop"
    LASSO_TOO_LARGE = "lasso_too_large"
    SAME_NODE = "same_node"
    TOO_STEEP = "too_steep"
    SKETCH_TOO_LARGE = "sketch_too_large"
    DESIGN_CHANGED = "design_changed"
    DROP_NOT_FOLLOWED = "drop_not_followed"


# The kinds a name statistic tells apart: every lift type, and the slope.
NAME_KINDS: tuple[str, ...] = (*(t.value for t in LiftType), Kind.SLOPE.value)
# The groups a facility suffix belongs to: a lift of any type, or a slope.
NAME_GROUPS: tuple[str, ...] = (Kind.LIFT.value, Kind.SLOPE.value)


class PlaceKind(StrEnum):
    """The kinds of named terrain point the dataset's place layer holds, each read from its own OpenStreetMap tag."""

    PEAK = "peak"
    SADDLE = "saddle"
    COL = "col"  # a mountain pass
    RIDGE = "ridge"
    VALLEY = "valley"
    HUT = "hut"
    LAKE = "lake"
    LOCALITY = "locality"


class StationRole(StrEnum):
    """Which end of a lift a station is."""

    BOTTOM = "bottom"
    TOP = "top"


class SiteMeasure(StrEnum):
    """The measures of a station's site whose learned support gates a proposed station and whose tails rank it."""

    STEEPEST = "steepest"  # the steepest grade of the ground within the link distance, %
    RELIEF = "relief"  # the highest ground within the link distance above the station, m
    ROCK = "rock"  # the share of that ground steeper than any real run crosses


# The steepest ground ranks where it is large and the relief at both ends (a col over a summit); rock only gates.
SITE_RANKED: tuple[SiteMeasure, ...] = (SiteMeasure.STEEPEST, SiteMeasure.RELIEF)
SITE_TWO_SIDED: frozenset[SiteMeasure] = frozenset({SiteMeasure.RELIEF})
assert set(SITE_RANKED) >= SITE_TWO_SIDED
