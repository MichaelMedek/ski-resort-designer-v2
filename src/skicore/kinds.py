# Copyright (c) 2026 Michael Medek
"""Closed sets of the planner as reload-safe StrEnums, with import-time bijection checks."""

from enum import StrEnum


class Kind(StrEnum):
    """The kinds of object the planner and the map address."""

    SLOPE = "slope"
    LIFT = "lift"
    NODE = "node"
    HUB_LINK = "hub_link"
    PROPOSAL = "proposal"


class RunClass(StrEnum):
    """The five run classes, novice to expert."""

    NOVICE = "novice"
    EASY = "easy"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"


RUN_CLASS_ORDER: tuple[RunClass, ...] = (
    RunClass.NOVICE,
    RunClass.EASY,
    RunClass.INTERMEDIATE,
    RunClass.ADVANCED,
    RunClass.EXPERT,
)
assert set(RUN_CLASS_ORDER) == set(RunClass)
assert len(RUN_CLASS_ORDER) == len(RunClass)

# The classes automatic extension generates: blue, red and black.
EXTENSION_CLASSES: tuple[RunClass, ...] = (RunClass.EASY, RunClass.INTERMEDIATE, RunClass.ADVANCED)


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


class Rung(StrEnum):
    """The pylon feasibility ladder, strict first."""

    STRICT = "strict"
    REDUCED_CLEARANCE = "reduced_clearance"
    DOUBLED_SPAN = "doubled_span"


RUNG_ORDER: tuple[Rung, ...] = (Rung.STRICT, Rung.REDUCED_CLEARANCE, Rung.DOUBLED_SPAN)
assert set(RUNG_ORDER) == set(Rung)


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
    INSERT_TOO_CLOSE = "insert_too_close"
    NO_ROUTE = "no_route"
    NO_VALID_EXTENSION = "no_valid_extension"
    PROPOSAL_DEPENDS = "proposal_depends"
    NOTHING_TO_UNDO = "nothing_to_undo"
    INVALID_CAPACITY = "invalid_capacity"
    LINE_PROFILE = "line_profile"
    NOTHING_TO_CONNECT = "nothing_to_connect"
    NO_CONNECTION = "no_connection"
    MERGE_LIFT_STATIONS = "merge_lift_stations"
    MERGE_NO_DESCENT = "merge_no_descent"
    SKETCH_LOOP = "sketch_loop"
    LASSO_TOO_LARGE = "lasso_too_large"
    SAME_NODE = "same_node"
    TOO_STEEP = "too_steep"
    SKETCH_TOO_LARGE = "sketch_too_large"


class Ordinal(StrEnum):
    """How real names number objects that share a name: Arabic ("Combes 2") or Roman ("Combes II") numerals."""

    ARABIC = "arabic"
    ROMAN = "roman"


# The kinds a name statistic tells apart: every lift type, and the slope.
NAME_KINDS: tuple[str, ...] = (*(t.value for t in LiftType), Kind.SLOPE.value)
# The groups a facility suffix belongs to: a lift of any type, or a slope.
NAME_GROUPS: tuple[str, ...] = (Kind.LIFT.value, Kind.SLOPE.value)
