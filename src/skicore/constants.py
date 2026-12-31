# Copyright (c) 2026 Michael Medek
"""The single constants module: non-learned engineering values and protocol constants.

Every value carries its provenance tag (ENG, W, MEAS, owner rule, or CHOICE architecture and CHOICE protocol outside
the planning math) as documented in the algorithm theory; learned and calibrated values live in rules.json instead.
"""

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, NamedTuple

from skicore.kinds import SHUTTLES, Kind, LiftType, PlaceKind, RunClass

# --- terrain: the published EuroDEM file, used exactly as it is (MEAS) -----------------------------------------
DEM_URL: Final = "https://huggingface.co/datasets/MichaelMedek/alps_eurodem/resolve/main/alps_dem.tif"
DEM_WIDTH: Final = 22501  # MEAS
DEM_HEIGHT: Final = 10351  # MEAS
DEM_CELL_ARCSEC: Final = 2.0  # MEAS
DEM_TIE_X_ARCSEC: Final = 16198.148893600155  # MEAS upper-left tie point
DEM_TIE_Y_ARCSEC: Final = 174601.84721960023  # MEAS
DEM_NODATA: Final = 32767  # MEAS
DEM_COMPRESSION_LZW: Final = 5  # MEAS
DEM_BITS: Final = 16  # MEAS
DEM_SAMPLE_FORMAT_INT: Final = 2  # MEAS signed integer samples
DEM_PREDICTOR_NONE: Final = 1  # MEAS
DEM_DOWNLOAD_CHUNK: Final = 8192  # CHOICE architecture: streamed in 8 KB chunks
DEM_DOWNLOAD_TIMEOUT_S: Final = 180.0  # CHOICE architecture
METRES_PER_DEG: Final = 111320.0  # W equirectangular approximation
PERCENT: Final = 100.0  # ENG a grade, an inclination or a share in percent is 100 per unit
M_PER_KM: Final = 1000.0  # ENG metres per kilometre
M2_PER_KM2: Final = 1.0e6  # ENG square metres per square kilometre
# Terrain windows: the margin around a loaded resort's box and around a loaded design's stored lines, in degrees
# (CHOICE architecture); the app pads its terrain rectangles by exactly these.
WINDOW_MARGIN_DEG: Final = 0.05
EXTENSION_MARGIN_DEG: Final = 0.025
# Peak size of one candidate-by-sample matrix of line profiles; candidates are profiled in chunks below it, 32 MB
# (CHOICE architecture: far inside a Pyodide heap, large enough that numpy's per-call overhead stays negligible).
PROFILE_MATRIX_BYTES: Final = 32 * 2**20

# --- geometry windows and snapping ------------------------------------------------------------------------------
STEEP_LONG_M: Final = 300.0  # ENG steep300 window
STEEP_SHORT_M: Final = 100.0  # ENG steep100 window
CHAIKIN_PASSES: Final = 3  # W Chaikin smoothing passes
# CHOICE protocol: the points of the sketches the routing corridor is learned on; a sketch the planner builds itself
# (a moved run, a slopeline) has the same, so the learned corridor holds for it.
RESAMPLE_SKETCH_POINTS: Final = 6
# ENG, theory: the unit weight of the router's cost terms. A term at the bound real runs keep (its cap, its comfortable
# maximum, the corridor's edge, a metre skied again) costs one metre per metre, as the length itself does.
ROUTER_UNIT_WEIGHT: Final = 1.0
# CHOICE architecture: the largest array one vectorised planning step holds, bytes. A step holds a few such arrays at
# once, so this keeps a lasso tool well inside the 4 GiB address space of the 32-bit WebAssembly runtime.
PLAN_ARRAY_BYTES: Final = 16 * 2**20


class WidthBand(NamedTuple):
    """The width bounds of a run class, m: its widest piste, and the narrowest piste it is built at."""

    w_max: float  # W FIS ICR course widths, about 30 m (downhill, super-G) to 40 m (slalom, giant slalom)
    w_min: float  # W the original app's minimum belt width


WIDTH_BAND: Final[Mapping[RunClass, WidthBand]] = MappingProxyType(
    {
        RunClass.BLUE: WidthBand(w_max=35.0, w_min=20.0),
        RunClass.RED: WidthBand(w_max=40.0, w_min=25.0),
        RunClass.BLACK: WidthBand(w_max=35.0, w_min=20.0),
    }
)
assert set(WIDTH_BAND) == set(RunClass)


class LiftParams(NamedTuple):
    """Engineering parameters of one lift type."""

    pylon_height: float  # H_p, the tallest pylon, m; each pylon stands as low as its spans allow, down to h_min
    station_height: float  # H_s, m
    span_min: float  # s_min, m
    span_max: float  # s_max, m (infinite for the aerial tram)
    clearance: float  # h_min, m
    sag: float  # sag factor


# Owner decision: no surface lift's tower is taller than 8 m and its stations hold the rope 6 m up, fixed design
# values; every other value is an owner rule approved on a visual review of the pylons, clearances and sag of real
# lifts.
# Owner decision: each type's longest span between towers is a fixed design value, never learned: 100 m for a surface
# lift, 200 m for a chairlift, 300 m for a gondola and none for an aerial tram.
# Owner rule: the chairlift's, gondola's and tram's clearance and tallest pylon are 1.3 times the values first approved
# (8, 10 and 30 m; 18, 28 and 60 m), a tallest pylon rounded up to whole metres as every pylon stands in whole metres,
# as their carriers came too close to the terrain; a chair's point and a gondola cabin's floor hang 5.15 m below the
# rope and a tram cabin's floor 10 m, so the clearance keeps a chair's point 5.25 m, a gondola cabin's floor 7.85 m
# and a tram cabin's floor 29 m above the snow. Owner rule: a clearance is the drop of the carriers below the rope and
# the ground margin under them, by owner decision for a T-bar 2 m under its stowed hanger; and every sag is 30 % below
# the 0.05 and 0.06 first approved, rounded, as the cables sagged too far.
# CHOICE architecture, rendering: a stowed T-bar's or J-bar's lowest point hangs this far below the rope as the
# simulator draws it, rounded up, m.
TBAR_STOWED_DROP_M: Final = 1.5
TBAR_GROUND_M: Final = 2.0  # owner decision: the ground margin under a stowed T-bar, m
# How far each type's carriers hang below the rope, from their grip on it down to the point the simulator draws them
# from, m. CHOICE architecture, rendering: a T-bar's or a J-bar's grip 3 m above that point. Owner rule: a chair's
# frame and a gondola's cabin, 2.15 m tall from their point to the yoke or roof as the simulator draws them, hang from
# a rod of 3 m up to their grip, so a chair's point and a cabin's floor hang 5.15 m below the rope; an aerial tram's
# cabin floor hangs 10 m below its track rope, its cabin and roof deck on their connector to the carriage. Owner rule:
# a 3S lift is a gondola scaled up 1.45 times for its larger cabin, its cabin's hang, its stations' hood and the
# height its stations hold the rope at.
DETACHABLE_HANG_M: Final = 5.15
TRAM_HANG_M: Final = 10.0
THREE_S_SCALE: Final = 1.45
CARRIER_HANG_M: Final[Mapping[LiftType, float]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: 3.0,
        LiftType.CHAIRLIFT: DETACHABLE_HANG_M,
        LiftType.GONDOLA: DETACHABLE_HANG_M,
        LiftType.THREE_S: THREE_S_SCALE * DETACHABLE_HANG_M,
        LiftType.AERIAL_TRAM: TRAM_HANG_M,
    }
)
assert set(CARRIER_HANG_M) == set(LiftType)
# Owner rule: a chairlift's and a gondola's station holds the rope this high above its platform, so their carriers
# board the difference to their hang above it; an aerial tram's hall holds its track ropes as much higher than its
# cabin hangs below them, so its cabin's floor stands as far above its hall's snow as a gondola cabin's above its
# platform, m.
DETACHABLE_STATION_M: Final = 6.0
BOARDING_FLOOR_M: Final = DETACHABLE_STATION_M - DETACHABLE_HANG_M
TRAM_PARAMS: Final = LiftParams(78.0, TRAM_HANG_M + BOARDING_FLOOR_M, 100.0, float("inf"), 39.0, 0.04)
# Owner rule: a 3S lift stands on the aerial tram's towers, so it takes the tram's pylon rules: its tallest pylon,
# spans and sag, and its clearance keeps the tram's ground margin under its own cabins.
LIFT_PARAMS: Final[Mapping[LiftType, LiftParams]] = MappingProxyType(
    {  # owner rule and decision pylons and cable
        LiftType.SURFACE_LIFT: LiftParams(8.0, 6.0, 30.0, 100.0, TBAR_STOWED_DROP_M + TBAR_GROUND_M, 0.035),
        LiftType.CHAIRLIFT: LiftParams(24.0, DETACHABLE_STATION_M, 50.0, 200.0, 10.4, 0.04),
        LiftType.GONDOLA: LiftParams(37.0, DETACHABLE_STATION_M, 75.0, 300.0, 13.0, 0.04),
        LiftType.THREE_S: TRAM_PARAMS._replace(
            station_height=THREE_S_SCALE * DETACHABLE_STATION_M,
            clearance=CARRIER_HANG_M[LiftType.THREE_S] + TRAM_PARAMS.clearance - TRAM_HANG_M,
        ),
        LiftType.AERIAL_TRAM: TRAM_PARAMS,
    }
)
assert set(LIFT_PARAMS) == set(LiftType)
# Owner rule: the types whose rope leaves its station level to an exit tower beyond the station's front; an aerial
# tram's track ropes run straight out of its hall.
LEVEL_EXIT: Final[frozenset[LiftType]] = frozenset(
    {LiftType.SURFACE_LIFT, LiftType.CHAIRLIFT, LiftType.GONDOLA, LiftType.THREE_S}
)
# Owner rule: a rope leaves its station at most this much steeper than the ground, the first pylon's top under the
# line at this angle from the rope's exit; where that line reaches the top of the type's lowest pylon ends the
# station's protected box, inside which the rope rises over the station's cut and keeps no clearance, deg.
STATION_ROPE_ANGLE_DEG: Final = 30.0
# Owner decision: a rope leaving its station first rises to its clearance, which the cable keeps from this many times
# the distance past the exit at which the station rope angle's line first stands the clearance above the shown
# ground, room for the cable's sag below that line; before it the rope stays above the snow.
CLEARANCE_RISE_FACTOR: Final = 2.0
# CHOICE architecture: the step to which the greatest clearance a line no layout clears fully is found, m.
CLEARANCE_STEP_M: Final = 0.1
# CHOICE architecture, rendering: the least distance the simulator draws between a lift's uphill and downhill rope,
# which it widens until its type's widest carrier passes the tower columns clear, m; no planning step reads it. Owner
# rule: a chairlift and a gondola share one gauge, which the simulator sizes for the widest chair, the 8-seater; a 3S
# lift's is theirs scaled up.
DETACHABLE_GAUGE_M: Final = 5.0
TRACK_GAUGE_M: Final[Mapping[LiftType, float]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: 2.0,
        LiftType.CHAIRLIFT: DETACHABLE_GAUGE_M,
        LiftType.GONDOLA: DETACHABLE_GAUGE_M,
        LiftType.THREE_S: THREE_S_SCALE * DETACHABLE_GAUGE_M,
        LiftType.AERIAL_TRAM: 10.0,
    }
)
assert set(TRACK_GAUGE_M) == set(LiftType)
# ENG: the regular slope of earth cut and fill banks in road works, 1 : 1.5 (the Regelboeschung of the German RAL and
# ZTV E-StB and the Austrian RVS earthworks), so 2 m of height per 3 m across: every graded bank rises or falls at this
# many metres per metre.
BANK_SLOPE: Final = 2.0 / 3.0
# CHOICE architecture: a bank's search for the terrain samples this many steps outward at a time.
BANK_BATCH_STEPS: Final = 16


class StationPlan(NamedTuple):
    """The level platform a station of one lift type stands on, and whether a cut under its rope leaves it."""

    back: float  # how far the platform reaches behind the line's end, m
    front: float  # how far it reaches along the line, m
    half: float  # its half width, m
    top: float  # how high the station stands above its platform, m
    notch: bool  # whether its rope leaves it through a cut


# Owner rule: each station's platform is the plan of the station the simulator draws on it, which the planner places
# clear of every other station and every other lift's cable clears by its clearance; its top is the drawn station's:
# a bull wheel at the station height, a hood whose roof rises 2 m above its rope, a tram hall 14.6 m high at its
# back whose roof rises at the station rope angle towards its exit (owner rule), its top at its front. A rope
# leaves a chairlift, gondola or aerial tram station through a cut and a surface lift's on the snow.
TRAM_HALL_BACK_M: Final = 14.6
TRAM_HALL_PLAN: Final = (9.0, 8.0, 9.0)  # behind the line's end, along it and half across, m
# Owner rule: a chairlift and a gondola share one hood, sized for the widest chair: an 8-seater 4.88 m wide with its
# frame, on ropes 6.38 m apart that clear the hood's centre pillar, so its half width holds half the gauge, half the
# chair and the column clearance (3.19 + 2.44 + 0.05 m, held to a quarter metre).
DETACHABLE_PLAN: Final = StationPlan(5.5, 17.6, 5.75, 8.0, notch=True)
# Owner rule: a 3S lift's station is the gondola's hood scaled up inside the tram's open hall, whose roof stays level at
# the tram hall's height at its back; the hall stands this far outside the hood behind it and either side, room for
# its back wall's base and its columns, and ends with the hood at its front, m.
THREE_S_HOOD_PLAN: Final = StationPlan(
    THREE_S_SCALE * DETACHABLE_PLAN.back,
    THREE_S_SCALE * DETACHABLE_PLAN.front,
    THREE_S_SCALE * DETACHABLE_PLAN.half,
    THREE_S_SCALE * DETACHABLE_PLAN.top,
    notch=True,
)
THREE_S_HALL_MARGIN_M: Final = 1.5
STATION_PLAN: Final[Mapping[LiftType, StationPlan]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: StationPlan(2.5, 2.5, 2.5, 6.25, notch=False),
        LiftType.CHAIRLIFT: DETACHABLE_PLAN,
        LiftType.GONDOLA: DETACHABLE_PLAN,
        LiftType.THREE_S: StationPlan(
            THREE_S_HOOD_PLAN.back + THREE_S_HALL_MARGIN_M,
            THREE_S_HOOD_PLAN.front,
            THREE_S_HOOD_PLAN.half + THREE_S_HALL_MARGIN_M,
            TRAM_HALL_BACK_M,
            notch=True,
        ),
        LiftType.AERIAL_TRAM: StationPlan(
            *TRAM_HALL_PLAN,
            TRAM_HALL_BACK_M + (TRAM_HALL_PLAN[0] + TRAM_HALL_PLAN[1]) * math.tan(math.radians(STATION_ROPE_ANGLE_DEG)),
            notch=True,
        ),
    }
)
assert set(STATION_PLAN) == set(LiftType)
# ENG, the station exit tower of detachable and surface lifts (owner rule: a deflection tower a few metres beyond the
# station): a surface lift's, chairlift's, gondola's or 3S lift's rope runs level from its station to an exit tower this
# far beyond the station front, m; the pylon planner's spans start there, where the rope leaves its station level.
EXIT_TOWER_M: Final = 5.0
# The types whose carriers detach from the haul rope in their stations, under a hood, by the plan of each one's hood;
# a surface lift's hangers and an aerial tram's cabins never detach.
HOOD_PLAN: Final[Mapping[LiftType, StationPlan]] = MappingProxyType(
    {LiftType.CHAIRLIFT: DETACHABLE_PLAN, LiftType.GONDOLA: DETACHABLE_PLAN, LiftType.THREE_S: THREE_S_HOOD_PLAN}
)
DETACHABLE: Final[frozenset[LiftType]] = frozenset(HOOD_PLAN)
# W: a detached carrier travels through its terminal at about 1 m/s (Wikipedia Detachable chairlift), m/s; owner rule:
# a chairlift's chair, a gondola's cabin and a 3S lift's cabin share this one station speed.
DETACHED_SPEED_M_S: Final = 1.0
# Owner rule: a chairlift's, gondola's or 3S lift's hood rests at its exit side on one round steel pillar this many of
# its half widths in from its front, between half and two thirds of the way from the station's back to its front; a
# detached carrier runs at the station speed from the line's end to the pillar and changes to the line speed from there
# to the front, so it leaves and enters its station at the line speed.
HOOD_PILLAR_HALVES: Final = 1.5
assert all(
    1.0 / 2.0 <= (p.back + p.front - HOOD_PILLAR_HALVES * p.half) / (p.back + p.front) <= 2.0 / 3.0
    for p in HOOD_PLAN.values()
)
# CHOICE architecture: the resolution of the station placement, m. Two stations' boxes that overlap by less stand wall
# to wall; each round of the least motion raises some pair's bound by more, so the rounds end.
STATION_TOUCH_M: Final = 0.25
MIN_LIFT_LENGTH_SPANS: Final = 3.0  # owner rule: minimum lift length = 3 s_min for placed and generated lifts
# Owner rule: every capacity the planner derives is rounded to the nearest 100 persons per hour, and never below one
# such step; a published or user-set capacity stays exactly as given, and an edit sets one in the same steps.
CAPACITY_STEP_PPH: Final = 100.0
# ENG, the design capacity range of circulating ropeways per type, its least and greatest, persons per hour: an edit
# sets a circulating lift's capacity within it, and one with none published or set takes its middle, rounded (owner
# design); a 3S lift's is the chairlift's and gondola's (owner rule); an aerial tram's follows from its length and has
# none.
CAPACITY_RANGE_PPH: Final[Mapping[LiftType, tuple[float, float]]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: (500.0, 2000.0),
        LiftType.CHAIRLIFT: (1000.0, 4000.0),
        LiftType.GONDOLA: (1000.0, 4000.0),
        LiftType.THREE_S: (1000.0, 4000.0),
    }
)
assert set(CAPACITY_RANGE_PPH) == set(LiftType) - SHUTTLES
# ENG, the carrier sizes of the lift types' current designs: a T-bar tows two persons per hanger (W de.wikipedia
# Schlepplift, Doppelbügel), a detachable chairlift seats six per chair (6-CLD) and a gondola ten per cabin (10-MGD),
# W en.wikipedia Gondola lift, Chairlift; an aerial tram carries 100 per cabin (W en.wikipedia Aerial tramway) and a 3S
# lift 30 (owner rule). Owner rule: a gondola, a 3S lift and an aerial tram always carry their type's persons, whatever
# a real lift publishes; a chairlift and a surface lift carry their type's where they hold no published or set
# persons, as every drawn or proposed one.
CARRIER_PERSONS: Final[Mapping[LiftType, int]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: 2,
        LiftType.CHAIRLIFT: 6,
        LiftType.GONDOLA: 10,
        LiftType.THREE_S: 30,
        LiftType.AERIAL_TRAM: 100,
    }
)
assert set(CARRIER_PERSONS) == set(LiftType)
# ENG, the persons per carrier lifts of a type are built with where they differ, one of which an edit sets (owner
# rule): a surface lift's hanger tows one on a J-bar or two on a T-bar (W de.wikipedia Schlepplift, Einerbügel and
# Doppelbügel), a chair seats two, four, six or eight (W de.wikipedia Sesselbahn, Zweier- bis Achtersesselbahn); a
# gondola, a 3S lift and an aerial tram are built with one cabin each, so they have none (owner rule).
CARRIER_SIZES: Final[Mapping[LiftType, tuple[int, ...]]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: (1, 2),
        LiftType.CHAIRLIFT: (2, 4, 6, 8),
        LiftType.GONDOLA: (),
        LiftType.THREE_S: (),
        LiftType.AERIAL_TRAM: (),
    }
)
assert set(CARRIER_SIZES) == set(LiftType)
assert all(CARRIER_PERSONS[t] in sizes for t, sizes in CARRIER_SIZES.items() if sizes)
# ENG, the design line speed of each lift type along its rope, m/s, never learned: a detachable chairlift or gondola
# runs at 6, a surface lift at 3, a 3S lift at 8 (owner rule) and an aerial tram at 12; the one speed of a lift's ride
# time, its carriers and its capacity, a real lift's too, whatever ride time it publishes.
LINE_SPEED_M_S: Final[Mapping[LiftType, float]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: 3.0,
        LiftType.CHAIRLIFT: 6.0,
        LiftType.GONDOLA: 6.0,
        LiftType.THREE_S: 8.0,
        LiftType.AERIAL_TRAM: 12.0,
    }
)
assert set(LINE_SPEED_M_S) == set(LiftType)
# ENG, the design dwell of a reversible aerial tram, never learned: its cabins wait this long in each station before
# they run again, the one dwell of its capacity and of its cabins in the simulator, s.
TRAM_DWELL_S: Final = 60.0

# alpinfans lift type -> lift type (ENG). Railways and children's lifts (rope tows, moving carpets) are excluded.
ALPINFANS_LIFT_TYPE: Final[Mapping[str, LiftType]] = MappingProxyType(
    {
        "drag_lift": LiftType.SURFACE_LIFT,
        "t-bar": LiftType.SURFACE_LIFT,
        "j-bar": LiftType.SURFACE_LIFT,
        "platter": LiftType.SURFACE_LIFT,  # alpinfans' own name, after OpenStreetMap's tag value
        "chair_lift": LiftType.CHAIRLIFT,
        "gondola": LiftType.GONDOLA,
        "mixed_lift": LiftType.GONDOLA,
        "cable_car": LiftType.AERIAL_TRAM,
        "funicular": LiftType.AERIAL_TRAM,  # owner rule: a rail shuttle loads as the aerial tram, a known limitation
    }
)
# Owner rule: alpinfans maps a 3S lift as a gondola, so a gondola publishing at least this many places per cabin is
# imported as a 3S lift, a funitel of as large cabins among them; every lift type is the image of the table and this.
THREE_S_FROM: Final = "gondola"
THREE_S_LEAST_PLACES: Final = 20.0
assert ALPINFANS_LIFT_TYPE[THREE_S_FROM] == LiftType.GONDOLA
assert {*ALPINFANS_LIFT_TYPE.values(), LiftType.THREE_S} == set(LiftType)
# Owner rule: the persons per carrier a real lift's mapped type fixes alone, whatever it publishes, one of its lift
# type's carrier sizes: every surface lift's hanger, alpinfans' j-bar and platter one, drawn as a J-bar, its t-bar
# and every other type two, drawn as a T-bar; a real lift of every other mapped type holds its published occupancy
# rounded to its type's carrier sizes.
ALPINFANS_TYPE_PERSONS: Final[Mapping[str, int]] = MappingProxyType(
    {"drag_lift": 2, "t-bar": 2, "j-bar": 1, "platter": 1, "rope_tow": 2, "magic_carpet": 2}
)
assert set(ALPINFANS_TYPE_PERSONS) == {k for k, v in ALPINFANS_LIFT_TYPE.items() if v == LiftType.SURFACE_LIFT} | {
    "rope_tow",
    "magic_carpet",
}
assert all(n in CARRIER_SIZES[LiftType.SURFACE_LIFT] for n in ALPINFANS_TYPE_PERSONS.values())  # every one a hanger
# The documented exclusions: railways are no ropeway, and the planner never designs with children's lifts (owner).
# Material ropeways (OSM aerialway=goods) and zip lines never reach alpinfans: OpenSkiMap's closed lift-type set, which
# this table and these exclusions cover exactly, has no type for them, so one would be an unknown type, a crash.
ALPINFANS_EXCLUDED_LIFT_TYPES: Final = frozenset({"railway", "rope_tow", "magic_carpet"})
# Children's lifts, imported as surface lifts only where one joins the network (owner).
ALPINFANS_CHILDREN_LIFT_TYPES: Final = frozenset({"rope_tow", "magic_carpet"})
assert ALPINFANS_CHILDREN_LIFT_TYPES <= ALPINFANS_EXCLUDED_LIFT_TYPES
# alpinfans piste grade -> run class (ENG, owner): its five grades fold into the three colours, novice into blue and
# expert into black, so every class is the image of a grade.
ALPINFANS_DIFFICULTY: Final[Mapping[str, RunClass]] = MappingProxyType(
    {
        "novice": RunClass.BLUE,
        "easy": RunClass.BLUE,
        "intermediate": RunClass.RED,
        "advanced": RunClass.BLACK,
        "expert": RunClass.BLACK,
    }
)
assert set(ALPINFANS_DIFFICULTY.values()) == set(RunClass)
assert not ALPINFANS_EXCLUDED_LIFT_TYPES & set(ALPINFANS_LIFT_TYPE)
# The planner designs with operating lifts and operating downhill runs (a documented rule of one function).
IMPORT_STATUS: Final = frozenset({"operating"})
IMPORT_RUN_USES: Final = frozenset({"downhill"})
# Only confirmed pistes: a piste grade of the mapping above, never a freeride, extreme or unclassified route but the
# continuation below, and never an ungroomed backcountry ski route; such routes stay in the dataset, never used.
IMPORT_RUN_GRADES: Final = frozenset(ALPINFANS_DIFFICULTY)
# The one unclassified piece imported: one that continues an imported graded piste of its name, its class the terrain's.
UNCLASSIFIED_RUN_GRADE: Final = "other"
# A freeride route, imported as black only where one joins the network, whatever use it is mapped for (owner).
FREERIDE_RUN_GRADE: Final = "freeride"
assert FREERIDE_RUN_GRADE not in IMPORT_RUN_GRADES
assert UNCLASSIFIED_RUN_GRADE not in IMPORT_RUN_GRADES
IMPORT_EXCLUDED_GROOMING: Final = frozenset({"backcountry"})

# Bounded retry of external transient download failures (CHOICE architecture, as in the browser).
RETRIES: Final = 3
RETRY_BACKOFF_S: Final = 1.5

# --- HF dataset ---------------------------------------------------------------------------------------------------
HF_AREAS_REPO: Final = "MichaelMedek/alpinfans_ski_areas"
UNASSIGNED_ID_PREFIX: Final = "cell:"  # the id of a FeatureCollection of features alpinfans assigns to no area
COORD_DECIMALS: Final = 6  # the dataset's coordinate precision
# ENG derived: the north-south length of one unit of the last coordinate decimal; the network compares lengths
# and heights no finer than the positions they come from.
COORD_STEP_M: Final = 10.0**-COORD_DECIMALS * METRES_PER_DEG
# CHOICE architecture, rendering: the simulator's ropes have a point at least this often along their line, m, so each
# span's sag draws smooth, evenly between every two cable vertices; the positions are kept to a centimetre, so a
# rope seen up close never wobbles: in plan, in height and in metres along the line.
ROPE_STEP_M: Final = 2.0
# CHOICE architecture: a rope's slope on either side of a tower's head is read over two steps this long, m, far
# shorter than any span, so the sign of its bend there is exact.
ROPE_SLOPE_STEP_M: Final = 0.1
ROPE_LONLAT_DECIMALS: Final = 7
ROPE_Z_DECIMALS: Final = 2
TOE_PRECISION_M: Final = 10.0**-ROPE_Z_DECIMALS  # CHOICE architecture, rendering: a toe to the heights' precision
ROPE_ALONG_DECIMALS: Final = 2
STITCH_TOL_M: Final = 3.0  # ENG endpoint chaining tolerance of the data build
# ENG owner design value: the least share of a real lift's line length, or of the rise of the lift it parts from, that
# a section of it needs to stand as a lift of its own; a smaller one is never split off, and drops off a surface lift.
LIFT_SECTION_SHARE: Final = 0.2
# The only lifts that ever get a mid station: an aerial tram, a funicular among them, and a surface lift never do.
MID_STATION_LIFTS: Final = frozenset({LiftType.CHAIRLIFT, LiftType.GONDOLA})
UNASSIGNED_CELL_DEG: Final = 0.25  # CHOICE architecture: dataset grid of the features alpinfans assigns to no area
BUILD_LIFT_LENGTH_MIN: Final = 0.99  # MEAS data-build gate: median stitched length / alpinfans length
BUILD_FRAGMENTED_MAX: Final = 0.02  # MEAS data-build gate: share of lifts with more than one part

# CHOICE architecture: the route rounds of one connect, the batches handed to the route workers one after another,
# that every connect of the must-join regression keeps within; a worker budget, so it stays out of the algorithm.
CONNECT_ROUNDS_MAX: Final = 20
# Owner rule: the search budget the hard 20 s Connect limit implies, in route batches of the slope-chain
# search, each one round trip to the route workers; every must-join connect finds its join within it on every lasso
# of the validation, and where the search finds no chain within it, the two-way lifts join.
CONNECT_CHAIN_BATCHES: Final = 12
# CHOICE architecture: the route batches one verifying round of the slope-chain search hands out at most, one for
# each system's most promising class and one for the other classes of those whose run failed.
CONNECT_VERIFY_BATCHES: Final = 2
# Owner rule: the station pairs within the longest lift line one Connect plans within the hard 20 s limit, above
# those of every must-join lasso; a lasso whose finer station lattice holds more is planned on the coarser one.
CONNECT_PAIRS_MAX: Final = 2**20

# --- learning and validation protocol (CHOICE protocol constants) -------------------------------------------------
LEARN_N_RESORTS: Final = 60
LEARN_COUNTRIES: Final = frozenset({"AT", "CH", "FR", "IT", "DE", "SI"})
LEARN_CENTRE_LON: Final = (5.5, 16.5)
LEARN_CENTRE_LAT: Final = (44.0, 48.2)
LEARN_MIN_KM: Final = 25.0
LEARN_BBOX: Final = (4.6, 42.8, 16.9, 48.4)
LEARN_UNTAKEN_MIN: Final = 0.6
LEARN_UMBRELLA_NAMES: Final = frozenset({"Dolomiti Superski", "Ski amadé"})
# The use alpinfans gives a mapped connection way, a walk between lifts and runs.
LEARN_CONNECTION_USE: Final = "connection"
LEARN_CONNECTOR_WORDS: Final = (
    "verbindung",
    "skiweg",
    "ziehweg",
    "zubringer",
    "connection",
    "liaison",
    "retour",
    "collegamento",
    "rientro",
    "skiroute",
    "piste de liaison",
)
VALID_N_RESORTS: Final = 20
VALID_COUNTRIES: Final = frozenset({"AT", "CH", "FR", "IT", "DE"})
VALID_KM: Final = (15.0, 120.0)
VALID_MIN_LIFTS: Final = 8
VALID_BBOX: Final = (4.7, 42.9, 16.9, 48.4)
VALID_ROUTER_LEN_M: Final = (400.0, 2500.0)
VALID_ROUTER_MIN_DROP_M: Final = 60.0
VALID_SKETCH_JITTER_M: Final = 40.0
VALID_RECALL_M: Final = 400.0
VALID_COVERAGE_M: Final = 150.0
# W statistical convention: the learned commonness tables hold every whole percentile, and a tail beyond the extreme
# percentile decays as the data do from the tail percentile to the extreme one.
COMMON_PERCENTILES: Final = 101
COMMON_TAIL_PCT: Final = 95
COMMON_EXTREME_PCT: Final = 99
# W Scott (1992), Multivariate Density Estimation: a d-variate Gaussian kernel density estimate of n points takes the
# sample covariance times n^(-2 / (d + 4)) as its kernel covariance. The type posterior's joint density has d = 2
# measures, the log length and the vertical of a line.
JOINT_MEASURES: Final = 2
# W statistical convention: a lift's typical range is p10-p90 of its type, its extreme range p1-p99; both are read
# off the commonness table of the same measure.
TYPICAL_PCT: Final = 90
# Definition, no free parameter: the serving radius is the median distance from a real skiable cell to its nearest
# run.
SERVE_RADIUS_PCT: Final = 50
PROTOCOL_SEED: Final = 20260101

# --- lakes: each mapped lake one flat sheet of water at its lowest shore ------------------------------------------
# CHOICE architecture, rendering: a lake's shore spline carries this many points from one pixel edge's midpoint to the
# next, both ends included, so a pond of one pixel reads as a round sheet and no shore steps.
SHORE_SPAN_POINTS: Final = 6
# CHOICE architecture: the water inside a lake crosses the protocol as rectangles of at most this many pixel squares
# along a row, so a large lake such as Lake Geneva stays small to send and draw while every piece stays small enough
# for the belts near it to be found by its bounding circle.
LAKE_RUN_SQUARES: Final = 32

# --- real place names -----------------------------------------------------------------------------------------------
# Derived from the frame's metres per degree (W equirectangular): the sphere radius whose degree of arc is
# METRES_PER_DEG, so place distances agree with every frame.
SPHERE_RADIUS_M: Final = METRES_PER_DEG * 180.0 / math.pi

# --- resort parts ---------------------------------------------------------------------------------------------------
# ENG, owner design: a further island of a loaded resort is a numbered part of it where its own share of the resort's
# slope and lift length, its circuit's and the loose objects only it reaches, is above this; a smaller one is no resort.
ISLAND_SHARE: Final = 0.10

# --- route planning -------------------------------------------------------------------------------------------------
# Owner rule: the route planner and the signs weigh a metre walked, downhill or uphill, as this many metres skied, so
# a way walks only where skiing round is longer by that factor.
WALK_COST: Final = 5.0

# --- project files ------------------------------------------------------------------------------------------------
PROJECT_FORMAT: Final = "ski-resort-designer-v2"
PROJECT_VERSION: Final = 11  # 2: a set difficulty and capacity; 3: real objects keep their imported source line;
# 4: real lifts keep their published occupancy; 5: every object stores whether its name is a placeholder;
# 6: a set difficulty is named blue, red or black; 7: whether a lift rides down; 8: real objects keep their sources,
# one per imported feature, so a slope joined at pass-through nodes keeps every part's; 9: an aerial tram stores no
# capacity, and a chairlift stores its seats; 10: every lift stores whether it rides down, up only unless the import, a
# lasso tool or Edit set it to ride down; 11: a chairlift's seats and a surface lift's persons per hanger are one
# stored persons per carrier

# --- glide: a skier on a run never comes to a stop --------------------------------------------------------------
GRAVITY_M_S2: Final = 9.81  # ENG standard gravity
KMH_PER_M_S: Final = 3.6  # ENG kilometres per hour in one metre per second
# W Wolfsperger, Meyer & Gilgien (2021), The snow-friction of freestyle skis and snowboards predicted from snow
# physical quantities, Front. Mech. Eng. 7:728722: alpine skis on winter snow (-1 to -20 C) glide at 0.04-0.06; the
# high end, so a run that glides at it glides on every groomed winter piste.
GLIDE_FRICTION: Final = 0.06
GLIDE_DRAG_AREA_M2: Final = 0.529  # W same study: the representative wind-tunnel drag area of its skiers
GLIDE_AIR_DENSITY_KG_M3: Final = 1.0  # W same study: the representative air density at ski-area altitude
GLIDE_MASS_KG: Final = 80.0  # W same study: the representative skier mass
# W Shealy, Ettlinger & Johnson (2005), How fast do winter sports participants travel on alpine slopes?, J. ASTM Int.
# 2(7): the mean speed of skiers on alpine slopes in 2003; skiers brake to it, so it caps the speed carried onwards.
GLIDE_CRUISE_KMH: Final = 44.5
# owner rule: a tucked skier's top speed, where gravity balances snow friction and air drag, on a typical blue slope and
# on a typical red or black one, km/h; the tuck's drag is fitted to them.
TUCK_TOP_BLUE_KMH: Final = 80.0
TUCK_TOP_RED_BLACK_KMH: Final = 120.0
# owner rule: one skating push brings a slower guest straight to this speed and does nothing to a faster one, km/h.
PUSH_KMH: Final = 20.0


# --- names: the place layer and the placeholders ----------------------------------------------------------------
# The OpenStreetMap tags that make a named feature a place of each kind, in priority order: a feature takes the kind
# of the first that matches (ENG: the OSM tagging of peaks, saddles, passes, ridges, valleys, huts, lakes and
# settlements; a water mapped as a fountain, river or basin is no lake).
PLACE_TAGS: Final[tuple[tuple[str, frozenset[str], PlaceKind], ...]] = (
    ("natural", frozenset({"peak"}), PlaceKind.PEAK),
    ("natural", frozenset({"saddle"}), PlaceKind.SADDLE),
    ("mountain_pass", frozenset({"yes"}), PlaceKind.COL),
    ("natural", frozenset({"ridge", "arete"}), PlaceKind.RIDGE),
    ("natural", frozenset({"valley"}), PlaceKind.VALLEY),
    ("tourism", frozenset({"alpine_hut", "wilderness_hut"}), PlaceKind.HUT),
    ("water", frozenset({"lake", "pond", "reservoir"}), PlaceKind.LAKE),
    (
        "place",
        frozenset(
            {
                "city",
                "town",
                "village",
                "hamlet",
                "isolated_dwelling",
                "farm",
                "locality",
                "suburb",
                "neighbourhood",
                "quarter",
            }
        ),
        PlaceKind.LOCALITY,
    ),
)
assert {k for _, _, k in PLACE_TAGS} == set(PlaceKind)
# Owner decision (architecture, no planning value): the placeholder an accepted object shows until it is named, "New
# <adjective> <noun> <type>", drawn from the combinations no object holds; a short and friendly vocabulary.
PLACEHOLDER_PREFIX: Final = "New"
PLACEHOLDER_ADJECTIVES: Final = (
    "brave",
    "bright",
    "calm",
    "cheerful",
    "clever",
    "cosy",
    "curious",
    "eager",
    "fluffy",
    "friendly",
    "funny",
    "gentle",
    "happy",
    "jolly",
    "kind",
    "lively",
    "lucky",
    "merry",
    "nimble",
    "patient",
    "playful",
    "proud",
    "quiet",
    "sunny",
    "swift",
    "tidy",
    "witty",
    "zesty",
)
PLACEHOLDER_NOUNS: Final = (
    "badger",
    "bear",
    "beaver",
    "chamois",
    "eagle",
    "falcon",
    "finch",
    "fox",
    "hare",
    "hedgehog",
    "ibex",
    "lynx",
    "marmot",
    "marten",
    "otter",
    "owl",
    "pika",
    "raven",
    "robin",
    "squirrel",
    "stoat",
    "swallow",
    "wolf",
    "wren",
)
assert len(set(PLACEHOLDER_ADJECTIVES)) == len(PLACEHOLDER_ADJECTIVES)
assert len(set(PLACEHOLDER_NOUNS)) == len(PLACEHOLDER_NOUNS)
# Owner rule: the one pattern of a generated name and of a placeholder, a place (or "New <adjective> <animal>") followed
# by the neutral noun of the object's kind, a lift "Lift" and a slope "Run", as a type change keeps the name and a
# run's name holds no difficulty: "Furgler Lift", "Furgler Run", "New funny bear Lift".
NAME_TYPE_NOUNS: Final[Mapping[Kind, str]] = MappingProxyType({Kind.LIFT: "Lift", Kind.SLOPE: "Run"})
assert set(NAME_TYPE_NOUNS) == {Kind.LIFT, Kind.SLOPE}

# Owner rule: a junction's sign lists at most this many lifts on each of its two sides.
SIGN_LIFTS: Final = 5
# ENG, owner design: a sign stands at its split where its foot lies within this far of both its runs' belts, m, so it
# decides which forks keep a sign; a free place farther from either lies beyond another piste or a station, where a
# skier no longer chooses between its runs. The nearest free place at a split lies within about a metre of both.
SIGN_SPLIT_M: Final = 2.0
# CHOICE architecture, rendering: a slope's edges, where its piste markers stand, are judged against every other
# slope's belt this often, m, and this many places at a time; no planning step reads them.
MARKER_STEP_M: Final = 1.0
MARKER_CHUNK: Final = 256
# CHOICE architecture: an edge is judged this far before each vertex too, on the segment that ends there, m.
MARKER_BEND_M: Final = 1e-3
# CHOICE architecture, rendering: a sign's foot is sought on rings round its junction this far apart, and this far
# apart on each ring, m; no planning step reads it.
SIGN_STEP_M: Final = 0.5
