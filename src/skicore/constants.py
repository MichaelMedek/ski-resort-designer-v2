# Copyright (c) 2026 Michael Medek
"""The single constants module: non-learned engineering values and protocol constants.

Every value carries its provenance tag (ENG, W, MEAS, owner rule, or CHOICE architecture and CHOICE protocol outside
the planning math) as documented in the algorithm theory; learned and calibrated values live in rules.json instead.
"""

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, NamedTuple

from skicore.kinds import Kind, LiftType, PlaceKind, RunClass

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
# CHOICE protocol: the points of the sketches the router is fitted and its corridor learned on; a sketch the
# planner builds itself (a moved run, a slopeline) has the same, so the fitted weights hold for it.
RESAMPLE_SKETCH_POINTS: Final = 6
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


# The line speed is no parameter here: each type's mean speed is learned from the published ride times (rules.json).
# W de.wikipedia Schlepplift: a surface lift's haul rope runs at about 6 to 7 m, so pylons 7 m and stations 6 m; every
# other value is an owner rule approved on a visual review of the pylons, clearances and sag of real lifts.
# Owner rule: the chairlift's, gondola's and tram's clearance and tallest pylon are 1.3 times the values first approved
# (8, 10 and 30 m; 18, 28 and 60 m), a tallest pylon rounded up to whole metres as every pylon stands in whole metres,
# as their carriers came too close to the terrain; a chair or cabin hangs its station height below the rope, so the
# clearance keeps a chair's seat 4.4 m and a cabin's floor 7 m above the snow. Owner rule: a clearance is the drop of
# the carriers below the rope and the ground margin under them, for a T-bar 3 m under its stowed hanger; and every sag
# is 30 % below the 0.05 and 0.06 first approved, rounded, as the cables sagged too far.
# CHOICE architecture, rendering: a stowed T-bar's lowest point hangs this far below the rope as the simulator draws
# it, rounded up, m.
TBAR_STOWED_DROP_M: Final = 1.5
TBAR_GROUND_M: Final = 3.0  # owner rule: the ground margin under a stowed T-bar, m
LIFT_PARAMS: Final[Mapping[LiftType, LiftParams]] = MappingProxyType(
    {  # owner rule pylons and cable, but for the W surface-lift heights above
        LiftType.SURFACE_LIFT: LiftParams(7.0, 6.0, 30.0, 100.0, TBAR_STOWED_DROP_M + TBAR_GROUND_M, 0.035),
        LiftType.CHAIRLIFT: LiftParams(24.0, 6.0, 50.0, 200.0, 10.4, 0.04),
        LiftType.GONDOLA: LiftParams(37.0, 6.0, 75.0, 300.0, 13.0, 0.04),
        LiftType.AERIAL_TRAM: LiftParams(78.0, 10.0, 100.0, float("inf"), 39.0, 0.04),
    }
)
assert set(LIFT_PARAMS) == set(LiftType)
# Owner rule: the types whose rope leaves its station level to an exit tower beyond the station's front; an aerial
# tram's track ropes run straight out of its hall.
LEVEL_EXIT: Final[frozenset[LiftType]] = frozenset({LiftType.SURFACE_LIFT, LiftType.CHAIRLIFT, LiftType.GONDOLA})
# Owner rule: a rope leaves its station at most this much steeper than the ground, the first pylon's top under the
# line at this angle from the rope's exit; where that line reaches the top of the type's lowest pylon ends the
# station's protected box, inside which the rope rises over the station's cut and keeps no clearance, deg.
STATION_ROPE_ANGLE_DEG: Final = 30.0
# CHOICE architecture: the step to which the greatest clearance a line no layout clears fully is found, m.
CLEARANCE_STEP_M: Final = 0.1
# CHOICE architecture, rendering: the least distance the simulator draws between a lift's uphill and downhill rope,
# which it widens until the carriers pass the tower columns clear, m; no planning step reads it.
TRACK_GAUGE_M: Final[Mapping[LiftType, float]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: 2.0,
        LiftType.CHAIRLIFT: 5.0,
        LiftType.GONDOLA: 5.5,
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
STATION_PLAN: Final[Mapping[LiftType, StationPlan]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: StationPlan(2.5, 2.5, 2.5, 6.25, notch=False),
        LiftType.CHAIRLIFT: StationPlan(5.0, 16.0, 5.0, 8.0, notch=True),
        LiftType.GONDOLA: StationPlan(5.5, 17.6, 5.25, 8.0, notch=True),
        LiftType.AERIAL_TRAM: StationPlan(
            *TRAM_HALL_PLAN,
            TRAM_HALL_BACK_M + (TRAM_HALL_PLAN[0] + TRAM_HALL_PLAN[1]) * math.tan(math.radians(STATION_ROPE_ANGLE_DEG)),
            notch=True,
        ),
    }
)
assert set(STATION_PLAN) == set(LiftType)
# ENG, the station exit tower of detachable and surface lifts (owner rule: a deflection tower a few metres beyond the
# station): a surface lift's, chairlift's or gondola's rope runs level from its station to an exit tower this far
# beyond the station front, m; the pylon planner's spans start there, where the rope leaves its station level.
EXIT_TOWER_M: Final = 5.0
# The types whose carriers detach from the haul rope in their stations, under a hood; a surface lift's hangers and an
# aerial tram's cabins never detach.
DETACHABLE: Final[frozenset[LiftType]] = frozenset({LiftType.CHAIRLIFT, LiftType.GONDOLA})
# W: a detached carrier travels through its terminal at about 1 m/s (Wikipedia Detachable chairlift), m/s; owner rule:
# a chairlift's chair and a gondola's cabin share this one station speed.
DETACHED_SPEED_M_S: Final = 1.0
# Owner rule: a chairlift's or gondola's hood rests at its exit side on one round steel pillar this many of its half
# widths in from its front, between half and two thirds of the way from the station's back to its front; a detached
# carrier runs at the station speed from the line's end to the pillar and changes to the line speed from there to the
# front, so it leaves and enters its station at the line speed.
HOOD_PILLAR_HALVES: Final = 1.5
assert all(
    1.0 / 2.0 <= (p.back + p.front - HOOD_PILLAR_HALVES * p.half) / (p.back + p.front) <= 2.0 / 3.0
    for p in (STATION_PLAN[t] for t in DETACHABLE)
)
# Owner rule: where two stations' plans overlap, the planner steps one back behind its node, its lift's line extended
# with it, this far at a time, at most this far, until they stand wall to wall.
STATION_SHIFT_STEP_M: Final = 0.25
STATION_SHIFT_MAX_M: Final = 60.0
MIN_LIFT_LENGTH_SPANS: Final = 3.0  # owner rule: minimum lift length = 3 s_min for placed and generated lifts
# Owner rule: every capacity the planner derives is rounded to the nearest 100 persons per hour, and never below one
# such step; a published or user-set capacity stays exactly as given.
CAPACITY_STEP_PPH: Final = 100.0
# ENG, the carrier sizes of the lift types' current designs: a T-bar tows two persons per hanger (W de.wikipedia
# Schlepplift, Doppelbügel), a detachable chairlift seats six per chair (6-CLD) and a gondola ten per cabin (10-MGD),
# W en.wikipedia Gondola lift, Chairlift; an aerial tram carries 100 per cabin (W en.wikipedia Aerial tramway); persons
# per carrier where a real lift publishes no occupancy.
CARRIER_PERSONS: Final[Mapping[LiftType, float]] = MappingProxyType(
    {
        LiftType.SURFACE_LIFT: 2.0,
        LiftType.CHAIRLIFT: 6.0,
        LiftType.GONDOLA: 10.0,
        LiftType.AERIAL_TRAM: 100.0,
    }
)
assert set(CARRIER_PERSONS) == set(LiftType)

# alpinfans lift type -> lift type (ENG). Railways and children's lifts (rope tows, moving carpets) are excluded.
ALPINFANS_LIFT_TYPE: Final[Mapping[str, LiftType]] = MappingProxyType(
    {
        "drag_lift": LiftType.SURFACE_LIFT,
        "t-bar": LiftType.SURFACE_LIFT,
        "j-bar": LiftType.SURFACE_LIFT,
        "platter": LiftType.SURFACE_LIFT,
        "chair_lift": LiftType.CHAIRLIFT,
        "gondola": LiftType.GONDOLA,
        "mixed_lift": LiftType.GONDOLA,
        "cable_car": LiftType.AERIAL_TRAM,
        "funicular": LiftType.AERIAL_TRAM,  # owner rule: a rail shuttle loads as the aerial tram, a known limitation
    }
)
assert set(ALPINFANS_LIFT_TYPE.values()) == set(LiftType)
# The documented exclusions: railways are no ropeway, and the planner never designs with children's lifts (owner).
# Material ropeways (OSM aerialway=goods) and zip lines never reach alpinfans: OpenSkiMap's closed lift-type set, which
# this table and these exclusions cover exactly, has no type for them, so one would be an unknown type, a crash.
ALPINFANS_EXCLUDED_LIFT_TYPES: Final = frozenset({"railway", "rope_tow", "magic_carpet"})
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
# Only confirmed pistes: a piste grade of the mapping above, never a freeride, extreme or unclassified route, and never
# an ungroomed backcountry ski route; such routes stay in the dataset and are never shown or used.
IMPORT_RUN_GRADES: Final = frozenset(ALPINFANS_DIFFICULTY)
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
# span's sag draws smooth; a point this near a cable vertex gives way to the vertex, so no rope has a segment of no
# length; the positions are kept to a centimetre, so a rope seen up close never wobbles: in plan, in height and in
# metres along the line.
ROPE_STEP_M: Final = 2.0
ROPE_VERTEX_GAP_M: Final = 0.1
# CHOICE architecture: a rope's slope on either side of a tower's head is read over two steps this long, m, far
# shorter than any span, so the sign of its bend there is exact.
ROPE_SLOPE_STEP_M: Final = 0.1
ROPE_LONLAT_DECIMALS: Final = 7
ROPE_Z_DECIMALS: Final = 2
TOE_PRECISION_M: Final = 10.0**-ROPE_Z_DECIMALS  # CHOICE architecture, rendering: a toe to the heights' precision
ROPE_ALONG_DECIMALS: Final = 2
STITCH_TOL_M: Final = 3.0  # ENG endpoint chaining tolerance of the data build
UNASSIGNED_CELL_DEG: Final = 0.25  # CHOICE architecture: dataset grid of the features alpinfans assigns to no area
BUILD_LIFT_LENGTH_MIN: Final = 0.99  # MEAS data-build gate: median stitched length / alpinfans length
BUILD_FRAGMENTED_MAX: Final = 0.02  # MEAS data-build gate: share of lifts with more than one part

# CHOICE architecture: the route rounds of one connect, the batches handed to the route workers one after another,
# that every connect of the must-join regression keeps within; a worker budget, so it stays out of the algorithm.
CONNECT_ROUNDS_MAX: Final = 20
# Owner rule: the search budget the hard 15 s Connect limit implies, in route batches of the slope-chain
# search, each one round trip to the route workers; every must-join connect finds its join within it on every lasso
# of the validation, and where the search finds no chain within it, the two-way lifts join.
CONNECT_CHAIN_BATCHES: Final = 9
# CHOICE architecture: the route batches one verifying round of the slope-chain search hands out at most, one for
# each system's most promising class and one for the other classes of those whose run failed.
CONNECT_VERIFY_BATCHES: Final = 2
# Owner rule: the station pairs within the longest lift line one Connect plans within the hard 15 s limit, above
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
# A connect case is also joined on lassos whose sides each shift by up to this share of its padding, one per seed.
VALID_CONNECT_JITTER: Final = 0.1
VALID_CONNECT_SEEDS: Final = 6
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
ROUTER_SEARCH_RUNS: Final = 150
PROTOCOL_SEED: Final = 20260101

# --- real place names -----------------------------------------------------------------------------------------------
# Derived from the frame's metres per degree (W equirectangular): the sphere radius whose degree of arc is
# METRES_PER_DEG, so place distances agree with every frame.
SPHERE_RADIUS_M: Final = METRES_PER_DEG * 180.0 / math.pi

# --- route planning -------------------------------------------------------------------------------------------------
# Owner rule: the route planner weighs a metre walked downhill as this many metres skied, and a metre walked uphill as
# the other, so a route walks only where skiing round is longer by that factor.
WALK_DOWN_COST: Final = 2.0
WALK_UP_COST: Final = 5.0

# --- project files ------------------------------------------------------------------------------------------------
PROJECT_FORMAT: Final = "ski-resort-designer-v2"
PROJECT_VERSION: Final = 8  # 2: a set difficulty and capacity; 3: real objects keep their imported source line;
# 4: real lifts keep their published occupancy; 5: every object stores whether its name is a placeholder;
# 6: a set difficulty is named blue, red or black; 7: whether a lift rides down; 8: real objects keep their sources,
# one per imported feature, so a slope joined at pass-through nodes keeps every part's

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
# CHOICE architecture, rendering: a slope's edges, where its piste markers stand, are judged against every other
# slope's belt this often, m, and this many places at a time; no planning step reads them.
MARKER_STEP_M: Final = 1.0
MARKER_CHUNK: Final = 256
# CHOICE architecture: an edge is judged this far before each vertex too, on the segment that ends there, m.
MARKER_BEND_M: Final = 1e-3
# CHOICE architecture, rendering: a sign's foot is sought along two parting runs this often, m; no planning step reads
# it.
SIGN_STEP_M: Final = 0.5
# CHOICE architecture: the places in a sign's fork are judged against every slope's belt this many at a time, nearest
# first, so the search measures only the belts round the first places that may be free.
SIGN_CHUNK: Final = 64
