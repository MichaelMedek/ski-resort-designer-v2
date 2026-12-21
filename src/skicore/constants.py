# Copyright (c) 2026 Michael Medek
"""The single constants module: non-learned engineering values and protocol constants.

Every value carries its provenance tag (ENG, W, MEAS, CHOICE) as documented in the algorithm theory; learned and
calibrated values live in rules.json instead.
"""

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, NamedTuple

from skicore.kinds import RUN_CLASS_ORDER, LiftType, RunClass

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
# Terrain windows: initial window margin and the margin of work beyond it, in degrees (CHOICE architecture).
WINDOW_MARGIN_DEG: Final = 0.05
EXTENSION_MARGIN_DEG: Final = 0.025
# Peak size of one candidate-by-sample matrix of line profiles; candidates are profiled in chunks below it, 32 MB
# (CHOICE architecture: far inside a Pyodide heap, large enough that numpy's per-call overhead stays negligible).
PROFILE_MATRIX_BYTES: Final = 32 * 2**20

# --- geometry windows and snapping ------------------------------------------------------------------------------
STEEP_LONG_M: Final = 300.0  # ENG steep300 window
STEEP_SHORT_M: Final = 100.0  # ENG steep100 window
SNAP_M: Final = 30.0  # ENG new and generated ends snap to existing nodes within this distance
CHAIKIN_PASSES: Final = 3  # W Chaikin smoothing passes
CUT_LIMIT_M: Final = 2.5  # ENG grading cut/fill limit at a piste edge
RESAMPLE_SKETCH_POINTS: Final = 6  # ENG a moved run is re-routed from its previous line resampled to 6 points
CORE_LIFT_MIN: Final = 5  # CHOICE core-warning threshold
MERGE_SPAN_MAX_M: Final = 500.0  # CHOICE node-merge span
# CHOICE architecture: the largest array one vectorised planning step holds, bytes. A step holds a few such arrays at
# once, so this keeps a lasso tool well inside the 4 GiB address space of the 32-bit WebAssembly runtime.
PLAN_ARRAY_BYTES: Final = 16 * 2**20


class WidthBand(NamedTuple):
    """The engineering width range of a run class, m."""

    w_min: float
    w_max: float


WIDTH_BAND: Final[Mapping[RunClass, WidthBand]] = MappingProxyType(
    {  # ENG
        RunClass.NOVICE: WidthBand(10.0, 25.0),
        RunClass.EASY: WidthBand(20.0, 35.0),
        RunClass.INTERMEDIATE: WidthBand(25.0, 40.0),
        RunClass.ADVANCED: WidthBand(20.0, 35.0),
        RunClass.EXPERT: WidthBand(20.0, 35.0),
    }
)
assert set(WIDTH_BAND) == set(RunClass)

RUN_COLOUR: Final[Mapping[RunClass, str]] = MappingProxyType(
    {
        RunClass.NOVICE: "green",
        RunClass.EASY: "blue",
        RunClass.INTERMEDIATE: "red",
        RunClass.ADVANCED: "black",
        RunClass.EXPERT: "black",
    }
)
assert tuple(RUN_COLOUR) == RUN_CLASS_ORDER


class LiftParams(NamedTuple):
    """Engineering parameters of one lift type."""

    pylon_height: float  # H_p, m
    station_height: float  # H_s, m
    span_min: float  # s_min, m
    span_max: float  # s_max, m (infinite for the aerial tram)
    clearance: float  # h_min, m
    sag: float  # sag factor
    speed: float  # m/s


LIFT_PARAMS: Final[Mapping[LiftType, LiftParams]] = MappingProxyType(
    {  # ENG pylons and cable; W Leitner and Wikipedia line speeds
        LiftType.SURFACE_LIFT: LiftParams(15.0, 5.0, 30.0, 100.0, 10.0, 0.05, 3.0),
        LiftType.CHAIRLIFT: LiftParams(25.0, 6.0, 50.0, 200.0, 15.0, 0.06, 5.0),
        LiftType.GONDOLA: LiftParams(35.0, 6.0, 75.0, 300.0, 20.0, 0.06, 6.0),
        LiftType.AERIAL_TRAM: LiftParams(60.0, 10.0, 100.0, float("inf"), 30.0, 0.06, 10.0),
        # A funicular has no pylons, spans or sag; its stations sit at the terrain and its cars run at 10 m/s (W).
        LiftType.FUNICULAR: LiftParams(0.0, 0.0, 100.0, float("inf"), 0.0, 0.0, 10.0),
    }
)
assert set(LIFT_PARAMS) == set(LiftType)
MIN_LIFT_LENGTH_SPANS: Final = 3.0  # ENG minimum lift length = 3 s_min for placed and generated lifts
CLEARANCE_SOFT_CAP: Final = 2.5  # ENG soft cap of the span clearance, in units of h_min
LADDER_CLEARANCE_SHARE: Final = 0.5  # ENG second ladder rung: 50 % clearance
LADDER_SPAN_FACTOR: Final = 2.0  # ENG third ladder rung: 2x span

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
        "funicular": LiftType.FUNICULAR,
    }
)
assert set(ALPINFANS_LIFT_TYPE.values()) == set(LiftType)
# The documented exclusions: railways are no ropeway, and the planner never designs with children's lifts (owner).
ALPINFANS_EXCLUDED_LIFT_TYPES: Final = frozenset({"railway", "rope_tow", "magic_carpet"})
# alpinfans piste grade -> run class (ENG).
ALPINFANS_DIFFICULTY: Final[Mapping[str, RunClass]] = MappingProxyType(
    {
        "novice": RunClass.NOVICE,
        "easy": RunClass.EASY,
        "intermediate": RunClass.INTERMEDIATE,
        "advanced": RunClass.ADVANCED,
        "expert": RunClass.EXPERT,
    }
)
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
COORD_DECIMALS: Final = 6  # the dataset's coordinate precision
# ENG derived: the north-south length of one unit of the last coordinate decimal; the network compares lengths
# and heights no finer than the positions they come from.
COORD_STEP_M: Final = 10.0**-COORD_DECIMALS * METRES_PER_DEG
STITCH_TOL_M: Final = 3.0  # ENG endpoint chaining tolerance of the data build
UNASSIGNED_CELL_DEG: Final = 0.25  # CHOICE grid cell of the features alpinfans assigns to no area
BUILD_LIFT_LENGTH_MIN: Final = 0.99  # MEAS data-build gate: median stitched length / alpinfans length
BUILD_FRAGMENTED_MAX: Final = 0.02  # MEAS data-build gate: share of lifts with more than one part

# --- learning and validation protocol (CHOICE protocol constants) -------------------------------------------------
LEARN_N_RESORTS: Final = 60
LEARN_COUNTRIES: Final = frozenset({"AT", "CH", "FR", "IT", "DE", "SI"})
LEARN_CENTRE_LON: Final = (5.5, 16.5)
LEARN_CENTRE_LAT: Final = (44.0, 48.2)
LEARN_MIN_KM: Final = 25.0
LEARN_BBOX: Final = (4.6, 42.8, 16.9, 48.4)
LEARN_UNTAKEN_MIN: Final = 0.6
LEARN_UMBRELLA_NAMES: Final = frozenset({"Dolomiti Superski", "Ski amadé"})
LEARN_MIN_RUN_M: Final = 300.0
LEARN_MIN_RUN_DROP_M: Final = 50.0
LEARN_MIN_RUN_GRADE: Final = 5.0
LEARN_MAX_RUN_SINUOSITY: Final = 2.0
LEARN_TOP_RADIUS_M: Final = 150.0  # runs starting within this distance of a lift top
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
# CHOICE free parameter: two lift lines within this angle of antiparallel that overlap along their direction run side
# by side in opposite directions.
OPPOSITE_ANGLE_DEG: Final = 25.0
ROUTER_SEARCH_RUNS: Final = 150
PROTOCOL_SEED: Final = 20260101

# --- real place names -----------------------------------------------------------------------------------------------
# ENG: the significance of every name statistic, a one-sided binomial test at the 1 % level.
NAME_TEST_ALPHA: Final = 0.01
# Definition: a word has at least two letters; a single letter is a label or an initial.
NAME_WORD_MIN_LETTERS: Final = 2
# W derived: the sphere radius whose degree of arc is METRES_PER_DEG, so place distances agree with every frame.
SPHERE_RADIUS_M: Final = METRES_PER_DEG * 180.0 / math.pi

# --- project files ------------------------------------------------------------------------------------------------
PROJECT_FORMAT: Final = "ski-resort-designer-v2"
PROJECT_VERSION: Final = 4  # 2: a set difficulty and capacity; 3: real objects keep their imported source line;
# 4: real lifts keep their published occupancy
