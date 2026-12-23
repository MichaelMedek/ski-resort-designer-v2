# Copyright (c) 2026 Michael Medek
"""Learn rules.json from the 60 learning resorts draped on EuroDEM (laptop only, deterministic).

Each domain is sampled with its full local context, so a relationship (nearest piste, station, run end) sees every
neighbour; a feature shared by domains counts once, its relationships taken in their union, in any domain order.
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import shutil
import subprocess
from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, assert_never, cast

import numpy as np
import scipy
from calibrate import Calibration, derived, entry, fit_all, r
from learn_names import name_rules
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree
from sets import (
    HF_DIR,
    ROOT,
    SELECTION_RULE,
    IndexRow,
    alpinfans_version,
    area,
    area_frame,
    area_path,
    area_window,
    assert_disjoint,
    built_utc,
    feature_ids,
    full_area,
    index,
    learning_set,
    report,
    validation_set,
)

from skicore.areas import AreaData, RealLift, RealRun
from skicore.capacity import cycle_capacity, interval_capacity
from skicore.constants import (
    ALPINFANS_DIFFICULTY,
    COMMON_EXTREME_PCT,
    COMMON_PERCENTILES,
    DEM_CELL_ARCSEC,
    IMPORT_STATUS,
    LEARN_CONNECTION_USE,
    LEARN_CONNECTOR_WORDS,
    M2_PER_KM2,
    METRES_PER_DEG,
    RESAMPLE_SKETCH_POINTS,
    SERVE_RADIUS_PCT,
    STEEP_LONG_M,
    TYPICAL_PCT,
)
from skicore.derive import new_cache
from skicore.extension import design_classes
from skicore.fields import lasso_fits, plan_grid, run_field, skiable_cells
from skicore.geo import (
    F64,
    Arr,
    LocalFrame,
    common_stretch_separation,
    compass_sector,
    frame_for,
    pair_distance,
    segments_cross_many,
)
from skicore.graph import SkiGraph, build_graph, core, strong_labels
from skicore.jsonvalue import Json, json_num, json_obj, load_json
from skicore.kinds import (
    CARRIER,
    COMPASS_ORDER,
    EXTENSION_CLASSES,
    GENERATABLE,
    PROFILES,
    RUN_CLASS_ORDER,
    Carrier,
    Kind,
    LiftMeasure,
    LiftType,
    RunClass,
    SiteMeasure,
    StationRole,
    profile_key,
)
from skicore.lifts import lower_first, profile_sag
from skicore.loading import AreaLoad, Identity, identity, import_areas, lift_stations, mapped_uphill
from skicore.model import Lift, Model, Source, empty_model
from skicore.patterns import (
    Adjacency,
    edge_adjacency,
    is_black,
    is_summit,
    is_valley,
    non_black_edges,
    purposes,
    reached_each,
    ski_edges,
    top_runs,
    walk_edges,
)
from skicore.polyline import (
    LineMeasure,
    cumulative_length,
    mean_deviation,
    measure,
    points_to_polyline,
    resample,
    resample_n,
)
from skicore.progress import Recorder
from skicore.router import corridor_edges
from skicore.rules import Rules, load_rules
from skicore.sites import Sites, cell_grades, cell_sides, site_measures
from skicore.terrain import DemWindow, elevation, gradient_at, to_cell
from skicore.terrain_file import cache_path

if TYPE_CHECKING:
    from numpy.typing import NDArray

LABEL = ALPINFANS_DIFFICULTY  # the one map, shared with the import
CALIBRATION_DEFAULTS = ROOT / "scripts" / "calibration_defaults.json"
HUB_NEIGHBOURS = 8  # nearest end points searched for the nearest end of another object
TRAM_DWELLS_S = 601  # dwell candidates 0..600 s in 1 s steps
# Stand in for the serving radius, the run length and the lift density while they are learned on the finished rules;
# the fields they are learned with never read them, and they are replaced before the rules are written.
UNLEARNED_RADIUS_M = 1.0
UNLEARNED_RUN_M = 1.0
UNLEARNED_LIFTS_PER_KM2 = 1.0
# Stand in likewise for the design patterns, which are measured on the finished network scales.
UNLEARNED_PURPOSE_WEIGHT = 1.0
UNLEARNED_TOP_CLASSES = 1.0
UNLEARNED_SHARE = 1.0
# The carrier-interval fit: a Nelder-Mead start (headway, boarding time per person, s), its tolerance and the rounding.
INTERVAL_START_S = (4.0, 0.7)
INTERVAL_TOL = 1e-8
INTERVAL_MAX_ITER = 100_000
HEADWAY_DECIMALS = 2
PER_PERSON_DECIMALS = 3
INTERVAL_OBJECTIVE = (
    "min sum |ln(3600 n / (a + b n)) - ln Q| over every learning-set lift of the type with a published capacity Q "
    "and occupancy n"
)

Key = tuple[str, str, bytes]  # (kind, base id, geometry): a feature's identity, the same in every domain holding it
EndKey = tuple[Key, int]  # one end of a feature: 0 its start or bottom, 1 its end or top
Record = tuple[Hashable, float]  # one relationship of a feature, an end or a pair, measured in one domain


def percentile(*, values: Sequence[float] | F64, q: float) -> float:
    """The q-th percentile of the values."""
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def pct(*, values: Sequence[float] | F64, q: float) -> float:
    """The q-th percentile of the values, rounded to the published precision."""
    return r(x=percentile(values=values, q=q))


def concat(*, arrays: list[F64]) -> F64:
    """The per-vertex arrays of many lines joined into one."""
    return np.concatenate(arrays)


def floats(*, a: F64) -> list[float]:
    """The values of a 1D array as Python floats."""
    return cast("list[float]", a.tolist())


def nearest(*, points: F64, targets: F64) -> F64:
    """The distance from each point to its nearest target.

    Returns:
        One distance per point.
    """
    d, _ = cKDTree(targets).query(points.reshape(-1, 2))
    return np.asarray(d, dtype=np.float64)


def span(*, a: F64, b: F64) -> float:
    """The planar distance between two points.

    Returns:
        The distance, m.
    """
    d = b - a
    h: F64 = np.hypot(d[0:1], d[1:2])
    return h.item(0)


def least(*, records: Iterable[Record]) -> list[float]:
    """Each identity's least value over the domains holding it: its relationship in the union of their contexts.

    A nearest distance in a union of point sets is the least of the per-set distances; a pair's value is the same in
    every domain. An identity without a finite value in any domain has no relationship and is dropped.

    Returns:
        One finite value per identity.
    """
    out: dict[Hashable, float] = {}
    for k, v in records:
        if k in out:
            out[k] = min(out[k], v)
        elif k not in out:
            out[k] = v
        else:
            msg = f"unreachable: identity {k!r} is recorded or not"
            raise ValueError(msg)
    return [v for v in out.values() if math.isfinite(v)]


@dataclass(frozen=True, eq=False)
class LearnRun:
    """One kept real run with its class and its measure on the terrain."""

    key: Key
    area_id: str  # the domain whose terrain and frame the measure lives in
    label: RunClass
    m: LineMeasure
    mapped_xy: F64  # the mapped line (oriented downhill), before the learning resample


@dataclass(frozen=True, eq=False)
class LearnLift:
    """One real lift with the geometry its learned ranges are taken from."""

    key: Key
    lift_type: LiftType
    af_type: str
    length: float
    rise: float
    top_z: float
    top_slope: float
    bottom_slope: float
    overshoot: float  # how far the ground under the line rises above the top station, m
    counter: float  # the ground's cumulative descent along the line from bottom to top, m
    sag: float  # the largest depth of the ground below the chord, as a share of the rise
    capacity: float  # 0: unpublished
    occupancy: float
    duration: float  # published ride time, s; 0: unpublished
    bottom_xy: F64
    top_xy: F64


@dataclass(frozen=True, eq=False)
class RunPiece:
    """One classified real run piece, whatever its shape, oriented downhill."""

    key: Key
    start: F64
    end: F64
    label: RunClass


@dataclass(frozen=True, eq=False)
class Endpoint:
    """One end of a real run or lift."""

    key: EndKey
    xy: F64
    z: float  # its bilinear terrain height, m
    is_lift: bool


@dataclass(frozen=True, eq=False)
class AreaSample:
    """Everything one learning domain holds, each list sorted by identity so pairs come in one order everywhere."""

    area_id: str
    runs: list[LearnRun]
    lifts: list[LearnLift]
    pieces: list[RunPiece]
    endpoints: list[Endpoint]
    exclusions: dict[Key, str]  # why each run piece is not a learning run, empty when it is kept
    frame: LocalFrame


_Entity = TypeVar("_Entity", LearnRun, LearnLift)


def unique(*, items: Iterable[_Entity]) -> list[_Entity]:
    """Each feature once by its identity, as first sampled in learning-set order."""
    out: dict[Key, _Entity] = {}
    for x in items:
        if x.key not in out:
            out[x.key] = x
    return list(out.values())


@dataclass(frozen=True)
class Steps:
    """The learning resample and gradient steps."""

    step: float
    h: float


def line_ground(*, window: DemWindow, frame: LocalFrame, a: F64, b: F64, step: float) -> F64:
    """The terrain height under the straight line from a to b, every `step` metres."""
    n = max(2, math.ceil(span(a=a, b=b) / step))
    pts = a + np.linspace(0.0, 1.0, n + 1)[:, None] * (b - a)
    lon, lat = frame.to_lonlat(x=pts[:, 0], y=pts[:, 1])
    return elevation(window=window, lon=lon, lat=lat)


def height_noise(*, window: DemWindow, lonlat: F64) -> F64:
    """How far the bilinear height departs from the height of the nearest DEM post at each point.

    Not the DEM's vertical error: the height change over the point's offset to its nearest post, at most half a cell
    each way, i.e. the height uncertainty of a place whose position is known only to the DEM's resolution.

    Returns:
        The absolute departure per point, m.
    """
    col, row = to_cell(lon=lonlat[:, 0], lat=lonlat[:, 1])
    i = np.asarray(np.rint(row - 0.5), dtype=np.intp)
    j = np.asarray(np.rint(col - 0.5), dtype=np.intp)
    post = window.cells(i=i, j=j)
    return np.abs(elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1]) - post)


def learning_steps() -> Steps:
    """Resample and gradient steps: half and a quarter of the coarser DEM cell side (terrain resolution protocol).

    Returns:
        The two steps, m.
    """
    side = DEM_CELL_ARCSEC / 3600.0 * METRES_PER_DEG
    return Steps(step=side / 2.0, h=side / 4.0)


def run_exclusion(*, run: RealRun) -> str:
    """Why a real run is not a learning run by its attributes.

    Returns:
        The reason, empty when the run is kept.
    """
    name = run.name.lower()
    if any(w in name for w in LEARN_CONNECTOR_WORDS):
        return "connector or ski path by name or use"
    elif run.diff not in LABEL:
        return "freeride or unclassified"
    elif run.diff in LABEL:
        return ""
    else:
        msg = "unreachable: a run's difficulty is a label or not"
        raise ValueError(msg)


def shape_exclusion(*, m: LineMeasure) -> str:
    """Why a real run is not a learning run by its shape: only a run spanning the long window has a steep300.

    Returns:
        The reason, empty when the run is kept.
    """
    if m.length < STEEP_LONG_M:
        return f"length < {STEEP_LONG_M:g} m"
    elif not m.length < STEEP_LONG_M:
        return ""
    else:
        msg = "unreachable: a run spans the long window or not"
        raise ValueError(msg)


@dataclass
class _RunPieces:
    """The run side of one area being sampled."""

    runs: list[LearnRun]
    endpoints: list[Endpoint]
    pieces: list[RunPiece]
    exclusions: dict[Key, str]


@dataclass(frozen=True)
class _Terrain:
    """One area's terrain, the frame its lines live in, the learning steps and the level tolerance runs orient by."""

    area_id: str
    window: DemWindow
    frame: LocalFrame
    steps: Steps
    level_eps_m: float


def _ends(*, key: Key, xy: F64, z: F64, is_lift: bool) -> list[Endpoint]:
    """The two ends of one oriented feature.

    Returns:
        The start (or bottom) and the end (or top).
    """
    return [Endpoint(key=(key, k), xy=xy[k, :], z=z.item(k), is_lift=is_lift) for k in (0, 1)]


def _sample_runs(*, a: AreaData, terrain: _Terrain) -> _RunPieces:
    """Orient, classify and measure every run of an area.

    Returns:
        The kept runs, the end points, the classified run pieces and each piece's exclusion.
    """
    window, frame, steps = terrain.window, terrain.frame, terrain.steps
    out = _RunPieces(runs=[], endpoints=[], pieces=[], exclusions={})
    for run in a.runs:
        key = identity(kind=Kind.SLOPE, source_id=run.source_id, line=run.lonlat)
        ends_ll = run.lonlat[[0, -1], :]
        z_ends = elevation(window=window, lon=ends_ll[:, 0], lat=ends_ll[:, 1])
        xy = frame.xy_of(lonlat=run.lonlat)
        uphill = mapped_uphill(z_ends=z_ends, eps=terrain.level_eps_m)  # the one orientation rule import uses too
        if uphill:
            order = slice(None, None, -1)
        elif not uphill:
            order = slice(None)
        else:
            assert_never(uphill)
        xy, z_ends = xy[order], z_ends[order]
        out.endpoints += _ends(key=key, xy=xy[[0, -1], :], z=z_ends, is_lift=False)
        if run.diff in LABEL:  # topology and k count every classified run piece, whatever its shape
            out.pieces.append(RunPiece(key=key, start=xy[0, :], end=xy[-1, :], label=LABEL[run.diff]))
        why = run_exclusion(run=run)
        m = measure(window=window, frame=frame, xy=resample(xy=xy, step=steps.step), gradient_h=steps.h)
        if not why:
            why = shape_exclusion(m=m)
        out.exclusions[key] = why
        if not why:
            out.runs.append(LearnRun(key=key, area_id=terrain.area_id, label=LABEL[run.diff], m=m, mapped_xy=xy))
    return out


def _learn_lift(*, key: Key, lift: RealLift, terrain: _Terrain, xy: F64, z: F64) -> LearnLift:
    """One oriented real lift measured on the terrain."""
    window, frame, steps = terrain.window, terrain.frame, terrain.steps
    gx, gy = gradient_at(window=window, frame=frame, xy=xy, h=steps.h)
    slope = 100.0 * np.hypot(gx, gy)
    ground = line_ground(window=window, frame=frame, a=xy[0, :], b=xy[1, :], step=steps.step)
    return LearnLift(
        key=key,
        lift_type=lift.lift_type,
        af_type=lift.af_type,
        length=pair_distance(a=frame.lonlat_of(xy=xy[:1, :]), b=frame.lonlat_of(xy=xy[1:, :])).item(0),
        rise=z.item(1) - z.item(0),
        top_z=z.item(1),
        top_slope=slope.item(1),
        bottom_slope=slope.item(0),
        overshoot=float(np.max(ground)) - z.item(1),
        counter=-float(np.sum(np.minimum(np.diff(ground), 0.0), dtype=np.float64)),
        sag=profile_sag(ground=ground),
        capacity=lift.capacity,
        occupancy=lift.occupancy,
        duration=lift.duration,
        bottom_xy=xy[0, :],
        top_xy=xy[1, :],
    )


def sample_area(*, area_id: str, a: AreaData, steps: Steps, level_eps_m: float) -> AreaSample:
    """Everything one domain holds: kept runs, lifts, classified run pieces and object end points."""
    window = area_window(boxes=(a.bbox,))
    frame = area_frame(a=a)
    terrain = _Terrain(area_id=area_id, window=window, frame=frame, steps=steps, level_eps_m=level_eps_m)
    pieces = _sample_runs(a=a, terrain=terrain)
    endpoints = pieces.endpoints
    lifts: list[LearnLift] = []
    for lift in a.lifts:
        key = identity(kind=Kind.LIFT, source_id=lift.source_id, line=np.vstack(lift.parts))
        st = lift_stations(lift=lift)
        z = elevation(window=window, lon=st[:, 0], lat=st[:, 1])
        if not lower_first(z=z):
            st, z = st[::-1], z[::-1]
        xy = frame.xy_of(lonlat=st)
        endpoints += _ends(key=key, xy=xy, z=z, is_lift=True)
        lifts.append(_learn_lift(key=key, lift=lift, terrain=terrain, xy=xy, z=z))
    return AreaSample(
        area_id=area_id,
        runs=sorted(pieces.runs, key=lambda x: x.key),
        lifts=sorted(lifts, key=lambda x: x.key),
        pieces=sorted(pieces.pieces, key=lambda x: x.key),
        endpoints=sorted(endpoints, key=lambda x: x.key),
        exclusions=pieces.exclusions,
        frame=frame,
    )


def class_bounds(*, runs: list[LearnRun]) -> list[float]:
    """The steep300 class boundaries: midpoints between neighbouring class medians.

    Returns:
        One boundary per pair of neighbouring classes.
    """
    med = [
        float(np.median(np.asarray([x.m.steep300 for x in runs if x.label == c], dtype=np.float64)))
        for c in RUN_CLASS_ORDER
    ]
    return [r(x=0.5 * (med[k] + med[k + 1])) for k in range(len(med) - 1)]


def _upper_bound(*, bounds: list[float], i: int) -> float:
    """The upper steep300 boundary of the i-th class; the steepest class has none."""
    bounded = i < len(bounds)
    if bounded:
        return bounds[i]
    elif not bounded:
        return float("inf")
    else:
        assert_never(bounded)


def run_rules(*, runs: list[LearnRun], bounds: list[float]) -> dict[str, Json]:
    """The learned run table per class."""
    out: dict[str, Json] = {}
    for i, cls in enumerate(RUN_CLASS_ORDER):
        ms = [x.m for x in runs if x.label == cls]
        upper = _upper_bound(bounds=bounds, i=i)
        cross = concat(arrays=[m.cross for m in ms])
        out[cls.value] = {
            "target": pct(values=concat(arrays=[m.grade for m in ms]), q=50),
            "cap100": pct(values=[m.steep100 for m in ms], q=75),
            "cap300": r(x=min(pct(values=[m.steep300 for m in ms], q=75), upper)),
            "cross_ok": pct(values=cross, q=50),
            "cross_max": pct(values=cross, q=90),
            "n": len(ms),
        }
    return out


def aspect_weights(*, runs: list[LearnRun]) -> dict[str, Json]:
    """The share of fall-line bearings per compass sector, relative to the most frequent sector.

    Returns:
        The weight per compass direction.
    """
    bearings = concat(arrays=[x.m.fall_bearing for x in runs])
    sector = compass_sector(bearing=bearings)
    counts = np.bincount(sector, minlength=len(COMPASS_ORDER)).astype(np.float64)
    top = float(np.max(counts))
    return {c.value: r(x=counts.item(k) / top) for k, c in enumerate(COMPASS_ORDER)}


def _p5(*, values: list[float]) -> dict[str, Json]:
    return {k: pct(values=values, q=q) for k, q in (("p1", 1), ("p10", 10), ("p50", 50), ("p90", 90), ("p99", 99))}


def _shares(*, lifts: list[LearnLift]) -> dict[LiftType, float]:
    """The generated share per type; the first absorbs the rounding so the rounded shares sum to exactly one.

    Returns:
        The share per generatable type.
    """
    serious = [x for x in lifts if x.lift_type in GENERATABLE]
    share = {t: r(x=sum(1 for x in serious if x.lift_type == t) / len(serious)) for t in GENERATABLE}
    share[GENERATABLE[0]] = r(x=1.0 - sum(share[t] for t in GENERATABLE[1:]))
    return share


def interval_fit(*, lifts: list[LearnLift], lift_type: LiftType) -> dict[str, Json]:
    """The headway a and boarding time per person b that minimise the summed |ln(pred / Q)| of the carrier model.

    Least absolute deviations in log space is the estimator consistent with the median |ln| error the backtest gates;
    a and b are fitted as logarithms, so both stay positive.

    Args:
        lifts: Every learning-set lift.
        lift_type: The interval carrier type.

    Returns:
        The interval table with its sample count and objective.

    Raises:
        RuntimeError: The optimiser did not converge.
    """
    fit = [x for x in lifts if x.lift_type == lift_type and x.capacity > 0 and x.occupancy > 0]
    n = np.asarray([x.occupancy for x in fit], dtype=np.float64)
    log_q = np.log(np.asarray([x.capacity for x in fit], dtype=np.float64))

    def loss(p: F64) -> float:
        a, b = np.exp(p)
        pred = interval_capacity(n=n, headway_s=float(a), per_person_s=float(b))
        return float(np.sum(np.abs(np.log(pred) - log_q)))

    res = minimize(
        loss,
        x0=np.log(np.asarray(INTERVAL_START_S, dtype=np.float64)),
        method="Nelder-Mead",
        options={"xatol": INTERVAL_TOL, "fatol": INTERVAL_TOL, "maxiter": INTERVAL_MAX_ITER},
    )
    converged = bool(res.success)
    if not converged:
        msg = f"{lift_type} carrier interval did not converge: {res.message}"
        raise RuntimeError(msg)
    elif converged:
        a, b = np.exp(np.asarray(res.x, dtype=np.float64))
    else:
        assert_never(converged)
    report(line=f"{lift_type} interval a = {a:.4f} s, b = {b:.5f} s on {len(fit)} lifts, sum |ln| {res.fun:.4f}")
    return {
        "headway_s": round(float(a), HEADWAY_DECIMALS),
        "per_person_s": round(float(b), PER_PERSON_DECIMALS),
        "n": len(fit),
        "objective": INTERVAL_OBJECTIVE,
    }


def interval_entry(*, lifts: list[LearnLift], lift_type: LiftType) -> Json:
    """The learned carrier interval of an interval carrier type, null for every other type.

    Args:
        lifts: Every learning-set lift.
        lift_type: The lift type.

    Returns:
        The interval table or None.
    """
    model = CARRIER[lift_type]
    if model == Carrier.INTERVAL:
        return interval_fit(lifts=lifts, lift_type=lift_type)
    elif model in {Carrier.CYCLE, Carrier.MEDIAN}:
        return None
    else:
        assert_never(model)


def _share_of(*, share: dict[LiftType, float], lift_type: LiftType) -> float | None:
    """The learned share of a generatable type among serious lifts; a type the planner never generates has none."""
    generated = lift_type in GENERATABLE
    if generated:
        return share[lift_type]
    elif not generated:
        return None
    else:
        assert_never(generated)


def _band(*, table: list[Json], pct_hi: int) -> list[Json]:
    """The central range of a commonness table from p(100 - pct_hi) to p(pct_hi)."""
    return [table[COMMON_PERCENTILES - 1 - pct_hi], table[pct_hi]]


def mean_speeds(*, lifts: list[LearnLift]) -> F64:
    """Each lift's mean speed between its stations: its inclined length over its published ride time.

    The median of these is the speed whose ride time L_incl / v has the least median log error against the published
    ride times, the error measure of the capacity validation.

    Returns:
        The speed of every lift with a published ride time, m/s.
    """
    timed = [x for x in lifts if x.duration > 0]
    length = np.asarray([np.hypot(x.length, x.rise) for x in timed], dtype=np.float64)
    return np.asarray(length / np.asarray([x.duration for x in timed], dtype=np.float64), dtype=np.float64)


def lift_rules(*, lifts: list[LearnLift]) -> dict[str, Json]:
    """The learned lift table per type.

    Returns:
        The table keyed by lift type.
    """
    share = _shares(lifts=lifts)
    out: dict[str, Json] = {}
    for t in LiftType:
        ls = [x for x in lifts if x.lift_type == t and x.length > 0]
        length = [x.length for x in ls]
        incl = [100.0 * x.rise / x.length for x in ls]
        vert = [x.rise for x in ls]
        cap = [x.capacity for x in ls if x.capacity > 0]
        occ = [x.occupancy for x in ls if x.occupancy > 0]
        # The summaries are read off the same table the commonness ranks by, so the two never drift apart.
        tab = {
            k: _table(values=v, what=f"lift {t.value} {k}")
            for k, v in (("length", length), ("inclination", incl), ("vertical", vert))
        }
        out[t.value] = {
            **{k: _band(table=tab[k], pct_hi=TYPICAL_PCT) for k in tab},
            "extreme": {k: _band(table=tab[k], pct_hi=COMMON_EXTREME_PCT) for k in tab},
            "overshoot_max": pct(values=[x.overshoot for x in ls], q=95),
            "counter_max": pct(values=[x.counter for x in ls], q=95),
            "capacity": _p5(values=cap),
            "occupancy": {k: pct(values=occ, q=q) for k, q in (("p10", 10), ("p50", 50), ("p90", 90))},
            "speed": pct(values=mean_speeds(lifts=ls), q=50),
            "n": len(ls),
            "share": _share_of(share=share, lift_type=t),
            "interval": interval_entry(lifts=lifts, lift_type=t),
        }
    return out


def _table(*, values: Sequence[float], what: str) -> list[Json]:
    """Every whole percentile of the finite values: the commonness table of one measure.

    Plus infinity is a legitimate extreme beyond every percentile (a level lift's sag, a lift top with no other station
    in its domain); NaN or minus infinity is a broken measurement and stops learning.

    Args:
        values: The measurements.
        what: The measure, for the error.

    Raises:
        SystemExit: A measurement is NaN or minus infinity.
    """
    v = np.asarray(values, dtype=np.float64)
    broken = int(np.count_nonzero(np.isnan(v) | np.isneginf(v)))
    if broken:
        msg = f"{what}: {broken} measurements are no number"
        raise SystemExit(msg)
    elif not broken:
        table: list[Json] = [pct(values=v[np.isfinite(v)], q=q) for q in range(COMMON_PERCENTILES)]
        return table
    else:
        assert_never(broken)


def _skiable_xy(*, smp: AreaSample, rules: Rules) -> tuple[F64, float] | None:
    """The (x, y) of each skiable cell of a domain's hull, and the cell area.

    The skiable cells are those of the convex hull of the domain's lifts and runs that a slopeline of an admitted class
    joins to them, either way, on the planning grid.

    Args:
        smp: A learning domain with runs.
        rules: The finished rules, whose planning grid and skiing graphs the fields run on.

    Returns:
        The cells' (x, y), m, and the area of one cell, m2, or None when no lasso can plan the hull.
    """
    runs_xy = np.vstack([x.m.xy for x in smp.runs])
    pts = np.vstack(
        [np.asarray([x.bottom_xy, x.top_xy], dtype=np.float64).reshape(-1, 2) for x in smp.lifts] + [runs_xy]
    )
    hull = pts[ConvexHull(pts).vertices]
    fits = lasso_fits(lasso_xy=hull, rules=rules)
    if not fits:
        return None
    elif fits:
        pg = plan_grid(
            window=area_window(boxes=(area(area_id=smp.area_id).bbox,)), frame=smp.frame, lasso_xy=hull, rules=rules
        )
        cells = pg.cells_of(xy=pts)
        sources = np.unique(cells[cells >= 0])
        fields = [
            run_field(pg=pg, sources=sources, run_class=c, reverse=rev)
            for c in EXTENSION_CLASSES
            for rev in (True, False)
        ]
        skiable = skiable_cells(pg=pg, fields=fields)
        return pg.xy(cells=np.flatnonzero(skiable)), pg.terrain.step**2
    else:
        assert_never(fits)


def serving(*, samples: list[AreaSample], rules: Rules) -> tuple[float, float, float]:
    """The serving radius (the median distance from a real skiable cell to its nearest run) and two medians.

    A domain whose hull no lasso can plan is left out, as no extension ever holds that much.

    Args:
        samples: The learning domains.
        rules: The finished rules, whose planning grid and skiing graphs the fields run on.

    Returns:
        The radius, m, the median over the domains of their run length per length of generatable lift, m per m, and
        the median over them of the number of those lifts per skiable area, per km2.
    """
    per: list[tuple[F64, list[F64]]] = []
    run_m: list[float] = []
    density: list[float] = []
    # Lazily, domain by domain: a domain with runs and generatable lifts whose hull a lasso can plan.
    candidates = ((smp, [x for x in smp.lifts if x.lift_type in GENERATABLE]) for smp in samples)
    hulls = ((smp, lifts, _skiable_xy(smp=smp, rules=rules)) for smp, lifts in candidates if smp.runs and lifts)
    for smp, lifts, (xy, cell) in ((smp, lifts, cells) for smp, lifts, cells in hulls if cells is not None):
        per.append((xy, [x.m.xy for x in smp.runs]))
        run_m.append(sum(x.m.length for x in smp.runs) / sum(x.length for x in lifts))
        density.append(len(lifts) / (len(xy) * cell / M2_PER_KM2))
    d = [np.asarray(cKDTree(np.vstack(runs)).query(xy)[0], dtype=np.float64) for xy, runs in per]
    radius = float(np.percentile(np.concatenate(d), SERVE_RADIUS_PCT))
    return (
        r(x=radius),
        r(x=float(np.median(np.asarray(run_m, dtype=np.float64)))),
        r(x=float(np.median(np.asarray(density, dtype=np.float64)))),
    )


@dataclass(frozen=True)
class LiftContext:
    """What one generatable lift's purposes rest on in one domain; two domains that share the lift combine theirs."""

    back: frozenset[RunClass]  # the classes of the runs from its top that lead back to its own bottom
    classes: frozenset[RunClass]  # the classes of the runs its top serves
    connect: bool  # its top reaches another lift's bottom on skis
    summit: bool
    valley: bool

    def joined(self, *, other: "LiftContext") -> "LiftContext":
        """The lift in both domains at once: whatever either network gives it, it has."""
        return LiftContext(
            back=self.back | other.back,
            classes=self.classes | other.classes,
            connect=self.connect or other.connect,
            summit=self.summit or other.summit,
            valley=self.valley or other.valley,
        )


@dataclass(frozen=True)
class DomainPatterns:
    """The design patterns of one learning domain: per generatable lift, then over its strongly connected core."""

    lifts: dict[Identity, LiftContext]  # each generatable lift by its feature identity, with its context here
    non_black: float | None  # the share of the core's lifts a skier circulates on without a black run; None: no core
    connections: tuple[int, int]  # (black-only, all) lift-to-lift connections on skis within the core


def _core_lifts(*, graph: SkiGraph, model: Model) -> list[Lift]:
    """The lifts of the largest core area of the whole network, by its number of lifts."""
    areas = core(graph=graph, model=model)
    own = [
        (areas.labels.item(graph.index(node_id=x.bottom)), x)
        for x in model.lifts.values()
        if areas.in_core(u=graph.index(node_id=x.bottom), v=graph.index(node_id=x.top))
    ]
    if not own:
        return []
    elif own:
        biggest = Counter(lab for lab, _ in own).most_common(1)[0][0]
        return [x for lab, x in own if lab == biggest]
    else:
        msg = "unreachable: a core holds lifts or not"
        raise ValueError(msg)


def _circulating(*, graph: SkiGraph, lifts: list[Lift], edges: Arr) -> float:
    """The share of the lifts whose stations lie in the largest strongly connected component of the given edges."""
    labels = strong_labels(graph=graph, keep=edges)
    held = Counter(
        labels.item(graph.index(node_id=x.bottom))
        for x in lifts
        if labels.item(graph.index(node_id=x.bottom)) == labels.item(graph.index(node_id=x.top))
    )
    if not held:
        return 0.0
    elif held:
        return held.most_common(1)[0][1] / len(lifts)
    else:
        msg = "unreachable: a component holds lifts or not"
        raise ValueError(msg)


def _connections(*, graph: SkiGraph, lifts: list[Lift], ski: Adjacency, clean: Adjacency) -> tuple[int, int]:
    """(black-only, all) ordered pairs of distinct lifts whose second's bottom the first's top reaches on skis.

    Args:
        graph: The network graph.
        lifts: The lifts.
        ski: The adjacency of the runs and walks.
        clean: The adjacency of the walks and the runs that are not black.
    """
    tops = np.asarray([graph.index(node_id=x.top) for x in lifts], dtype=np.intp)
    bottoms = np.asarray([graph.index(node_id=x.bottom) for x in lifts], dtype=np.intp)
    by_ski = reached_each(adj=ski, sources=tops)[:, bottoms]
    by_clean = reached_each(adj=clean, sources=tops)[:, bottoms]
    np.fill_diagonal(by_ski, val=False)
    return int(np.count_nonzero(by_ski & ~by_clean)), int(np.count_nonzero(by_ski))


def _lift_profiles(*, graph: SkiGraph, model: Model, window: DemWindow, rules: Rules) -> dict[Identity, LiftContext]:
    """The context of every generatable lift's purposes and top classes, by the identity of its feature.

    Args:
        graph: The network graph.
        model: The domain as imported.
        window: Its terrain.
        rules: The finished network scales.

    Returns:
        Each lift's context, by the identity of its feature.
    """
    classes = design_classes(model=model, window=window, rules=rules, cache=new_cache())
    lifts = [x for x in model.lifts.values() if x.lift_type in GENERATABLE]
    tops = np.asarray([graph.index(node_id=x.top) for x in lifts], dtype=np.intp)
    bottoms = np.asarray([graph.index(node_id=x.bottom) for x in lifts], dtype=np.intp)
    every_bottom = np.asarray(sorted({graph.index(node_id=x.bottom) for x in model.lifts.values()}), dtype=np.intp)
    walked = reached_each(adj=edge_adjacency(graph=graph, edges=walk_edges(graph=graph), reverse=False), sources=tops)
    skied = reached_each(adj=edge_adjacency(graph=graph, edges=ski_edges(graph=graph), reverse=False), sources=tops)
    back = reached_each(adj=edge_adjacency(graph=graph, edges=ski_edges(graph=graph), reverse=True), sources=bottoms)
    out: dict[Identity, LiftContext] = {}
    for k, x in enumerate(lifts):
        runs = top_runs(graph=graph, classes=classes, at=walked[k], back_to=back[k])
        others = every_bottom[every_bottom != bottoms.item(k)]
        top, bottom = model.nodes[x.top], model.nodes[x.bottom]
        out[_lift_key(lift=x)] = LiftContext(
            back=runs.back,
            classes=runs.classes,
            connect=bool(skied[k][others].any()),
            summit=is_summit(window=window, lonlat=top.lonlat, z=top.z, rules=rules),
            valley=is_valley(window=window, lonlat=bottom.lonlat, z=bottom.z, rules=rules),
        )
    return out


def _lift_key(*, lift: Lift) -> Identity:
    """The identity of an imported real lift's feature, the same in every domain that holds it.

    Its kind, base id and imported stations.

    Raises:
        ValueError: The lift has no source; every lift of an imported domain is real.
    """
    if lift.source is None:
        msg = f"unreachable: the imported lift {lift.id} has no source"
        raise ValueError(msg)
    elif isinstance(lift.source, Source):
        return identity(kind=Kind.LIFT, source_id=lift.source.id, line=lift.source.line)
    else:
        assert_never(lift.source)


def domain_patterns(*, area_id: str, rules: Rules) -> DomainPatterns:
    """One learning domain imported as the app imports it, its network built, and its design patterns measured.

    Args:
        area_id: The learning domain.
        rules: The finished network scales.
    """
    a = area(area_id=area_id)
    window = area_window(boxes=(a.bbox,))
    model = import_areas(
        model=empty_model(alpinfans_version=alpinfans_version()),
        load=AreaLoad(areas=[a], loaded=[]),
        window=window,
        rules=rules,
        progress=Recorder(events=[]),
    )
    graph = build_graph(model=model, window=window, rules=rules)
    lifts = _lift_profiles(graph=graph, model=model, window=window, rules=rules)
    core = _core_lifts(graph=graph, model=model)
    if not core:
        return DomainPatterns(lifts=lifts, non_black=None, connections=(0, 0))
    elif core:
        classes = design_classes(model=model, window=window, rules=rules, cache=new_cache())
        black = frozenset(s for s, c in classes.items() if is_black(run_class=c))
        ski = ski_edges(graph=graph)
        clean = non_black_edges(graph=graph, black=black)
        return DomainPatterns(
            lifts=lifts,
            non_black=_circulating(graph=graph, lifts=core, edges=clean),
            connections=_connections(
                graph=graph,
                lifts=core,
                ski=edge_adjacency(graph=graph, edges=ski, reverse=False),
                clean=edge_adjacency(graph=graph, edges=ski & clean, reverse=False),
            ),
        )
    else:
        msg = "unreachable: a domain has a core or not"
        raise ValueError(msg)


def combined_lifts(*, per: list[DomainPatterns]) -> list[LiftContext]:
    """Every generatable lift of the domains once, by the identity of its feature, its contexts in all of them joined.

    Overlapping learning domains hold the same real lift, which would otherwise count once per domain.

    Args:
        per: The domains' patterns.

    Returns:
        The lifts' joined contexts, in the order of their identities.
    """
    merged: dict[Identity, LiftContext] = {}
    for d in per:
        for key, ctx in d.lifts.items():
            merged[key] = _merged(merged=merged, key=key, ctx=ctx)
    return [merged[k] for k in sorted(merged)]


def _merged(*, merged: dict[Identity, LiftContext], key: Identity, ctx: LiftContext) -> LiftContext:
    """A lift's context combined with the one an earlier domain gave it, or its own where none did."""
    if key in merged:
        return merged[key].joined(other=ctx)
    elif key not in merged:
        return ctx
    else:
        msg = "unreachable: a lift was seen before or not"
        raise ValueError(msg)


def pattern_rules(*, rows: tuple[IndexRow, ...], rules: Rules) -> tuple[Json, float, Json]:
    """The design patterns of real lifts and networks, each generatable lift once with all its domains' contexts.

    Profile shares, add-one smoothed (Laplace) so none is impossible, relative to the commonest; the median run classes
    a top serves; the median share of core lifts skied without a black run; the pooled share of lift links needing one.

    Args:
        rows: The learning domains.
        rules: The finished rules, whose network scales the networks are built with.

    Returns:
        The profile weights, the top's median class count and the two network shares.
    """
    per = [domain_patterns(area_id=row.id, rules=rules) for row in rows]
    contexts = combined_lifts(per=per)
    counts = Counter(
        profile_key(purposes=purposes(back=c.back, connect=c.connect, summit=c.summit, valley=c.valley))
        for c in contexts
    )
    smoothed = {k: counts[k] + 1 for k in PROFILES}
    top = max(smoothed.values())
    weights: dict[str, Json] = {k: r(x=v / top) for k, v in smoothed.items()}
    shares = [d.non_black for d in per if d.non_black is not None]
    bad, total = (sum(d.connections[k] for d in per) for k in (0, 1))
    network: dict[str, Json] = {
        "non_black_share": r(x=float(np.median(np.asarray(shares, dtype=np.float64)))),
        "black_only_share": r(x=bad / total),
    }
    classes = float(np.median(np.asarray([len(c.classes) for c in contexts], dtype=np.float64)))
    return weights, r(x=classes), network


def commonness_rules(*, lifts: list[LearnLift]) -> dict[str, Json]:
    """The learned distributions that rank generated lifts and choose their type.

    Every line measure per generatable type and each type's real lines as the points of its joint density; the serving
    statistics are learned on the finished rules and stand in here.
    """
    tables: dict[str, Json] = {}
    joint: dict[str, Json] = {}
    for t in GENERATABLE:
        ls = [x for x in lifts if x.lift_type == t and x.length > 0]
        pts = sorted((r(x=x.length), r(x=x.rise)) for x in ls)  # sorted, so the learning order never shows
        joint[t.value] = {"length": [a for a, _ in pts], "vertical": [b for _, b in pts]}
        by: dict[LiftMeasure, list[float]] = {
            LiftMeasure.LENGTH: [x.length for x in ls],
            LiftMeasure.INCLINATION: [100.0 * x.rise / x.length for x in ls],
            LiftMeasure.VERTICAL: [x.rise for x in ls],
            LiftMeasure.TOP_SLOPE: [x.top_slope for x in ls],
            LiftMeasure.BOTTOM_SLOPE: [x.bottom_slope for x in ls],
            LiftMeasure.TOP_ELEV: [x.top_z for x in ls],
            LiftMeasure.SAG: [x.sag for x in ls],
        }
        tables[t.value] = {m.value: _table(values=by[m], what=f"lift {t.value} {m.value}") for m in LiftMeasure}
    return {
        "lifts": tables,
        "joint": joint,
        "serve_radius_m": UNLEARNED_RADIUS_M,
        "run_per_lift_m": UNLEARNED_RUN_M,
        "lifts_per_km2": UNLEARNED_LIFTS_PER_KM2,
        "purpose": dict.fromkeys(PROFILES, UNLEARNED_PURPOSE_WEIGHT),
        "top_classes": UNLEARNED_TOP_CLASSES,
        "network": {"non_black_share": UNLEARNED_SHARE, "black_only_share": UNLEARNED_SHARE},
    }


@dataclass(frozen=True)
class TramFit:
    """The learned aerial-tram table and how well its dwell fits."""

    rules: dict[str, Json]
    n: int
    err: float


def tram_rules(*, lifts: list[LearnLift], lift_table: dict[str, Json]) -> TramFit:
    """The dwell that minimises the median relative error of Q = 3600 n / (L_incl / v + dwell), in 1 s steps.

    Args:
        lifts: The learning lifts.
        lift_table: The learned lift table, whose aerial-tram speed v every tram's ride time is built with.

    Returns:
        The tram table with the number of fitted trams and the median relative error.
    """
    tram_entry = json_obj(value=lift_table[LiftType.AERIAL_TRAM.value], where="lifts.aerial_tram")
    speed = json_num(value=tram_entry["speed"], where="lifts.aerial_tram.speed")
    trams = [x for x in lifts if x.lift_type == LiftType.AERIAL_TRAM and x.capacity > 0 and x.occupancy > 0]
    length = np.asarray([x.length for x in trams], dtype=np.float64)
    rise = np.asarray([x.rise for x in trams], dtype=np.float64)
    ride = np.hypot(length, rise) / speed
    n = np.asarray([x.occupancy for x in trams], dtype=np.float64)
    q = np.asarray([x.capacity for x in trams], dtype=np.float64)
    err = [float(np.median(np.abs(cycle_capacity(n=n, cycle=ride + d) - q) / q)) for d in range(TRAM_DWELLS_S)]
    best = int(np.argmin(np.asarray(err, dtype=np.float64)))
    return TramFit(rules={"dwell_s": float(best)}, n=len(trams), err=r(x=min(err)))


def topology_rules(*, samples: list[AreaSample]) -> dict[str, Json]:
    """Station-to-run distances, each lift against every domain holding it."""
    top_d: list[Record] = []
    bottom_d: list[Record] = []
    for smp in (x for x in samples if x.pieces and x.lifts):
        starts = np.asarray([p.start for p in smp.pieces], dtype=np.float64)
        ends = np.asarray([p.end for p in smp.pieces], dtype=np.float64)
        tops = np.asarray([x.top_xy for x in smp.lifts], dtype=np.float64)
        bottoms = np.asarray([x.bottom_xy for x in smp.lifts], dtype=np.float64)
        keys = [x.key for x in smp.lifts]
        top_d += zip(keys, floats(a=nearest(points=tops, targets=starts)), strict=True)
        bottom_d += zip(keys, floats(a=nearest(points=bottoms, targets=ends)), strict=True)
    return {
        "top_to_run_start_p75": pct(values=least(records=top_d), q=75),
        "bottom_to_run_end_p75": pct(values=least(records=bottom_d), q=75),
    }


def _end_gaps(*, smp: AreaSample) -> list[Record]:
    """Per end point, the gap to the nearest end of another object.

    Returns:
        The gaps, keyed by end point.
    """
    pts = np.asarray([e.xy for e in smp.endpoints], dtype=np.float64)
    owner_id = {o: i for i, o in enumerate(dict.fromkeys(e.key[0] for e in smp.endpoints))}
    owners = np.asarray([owner_id[e.key[0]] for e in smp.endpoints], dtype=np.int64)
    k = min(HUB_NEIGHBOURS, len(pts))
    d, idx = cast("tuple[F64, NDArray[np.intp]]", cKDTree(pts).query(pts, k=k))
    other = owners[idx] != owners[:, None]
    has = np.any(other, axis=1)
    dh = d[has]
    first = cast("NDArray[np.intp]", np.argmax(other[has], axis=1))
    gaps = floats(a=dh[np.arange(len(dh)), first])
    return [(smp.endpoints[i].key, v) for i, v in zip(np.flatnonzero(has).tolist(), gaps, strict=True)]


def _station_gaps(*, smp: AreaSample) -> list[Record]:
    """Per lift station, the distance to the nearest run end.

    Returns:
        The distances, keyed by lift end point.
    """
    is_lift = np.asarray([e.is_lift for e in smp.endpoints], dtype=np.bool_)
    mixed = bool(np.any(is_lift)) and bool(np.any(~is_lift))
    if not mixed:
        return []
    elif mixed:
        pts = np.asarray([e.xy for e in smp.endpoints], dtype=np.float64)
        dist = floats(a=nearest(points=pts[is_lift], targets=pts[~is_lift]))
        return [(smp.endpoints[i].key, v) for i, v in zip(np.flatnonzero(is_lift).tolist(), dist, strict=True)]
    else:
        assert_never(mixed)


def _transfer_heights(*, smp: AreaSample, link_m: float) -> list[Record]:
    """Per pair of stations of two different lifts at most the link distance apart, their height difference.

    Returns:
        The height differences, keyed by the station pair.
    """
    st = [e for e in smp.endpoints if e.is_lift]
    pts = np.asarray([e.xy for e in st], dtype=np.float64).reshape(-1, 2)
    pairs = cKDTree(pts).query_pairs(r=link_m, output_type="ndarray")
    return [
        ((min(st[i].key, st[j].key), max(st[i].key, st[j].key)), abs(st[i].z - st[j].z))
        for i, j in pairs.tolist()
        if st[i].key[0] != st[j].key[0]
    ]


def connection_rows() -> tuple[IndexRow, ...]:
    """The domains whose mapped connection ways learning reads: every index area outside the validation set.

    The learning domains alone hold too few such ways for a 99th percentile, and no validation domain is read.
    """
    held_out = {row.id for row in validation_set()}
    return tuple(x for x in index() if x.id not in held_out)


def held_out_ids() -> frozenset[Identity]:
    """Every feature identity of the validation set: learning reads none of them, whatever area also holds it."""
    return frozenset().union(*(feature_ids(area_id=row.id) for row in validation_set()))


def connection_lengths() -> list[Record]:
    """The length of every operating mapped connection way outside the validation set: the walks the map records.

    Returns:
        The lengths in each way's own frame, keyed by the way's identity.
    """
    return connection_ways(rows=connection_rows(), held_out=held_out_ids())


def connection_ways(*, rows: tuple[IndexRow, ...], held_out: frozenset[Identity]) -> list[Record]:
    """The length of every operating mapped connection way of the domains that is not a held-out feature.

    Overlapping areas hold features of the validation domains, so a way is held out by its identity, not its area.

    Args:
        rows: The domains whose ways are read.
        held_out: The feature identities no learning reads.

    Returns:
        The lengths in each way's own frame, keyed by the way's identity.
    """
    out: list[Record] = []
    for row in rows:
        for run in full_area(area_id=row.id).runs:
            key = identity(kind=Kind.SLOPE, source_id=run.source_id, line=run.lonlat)
            if run.use == LEARN_CONNECTION_USE and run.status in IMPORT_STATUS and key not in held_out:
                xy = frame_for(lonlat=run.lonlat).xy_of(lonlat=run.lonlat)
                out.append((key, float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))))
    return out


def hub_rules(*, samples: list[AreaSample], connections: list[Record], level_eps_m: float) -> dict[str, Json]:
    """The network's scales learned from the object end points and the mapped connection ways.

    Merge p75 gap to another object's end; link p95 station to run end; walk p99 connection way; level p95 end height
    noise (nearby ends differ by relief); transfer p95 height step of two lifts' stations within link.
    """
    gaps = least(records=[g for smp in samples for g in _end_gaps(smp=smp)])
    station = least(records=[s for smp in samples for s in _station_gaps(smp=smp)])
    link_m = pct(values=station, q=95)
    transfer = least(records=[t for smp in samples for t in _transfer_heights(smp=smp, link_m=link_m)])
    return {
        "merge_m": pct(values=gaps, q=75),
        "link_m": link_m,
        "walk_m": pct(values=least(records=connections), q=99),
        "level_eps_m": level_eps_m,
        "transfer_dz_m": pct(values=transfer, q=95),
    }


def _run_grades(*, a: AreaData, window: DemWindow, frame: LocalFrame) -> F64:
    """The grade of every DEM cell a domain's runs cross, each run sampled at half the DEM cell's shorter side.

    Returns:
        The grades, %.
    """
    out: list[F64] = [np.zeros(0)]
    for run in a.runs:
        lat = run.lonlat.item(0, 1)
        pts = frame.lonlat_of(xy=resample(xy=frame.xy_of(lonlat=run.lonlat), step=min(cell_sides(lat=lat)) / 2.0))
        col, row = to_cell(lon=pts[:, 0], lat=pts[:, 1])
        ij = np.unique(np.column_stack((np.floor(row), np.floor(col))).astype(np.intp), axis=0)
        out.append(cell_grades(window=window, i=ij[:, 0], j=ij[:, 1], lat=lat))
    return np.concatenate(out)


def _stations_of(*, a: AreaData, window: DemWindow) -> dict[tuple[Identity, StationRole], tuple[F64, float]]:
    """Each generatable real lift's two stations, oriented as import orients them, by lift identity and role.

    Returns:
        The (lon, lat) and height of every station.
    """
    out: dict[tuple[Identity, StationRole], tuple[F64, float]] = {}
    for lift in (x for x in a.lifts if x.lift_type in GENERATABLE):
        key = identity(kind=Kind.LIFT, source_id=lift.source_id, line=np.vstack(lift.parts))
        st = lift_stations(lift=lift)
        z = elevation(window=window, lon=st[:, 0], lat=st[:, 1])
        if not lower_first(z=z):
            st, z = st[::-1], z[::-1]
        out[key, StationRole.BOTTOM] = (st[0, :], z.item(0))
        out[key, StationRole.TOP] = (st[1, :], z.item(1))
    return out


def site_rules(*, rows: tuple[IndexRow, ...], link_m: float) -> dict[str, Json]:
    """The ground real stations stand on: the rock grade beyond every real run, and each site measure per role.

    Every generatable real lift's stations count once, however many learning domains hold the lift.

    Args:
        rows: The learning domains.
        link_m: The learned link distance, the site radius.
    """
    every = np.concatenate(
        [
            _run_grades(
                a=area(area_id=row.id),
                window=area_window(boxes=(area(area_id=row.id).bbox,)),
                frame=area_frame(a=area(area_id=row.id)),
            )
            for row in rows
        ]
    )
    rock = float(np.max(every[np.isfinite(every)]))
    measured: dict[StationRole, list[Sites]] = {role: [] for role in StationRole}
    seen: set[tuple[Identity, StationRole]] = set()
    for row in rows:
        a = area(area_id=row.id)
        window = area_window(boxes=(a.bbox,))
        here = _stations_of(a=a, window=window)
        for role in StationRole:
            keys = sorted(k for k in here if k[1] == role and k not in seen)
            seen.update(keys)
            ll = np.asarray([here[k][0] for k in keys], dtype=np.float64).reshape(-1, 2)
            z = np.asarray([here[k][1] for k in keys], dtype=np.float64)
            held = bool(keys)
            if held:
                measured[role].append(site_measures(window=window, lonlat=ll, z=z, radius=link_m, rock_grade=rock))
            elif not held:
                pass  # every station of this role was counted in an earlier domain
            else:
                assert_never(held)
    out: dict[str, Json] = {"rock_grade": r(x=rock)}
    for role in StationRole:
        out[role.value] = {
            m.value: _table(
                values=np.concatenate([x.of(measure=m) for x in measured[role]]).tolist(),
                what=f"sites.{role.value}.{m.value}",
            )
            for m in SiteMeasure
        }
    return out


def learning_inputs(*, rows: tuple[IndexRow, ...]) -> list[Path]:
    """Every data file learning reads: the index, the version, and the area file of every domain it reads.

    The domains are the learning set's, every domain whose connection ways the walk distance is learned from, and
    every validation domain, whose feature identities learning reads to hold them out.

    Returns:
        The paths, each once, the index and version first, then the areas by id.
    """
    consumed = {row.id for row in (*rows, *connection_rows(), *validation_set())}
    return [HF_DIR / "index.json", HF_DIR / "version.json", *(area_path(area_id=a) for a in sorted(consumed))]


def _git_head() -> str:
    """The `git rev-parse HEAD` output.

    Raises:
        ValueError: git or a HEAD commit is missing.
    """
    git = shutil.which("git")
    if git is None:
        msg = "git is needed to record the learning code's revision"
        raise ValueError(msg)
    elif isinstance(git, str):
        head = subprocess.run([git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout
        if not head.strip():
            msg = "git rev-parse HEAD returned no commit"
            raise ValueError(msg)
        elif head.strip():
            return head
        else:
            msg = "unreachable: HEAD names a commit or not"
            raise ValueError(msg)
    else:
        assert_never(git)


def provenance(*, rows: tuple[IndexRow, ...]) -> str:
    """The git HEAD, a content hash of the learning inputs, the DEM's identity and the numerical runtime.

    The hash covers the package, the scripts and every data file learning reads, so it identifies a dirty tree too; the
    DEM is named by size and sha256, the runtime by the python, numpy and scipy versions behind the values.

    Returns:
        "<HEAD> sha256:<hex> dem:<bytes>:sha256:<hex> python:<v> numpy:<v> scipy:<v>".
    """
    head = _git_head()
    code = [p for d in (ROOT / "src" / "skicore", ROOT / "scripts") for p in d.rglob("*") if p.is_file()]
    data = learning_inputs(rows=rows)
    digest = hashlib.sha256()
    # Bytecode and tool or OS caches (.mypy_cache, .DS_Store) are no learning input and change between runs.
    sources = (p for p in code if not any(n == "__pycache__" or n.startswith(".") for n in p.relative_to(ROOT).parts))
    for path in sorted(sources) + data:
        body = path.read_bytes()
        digest.update(f"{path.relative_to(ROOT).as_posix()}\0{len(body)}\0".encode())
        digest.update(body)
    dem = cache_path()
    with dem.open("rb") as fh:
        dem_hex = hashlib.file_digest(fh, "sha256").hexdigest()
    runtime = f"python:{platform.python_version()} numpy:{np.__version__} scipy:{scipy.__version__}"
    return f"{head.strip()} sha256:{digest.hexdigest()} dem:{dem.stat().st_size}:sha256:{dem_hex} {runtime}"


def turn_limit(*, runs: list[LearnRun], step: float) -> float:
    """The p99 turn between consecutive routing-step segments of real runs.

    Returns:
        The turn, degrees.
    """
    turns: list[F64] = []
    for x in runs:
        d = np.diff(resample(xy=x.mapped_xy, step=step), axis=0)
        a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        turns.append(np.abs((np.diff(a) + 180.0) % 360.0 - 180.0))  # empty below two segments
    return percentile(values=concat(arrays=turns), q=99)


def station_distances(*, samples: list[AreaSample], merge_m: float) -> tuple[list[float], list[float]]:
    """Distances from each real serious lift top to the nearest distinct other top and to the other lifts' stations.

    Stations within the merge distance count as one hub.

    Returns:
        The top-to-top and the top-to-station distances, one per lift.
    """
    near_top: list[Record] = []
    to_net: list[Record] = []
    lifts_of = ([x for x in smp.lifts if x.lift_type in GENERATABLE] for smp in samples)
    for serious in (lifts for lifts in lifts_of if len(lifts) > 1):
        keys = [x.key for x in serious]
        tops = np.asarray([x.top_xy for x in serious], dtype=np.float64)
        stations = np.vstack((np.asarray([x.bottom_xy for x in serious], dtype=np.float64), tops))
        d = np.hypot(tops[:, None, 0] - stations[None, :, 0], tops[:, None, 1] - stations[None, :, 1])
        own = np.arange(len(serious))
        d[own, own] = np.inf  # a lift's own bottom
        d[own, own + len(serious)] = np.inf  # and its own top
        d[d <= merge_m] = np.inf
        near_top += zip(keys, floats(a=cast("F64", np.min(d[:, len(serious) :], axis=1))), strict=True)
        to_net += zip(keys, floats(a=cast("F64", np.min(d, axis=1))), strict=True)
    return least(records=near_top), least(records=to_net)


def side_by_side_gaps(*, samples: list[AreaSample], same_direction: bool) -> F64:
    """Each real serious lift's nearest other lift running beside it in the same or in the opposite direction.

    The gap is the mean separation over the common stretch, so no angle decides; only the nearest neighbour counts, so
    the statistic does not grow with the domain. Crossing pairs belong to the crossing rule.

    Returns:
        One gap per lift that has such a neighbour.
    """
    near: list[Record] = []
    for smp in samples:
        ls = [x for x in smp.lifts if x.lift_type in GENERATABLE]
        b0 = np.asarray([x.bottom_xy for x in ls], dtype=np.float64).reshape(-1, 2)
        b1 = np.asarray([x.top_xy for x in ls], dtype=np.float64).reshape(-1, 2)
        for i, x in enumerate(ls):
            sep, same = common_stretch_separation(a0=x.bottom_xy, a1=x.top_xy, b0=b0, b1=b1)
            crossing = segments_cross_many(a0=x.bottom_xy[None, :], a1=x.top_xy[None, :], b0=b0, b1=b1)[0, :]
            beside = (same == same_direction) & ~crossing
            beside[i] = False
            near.append((x.key, float(np.min(sep[beside], initial=np.inf))))
    return np.asarray(least(records=near), dtype=np.float64)


def run_gaps(*, samples: list[AreaSample], link_m: float) -> F64:
    """Mean distance between pairs of distinct real runs that start within the walk-link distance of one lift top.

    Args:
        samples: The sampled learning domains.
        link_m: The learned walk-link distance, the reach of a station onto the runs it serves.

    Returns:
        One mean distance per pair.
    """
    gaps: dict[tuple[Key, Key], float] = {}
    for smp in (x for x in samples if x.runs):
        tree = cKDTree(np.asarray([x.m.xy[0, :] for x in smp.runs], dtype=np.float64))  # indexed like smp.runs
        for lift in smp.lifts:
            near = sorted(tree.query_ball_point(lift.top_xy, r=link_m))
            for n, i in enumerate(near):
                for j in near[n + 1 :]:
                    a, b = smp.runs[i], smp.runs[j]
                    if a.key != b.key and (a.key, b.key) not in gaps:  # a pair's gap is the same in every domain
                        gaps[a.key, b.key] = mean_deviation(line_xy=a.m.xy, ref_xy=b.m.xy)
    return np.asarray(list(gaps.values()), dtype=np.float64)


def escalation(*, base: Calibration) -> Calibration:
    """The penalty escalation from the router weights: a heuristic stopping rule, not a dominance bound.

    Doubling stops once the grade weight at the cap exceeds the other per-metre weights at unit penalty; a cross
    penalty beyond its maximum exceeds 1 and the turn cost is not counted, so it does not bound the other terms.
    """
    w = {
        k: json_num(value=base[k]["value"], where=f"calibration {k}")
        for k in ("router_w_cross", "router_w_sketch", "router_w_back", "grade_above_w")
    }
    others = 1.0 + w["router_w_cross"] + w["router_w_sketch"] + w["router_w_back"]
    return {
        "escalation_factor": derived(value=2.0, objective="doubling of exponential search (Bentley and Yao 1976)"),
        "escalation_count": entry(
            value=float(math.floor(math.log2(max(others / w["grade_above_w"], 1.0))) + 1),
            objective="heuristic stopping rule: doublings until the grade weight at the cap exceeds 1 + the cross, "
            "sketch and back weights",
        ),
    }


@dataclass(frozen=True)
class TableFacts:
    """The learned table values the primitive calibration values read: no calibration value enters them."""

    merge_m: float


def table_facts(*, rules_dict: dict[str, Json]) -> TableFacts:
    """The table values the calibration reads, from the learned tables."""
    return TableFacts(
        merge_m=json_num(value=json_obj(value=rules_dict["hubs"], where="hubs")["merge_m"], where="merge_m"),
    )


def sketch_lengths(*, runs: list[LearnRun]) -> F64:
    """The length of each real run's sketch: its mapped line resampled to the sketch points, m."""
    return np.asarray(
        [cumulative_length(xy=resample_n(xy=x.mapped_xy, n=RESAMPLE_SKETCH_POINTS)).item(-1) for x in runs],
        dtype=np.float64,
    )


def corridor_calibration(*, runs: list[LearnRun]) -> Calibration:
    """The routing corridor, learned from how far real runs stray from the straight line between their ends.

    A run strays by its largest distance from its chord as a share of its sketch length, the same for short and long
    runs; the corridor is the p99 share, bounded by that share of the p1 and p99 sketch lengths.

    Returns:
        The corridor share and its two bounds.
    """
    lengths = sketch_lengths(runs=runs)
    stray = np.asarray(
        [float(np.max(points_to_polyline(points_xy=x.mapped_xy, line_xy=x.mapped_xy[[0, -1]])[0])) for x in runs],
        dtype=np.float64,
    )
    share = percentile(values=stray / lengths, q=99)
    return {
        "corridor_share": entry(
            value=share, objective="p99 largest distance of a real run from its chord per sketch m"
        ),
        "corridor_min_m": entry(
            value=share * percentile(values=lengths, q=1), objective="the corridor share of the p1 real sketch length"
        ),
        "corridor_max_m": entry(
            value=share * percentile(values=lengths, q=99), objective="the corridor share of the p99 real sketch length"
        ),
    }


def route_calibration(*, runs: list[LearnRun], rules: Rules) -> Calibration:
    """The route budget: the corridor edges of the longest real run's sketch, so no real run's sketch is refused."""
    longest = float(np.max(sketch_lengths(runs=runs)))
    return {
        "route_edges_max": {
            "value": float(corridor_edges(length=longest, rules=rules)),
            "objective": "corridor state-graph edges of the longest real run's sketch",
            "fitted_on": "learning set",
        }
    }


def run_calibration(*, runs: list[LearnRun], base: Calibration) -> Calibration:
    """The calibration values learned from the real runs' shapes alone, given the routing step of the calibration.

    Returns:
        The run-derived entries; none depends on another run-derived entry.
    """
    out: Calibration = {}
    steps = learning_steps()
    out["learn_resample_m"] = derived(value=steps.step, objective="half the coarser DEM cell side (resolution)")
    grades = concat(arrays=[x.m.grade for x in runs])
    out["grade_flat"] = entry(value=percentile(values=grades, q=5), objective="p5 along-grade of real runs")
    out.update(corridor_calibration(runs=runs))
    out["max_turn_deg"] = entry(
        value=turn_limit(
            runs=runs, step=json_num(value=base["grid_route_m"]["value"], where="calibration grid_route_m")
        ),
        objective="p99 turn between consecutive routing-step segments of real runs",
    )
    return out


def lift_calibration(*, samples: list[AreaSample], merge_m: float, link_m: float) -> Calibration:
    """The calibration values learned from the real lifts' layout; none depends on another calibration value.

    Returns:
        The lift-derived entries.
    """
    out: Calibration = {}
    near_top, to_net = station_distances(samples=samples, merge_m=merge_m)
    out["ext_nms_m"] = entry(
        value=percentile(values=near_top, q=50),
        objective="median distance from a real lift top to the nearest distinct top",
    )
    out["ext_station_sep_m"] = entry(
        value=percentile(values=to_net, q=50),
        objective="median distance from a real lift top to the other lifts' stations, also the ring's inner radius",
    )
    out["ext_opposite_gap_m"] = entry(
        value=percentile(values=side_by_side_gaps(samples=samples, same_direction=False), q=5),
        objective="p5 over real lifts of the mean common-stretch separation to the nearest lift running the other way",
    )
    out["ext_parallel_gap_m"] = entry(
        value=percentile(values=side_by_side_gaps(samples=samples, same_direction=True), q=5),
        objective="p5 over real lifts of the mean common-stretch separation to the nearest lift running the same way",
    )
    out["ext_run_gap_m"] = entry(
        value=percentile(values=run_gaps(samples=samples, link_m=link_m), q=5),
        objective="p5 mean gap between distinct real runs from one lift top",
    )
    return out


@dataclass(frozen=True, eq=False)
class Completion:
    """Completes a calibration with every value learned or derived from the others, so it is always consistent."""

    runs: list[LearnRun]
    rules_dict: dict[str, Json]
    facts: TableFacts
    lift_entries: Calibration  # the lift layout entries depend on no calibration value: learned once

    def __call__(self, *, base: Calibration) -> Calibration:
        """The calibration with its learned and derived values recomputed from its other values.

        The primitive values come first; the rules view is then built from them, and the values that read other
        calibration values (the realism threshold) are derived from that view, so no value mixes two versions.

        Args:
            base: The fitted entries, or the start values of the fit; any learned or derived entry is replaced.
        """
        primitive = {
            **base,
            **run_calibration(runs=self.runs, base=base),
            **self.lift_entries,
            **escalation(base=base),
        }
        # The route budget is derived from the view, which holds it unbounded meanwhile.
        view = {
            **primitive,
            "route_edges_max": entry(value=1.0, objective="not read while the budget is derived"),
        }
        rules = load_rules(text=json.dumps({**self.rules_dict, "calibration": view}))
        return {
            **primitive,
            **route_calibration(runs=self.runs, rules=rules),
        }


def calibration_defaults() -> Calibration:
    """The start entries: the start values of the fit; every other value is learned or derived."""
    doc = json_obj(value=load_json(text=CALIBRATION_DEFAULTS.read_text()), where=CALIBRATION_DEFAULTS.name)
    return {k: json_obj(value=v, where=f"{CALIBRATION_DEFAULTS.name} {k}") for k, v in doc.items()}


def published_calibration(*, rules_text: str) -> Calibration:
    """The calibration entries of a rules.json text, its reviewed fitted values among them.

    Args:
        rules_text: The rules.json text.
    """
    shipped = json_obj(value=load_json(text=rules_text), where="rules.json")
    return {
        k: json_obj(value=v, where=f"rules.json calibration.{k}")
        for k, v in json_obj(value=shipped["calibration"], where="rules.json calibration").items()
    }


def _end_noise(*, a: AreaData) -> list[Record]:
    """The height noise of every run end and lift station of one domain, per end identity.

    Returns:
        One record per end; it does not depend on any orientation, so it is known before runs are oriented.
    """
    window = area_window(boxes=(a.bbox,))
    out: list[Record] = []
    for kind, source_id, line, ends in [
        *((Kind.SLOPE, run.source_id, run.lonlat, run.lonlat[[0, -1], :]) for run in a.runs),
        *((Kind.LIFT, x.source_id, np.vstack(x.parts), lift_stations(lift=x)) for x in a.lifts),
    ]:
        key = identity(kind=kind, source_id=source_id, line=line)
        noise = height_noise(window=window, lonlat=ends)
        out += [((key, k), noise.item(k)) for k in (0, 1)]
    return out


def level_noise(*, rows: tuple[IndexRow, ...]) -> float:
    """The level tolerance: p95 height noise of an object end point of the learning domains.

    It is learned before any run is oriented, so learning orients runs by the same rule as import.

    Returns:
        The tolerance, m.
    """
    return pct(values=least(records=[r for row in rows for r in _end_noise(a=area(area_id=row.id))]), q=95)


def _sample_all(*, rows: tuple[IndexRow, ...], level_eps_m: float) -> list[AreaSample]:
    """Sample every learning domain in order, each with its complete local context."""
    steps = learning_steps()
    samples: list[AreaSample] = []
    for i, row in enumerate(rows):
        samples.append(sample_area(area_id=row.id, a=area(area_id=row.id), steps=steps, level_eps_m=level_eps_m))
        report(line=f"  {i + 1}/{len(rows)} {row.name}: {len(samples[-1].runs)} runs, {len(samples[-1].lifts)} lifts")
    return samples


def _exclusions(*, samples: list[AreaSample]) -> Counter[str]:
    """How many distinct run pieces each exclusion reason removes.

    Returns:
        The count per reason.
    """
    why: dict[Key, str] = {}
    for smp in samples:
        for k, v in smp.exclusions.items():
            if k not in why:
                why[k] = v
    return Counter(v for v in why.values() if v)


@dataclass(frozen=True)
class Learned:
    """The tables learned before any calibration, and the completion every calibration goes through."""

    rows: tuple[IndexRow, ...]
    samples: list[AreaSample]
    runs: list[LearnRun]
    rules: dict[str, Json]  # every table except the calibration and the tables that read it
    complete: Completion


def learn_tables() -> Learned:
    """Learn every table of the learning set that no calibrated value enters."""
    assert_disjoint()
    rows = learning_set()
    level_eps_m = level_noise(rows=rows)
    samples = _sample_all(rows=rows, level_eps_m=level_eps_m)
    runs = unique(items=[x for s in samples for x in s.runs])
    lifts = unique(items=[x for s in samples for x in s.lifts])
    bounds = class_bounds(runs=runs)
    topology = topology_rules(samples=samples)
    lift_table = lift_rules(lifts=lifts)
    tram = tram_rules(lifts=lifts, lift_table=lift_table)
    report(line=f"tram dwell fitted on {tram.n} trams, median relative error {tram.err}")
    rules: dict[str, Json] = {
        "meta": {
            "alpinfans_version": alpinfans_version(),
            "built_utc": built_utc(),
            "learn_git_rev": provenance(rows=rows),
            "n_resorts": len(samples),
            "resorts": [{"id": row.id, "name": row.name} for row in rows],
            "selection_rule": SELECTION_RULE,
            "kept_runs": len(runs),
            "excluded": dict(sorted(_exclusions(samples=samples).items())),
        },
        "runs": run_rules(runs=runs, bounds=bounds),
        "classify300": list(bounds),
        "aspect_weight": aspect_weights(runs=runs),
        "lifts": lift_table,
        "tram": tram.rules,
        "topology": topology,
        "hubs": hub_rules(samples=samples, connections=connection_lengths(), level_eps_m=level_eps_m),
        "names": name_rules(rows=rows),
    }
    facts = table_facts(rules_dict=rules)
    link_m = json_num(value=json_obj(value=rules["hubs"], where="hubs")["link_m"], where="link_m")
    rules["commonness"] = commonness_rules(lifts=lifts)
    rules["sites"] = site_rules(rows=rows, link_m=link_m)
    complete = Completion(
        runs=runs,
        rules_dict=rules,
        facts=facts,
        lift_entries=lift_calibration(samples=samples, merge_m=facts.merge_m, link_m=link_m),
    )
    return Learned(rows=rows, samples=samples, runs=runs, rules=rules, complete=complete)


def fit(*, learned: Learned) -> Calibration:
    """The routing step, router weights and grade terms fitted on the learning set from the start values of the fit."""
    base = learned.complete(base=calibration_defaults())
    return fit_all(runs=learned.runs, rules_dict=learned.rules, base=base, complete=learned.complete)


def build_rules(*, learned: Learned, calibration: Calibration) -> dict[str, Json]:
    """Every table of rules.json from the learned tables and a calibration, completed from them first.

    Args:
        learned: The tables of the learning set.
        calibration: The fitted calibration of a learning run, or the published one the backtest regenerates under.
    """
    cal = learned.complete(base=calibration)
    rules: dict[str, Json] = {**learned.rules, "calibration": dict(sorted(cal.items()))}
    common = rules["commonness"] = dict(cast("dict[str, Json]", learned.rules["commonness"]))
    common["serve_radius_m"], common["run_per_lift_m"], common["lifts_per_km2"] = serving(
        samples=learned.samples, rules=load_rules(text=rules_text(rules=rules))
    )
    common["purpose"], common["top_classes"], common["network"] = pattern_rules(
        rows=learned.rows, rules=load_rules(text=rules_text(rules=rules))
    )
    load_rules(text=rules_text(rules=rules))
    return rules


def rules_text(*, rules: dict[str, Json]) -> str:
    """The rules.json text exactly as it is published.

    Returns:
        The indented JSON with a final newline.
    """
    return json.dumps(rules, indent=4, ensure_ascii=False, sort_keys=False) + "\n"


def main() -> None:
    """Learn every table from the learning set, fit the calibration on it and write rules.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    out = ROOT / "rules.json"
    learned = learn_tables()
    out.write_text(rules_text(rules=build_rules(learned=learned, calibration=fit(learned=learned))))
    report(line=f"wrote {out} at {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
