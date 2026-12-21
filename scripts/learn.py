# Copyright (c) 2026 Michael Medek
"""Learn rules.json from the 60 learning resorts draped on EuroDEM (laptop only, deterministic).

python scripts/learn.py              # every learned table; the searched values keep their start values
python scripts/learn.py --calibrate  # also fits the routing step, router weights and grade-term constants
python scripts/learn.py --out PATH   # writes PATH instead of rules.json

Each domain is sampled with its complete local context, so a relationship (nearest piste, station or run end) sees
every neighbour the domain holds. Features shared by several domains are deduplicated by identity afterwards: a
per-feature statistic counts each feature once, and a feature's or pair's relationship is its value in the union of
the domains holding it, independent of the order the domains are taken in.
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import platform
import shutil
import subprocess
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, cast

import numpy as np
import scipy
from calibrate import Calibration, area_frame, entry, fit_all, load_window, r
from learn_names import name_rules
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from sets import (
    HF_DIR,
    ROOT,
    SELECTION_RULE,
    IndexRow,
    alpinfans_version,
    area,
    area_path,
    assert_disjoint,
    built_utc,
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
    DEM_CELL_ARCSEC,
    IMPORT_STATUS,
    LEARN_CONNECTION_USE,
    LEARN_CONNECTOR_WORDS,
    LEARN_MAX_RUN_SINUOSITY,
    LEARN_MIN_RUN_DROP_M,
    LEARN_MIN_RUN_GRADE,
    LEARN_MIN_RUN_M,
    LEARN_TOP_RADIUS_M,
    LIFT_PARAMS,
    METRES_PER_DEG,
    OPPOSITE_ANGLE_DEG,
)
from skicore.geo import F64, LocalFrame, compass_sector, frame_for, segment_distances, side_by_side_opposite
from skicore.jsonvalue import Json, json_num, json_nums, json_obj, load_json
from skicore.kinds import CARRIER, COMPASS_ORDER, GENERATABLE, RUN_CLASS_ORDER, Carrier, Kind, LiftType, RunClass
from skicore.loading import identity, lift_stations
from skicore.polyline import LineMeasure, mean_deviation, measure, resample
from skicore.router import cross_penalty, grade_penalty
from skicore.rules import Rules, load_rules
from skicore.terrain import DemWindow, elevation, gradient_at, to_cell
from skicore.terrain_file import cache_path

if TYPE_CHECKING:
    from numpy.typing import NDArray

LABEL = ALPINFANS_DIFFICULTY  # the one map, shared with the import
CALIBRATION_DEFAULTS = ROOT / "scripts" / "calibration_defaults.json"
HUB_NEIGHBOURS = 8  # nearest end points searched for the nearest end of another object
PAIR_SIZE = 2  # a station pair needs two stations
TRAM_DWELLS_S = 601  # dwell candidates 0..600 s in 1 s steps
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
    """The q-th percentile of the values.

    Returns:
        The percentile as a float.
    """
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def pct(*, values: Sequence[float] | F64, q: float) -> float:
    """The q-th percentile of the values, rounded to the published precision.

    Returns:
        The rounded percentile.
    """
    return r(x=percentile(values=values, q=q))


def concat(*, arrays: list[F64]) -> F64:
    """The per-vertex arrays of many lines joined into one.

    Returns:
        The joined array.
    """
    return np.concatenate(arrays)


def floats(*, a: F64) -> list[float]:
    """The values of a 1D array as Python floats.

    Returns:
        The list of values.
    """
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
        else:
            out[k] = v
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
    capacity: float  # 0: unpublished
    occupancy: float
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
    noise: float  # how far its bilinear height departs from its nearest DEM post, m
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
    """Each feature once by its identity, as first sampled in learning-set order.

    Returns:
        The distinct features.
    """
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
    """The terrain height under the straight line from a to b, every `step` metres.

    Returns:
        The heights along the line.
    """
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
    i = np.asarray(np.rint(row - 0.5), dtype=np.intp) - window.row0
    j = np.asarray(np.rint(col - 0.5), dtype=np.intp) - window.col0
    post = np.asarray(window.values[i, j], dtype=np.float64)
    return np.abs(elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1]) - post)


def learning_steps() -> Steps:
    """Resample and gradient steps: half and a quarter of the coarser DEM cell side (sampling theorem).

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
    if run.diff not in LABEL:
        return "freeride or unclassified"
    return ""


def shape_exclusion(*, m: LineMeasure) -> str:
    """Why a real run is not a learning run by its shape.

    Returns:
        The reason, empty when the run is kept.
    """
    if m.length < LEARN_MIN_RUN_M:
        return "length < 300 m"
    if m.drop < LEARN_MIN_RUN_DROP_M:
        return "drop < 50 m"
    if 100.0 * m.drop / m.length < LEARN_MIN_RUN_GRADE:
        return "mean grade < 5 %"
    if m.sinuosity > LEARN_MAX_RUN_SINUOSITY:
        return "sinuosity > 2"
    return ""


@dataclass
class _RunPieces:
    """The run side of one area being sampled."""

    runs: list[LearnRun]
    endpoints: list[Endpoint]
    pieces: list[RunPiece]
    exclusions: dict[Key, str]


@dataclass(frozen=True)
class _Terrain:
    """One area's terrain, the frame its lines live in, and the learning steps."""

    area_id: str
    window: DemWindow
    frame: LocalFrame
    steps: Steps


def _ends(*, key: Key, xy: F64, z: F64, noise: F64, is_lift: bool) -> list[Endpoint]:
    """The two ends of one oriented feature.

    Returns:
        The start (or bottom) and the end (or top).
    """
    return [Endpoint(key=(key, k), xy=xy[k, :], z=z.item(k), noise=noise.item(k), is_lift=is_lift) for k in (0, 1)]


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
        noise = height_noise(window=window, lonlat=ends_ll)
        xy = frame.xy_of(lonlat=run.lonlat)
        if z_ends.item(0) < z_ends.item(1):
            xy = xy[::-1]
            noise = noise[::-1]
            z_ends = z_ends[::-1]
        out.endpoints += _ends(key=key, xy=xy[[0, -1], :], z=z_ends, noise=noise, is_lift=False)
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
    """One oriented real lift measured on the terrain.

    Returns:
        The lift's learning record.
    """
    window, frame, steps = terrain.window, terrain.frame, terrain.steps
    gx, gy = gradient_at(window=window, frame=frame, xy=xy, h=steps.h)
    slope = 100.0 * np.hypot(gx, gy)
    ground = line_ground(window=window, frame=frame, a=xy[0, :], b=xy[1, :], step=steps.step)
    return LearnLift(
        key=key,
        lift_type=lift.lift_type,
        af_type=lift.af_type,
        length=span(a=xy[0, :], b=xy[1, :]),
        rise=z.item(1) - z.item(0),
        top_z=z.item(1),
        top_slope=slope.item(1),
        bottom_slope=slope.item(0),
        overshoot=float(np.max(ground)) - z.item(1),
        counter=-float(np.sum(np.minimum(np.diff(ground), 0.0), dtype=np.float64)),
        capacity=lift.capacity,
        occupancy=lift.occupancy,
        bottom_xy=xy[0, :],
        top_xy=xy[1, :],
    )


def sample_area(*, area_id: str, a: AreaData, steps: Steps) -> AreaSample:
    """Everything one domain holds: kept runs, lifts, classified run pieces and object end points.

    Returns:
        The area's sample.
    """
    window = load_window(a=a)
    frame = area_frame(a=a)
    terrain = _Terrain(area_id=area_id, window=window, frame=frame, steps=steps)
    pieces = _sample_runs(a=a, terrain=terrain)
    endpoints = pieces.endpoints
    lifts: list[LearnLift] = []
    for lift in a.lifts:
        key = identity(kind=Kind.LIFT, source_id=lift.source_id, line=np.vstack(lift.parts))
        st = lift_stations(lift=lift)
        z = elevation(window=window, lon=st[:, 0], lat=st[:, 1])
        if z.item(0) > z.item(1):
            st, z = st[::-1], z[::-1]
        xy = frame.xy_of(lonlat=st)
        endpoints += _ends(key=key, xy=xy, z=z, noise=height_noise(window=window, lonlat=st), is_lift=True)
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


def run_rules(*, runs: list[LearnRun], bounds: list[float]) -> dict[str, Json]:
    """The learned run table per class.

    Returns:
        The table keyed by class.
    """
    out: dict[str, Json] = {}
    for i, cls in enumerate(RUN_CLASS_ORDER):
        ms = [x.m for x in runs if x.label == cls]
        upper = bounds[i] if i < len(bounds) else float("inf")
        cross = concat(arrays=[m.cross for m in ms])
        out[cls.value] = {
            "target": pct(values=concat(arrays=[m.grade for m in ms]), q=50),
            "cap100": pct(values=[m.steep100 for m in ms], q=75),
            "cap300": r(x=min(pct(values=[m.steep300 for m in ms], q=75), upper)),
            "cross_ok": pct(values=cross, q=50),
            "cross_max": pct(values=cross, q=90),
            "terrain_band": [pct(values=concat(arrays=[m.steepness for m in ms]), q=q) for q in (10, 90)],
            "min_length": pct(values=[m.length for m in ms], q=25),
            "max_sinuosity": pct(values=[m.sinuosity for m in ms], q=90),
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
        raise ValueError(converged)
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
        raise ValueError(model)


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
        out[t.value] = {
            "length": [pct(values=length, q=10), pct(values=length, q=90)],
            "inclination": [pct(values=incl, q=10), pct(values=incl, q=90)],
            "vertical": [pct(values=vert, q=10), pct(values=vert, q=90)],
            "extreme": {
                "length": [pct(values=length, q=1), pct(values=length, q=99)],
                "inclination": [pct(values=incl, q=1), pct(values=incl, q=99)],
                "vertical": [pct(values=vert, q=1), pct(values=vert, q=99)],
            },
            "top_slope_max": pct(values=[x.top_slope for x in ls], q=75),
            "bottom_slope_max": pct(values=[x.bottom_slope for x in ls], q=75),
            "top_elev_max": pct(values=[x.top_z for x in ls], q=95),
            "overshoot_max": pct(values=[x.overshoot for x in ls], q=95),
            "counter_max": pct(values=[x.counter for x in ls], q=95),
            "capacity": _p5(values=cap),
            "occupancy": {k: pct(values=occ, q=q) for k, q in (("p10", 10), ("p50", 50), ("p90", 90))},
            "n": len(ls),
            "share": share[t] if t in GENERATABLE else None,
            "interval": interval_entry(lifts=lifts, lift_type=t),
        }
    return out


@dataclass(frozen=True)
class TramFit:
    """The learned aerial-tram table and how well its dwell fits."""

    rules: dict[str, Json]
    n: int
    err: float


def tram_rules(*, lifts: list[LearnLift]) -> TramFit:
    """The dwell that minimises the median relative error of Q = 3600 n / (L_incl / 10 + dwell), in 1 s steps.

    Returns:
        The tram table with the number of fitted trams and the median relative error.
    """
    trams = [x for x in lifts if x.lift_type == LiftType.AERIAL_TRAM and x.capacity > 0 and x.occupancy > 0]
    speed = LIFT_PARAMS[LiftType.AERIAL_TRAM].speed
    length = np.asarray([x.length for x in trams], dtype=np.float64)
    rise = np.asarray([x.rise for x in trams], dtype=np.float64)
    ride = np.hypot(length, rise) / speed
    n = np.asarray([x.occupancy for x in trams], dtype=np.float64)
    q = np.asarray([x.capacity for x in trams], dtype=np.float64)
    err = [float(np.median(np.abs(cycle_capacity(n=n, cycle=ride + d) - q) / q)) for d in range(TRAM_DWELLS_S)]
    best = int(np.argmin(np.asarray(err, dtype=np.float64)))
    return TramFit(rules={"dwell_s": float(best)}, n=len(trams), err=r(x=min(err)))


def topology_rules(*, samples: list[AreaSample], lifts: list[LearnLift]) -> dict[str, Json]:
    """Station-to-run topology, each lift against every domain holding it.

    Returns:
        The topology table.
    """
    top_d: list[Record] = []
    bottom_d: list[Record] = []
    near: defaultdict[Key, set[Key]] = defaultdict(set)  # classified pieces starting near each lift top
    for smp in samples:
        if not smp.pieces or not smp.lifts:
            continue
        starts = np.asarray([p.start for p in smp.pieces], dtype=np.float64)
        ends = np.asarray([p.end for p in smp.pieces], dtype=np.float64)
        tops = np.asarray([x.top_xy for x in smp.lifts], dtype=np.float64)
        bottoms = np.asarray([x.bottom_xy for x in smp.lifts], dtype=np.float64)
        keys = [x.key for x in smp.lifts]
        top_d += zip(keys, floats(a=nearest(points=tops, targets=starts)), strict=True)
        bottom_d += zip(keys, floats(a=nearest(points=bottoms, targets=ends)), strict=True)
        tree = cKDTree(starts)
        for lift in smp.lifts:
            near[lift.key].update(smp.pieces[i].key for i in tree.query_ball_point(lift.top_xy, r=LEARN_TOP_RADIUS_M))
    lift_of = {x.key: x for x in lifts}
    chair_counts = [float(len(ns)) for k, ns in near.items() if lift_of[k].lift_type == LiftType.CHAIRLIFT]
    return {
        "top_to_run_start_p75": pct(values=least(records=top_d), q=75),
        "bottom_to_run_end_p75": pct(values=least(records=bottom_d), q=75),
        "runs_from_chair_top_median": pct(values=chair_counts, q=50),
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
    if not np.any(is_lift) or not np.any(~is_lift):
        return []
    pts = np.asarray([e.xy for e in smp.endpoints], dtype=np.float64)
    dist = floats(a=nearest(points=pts[is_lift], targets=pts[~is_lift]))
    return [(smp.endpoints[i].key, v) for i, v in zip(np.flatnonzero(is_lift).tolist(), dist, strict=True)]


def _transfer_heights(*, smp: AreaSample, link_m: float) -> list[Record]:
    """Per pair of stations of two different lifts at most the link distance apart, their height difference.

    Returns:
        The height differences, keyed by the station pair.
    """
    st = [e for e in smp.endpoints if e.is_lift]
    if len(st) < PAIR_SIZE:
        return []
    pts = np.asarray([e.xy for e in st], dtype=np.float64)
    pairs = cKDTree(pts).query_pairs(r=link_m, output_type="ndarray")
    return [
        ((min(st[i].key, st[j].key), max(st[i].key, st[j].key)), abs(st[i].z - st[j].z))
        for i, j in pairs.tolist()
        if st[i].key[0] != st[j].key[0]
    ]


def connection_lengths() -> list[Record]:
    """The length of every operating mapped connection way outside the validation domains: the walks the map records.

    The learning domains alone hold too few such ways for a 99th percentile, and no validation domain is read.

    Returns:
        The lengths in each way's own frame, keyed by the way's identity.
    """
    held_out = {row.id for row in validation_set()}
    out: list[Record] = []
    for row in (x for x in index() if x.id not in held_out):
        for run in full_area(row.id).runs:
            if run.use == LEARN_CONNECTION_USE and run.status in IMPORT_STATUS:
                key = identity(kind=Kind.SLOPE, source_id=run.source_id, line=run.lonlat)
                xy = frame_for(lonlat=run.lonlat).xy_of(lonlat=run.lonlat)
                out.append((key, float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))))
    return out


def hub_rules(*, samples: list[AreaSample], connections: list[Record]) -> dict[str, Json]:
    """The network's scales learned from the object end points and the mapped connection ways.

    Merge = p75 gap to the nearest end of another object; link = p95 lift station to run end; walk = p99 length of a
    mapped connection way; level = p95 height noise of an object end point; transfer = p95 height difference of two
    stations of different lifts within the link distance. Heights of nearby ends are no reference for the noise: their
    difference holds the real relief between them.

    Returns:
        The hub table.
    """
    gaps = least(records=[g for smp in samples for g in _end_gaps(smp=smp)])
    station = least(records=[s for smp in samples for s in _station_gaps(smp=smp)])
    noise = least(records=[(e.key, e.noise) for smp in samples for e in smp.endpoints])
    link_m = pct(values=station, q=95)
    transfer = least(records=[t for smp in samples for t in _transfer_heights(smp=smp, link_m=link_m)])
    return {
        "merge_m": pct(values=gaps, q=75),
        "link_m": link_m,
        "walk_m": pct(values=least(records=connections), q=99),
        "level_eps_m": pct(values=noise, q=95),
        "transfer_dz_m": pct(values=transfer, q=95),
    }


def provenance(*, rows: tuple[IndexRow, ...]) -> str:
    """The git HEAD, a content hash of the learning inputs, the DEM's identity and the numerical runtime.

    The content hash covers the planner package, the scripts and the learning set's data files on disk, so it
    identifies the inputs on a dirty tree too; the DEM is named by its size and full sha256 (one pass over the cached
    file), the runtime by the python, numpy and scipy versions whose arithmetic produced the values.

    Returns:
        "<HEAD> sha256:<hex> dem:<bytes>:sha256:<hex> python:<v> numpy:<v> scipy:<v>".

    Raises:
        ValueError: git or a HEAD commit is missing.
    """
    git = shutil.which("git")
    if git is None:
        msg = "git is needed to record the learning code's revision"
        raise ValueError(msg)
    head = subprocess.run([git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout
    if not head.strip():
        msg = "git rev-parse HEAD returned no commit"
        raise ValueError(msg)
    code = [p for d in (ROOT / "src" / "skicore", ROOT / "scripts") for p in d.rglob("*") if p.is_file()]
    data = [HF_DIR / "index.json", HF_DIR / "version.json", *(area_path(area_id=row.id) for row in rows)]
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


def realism(*, m: LineMeasure, cls: RunClass, rules: Rules) -> float:
    """The cost of the drop at the class target grade over the run's own edge cost (sketch terms excluded).

    Returns:
        The realism, 0 for an infinite or empty cost.
    """
    rr = rules.runs[cls]
    cal = rules.calibration
    ds = np.diff(m.s)
    c_mid = 0.5 * (m.cross[:-1] + m.cross[1:])
    per_m = 1.0 + grade_penalty(g=m.grade, run=rr, rules=rules) + cal.router_w_cross * cross_penalty(c=c_mid, run=rr)
    cost = float(np.sum(ds * per_m, dtype=np.float64))
    ideal = 100.0 * m.drop / rr.target
    if math.isfinite(cost) and cost > 0:
        return ideal / cost
    return 0.0


def station_distances(*, samples: list[AreaSample], merge_m: float) -> tuple[list[float], list[float]]:
    """Distances from each real serious lift top to the nearest distinct other top and to the other lifts' stations.

    Stations within the merge distance count as one hub.

    Returns:
        The top-to-top and the top-to-station distances, one per lift.
    """
    near_top: list[Record] = []
    to_net: list[Record] = []
    for smp in samples:
        serious = [x for x in smp.lifts if x.lift_type in GENERATABLE]
        if len(serious) <= 1:
            continue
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
    """The distance between real serious lifts of one area that run side by side in one or in opposite directions.

    Side by side means within the near-parallel angle and overlapping along their direction. Lift b reversed runs
    against lift a exactly when b runs with a, and neither the overlap nor the distance depends on b's direction.

    Returns:
        One distance per such pair.
    """
    gaps: list[Record] = []
    for smp in samples:
        ls = [x for x in smp.lifts if x.lift_type in GENERATABLE]
        for i in range(len(ls)):
            for j in range(i + 1, len(ls)):
                a0, a1 = ls[i].bottom_xy, ls[i].top_xy
                if same_direction:
                    b0, b1 = ls[j].top_xy[None, :], ls[j].bottom_xy[None, :]
                else:
                    b0, b1 = ls[j].bottom_xy[None, :], ls[j].top_xy[None, :]
                if side_by_side_opposite(a0=a0, a1=a1, b0=b0, b1=b1, max_angle_deg=OPPOSITE_ANGLE_DEG).item(0):
                    gaps.append(((ls[i].key, ls[j].key), segment_distances(a0=a0, a1=a1, b0=b0, b1=b1).item(0)))
    return np.asarray(least(records=gaps), dtype=np.float64)


def run_gaps(*, samples: list[AreaSample]) -> F64:
    """Mean distance between pairs of distinct real runs that start within the topology radius of one lift top.

    Returns:
        One mean distance per pair.
    """
    gaps: dict[tuple[Key, Key], float] = {}
    for smp in samples:
        if not smp.runs:
            continue
        tree = cKDTree(np.asarray([x.m.xy[0, :] for x in smp.runs], dtype=np.float64))  # indexed like smp.runs
        for lift in smp.lifts:
            near = sorted(tree.query_ball_point(lift.top_xy, r=LEARN_TOP_RADIUS_M))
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

    Returns:
        The escalation entries.
    """
    w = {
        k: json_num(value=base[k]["value"], where=f"calibration {k}")
        for k in ("router_w_cross", "router_w_sketch", "router_w_back", "grade_above_w")
    }
    others = 1.0 + w["router_w_cross"] + w["router_w_sketch"] + w["router_w_back"]
    return {
        "escalation_factor": entry(value=2.0, objective="doubling (exterior penalty method)"),
        "escalation_count": entry(
            value=float(math.floor(math.log2(max(others / w["grade_above_w"], 1.0))) + 1),
            objective="heuristic stopping rule: doublings until the grade weight at the cap exceeds 1 + the cross, "
            "sketch and back weights",
        ),
    }


@dataclass(frozen=True)
class TableFacts:
    """The learned table values the primitive calibration values read: no calibration value enters them."""

    bands: dict[RunClass, tuple[float, float]]  # the terrain band per class
    drop_min: float  # the chairlift vertical p10
    merge_m: float


def table_facts(*, rules_dict: dict[str, Json]) -> TableFacts:
    """The table values the calibration reads, from the learned tables.

    Returns:
        The facts.
    """
    runs = json_obj(value=rules_dict["runs"], where="runs")
    bands: dict[RunClass, tuple[float, float]] = {}
    for c in RUN_CLASS_ORDER:
        band = json_nums(value=json_obj(value=runs[c.value], where=c.value)["terrain_band"], where="terrain_band")
        bands[c] = (band[0], band[1])
    chair = json_obj(value=json_obj(value=rules_dict["lifts"], where="lifts")[LiftType.CHAIRLIFT.value], where="lift")
    return TableFacts(
        bands=bands,
        drop_min=json_nums(value=chair["vertical"], where="chairlift vertical")[0],
        merge_m=json_num(value=json_obj(value=rules_dict["hubs"], where="hubs")["merge_m"], where="merge_m"),
    )


def run_calibration(*, runs: list[LearnRun], facts: TableFacts, base: Calibration) -> Calibration:
    """The calibration values learned from the real runs' shapes alone, given the routing step of the calibration.

    Returns:
        The run-derived entries; none depends on another run-derived entry.
    """
    out: Calibration = {}
    steps = learning_steps()
    out["learn_resample_m"] = entry(value=steps.step, objective="half the coarser DEM cell side (sampling theorem)")
    out["learn_gradient_m"] = entry(
        value=steps.h, objective="a quarter of the coarser DEM cell side (sampling theorem)"
    )
    out["grade_flat"] = entry(
        value=percentile(values=concat(arrays=[x.m.grade for x in runs]), q=5), objective="p5 along-grade of real runs"
    )
    out["uphill_max_m"] = entry(
        value=percentile(values=[x.m.uphill for x in runs], q=99), objective="p99 cumulative uphill of real runs"
    )
    out["max_turn_deg"] = entry(
        value=turn_limit(
            runs=runs, step=json_num(value=base["grid_route_m"]["value"], where="calibration grid_route_m")
        ),
        objective="p99 turn between consecutive routing-step segments of real runs",
    )
    on_band = [
        float(
            np.mean(
                (x.m.steepness >= facts.bands[x.label][0]) & (x.m.steepness <= facts.bands[x.label][1]),
                dtype=np.float64,
            )
        )
        for x in runs
    ]
    out["ext_band_share"] = entry(
        value=percentile(values=on_band, q=5), objective="p5 share of a real run on its class terrain band"
    )
    out["ext_drop_min_m"] = entry(value=facts.drop_min, objective="chairlift vertical p10")
    return out


def realism_calibration(*, runs: list[LearnRun], rules: Rules) -> Calibration:
    """The realism threshold: it reads the grade and cross terms, so it follows every primitive value.

    Returns:
        The realism entry.
    """
    rho = [v for v in (realism(m=x.m, cls=x.label, rules=rules) for x in runs) if v > 0]
    return {"ext_realism_min": entry(value=percentile(values=rho, q=5), objective="p5 realism of real runs")}


def lift_calibration(*, samples: list[AreaSample], merge_m: float) -> Calibration:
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
        objective="median distance from a real lift top to the other lifts' stations",
    )
    out["ext_novelty_m"] = entry(
        value=percentile(values=near_top, q=95), objective="p95 distance from a real lift top to the nearest other top"
    )
    out["ext_opposite_gap_m"] = entry(
        value=percentile(values=side_by_side_gaps(samples=samples, same_direction=False), q=5),
        objective="p5 distance between real lifts side by side in opposite directions",
    )
    out["ext_parallel_gap_m"] = entry(
        value=percentile(values=side_by_side_gaps(samples=samples, same_direction=True), q=5),
        objective="p5 distance between real lifts side by side in the same direction",
    )
    out["ext_ring_min_m"] = entry(
        value=percentile(values=to_net, q=50),
        objective="median distance from a real lift top to the other lifts' stations",
    )
    out["ext_ring_max_m"] = entry(
        value=percentile(values=to_net, q=95),
        objective="p95 distance from a real lift top to the other lifts' stations",
    )
    out["ext_run_gap_m"] = entry(
        value=percentile(values=run_gaps(samples=samples), q=5),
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
            base: The CHOICE and fitted entries; any learned or derived entry it holds is replaced.

        Returns:
            The complete calibration.
        """
        primitive = {
            **base,
            **run_calibration(runs=self.runs, facts=self.facts, base=base),
            **self.lift_entries,
            **escalation(base=base),
        }
        # The realism of a run reads no realism threshold, so its view holds the threshold's lower bound, admit all.
        view = {**primitive, "ext_realism_min": entry(value=0.0, objective="not read while realism is measured")}
        rules = load_rules(text=json.dumps({**self.rules_dict, "calibration": view}))
        return {**primitive, **realism_calibration(runs=self.runs, rules=rules)}


def calibration_defaults() -> Calibration:
    """The start entries: the CHOICE values and the start values of the fit; every other value is learned.

    Returns:
        The default entries.
    """
    doc = json_obj(value=load_json(text=CALIBRATION_DEFAULTS.read_text()), where=CALIBRATION_DEFAULTS.name)
    return {k: json_obj(value=v, where=f"{CALIBRATION_DEFAULTS.name} {k}") for k, v in doc.items()}


def _sample_all(*, rows: tuple[IndexRow, ...]) -> list[AreaSample]:
    """Sample every learning domain in order, each with its complete local context.

    Returns:
        The samples.
    """
    steps = learning_steps()
    samples: list[AreaSample] = []
    for i, row in enumerate(rows):
        samples.append(sample_area(area_id=row.id, a=area(area_id=row.id), steps=steps))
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


def build_rules(*, calibrate: bool, base: Calibration) -> dict[str, Json]:
    """Learn every table from the learning set and complete the calibration from it.

    Args:
        calibrate: Also fit the routing step, the router weights and the grade-term constants on the learning set.
        base: The calibration whose CHOICE and searched values are kept (or start the fit); the rest is recomputed.

    Returns:
        The validated rules.json document.
    """
    assert_disjoint()
    rows = learning_set()
    samples = _sample_all(rows=rows)
    runs = unique(items=[x for s in samples for x in s.runs])
    lifts = unique(items=[x for s in samples for x in s.lifts])
    bounds = class_bounds(runs=runs)
    topology = topology_rules(samples=samples, lifts=lifts)
    tram = tram_rules(lifts=lifts)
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
        "lifts": lift_rules(lifts=lifts),
        "tram": tram.rules,
        "topology": topology,
        "hubs": hub_rules(samples=samples, connections=connection_lengths()),
        "names": name_rules(rows=rows),
    }
    facts = table_facts(rules_dict=rules)
    complete = Completion(
        runs=runs,
        rules_dict=rules,
        facts=facts,
        lift_entries=lift_calibration(samples=samples, merge_m=facts.merge_m),
    )
    cal = complete(base=base)
    if calibrate:
        cal = fit_all(runs=runs, rules_dict=rules, base=cal, complete=complete)
    rules["calibration"] = dict(sorted(cal.items()))
    load_rules(text=rules_text(rules=rules))
    return rules


def rules_text(*, rules: dict[str, Json]) -> str:
    """The rules.json text exactly as it is published.

    Returns:
        The indented JSON with a final newline.
    """
    return json.dumps(rules, indent=4, ensure_ascii=False, sort_keys=False) + "\n"


def main() -> None:
    """Learn every table from the learning set and write rules.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true", help="also fit the routing step and the router weights")
    ap.add_argument("--out", type=Path, default=ROOT / "rules.json", help="the file to write")
    args = ap.parse_args()
    out = cast("Path", args.out)
    out.write_text(rules_text(rules=build_rules(calibrate=cast("bool", args.calibrate), base=calibration_defaults())))
    report(line=f"wrote {out} at {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
