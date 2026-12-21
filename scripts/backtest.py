# Copyright (c) 2026 Michael Medek
"""Backtest on the 20 validation resorts (laptop only): the validation protocols and the regression thresholds.

python scripts/backtest.py                 # every protocol; exits non-zero if a threshold is missed
python scripts/backtest.py --only router   # one protocol
"""

import argparse
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from typing import NotRequired, TypedDict, cast

import numpy as np
from calibrate import jittered_sketch
from learn import build_rules
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sets import OUTPUT, ROOT, IndexRow, area, area_json, assert_disjoint, index, index_json, report, validation_set

from skicore.api import Session, dispatch, new_session
from skicore.areas import AreaData, base_id
from skicore.classify import classify
from skicore.constants import (
    ALPINFANS_DIFFICULTY,
    PROTOCOL_SEED,
    VALID_COVERAGE_M,
    VALID_RECALL_M,
    VALID_ROUTER_LEN_M,
    VALID_ROUTER_MIN_DROP_M,
    WINDOW_MARGIN_DEG,
)
from skicore.errors import Refusal
from skicore.geo import F64, frame_for, points_in_polygon
from skicore.graph import build_graph, scc_labels, skiable_labels
from skicore.jsonvalue import Json, json_arr, json_num, json_obj, json_rows, json_str, load_json
from skicore.kinds import GENERATABLE, RUN_CLASS_ORDER, CapacityBasis, Kind, LiftOrigin, LiftType, RunClass
from skicore.lifts import LiftLine, build
from skicore.loading import identity, lift_stations
from skicore.model import Model, frozen_map
from skicore.places import (
    index_places,
    object_places,
    place_index,
    segment_place,
    segments,
    sphere_xyz,
    split_ordinal,
    words,
)
from skicore.polyline import mean_deviation, measure, resample
from skicore.propose import design_networks, lasso_networks
from skicore.router import build_corridor, route_auto, route_class
from skicore.rules import Rules, generated_share, load_rules
from skicore.terrain import Bounds, DemWindow, elevation
from skicore.terrain_file import cache_path, read_window

WORKERS = 8
# Regression thresholds (documented MEAS bars; changing one needs the owner's sign-off).
ROUTED_MIN = 0.99
MEDIAN_DIST_MAX = 30.0
AUTO_WITHIN_ONE_MIN = 0.85
LIFT_STRICT_MIN = 0.85
CORE_SHARE_MIN = 0.94
GRIMENTZ_ZINAL_MIN = 0.95
GRIMENTZ_ZINAL = "Zinal / Grimentz"
HALF_USEFUL_MIN = 0.85
LEARN_BOUNDS = (20.1, 27.1, 36.3, 40.1)
LEARN_BOUNDS_TOL = 1.0
LEARN_REL_TOL = 0.05
LEARN_NOT_COMPARED = frozenset({"meta.learn_git_rev"})  # the provenance names the code, not a learned value
# Capacity with every published capacity hidden: the carrier model against the published value.
CAPACITY_MEDIAN_MAX = 0.16  # median |ln(pred / Q)| over every lift
CAPACITY_WITHIN_25_MIN = 0.65  # share with |pred / Q - 1| <= 0.25
CAPACITY_WITHIN_50_MIN = 0.88  # share with |pred / Q - 1| <= 0.5
CAPACITY_BIAS_MAX = 0.08  # |exp(median ln(pred / Q)) - 1|
CAPACITY_WITHIN = (0.25, 0.5)
# Per type; aerial trams and funiculars have fewer than 10 validation lifts and are reported, not gated.
CAPACITY_TYPE_MEDIAN_MAX = {LiftType.CHAIRLIFT: 0.13, LiftType.GONDOLA: 0.14, LiftType.SURFACE_LIFT: 0.20}
PROTOCOLS = ("router", "pylons", "connectivity", "half", "connect", "capacity", "naming", "learning")

Box = tuple[float, float, float, float]


class PerClass(TypedDict):
    """Router agreement for one difficulty class, routed against real."""

    n: int
    distance_p50_p90_m: list[float] | None
    within_cap_routed_real: list[float | None]
    terrain_class_is_label_routed_real: list[float | None]
    cross_slope_routed_real: list[float | None]


class RouterReport(TypedDict):
    """The router protocol."""

    runs: int
    routed_share: float
    median_distance_m: float
    within_cap_share: float
    auto_within_one_class: float
    per_class: dict[str, PerClass]


class PylonReport(TypedDict):
    """The pylon protocol."""

    lifts: int
    feasible: int
    strict: int
    strict_share: float
    pylons_per_km_median: dict[str, float]


class ConnectivityReport(TypedDict):
    """The connectivity protocol."""

    mean: float
    grimentz_zinal: float
    per_resort: dict[str, float]


class HalfResort(TypedDict):
    """The half rebuild of one resort; the gates are judged only where the extension proposed something."""

    refused: str | None
    opportunity: bool  # a screen of the inputs, no feasibility proof: a kept lift network touches the lasso and the
    # hidden half holds a real serious lift
    empty: bool
    inside: bool
    within_extremes: bool
    quota: bool
    resort: str
    systems: int
    seconds: float
    scc_gate: bool
    recall: float
    coverage: float
    precision: float
    types: dict[str, int]


class HalfMedian(TypedDict):
    """Medians of the half rebuild over the resorts."""

    systems: float
    recall: float
    coverage: float
    precision: float
    seconds: float


class HalfReport(TypedDict):
    """The half-rebuild protocol."""

    resorts: list[HalfResort]
    median: HalfMedian
    attempts: int
    empty: int
    opportunities: int
    useful_share: float  # opportunity attempts with at least one proposal, over the opportunity attempts
    non_empty: int
    scc_gate: int  # non-empty attempts whose gate holds
    inside: bool
    within_extremes: bool
    quota: bool
    types: dict[str, int]


class ConnectPair(TypedDict):
    """One must-join pair."""

    pair: list[str]
    joined: bool
    seconds: float


class ConnectReport(TypedDict):
    """The resort-connection protocol."""

    pairs: list[ConnectPair]
    success_share: float


class CapacityStats(TypedDict):
    """The carrier model against the published capacities of one set of lifts; None where it holds none."""

    n: int
    median_abs_ln: float | None
    within_25: float | None
    within_50: float | None
    bias: float | None
    type_median_abs_ln: float | None  # the baseline: every lift at its type's median published capacity


class CapacityReport(TypedDict):
    """The capacity protocol: overall and per lift type."""

    overall: CapacityStats
    per_type: dict[str, CapacityStats]


class LearningReport(TypedDict):
    """The learning bar: the documented values, and every learned value regenerated from the learning set."""

    classify300: list[float]
    compared: int
    misses: list[str]


class Report(TypedDict):
    """The backtest report, in the order its keys are written."""

    alpinfans_version: str
    resorts: list[str]
    router: NotRequired[RouterReport]
    pylons: NotRequired[PylonReport]
    connectivity: NotRequired[ConnectivityReport]
    half_rebuild: NotRequired[HalfReport]
    connect: NotRequired[ConnectReport]
    capacity: NotRequired[CapacityReport]
    naming: NotRequired["NamingReport"]
    learning: NotRequired[LearningReport]
    misses: NotRequired[list[str]]


@dataclass(frozen=True)
class ForcedRun:
    """A run routed at its mapped class, measured against the real one."""

    distance: float
    within_cap: bool
    label_terrain: bool
    cross: float


@dataclass(frozen=True)
class RouterRun:
    """One real run of the router protocol."""

    label: str
    real_within_cap: bool
    real_label_terrain: bool
    real_cross: float
    forced: ForcedRun | None
    auto_within_one: bool


@dataclass(frozen=True)
class ConnectCase:
    """One must-join pair: (resort name, top-station lift name) of each end, and the lasso padding."""

    ends: tuple[tuple[str, str], ...]
    pad_deg: float


@dataclass(frozen=True)
class ProposedLift:
    """The part of one proposed lift the half rebuild reads."""

    type: str
    cable: F64
    warnings: list[Json]  # values beyond the type's extreme range and relaxed pylon layouts


@dataclass(frozen=True)
class ProposalView:
    """The part of one proposal the half rebuild reads."""

    id: str
    slopes: list[F64]
    lifts: list[ProposedLift]


@cache
def window_for(boxes: tuple[Box, ...]) -> DemWindow:
    """The DEM window around some bounding boxes plus the window margin.

    Args:
        boxes: The (w, s, e, n) boxes in degrees.

    Returns:
        The window read from the cached DEM.
    """
    b = np.asarray(boxes, dtype=np.float64)
    m = WINDOW_MARGIN_DEG
    return read_window(
        path=cache_path(),
        bounds=Bounds(west=b[:, 0].min() - m, south=b[:, 1].min() - m, east=b[:, 2].max() + m, north=b[:, 3].max() + m),
    )


def _box(*, a: AreaData) -> tuple[Box, ...]:
    return ((a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]),)


def _area_frame_ll(*, a: AreaData) -> F64:
    return np.asarray([[a.bbox[0], a.bbox[1]], [a.bbox[2], a.bbox[3]]], dtype=np.float64)


def call(*, s: Session, method: str, args: object, buf: NDArray[np.float32] | None) -> dict[str, Json]:
    """One request exactly as the worker sends it: JSON in, JSON out.

    Args:
        s: The session.
        method: The protocol method.
        args: The JSON-ready arguments.
        buf: The terrain values the method takes, if any.

    Returns:
        The decoded response.
    """
    text = dispatch(session=s, method=method, args_json=json.dumps(args), buf=buf)
    return json_obj(value=load_json(text=text), where=method)


def _ignore_progress(stage: str, pct: float) -> None:
    """The protocols show no progress."""


def session_for(*, rules_text: str, areas: list[Json], win: DemWindow) -> Session:
    """A session with the given areas loaded on the given window.

    Args:
        rules_text: The rules.json text.
        areas: The area files as HF publishes them.
        win: The terrain window.

    Returns:
        The loaded session.

    Raises:
        SystemExit: The load did not return a state.
    """
    s = new_session(rules_json=rules_text, progress=_ignore_progress)
    call(s=s, method="boot", args={"index": index_json()}, buf=None)
    dem_meta: dict[str, int | str] = {**win.meta(), "alpinfans_version": "backtest"}
    out = call(
        s=s,
        method="load_areas",
        args={"areas": areas, "dem_meta": dem_meta},
        buf=win.values.ravel(),
    )
    if "state" not in out:
        msg = f"load failed: {out}"
        raise SystemExit(msg)
    return s


# --- router ----------------------------------------------------------------------------------------------------


def _router_one(task: tuple[str, str, str, F64, F64]) -> RouterRun:
    rules_text, area_id, label, sk, real_xy = task
    rules = load_rules(text=rules_text)
    a = area(area_id)
    win = window_for(_box(a=a))
    frame = frame_for(lonlat=_area_frame_ll(a=a))
    real_m = measure(window=win, frame=frame, xy=real_xy, gradient_h=rules.calibration.learn_gradient_m)
    cls = RunClass(label)
    cor = build_corridor(window=win, frame=frame, sketch_xy=sk, rules=rules)
    forced = None if cor is None else route_class(window=win, cor=cor, run_class=cls, rules=rules).run
    auto = route_auto(window=win, frame=frame, sketch_xy=sk, rules=rules, classes=RUN_CLASS_ORDER)
    forced_run = None
    if forced is not None:
        forced_run = ForcedRun(
            distance=mean_deviation(line_xy=forced.xy, ref_xy=real_xy),
            within_cap=bool(forced.m.steep300 <= rules.runs[cls].cap300),
            label_terrain=forced.label == cls,
            cross=float(np.median(forced.m.cross)),
        )
    return RouterRun(
        label=label,
        real_within_cap=bool(real_m.steep300 <= rules.runs[cls].cap300),
        real_label_terrain=classify(steep300=real_m.steep300, rules=rules) == cls,
        real_cross=float(np.median(real_m.cross)),
        forced=forced_run,
        auto_within_one=(not isinstance(auto, Refusal))
        and abs(RUN_CLASS_ORDER.index(auto.label) - RUN_CLASS_ORDER.index(cls)) <= 1,
    )


def _router_tasks(
    *, row: IndexRow, rules_text: str, rules: Rules, rng: np.random.Generator
) -> list[tuple[str, str, str, F64, F64]]:
    a = area(row.id)
    win = window_for(_box(a=a))
    frame = frame_for(lonlat=_area_frame_ll(a=a))
    tasks: list[tuple[str, str, str, F64, F64]] = []
    for r in a.runs:
        if r.diff not in ALPINFANS_DIFFICULTY:
            continue
        xy = frame.xy_of(lonlat=r.lonlat)
        z = elevation(window=win, lon=r.lonlat[[0, -1], 0], lat=r.lonlat[[0, -1], 1])
        if z[0] < z[1]:
            xy = xy[::-1]
        xy = resample(xy=xy, step=rules.calibration.grid_route_m)
        length = float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))
        if (
            not (VALID_ROUTER_LEN_M[0] <= length <= VALID_ROUTER_LEN_M[1])
            or abs(float(z[0] - z[1])) < VALID_ROUTER_MIN_DROP_M
        ):
            continue
        tasks.append((rules_text, row.id, ALPINFANS_DIFFICULTY[r.diff].value, jittered_sketch(xy=xy, rng=rng), xy))
    return tasks


def _mean_or_none(*, values: list[bool]) -> float | None:
    if values:
        return float(np.mean(values))
    return None


def _median_or_none(*, values: list[float]) -> float | None:
    if values:
        return float(np.median(values))
    return None


def _per_class(*, rs: list[RouterRun]) -> PerClass:
    ro = [x.forced for x in rs if x.forced is not None]
    d = [x.distance for x in ro]
    return {
        "n": len(rs),
        "distance_p50_p90_m": [float(np.percentile(d, 50)), float(np.percentile(d, 90))] if d else None,
        "within_cap_routed_real": [
            _mean_or_none(values=[x.within_cap for x in ro]),
            float(np.mean([x.real_within_cap for x in rs])),
        ],
        "terrain_class_is_label_routed_real": [
            _mean_or_none(values=[x.label_terrain for x in ro]),
            float(np.mean([x.real_label_terrain for x in rs])),
        ],
        "cross_slope_routed_real": [
            _median_or_none(values=[x.cross for x in ro]),
            float(np.median([x.real_cross for x in rs])),
        ],
    }


def router_protocol(*, rows: tuple[IndexRow, ...], rules_text: str) -> RouterReport:
    """Route every real run of the validation resorts from a jittered sketch at its mapped class and automatically.

    Args:
        rows: The validation resorts.
        rules_text: The rules.json text.

    Returns:
        The router report.
    """
    rules = load_rules(text=rules_text)
    rng = np.random.default_rng(PROTOCOL_SEED)
    tasks = [t for row in rows for t in _router_tasks(row=row, rules_text=rules_text, rules=rules, rng=rng)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        res = list(pool.map(_router_one, tasks, chunksize=4))
    routed = [x.forced for x in res if x.forced is not None]
    per_class: dict[str, PerClass] = {}
    for c in RUN_CLASS_ORDER[:-1]:
        rs = [x for x in res if x.label == c.value]
        if not rs:
            continue
        per_class[c.value] = _per_class(rs=rs)
    return {
        "runs": len(res),
        "routed_share": len(routed) / len(res),
        "median_distance_m": float(np.median([x.distance for x in routed])),
        "within_cap_share": float(np.mean([x.within_cap for x in routed])),
        "auto_within_one_class": float(np.mean([x.auto_within_one for x in res])),
        "per_class": per_class,
    }


# --- pylons ----------------------------------------------------------------------------------------------------


def pylon_protocol(*, rows: tuple[IndexRow, ...], rules: Rules) -> PylonReport:
    """Lay out every real lift of the validation resorts.

    Args:
        rows: The validation resorts.
        rules: The planner parameters.

    Returns:
        The pylon report.

    Raises:
        SystemExit: A real lift was refused.
    """
    feasible = strict = total = 0
    per_km: dict[str, list[float]] = {t.value: [] for t in GENERATABLE}
    for row in rows:
        a = area(row.id)
        win = window_for(_box(a=a))
        for lift in a.lifts:
            st = lift_stations(lift=lift)
            geo = build(
                line=LiftLine(a=st[0], b=st[1], lift_type=lift.lift_type, origin=LiftOrigin.REAL),
                window=win,
                rules=rules,
            )
            if isinstance(geo, Refusal):
                msg = f"real lift {lift.source_id} refused"
                raise SystemExit(msg)
            total += 1
            feasible += geo.solution is not None
            strict += geo.strict
            if geo.strict and lift.lift_type in GENERATABLE and geo.length > 0:
                per_km[lift.lift_type.value].append(1000.0 * geo.n_pylons / geo.length)
    return {
        "lifts": total,
        "feasible": feasible,
        "strict": strict,
        "strict_share": strict / total,
        "pylons_per_km_median": {k: float(np.median(v)) for k, v in per_km.items() if v},
    }


# --- connectivity ----------------------------------------------------------------------------------------------


def core_share(*, s: Session) -> float:
    """The share of slope and lift ends inside the largest strongly connected component.

    Args:
        s: A loaded session.

    Returns:
        The share in [0, 1].
    """
    d = s.der()
    labels = scc_labels(graph=d.graph)
    core = int(np.argmax(np.bincount(labels)))
    ends = [(x.nodes[0], x.nodes[-1]) for x in s.model.slopes.values()] + [
        (x.bottom, x.top) for x in s.model.lifts.values()
    ]
    inside = [labels[d.graph.index(node_id=u)] == core and labels[d.graph.index(node_id=v)] == core for u, v in ends]
    return float(np.mean(inside))


def connectivity_protocol(*, rows: tuple[IndexRow, ...], rules_text: str) -> ConnectivityReport:
    """The core share of every validation resort and of Grimentz-Zinal.

    Args:
        rows: The validation resorts.
        rules_text: The rules.json text.

    Returns:
        The connectivity report.
    """
    shares: dict[str, float] = {}
    for row in [*rows, next(r for r in index() if r.name == GRIMENTZ_ZINAL)]:
        a = area(row.id)
        s = session_for(rules_text=rules_text, areas=[area_json(area_id=row.id)], win=window_for(_box(a=a)))
        shares[row.name] = core_share(s=s)
    valid = {r.name for r in rows}
    return {
        "mean": float(np.mean([v for k, v in shares.items() if k in valid])),
        "grimentz_zinal": shares[GRIMENTZ_ZINAL],
        "per_resort": shares,
    }


# --- half rebuild ----------------------------------------------------------------------------------------------


def centroid(*, parts: list[F64]) -> F64:
    """The length-weighted centroid of a line's parts: independent of how densely the line is mapped.

    Args:
        parts: The parts' (x, y) vertices.

    Returns:
        The centroid (x, y).
    """
    a = np.vstack([p[:-1] for p in parts])
    b = np.vstack([p[1:] for p in parts])
    w = np.hypot(*(b - a).T)
    return np.asarray(np.sum(0.5 * (a + b) * w[:, None], axis=0) / np.sum(w), dtype=np.float64)


def _kept_side(*, a: AreaData) -> tuple[list[bool], list[bool]]:
    """Per lift and per run, whether its centroid lies on the kept side of the median lift centroid."""
    frame = frame_for(lonlat=_area_frame_ll(a=a))
    lift_mid = [centroid(parts=[frame.xy_of(lonlat=p) for p in x.parts]) for x in a.lifts]
    run_mid = [centroid(parts=[frame.xy_of(lonlat=r.lonlat)]) for r in a.runs]
    mids = np.asarray(lift_mid, dtype=np.float64)
    axis = 0 if np.ptp(mids[:, 0]) >= np.ptp(mids[:, 1]) else 1
    cut = float(np.median(mids[:, axis]))
    return [m.item(axis) <= cut for m in lift_mid], [m.item(axis) <= cut for m in run_mid]


def _side(*, a: AreaData, lift_keep: list[bool], run_keep: list[bool], kept: bool) -> AreaData:
    """The features of one side of the split."""
    return replace(
        a,
        lifts=tuple(x for x, k in zip(a.lifts, lift_keep, strict=True) if k == kept),
        runs=tuple(r for r, k in zip(a.runs, run_keep, strict=True) if k == kept),
    )


def half_split(*, a: AreaData) -> tuple[AreaData, AreaData, F64]:
    """Split a resort along its long axis at the median lift centroid, each feature by its own centroid.

    Args:
        a: The resort.

    Returns:
        The kept half, the hidden half and the lasso around the hidden half.

    Raises:
        SystemExit: The two halves share a feature.
    """
    lift_keep, run_keep = _kept_side(a=a)
    keep = _side(a=a, lift_keep=lift_keep, run_keep=run_keep, kept=True)
    hide = _side(a=a, lift_keep=lift_keep, run_keep=run_keep, kept=False)
    if _identities(data=keep) & _identities(data=hide):
        msg = f"{a.name}: the kept and the hidden half share a feature"
        raise SystemExit(msg)
    pts = np.vstack([np.vstack(x.parts) for x in hide.lifts] + [r.lonlat for r in hide.runs])
    w, s_, e, n = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    return keep, hide, np.asarray([[w, s_], [e, s_], [e, n], [w, n]], dtype=np.float64)


Identity = tuple[str, str, bytes]


def _identities(*, data: AreaData) -> set[Identity]:
    """Every feature of an area by its complete identity: kind, base id and geometry (ids are not unique)."""
    return {identity(kind=Kind.LIFT, source_id=x.source_id, line=np.vstack(x.parts)) for x in data.lifts} | {
        identity(kind=Kind.SLOPE, source_id=r.source_id, line=r.lonlat) for r in data.runs
    }


def _feature_identity(*, feature: Json, where: str) -> Identity:
    """A published feature's identity, built from its geometry exactly as the area contract reads it."""
    f = json_obj(value=feature, where=where)
    props = json_obj(value=f["properties"], where=where)
    geometry = json_obj(value=f["geometry"], where=where)
    kind = json_str(value=props["kind"], where=where)
    source_id = json_str(value=props["id"], where=where)
    coords = geometry["coordinates"]
    if geometry["type"] == "MultiLineString":
        line = np.vstack(
            [np.asarray(json_rows(value=c, where=where), dtype=np.float64) for c in json_arr(value=coords, where=where)]
        )
    else:
        line = np.asarray(json_rows(value=coords, where=where), dtype=np.float64)
    if kind == "lift":
        return identity(kind=Kind.LIFT, source_id=source_id, line=line)
    if kind == "run":
        return identity(kind=Kind.SLOPE, source_id=source_id, line=line)
    msg = f"{where}: unknown kind {kind!r}"
    raise ValueError(msg)


def kept_area_json(*, keep: AreaData, hide: AreaData, full: Json) -> Json:
    """The published area file holding exactly the kept half's features, every hidden one withheld.

    Raises:
        SystemExit: A kept feature is missing from the file, or a withheld one is kept.
    """
    doc = json_obj(value=full, where=keep.id)
    feats = json_arr(value=doc["features"], where=keep.id)
    want, hidden = _identities(data=keep), _identities(data=hide)
    kept: list[Json] = []
    found: set[Identity] = set()
    for i, f in enumerate(feats):
        key = _feature_identity(feature=f, where=f"{keep.id}.features[{i}]")
        if key in want:
            kept.append(f)
            found.add(key)
    if found != want or found & hidden:
        msg = f"{keep.name}: the kept file does not hold exactly the kept half"
        raise SystemExit(msg)
    return {**doc, "features": kept}


def _near_length(*, lines: list[F64], targets: list[F64], radius: float, step: float) -> tuple[float, float]:
    """The length of the lines within the radius of a target, and their whole length, both in metres.

    Each line is cut into segments of at most the step and a segment counts with its own length where its midpoint
    lies within the radius of a target densified at the same step.
    """
    if not lines:
        return 0.0, 0.0
    dense = [resample(xy=x, step=step) for x in lines]
    mid = np.vstack([0.5 * (x[:-1] + x[1:]) for x in dense])
    length = np.concatenate([np.hypot(*np.diff(x, axis=0).T) for x in dense])
    total = float(np.sum(length))
    if not targets:
        return 0.0, total
    d, _ = cKDTree(np.vstack([resample(xy=x, step=step) for x in targets])).query(mid)
    return float(np.sum(length[d <= radius])), total


def matched(*, hidden: list[F64], generated: list[F64], radius: float) -> int:
    """How many hidden points a distinct generated point lies within the radius of, one to one (W Kuhn 1955).

    An unmatched pair costs more than every admissible pair together, so the assignment matches as many as it can.

    Args:
        hidden: The hidden points (x, y).
        generated: The generated points (x, y).
        radius: The match radius, m.

    Returns:
        The number of matched pairs.
    """
    if not hidden or not generated:
        return 0
    h, g = np.asarray(hidden, dtype=np.float64), np.asarray(generated, dtype=np.float64)
    d = np.hypot(h[:, None, 0] - g[None, :, 0], h[:, None, 1] - g[None, :, 1])
    outside = radius * (min(len(h), len(g)) + 1)
    cost = np.where(d <= radius, d, outside)
    rows, cols = linear_sum_assignment(cost)
    return int(np.sum(d[rows, cols] <= radius))


def _points(*, value: Json, where: str) -> F64:
    return np.asarray(json_rows(value=value, where=where), dtype=np.float64)


def _proposal(*, value: Json) -> ProposalView:
    p = json_obj(value=value, where="proposal")
    slopes = [
        _points(value=json_obj(value=sl, where="proposal slope")["coords"], where="proposal slope coords")
        for sl in json_arr(value=p["slopes"], where="proposal slopes")
    ]
    lifts = []
    for lf in json_arr(value=p["lifts"], where="proposal lifts"):
        o = json_obj(value=lf, where="proposal lift")
        lifts.append(
            ProposedLift(
                type=json_str(value=o["type"], where="proposal lift type"),
                cable=_points(value=o["cable"], where="proposal lift cable"),
                warnings=json_arr(value=o["warnings"], where="proposal lift warnings"),
            )
        )
    return ProposalView(id=json_str(value=p["id"], where="proposal id"), slopes=slopes, lifts=lifts)


def _hidden_tops(*, hide: AreaData, win: DemWindow, frame_ll: F64) -> list[F64]:
    frame = frame_for(lonlat=frame_ll)
    tops: list[F64] = []
    for x in hide.lifts:
        if x.lift_type in GENERATABLE:
            st = lift_stations(lift=x)
            z = elevation(window=win, lon=st[:, 0], lat=st[:, 1])
            tops.append(frame.xy_of(lonlat=st)[int(np.argmax(z))])  # the higher station is the top
    return tops


def _fit(
    *, props: list[ProposalView], hide: AreaData, win: DemWindow, lasso: F64, step: float
) -> tuple[float, float, float]:
    """One-to-one recall of the hidden lift tops, length-weighted coverage of the hidden runs and precision."""
    frame = frame_for(lonlat=lasso)
    gen_runs = [frame.xy_of(lonlat=sl[:, :2]) for p in props for sl in p.slopes]
    gen_tops = [frame.xy_of(lonlat=lf.cable[[-1], :2])[0] for p in props for lf in p.lifts]
    hid_runs = [frame.xy_of(lonlat=r.lonlat) for r in hide.runs]
    hid_tops = _hidden_tops(hide=hide, win=win, frame_ll=lasso)
    recall = matched(hidden=hid_tops, generated=gen_tops, radius=VALID_RECALL_M) / len(hid_tops) if hid_tops else 0.0
    cov_n, cov_d = _near_length(lines=hid_runs, targets=gen_runs, radius=VALID_COVERAGE_M, step=step)
    pre_n, pre_d = _near_length(lines=gen_runs, targets=hid_runs, radius=VALID_COVERAGE_M, step=step)
    return recall, cov_n / cov_d if cov_d else 0.0, pre_n / pre_d if pre_d else 0.0


def _opportunity(*, s: Session, hide: AreaData, lasso: F64) -> bool:
    """The opportunity screen, decided from the inputs before the extension runs; necessary, never sufficient.

    A kept network with a lift touches the lasso (Extend has something to grow) and the hidden half holds a real
    serious lift (real terrain there carries a system). It proves no strict, typical system fits inside the lasso.
    """
    if not any(x.lift_type in GENERATABLE for x in hide.lifts):
        return False
    g = s.der().graph
    labels = scc_labels(graph=g)
    with_lift = {
        int(labels[g.index(node_id=x.bottom)])
        for x in s.model.lifts.values()
        if labels[g.index(node_id=x.bottom)] == labels[g.index(node_id=x.top)]
    }
    frame = frame_for(lonlat=lasso)
    ids = list(s.model.nodes)
    pts = frame.xy_of(lonlat=np.asarray([s.model.nodes[n].lonlat for n in ids], dtype=np.float64))
    inside = points_in_polygon(points_xy=pts, polygon_xy=frame.xy_of(lonlat=lasso))
    return any(int(labels[g.index(node_id=n)]) in with_lift for n, ok in zip(ids, inside.tolist(), strict=True) if ok)


def _inside_lasso(*, props: list[ProposalView], lasso: F64) -> bool:
    frame = frame_for(lonlat=lasso)
    poly = frame.xy_of(lonlat=lasso)
    gen_runs = [frame.xy_of(lonlat=sl[:, :2]) for p in props for sl in p.slopes]
    return all(points_in_polygon(points_xy=x, polygon_xy=poly).all() for x in gen_runs) and all(
        points_in_polygon(points_xy=frame.xy_of(lonlat=lf.cable[:, :2]), polygon_xy=poly).all()
        for p in props
        for lf in p.lifts
    )


def _scc_gate(*, s: Session, props: list[ProposalView], lasso: F64) -> bool:
    """Whether, with every proposal accepted, the design keeps the documented SCC gate of automatic extension.

    Each generated lift and slope has both ends in one strongly connected component holding a network the lasso
    touched, and no component holds two of the design's networks: Extend grows what it touches and never joins.
    """
    if not props:
        return True
    networks = design_networks(model=s.model, window=s.win(), rules=s.rules)
    frame = frame_for(lonlat=lasso)
    touched = lasso_networks(model=s.model, networks=networks, frame=frame, lasso_xy=frame.xy_of(lonlat=lasso))
    call(s=s, method="accept", args={"proposal_ids": [p.id for p in props]}, buf=None)
    graph = s.der().graph
    labels = scc_labels(graph=graph)

    def label(n: str) -> int:
        return int(labels[graph.index(node_id=n)])

    held = [label(min(net)) for net in networks]
    grown = {label(min(net)) for net in networks if net & touched}

    def kept(u: str, v: str) -> bool:
        return label(u) == label(v) and label(u) in grown

    return (
        len(set(held)) == len(held)
        and all(kept(x.bottom, x.top) for x in s.model.lifts.values() if x.source_id is None)
        and all(kept(x.nodes[0], x.nodes[-1]) for x in s.model.slopes.values() if x.source_id is None)
    )


def _extend_half(*, s: Session, lasso: F64, name: str) -> tuple[str | None, list[ProposalView], float]:
    """Extend into the lasso: the refusal reason, the proposals and the seconds it took."""
    t = time.time()
    out = call(s=s, method="extend", args={"lasso": lasso.tolist()}, buf=None)
    seconds = time.time() - t
    if "needs_window" in out:
        msg = f"{name}: the protocol window misses terrain the extension needs"
        raise SystemExit(msg)
    refused = (
        json_str(value=json_obj(value=out["refused"], where="refused")["reason"], where="reason")
        if "refused" in out
        else None
    )
    props = (
        [
            _proposal(value=p)
            for p in json_arr(value=json_obj(value=out["state"], where="state")["proposals"], where="proposals")
        ]
        if "state" in out
        else []
    )
    return refused, props, seconds


def _quota(*, types: Counter[str], rules_text: str) -> bool:
    """Whether each generated lift type stays within its learned share of the generated lifts."""
    rules = load_rules(text=rules_text)
    n = sum(types.values())
    return all(types[t.value] <= math.ceil(generated_share(rules=rules, lift_type=t) * n) for t in GENERATABLE)


def _half_one(task: tuple[str, str]) -> HalfResort:
    rules_text, area_id = task
    a = area(area_id)
    keep, hide, lasso = half_split(a=a)
    win = window_for(_box(a=a))
    kept_file = kept_area_json(keep=keep, hide=hide, full=area_json(area_id=area_id))
    s = session_for(rules_text=rules_text, areas=[kept_file], win=win)
    opportunity = _opportunity(s=s, hide=hide, lasso=lasso)
    refused, props, seconds = _extend_half(s=s, lasso=lasso, name=a.name)
    fit = _fit(props=props, hide=hide, win=win, lasso=lasso, step=load_rules(text=rules_text).calibration.grid_route_m)
    types = Counter(lf.type for p in props for lf in p.lifts)
    return {
        "refused": refused,
        "opportunity": opportunity,
        "empty": not props,
        "inside": _inside_lasso(props=props, lasso=lasso),
        "within_extremes": all(lf.warnings == [] for p in props for lf in p.lifts),
        "quota": _quota(types=types, rules_text=rules_text),
        "resort": a.name,
        "systems": len(props),
        "seconds": round(seconds, 1),
        "scc_gate": _scc_gate(s=s, props=props, lasso=lasso),
        "recall": fit[0],
        "coverage": fit[1],
        "precision": fit[2],
        "types": dict(types),
    }


def half_rebuild(*, rows: tuple[IndexRow, ...], rules_text: str) -> HalfReport:
    """Hide half of every validation resort and let automatic extension rebuild it.

    Args:
        rows: The validation resorts.
        rules_text: The rules.json text.

    Returns:
        The half-rebuild report.
    """
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        res = list(pool.map(_half_one, [(rules_text, r.id) for r in rows]))
    med: HalfMedian = {
        "systems": float(np.median([x["systems"] for x in res])),
        "recall": float(np.median([x["recall"] for x in res])),
        "coverage": float(np.median([x["coverage"] for x in res])),
        "precision": float(np.median([x["precision"] for x in res])),
        "seconds": float(np.median([x["seconds"] for x in res])),
    }
    types: Counter[str] = Counter()
    for x in res:
        types.update(x["types"])
    built = [x for x in res if not x["empty"]]  # an empty attempt passes every gate vacuously, so it counts apart
    offered = [x for x in res if x["opportunity"]]
    return {
        "resorts": res,
        "median": med,
        "attempts": len(res),
        "empty": len(res) - len(built),
        "opportunities": len(offered),
        "useful_share": sum(not x["empty"] for x in offered) / len(offered) if offered else 0.0,
        "non_empty": len(built),
        "scc_gate": sum(x["scc_gate"] for x in built),
        "inside": all(x["inside"] for x in built),
        "within_extremes": all(x["within_extremes"] for x in built),
        "quota": all(x["quota"] for x in built),
        "types": dict(types),
    }


# --- capacity --------------------------------------------------------------------------------------------------

Estimate = tuple[Identity, str, float, float, float]  # lift, type, estimate, published capacity, type median


def hidden_capacity_json(*, full: Json, where: str) -> Json:
    """The published area file with every lift's capacity set to 0, which the data contract reads as unpublished.

    Args:
        full: The area file.
        where: The area, for errors.

    Returns:
        The area file with every capacity hidden.
    """
    doc = json_obj(value=full, where=where)
    out: list[Json] = []
    for i, f in enumerate(json_arr(value=doc["features"], where=where)):
        feat = json_obj(value=f, where=f"{where}.features[{i}]")
        props = json_obj(value=feat["properties"], where=f"{where}.features[{i}].properties")
        hidden = json_str(value=props["kind"], where=f"{where}.features[{i}].kind") == Kind.LIFT.value
        if hidden:
            out.append({**feat, "properties": {**props, "capacity": 0}})
        elif not hidden:
            out.append(feat)
        else:
            raise ValueError(hidden)
    return {**doc, "features": out}


def station_key(*, source_id: str, stations: F64) -> Identity:
    """A lift's identity by its base id and its two stations in either order."""
    return identity(kind=Kind.LIFT, source_id=source_id, line=stations[np.lexsort(stations.T[::-1])])


def _capacity_one(task: tuple[str, str]) -> list[Estimate]:
    """Every real lift of one validation resort with a published capacity, estimated with every capacity hidden.

    Raises:
        SystemExit: A lift kept a set capacity, so the capacity was not hidden.
    """
    rules_text, area_id = task
    a = area(area_id)
    rules = load_rules(text=rules_text)
    hidden = hidden_capacity_json(full=area_json(area_id=area_id), where=a.name)
    s = session_for(rules_text=rules_text, areas=[hidden], win=window_for(_box(a=a)))
    published = {
        station_key(source_id=x.source_id, stations=lift_stations(lift=x)): x.capacity
        for x in a.lifts
        if x.capacity > 0
    }
    d = s.der()
    real: list[tuple[Identity, str]] = []
    for lid, x in s.model.lifts.items():
        if x.source is not None and d.lifts[lid].capacity.basis != CapacityBasis.SET:
            real.append((station_key(source_id=x.source.id, stations=x.source.line), lid))
        elif x.source is None or d.lifts[lid].capacity.basis == CapacityBasis.SET:
            msg = f"{a.name}: lift {lid} is not a real lift with its capacity hidden"
            raise SystemExit(msg)
        else:
            raise ValueError(lid)
    lifts = s.model.lifts
    return [
        (
            key,
            lifts[lid].lift_type.value,
            d.lifts[lid].capacity.capacity,
            published[key],
            rules.lifts[lifts[lid].lift_type].capacity.p50,
        )
        for key, lid in real
        if key in published
    ]


def capacity_stats(*, estimates: list[Estimate]) -> CapacityStats:
    """Median |ln(pred / Q)|, the shares within 25 % and 50 %, the bias and the type-median baseline.

    Args:
        estimates: The lifts.

    Returns:
        The statistics, None for an empty set.
    """
    if not estimates:
        return {
            "n": 0,
            "median_abs_ln": None,
            "within_25": None,
            "within_50": None,
            "bias": None,
            "type_median_abs_ln": None,
        }
    elif estimates:
        pred, real, median = (np.asarray([e[k] for e in estimates], dtype=np.float64) for k in (2, 3, 4))
        ln = np.log(pred / real)
        rel = np.abs(pred / real - 1.0)
        return {
            "n": len(estimates),
            "median_abs_ln": round(float(np.median(np.abs(ln))), 4),
            "within_25": round(float(np.mean(rel <= CAPACITY_WITHIN[0])), 4),
            "within_50": round(float(np.mean(rel <= CAPACITY_WITHIN[1])), 4),
            "bias": round(float(np.expm1(np.median(ln))), 4),
            "type_median_abs_ln": round(float(np.median(np.abs(np.log(median / real)))), 4),
        }
    else:
        raise ValueError(estimates)


def capacity_protocol(*, rows: tuple[IndexRow, ...], rules_text: str) -> CapacityReport:
    """Load every validation resort with every published capacity hidden and compare the estimate with it.

    A lift several resorts hold counts once.

    Args:
        rows: The validation resorts.
        rules_text: The rules.json text.

    Returns:
        The capacity report.
    """
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        res = list(pool.map(_capacity_one, [(rules_text, r.id) for r in rows]))
    unique = list({e[0]: e for es in res for e in es}.values())
    return {
        "overall": capacity_stats(estimates=unique),
        "per_type": {t.value: capacity_stats(estimates=[e for e in unique if e[1] == t.value]) for t in LiftType},
    }


def _above(*, value: float | None, bound: float | None) -> bool:
    """Whether a statistic misses an upper bound; a set without lifts misses every bound."""
    return value is None or bound is None or value > bound


def _below(*, value: float | None, bound: float) -> bool:
    """Whether a statistic misses a lower bound; a set without lifts misses every bound."""
    return value is None or value < bound


def _beyond(*, value: float | None, bound: float) -> bool:
    """Whether a signed statistic lies farther from zero than the bound; a set without lifts misses every bound."""
    return value is None or abs(value) > bound


def capacity_misses(*, report: CapacityReport) -> list[str]:
    """The capacity thresholds missed, each also bounded by the type-median baseline of the same run.

    Args:
        report: The capacity report.

    Returns:
        The missed thresholds.
    """
    o = report["overall"]
    per = report["per_type"]
    gated = [("all", o)] + [(t.value, per[t.value]) for t in CAPACITY_TYPE_MEDIAN_MAX]
    checks = [
        ("capacity median |ln|", _above(value=o["median_abs_ln"], bound=CAPACITY_MEDIAN_MAX)),
        ("capacity within 25 %", _below(value=o["within_25"], bound=CAPACITY_WITHIN_25_MIN)),
        ("capacity within 50 %", _below(value=o["within_50"], bound=CAPACITY_WITHIN_50_MIN)),
        ("capacity bias", _beyond(value=o["bias"], bound=CAPACITY_BIAS_MAX)),
        *[
            (f"capacity median |ln| of {t.value}", _above(value=per[t.value]["median_abs_ln"], bound=bound))
            for t, bound in CAPACITY_TYPE_MEDIAN_MAX.items()
        ],
        *[
            (
                f"capacity of {name} above the type-median baseline",
                _above(value=st["median_abs_ln"], bound=st["type_median_abs_ln"]),
            )
            for name, st in gated
        ],
    ]
    return [m for m, bad in checks if bad]


# --- connecting resorts ----------------------------------------------------------------------------------------


def _connect_cases() -> list[ConnectCase]:
    where = "connect_cases.json"
    doc = json_obj(value=load_json(text=(ROOT / "scripts" / where).read_text()), where=where)
    cases = []
    for c in json_arr(value=doc["cases"], where=where):
        o = json_obj(value=c, where=where)
        ends = []
        for e in json_arr(value=o["ends"], where=where):
            resort, lift = json_arr(value=e, where=where)
            ends.append((json_str(value=resort, where=where), json_str(value=lift, where=where)))
        cases.append(ConnectCase(ends=tuple(ends), pad_deg=json_num(value=o["pad_deg"], where=where)))
    return cases


CONNECT_CASES = _connect_cases()


def _tops_and_lasso(*, s: Session, case: ConnectCase) -> tuple[list[str], list[list[np.float64]]]:
    """The named top station of each end, and the lasso around them padded by the margin of the case."""
    tops = []
    for _, lift_name in case.ends:
        (lift,) = [x for x in s.model.lifts.values() if x.name == lift_name]
        tops.append(lift.top)
    ll = np.asarray([s.model.nodes[t].lonlat for t in tops], dtype=np.float64)
    pad = case.pad_deg
    lo, hi = ll.min(axis=0) - pad, ll.max(axis=0) + pad
    return tops, [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]


def connect_case(*, rules_text: str, case: ConnectCase) -> ConnectPair:
    """One must-join pair, joined when a skier gets from either top to the other without riding a lift down.

    Both resorts are loaded, a lasso goes around a named top station of each padded by the case's margin, and
    every proposal is accepted.

    Args:
        rules_text: The rules.json text.
        case: The pair.

    Returns:
        The pair's result.
    """
    rows = [
        max((r for r in index() if r.name == name and (r.n_lifts > 0 or r.km > 0)), key=lambda r: r.km)
        for name, _ in case.ends
    ]
    box = (
        min(r.bbox[0] for r in rows),
        min(r.bbox[1] for r in rows),
        max(r.bbox[2] for r in rows),
        max(r.bbox[3] for r in rows),
    )
    s = session_for(rules_text=rules_text, areas=[area_json(area_id=r.id) for r in rows], win=window_for((box,)))
    tops, lasso = _tops_and_lasso(s=s, case=case)
    t = time.time()
    out = call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    seconds = time.time() - t
    joined = False
    if "state" in out:
        props = json_arr(value=json_obj(value=out["state"], where="state")["proposals"], where="proposals")
        call(s=s, method="accept", args={"proposal_ids": [_proposal(value=p).id for p in props]}, buf=None)
        g = build_graph(model=s.model, window=s.win(), rules=s.rules)
        labels = skiable_labels(graph=g)
        joined = bool(labels[g.index(node_id=tops[0])] == labels[g.index(node_id=tops[1])])
    return {"pair": [lift for _, lift in case.ends], "joined": joined, "seconds": round(seconds, 1)}


def connect_protocol(*, rules_text: str) -> ConnectReport:
    """Every must-join pair, and the share joined by slopes.

    Args:
        rules_text: The rules.json text.

    Returns:
        The connection report.
    """
    results = [connect_case(rules_text=rules_text, case=c) for c in CONNECT_CASES]
    return {"pairs": results, "success_share": sum(1 for x in results if x["joined"]) / len(results)}


def _tolerance(*, path: str) -> tuple[float, bool]:
    """The documented tolerance of one learned value: (bound, relative)."""
    if path.startswith("classify300"):
        return LEARN_BOUNDS_TOL, False
    return LEARN_REL_TOL, True


Diff = tuple[int, list[str]]  # the number of compared leaves and the paths that differ


def _leaf_difference(*, shipped: Json, fresh: Json, path: str) -> list[str]:
    """One leaf: a number within its documented tolerance, anything else equal."""
    numbers = all(isinstance(x, int | float) and not isinstance(x, bool) for x in (shipped, fresh))
    if numbers:
        bound, relative = _tolerance(path=path)
        a, b = json_num(value=shipped, where=path), json_num(value=fresh, where=path)
        ok = abs(b - a) <= (bound * abs(a) if relative else bound)
    else:
        ok = shipped == fresh
    if ok:
        return []
    return [f"{path}: {shipped!r} regenerates as {fresh!r}"]


def _differences(*, shipped: Json, fresh: Json, path: str) -> Diff:
    """Every leaf of the shipped rules against its regenerated value, walked through objects and arrays.

    Returns:
        The number of compared leaves and the paths that differ.
    """
    if path in LEARN_NOT_COMPARED:
        return 0, []
    pairs: list[tuple[Json, Json, str]]
    if isinstance(shipped, dict) and isinstance(fresh, dict) and shipped.keys() == fresh.keys():
        pairs = [(shipped[k], fresh[k], f"{path}.{k}".lstrip(".")) for k in shipped]
    elif isinstance(shipped, list) and isinstance(fresh, list) and len(shipped) == len(fresh):
        pairs = [(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(shipped, fresh, strict=True))]
    elif isinstance(shipped, dict | list) or isinstance(fresh, dict | list):
        return 1, [f"{path}: the shape differs"]
    else:
        return 1, _leaf_difference(shipped=shipped, fresh=fresh, path=path)
    out = [_differences(shipped=x, fresh=y, path=w) for x, y, w in pairs]
    return sum(n for n, _ in out), [m for _, ms in out for m in ms]


def learning_check(*, rules_text: str) -> LearningReport:
    """The documented learning bar: the documented boundaries, and every value regenerated from the learning set.

    The regeneration keeps the shipped calibration's CHOICE and fitted values and recomputes everything else, so it
    reproduces every learned table and every learned or derived calibration value; the fit itself is not re-run.

    Args:
        rules_text: The shipped rules.json text.

    Returns:
        The documented values, the number of compared values and the bars they miss.
    """
    rules = load_rules(text=rules_text)
    shipped = json_obj(value=load_json(text=rules_text), where="rules.json")
    base = {
        k: json_obj(value=v, where=f"rules.json calibration.{k}")
        for k, v in json_obj(value=shipped["calibration"], where="rules.json calibration").items()
    }
    compared, misses = _differences(shipped=shipped, fresh=build_rules(calibrate=False, base=base), path="")
    bounds_ok = all(abs(a - b) <= LEARN_BOUNDS_TOL for a, b in zip(rules.classify300, LEARN_BOUNDS, strict=True))
    misses += [m for m, bad in (("class boundaries", not bounds_ok),) if bad]
    return {
        "classify300": list(rules.classify300),
        "compared": compared,
        "misses": misses,
    }


# --- naming ----------------------------------------------------------------------------------------------------


class LooReport(TypedDict):
    """Leave-one-out naming of the real objects: the rule's score against a random place as near as the right one."""

    objects: int
    score: float  # share whose chosen place equals a place of its real name
    baseline: float  # mean chance of a uniformly random place no farther than the nearest right one
    one_segment_lifts: int
    lifts_top: float  # one-segment lifts named right from their top station (the rule)
    lifts_bottom: float  # the same lifts named right from their bottom station instead
    good: list[str]
    bad: list[str]


class PrecisionReport(TypedDict):
    """The extraction's precision on a labelled random sample of the extracted places."""

    sample: int
    labelled: int
    precision: float | None  # None until every sampled place is labelled


class DistanceReport(TypedDict):
    """The distance from new objects of the Connect and Extend cases to the place that names them, m."""

    objects: int
    p50: float
    p90: float
    p99: float
    max: float


class NamingReport(TypedDict):
    """The naming protocol: the evaluation numbers, and its two gates."""

    leave_one_out: LooReport
    precision: PrecisionReport
    distance: DistanceReport
    load_ms: float  # the load step (extraction and k-d tree) for the largest design, median of the repeats
    load_design: str
    load_objects: int
    unnamed: list[str]  # gate: generated objects whose name is no place
    contract: list[str]  # gate: extracted places that break the extraction contract


NAMING_DIR = ROOT / "data" / "work" / "research" / "naming"
NAMING_LABELS = NAMING_DIR / "precision_labels.json"
NAMING_SAMPLE = 300  # the size of the labelled sample of extracted places
NAMING_EXAMPLES = 12  # good and bad leave-one-out choices the report lists
LOAD_REPEATS = 5


@dataclass(frozen=True)
class LooObject:
    """One real object of the leave-one-out run."""

    name: str
    ok: bool
    baseline: float
    distance: float
    chosen: str
    one_segment_lift: bool
    bottom_ok: bool


@dataclass(frozen=True)
class Anchors:
    """A real object's name, the anchor the rule names it from, its bottom station, and its kind of name."""

    name: str
    rule: F64
    bottom: F64
    one_segment_lift: bool


def _named(*, name: str | None) -> str:
    if name is not None:
        return name
    if name is None:
        msg = "a place of the design comes from a named object"
        raise SystemExit(msg)
    msg = "unreachable: a name is a string or None"
    raise ValueError(msg)


def _sourced(*, sid: str | None) -> str:
    if sid is not None:
        return sid
    if sid is None:
        msg = "a place of the design comes from a real object"
        raise SystemExit(msg)
    msg = "unreachable: a source id is a string or None"
    raise ValueError(msg)


def _feature(*, s: Session, object_id: str) -> str:
    """The mapped feature of a real object: its parts share the base source id, so they leave together."""
    if object_id in s.model.slopes:
        return f"slope:{base_id(source_id=_sourced(sid=s.model.slopes[object_id].source_id))}"
    if object_id in s.model.lifts:
        return f"lift:{base_id(source_id=_sourced(sid=s.model.lifts[object_id].source_id))}"
    msg = f"unreachable: object {object_id}"
    raise ValueError(msg)


def _anchors(*, s: Session, object_id: str) -> Anchors:
    if object_id in s.model.lifts:
        lift = s.model.lifts[object_id]
        name = _named(name=lift.name)
        return Anchors(
            name=name,
            rule=s.model.nodes[lift.top].lonlat,
            bottom=s.model.nodes[lift.bottom].lonlat,
            one_segment_lift=len(segments(name=name)) == 1,
        )
    if object_id in s.model.slopes:
        slope = s.model.slopes[object_id]
        start = slope.coords[0, :2]
        return Anchors(name=_named(name=slope.name), rule=start, bottom=start, one_segment_lift=False)
    msg = f"unreachable: object {object_id}"
    raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class PlaceSet:
    """Every place in memory with its position on the sphere and the feature it comes from ("" for the index)."""

    texts: list[str]
    xyz: F64
    owners: list[str]


def mapped(*, s: Session, a: AreaData) -> Model:
    """The design with only the names the map gives: a real object the map leaves unnamed has no name here.

    Returns:
        The model with every generated name taken off again.
    """
    named = {x.source_id for x in a.lifts if x.name} | {x.source_id for x in a.runs if x.name}
    slopes = {k: replace(x, name=None) for k, x in s.model.slopes.items() if x.source_id not in named}
    lifts = {k: replace(x, name=None) for k, x in s.model.lifts.items() if x.source_id not in named}
    return replace(
        s.model,
        slopes=frozen_map(d={**s.model.slopes, **slopes}),
        lifts=frozen_map(d={**s.model.lifts, **lifts}),
    )


def place_set(*, s: Session, model: Model) -> PlaceSet:
    """The places of a design's real names and of the index, each with the feature it comes from.

    Returns:
        The places.
    """
    owned = object_places(model=model, rules=s.rules.names)
    places = [p for _, p in owned] + list(s.index)
    owners = [_feature(s=s, object_id=oid) for oid, _ in owned] + [""] * len(s.index)
    xyz = sphere_xyz(lonlat=np.asarray([p.lonlat for p in places], dtype=np.float64))
    return PlaceSet(texts=[p.text for p in places], xyz=xyz, owners=owners)


@dataclass(frozen=True)
class Choice:
    """The place the rule chooses for one anchor among the other places."""

    text: str
    distance: float
    baseline: float  # the chance of a uniformly random place no farther than the nearest right one


def choice(*, ps: PlaceSet, others: NDArray[np.bool_], at: F64, truths: set[str]) -> Choice:
    """The nearest other place, and the random baseline at the distance of the nearest right place.

    Returns:
        The choice.
    """
    d = np.linalg.norm(ps.xyz - sphere_xyz(lonlat=at.reshape(1, 2)), axis=1)
    d_other = np.where(others, d, np.inf)
    chosen = int(np.argmin(d_other))
    right = others & np.asarray([t in truths for t in ps.texts], dtype=np.bool_)
    if not np.any(right):
        return Choice(text=ps.texts[chosen], distance=float(d_other[chosen]), baseline=0.0)
    if np.any(right):
        disc = others & (d <= float(np.min(d[right])))
        baseline = float(np.sum(disc & right) / np.sum(disc))
        return Choice(text=ps.texts[chosen], distance=float(d_other[chosen]), baseline=baseline)
    msg = "unreachable: some place is right or none is"
    raise ValueError(msg)


def _loo_one(task: tuple[str, str]) -> list[LooObject]:
    """Every real object of one validation area named by the rule from every place but its own feature's."""
    rules_text, area_id = task
    a = area(area_id)
    s = session_for(rules_text=rules_text, areas=[area_json(area_id=area_id)], win=window_for(_box(a=a)))
    model = mapped(s=s, a=a)
    ps = place_set(s=s, model=model)
    by_object: dict[str, set[str]] = {}
    for oid, p in object_places(model=model, rules=s.rules.names):
        by_object.setdefault(oid, set()).add(p.text)
    out: list[LooObject] = []
    for oid, truths in sorted(by_object.items()):
        feature = _feature(s=s, object_id=oid)
        others = np.asarray([o != feature for o in ps.owners], dtype=np.bool_)
        anchors = _anchors(s=s, object_id=oid)
        rule = choice(ps=ps, others=others, at=anchors.rule, truths=truths)
        bottom = choice(ps=ps, others=others, at=anchors.bottom, truths=truths)
        out.append(
            LooObject(
                name=anchors.name,
                ok=rule.text in truths,
                baseline=rule.baseline,
                distance=rule.distance,
                chosen=rule.text,
                one_segment_lift=anchors.one_segment_lift,
                bottom_ok=bottom.text in truths,
            )
        )
    return out


def _example(*, x: LooObject) -> str:
    return f"{x.name} -> {x.chosen} ({round(x.distance)} m)"


def leave_one_out(*, rows: tuple[IndexRow, ...], rules_text: str) -> LooReport:
    """Each real object of the validation areas whose name yields a place, named by the rule from all other places.

    Returns:
        The leave-one-out report.
    """
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        objs = [x for xs in pool.map(_loo_one, [(rules_text, r.id) for r in rows]) for x in xs]
    lifts = [x for x in objs if x.one_segment_lift]
    return {
        "objects": len(objs),
        "score": float(np.mean([x.ok for x in objs])),
        "baseline": float(np.mean([x.baseline for x in objs])),
        "one_segment_lifts": len(lifts),
        "lifts_top": float(np.mean([x.ok for x in lifts])),
        "lifts_bottom": float(np.mean([x.bottom_ok for x in lifts])),
        "good": [_example(x=x) for x in objs if x.ok][:NAMING_EXAMPLES],
        "bad": [_example(x=x) for x in objs if not x.ok][:NAMING_EXAMPLES],
    }


@dataclass(frozen=True)
class Extracted:
    """One extracted place and the name it was read from."""

    place: str
    name: str


def extracted(*, rows: tuple[IndexRow, ...], rules: Rules) -> list[Extracted]:
    """Every distinct place read from the validation areas' importable names and from the search index.

    Returns:
        The places with their names, in sorted order.
    """
    lifts = {x.name for r in rows for x in area(r.id).lifts}
    runs = {x.name for r in rows for x in area(r.id).runs}
    names = sorted(lifts | runs | {r.name for r in index()})
    out = {
        Extracted(place=p, name=n)
        for n in names
        for p in (segment_place(segment=seg, rules=rules.names) for seg in segments(name=n))
        if p is not None
    }
    return sorted(out, key=lambda e: (e.place, e.name))


def _name_words(*, name: str, rules: Rules) -> set[str]:
    """The words of a name, each also without any facility suffix it ends in."""
    out = set()
    for w in words(text=name):
        out.add(w)
        out.update(w[: len(w) - len(s)] for s in rules.names.suffixes_longest_first if w.endswith(s))
    return out


def contract_breaks(*, places: list[Extracted], rules: Rules) -> list[str]:
    """Extracted places that break the extraction contract.

    Every place holds a word that is or ends in a generic, and only words of its name, cut before a facility suffix.

    Returns:
        One line per broken place.
    """
    out = []
    for e in places:
        held = set(words(text=e.place))
        generic = any(w.endswith(rules.names.generics) for w in held)
        if not generic or not held <= _name_words(name=e.name, rules=rules):
            out.append(f"{e.place!r} from {e.name!r}")
    return out


def _labels() -> dict[tuple[str, str], bool]:
    """The recorded labels of the sampled places: whether each is a real place."""
    out: dict[tuple[str, str], bool] = {}
    if not NAMING_LABELS.exists():
        return out
    for x in json_arr(value=load_json(text=NAMING_LABELS.read_text(encoding="utf-8")), where=NAMING_LABELS.name):
        o = json_obj(value=x, where=NAMING_LABELS.name)
        key = (json_str(value=o["place"], where="label place"), json_str(value=o["name"], where="label name"))
        out[key] = json_str(value=o["label"], where="label") == "place"
    return out


def precision(*, places: list[Extracted]) -> PrecisionReport:
    """The share of real places in a random sample of the extracted places, by the labels recorded by inspection.

    The sample is drawn with the protocol seed and written beside the labels, which are recorded once by inspection.

    Returns:
        The precision report.
    """
    rng = np.random.default_rng(PROTOCOL_SEED)
    pick = sorted(rng.choice(len(places), size=min(NAMING_SAMPLE, len(places)), replace=False).tolist())
    sample = [places[i] for i in pick]
    NAMING_DIR.mkdir(parents=True, exist_ok=True)
    rows = [{"place": e.place, "name": e.name} for e in sample]
    (NAMING_DIR / "precision_sample.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    labels = _labels()
    known = [labels[e.place, e.name] for e in sample if (e.place, e.name) in labels]
    out: PrecisionReport = {"sample": len(sample), "labelled": len(known), "precision": None}
    if len(known) == len(sample):
        out["precision"] = float(np.mean(known))
    return out


@dataclass(frozen=True)
class Named:
    """The distances from one design's new objects to the places that name them, and the names that are no place."""

    distances: list[float]
    unnamed: list[str]


def named_proposals(*, s: Session, props: list[ProposalView], where: str) -> Named:
    """Accept every proposal and check each new object's name against the place nearest its anchor.

    Returns:
        The distance per new object and every new object whose name is no place.
    """
    ps = place_set(s=s, model=s.model)
    anchors = [sl[0, :2] for p in props for sl in p.slopes] + [lf.cable[-1, :2] for p in props for lf in p.lifts]
    distances: list[float] = []
    if anchors:
        d, _ = cKDTree(ps.xyz).query(sphere_xyz(lonlat=np.asarray(anchors, dtype=np.float64)))
        distances = [float(x) for x in np.atleast_1d(d).tolist()]
    before = set(s.model.slopes) | set(s.model.lifts)
    call(s=s, method="accept", args={"proposal_ids": [p.id for p in props]}, buf=None)
    texts = set(ps.texts)
    new = [(k, x.name) for k, x in s.model.slopes.items() if k not in before]
    new += [(k, x.name) for k, x in s.model.lifts.items() if k not in before]
    unnamed = [f"{where} {k}: {n!r}" for k, n in new if split_ordinal(text=_named(name=n)).base not in texts]
    return Named(distances=distances, unnamed=unnamed)


def _half_named(task: tuple[str, str]) -> Named:
    """The half rebuild of one validation area, its proposals accepted and named."""
    rules_text, area_id = task
    a = area(area_id)
    keep, hide, lasso = half_split(a=a)
    kept_file = kept_area_json(keep=keep, hide=hide, full=area_json(area_id=area_id))
    s = session_for(rules_text=rules_text, areas=[kept_file], win=window_for(_box(a=a)))
    _, props, _ = _extend_half(s=s, lasso=lasso, name=a.name)
    return named_proposals(s=s, props=props, where=a.name)


def _connect_session(*, rules_text: str, case: ConnectCase) -> Session:
    """Both resorts of a must-join pair loaded on one window."""
    rows = [
        max((r for r in index() if r.name == name and (r.n_lifts > 0 or r.km > 0)), key=lambda r: r.km)
        for name, _ in case.ends
    ]
    box = (
        min(r.bbox[0] for r in rows),
        min(r.bbox[1] for r in rows),
        max(r.bbox[2] for r in rows),
        max(r.bbox[3] for r in rows),
    )
    return session_for(rules_text=rules_text, areas=[area_json(area_id=r.id) for r in rows], win=window_for((box,)))


def _connect_named(*, rules_text: str, case: ConnectCase) -> tuple[Named, Session]:
    """One must-join pair connected, its proposals accepted and named; with the loaded design before the connect."""
    s = _connect_session(rules_text=rules_text, case=case)
    loaded = _connect_session(rules_text=rules_text, case=case)
    _, lasso = _tops_and_lasso(s=s, case=case)
    out = call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    props: list[ProposalView] = []
    if "state" in out:
        props = [
            _proposal(value=p)
            for p in json_arr(value=json_obj(value=out["state"], where="state")["proposals"], where="proposals")
        ]
    return named_proposals(s=s, props=props, where=" + ".join(lift for _, lift in case.ends)), loaded


def load_ms(*, s: Session, index_rows: list[Json]) -> float:
    """The load step of the rule for one design: every name read into places and the k-d tree, median of repeats, ms.

    Returns:
        The milliseconds.
    """
    times = []
    for _ in range(LOAD_REPEATS):
        t = time.perf_counter()
        places = [p for _, p in object_places(model=s.model, rules=s.rules.names)]
        place_index(places=[*places, *index_places(rows=index_rows, rules=s.rules.names)])
        times.append(1000.0 * (time.perf_counter() - t))
    return float(np.median(times))


def _distances(*, values: list[float]) -> DistanceReport:
    a = np.asarray(values, dtype=np.float64)
    return {
        "objects": len(values),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "p99": round(float(np.percentile(a, 99)), 1),
        "max": round(float(np.max(a)), 1),
    }


def naming_protocol(*, rows: tuple[IndexRow, ...], rules_text: str) -> NamingReport:
    """The place rule on the validation set: leave-one-out, precision, distances, load time, and the two gates.

    Args:
        rows: The validation areas.
        rules_text: The rules.json text.

    Returns:
        The naming report.
    """
    rules = load_rules(text=rules_text)
    places = extracted(rows=rows, rules=rules)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        halves = list(pool.map(_half_named, [(rules_text, r.id) for r in rows]))
    connects = [_connect_named(rules_text=rules_text, case=c) for c in CONNECT_CASES]
    named = [*halves, *(n for n, _ in connects)]
    designs = [(" + ".join(lift for _, lift in c.ends), s) for c, (_, s) in zip(CONNECT_CASES, connects, strict=True)]
    biggest = max(rows, key=lambda r: len(area(r.id).lifts) + len(area(r.id).runs))
    win = window_for(_box(a=area(biggest.id)))
    designs.append((biggest.name, session_for(rules_text=rules_text, areas=[area_json(area_id=biggest.id)], win=win)))
    name, largest = max(designs, key=lambda d: len(d[1].model.slopes) + len(d[1].model.lifts))
    return {
        "leave_one_out": leave_one_out(rows=rows, rules_text=rules_text),
        "precision": precision(places=places),
        "distance": _distances(values=[d for n in named for d in n.distances]),
        "load_ms": round(load_ms(s=largest, index_rows=index_json()), 1),
        "load_design": name,
        "load_objects": len(largest.model.slopes) + len(largest.model.lifts),
        "unnamed": [u for n in named for u in n.unnamed],
        "contract": contract_breaks(places=places, rules=rules),
    }


def _run(*, only: str | None, rows: tuple[IndexRow, ...], rules_text: str, rules: Rules, out: Report) -> list[str]:
    """Run the chosen protocols into the report and return the missed thresholds."""
    misses: list[str] = []
    if only in {None, "router"}:
        r = out["router"] = router_protocol(rows=rows, rules_text=rules_text)
        misses += [
            m
            for m, bad in (
                ("routed share", r["routed_share"] < ROUTED_MIN),
                ("median distance", r["median_distance_m"] > MEDIAN_DIST_MAX),
                ("cap compliance", r["within_cap_share"] < 1.0),
                ("automatic difficulty", r["auto_within_one_class"] < AUTO_WITHIN_ONE_MIN),
            )
            if bad
        ]
    if only in {None, "pylons"}:
        p = out["pylons"] = pylon_protocol(rows=rows, rules=rules)
        misses += ["strict lifts"] if p["strict_share"] < LIFT_STRICT_MIN else []
    if only in {None, "connectivity"}:
        c = out["connectivity"] = connectivity_protocol(rows=rows, rules_text=rules_text)
        misses += ["core share"] if c["mean"] < CORE_SHARE_MIN else []
        misses += ["Grimentz-Zinal core share"] if c["grimentz_zinal"] < GRIMENTZ_ZINAL_MIN else []
    if only in {None, "half"}:
        h = out["half_rebuild"] = half_rebuild(rows=rows, rules_text=rules_text)
        misses += ["extension useful on opportunity halves"] if h["useful_share"] < HALF_USEFUL_MIN else []
        misses += ["SCC gate"] if h["scc_gate"] < h["non_empty"] else []
        misses += ["generated elements inside the lasso"] if not h["inside"] else []
        misses += ["generated lifts within their extremes"] if not h["within_extremes"] else []
        misses += ["type mix within the learned shares"] if not h["quota"] else []
    if only in {None, "connect"}:
        k = out["connect"] = connect_protocol(rules_text=rules_text)
        misses += ["connecting resorts"] if k["success_share"] < 1.0 else []
    if only in {None, "capacity"}:
        q = out["capacity"] = capacity_protocol(rows=rows, rules_text=rules_text)
        misses += capacity_misses(report=q)
    if only in {None, "naming"}:
        n = out["naming"] = naming_protocol(rows=rows, rules_text=rules_text)
        misses += ["generated objects named after no place"] if n["unnamed"] else []
        misses += ["extraction contract"] if n["contract"] else []
    if only in {None, "learning"}:
        learning = out["learning"] = learning_check(rules_text=rules_text)
        misses += learning["misses"]
    return misses


def main() -> None:
    """Run the protocols, write the report and exit non-zero when a threshold is missed."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=PROTOCOLS, default=None)
    only = cast("str | None", ap.parse_args().only)
    assert_disjoint()
    rules_text = (ROOT / "rules.json").read_text()
    rules = load_rules(text=rules_text)
    rows = validation_set()
    out: Report = {"alpinfans_version": rules.meta.alpinfans_version, "resorts": [r.name for r in rows]}
    misses = _run(only=only, rows=rows, rules_text=rules_text, rules=rules, out=out)
    out["misses"] = misses
    OUTPUT.mkdir(exist_ok=True)
    name = "backtest.json" if only is None else f"backtest_{only}.json"
    (OUTPUT / name).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    report(line=json.dumps({k: v for k, v in out.items() if k != "resorts"}, indent=1, ensure_ascii=False)[:8000])
    if misses:
        sys.exit(f"regression thresholds missed: {misses}")


if __name__ == "__main__":
    main()
