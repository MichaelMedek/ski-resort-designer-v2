# Copyright (c) 2026 Michael Medek
"""Learn rules.json from the 60 learning resorts draped on EuroDEM (laptop only, deterministic, one pass).

Every value is a statistic of the alpinfans data and the EuroDEM plus theory, or a theory value: no step reads a learned
value, an earlier learning run or anything the planner computes, so a second run writes the same file. Each domain is
sampled with its full local context, so a relationship (nearest piste, station, run end) sees every neighbour; a
feature shared by domains counts once, its relationships taken in their union, in any domain order.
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
from typing import TYPE_CHECKING, Protocol, TypeVar, assert_never, cast

import numpy as np
import scipy
from calibrate import Calibration, derived, entry, r
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, Delaunay, cKDTree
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

from skicore.areas import AreaData, RealLift, RealRun, run_grade
from skicore.capacity import SECONDS_PER_HOUR, carriers, imported_seats, interval_capacity
from skicore.constants import (
    ALPINFANS_DIFFICULTY,
    COMMON_EXTREME_PCT,
    COMMON_PERCENTILES,
    IMPORT_STATUS,
    LEARN_CONNECTION_USE,
    LEARN_CONNECTOR_WORDS,
    M2_PER_KM2,
    RESAMPLE_SKETCH_POINTS,
    SERVE_RADIUS_PCT,
    STEEP_LONG_M,
    TYPICAL_PCT,
)
from skicore.geo import (
    F64,
    LocalFrame,
    ball_pairs,
    common_stretch_separation,
    compass_sector,
    frame_for,
    pair_distance,
    segments_cross_many,
)
from skicore.graph import adjacency
from skicore.jsonvalue import Json
from skicore.kinds import (
    CARRIER,
    COMPASS_ORDER,
    GENERATABLE,
    PROFILES,
    RUN_CLASS_ORDER,
    SHUTTLES,
    Carrier,
    Kind,
    LiftMeasure,
    LiftType,
    RunClass,
    SiteMeasure,
    StationRole,
    profile_key,
)
from skicore.lifts import bottom_first, profile_sag
from skicore.loading import Identity, identity, lift_stations, mapped_uphill
from skicore.patterns import Adjacency, Ints, is_summit, is_valley, nearest_post, purposes, reached_each
from skicore.polyline import (
    LineMeasure,
    cumulative_length,
    mean_deviation,
    measure,
    points_to_polyline,
    resample,
    resample_n,
    segment_lengths,
)
from skicore.rules import load_rules
from skicore.sites import PLACE_M, Sites, cell_grades, cell_sides, site_measures
from skicore.terrain import CELL_NS_M, DemWindow, elevation, gradient_at, to_cell
from skicore.terrain_file import cache_path
from skicore.tunnels import find_tunnels, through_tunnels

if TYPE_CHECKING:
    from numpy.typing import NDArray
elif not TYPE_CHECKING:
    pass  # the names serve only as annotations, so nothing is imported at run time
else:
    assert_never(TYPE_CHECKING)

LABEL = ALPINFANS_DIFFICULTY  # the one map, shared with the import
HUB_NEIGHBOURS = 8  # nearest end points searched for the nearest end of another object
# Every radius learning needs is the planner's place radius PLACE_M (theory), never a learned distance.
# Theory: learning orients a run or a lift by the sign of its raw end heights, a tie keeping the mapped order.
SIGN_TIE_M = 0.0
# The carrier-interval fit: a Nelder-Mead start (headway, boarding time per person, s), its tolerance and the rounding.
INTERVAL_START_S = (4.0, 0.7)
INTERVAL_TOL = 1e-8
INTERVAL_MAX_ITER = 100_000
HEADWAY_DECIMALS = 2
PER_PERSON_DECIMALS = 3
INTERVAL_OBJECTIVE = (
    "min sum |ln(3600 n / (a + b n)) - ln Q| over every learning-set lift of the type with a published capacity Q, "
    "n its persons per carrier as the planner reads them: a chairlift's published seats rounded to a chair size, of "
    "chairlifts that publish them; a type of one carrier size fits the one headway a at its n, b = 0"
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
    bottom_xy: F64
    top_xy: F64
    summit: bool  # the grid post nearest its top is the highest within one place
    valley: bool  # the grid post nearest its bottom is the lowest within one place


@dataclass(frozen=True, eq=False)
class RunPiece:
    """One classified real run piece, whatever its shape, oriented downhill."""

    key: Key
    start: F64
    end: F64
    label: RunClass
    xy: F64  # its mapped line, oriented downhill


@dataclass(frozen=True, eq=False)
class Endpoint:
    """One end of a real run or lift."""

    key: EndKey
    xy: F64
    z: float  # its bilinear terrain height, m
    is_lift: bool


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
    """The design patterns of one learning domain, per generatable lift."""

    lifts: dict[Identity, LiftContext]  # each generatable lift by its feature identity, with its context here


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
    patterns: DomainPatterns  # its generatable lifts' purposes, measured on its raw network


_Entity = TypeVar("_Entity", LearnRun, LearnLift)


def unique(*, items: Iterable[_Entity]) -> list[_Entity]:
    """Each feature once by its identity, as first sampled in learning-set order."""
    out: dict[Key, _Entity] = {}
    for x in items:
        if x.key not in out:
            out[x.key] = x
        elif not (x.key not in out):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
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
    z = elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1])
    return np.abs(z - nearest_post(window=window, lonlat=lonlat))


def learning_steps() -> Steps:
    """Resample and gradient steps: half and a quarter of the coarser DEM cell side (terrain resolution protocol).

    Returns:
        The two steps, m.
    """
    return Steps(step=CELL_NS_M / 2.0, h=CELL_NS_M / 4.0)


def name_words(*, name: str | None) -> str:
    """A run's name in lower case for the connector words; a name the source omits holds none."""
    if name is None:
        return ""
    elif isinstance(name, str):
        return name.lower()
    else:
        assert_never(name)


def run_exclusion(*, run: RealRun) -> str:
    """Why a real run is not a learning run by its attributes.

    Returns:
        The reason, empty when the run is kept.
    """
    words = name_words(name=run.name)
    if any(w in words for w in LEARN_CONNECTOR_WORDS):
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
    """One area's terrain, the frame its lines live in and the learning steps."""

    area_id: str
    window: DemWindow
    frame: LocalFrame
    steps: Steps


def _ends(*, key: Key, xy: F64, z: F64, is_lift: bool) -> list[Endpoint]:
    """The two ends of one oriented feature.

    Returns:
        The start (or bottom) and the end (or top).
    """
    return [Endpoint(key=(key, k), xy=xy[k, :], z=z.item(k), is_lift=is_lift) for k in (0, 1)]


def _sample_runs(*, a: AreaData, terrain: _Terrain) -> _RunPieces:
    """Orient, classify and measure every run of an area.

    A run is oriented by the sign of its raw end heights; its tunnels are found with the larger height noise of its
    own two ends as the noise term, a property of this run's ends on the grid and no learned tolerance.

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
        uphill = mapped_uphill(z_ends=z_ends, eps=SIGN_TIE_M)
        if uphill:
            order = slice(None, None, -1)
        elif not uphill:
            order = slice(None)
        else:
            assert_never(uphill)
        xy, z_ends = xy[order], z_ends[order]
        out.endpoints += _ends(key=key, xy=xy[[0, -1], :], z=z_ends, is_lift=False)
        # k counts every classified run piece, whatever its shape.
        classified = [run for run in (run,) if run.diff in LABEL]
        out.pieces += [
            RunPiece(key=key, start=xy[0, :], end=xy[-1, :], label=LABEL[run_grade(run=r)], xy=xy) for r in classified
        ]
        # A tunnel's stretch lies on its floor; the resampled line lies within half a step of the mapped one.
        m = through_tunnels(
            m=measure(window=window, frame=frame, xy=resample(xy=xy, step=steps.step), gradient_h=steps.h),
            frame=frame,
            tunnels=find_tunnels(
                lonlat=run.lonlat[order],
                window=window,
                eps=float(np.max(height_noise(window=window, lonlat=ends_ll))),
                step=steps.step,
            ),
            tol=steps.step / 2.0,
        )
        # The first reason that excludes the run: its attributes, then its shape.
        why = run_exclusion(run=run) or shape_exclusion(m=m)
        out.exclusions[key] = why
        if not why:
            label = LABEL[run_grade(run=run)]
            out.runs.append(LearnRun(key=key, area_id=terrain.area_id, label=label, m=m, mapped_xy=xy))
        elif why:
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: a run has an exclusion or none"
            raise ValueError(msg)
    return out


def _circulating(*, lift: RealLift, value: float) -> float:
    """A circulating lift's published count or measure as the data writes it; 0, unpublished, for an aerial tram.

    The planner never reads a tram's published data, so no learned table does either.
    """
    shuttles = lift.lift_type in SHUTTLES
    if shuttles:
        return 0.0
    elif not shuttles:
        return value
    else:
        assert_never(shuttles)


def _median_capacity(*, values: list[float], lift_type: LiftType) -> float | None:
    """The median published capacity of a circulating type; none for a shuttle, whose capacity is never read."""
    shuttles = lift_type in SHUTTLES
    if shuttles:
        return None
    elif not shuttles:
        return pct(values=values, q=50)
    else:
        assert_never(shuttles)


def _learn_lift(*, key: Key, lift: RealLift, terrain: _Terrain, xy: F64, z: F64) -> LearnLift:
    """One oriented real lift measured on the terrain."""
    window, frame, steps = terrain.window, terrain.frame, terrain.steps
    gx, gy = gradient_at(window=window, frame=frame, xy=xy, h=steps.h)
    slope = 100.0 * np.hypot(gx, gy)
    ground = line_ground(window=window, frame=frame, a=xy[0, :], b=xy[1, :], step=steps.step)
    ll = frame.lonlat_of(xy=xy)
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
        capacity=_circulating(lift=lift, value=lift.capacity),
        occupancy=_circulating(lift=lift, value=lift.occupancy),
        bottom_xy=xy[0, :],
        top_xy=xy[1, :],
        summit=is_summit(window=window, lonlat=ll[1, :]),
        valley=is_valley(window=window, lonlat=ll[0, :]),
    )


def _oriented_stations(*, lift: RealLift, window: DemWindow) -> tuple[Identity, F64, F64]:
    """A real lift's identity and its two stations with their heights, the bottom first by their raw heights' sign."""
    st = lift_stations(lift=lift)
    z = elevation(window=window, lon=st[:, 0], lat=st[:, 1])
    mapped_first = bottom_first(z=z, eps=SIGN_TIE_M)
    if not mapped_first:
        st, z = st[::-1], z[::-1]
    elif mapped_first:
        pass  # the other case leaves everything as it is
    else:
        assert_never(mapped_first)
    return identity(kind=Kind.LIFT, source_id=lift.source_id, line=np.vstack(lift.parts)), st, z


def sample_area(*, area_id: str, a: AreaData, steps: Steps) -> AreaSample:
    """Everything one domain holds: kept runs, lifts, classified run pieces, object end points and design patterns."""
    window = area_window(boxes=(a.bbox,))
    frame = area_frame(a=a)
    terrain = _Terrain(area_id=area_id, window=window, frame=frame, steps=steps)
    pieces = _sample_runs(a=a, terrain=terrain)
    endpoints = pieces.endpoints
    lifts: list[LearnLift] = []
    for lift in a.lifts:
        key, st, z = _oriented_stations(lift=lift, window=window)
        xy = frame.xy_of(lonlat=st)
        endpoints += _ends(key=key, xy=xy, z=z, is_lift=True)
        lifts.append(_learn_lift(key=key, lift=lift, terrain=terrain, xy=xy, z=z))
    ordered = sorted(pieces.pieces, key=lambda x: x.key)
    measured = sorted(lifts, key=lambda x: x.key)
    return AreaSample(
        area_id=area_id,
        runs=sorted(pieces.runs, key=lambda x: x.key),
        lifts=measured,
        pieces=ordered,
        endpoints=sorted(endpoints, key=lambda x: x.key),
        exclusions=pieces.exclusions,
        frame=frame,
        patterns=domain_patterns(pieces=ordered, lifts=measured),
    )


def _within(*, points: F64, of: F64) -> tuple[Ints, Ints]:
    """Every pair of a query point and a point lying within one place of it, as (query index, point index).

    Args:
        points: The points searched, (n, 2) m.
        of: The query points, (k, 2) m.
    """
    return ball_pairs(tree=cKDTree(points), points=of.reshape(-1, 2), r=PLACE_M)


@dataclass(frozen=True, eq=False)
class _RawNetwork:
    """A domain's raw ski network: the vertices of its oriented mapped runs, then every lift's bottom and top."""

    forward: Adjacency  # skiing on along a run, onto another run within one place, out of a top, into a bottom
    reverse: Adjacency  # the same edges, each reversed
    owner: Ints  # per run vertex, the index of its run piece
    out_top: tuple[Ints, Ints]  # (lift index, run vertex) of every run vertex within one place of a lift's top
    bottoms: Ints  # per lift, the node of its bottom
    tops: Ints  # per lift, the node of its top


def _station_xy(*, lifts: list[LearnLift]) -> tuple[F64, F64]:
    """Every lift's bottom and top, (n, 2) m each."""
    bottom_xy = np.asarray([x.bottom_xy for x in lifts], dtype=np.float64).reshape(-1, 2)
    return bottom_xy, np.asarray([x.top_xy for x in lifts], dtype=np.float64).reshape(-1, 2)


def _run_vertices(*, pieces: list[RunPiece]) -> tuple[F64, Ints, Ints, Ints]:
    """Every vertex of the runs in order, the run of each vertex, and each run's first and last vertex."""
    sizes = np.asarray([len(p.xy) for p in pieces], dtype=np.intp)
    first = np.cumsum(sizes) - sizes
    owner = np.repeat(np.arange(len(pieces), dtype=np.intp), sizes)
    return np.vstack([p.xy for p in pieces]), owner, first, first + sizes - 1


def _run_edges(*, run_xy: F64, owner: Ints, first: Ints, last: Ints) -> tuple[Ints, Ints]:
    """The skiing edges between run vertices: along each run, from its end onto another run, onto another run's start.

    Args:
        run_xy: Every run vertex, (n, 2) m.
        owner: The run of each vertex.
        first: Each run's first vertex.
        last: Each run's last vertex.
    """
    along = np.flatnonzero(owner[:-1] == owner[1:])
    q_end, at_end = _within(points=run_xy, of=run_xy[last])
    q_start, at_start = _within(points=run_xy, of=run_xy[first])
    arrive = owner[at_end] != q_end
    leave = owner[at_start] != q_start
    u = np.concatenate((along, last[q_end][arrive], at_start[leave]))
    return u, np.concatenate((along + 1, at_end[arrive], first[q_start][leave]))


def _station_edges(
    *, run_xy: F64, lifts: list[LearnLift], out_top: tuple[Ints, Ints], bottoms: Ints
) -> tuple[Ints, Ints]:
    """The edges at the stations: out of a top onto runs and other lifts' bottoms, into a bottom from a run vertex.

    Args:
        run_xy: Every run vertex, (n, 2) m.
        lifts: The domain's lifts.
        out_top: (lift, run vertex) of every run vertex within one place of a lift's top.
        bottoms: Each lift's bottom node; its top node follows the bottoms of all lifts.
    """
    tops = bottoms + len(lifts)
    bottom_xy, top_xy = _station_xy(lifts=lifts)
    q_bottom, at_bottom = _within(points=run_xy, of=bottom_xy)
    q_walk, at_walk = _within(points=bottom_xy, of=top_xy)
    walk = at_walk != q_walk
    u = np.concatenate((tops[out_top[0]], at_bottom, tops[q_walk][walk]))
    return u, np.concatenate((out_top[1], bottoms[q_bottom], bottoms[at_walk][walk]))


def raw_network(*, pieces: list[RunPiece], lifts: list[LearnLift]) -> _RawNetwork:
    """The raw network of a domain's mapped lines, joined only where two of them stand on one place.

    A skier skis each run vertex to vertex downhill; leaves a run's end onto every vertex of another run within one
    place, and a vertex onto another run starting within one place; leaves a lift's top onto every run vertex within one
    place, or onto another lift's bottom within one place; and ends at a lift's bottom from every run vertex within one
    place. Lifts are not ridden: every purpose is measured on skis.

    Args:
        pieces: The domain's classified run pieces, oriented downhill.
        lifts: The domain's lifts.
    """
    run_xy, owner, first, last = _run_vertices(pieces=pieces)
    out_top = _within(points=run_xy, of=_station_xy(lifts=lifts)[1])
    bottoms = len(run_xy) + np.arange(len(lifts), dtype=np.intp)
    run_u, run_v = _run_edges(run_xy=run_xy, owner=owner, first=first, last=last)
    lift_u, lift_v = _station_edges(run_xy=run_xy, lifts=lifts, out_top=out_top, bottoms=bottoms)
    u, v = np.concatenate((run_u, lift_u)), np.concatenate((run_v, lift_v))
    n = len(run_xy) + 2 * len(lifts)
    return _RawNetwork(
        forward=adjacency(n=n, u=u, v=v),
        reverse=adjacency(n=n, u=v, v=u),
        owner=owner,
        out_top=out_top,
        bottoms=bottoms,
        tops=bottoms + len(lifts),
    )


def domain_patterns(*, pieces: list[RunPiece], lifts: list[LearnLift]) -> DomainPatterns:
    """The design patterns of one domain's generatable lifts, measured on its raw network alone.

    A top serves the runs with a vertex within one place of it; such a run leads back when the lift's own bottom is
    reached on skis from that vertex; a top connects when it reaches on skis the bottom of another lift standing on
    another place than its own bottom.

    Args:
        pieces: The domain's classified run pieces, oriented downhill, sorted by identity.
        lifts: The domain's lifts, sorted by identity.
    """
    gen = np.asarray([k for k, x in enumerate(lifts) if x.lift_type in GENERATABLE], dtype=np.intp)
    held = bool(pieces) and bool(gen.size)
    if not held:
        return DomainPatterns(lifts={})
    elif held:
        net = raw_network(pieces=pieces, lifts=lifts)
        skied = reached_each(adj=net.forward, sources=net.tops[gen])
        back = reached_each(adj=net.reverse, sources=net.bottoms[gen])
        bottom_xy, _ = _station_xy(lifts=lifts)
        out: dict[Identity, LiftContext] = {}
        for row, k in enumerate(gen.tolist()):
            served = net.out_top[1][net.out_top[0] == k]
            d = bottom_xy - bottom_xy[k, :]
            elsewhere = np.hypot(d[:, 0], d[:, 1]) > PLACE_M
            x = lifts[k]
            out[x.key] = LiftContext(
                back=frozenset(pieces[p].label for p in net.owner[served[back[row, served]]].tolist()),
                classes=frozenset(pieces[p].label for p in net.owner[served].tolist()),
                connect=bool(skied[row, net.bottoms[elsewhere]].any()),
                summit=x.summit,
                valley=x.valley,
            )
        return DomainPatterns(lifts=out)
    else:
        assert_never(held)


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


def run_rules(*, runs: list[LearnRun]) -> dict[str, Json]:
    """The learned run table per class, every entry a statistic of the class's real runs alone."""
    out: dict[str, Json] = {}
    for cls in RUN_CLASS_ORDER:
        ms = [x.m for x in runs if x.label == cls]
        cross = concat(arrays=[m.cross for m in ms])
        out[cls.value] = {
            "target": pct(values=concat(arrays=[m.grade for m in ms]), q=50),
            "cap100": pct(values=[m.steep100 for m in ms], q=75),
            "cap300": pct(values=[m.steep300 for m in ms], q=75),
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
    a and b are fitted as logarithms, so both stay positive; a type of one carrier size fits the one headway at it.

    Args:
        lifts: Every learning-set lift.
        lift_type: The interval carrier type.

    Returns:
        The interval table with its sample count and objective.
    """
    seated = lift_type == LiftType.CHAIRLIFT
    fit = [x for x in lifts if x.lift_type == lift_type and x.capacity > 0 and (x.occupancy > 0 or not seated)]
    n = np.asarray([_persons(lift=x) for x in fit], dtype=np.float64)
    log_q = np.log(np.asarray([x.capacity for x in fit], dtype=np.float64))

    def loss(*, a: float, b: float) -> float:
        pred = interval_capacity(n=n, headway_s=a, per_person_s=b)
        return float(np.sum(np.abs(np.log(pred) - log_q)))

    if seated:
        a, b = _two_part_interval(loss=loss, lift_type=lift_type)
    elif not seated:
        # One carrier size: the least absolute log deviation is at the median log capacity, so a = 3600 n / Q~.
        a, b = SECONDS_PER_HOUR * n.item(0) / float(np.exp(np.median(log_q))), 0.0
    else:
        assert_never(seated)
    report(line=f"{lift_type} interval a = {a:.4f} s, b = {b:.5f} s on {len(fit)} lifts, sum |ln| {loss(a=a, b=b):.4f}")
    return {
        "headway_s": round(float(a), HEADWAY_DECIMALS),
        "per_person_s": round(float(b), PER_PERSON_DECIMALS),
        "n": len(fit),
        "objective": INTERVAL_OBJECTIVE,
    }


def _persons(*, lift: LearnLift) -> float:
    """A learning lift's persons per carrier as the planner reads them, through the planner's own import and carriers.

    Args:
        lift: The learning lift.
    """
    seats = imported_seats(lift_type=lift.lift_type, occupancy=lift.occupancy, where=f"{lift.lift_type} occupancy")
    return carriers(lift_type=lift.lift_type, seats=seats)


class IntervalLoss(Protocol):
    """The summed |ln| error of a carrier interval's headway a and boarding time per person b."""

    def __call__(self, *, a: float, b: float) -> float:
        """The error of a and b."""
        ...


def _two_part_interval(*, loss: IntervalLoss, lift_type: LiftType) -> tuple[float, float]:
    """The headway a and boarding time per person b of a type of several carrier sizes, fitted as logarithms.

    Args:
        loss: The summed |ln| error of a and b, given by keyword.
        lift_type: The type, for the error.

    Raises:
        RuntimeError: The optimiser did not converge.
    """

    def logs(p: F64) -> float:
        return loss(a=float(np.exp(p.item(0))), b=float(np.exp(p.item(1))))

    res = minimize(
        logs,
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
        return float(a), float(b)
    else:
        assert_never(converged)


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
            "capacity": _median_capacity(values=cap, lift_type=t),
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


def hull_lattice(*, smp: AreaSample, step: float) -> F64:
    """The points of a square lattice of the given step inside the convex hull of a domain's lifts and runs.

    Args:
        smp: A learning domain with runs.
        step: The lattice step, m.

    Returns:
        The lattice points' (x, y), m.
    """
    pts = np.vstack(
        [np.asarray([x.bottom_xy, x.top_xy], dtype=np.float64).reshape(-1, 2) for x in smp.lifts]
        + [x.m.xy for x in smp.runs]
    )
    hull = Delaunay(pts[ConvexHull(pts).vertices])
    lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
    xs = np.arange(lo.item(0), hi.item(0) + step, step)
    ys = np.arange(lo.item(1), hi.item(1) + step, step)
    gx, gy = np.meshgrid(xs, ys)
    lattice = np.column_stack((gx.ravel(), gy.ravel()))
    return lattice[hull.find_simplex(lattice) >= 0]


def serving(*, samples: list[AreaSample]) -> tuple[float, float, float]:
    """The serving radius and two medians over the domains with runs and generatable lifts, from their lines alone.

    A domain's area is the convex hull of its lifts and runs, sampled on the learning lattice of half the coarser post
    spacing; the radius is the median distance from a lattice point to the nearest run of its domain.

    Args:
        samples: The learning domains.

    Returns:
        The radius, m, the median over the domains of their mapped run length per length of generatable lift, m per
        m, and the median over them of the number of those lifts per area of their hull, per km2.
    """
    step = learning_steps().step
    candidates = [(smp, [x for x in smp.lifts if x.lift_type in GENERATABLE]) for smp in samples]
    served = [(smp, lifts) for smp, lifts in candidates if smp.runs and lifts]
    d: list[F64] = []
    run_m: list[float] = []
    density: list[float] = []
    for smp, lifts in served:
        cells = hull_lattice(smp=smp, step=step)
        d.append(nearest(points=cells, targets=np.vstack([x.m.xy for x in smp.runs])))
        mapped = sum(float(np.sum(segment_lengths(xy=x.mapped_xy))) for x in smp.runs)
        run_m.append(mapped / sum(x.length for x in lifts))
        density.append(len(lifts) / (len(cells) * step**2 / M2_PER_KM2))
    return (
        pct(values=np.concatenate(d), q=SERVE_RADIUS_PCT),
        pct(values=run_m, q=50),
        pct(values=density, q=50),
    )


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


def pattern_rules(*, samples: list[AreaSample]) -> tuple[Json, float]:
    """The design patterns of real lifts and networks, each generatable lift once with all its domains' contexts.

    Profile shares, add-one smoothed (Laplace) so none is impossible, relative to the commonest; the median run classes
    a top serves. Every context is measured on its domain's raw network.

    Args:
        samples: The learning domains.

    Returns:
        The profile weights and the top's median class count.
    """
    contexts = combined_lifts(per=[smp.patterns for smp in samples])
    counts = Counter(
        profile_key(purposes=purposes(back=c.back, connect=c.connect, summit=c.summit, valley=c.valley))
        for c in contexts
    )
    smoothed = {k: counts[k] + 1 for k in PROFILES}
    top = max(smoothed.values())
    weights: dict[str, Json] = {k: r(x=v / top) for k, v in smoothed.items()}
    classes = float(np.median(np.asarray([len(c.classes) for c in contexts], dtype=np.float64)))
    return weights, r(x=classes)


def commonness_rules(*, lifts: list[LearnLift]) -> dict[str, Json]:
    """The learned distributions that rank generated lifts and choose their type.

    Every line measure per generatable type and each type's real lines as the points of its joint density; the serving
    statistics and the design patterns of the commonness table are learned from the domains beside them.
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
    return {"lifts": tables, "joint": joint}


def domain_rules(*, samples: list[AreaSample]) -> dict[str, Json]:
    """The commonness entries learned from whole domains: the serving statistics and the design patterns."""
    radius, run_m, density = serving(samples=samples)
    purpose, top_classes = pattern_rules(samples=samples)
    return {
        "serve_radius_m": radius,
        "run_per_lift_m": run_m,
        "lifts_per_km2": density,
        "purpose": purpose,
        "top_classes": top_classes,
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


def _transfer_heights(*, smp: AreaSample) -> list[Record]:
    """Per pair of stations of two different lifts standing on one place, their height difference.

    Returns:
        The height differences, keyed by the station pair.
    """
    st = [e for e in smp.endpoints if e.is_lift]
    pts = np.asarray([e.xy for e in st], dtype=np.float64).reshape(-1, 2)
    pairs = cKDTree(pts).query_pairs(r=PLACE_M, output_type="ndarray")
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
                out.append((key, float(np.sum(segment_lengths(xy=xy)))))
            elif not (run.use == LEARN_CONNECTION_USE and run.status in IMPORT_STATUS and key not in held_out):
                pass  # the other case leaves everything as it is
            else:
                msg = "unreachable: the condition holds or not"
                raise ValueError(msg)
    return out


def hub_rules(*, samples: list[AreaSample], connections: list[Record], level_eps_m: float) -> dict[str, Json]:
    """The network's scales learned from the object end points and the mapped connection ways, each on its own.

    Merge p75 gap to another object's end; link p95 station to run end; walk p99 connection way; level p95 end height
    noise (nearby ends differ by relief); transfer p95 height step of two lifts' stations standing on one place.
    """
    gaps = least(records=[g for smp in samples for g in _end_gaps(smp=smp)])
    station = least(records=[s for smp in samples for s in _station_gaps(smp=smp)])
    transfer = least(records=[t for smp in samples for t in _transfer_heights(smp=smp)])
    return {
        "merge_m": pct(values=gaps, q=75),
        "link_m": pct(values=station, q=95),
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
    """Each generatable real lift's two stations, oriented by their raw heights, by lift identity and role.

    Returns:
        The (lon, lat) and height of every station.
    """
    out: dict[tuple[Identity, StationRole], tuple[F64, float]] = {}
    for lift in (x for x in a.lifts if x.lift_type in GENERATABLE):
        key, st, z = _oriented_stations(lift=lift, window=window)
        out[key, StationRole.BOTTOM] = (st[0, :], z.item(0))
        out[key, StationRole.TOP] = (st[1, :], z.item(1))
    return out


def site_rules(*, rows: tuple[IndexRow, ...]) -> dict[str, Json]:
    """The ground real stations stand on: the rock grade beyond every real run, and each learned site measure per role.

    Every generatable real lift's stations count once, however many learning domains hold the lift; a site is every
    DEM cell within one place of its station. No table of the rock share is learned: it would read the rock grade.

    Args:
        rows: The learning domains.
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
                measured[role].append(site_measures(window=window, lonlat=ll, z=z, radius=PLACE_M, rock_grade=rock))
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


def station_distances(*, samples: list[AreaSample]) -> tuple[list[float], list[float]]:
    """Distances from each real serious lift top to the nearest distinct other top and to the other lifts' stations.

    Stations standing on one place count as one hub.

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
        d[d <= PLACE_M] = np.inf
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


def run_gaps(*, samples: list[AreaSample]) -> F64:
    """Mean distance between pairs of distinct real runs that start on one place with a lift top.

    Args:
        samples: The sampled learning domains.

    Returns:
        One mean distance per pair.
    """
    gaps: dict[tuple[Key, Key], float] = {}
    for smp in (x for x in samples if x.runs):
        tree = cKDTree(np.asarray([x.m.xy[0, :] for x in smp.runs], dtype=np.float64))  # indexed like smp.runs
        for lift in smp.lifts:
            near = sorted(tree.query_ball_point(lift.top_xy, r=PLACE_M))
            for n, i in enumerate(near):
                for j in near[n + 1 :]:
                    a, b = smp.runs[i], smp.runs[j]
                    if a.key != b.key and (a.key, b.key) not in gaps:  # a pair's gap is the same in every domain
                        gaps[a.key, b.key] = mean_deviation(line_xy=a.m.xy, ref_xy=b.m.xy)
                    elif not (a.key != b.key and (a.key, b.key) not in gaps):
                        pass  # the other case leaves everything as it is
                    else:
                        msg = "unreachable: the condition holds or not"
                        raise ValueError(msg)
    return np.asarray(list(gaps.values()), dtype=np.float64)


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


def run_calibration(*, runs: list[LearnRun]) -> Calibration:
    """The calibration values learned from the real runs' shapes alone, at the routing step of theory.

    Returns:
        The run-derived entries; none depends on another learned entry.
    """
    out: Calibration = {}
    steps = learning_steps()
    out["learn_resample_m"] = derived(value=steps.step, objective="half the coarser DEM cell side (resolution)")
    out["sketch_max_m"] = entry(
        value=float(np.max(sketch_lengths(runs=runs))),
        objective="the longest real run's sketch, whose corridor bound is the route budget",
    )
    grades = concat(arrays=[x.m.grade for x in runs])
    out["grade_flat"] = entry(value=percentile(values=grades, q=5), objective="p5 along-grade of real runs")
    out.update(corridor_calibration(runs=runs))
    out["max_turn_deg"] = entry(
        value=turn_limit(runs=runs, step=steps.step),
        objective="p99 turn between consecutive routing-step segments of real runs",
    )
    return out


def lift_calibration(*, samples: list[AreaSample]) -> Calibration:
    """The calibration values learned from the real lifts' layout; none depends on another learned value.

    Returns:
        The lift-derived entries.
    """
    out: Calibration = {}
    near_top, to_net = station_distances(samples=samples)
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
        value=percentile(values=run_gaps(samples=samples), q=5),
        objective="p5 mean gap between distinct real runs from one lift top",
    )
    return out


def calibration(*, runs: list[LearnRun], samples: list[AreaSample]) -> Calibration:
    """Every calibration value: statistics of the real runs and lifts, and the escalation factor of theory.

    The router weights, the routing step, the escalation count and the route budget are derived from these at load.

    Args:
        runs: The kept real runs.
        samples: The learning domains.
    """
    return {
        **run_calibration(runs=runs),
        **lift_calibration(samples=samples),
        "escalation_factor": derived(value=2.0, objective="doubling of exponential search (Bentley and Yao 1976)"),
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

    It depends on no orientation, and no other learning step reads it.

    Returns:
        The tolerance, m.
    """
    return pct(values=least(records=[r for row in rows for r in _end_noise(a=area(area_id=row.id))]), q=95)


def _sample_all(*, rows: tuple[IndexRow, ...]) -> list[AreaSample]:
    """Sample every learning domain in order, each with its complete local context."""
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
            elif not (k not in why):
                pass  # the other case leaves everything as it is
            else:
                msg = "unreachable: the condition holds or not"
                raise ValueError(msg)
    return Counter(v for v in why.values() if v)


@dataclass(frozen=True)
class Learned:
    """Every value of one learning pass: the tables and the calibration."""

    rules: dict[str, Json]  # every table but the calibration
    calibration: Calibration


def learn_tables() -> Learned:
    """Learn every value of the learning set in one pass, each from the data and theory alone."""
    assert_disjoint()
    rows = learning_set()
    samples = _sample_all(rows=rows)
    runs = unique(items=[x for s in samples for x in s.runs])
    lifts = unique(items=[x for s in samples for x in s.lifts])
    bounds = class_bounds(runs=runs)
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
        "runs": run_rules(runs=runs),
        "classify300": list(bounds),
        "aspect_weight": aspect_weights(runs=runs),
        "lifts": lift_rules(lifts=lifts),
        "hubs": hub_rules(samples=samples, connections=connection_lengths(), level_eps_m=level_noise(rows=rows)),
        "commonness": {**commonness_rules(lifts=lifts), **domain_rules(samples=samples)},
        "sites": site_rules(rows=rows),
    }
    return Learned(rules=rules, calibration=calibration(runs=runs, samples=samples))


def build_rules(*, learned: Learned) -> dict[str, Json]:
    """Every table of rules.json from one learning pass, the whole file validated; derived values are not stored.

    Args:
        learned: The values of the learning pass.
    """
    rules: dict[str, Json] = {**learned.rules, "calibration": dict(sorted(learned.calibration.items()))}
    load_rules(text=rules_text(rules=rules))
    return rules


def rules_text(*, rules: dict[str, Json]) -> str:
    """The rules.json text exactly as it is published.

    Returns:
        The indented JSON with a final newline.
    """
    return json.dumps(rules, indent=4, ensure_ascii=False, sort_keys=False) + "\n"


def main() -> None:
    """Learn every value from the learning set in one pass and write rules.json."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    out = ROOT / "rules.json"
    out.write_text(rules_text(rules=build_rules(learned=learn_tables())))
    report(line=f"wrote {out} at {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
elif __name__ != "__main__":
    pass  # the other case leaves everything as it is
else:
    msg = "unreachable: the condition holds or not"
    raise ValueError(msg)
