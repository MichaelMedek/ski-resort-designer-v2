# Copyright (c) 2026 Michael Medek
"""Import real areas into the model: de-duplicated features, runs in their skiing direction, ends joined into nodes.

Real geometry is kept as mapped, resampled at the routing step; a run keeps its mapped direction unless its ends say
clearly otherwise, and mapped ends closer than the learned merge distance become one node.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from skicore.areas import AreaData, RealLift, RealRun, base_id, importable, line_pieces, run_class
from skicore.capacity import imported_persons, published_capacity
from skicore.constants import LIFT_SECTION_SHARE, METRES_PER_DEG, MID_STATION_LIFTS, STITCH_TOL_M
from skicore.errors import ContractError
from skicore.geo import (
    F64,
    LocalFrame,
    ball_pairs,
    frame_for,
    pair_distance,
    reach_intervals,
    row_blocks,
)
from skicore.junctions import frame_pad, terrain_height
from skicore.kinds import Kind, LiftOrigin, LiftType, RunClass, Stage
from skicore.landing import (
    insert_node,
    line_through,
    nearest_slope,
    node_replaced,
    push_at_rest,
    shared_crossings,
)
from skicore.lifts import LiftLine, bottom_first, keeps_layout, long_enough
from skicore.model import Builder, Deleted, Lift, Model, Node, Slope, Source, frozen_map, has_flat_segment, successor
from skicore.polyline import cumulative_length, distinct_points, hausdorff, points_at, resample
from skicore.progress import Progress
from skicore.rules import Rules
from skicore.terrain import DemWindow

Identity = tuple[str, str, bytes]
HULL_MIN_POINTS = 3  # up to three points, every point is a candidate end of the farthest pair


@dataclass(frozen=True, eq=False)
class Piece:
    """One real object to import: a run line in its skiing direction, or a lift's two stations bottom first."""

    kind: Literal[Kind.SLOPE, Kind.LIFT]  # a real object is a run or a lift
    source_id: str
    name: str | None
    lonlat: F64  # a run's line, resampled, its ends as mapped or carried on to a station; a lift's two stations
    mapped: F64  # the line its source keeps: a run's mapped vertices in its skiing direction; a lift's two stations
    lift_type: LiftType | None
    difficulty: RunClass | None  # a run's published class; None for a lift and an unclassified continuation
    capacity: float | None  # a circulating lift's published capacity; None when unpublished, for a tram or a run
    persons: int | None  # a chair's published seats as a chair size or a hanger's by its mapped type; else None


def identity(*, kind: Kind, source_id: str, line: F64) -> Identity:
    """The alpinfans ids are not unique: the same feature has the same kind, base id and geometry."""
    return (kind.value, base_id(source_id=source_id), np.ascontiguousarray(line).tobytes())


def run_identity(*, run: RealRun) -> Identity:
    """The identity of a run feature."""
    return identity(kind=Kind.SLOPE, source_id=run.source_id, line=run.lonlat)


def lift_identity(*, lift: RealLift) -> Identity:
    """The identity of a lift feature, over all its mapped parts."""
    return identity(kind=Kind.LIFT, source_id=lift.source_id, line=np.vstack(lift.parts))


def unique_features(*, areas: list[AreaData], merge_m: float) -> tuple[list[RealRun], list[RealLift]]:
    """The importable runs and lifts of the areas, each feature once by its identity, merge_m the merge distance."""
    runs: dict[Identity, RealRun] = {}
    lifts: dict[Identity, RealLift] = {}
    for a in (importable(area=x, merge_m=merge_m) for x in areas):
        for r in a.runs:
            runs.setdefault(run_identity(run=r), r)
        for lift in a.lifts:
            lifts.setdefault(lift_identity(lift=lift), lift)
    return list(runs.values()), list(lifts.values())


def _extreme_points(*, xy: F64) -> NDArray[np.intp]:
    """The points that hold every farthest pair: the hull vertices, joggled so a straight line has a hull too."""
    n = xy.shape[0]
    if n <= HULL_MIN_POINTS:
        return np.arange(n, dtype=np.intp)
    elif n > HULL_MIN_POINTS:
        return np.asarray(ConvexHull(xy, qhull_options="QJ").vertices, dtype=np.intp)
    else:
        msg = "unreachable: a point count is a whole number"
        raise ValueError(msg)


def _farthest_pair(*, lonlat: F64) -> tuple[F64, float]:
    """The farthest pair of points, the first in index order on a tie, and its distance.

    The point farthest from any point is a hull vertex, so each point's farthest distance is searched among them only.
    """
    xy = frame_for(lonlat=lonlat).xy_of(lonlat=lonlat)
    hull = xy[_extreme_points(xy=xy)]
    far = np.empty(len(xy))
    for blk in row_blocks(rows=len(xy), values_per_row=len(hull)):  # the point-by-vertex distances in bounded blocks
        far[blk] = np.amax(np.hypot(xy[blk, None, 0] - hull[None, :, 0], xy[blk, None, 1] - hull[None, :, 1]), axis=1)
    best = float(np.amax(far))
    i = int(np.flatnonzero(far == best)[0])
    j = int(np.flatnonzero(np.hypot(xy[i, 0] - xy[:, 0], xy[i, 1] - xy[:, 1]) == best)[0])
    return np.vstack([lonlat[i], lonlat[j]]), best


def lift_stations(*, lift: RealLift) -> F64:
    """The two stations of a mapped lift: the farthest pair among its parts' end points.

    A line mapped as a closed loop has coinciding ends; its stations are then the farthest pair of its vertices.
    """
    pair, span = _farthest_pair(lonlat=np.vstack([np.vstack([p[0], p[-1]]) for p in lift.parts]))
    if span > 0:
        return pair
    elif not span > 0:
        return _loop_stations(lift=lift)
    else:
        msg = "unreachable: the ends of a lift are apart or not"
        raise ValueError(msg)


def _loop_stations(*, lift: RealLift) -> F64:
    """The stations of a lift whose ends coincide: the farthest pair of its vertices."""
    pair, span = _farthest_pair(lonlat=np.vstack(lift.parts))
    if span > 0:
        return pair
    elif not span > 0:
        msg = f"lift {lift.source_id} has a single point as its line"
        raise ContractError(msg)
    else:
        msg = "unreachable: the vertices of a lift are apart or not"
        raise ValueError(msg)


def with_inner_stations(
    *, areas: list[AreaData], loaded: list[AreaData], window: DemWindow, rules: Rules
) -> list[AreaData]:
    """The areas with every chairlift or gondola whose mapped line runs through a mid station as the lifts it holds.

    Owner rule (data contracts): only a chairlift or gondola line gets a mid station, at an inner vertex a real run of
    its resort ends or starts at within the merge distance: a valley or summit station, where that vertex lies beyond
    the height noise below or above both ends, and an angle station, where its straight rope turns there farther than
    the merge distance off the line between its ends; each section holds the section share of the line's length, a
    valley or summit section also that share of the other's rise, each judged again, each with its own source id#k.

    Args:
        areas: The validated areas.
        loaded: The areas loaded before, whose runs judge every lift they list too.
        window: The terrain window they lie in.
        rules: The height noise and the merge distance.
    """
    # The loaded areas as validated, without the routes admitted since, so a load judges as a reload of them does.
    held = [(replace(a, joining_runs=(), joining_lifts=()), a.mapped) for a in loaded] + [(a, a.lifts) for a in areas]
    wanted = {lift_identity(lift=x) for a in areas for x in a.lifts}  # a lift only loaded areas list stays as split
    split = {
        lift_identity(lift=x): _split_lift(lift=x, evidence=e, on=(window, rules))
        for lifts, e in _evidence_groups(held=held, window=window, rules=rules)
        for x in lifts
        if lift_identity(lift=x) in wanted
    }
    return [replace(a, lifts=tuple(x for lift in a.lifts for x in split[lift_identity(lift=lift)])) for a in areas]


@dataclass(frozen=True, eq=False)
class _RunLines:
    """Runs as pieces no longer than the merge distance in one frame, with a tree of the pieces' middles."""

    frame: LocalFrame
    a: F64
    b: F64
    tree: cKDTree


@dataclass(frozen=True, eq=False)
class _Evidence:
    """The runs a lift is judged by, those of every loaded area that holds it: where they start, end and run.

    A run whose ends lie level within the height noise has no skiing direction of its own here, so both its ends count
    as a start and as an end.
    """

    starts: F64
    ends: F64
    lines: _RunLines


def _evidence_groups(
    *, held: list[tuple[AreaData, tuple[RealLift, ...]]], window: DemWindow, rules: Rules
) -> list[tuple[list[RealLift], _Evidence]]:
    """Every lift once, grouped by the areas that hold it, with the runs of exactly those areas.

    One lift has one evidence set and so one answer, whichever areas hold it and in whatever order they load.

    Args:
        held: Each area with the lifts of it to judge.
        window: The terrain the runs lie on.
        rules: The height noise and the merge distance.
    """
    holders: dict[Identity, list[int]] = {}
    lift_of: dict[Identity, RealLift] = {}
    for k, (_, lifts) in enumerate(held):
        for x in lifts:
            holders.setdefault(lift_identity(lift=x), []).append(k)
            lift_of.setdefault(lift_identity(lift=x), x)
    groups: dict[tuple[int, ...], list[RealLift]] = {}
    for key, ks in holders.items():
        groups.setdefault(tuple(sorted(set(ks))), []).append(lift_of[key])
    runs = [importable(area=a, merge_m=rules.hubs.merge_m).runs for a, _ in held]
    return [
        (lifts, _evidence(runs=_once(runs=[r for k in ks for r in runs[k]]), lifts=lifts, on=(window, rules)))
        for ks, lifts in groups.items()
    ]


def _once(*, runs: list[RealRun]) -> tuple[RealRun, ...]:
    """The runs, each feature once by its identity."""
    out: dict[Identity, RealRun] = {}
    for r in runs:
        out.setdefault(run_identity(run=r), r)
    return tuple(out.values())


def _evidence(*, runs: tuple[RealRun, ...], lifts: list[RealLift], on: tuple[DemWindow, Rules]) -> _Evidence:
    """The tips and lines of the runs, the tips in their skiing direction by the shared orientation rule."""
    window, rules = on
    eps, merge_m = rules.hubs.level_eps_m, rules.hubs.merge_m
    tips = np.asarray([r.lonlat[[0, -1]] for r in runs], dtype=np.float64).reshape(-1, 2, 2)
    z = terrain_height(window=window, lonlat=tips.reshape(-1, 2), what="a run end").reshape(-1, 2)
    uphill = np.asarray([mapped_uphill(z_ends=k, eps=eps) for k in z], dtype=np.bool_)
    downhill = np.asarray([mapped_uphill(z_ends=k[::-1], eps=eps) for k in z], dtype=np.bool_)
    level = ~uphill & ~downhill
    starts = np.vstack((tips[~uphill, 0], tips[uphill, 1], tips[level, 1]))
    ends = np.vstack((tips[~uphill, 1], tips[uphill, 0], tips[level, 0]))
    frame = frame_for(
        lonlat=np.vstack([np.zeros((0, 2)), *(r.lonlat for r in runs), *(p for x in lifts for p in x.parts)])
    )
    a, b, _ = line_pieces(xy=[frame.xy_of(lonlat=distinct_points(lonlat=r.lonlat)) for r in runs], step=merge_m)
    return _Evidence(starts=starts, ends=ends, lines=_RunLines(frame=frame, a=a, b=b, tree=cKDTree(0.5 * (a + b))))


@dataclass(frozen=True, eq=False)
class _Line:
    """A lift's mapped line from its first station to its second, over its vertices in their order along the axis."""

    stations: F64  # (2, 2) lon/lat, the mapped stations
    vertices: F64  # the mapped vertices, lon/lat, as the source holds them
    frame: LocalFrame
    xy: F64  # the line in the frame
    arc: F64  # the length along it at each of its points, m


@dataclass(frozen=True, eq=False)
class _Inner:
    """A lift line's inner station.

    Its place, its point on the line, its share of the length from the first station and the rises of both sections.
    """

    vertex: F64
    at: int
    share: float
    rises: tuple[float, float]
    bend: bool  # an angle station, where the line turns; else a valley or summit one


def _line_of(*, lift: RealLift) -> _Line:
    """The lift's line between its mapped stations, in a frame of its own."""
    st = lift_stations(lift=lift)
    vertices = np.vstack(lift.parts)
    frame = frame_for(lonlat=vertices)
    a, b = frame.xy_of(lonlat=st)
    xy = frame.xy_of(lonlat=vertices)
    share = (xy - a) @ (b - a) / float((b - a) @ (b - a))
    between = (share > 0.0) & (share < 1.0)
    path = distinct_points(lonlat=np.vstack((a, xy[between][np.argsort(share[between], kind="stable")], b)))
    return _Line(stations=st, vertices=vertices, frame=frame, xy=path, arc=cumulative_length(xy=path))


def _split_lift(*, lift: RealLift, evidence: _Evidence, on: tuple[DemWindow, Rules]) -> tuple[RealLift, ...]:
    """The lift as mapped, or the lifts its line holds between its mid stations, each with its own source id#k."""
    lines = _split_lines(lift=lift, evidence=evidence, on=on)
    one = len(lines) == 1
    if one:
        return (lift,)
    elif not one:
        return tuple(replace(lift, source_id=f"{lift.source_id}#{k + 1}", parts=(x,)) for k, x in enumerate(lines))
    else:
        assert_never(one)


def _split_lines(*, lift: RealLift, evidence: _Evidence, on: tuple[DemWindow, Rules]) -> list[F64]:
    """The lift's line as the lines of the lifts it holds, in order, each section judged again (Douglas-Peucker)."""
    line = _line_of(lift=lift)
    mid = lift.lift_type in MID_STATION_LIFTS
    inner = _inner(line=line, evidence=evidence, on=on, bends=mid)
    if inner is None:
        return [np.vstack(lift.parts)]
    elif isinstance(inner, _Inner):
        return _split_at(lift=lift, line=line, inner=inner, judged=(mid, evidence, on))
    else:
        assert_never(inner)


def _split_at(
    *, lift: RealLift, line: _Line, inner: _Inner, judged: tuple[bool, _Evidence, tuple[DemWindow, Rules]]
) -> list[F64]:
    """The line's two sections at its inner station, each split again; else the line itself.

    It splits where a mid station may stand and both sections hold their shares.
    """
    mid, evidence, on = judged
    splits = mid and _holds_both(inner=inner)
    if splits:
        halves = (line.xy[: inner.at + 1], line.xy[inner.at :])
        parts = [replace(lift, parts=(line.frame.lonlat_of(xy=h),)) for h in halves]
        return [x for p in parts for x in _split_lines(lift=p, evidence=evidence, on=on)]
    elif not splits:
        return [np.vstack(lift.parts)]
    else:
        assert_never(splits)


def _holds_both(*, inner: _Inner) -> bool:
    """Whether both sections hold the section share of the line's length, and a valley or summit one of the rise."""
    lengths = min(inner.share, 1.0 - inner.share) >= LIFT_SECTION_SHARE
    rises = inner.bend or min(inner.rises) >= LIFT_SECTION_SHARE * max(inner.rises)  # an angle station needs no rise
    return lengths and rises


def _inner(*, line: _Line, evidence: _Evidence, on: tuple[DemWindow, Rules], bends: bool) -> _Inner | None:
    """The line's inner station: valley, else summit, else angle.

    A valley station is one a run ends at, a summit station one a run starts at, an angle station one a run starts or
    ends at where its bends count.

    Args:
        line: The lift's line.
        evidence: The runs it is judged by.
        on: The terrain, and the height noise and the merge distance.
        bends: Whether a bend of the line is an angle station, its rope running straight between its stations.
    """
    z = terrain_height(window=on[0], lonlat=np.vstack((line.stations, line.vertices)), what="a lift line")
    found = _candidates(line=line, z=z, evidence=evidence, at=(on[1], bends))
    if not found:
        return None
    elif found:
        k, bend = found[0]
        xy = line.frame.xy_of(lonlat=line.vertices[k : k + 1])
        near = int(np.argmin(np.hypot(line.xy[:, 0] - xy[0, 0], line.xy[:, 1] - xy[0, 1])))
        zv = float(z[2 + k])
        rises = (abs(float(z[0]) - zv), abs(float(z[1]) - zv))
        return _Inner(
            vertex=line.vertices[k], at=near, share=float(line.arc[near] / line.arc[-1]), rises=rises, bend=bend
        )
    else:
        msg = "unreachable: a lift line holds an inner station or none"
        raise ValueError(msg)


def _candidates(*, line: _Line, z: F64, evidence: _Evidence, at: tuple[Rules, bool]) -> list[tuple[int, bool]]:
    """The valley, summit and angle vertices the runs give evidence for, in that order, each with whether it is a bend.

    Each is the lowest, highest or farthest such vertex: the extreme among the vertices of its kind a run tip lies
    within the merge distance of, so a vertex beyond it that no run reaches never hides it.

    Args:
        line: The lift's line.
        z: The terrain heights of the two stations, then of the vertices.
        evidence: The runs it is judged by.
        at: The height noise and the merge distance, and whether a bend counts.
    """
    rules, bends = at
    eps, merge_m = rules.hubs.level_eps_m, rules.hubs.merge_m
    zv, off = z[2:], _off_line(line=line)
    tips = np.vstack((evidence.starts, evidence.ends))
    kinds = (
        (_extreme_first(score=zv, held=zv < np.amin(z[:2]) - eps), evidence.ends, False),
        (_extreme_first(score=-zv, held=zv > np.amax(z[:2]) + eps), evidence.starts, False),
        (_extreme_first(score=-off, held=(off > merge_m) & bends), tips, True),
    )
    found = [
        (_first_met(order=order, at=line.vertices, tips=near, merge_m=merge_m), bend) for order, near, bend in kinds
    ]
    return [(k, bend) for k, bend in found if k is not None]


def _extreme_first(*, score: F64, held: NDArray[np.bool_]) -> NDArray[np.intp]:
    """The vertices of one kind by their score, the least first and the first of equals first."""
    kind = np.flatnonzero(held)
    return kind[np.argsort(score[kind], kind="stable")]


def _first_met(*, order: NDArray[np.intp], at: F64, tips: F64, merge_m: float) -> int | None:
    """The first vertex in the order a run tip lies within the merge distance of; None where none does."""
    return next((k for k in order.tolist() if _met(at=at[k], tips=tips, merge_m=merge_m)), None)


def _off_line(*, line: _Line) -> F64:
    """Each mapped vertex's distance off the straight line between the stations, m."""
    a, b = line.frame.xy_of(lonlat=line.stations)
    xy = line.frame.xy_of(lonlat=line.vertices)
    return np.asarray(
        np.abs((b - a)[0] * (xy[:, 1] - a[1]) - (b - a)[1] * (xy[:, 0] - a[0])) / float(np.hypot(*(b - a)))
    )


def _met(*, at: F64, tips: F64, merge_m: float) -> bool:
    """Whether a run tip lies within the merge distance of a point."""
    return bool(np.any(pair_distance(a=np.broadcast_to(at, tips.shape), b=tips) <= merge_m))


def design_stations(
    *, areas: list[AreaData], loaded: list[AreaData], window: DemWindow, rules: Rules
) -> dict[Identity, F64]:
    """Every lift of the areas to import with its two stations as the design places them, in its mapped order.

    Owner rule (data contracts): a real surface lift whose inner station lies within the section share of one end ends
    there, and each of its stations no slope passes within the merge distance of moves along its line to the first
    point a slope does, unless that takes more than the section share of its length; every other lift keeps its
    mapped stations.

    Args:
        areas: The areas to import, their lifts split at their mid stations.
        loaded: The areas loaded before, whose runs judge every lift they list too.
        window: The terrain window they lie in.
        rules: The height noise, the merge distance and the routing step.
    """
    used = [(a, importable(area=a, merge_m=rules.hubs.merge_m).lifts) for a in (*loaded, *areas)]
    wanted = {lift_identity(lift=x) for _, lifts in used[len(loaded) :] for x in lifts}  # placed loaded lifts stay
    return {
        lift_identity(lift=x): _design_lift(lift=x, evidence=e, on=(window, rules))
        for lifts, e in _evidence_groups(held=used, window=window, rules=rules)
        for x in lifts
        if lift_identity(lift=x) in wanted
    }


def _design_lift(*, lift: RealLift, evidence: _Evidence, on: tuple[DemWindow, Rules]) -> F64:
    """A lift's mapped stations, a surface lift's ended at an inner station near one end and moved to its slopes."""
    surface = lift.lift_type == LiftType.SURFACE_LIFT
    if surface:
        return _surface_stations(line=_line_of(lift=lift), evidence=evidence, on=on)
    elif not surface:
        return lift_stations(lift=lift)
    else:
        assert_never(surface)


def _surface_stations(*, line: _Line, evidence: _Evidence, on: tuple[DemWindow, Rules]) -> F64:
    """A surface lift's stations: its short side dropped at an inner station near an end, then moved to its slopes.

    Both go by the one cut of its line.
    """
    inner = _inner(line=line, evidence=evidence, on=on, bends=False)
    length = float(line.arc[-1])
    if inner is None:
        span = (0.0, length)
    elif isinstance(inner, _Inner):
        # The shorter side beyond an inner station within the section share of an end, which no one rides, is dropped.
        at = inner.share * length
        span = (
            float(np.where(inner.share < LIFT_SECTION_SHARE, at, 0.0)),
            float(np.where(1.0 - inner.share < LIFT_SECTION_SHARE, at, length)),
        )
    else:
        assert_never(inner)
    return _moved_to_slopes(line=line, span=span, lines=evidence.lines, rules=on[1])


def _cut(*, line: _Line, stations: F64, end: int, at: float) -> F64:
    """The stations with one moved along the lift's line to the point at an arc from the first station, m.

    The one cut of a lift's line: a surface lift's end at an inner station and its station moved to its slopes.
    """
    out = stations.copy()
    out[end] = line.frame.lonlat_of(xy=points_at(xy=line.xy, arc=line.arc, at=np.asarray([at])))[0]
    return out


def _moved_to_slopes(*, line: _Line, span: tuple[float, float], lines: _RunLines, rules: Rules) -> F64:
    """The stations at the span's ends, each moved along the line to the first point a slope passes, or staying.

    A station moves only where no slope passes within the merge distance of it, and only as far as the section share of
    the lift's length.

    A station a slope passes stays, which the import joins to it already, and so does one whose move would take more
    than the section share, so no lift ever shrinks onto the slopes at its other end.
    """
    length = float(line.arc[-1])
    longest = LIFT_SECTION_SHARE * length
    start, end = span
    stretch = _passed_stretches(line=line, lines=lines, merge_m=rules.hubs.merge_m)
    # From each station the gap to the stretches a slope passes, nearest first; one reaching the station touches it.
    first = start + _move(gaps=stretch[stretch[:, 1] >= start, 0] - start, longest=longest)
    last = end - _move(gaps=end - stretch[stretch[:, 0] <= end, 1][::-1], longest=longest)
    out = _moved_end(line=line, stations=line.stations, end=0, moves=first > 0.0, at=first)
    return _moved_end(line=line, stations=out, end=1, moves=last < length, at=last)


def _move(*, gaps: F64, longest: float) -> float:
    """How far a station moves: to the nearest stretch a slope passes, unless one touches it or it lies too far."""
    some = bool(gaps.size)
    if some:
        gap = float(gaps[0])
        return float(np.where((gap > 0.0) & (gap <= longest), gap, 0.0))
    elif not some:
        return 0.0
    else:
        assert_never(some)


def _moved_end(*, line: _Line, stations: F64, end: int, moves: bool, at: float) -> F64:
    """The stations with one cut to an arc where it moves, else as they are."""
    if moves:
        return _cut(line=line, stations=stations, end=end, at=at)
    elif not moves:
        return stations
    else:
        assert_never(moves)


def _passed_stretches(*, line: _Line, lines: _RunLines, merge_m: float) -> F64:
    """The stretches of the lift's line a run passes within the merge distance of, as [from, to] arcs in order, exact.

    The line is cut into pieces no longer than the merge distance; a piece meets a run piece within it only where their
    middles lie within twice the merge distance, and each pair's part within reach is one interval of the piece.
    """
    p0, p1, _ = line_pieces(xy=[line.xy], step=merge_m)
    seg = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
    arc0 = np.cumsum(seg) - seg
    mid = lines.frame.xy_of(lonlat=line.frame.lonlat_of(xy=0.5 * (p0 + p1)))
    rows, cols = ball_pairs(tree=lines.tree, points=mid, r=2.0 * merge_m)
    lo, hi = reach_intervals(
        p0=p0[rows],
        p1=p1[rows],
        q0=line.frame.xy_of(lonlat=lines.frame.lonlat_of(xy=lines.a[cols])),
        q1=line.frame.xy_of(lonlat=lines.frame.lonlat_of(xy=lines.b[cols])),
        r=merge_m,
    )
    met = lo <= hi
    a = arc0[rows[met]] + lo[met] * seg[rows[met]]
    b = arc0[rows[met]] + hi[met] * seg[rows[met]]
    order = np.argsort(a, kind="stable")
    return _merged(a=a[order], b=b[order])


def _merged(*, a: F64, b: F64) -> F64:
    """Intervals [a, b] sorted by their starts, merged where they overlap, (k, 2)."""
    some = bool(a.size)
    if some:
        # A stretch starts where an interval begins beyond every interval before it.
        head = np.flatnonzero(np.concatenate(([True], a[1:] > np.maximum.accumulate(b)[:-1])))
        return np.column_stack((a[head], np.maximum.reduceat(b, head)))
    elif not some:
        return np.zeros((0, 2))
    else:
        assert_never(some)


def _mapped_name(*, name: str | None) -> str | None:
    """A mapped object's name; alpinfans writes an unnamed object's name as the empty string, the model as None.

    A name the source omits is null and unnamed alike.
    """
    unnamed = not name
    if unnamed:
        return None
    elif not unnamed:
        return name
    else:
        assert_never(unnamed)


def mapped_uphill(*, z_ends: F64, eps: float) -> bool:
    """Whether a mapped run runs uphill: its mapped start lies lower than its end beyond the height noise.

    Piste maps draw a downhill run downhill; two ends within the height noise of each other are level for the terrain,
    so their height difference is no evidence against the mapper's direction. Learning and import share this rule.

    Args:
        z_ends: The terrain heights of the mapped start and end, m.
        eps: The terrain's height noise, m.
    """
    return bool(z_ends.item(1) - z_ends.item(0) > eps)


def _run_piece(*, run: RealRun, window: DemWindow, rules: Rules) -> Piece:
    """A run in its skiing direction: as mapped, unless it runs uphill by the shared orientation rule."""
    z = terrain_height(window=window, lonlat=run.lonlat[[0, -1]], what=f"run {run.source_id}")
    uphill = mapped_uphill(z_ends=z, eps=rules.hubs.level_eps_m)
    if uphill:
        line = run.lonlat[::-1]
    elif not uphill:
        line = run.lonlat
    else:
        assert_never(uphill)
    frame = frame_for(lonlat=line)
    out = frame.lonlat_of(xy=resample(xy=frame.xy_of(lonlat=line), step=rules.calibration.grid_route_m))
    out[[0, -1]] = line[[0, -1]]  # the mapped ends exactly: every junction is decided on them
    return Piece(
        kind=Kind.SLOPE,
        source_id=run.source_id,
        name=_mapped_name(name=run.name),
        lonlat=out,
        mapped=line.copy(),
        lift_type=None,
        difficulty=run_class(run=run),  # a confirmed piste's grade, a continuation the terrain's
        capacity=None,
        persons=None,
    )


def _lift_piece(*, lift: RealLift, placed: F64, window: DemWindow, rules: Rules) -> Piece:
    """A lift with its two stations, the bottom first: as mapped, unless its mapped start lies higher beyond the noise.

    Every lift carries skiers up; a lift whose stations are level for the terrain runs the way the mapper drew it. Its
    design stations are those the import places, its source keeps its mapped ones.
    """
    st = lift_stations(lift=lift)
    z = terrain_height(window=window, lonlat=placed, what=f"lift {lift.source_id}")
    mapped_first = bottom_first(z=z, eps=rules.hubs.level_eps_m)
    if mapped_first:
        stations, mapped = placed, st
    elif not mapped_first:
        stations, mapped = placed[::-1], st[::-1]
    else:
        assert_never(mapped_first)
    return Piece(
        kind=Kind.LIFT,
        source_id=lift.source_id,
        name=_mapped_name(name=lift.name),
        lonlat=stations.copy(),
        mapped=mapped.copy(),
        lift_type=lift.lift_type,
        difficulty=None,
        capacity=published_capacity(
            lift_type=lift.lift_type, value=lift.capacity, where=f"lift {lift.source_id} capacity"
        ),
        persons=imported_persons(
            lift_type=lift.lift_type, af_type=lift.af_type, occupancy=lift.occupancy, where=f"lift {lift.source_id}"
        ),
    )


def pieces(
    *, runs: list[RealRun], lifts: list[tuple[RealLift, F64]], window: DemWindow, rules: Rules, progress: Progress
) -> list[Piece]:
    """Every run in its skiing direction, then every lift bottom first, each by its mapped direction within the noise.

    Args:
        runs: The runs to import.
        lifts: The lifts to import, each with its design stations in the order of its mapped ones.
        window: The terrain window they lie in.
        rules: The height noise and the routing step.
        progress: Receives the run stage.

    Returns:
        The pieces, runs first.
    """
    out: list[Piece] = []
    for k, r in enumerate(runs):
        out.append(_run_piece(run=r, window=window, rules=rules))
        progress.advance(stage=Stage.RUNS, done=k + 1, total=len(runs))
    return out + [_lift_piece(lift=x, placed=at, window=window, rules=rules) for x, at in lifts]


@dataclass(frozen=True, eq=False)
class Ends:
    """Every end to cluster: its place, its object (-1 for an existing node, which has none), and whether a station."""

    lonlat: F64  # (n, 2)
    owner: NDArray[np.intp]
    station: NDArray[np.bool_]


def _placing(*, members: NDArray[np.intp], ends: Ends) -> NDArray[np.intp]:
    """The members that place a cluster's node: its existing node and lift stations, else every run end."""
    fixed = members[(ends.owner[members] < 0) | ends.station[members]]
    held = bool(fixed.size)
    if held:
        return fixed
    elif not held:
        return members
    else:
        assert_never(held)


def _centre(*, members: NDArray[np.intp], ends: Ends) -> F64:
    """The place of a cluster's node: on its existing node, else at the component-wise median of its stations or ends.

    One station places it exactly on that station.
    """
    placing = _placing(members=members, ends=ends)
    old = placing[ends.owner[placing] < 0]
    existing = bool(old.size)
    if existing:
        return np.asarray(ends.lonlat[int(old[0])], dtype=np.float64)
    elif not existing:
        return np.asarray(np.median(ends.lonlat[placing], axis=0), dtype=np.float64)
    else:
        assert_never(existing)


def _joinable(*, members: list[int], ends: Ends, radius: float) -> bool:
    """Whether ends may form one cluster: no object twice, at most one existing node, each end within the radius of it.

    The places that fix the node, an existing node and lift stations, lie within the radius of each other; a run end
    joins a node it lies within the radius of, so it never joins a station farther than the merge distance.
    """
    at = np.asarray(members, dtype=np.intp)
    owners = ends.owner[at]
    objects = owners[owners >= 0]
    placing = _placing(members=at, ends=ends)
    rows, cols = np.repeat(placing, placing.size), np.tile(placing, placing.size)
    centre = _centre(members=at, ends=ends)
    return bool(
        np.unique(objects).size == objects.size
        and int(np.sum(owners < 0)) <= 1
        and float(np.amax(pair_distance(a=ends.lonlat[rows], b=ends.lonlat[cols]))) <= radius
        and float(np.amax(pair_distance(a=ends.lonlat[at], b=np.broadcast_to(centre, (at.size, 2))))) <= radius
    )


def _close_ends(*, lonlat: F64, radius: float) -> list[tuple[int, int]]:
    """Every pair of ends at most the radius apart at the pair's own latitude, nearest first, then by index."""
    frame = frame_for(lonlat=lonlat)
    near = cKDTree(frame.xy_of(lonlat=lonlat)).query_pairs(
        r=radius * frame_pad(frame=frame, lonlat=lonlat), output_type="ndarray"
    )
    i, j = near[:, 0].astype(np.intp), near[:, 1].astype(np.intp)
    d = pair_distance(a=lonlat[i], b=lonlat[j])
    ok = np.flatnonzero(d <= radius)
    order = ok[np.lexsort((j[ok], i[ok], d[ok]))]
    return list(zip(i[order].tolist(), j[order].tolist(), strict=True))


def end_clusters(*, ends: Ends, radius: float) -> NDArray[np.intp]:
    """Ends joined into clusters, each end within the radius of the node its cluster becomes, nearest pairs first.

    A cluster never holds two ends of one object nor two existing nodes, so a lift never ends on itself; bounding the
    whole cluster, not each step, keeps a chain of near ends from spanning far.

    Args:
        ends: Every end, its object and whether it is a lift station.
        radius: The merge distance, m.

    Returns:
        Per end, the lowest end of its cluster.
    """
    n = ends.lonlat.shape[0]
    root = np.arange(n, dtype=np.intp)
    members: dict[int, list[int]] = {k: [k] for k in range(n)}
    for a, b in _close_ends(lonlat=ends.lonlat, radius=radius):
        ra, rb = int(root[a]), int(root[b])
        joined = sorted(set(members[ra]) | set(members[rb]))
        can = ra != rb and _joinable(members=joined, ends=ends, radius=radius)
        if can:
            keep, gone = min(ra, rb), max(ra, rb)
            root[members[gone]] = keep
            members[keep] = joined
            del members[gone]
        elif not can:
            continue  # one cluster already, or two that stay apart
        else:
            assert_never(can)
    return root


def mapped_end_tol(*, rules: Rules) -> float:
    """How far a real slope's end can lie from its mapped line, in metres.

    The import carries a run on to a station within the link distance, which bounds the merge distance it clusters
    ends within.

    Args:
        rules: The link distance and the routing step.
    """
    return rules.hubs.link_m + same_object_tol(rules=rules)


def mapped_node_tol(*, rules: Rules) -> float:
    """How far a real slope's chain vertex between its ends can lie from its mapped line, in metres.

    A meeting leads a line through a node no farther than the merge distance from it (*Junctions*).

    Args:
        rules: The merge distance and the routing step.
    """
    return rules.hubs.merge_m + same_object_tol(rules=rules)


def same_object_tol(*, rules: Rules) -> float:
    """How far one object's line can lie from itself across data builds and the import.

    The import resamples a line at the routing step, which moves no point of it farther than half a step, and the data
    build chains a feature's parts within its stitch tolerance.

    Args:
        rules: The routing step.

    Returns:
        The tolerance, m.
    """
    return rules.calibration.grid_route_m / 2 + STITCH_TOL_M


def _line_distance(*, a: F64, b: F64, step: float) -> float:
    """The symmetric Hausdorff distance of two whole lon/lat lines, densely resampled in their own frame."""
    frame = frame_for(lonlat=np.vstack((a, b)))
    return hausdorff(a=resample(xy=frame.xy_of(lonlat=a), step=step), b=resample(xy=frame.xy_of(lonlat=b), step=step))


def _boxes(*, lines: list[F64]) -> F64:
    """The [w, s, e, n] bounding box of every lon/lat line."""
    return np.asarray([np.concatenate((x.min(axis=0), x.max(axis=0))) for x in lines], dtype=np.float64)


def _near_pairs(*, stored: list[F64], fresh: list[F64], tol: float) -> NDArray[np.intp]:
    """The (stored, fresh) pairs whose bounding boxes lie within tol of each other: the only ones that can match.

    The boxes are compared in degrees with the longitude shrunk to the most poleward latitude, which overestimates no
    distance; a k-d tree of the box centres keeps the search local instead of comparing every box with every other.
    """
    box_s, box_f = _boxes(lines=stored), _boxes(lines=fresh)
    north = float(max(np.amax(np.abs(box_s[:, 3])), np.amax(np.abs(box_f[:, 3]))))
    shrink = np.asarray((np.cos(np.radians(north)), 1.0, np.cos(np.radians(north)), 1.0))
    box_s, box_f = box_s * shrink, box_f * shrink
    pad = tol / METRES_PER_DEG
    half_s, half_f = (box_s[:, 2:] - box_s[:, :2]) / 2, (box_f[:, 2:] - box_f[:, :2]) / 2
    # Boxes within pad of each other on both axes have centres closer than their half diagonals and the padded one.
    widest = float(np.amax(np.hypot(half_f[:, 0], half_f[:, 1])))
    reach = np.hypot(half_s[:, 0], half_s[:, 1]) + widest + pad * np.sqrt(2)
    pairs = np.column_stack(ball_pairs(tree=cKDTree(box_f[:, :2] + half_f), points=box_s[:, :2] + half_s, r=reach))
    s, f = box_s[pairs[:, 0]], box_f[pairs[:, 1]]
    near = np.all((s[:, :2] - pad <= f[:, 2:]) & (f[:, :2] <= s[:, 2:] + pad), axis=1)
    return pairs[near]


def same_objects(*, stored: list[Source], fresh: list[Source], tol: float) -> dict[int, int]:
    """Each stored source's fresh counterpart, one to one: competing correspondences are resolved jointly.

    Lines match only when each lies within tol of the other all along; per component of such pairs, the assignment
    maximises matches, then matches under the source's own id, then minimises the total distance.

    Args:
        stored: The stored sources of one kind.
        fresh: The fresh features of the same kind as sources.
        tol: The same-object tolerance, m.
    """
    if not stored or not fresh:
        return {}
    elif stored and fresh:
        return _matched(stored=stored, fresh=fresh, tol=tol)
    else:
        msg = "unreachable: both kinds hold sources or one is empty"
        raise ValueError(msg)


def _matched(*, stored: list[Source], fresh: list[Source], tol: float) -> dict[int, int]:
    """The one-to-one matching of stored and fresh sources, both non-empty."""
    pairs = _near_pairs(stored=[x.line for x in stored], fresh=[x.line for x in fresh], tol=tol)
    dist = np.asarray([_line_distance(a=stored[i].line, b=fresh[j].line, step=tol / 2) for i, j in pairs.tolist()])
    admissible = dist <= tol
    pairs, dist = pairs[admissible], dist[admissible]
    same_id = np.asarray([stored[i].id == fresh[j].id for i, j in pairs.tolist()], dtype=bool)
    n = len(stored) + len(fresh)
    edges = (np.ones(len(pairs)), (pairs[:, 0], len(stored) + pairs[:, 1]))
    _, label = connected_components(csr_array(edges, shape=(n, n)), directed=False)
    component = label[pairs[:, 0]]
    by_component = np.argsort(component, kind="stable")
    _, starts = np.unique(component[by_component], return_index=True)
    out: dict[int, int] = {}
    for edge in (g for g in np.split(by_component, starts[1:]) if g.size):
        out.update(_assigned(pairs=pairs[edge], dist=dist[edge], same_id=same_id[edge], tol=tol))
    return out


def _assigned(*, pairs: NDArray[np.intp], dist: F64, same_id: NDArray[np.bool_], tol: float) -> dict[int, int]:
    """The assignment of one component's admissible (stored, fresh) pairs: most pairs, most kept ids, least distance.

    The priorities are exact: a pair under another id costs more than every same-id pair together, and a pair outside
    the tolerance more than every admissible pair together, so it is used only where no admissible pair is left.
    """
    rows, at_row = np.unique(pairs[:, 0], return_inverse=True)
    cols, at_col = np.unique(pairs[:, 1], return_inverse=True)
    m = min(len(rows), len(cols)) + 1
    other_id = tol * m
    cost = np.full((len(rows), len(cols)), (tol + other_id) * m)
    cost[at_row, at_col] = dist + np.where(same_id, 0.0, other_id)
    r, k = linear_sum_assignment(cost)
    keep = cost[r, k] <= tol + other_id
    return dict(zip(rows[r[keep]].tolist(), cols[k[keep]].tolist(), strict=True))


def source_lines(*, runs: list[RealRun], lifts: list[RealLift]) -> dict[Kind, list[Source]]:
    """Per kind, every feature as the source it is matched by: a run's line, a lift's two stations.

    Args:
        runs: The run features.
        lifts: The lift features.
    """
    return {
        Kind.SLOPE: [Source(id=r.source_id, line=r.lonlat) for r in runs],
        Kind.LIFT: [Source(id=x.source_id, line=lift_stations(lift=x)) for x in lifts],
    }


def match_sources(
    *, stored: dict[Kind, list[Source]], fresh: dict[Kind, list[Source]], tol: float
) -> dict[Kind, list[int | None]]:
    """The fresh feature of every stored source, by the line the source was imported with, one to one per kind.

    Args:
        stored: Per kind, every stored source that competes for the fresh features.
        fresh: Per kind, every fresh feature as a source.
        tol: The same-object tolerance, m.

    Returns:
        Per kind and stored source, the index of its fresh feature; None where no fresh feature is the same object.
    """
    out: dict[Kind, list[int | None]] = {}
    for kind in (Kind.SLOPE, Kind.LIFT):
        match = same_objects(stored=stored[kind], fresh=fresh[kind], tol=tol)
        out[kind] = [_fresh_of(match=match, k=k) for k in range(len(stored[kind]))]
    return out


def _fresh_of(*, match: Mapping[int, int], k: int) -> int | None:
    """The fresh feature a stored source matched, or None where no fresh feature is the same object."""
    if k in match:
        return match[k]
    elif k not in match:
        return None
    else:
        msg = "unreachable: a stored source is matched or not"
        raise ValueError(msg)


def renamed(*, source: Source, fresh: list[Source], at: int | None) -> Source:
    """A source under the id of its fresh feature, its imported line kept as the evidence; unmatched, it is unchanged.

    Args:
        source: The stored source.
        fresh: The fresh features of its kind.
        at: The index of its fresh feature; None where none matched.
    """
    if at is None:
        return source
    elif isinstance(at, int):
        return Source(id=fresh[at].id, line=source.line)
    else:
        assert_never(at)


def _deletions(
    *, deleted: tuple[Deleted, ...], runs: list[RealRun], lifts: list[RealLift], tol: float
) -> tuple[frozenset[Identity], tuple[Deleted, ...]]:
    """The deleted features among every loaded and incoming feature, and the deletions under their current ids.

    Every feature of a kind competes, the loaded ones too, so a distinct feature beside a deleted one never takes the
    deleted one's place merely because the deleted feature itself was loaded earlier.
    """
    fresh = source_lines(runs=runs, lifts=lifts)
    stored = {kind: [d.source for d in deleted if d.kind == kind] for kind in (Kind.SLOPE, Kind.LIFT)}
    match = match_sources(stored=stored, fresh=fresh, tol=tol)
    gone = frozenset(
        [run_identity(run=runs[j]) for j in match[Kind.SLOPE] if j is not None]
        + [lift_identity(lift=lifts[j]) for j in match[Kind.LIFT] if j is not None]
    )
    at = {kind: iter(match[kind]) for kind in (Kind.SLOPE, Kind.LIFT)}
    renewed = tuple(
        Deleted(kind=d.kind, source=renamed(source=d.source, fresh=fresh[d.kind], at=next(at[d.kind]))) for d in deleted
    )
    return gone, renewed


def known_features(*, areas: list[AreaData], merge_m: float) -> frozenset[Identity]:
    """Every feature identity the given (already loaded) areas hold, merge_m the merge distance."""
    runs, lifts = unique_features(areas=areas, merge_m=merge_m)
    return frozenset([run_identity(run=r) for r in runs] + [lift_identity(lift=x) for x in lifts])


def _end_nodes(*, b: Builder, new: list[Piece], window: DemWindow, merge_m: float) -> list[tuple[str, str]]:
    """The start and end node of every new piece: its mapped ends clustered with each other and the existing nodes.

    A cluster with an existing node is that node; any other is a new node at its centre.
    """
    existing = sorted(b.nodes)
    mapped = np.vstack([p.lonlat[[0, -1]] for p in new])
    ends = Ends(
        lonlat=np.vstack([np.asarray([b.nodes[n].lonlat for n in existing], dtype=np.float64).reshape(-1, 2), mapped]),
        owner=np.concatenate([np.full(len(existing), -1), np.repeat(np.arange(len(new)), 2)]).astype(np.intp),
        station=np.concatenate(
            [np.zeros(len(existing), dtype=np.bool_), np.repeat([p.kind == Kind.LIFT for p in new], 2)]
        ),
    )
    root = end_clusters(ends=ends, radius=merge_m)
    node_of = _cluster_nodes(b=b, existing=existing, ends=ends, root=root, window=window)
    first = len(existing)
    return [(node_of[int(root[first + 2 * k])], node_of[int(root[first + 2 * k + 1])]) for k in range(len(new))]


def _cluster_nodes(
    *, b: Builder, existing: list[str], ends: Ends, root: NDArray[np.intp], window: DemWindow
) -> dict[int, str]:
    """The node of every cluster root, in root order: its existing node, else a new node at its centre.

    The clusters are grouped by one stable sort, and every new node's height is read in one terrain call.

    Args:
        b: The builder, which holds the existing nodes and takes the new ones.
        existing: The existing nodes, the first ends.
        ends: Every end, the existing nodes first.
        root: Each end's cluster root.
        window: The terrain.
    """
    by_root = np.argsort(root, kind="stable")
    roots, starts = np.unique(root[by_root], return_index=True)
    groups = np.split(by_root, starts[1:])
    olds = [members[members < len(existing)] for members in groups]
    fresh = [k for k, old in enumerate(olds) if not old.size]
    slot = {k: at for at, k in enumerate(fresh)}
    centres = np.asarray([_centre(members=groups[k], ends=ends) for k in fresh], dtype=np.float64).reshape(-1, 2)
    z = terrain_height(window=window, lonlat=centres, what="a junction")
    node_of: dict[int, str] = {}
    for k, r in enumerate(roots.tolist()):
        held = bool(olds[k].size)
        if held:
            node_of[r] = existing[int(olds[k][0])]
        elif not held:
            at = slot[k]
            node_of[r] = b.new_node(lon=float(centres[at, 0]), lat=float(centres[at, 1]), z=float(z[at]))
        else:
            assert_never(held)
    return node_of


def _resorts_of(*, areas: list[AreaData], members: list[Identity], merge_m: float) -> list[frozenset[str]]:
    """The ids of the areas that hold each feature: the resorts it belongs to."""
    held = [
        (a.id, {run_identity(run=r) for r in a.runs} | {lift_identity(lift=x) for x in a.lifts})
        for a in (importable(area=x, merge_m=merge_m) for x in areas)
    ]
    return [frozenset(k for k, ids in held if m in ids) for m in members]


@dataclass(frozen=True, eq=False)
class _Reach:
    """A new node holding run ends, and the real lift stations within the link distance of every run end at it."""

    node: str
    ends: tuple[tuple[int, int], ...]  # (piece, 0 for its start or 1 for its end)
    stations: tuple[tuple[float, str], ...]  # (distance of the farthest run end, station node), nearest first


Fresh = tuple[list[frozenset[str]], frozenset[str]]  # each new piece's resorts; the nodes held before the import


def _loose_ends(
    *, new: list[Piece], ends: list[tuple[str, str]], fresh: Fresh
) -> tuple[dict[str, set[str]], list[tuple[int, int]]]:
    """The station nodes of the new lifts with their resorts, and every run end at a new node no station holds."""
    resorts, before = fresh
    station: dict[str, set[str]] = {}
    for k in (k for k, p in enumerate(new) if p.kind == Kind.LIFT):
        for n in ends[k]:
            station.setdefault(n, set()).update(resorts[k])
    loose = [
        (k, side)
        for k, p in enumerate(new)
        for side in (0, 1)
        if p.kind == Kind.SLOPE and ends[k][side] not in station and ends[k][side] not in before
    ]
    return station, loose


def _reaches(*, b: Builder, new: list[Piece], ends: list[tuple[str, str]], fresh: Fresh, link_m: float) -> list[_Reach]:
    """Every new node holding loose run ends, with the stations of their resorts near all of them, nearest first."""
    station, loose = _loose_ends(new=new, ends=ends, fresh=fresh)
    if not station or not loose:
        return []
    elif station and loose:
        return _near_stations(b=b, new=new, ends=ends, found=(station, loose, fresh[0]), link_m=link_m)
    else:
        msg = "unreachable: the import holds stations and loose run ends or not"
        raise ValueError(msg)


def _near_stations(
    *,
    b: Builder,
    new: list[Piece],
    ends: list[tuple[str, str]],
    found: tuple[dict[str, set[str]], list[tuple[int, int]], list[frozenset[str]]],
    link_m: float,
) -> list[_Reach]:
    """The reaches of the loose run ends: the stations of their resorts within the link distance, by a k-d tree."""
    station, loose, resorts = found
    ids = sorted(station)
    st = np.asarray([b.nodes[n].lonlat for n in ids], dtype=np.float64).reshape(-1, 2)
    at = np.asarray([new[k].lonlat[-side] for k, side in loose], dtype=np.float64).reshape(-1, 2)
    everything = np.vstack((st, at))
    frame = frame_for(lonlat=everything)
    rows, cols = ball_pairs(
        tree=cKDTree(frame.xy_of(lonlat=st)),
        points=frame.xy_of(lonlat=at),
        r=link_m * frame_pad(frame=frame, lonlat=everything),
    )
    d = pair_distance(a=at[rows], b=st[cols])
    ok = (
        (d <= link_m)
        & _ahead(new=new, loose=loose, frame=frame, pairs=(at, st, rows, cols))
        & np.asarray(
            [bool(station[ids[c]] & resorts[loose[r][0]]) for r, c in zip(rows.tolist(), cols.tolist(), strict=True)],
            dtype=np.bool_,
        ).reshape(-1)
    )
    near: dict[int, dict[str, float]] = {r: {} for r in range(len(loose))}
    for r, c, dist in zip(rows[ok].tolist(), cols[ok].tolist(), d[ok].tolist(), strict=True):
        near[r][ids[c]] = dist
    by_node: dict[str, list[int]] = {}
    for r, (k, side) in enumerate(loose):
        by_node.setdefault(ends[k][side], []).append(r)
    out = [_reach_of(node=n, rows=rs, loose=loose, near=near) for n, rs in sorted(by_node.items())]
    return sorted((x for x in out if x.stations), key=lambda x: (x.stations[0][0], x.node))


def _ahead(
    *,
    new: list[Piece],
    loose: list[tuple[int, int]],
    frame: LocalFrame,
    pairs: tuple[F64, F64, NDArray[np.intp], NDArray[np.intp]],
) -> NDArray[np.bool_]:
    """Per (run end, station) pair whether the station lies ahead of the run's end, beyond it along its own direction.

    A run is carried on only ahead of its end, never back past it into a hook beside its own line.

    Args:
        new: The new pieces.
        loose: Each loose end as (piece, side), side 0 its start and 1 its end.
        frame: The local frame of the ends and stations.
        pairs: The ends' and stations' lon/lat, and each pair's end row and station column.
    """
    at, st, rows, cols = pairs
    inward = np.asarray([new[k].lonlat[1 - 3 * side] for k, side in loose], dtype=np.float64).reshape(-1, 2)
    outward = frame.xy_of(lonlat=at) - frame.xy_of(lonlat=inward)
    to_station = frame.xy_of(lonlat=st)[cols] - frame.xy_of(lonlat=at)[rows]
    return np.asarray(np.einsum("ij,ij->i", outward[rows], to_station) > 0.0)


def _reach_of(*, node: str, rows: list[int], loose: list[tuple[int, int]], near: dict[int, dict[str, float]]) -> _Reach:
    """One node's reach: the stations near every run end at it, by the distance of the farthest of those ends."""
    common = set.intersection(*(set(near[r]) for r in rows))
    return _Reach(
        node=node,
        ends=tuple(loose[r] for r in rows),
        stations=tuple(sorted((max(near[r][s] for r in rows), s) for s in common)),
    )


def _carried_to_stations(
    *, b: Builder, new: list[Piece], ends: list[tuple[str, str]], fresh: Fresh, rules: Rules
) -> tuple[list[Piece], list[tuple[str, str]]]:
    """Every run end within the link distance of a real lift station of its resort carried straight on to it.

    Owner rule (real resorts stay whole): the run ends at a new node no station holds, each within the link distance of
    a station of its resort that no run joins the node to, end at the nearest such station's node; they move together,
    so runs meeting there still meet, and a run joined to the station already keeps a run from ending on itself.

    Args:
        b: The builder holding the new nodes.
        new: The new pieces.
        ends: Each piece's start and end node.
        fresh: Each piece's resorts, and the nodes the design held before the import.
        rules: The link distance and the routing step.

    Returns:
        The pieces, runs carried on to their stations, and their end nodes.
    """
    out, now, step = list(new), [list(x) for x in ends], rules.calibration.grid_route_m
    for reach in _reaches(b=b, new=new, ends=ends, fresh=fresh, link_m=rules.hubs.link_m):
        joined = {frozenset(now[k]) for k, p in enumerate(new) if p.kind == Kind.SLOPE}
        free = [s for _, s in reach.stations if frozenset((reach.node, s)) not in joined]
        moves = bool(free)
        if moves:
            for k, side in reach.ends:
                now[k][side] = free[0]
                out[k] = _carried(piece=out[k], side=side, to=b.nodes[free[0]].lonlat, step=step)
        elif not moves:
            continue  # a run joins the node to every station near it already
        else:
            assert_never(moves)
    return out, [(x[0], x[1]) for x in now]


def _carried(*, piece: Piece, side: int, to: F64, step: float) -> Piece:
    """A run's line carried straight on from its start (side 0) or its end (side 1) to a point, at the routing step."""
    line = piece.lonlat
    tip = line[-side]
    frame = frame_for(lonlat=np.vstack((tip, to)))
    leg = frame.lonlat_of(xy=resample(xy=frame.xy_of(lonlat=np.vstack((tip, to))), step=step))
    leg[0], leg[-1] = tip, to
    if side == 0:
        return replace(piece, lonlat=np.vstack((leg[:0:-1], line)))
    elif side == 1:
        return replace(piece, lonlat=np.vstack((line, leg[1:])))
    else:
        msg = f"unreachable: side {side} of a run"
        raise ValueError(msg)


def at_crossings(*, model: Model, window: DemWindow, rules: Rules) -> Model:
    """The design with every station and slope end beside a slope line on it, and a shared node where slopes meet.

    Owner rule: slopes join only by a shared node, so what lies within the merge distance of a slope line lands on
    it as a chain node, and slopes that cross, touch or pass within it of each other share a node there.

    Args:
        model: The design.
        window: The loaded terrain.
        rules: The merge distance and the routing step.
    """
    stations = {n for x in model.lifts.values() for n in (x.bottom, x.top)}
    ends = {n for x in model.slopes.values() for n in (x.nodes[0], x.nodes[-1])}
    on = landed_on_lines(model=model, nodes=sorted(stations | ends), window=window, rules=rules)
    return shared_crossings(model=on, window=window, spacing=rules.calibration.grid_route_m, merge_m=rules.hubs.merge_m)


def landed_on_lines(*, model: Model, nodes: list[str], window: DemWindow, rules: Rules) -> Model:
    """Every new end beside a slope line put on that line, as a drag lands: split there by a shared node.

    An end within the merge distance of another slope's line becomes its node at its foot, or its chain node within the
    merge distance along the line from there; one that would end a lift or a slope on itself stays.

    Args:
        model: The design with the new pieces.
        nodes: The nodes the import made, in order.
        window: The loaded DEM window the new vertices stand on.
        rules: The learned merge distance.
    """
    out = model
    for nid in nodes:
        gone = nid not in out.nodes
        if gone:
            continue  # an earlier landing merged it into another node, which landed in its place
        elif not gone:
            out = _landed(model=out, nid=nid, window=window, rules=rules)
        else:
            assert_never(gone)
    return out


def _landed(*, model: Model, nid: str, window: DemWindow, rules: Rules) -> Model:
    """One end put on every slope line within the merge distance of it, nearest first.

    Never landing twice on one line makes landing idempotent, so a saved design loads as saved; an end that cannot move
    onto a new split node has the line led through it, and where neither glides it stays a stop of that run, as it
    does beside a chain node it cannot become.
    """
    out, at, held = model, nid, frozenset({nid})
    apart: frozenset[str] = frozenset()
    on = _line_beside(model=out, at=at, besides=(held, apart), rules=rules)
    while isinstance(on, str):
        split = insert_node(model=out, slope_id=on, at=out.nodes[at].lonlat, merge_m=rules.hubs.merge_m, window=window)
        fresh = split.new_id not in out.nodes
        landed = _substituted(model=split.model, old=at, new=split.new_id, on=(window, rules))
        kept = at not in landed.nodes or not fresh
        if kept:
            out = landed
            at = _now(model=out, old=at, new=split.new_id)
            held |= {split.new_id, at}
        elif not kept:
            out = _through(model=out, slope_id=on, node_id=at, on=(window, rules))
            apart |= {on}
        else:
            assert_never(kept)
        on = _line_beside(model=out, at=at, besides=(held, apart), rules=rules)
    return out


def _through(*, model: Model, slope_id: str, node_id: str, on: tuple[DemWindow, Rules]) -> Model:
    """The design with the slope's line led through the node, unless that makes it need more push beyond the noise.

    A real slope on its mapped line stays so: a landing leads its line through the node only within the same-object
    distance, a chain vertex too.
    """
    window, rules = on
    led = line_through(model=model, slope_id=slope_id, node_id=node_id, window=window)
    was, now = model.slopes[slope_id], led.slopes[slope_id]
    tol, end_tol = same_object_tol(rules=rules), mapped_end_tol(rules=rules)
    mapped = now.on_mapped_line(tol=tol, end_tol=end_tol, node_tol=tol) or not was.on_mapped_line(
        tol=tol, end_tol=end_tol, node_tol=tol
    )
    before = push_at_rest(slope=was, window=window, rules=rules)
    glides = push_at_rest(slope=now, window=window, rules=rules) <= before + rules.hubs.level_eps_m
    keeps = mapped and glides
    if keeps:
        return led
    elif not keeps:
        return model
    else:
        assert_never(keeps)


def _line_beside(*, model: Model, at: str, besides: tuple[frozenset[str], frozenset[str]], rules: Rules) -> str | None:
    """The nearest slope line within the merge distance of a node, but those through the held nodes or set apart.

    Args:
        model: The design.
        at: The node.
        besides: The nodes whose slopes it never lands on again, and the slopes it cannot land on.
        rules: The learned merge distance.
    """
    held, apart = besides
    lonlat, within = model.nodes[at].lonlat, rules.hubs.merge_m
    # With no slope set apart the design itself is the view, whose slope boxes a landing stacks only once.
    some_apart = bool(apart)
    if not some_apart:
        return nearest_slope(model=model, lonlat=lonlat, within=within, besides=held)
    elif some_apart:
        view = replace(model, slopes=frozen_map(d={k: x for k, x in model.slopes.items() if k not in apart}))
        return nearest_slope(model=view, lonlat=lonlat, within=within, besides=held)
    else:
        assert_never(some_apart)


def _now(*, model: Model, old: str, new: str) -> str:
    """The landed end's node: the split node where it replaced the end, else the end itself."""
    replaced = old not in model.nodes
    if replaced:
        return new
    elif not replaced:
        return old
    else:
        assert_never(replaced)


def _substituted(*, model: Model, old: str, new: str, on: tuple[DemWindow, Rules]) -> Model:
    """The design with a node replaced by the node it lands on, unless a lift or a slope would then end on itself.

    The node it lands on is a new split node, or the line's chain node within the merge distance along it; a node
    closer than the merge distance is the same node, so nothing moves farther. A slope keeps its inner vertices as
    mapped and moves its end vertex onto that node, unless that makes it need more pushing than before beyond the height
    noise (Glide), or a lift station would move where its lift loses its pylon layout; then the node stays where it is.
    """
    window, rules = on
    lifts = {k: x for k, x in model.lifts.items() if old in {x.bottom, x.top}}
    slopes = {k: x for k, x in model.slopes.items() if old in x.nodes}
    node = model.nodes[new]
    stays = _stays(model=model, old=old, node=node, objects=(lifts, slopes), merge_m=rules.hubs.merge_m)
    if stays:
        return model
    elif not stays:
        moved = {k: _joined_end(slope=x, old=old, new=node) for k, x in slopes.items()}
        eps = rules.hubs.level_eps_m
        pushes = all(
            push_at_rest(slope=moved[k], window=window, rules=rules)
            <= push_at_rest(slope=x, window=window, rules=rules) + eps
            for k, x in slopes.items()
        )
        # Only a real lift's mapped line may refuse the move; a drawn or proposed station always lands (owner rule).
        real = [x for x in lifts.values() if x.origin == LiftOrigin.REAL]
        holds = all(_holds_at(model=model, lift=x, old=old, node=node, on=on) for x in real)
        return _if_gliding(pushes=pushes and holds, model=model, done=(old, new, lifts, moved))
    else:
        assert_never(stays)


def _holds_at(*, model: Model, lift: Lift, old: str, node: Node, on: tuple[DemWindow, Rules]) -> bool:
    """Whether a lift keeps its pylon layout with its station at a node replaced by another node."""
    window, rules = on
    a, b = (_at(model=model, ref=n, old=old, node=node) for n in (lift.bottom, lift.top))
    return keeps_layout(
        line=LiftLine(a=a, b=b, lift_type=lift.lift_type, origin=lift.origin), window=window, rules=rules
    )


def _at(*, model: Model, ref: str, old: str, node: Node) -> F64:
    """The place of a node reference with one node replaced by another."""
    if ref == old:
        return node.lonlat
    elif ref != old:
        return model.nodes[ref].lonlat
    else:
        msg = "unreachable: a reference is the node or not"
        raise ValueError(msg)


def _if_gliding(*, pushes: bool, model: Model, done: tuple[str, str, Mapping[str, Lift], Mapping[str, Slope]]) -> Model:
    """The design with the node replaced where no slope needs more pushing for it, else as it was."""
    if pushes:
        old, new, lifts, slopes = done
        return node_replaced(model=model, old=old, new=new, lifts=lifts, slopes=slopes)
    elif not pushes:
        return model
    else:
        assert_never(pushes)


def _stays(
    *, model: Model, old: str, node: Node, objects: tuple[Mapping[str, Lift], Mapping[str, Slope]], merge_m: float
) -> bool:
    """Whether a node stays rather than land on another node.

    It stays where an object would end on itself, at a slope's own junction, beyond the merge distance, or where a
    slope's end there would leave a segment of no length.

    Args:
        model: The design.
        old: The node that would land.
        node: The node it would land on.
        objects: The lifts and the slopes at the node that would land.
        merge_m: The learned merge distance, m.
    """
    lifts, slopes = objects
    new = node.id
    loops = any(new in {x.bottom, x.top} for x in lifts.values()) or any(new in x.nodes for x in slopes.values())
    inner = any(old in x.nodes[1:-1] for x in slopes.values())  # a slope's own junction stays where it is
    lonlat = model.lonlats(ids=[old, new])
    far = pair_distance(a=lonlat[:1], b=lonlat[1:]).item(0) > merge_m
    # Regression (owner, Courchevel): an end landing where its slope's next node stands left a segment of no length.
    flat = any(
        has_flat_segment(coords=_end_coords(slope=x, old=old, new=node), breaks=x.breaks) for x in slopes.values()
    )
    return loops or inner or far or flat


def _end_coords(*, slope: Slope, old: str, new: Node) -> F64:
    """A slope's vertices with each of its ends at a node moved onto another node, its vertices between as mapped."""
    coords = slope.coords.copy()
    coords[[k for k, n in ((0, slope.nodes[0]), (-1, slope.nodes[-1])) if n == old], :] = [new.lon, new.lat, new.z]
    return coords


def _joined_end(*, slope: Slope, old: str, new: Node) -> Slope:
    """A slope whose end node is replaced, its end vertex on the new node; its vertices between stay as mapped.

    Raises:
        ContractError: The node is no end of the slope; an import lands only the ends of its new pieces.
    """
    ends = [k for k, n in ((0, slope.nodes[0]), (-1, slope.nodes[-1])) if n == old]
    held = bool(ends)
    if held:
        sketch = slope.sketch.copy()
        sketch[ends, :] = new.lonlat
        nodes = tuple(successor(ref=n, renames={old: new.id}) for n in slope.nodes)
        return replace(slope, nodes=nodes, coords=_end_coords(slope=slope, old=old, new=new), sketch=sketch)
    elif not held:
        msg = f"slope {slope.id}: node {old} is no end of it"
        raise ContractError(msg)
    else:
        assert_never(held)


def _add_piece(*, b: Builder, p: Piece, start: str, end: str, window: DemWindow) -> str:
    """Add one new piece between its end nodes: a run as a slope on the terrain, a lift as a real lift.

    A run's line ends on its nodes, where its mapped ends were joined, its vertices between as mapped. Its source keeps
    the imported line apart from the design geometry, which later edits change.
    """
    source = Source(id=p.source_id, line=p.mapped)
    if p.kind == Kind.SLOPE:
        coords = np.column_stack([p.lonlat, terrain_height(window=window, lonlat=p.lonlat, what=f"run {p.source_id}")])
        coords[[0, -1], :] = [[n.lon, n.lat, n.z] for n in (b.nodes[start], b.nodes[end])]
        sid = b.new_slope_id()
        b.slopes[sid] = Slope(
            id=sid,
            name=p.name,
            placeholder=False,
            sources=(source,),
            nodes=(start, end),
            breaks=(0, len(p.lonlat) - 1),
            coords=coords,
            sketch=coords[:, :2].copy(),
            difficulty=p.difficulty,
        )
        return sid
    elif p.kind == Kind.LIFT:
        return _add_lift(b=b, p=p, source=source, start=start, end=end)
    else:
        assert_never(p.kind)


def _add_lift(*, b: Builder, p: Piece, source: Source, start: str, end: str) -> str:
    """Add one new real lift between its stations, its id; a lift piece without a lift type is a broken contract."""
    lift_type = p.lift_type
    if lift_type is None:
        msg = f"lift {p.source_id} has no lift type"
        raise ContractError(msg)
    elif isinstance(lift_type, LiftType):
        lid = b.new_lift_id()
        b.lifts[lid] = Lift(
            id=lid,
            name=p.name,
            placeholder=False,
            sources=(source,),
            lift_type=lift_type,
            bottom=start,
            top=end,
            capacity=p.capacity,
            persons=p.persons,
            rides_down=False,  # the data publishes no lift direction: the way-back check sets it after the walks
        )
        return lid
    else:
        assert_never(lift_type)


@dataclass(frozen=True, eq=False)
class AreaLoad:
    """Areas to import onto the areas loaded so far."""

    areas: list[AreaData]
    loaded: list[AreaData]


def without_short_lifts(*, model: Model) -> Model:
    """The design without a lift shorter than its type's minimum, which no import, placing or proposal makes.

    Owner rule: a design saved before keeps none either, so it loads without them; a real one is remembered as deleted.
    """
    b = Builder.of(model=model)
    for x in model.lifts.values():
        stations = np.vstack([model.nodes[x.bottom].lonlat, model.nodes[x.top].lonlat])
        short = not long_enough(lift_type=x.lift_type, stations=stations)
        if short:
            b.remove_lift(lift_id=x.id)
        elif not short:
            pass  # a lift of its type's length stays
        else:
            assert_never(short)
    return b.done()


def import_areas(*, model: Model, load: AreaLoad, window: DemWindow, rules: Rules, progress: Progress) -> Model:
    """Add the areas' operating lifts and downhill runs that the model does not hold yet.

    Args:
        model: The design so far.
        load: The areas to import and the areas loaded so far.
        window: The terrain window the areas lie in.
        rules: The planner rules.
        progress: Receives the run and lift stages.
    """
    b = Builder.of(model=model)
    for a in load.areas:
        if a.id in b.resort_ids:
            msg = f"resort {a.id} is loaded already"
            raise ContractError(msg)
        elif a.id not in b.resort_ids:
            b.resort_ids.append(a.id)
        else:
            msg = f"unreachable: resort {a.id} is loaded already or not"
            raise ValueError(msg)
    every_run, every_lift = unique_features(areas=load.loaded + load.areas, merge_m=rules.hubs.merge_m)
    gone, deleted = _deletions(
        deleted=model.deleted, runs=every_run, lifts=every_lift, tol=same_object_tol(rules=rules)
    )
    b.deleted = list(deleted)
    # A feature an already loaded area holds is in the design already, as it is or as the user changed or deleted it.
    skip = known_features(areas=load.loaded, merge_m=rules.hubs.merge_m) | gone
    runs, lifts = unique_features(areas=load.areas, merge_m=rules.hubs.merge_m)
    fresh_runs = [r for r in runs if run_identity(run=r) not in skip]
    placed = design_stations(areas=load.areas, loaded=load.loaded, window=window, rules=rules)
    # Owner rule: a lift shorter than its type's minimum between its design stations is no lift of the design.
    fresh_lifts = [
        x
        for x in lifts
        if lift_identity(lift=x) not in skip
        and long_enough(lift_type=x.lift_type, stations=placed[lift_identity(lift=x)])
    ]
    new = pieces(
        runs=fresh_runs,
        lifts=[(x, placed[lift_identity(lift=x)]) for x in fresh_lifts],
        window=window,
        rules=rules,
        progress=progress,
    )
    if not new:
        return b.done()
    elif new:
        return _add_new(b=b, new=new, fresh=(fresh_runs, fresh_lifts), areas=load.areas, on=(window, rules))
    else:
        msg = "unreachable: the areas add pieces or none"
        raise ValueError(msg)


def _add_new(
    *,
    b: Builder,
    new: list[Piece],
    fresh: tuple[list[RealRun], list[RealLift]],
    areas: list[AreaData],
    on: tuple[DemWindow, Rules],
) -> Model:
    """Add the new pieces: their ends as nodes, run ends carried on to stations, then landed on the lines they meet."""
    window, rules = on
    fresh_runs, fresh_lifts = fresh
    before = frozenset(b.nodes)
    ends = _end_nodes(b=b, new=new, window=window, merge_m=rules.hubs.merge_m)
    new, ends = _level_runs_oriented(b=b, new=new, ends=ends, window=window, eps=rules.hubs.level_eps_m)
    members = [run_identity(run=r) for r in fresh_runs] + [lift_identity(lift=x) for x in fresh_lifts]
    resorts = _resorts_of(areas=areas, members=members, merge_m=rules.hubs.merge_m)
    new, ends = _carried_to_stations(b=b, new=new, ends=ends, fresh=(resorts, before), rules=rules)
    made = [_add_piece(b=b, p=p, start=s, end=e, window=window) for p, (s, e) in zip(new, ends, strict=True)]
    built = b.done()  # a node whose run ends were carried on to a station holds nothing and is gone
    landed = landed_on_lines(model=built, nodes=sorted(set(built.nodes) - before), window=window, rules=rules)
    return _stations_on_runs(model=landed, made=list(zip(made, resorts, strict=True)), on=(window, rules))


def _level_runs_oriented(
    *, b: Builder, new: list[Piece], ends: list[tuple[str, str]], window: DemWindow, eps: float
) -> tuple[list[Piece], list[tuple[str, str]]]:
    """Every run piece whose ends lie level within the height noise oriented by the pieces it meets.

    Owner rule (real resorts stay whole): each end ranks as an arrival, a departure or neither end by the sign of its
    oriented neighbours' arrivals less departures, a lift arriving at its top and leaving at its bottom, and a level
    piece turns only where its mapped end ranks above its mapped start, so ends alike keep it (Sölden's ski tunnel).

    Args:
        b: The design so far, whose slopes and lifts run their way.
        new: The new pieces, runs in their skiing direction by the shared orientation rule, lifts bottom first.
        ends: Each piece's start and end node.
        window: The terrain the runs lie on.
        eps: The height noise, m.
    """
    runs = [k for k, p in enumerate(new) if p.kind == Kind.SLOPE]
    tips = np.asarray([new[k].lonlat[[0, -1]] for k in runs], dtype=np.float64).reshape(-1, 2)
    z = terrain_height(window=window, lonlat=tips, what="a run end").reshape(-1, 2)
    level = {
        k
        for k, zk in zip(runs, z, strict=True)
        if not mapped_uphill(z_ends=zk, eps=eps) and not mapped_uphill(z_ends=zk[::-1], eps=eps)
    }
    ways = (
        [ends[k] for k in range(len(new)) if k not in level]
        + [(s.nodes[0], s.nodes[-1]) for s in b.slopes.values()]
        + [(x.bottom, x.top) for x in b.lifts.values()]
    )
    arrive = Counter(v for _, v in ways)
    leave = Counter(u for u, _ in ways)
    out, now = list(new), list(ends)
    for k in sorted(level):
        start, end = ends[k]
        turns = bool(np.sign(arrive[end] - leave[end]) > np.sign(arrive[start] - leave[start]))
        if turns:
            out[k] = replace(new[k], lonlat=new[k].lonlat[::-1].copy(), mapped=new[k].mapped[::-1].copy())
            now[k] = (end, start)
        elif not turns:
            pass  # its two ends are alike, or its neighbours arrive where it starts: it runs as mapped
        else:
            assert_never(turns)
    return out, now


def _stations_on_runs(*, model: Model, made: list[tuple[str, frozenset[str]]], on: tuple[DemWindow, Rules]) -> Model:
    """Every new real lift station no run reaches given a node on the nearest new real run of its resort near it.

    Owner rule (real resorts stay whole): a station at which no run ends, nor passes within the merge distance as a
    stop, gets a node on the nearest run of its resort whose line passes within the link distance, at its closest
    approach, the run's line unchanged; the walk rule then joins the station and that node.

    Args:
        model: The design with the new pieces landed.
        made: Each new object's id and resorts.
        on: The loaded DEM window, and the merge and link distances.
    """
    rules = on[1]
    runs = {k: r for k, r in made if k in model.slopes}
    held = {n for x in model.slopes.values() for n in x.nodes}
    lifted = [(n, r) for k, r in made if k in model.lifts for n in (model.lifts[k].bottom, model.lifts[k].top)]
    # Each station node with the resorts of every new lift standing at it.
    stations = {n: frozenset(x for m, r in lifted if m == n for x in r) for n, _ in lifted}
    out = model
    for station, resorts in sorted(stations.items()):
        lonlat = out.nodes[station].lonlat
        stop = nearest_slope(model=out, lonlat=lonlat, within=rules.hubs.merge_m, besides=frozenset())
        reached = station in held or isinstance(stop, str)
        if reached:
            pass  # a run ends at the station or passes it as a stop
        elif not reached:
            near = {k: x for k, x in out.slopes.items() if k in runs and runs[k] & resorts}
            run = nearest_slope(
                model=replace(out, slopes=frozen_map(d=near)),
                lonlat=lonlat,
                within=rules.hubs.link_m,
                besides=frozenset(),
            )
            out = _node_on_run(model=out, at=(lonlat, run), on=on)
        else:
            assert_never(reached)
    return out


def _node_on_run(*, model: Model, at: tuple[F64, str | None], on: tuple[DemWindow, Rules]) -> Model:
    """The design with the run's node at its closest approach to a station; with no run near, as it is."""
    window, rules = on
    lonlat, run = at
    if run is None:
        return model
    elif isinstance(run, str):
        return insert_node(model=model, slope_id=run, at=lonlat, merge_m=rules.hubs.merge_m, window=window).model
    else:
        assert_never(run)
