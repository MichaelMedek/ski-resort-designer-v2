# Copyright (c) 2026 Michael Medek
"""Import real areas into the model: de-duplicated features, runs in their skiing direction, ends joined into nodes.

Real geometry is kept as mapped, resampled at the routing step; a run keeps its mapped direction unless its ends say
clearly otherwise, and mapped ends closer than the learned merge distance become one node.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from skicore.areas import AreaData, RealLift, RealRun, base_id, importable, run_grade
from skicore.capacity import imported_persons, published_capacity
from skicore.constants import ALPINFANS_DIFFICULTY, METRES_PER_DEG, STITCH_TOL_M
from skicore.errors import ContractError
from skicore.geo import F64, LocalFrame, ball_pairs, frame_for, pair_distance, row_blocks
from skicore.junctions import frame_pad, terrain_height
from skicore.kinds import Kind, LiftOrigin, LiftType, RunClass, Stage
from skicore.landing import insert_node, line_through, nearest_slope, node_replaced, push_at_rest
from skicore.lifts import LiftLine, bottom_first, keeps_layout
from skicore.model import Builder, Deleted, Lift, Model, Node, Slope, Source, frozen_map, successor
from skicore.polyline import hausdorff, resample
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
    difficulty: RunClass | None  # a run's published class; None for a lift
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
        difficulty=ALPINFANS_DIFFICULTY[run_grade(run=run)],  # every imported run is a confirmed piste with its grade
        capacity=None,
        persons=None,
    )


def _lift_piece(*, lift: RealLift, window: DemWindow, rules: Rules) -> Piece:
    """A lift with its two stations, the bottom first: as mapped, unless its mapped start lies higher beyond the noise.

    Every lift carries skiers up; a lift whose stations are level for the terrain runs the way the mapper drew it.
    """
    st = lift_stations(lift=lift)
    z = terrain_height(window=window, lonlat=st, what=f"lift {lift.source_id}")
    mapped_first = bottom_first(z=z, eps=rules.hubs.level_eps_m)
    if mapped_first:
        stations = st
    elif not mapped_first:
        stations = st[::-1]
    else:
        assert_never(mapped_first)
    return Piece(
        kind=Kind.LIFT,
        source_id=lift.source_id,
        name=_mapped_name(name=lift.name),
        lonlat=stations,
        mapped=stations.copy(),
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
    *, runs: list[RealRun], lifts: list[RealLift], window: DemWindow, rules: Rules, progress: Progress
) -> list[Piece]:
    """Every run in its skiing direction, then every lift bottom first, each by its mapped direction within the noise.

    Args:
        runs: The runs to import.
        lifts: The lifts to import.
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
    return out + [_lift_piece(lift=x, window=window, rules=rules) for x in lifts]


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
    loops = any(new in {x.bottom, x.top} for x in lifts.values()) or any(new in x.nodes for x in slopes.values())
    inner = any(old in x.nodes[1:-1] for x in slopes.values())  # a slope's own junction stays where it is
    lonlat = model.lonlats(ids=[old, new])
    far = pair_distance(a=lonlat[:1], b=lonlat[1:]).item(0) > rules.hubs.merge_m
    stays = loops or inner or far
    if stays:
        return model
    elif not stays:
        node = model.nodes[new]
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


def _joined_end(*, slope: Slope, old: str, new: Node) -> Slope:
    """A slope whose end node is replaced, its end vertex on the new node; its vertices between stay as mapped.

    Raises:
        ContractError: The node is no end of the slope; an import lands only the ends of its new pieces.
    """
    row = np.asarray([new.lon, new.lat, new.z], dtype=np.float64)
    ends = [k for k, n in ((0, slope.nodes[0]), (-1, slope.nodes[-1])) if n == old]
    held = bool(ends)
    if held:
        coords, sketch = slope.coords.copy(), slope.sketch.copy()
        coords[ends, :] = row
        sketch[ends, :] = row[:2]
        nodes = tuple(successor(ref=n, renames={old: new.id}) for n in slope.nodes)
        return replace(slope, nodes=nodes, coords=coords, sketch=sketch)
    elif not held:
        msg = f"slope {slope.id}: node {old} is no end of it"
        raise ContractError(msg)
    else:
        assert_never(held)


def _add_piece(*, b: Builder, p: Piece, start: str, end: str, window: DemWindow) -> None:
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
    elif p.kind == Kind.LIFT:
        _add_lift(b=b, p=p, source=source, start=start, end=end)
    else:
        assert_never(p.kind)


def _add_lift(*, b: Builder, p: Piece, source: Source, start: str, end: str) -> None:
    """Add one new real lift between its stations; a lift piece without a lift type is a broken contract."""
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
    else:
        assert_never(lift_type)


@dataclass(frozen=True, eq=False)
class AreaLoad:
    """Areas to import onto the areas loaded so far."""

    areas: list[AreaData]
    loaded: list[AreaData]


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
    fresh_lifts = [x for x in lifts if lift_identity(lift=x) not in skip]
    new = pieces(
        runs=fresh_runs,
        lifts=fresh_lifts,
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
    members = [run_identity(run=r) for r in fresh_runs] + [lift_identity(lift=x) for x in fresh_lifts]
    new, ends = _carried_to_stations(
        b=b,
        new=new,
        ends=ends,
        fresh=(_resorts_of(areas=areas, members=members, merge_m=rules.hubs.merge_m), before),
        rules=rules,
    )
    for p, (start, end) in zip(new, ends, strict=True):
        _add_piece(b=b, p=p, start=start, end=end, window=window)
    built = b.done()  # a node whose run ends were carried on to a station holds nothing and is gone
    return landed_on_lines(model=built, nodes=sorted(set(built.nodes) - before), window=window, rules=rules)
