# Copyright (c) 2026 Michael Medek
"""Import real areas into the model: de-duplicated features, runs in their skiing direction, ends joined into nodes.

Real geometry is kept as mapped (resampled at the routing step). A run keeps its mapped direction unless its ends say
clearly otherwise, and ends closer than the learned merge distance become one node, decided on the mapped ends.
"""

from dataclasses import dataclass
from typing import Literal, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from skicore.areas import AreaData, RealLift, RealRun, base_id, importable
from skicore.capacity import published
from skicore.constants import ALPINFANS_DIFFICULTY, METRES_PER_DEG, STITCH_TOL_M
from skicore.errors import ContractError
from skicore.geo import F64, frame_for, pair_distance
from skicore.junctions import frame_pad
from skicore.kinds import Kind, LiftOrigin, LiftType, RunClass, Stage
from skicore.model import Builder, Deleted, Lift, Model, Slope, Source
from skicore.polyline import hausdorff, resample
from skicore.progress import Progress
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation

Identity = tuple[str, str, bytes]
HULL_MIN_POINTS = 3  # up to three points, every point is a candidate end of the farthest pair


@dataclass(frozen=True, eq=False)
class Piece:
    """One real object to import: a run line in its skiing direction, or a lift's two stations bottom first."""

    kind: Literal[Kind.SLOPE, Kind.LIFT]  # a real object is a run or a lift
    source_id: str
    name: str | None
    lonlat: F64  # a run's line, resampled, with its mapped ends exactly; a lift's two stations
    lift_type: LiftType | None
    difficulty: RunClass | None  # a run's published class; None for a lift
    capacity: float | None  # a lift's published capacity; None when unpublished or for a run
    occupancy: float | None  # a lift's published persons per carrier; None when unpublished or for a run


def identity(*, kind: Kind, source_id: str, line: F64) -> Identity:
    """The alpinfans ids are not unique: the same feature has the same kind, base id and geometry."""
    return (kind.value, base_id(source_id=source_id), np.ascontiguousarray(line).tobytes())


def run_identity(*, run: RealRun) -> Identity:
    """The identity of a run feature."""
    return identity(kind=Kind.SLOPE, source_id=run.source_id, line=run.lonlat)


def lift_identity(*, lift: RealLift) -> Identity:
    """The identity of a lift feature, over all its mapped parts."""
    return identity(kind=Kind.LIFT, source_id=lift.source_id, line=np.vstack(lift.parts))


def unique_features(*, areas: list[AreaData]) -> tuple[list[RealRun], list[RealLift]]:
    """The importable runs and lifts of the areas, each feature once by its identity."""
    runs: dict[Identity, RealRun] = {}
    lifts: dict[Identity, RealLift] = {}
    for a in (importable(area=x) for x in areas):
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
    far = np.amax(np.hypot(xy[:, None, 0] - hull[None, :, 0], xy[:, None, 1] - hull[None, :, 1]), axis=1)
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
    pair, span = _farthest_pair(lonlat=np.vstack(lift.parts))
    if span > 0:
        return pair
    msg = f"lift {lift.source_id} has a single point as its line"
    raise ContractError(msg)


def _z(*, window: DemWindow, lonlat: F64, what: str) -> F64:
    z = elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1])
    if not np.isfinite(z).all():
        msg = f"terrain is missing under {what}"
        raise ContractError(msg)
    return z


def _run_piece(*, run: RealRun, window: DemWindow, rules: Rules) -> Piece:
    """A run in its skiing direction: as mapped, unless its mapped start lies lower than its end beyond the noise.

    Piste maps draw a downhill run downhill; two ends within the height noise of each other are level for the terrain,
    so their height difference is no evidence against the mapper's direction.
    """
    z = _z(window=window, lonlat=run.lonlat[[0, -1]], what=f"run {run.source_id}")
    uphill = z.item(1) - z.item(0) > rules.hubs.level_eps_m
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
        name=run.name or None,
        lonlat=out,
        lift_type=None,
        difficulty=ALPINFANS_DIFFICULTY[run.diff],  # every imported run is a confirmed piste with its grade
        capacity=None,
        occupancy=None,
    )


def _lift_piece(*, lift: RealLift, window: DemWindow) -> Piece:
    """A lift with its two stations, the lower one first: every lift carries skiers up."""
    st = lift_stations(lift=lift)
    z = _z(window=window, lonlat=st, what=f"lift {lift.source_id}")
    bottom_first = z.item(0) <= z.item(1)
    if bottom_first:
        stations = st
    elif not bottom_first:
        stations = st[::-1]
    else:
        assert_never(bottom_first)
    return Piece(
        kind=Kind.LIFT,
        source_id=lift.source_id,
        name=lift.name or None,
        lonlat=stations,
        lift_type=lift.lift_type,
        difficulty=None,
        capacity=published(value=lift.capacity, where=f"lift {lift.source_id} capacity"),
        occupancy=published(value=lift.occupancy, where=f"lift {lift.source_id} occupancy"),
    )


def pieces(
    *, runs: list[RealRun], lifts: list[RealLift], window: DemWindow, rules: Rules, progress: Progress
) -> list[Piece]:
    """Every run in its skiing direction, then every lift bottom first.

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
    return out + [_lift_piece(lift=x, window=window) for x in lifts]


def _joinable(
    *, members: list[int], lonlat: F64, owner: NDArray[np.intp], anchor: NDArray[np.bool_], radius: float
) -> bool:
    """Whether ends may form one cluster: no object twice, at most one anchor, and at most the radius across."""
    owners = owner[members]
    objects = owners[owners >= 0]
    rows = np.repeat(members, len(members))
    cols = np.tile(members, len(members))
    return bool(
        np.unique(objects).size == objects.size
        and int(np.sum(anchor[members])) <= 1
        and float(np.amax(pair_distance(a=lonlat[rows], b=lonlat[cols]))) <= radius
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


def end_clusters(*, lonlat: F64, owner: NDArray[np.intp], anchor: NDArray[np.bool_], radius: float) -> NDArray[np.intp]:
    """Ends joined into clusters of at most the radius across, nearest pairs first.

    A cluster never holds two ends of one object nor two anchors (lift stations and nodes that exist already), so every
    station and every existing node keeps its own place; bounding the whole cluster, not each step, keeps a chain of
    near ends from spanning any distance.

    Args:
        lonlat: (n, 2) every end.
        owner: The object of each end; -1 for an existing node, which belongs to none.
        anchor: Whether each end is a lift station or an existing node.
        radius: The merge distance, m.

    Returns:
        Per end the smallest index of its cluster.
    """
    n = lonlat.shape[0]
    root = np.arange(n, dtype=np.intp)
    members: dict[int, list[int]] = {k: [k] for k in range(n)}
    for a, b in _close_ends(lonlat=lonlat, radius=radius):
        ra, rb = int(root[a]), int(root[b])
        joined = sorted(set(members[ra]) | set(members[rb]))
        can = ra != rb and _joinable(members=joined, lonlat=lonlat, owner=owner, anchor=anchor, radius=radius)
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
    hits = cKDTree(box_f[:, :2] + half_f).query_ball_point(box_s[:, :2] + half_s, r=reach)
    pairs = np.asarray([(i, j) for i, js in enumerate(hits) for j in sorted(js)], dtype=np.intp).reshape(-1, 2)
    s, f = box_s[pairs[:, 0]], box_f[pairs[:, 1]]
    near = np.all((s[:, :2] - pad <= f[:, 2:]) & (f[:, :2] <= s[:, 2:] + pad), axis=1)
    return pairs[near]


def same_objects(*, stored: list[Source], fresh: list[Source], tol: float) -> dict[int, int]:
    """Each stored source's fresh counterpart, one to one: competing correspondences are resolved jointly.

    Two lines can be one object only when each lies within tol of the other along its whole length. Among those pairs
    the assignment matches as many sources as possible, then keeps as many of them under their own id as possible,
    then takes the least total distance. Sources that share no chain of admissible pairs never compete, so each
    connected component of the admissible pairs is assigned on its own.

    Args:
        stored: The stored sources of one kind.
        fresh: The fresh features of the same kind as sources.
        tol: The same-object tolerance, m.

    Returns:
        Stored index -> fresh index of every matched pair.
    """
    if not stored or not fresh:
        return {}
    pairs = _near_pairs(stored=[x.line for x in stored], fresh=[x.line for x in fresh], tol=tol)
    dist = np.asarray([_line_distance(a=stored[i].line, b=fresh[j].line, step=tol / 2) for i, j in pairs.tolist()])
    admissible = dist <= tol
    pairs, dist = pairs[admissible], dist[admissible]
    same_id = np.asarray([stored[i].id == fresh[j].id for i, j in pairs.tolist()], dtype=bool)
    n = len(stored) + len(fresh)
    edges = (np.ones(len(pairs)), (pairs[:, 0], len(stored) + pairs[:, 1]))
    _, label = connected_components(csr_array(edges, shape=(n, n)), directed=False)
    component = label[pairs[:, 0]]
    out: dict[int, int] = {}
    for c in np.unique(component).tolist():
        edge = component == c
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

    Returns:
        The sources of the runs (slopes) and of the lifts.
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
        out[kind] = [match[k] if k in match else None for k in range(len(stored[kind]))]
    return out


def renamed(*, source: Source, fresh: list[Source], at: int | None) -> Source:
    """A source under the id of its fresh feature, its imported line kept as the evidence; unmatched, it is unchanged.

    Args:
        source: The stored source.
        fresh: The fresh features of its kind.
        at: The index of its fresh feature; None where none matched.

    Returns:
        The source under its current id.
    """
    if at is None:
        return source
    return Source(id=fresh[at].id, line=source.line)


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


def merged_area(*, old: AreaData, new: AreaData) -> AreaData:
    """An unassigned cell loaded again for another resort: its features so far plus the new ones.

    The browser brings only a cell's features near the loaded resorts, so one cell can arrive in several parts.
    """
    have = known_features(areas=[old])
    runs = tuple(r for r in new.runs if run_identity(run=r) not in have)
    lifts = tuple(x for x in new.lifts if lift_identity(lift=x) not in have)
    return AreaData(
        id=old.id,
        name=old.name,
        bbox=old.bbox,
        lifts=old.lifts + lifts,
        runs=old.runs + runs,
        excluded=tuple(sorted(set(old.excluded) | set(new.excluded))),
    )


def known_features(*, areas: list[AreaData]) -> frozenset[Identity]:
    """Every feature identity the given (already loaded) areas hold."""
    runs, lifts = unique_features(areas=areas)
    return frozenset([run_identity(run=r) for r in runs] + [lift_identity(lift=x) for x in lifts])


def _new_node(*, b: Builder, lonlat: F64, window: DemWindow) -> str:
    z = _z(window=window, lonlat=lonlat[None, :], what="a junction")
    return b.new_node(lon=float(lonlat[0]), lat=float(lonlat[1]), z=float(z[0]))


def _end_nodes(*, b: Builder, new: list[Piece], window: DemWindow, merge_m: float) -> list[tuple[str, str]]:
    """The start and end node of every new piece: its mapped ends clustered with each other and the existing nodes.

    A cluster with an existing node is that node; one with a lift station sits on the station; any other sits at the
    component-wise median of its ends.
    """
    existing = sorted(b.nodes)
    ends = np.vstack([p.lonlat[[0, -1]] for p in new])
    lonlat = np.vstack([np.asarray([b.nodes[n].lonlat for n in existing], dtype=np.float64).reshape(-1, 2), ends])
    owner = np.concatenate([np.full(len(existing), -1), np.repeat(np.arange(len(new)), 2)]).astype(np.intp)
    station = np.concatenate(
        [np.zeros(len(existing), dtype=np.bool_), np.repeat([p.kind == Kind.LIFT for p in new], 2)]
    )
    root = end_clusters(lonlat=lonlat, owner=owner, anchor=station | (owner < 0), radius=merge_m)
    node_of: dict[int, str] = {}
    for r in np.unique(root).tolist():
        members = np.flatnonzero(root == r)
        old = members[members < len(existing)]
        at = members[station[members]]
        if old.size:
            node_of[r] = existing[int(old[0])]
        elif at.size:
            node_of[r] = _new_node(b=b, lonlat=lonlat[at[0]], window=window)  # the station's exact place
        elif not at.size:
            node_of[r] = _new_node(b=b, lonlat=np.median(lonlat[members], axis=0), window=window)
        else:
            msg = "unreachable: a cluster holds an existing node, a station or neither"
            raise ValueError(msg)
    first = len(existing)
    return [(node_of[int(root[first + 2 * k])], node_of[int(root[first + 2 * k + 1])]) for k in range(len(new))]


def _add_piece(*, b: Builder, p: Piece, start: str, end: str, window: DemWindow) -> None:
    """Add one new piece between its end nodes: a run as a slope on the terrain, a lift as a real lift.

    Its source keeps the imported line apart from the design geometry, which later edits change.
    """
    source = Source(id=p.source_id, line=p.lonlat.copy())
    if p.kind == Kind.SLOPE:
        z = _z(window=window, lonlat=p.lonlat, what=f"run {p.source_id}")
        sid = b.new_slope_id()
        b.slopes[sid] = Slope(
            id=sid,
            name=p.name,
            source=source,
            nodes=(start, end),
            breaks=(0, len(p.lonlat) - 1),
            coords=np.column_stack([p.lonlat, z]),
            sketch=p.lonlat.copy(),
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
            source=source,
            lift_type=lift_type,
            origin=LiftOrigin.REAL,
            bottom=start,
            top=end,
            capacity=p.capacity,
            occupancy=p.occupancy,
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
        if not a.id.startswith("cell:") and a.id not in b.resort_ids:
            b.resort_ids.append(a.id)
    every_run, every_lift = unique_features(areas=load.loaded + load.areas)
    gone, deleted = _deletions(
        deleted=model.deleted, runs=every_run, lifts=every_lift, tol=same_object_tol(rules=rules)
    )
    b.deleted = list(deleted)
    # A feature an already loaded area holds is in the design already, as it is or as the user changed or deleted it.
    skip = known_features(areas=load.loaded) | gone
    runs, lifts = unique_features(areas=load.areas)
    new = pieces(
        runs=[r for r in runs if run_identity(run=r) not in skip],
        lifts=[x for x in lifts if lift_identity(lift=x) not in skip],
        window=window,
        rules=rules,
        progress=progress,
    )
    if not new:
        return b.done()
    ends = _end_nodes(b=b, new=new, window=window, merge_m=rules.hubs.merge_m)
    for p, (start, end) in zip(new, ends, strict=True):
        _add_piece(b=b, p=p, start=start, end=end, window=window)
    return b.done()
