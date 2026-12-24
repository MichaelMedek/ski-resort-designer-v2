# Copyright (c) 2026 Michael Medek
"""Where a point lands on the design: the terrain under it, and the node a slope line splits at beside it.

Drags, placed stations, sketch ends and imported ends land alike: within the merge distance of a slope's line on that
line, split there by a shared node.
"""

from collections import Counter
from dataclasses import dataclass, replace
from operator import itemgetter
from typing import assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.constants import COORD_STEP_M, GLIDE_FRICTION
from skicore.errors import ContractError
from skicore.geo import F64, frame_for, pair_distance, project_onto_segments
from skicore.glide import AT_REST, push_head
from skicore.junctions import crossings, runs_of, search_of
from skicore.model import Builder, Model, Node, Slope
from skicore.polyline import cumulative_length, measure, points_at, points_to_polyline, resample
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation
from skicore.walks import Pairs, walk_directions


@dataclass(frozen=True, eq=False)
class EditResult:
    """The edited model and the object or node the edit created or moved."""

    model: Model
    new_id: str  # the created or moved object or node
    detached: tuple[str, ...]  # slopes that could not follow a node move and kept their geometry


def points_z(*, window: DemWindow, lonlat: F64) -> F64 | None:
    """The elevations of user points, or None where the terrain has no value under any of them.

    Args:
        window: The loaded DEM window.
        lonlat: (n, 2) lon, lat.
    """
    z = elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1])
    known = bool(np.isfinite(z).all())
    if known:
        return z
    elif not known:
        return None
    else:
        assert_never(known)


def point_z(*, window: DemWindow, lonlat: F64) -> float | None:
    """The elevation of one user point, or None where the terrain has no value there (no-data or beyond coverage)."""
    z = points_z(window=window, lonlat=lonlat[None, :])
    if z is None:
        return None
    elif isinstance(z, np.ndarray):
        return z.item(0)
    else:
        assert_never(z)


def _landing(*, slope: Slope, at: F64) -> tuple[F64, float]:
    """The point of the slope's line a point beside it lands on, its projection onto the nearest segment, lon and lat.

    Returns:
        The landing point and its arc length along the line, m.
    """
    frame = frame_for(lonlat=slope.coords[:, :2])
    line = frame.xy_of(lonlat=slope.coords[:, :2])
    p = frame.xy_of(lonlat=at[None, :])
    _, s_proj = points_to_polyline(points_xy=p, line_xy=line)
    cum = cumulative_length(xy=line)
    foot = points_at(xy=line, arc=cum, at=s_proj)
    return frame.lonlat_of(xy=foot)[0], float(s_proj[0])


def nearest_slope(*, model: Model, lonlat: F64, within: float, besides: frozenset[str]) -> str | None:
    """The slope whose line passes nearest a point within the distance, other than those through given nodes.

    The distance is to the nearest point of the line's segments, the point a node dropped there lands on, so a node
    that lands on the slope never moves farther than the distance from where it was dropped.

    Args:
        model: The design.
        lonlat: The point, lon and lat.
        within: The largest distance, m.
        besides: Nodes whose slopes are never returned (the one being moved runs along its own slopes).

    Returns:
        The slope, of equal distances the first by id; None when no other slope passes within the distance.
    """
    others = [s for _, s in sorted(model.slopes.items()) if not besides & set(s.nodes)]
    if not others:
        return None
    elif others:
        frame = frame_for(lonlat=lonlat[None, :])
        p = frame.xy_of(lonlat=lonlat[None, :])
        # Every line's segments in one projection, then each line's nearest: one pass however many slopes there are.
        xy = frame.xy_of(lonlat=np.vstack([s.coords[:, :2] for s in others]))
        segs = np.asarray([len(s.coords) - 1 for s in others], dtype=np.intp)
        inner = np.ones(len(xy) - 1, dtype=np.bool_)
        inner[np.cumsum(segs + 1)[:-1] - 1] = False  # no segment joins one line's last vertex to the next one's first
        d, _, _ = project_onto_segments(points_xy=p, a=xy[:-1][inner], b=xy[1:][inner])
        gaps = np.minimum.reduceat(d, np.cumsum(segs) - segs)
        k = int(np.argmin(gaps))
        near = gaps.item(k) <= within
        if near:
            return others[k].id
        elif not near:
            return None
        else:
            assert_never(near)
    else:
        msg = "unreachable: there are other slopes or none"
        raise ValueError(msg)


def insert_node(*, model: Model, slope_id: str, at: F64, merge_m: float, window: DemWindow) -> EditResult:
    """Project the point onto the slope's nearest segment and split there by a new node, or land on a chain node.

    A node closer than the merge distance to another is the same node, so a landing point within it along the line of
    a chain node is that node and the design stays as it is. Elsewhere the landing point becomes a vertex of the line,
    on the terrain, unless it is one already.

    Args:
        model: The design.
        slope_id: The slope to split.
        at: The clicked or dropped point, lon/lat.
        merge_m: The learned merge distance: a node closer to another is the same node.
        window: The loaded DEM window the new vertex stands on.
    """
    s = model.slopes[slope_id]
    cum = cumulative_length(xy=frame_for(lonlat=s.coords[:, :2]).xy_of(lonlat=s.coords[:, :2]))
    foot, s_at = _landing(slope=s, at=at)
    gaps = np.abs(cum[list(s.breaks)] - s_at)
    nearest = int(np.argmin(gaps))
    on_node = gaps.item(nearest) <= merge_m
    if on_node:
        return EditResult(model=model, new_id=s.nodes[nearest], detached=())
    elif not on_node:
        return _split_at(model=model, slope=_with_vertex(slope=s, foot=foot, s_at=s_at, cum=cum, window=window))
    else:
        assert_never(on_node)


def _with_vertex(*, slope: Slope, foot: F64, s_at: float, cum: F64, window: DemWindow) -> tuple[Slope, int]:
    """The slope with its landing point as a line vertex, and that vertex's index; a vertex already there is kept.

    Raises:
        ContractError: The terrain under the slope's own line is missing.
    """
    near = int(np.argmin(np.abs(cum - s_at)))
    # A vertex within the coordinate step, the finest place the data resolves, is the landing point itself: a vertex
    # beside it would make a segment of no length.
    at_vertex = bool(abs(cum.item(near) - s_at) <= COORD_STEP_M)
    k = int(np.searchsorted(cum, s_at))
    if at_vertex:
        return slope, near
    elif not at_vertex:
        z = point_z(window=window, lonlat=foot)
        if z is None:
            msg = f"slope {slope.id}: no terrain under its own line at {foot.tolist()}"
            raise ContractError(msg)
        elif isinstance(z, float):
            row = np.asarray([[foot.item(0), foot.item(1), z]], dtype=np.float64)
            coords = np.vstack([slope.coords[:k], row, slope.coords[k:]])
            breaks = tuple(b + int(b >= k) for b in slope.breaks)
            return replace(slope, coords=coords, breaks=breaks), k
        else:
            assert_never(z)
    else:
        assert_never(at_vertex)


def _split_at(*, model: Model, slope: tuple[Slope, int]) -> EditResult:
    """The slope split at its line vertex k by a new node there."""
    s, k = slope
    b = Builder.of(model=model)
    nid = b.new_node(lon=float(s.coords[k, 0]), lat=float(s.coords[k, 1]), z=float(s.coords[k, 2]))
    return _split_by(b=b, slope=slope, nid=nid)


def ends_on_slopes(*, model: Model, window: DemWindow, rules: Rules) -> Model:
    """Every free slope end that a walk joins downhill to another slope's line made a node of that line.

    Owner rule: where the walk rules take a skier from a run's end down to another slope's line, or from that line
    down to a run's start, within the longest walk, the run reaches the line instead: it is extended along the walk to
    the foot on the line, a chain node both slopes hold, so a drag moves both. A flat or uphill walk stays a walk, and
    an end that a lift station or a second slope holds stays where it is.

    Args:
        model: The design.
        window: The loaded DEM window the new nodes stand on.
        rules: The network scales and the class grades of the walk rules.

    Returns:
        The design with those ends on the slopes beside them.
    """
    stations = {n for x in model.lifts.values() for n in (x.bottom, x.top)}
    uses = Counter(n for x in model.slopes.values() for n in x.nodes)
    ends = [
        (sid, last)
        for sid, x in sorted(model.slopes.items())
        for last in (False, True)
        if uses[_end(slope=x, last=last)] == 1 and _end(slope=x, last=last) not in stations
    ]
    out = model
    for sid, last in ends:
        end = _end(slope=out.slopes[sid], last=last)
        free = sum(end in x.nodes for x in out.slopes.values()) == 1  # an earlier end may have landed on it since
        if free:
            out = _end_on_slope(model=out, slope_id=sid, last=last, window=window, rules=rules)
        elif not free:
            pass  # the end is a junction now, which the other slope holds too
        else:
            assert_never(free)
    return out


def _end(*, slope: Slope, last: bool) -> str:
    """A slope's first or last chain node."""
    return slope.nodes[-int(last)]


def _end_on_slope(*, model: Model, slope_id: str, last: bool, window: DemWindow, rules: Rules) -> Model:
    """One free end extended down to, or up from, the nearest other slope line a walk joins downhill, if any."""
    slope = model.slopes[slope_id]
    node = model.nodes[_end(slope=slope, last=last)]
    target = _downhill_place(model=model, node=node, leaves=last, window=window, rules=rules)
    if target is None:
        return model
    elif isinstance(target, tuple):
        other_id, at = target
        split = insert_node(model=model, slope_id=other_id, at=at, merge_m=rules.hubs.merge_m, window=window)
        return _extended(
            model=split.model, slope_id=slope_id, last=last, ends=(node.id, split.new_id), on=(window, rules)
        )
    else:
        assert_never(target)


def _downhill_place(
    *, model: Model, node: Node, leaves: bool, window: DemWindow, rules: Rules
) -> tuple[str, F64] | None:
    """The nearest place on another slope's line that the walk rules join to a free end downhill, if any.

    Beyond the merge distance and within the longest walk: from the end down to it where the run leaves the end, else
    from it down to the end.
    """
    best = _lines_beside(model=model, node=node, rules=rules)
    ll = np.asarray([b[2] for b in best], dtype=np.float64).reshape(-1, 2)
    z = elevation(window=window, lon=ll[:, 0], lat=ll[:, 1])
    n = len(best)
    pairs = Pairs(
        i=np.zeros(n, dtype=np.intp),
        j=np.arange(1, n + 1, dtype=np.intp),
        d=np.asarray([b[0] for b in best], dtype=np.float64),
        transfer=np.zeros(n, dtype=np.bool_),
    )
    lonlat = np.vstack((node.lonlat[None, :], ll))
    walks = walk_directions(pairs=pairs, lonlat=lonlat, z=np.concatenate(([node.z], z)), window=window, rules=rules)
    eps = rules.hubs.level_eps_m
    # The skier glides the extension from rest: friction takes no more head over its length than it drops (Glide).
    glides = GLIDE_FRICTION * pairs.d <= np.abs(node.z - z) + eps
    down = _leaving(leaves=leaves, out=walks.ij & (z < node.z - eps), into=walks.ji & (z > node.z + eps)) & glides
    hits = np.flatnonzero(down)
    found = bool(hits.size)
    if found:
        k = hits.item(0)
        return best[k][1], ll[k, :]
    elif not found:
        return None
    else:
        assert_never(found)


def _lines_beside(*, model: Model, node: Node, rules: Rules) -> list[tuple[float, str, F64]]:
    """Every other slope line nearest a node, beyond the merge distance and within the longest walk, nearest first."""
    hubs = rules.hubs
    frame = frame_for(lonlat=node.lonlat[None, :])
    p = frame.xy_of(lonlat=node.lonlat[None, :])[0, :]
    best: list[tuple[float, str, F64]] = []
    for x in (y for y in model.slopes.values() if node.id not in y.nodes):
        xy = frame.xy_of(lonlat=x.coords[:, :2])
        d, t, _ = project_onto_segments(points_xy=p[None, :], a=xy[:-1], b=xy[1:])
        k = int(np.argmin(d))
        foot = frame.lonlat_of(xy=(xy[k] + t.item(k) * (xy[k + 1] - xy[k]))[None, :])[0, :]
        best += [(float(d.item(k)), x.id, foot)] * int(hubs.merge_m < float(d.item(k)) <= hubs.walk_m)
    best.sort(key=itemgetter(0))
    return best


def _leaving(*, leaves: bool, out: NDArray[np.bool_], into: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The walks that join an end downhill: away from a run's last node, towards its first."""
    if leaves:
        return out
    elif not leaves:
        return into
    else:
        assert_never(leaves)


def _extended(*, model: Model, slope_id: str, last: bool, ends: tuple[str, str], on: tuple[DemWindow, Rules]) -> Model:
    """A slope whose free end node is replaced by a node on another slope, a segment along the walk to it added.

    Only a slope a skier then glides down from rest is extended (Glide); otherwise the walk stays.
    """
    old, new = ends
    slope = model.slopes[slope_id]
    node = model.nodes[new]
    row = np.asarray([[node.lon, node.lat, node.z]], dtype=np.float64)
    # A node the slope holds already, or one at its own end, would join the slope to itself.
    own = new in slope.nodes or pair_distance(a=row[:, :2], b=model.nodes[old].lonlat[None, :]).item(0) <= COORD_STEP_M
    if own:
        return model
    elif not own:
        walk = _walk_line(a=model.nodes[old], b=node, on=on)
        longer = _with_end(slope=slope, last=last, row=_toward(rows=walk, last=last), nid=new)
        return _if_glides(model=model, slope=longer, old=old, on=on)
    else:
        assert_never(own)


def _if_glides(*, model: Model, slope: Slope, old: str, on: tuple[DemWindow, Rules]) -> Model:
    """The design with the extended slope where a skier glides it from rest, the old end node gone; else as it was."""
    window, rules = on
    glides = push_at_rest(slope=slope, window=window, rules=rules) <= rules.hubs.level_eps_m
    if glides:
        b = Builder.of(model=model)
        b.slopes[slope.id] = slope
        del b.nodes[old]
        return b.done()
    elif not glides:
        return model
    else:
        assert_never(glides)


def push_at_rest(*, slope: Slope, window: DemWindow, rules: Rules) -> float:
    """How far a skier who starts the slope at rest has to push along it, m."""
    frame = frame_for(lonlat=slope.coords[:, :2])
    xy = resample(xy=frame.xy_of(lonlat=slope.coords[:, :2]), step=rules.calibration.grid_route_m)
    m = measure(window=window, frame=frame, xy=xy, gradient_h=rules.calibration.learn_gradient_m)
    return push_head(m=m, entry_head=AT_REST)


def _walk_line(*, a: Node, b: Node, on: tuple[DemWindow, Rules]) -> F64:
    """The line of the walk from a node to another, at the routing step on the terrain, without its first vertex."""
    window, rules = on
    frame = frame_for(lonlat=a.lonlat[None, :])
    xy = resample(xy=frame.xy_of(lonlat=np.vstack((a.lonlat, b.lonlat))), step=rules.calibration.grid_route_m)[1:]
    ll = frame.lonlat_of(xy=xy)
    ll[-1, :] = b.lonlat
    z = elevation(window=window, lon=ll[:, 0], lat=ll[:, 1])
    z[-1] = b.z
    return np.column_stack((ll, z))


def _toward(*, rows: F64, last: bool) -> F64:
    """The walk vertices in the slope's direction: from its old end on for a last end, else towards it."""
    if last:
        return rows
    elif not last:
        return rows[::-1]
    else:
        assert_never(last)


def _with_end(*, slope: Slope, last: bool, row: F64, nid: str) -> Slope:
    """The slope with new vertices beyond its last (or before its first) vertex, the outermost a node, its new end."""
    if last:
        return replace(
            slope,
            nodes=(*slope.nodes[:-1], nid),
            breaks=(*slope.breaks[:-1], len(slope.coords) + len(row) - 1),
            coords=np.vstack((slope.coords, row)),
            sketch=np.vstack((slope.sketch, row[-1:, :2])),
        )
    elif not last:
        return replace(
            slope,
            nodes=(nid, *slope.nodes[1:]),
            breaks=(0, *(k + len(row) for k in slope.breaks[1:])),
            coords=np.vstack((row, slope.coords)),
            sketch=np.vstack((row[:1, :2], slope.sketch)),
        )
    else:
        assert_never(last)


def shared_crossings(*, model: Model, window: DemWindow, spacing: float) -> Model:
    """Every place where two slopes cross between their chain nodes made one node both slopes share.

    Owner rule: slopes that cross share a node there, as the resort graph joins them; lifts pass above and share none.

    Args:
        model: The design.
        window: The loaded DEM window the crossing nodes stand on.
        spacing: The sample spacing of the crossing search, the routing step, m.

    Returns:
        The design with a shared node at each crossing.
    """
    # A node at one crossing sets the other slope's vertex on it, a hair off its line, which can make a new touch next
    # to it: the crossings are joined again until none is left, so joining a design once more changes nothing.
    out, joined = _crossings_joined(model=model, window=window, spacing=spacing)
    while joined:
        out, joined = _crossings_joined(model=out, window=window, spacing=spacing)
    return out


def _crossings_joined(*, model: Model, window: DemWindow, spacing: float) -> tuple[Model, bool]:
    """The design with a shared node at every crossing found in it, and whether it had any."""
    ids = sorted(model.nodes)
    runs = runs_of(model=model, index={n: k for k, n in enumerate(ids)})
    cross = crossings(search=search_of(runs=runs, nodes=model.lonlats(ids=ids)), spacing=spacing)
    out = model
    for k in range(cross.on_a.run.size):
        pair = (runs.ids[cross.on_a.run.item(k)], runs.ids[cross.on_b.run.item(k)])
        out = _crossed(model=out, slopes=pair, at=cross.on_a.lonlat[k, :], window=window)
    return out, bool(cross.on_a.run.size)


def _crossed(*, model: Model, slopes: tuple[str, str], at: F64, window: DemWindow) -> Model:
    """Two slopes joined at their crossing by one node there: a chain node either holds at that vertex, else a new one.

    A crossing on a chain vertex is that node, so no second node lands on one vertex and no segment has zero length.
    """
    a, b = (model.slopes[sid] for sid in slopes)
    line_a, ka = _vertex_at(slope=a, at=at, window=window)
    first = _node_on(model=model, slope=(line_a, ka))
    node = first.model.nodes[first.new_id]
    line_b, kb = _vertex_at(slope=first.model.slopes[b.id], at=node.lonlat, window=window)
    held = kb in line_b.breaks
    if held:
        return first.model  # the other slope has its own node there; a walk of no length joins the two
    elif not held:
        coords = line_b.coords.copy()
        coords[kb, :] = (node.lon, node.lat, node.z)  # the vertex is the shared node itself, not its foot a hair off
        return _split_by(b=Builder.of(model=first.model), slope=(replace(line_b, coords=coords), kb), nid=node.id).model
    else:
        assert_never(held)


def _node_on(*, model: Model, slope: tuple[Slope, int]) -> EditResult:
    """The node at a slope's vertex: its chain node there, or a new node splitting it there."""
    line, k = slope
    held = k in line.breaks
    if held:
        return EditResult(model=model, new_id=line.nodes[line.breaks.index(k)], detached=())
    elif not held:
        return _split_at(model=model, slope=slope)
    else:
        assert_never(held)


def _vertex_at(*, slope: Slope, at: F64, window: DemWindow) -> tuple[Slope, int]:
    """The slope with the foot of a point on its line as a vertex, and that vertex's index."""
    cum = cumulative_length(xy=frame_for(lonlat=slope.coords[:, :2]).xy_of(lonlat=slope.coords[:, :2]))
    foot, s_at = _landing(slope=slope, at=at)
    return _with_vertex(slope=slope, foot=foot, s_at=s_at, cum=cum, window=window)


def _split_by(*, b: Builder, slope: tuple[Slope, int], nid: str) -> EditResult:
    """The slope split at its line vertex k by a node of the builder; a vertex holding a chain node is a broken caller.

    Raises:
        ContractError: The vertex holds a chain node already, which would repeat it as a segment of no length.
    """
    s, k = slope
    held = k in s.breaks
    if held:
        msg = f"slope {s.id}: vertex {k} holds a chain node already"
        raise ContractError(msg)
    elif not held:
        j = int(np.searchsorted(np.asarray(s.breaks), k))
        b.slopes[s.id] = Slope(
            id=s.id,
            name=s.name,
            placeholder=s.placeholder,
            source=s.source,
            nodes=(*s.nodes[:j], nid, *s.nodes[j:]),
            breaks=tuple(sorted([*s.breaks, k])),
            coords=s.coords,
            sketch=s.sketch,
            difficulty=s.difficulty,  # a node on the line changes no geometry
        )
        return EditResult(model=b.done(), new_id=nid, detached=())
    else:
        assert_never(held)
