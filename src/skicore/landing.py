# Copyright (c) 2026 Michael Medek
"""Where a point lands on the design: the terrain under it, and the node a slope line splits at beside it.

Drags, placed stations, sketch ends and imported ends land alike: within the merge distance of a slope's line on that
line, split there by a shared node.
"""

from dataclasses import dataclass, replace
from typing import assert_never

import numpy as np

from skicore.constants import COORD_STEP_M
from skicore.errors import ContractError
from skicore.geo import F64, frame_for, project_onto_segments
from skicore.glide import AT_REST, push_head
from skicore.junctions import crossings, runs_of, search_of, starts
from skicore.model import Builder, Model, Node, Slope
from skicore.polyline import cumulative_length, measure, points_at, points_to_polyline, resample
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation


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


def _landing(*, slope: Slope, at: F64) -> tuple[F64, float, F64]:
    """The point of the slope's line a point beside it lands on, its projection onto the nearest segment, lon and lat.

    Returns:
        The landing point, its arc length along the line, m, and the arc length at every vertex of the line.
    """
    frame = frame_for(lonlat=slope.coords[:, :2])
    line = frame.xy_of(lonlat=slope.coords[:, :2])
    p = frame.xy_of(lonlat=at[None, :])
    _, s_proj = points_to_polyline(points_xy=p, line_xy=line)
    cum = cumulative_length(xy=line)
    foot = points_at(xy=line, arc=cum, at=s_proj)
    return frame.lonlat_of(xy=foot)[0], float(s_proj[0]), cum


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
        gaps = np.minimum.reduceat(d, starts(counts=segs))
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
    foot, s_at, cum = _landing(slope=s, at=at)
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


def push_at_rest(*, slope: Slope, window: DemWindow, rules: Rules) -> float:
    """How far a skier who starts the slope at rest has to push along it, m."""
    frame = frame_for(lonlat=slope.coords[:, :2])
    xy = resample(xy=frame.xy_of(lonlat=slope.coords[:, :2]), step=rules.calibration.grid_route_m)
    m = measure(window=window, frame=frame, xy=xy, gradient_h=rules.calibration.learn_gradient_m)
    return push_head(m=m, entry_head=AT_REST)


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
    return line_through(model=first.model, slope_id=b.id, node_id=first.new_id, window=window)


def line_through(*, model: Model, slope_id: str, node_id: str, window: DemWindow) -> Model:
    """The design with a slope's line led through a node beside it, which becomes a chain node of the slope there.

    The line's vertex at the node's foot moves onto the node; where that vertex holds a chain node of the slope already,
    the two are one place and merge into the node, since no walk joins two nodes neither of which is a station.

    Args:
        model: The design.
        slope_id: The slope, which does not hold the node.
        node_id: The node.
        window: The loaded DEM window a new vertex stands on.
    """
    node = model.nodes[node_id]
    line, k = _vertex_at(slope=model.slopes[slope_id], at=node.lonlat, window=window)
    held = k in line.breaks
    if held:
        return _one_node(model=model, old=line.nodes[line.breaks.index(k)], new=node)
    elif not held:
        coords = line.coords.copy()
        coords[k, :] = (node.lon, node.lat, node.z)  # the vertex is the shared node itself, not its foot a hair off
        return _split_by(b=Builder.of(model=model), slope=(replace(line, coords=coords), k), nid=node.id).model
    else:
        assert_never(held)


def _one_node(*, model: Model, old: str, new: Node) -> Model:
    """The design with a node at the place of another merged into it; the same node leaves it as it is."""
    same = old == new.id
    if same:
        return model
    elif not same:
        b = Builder.of(model=model)
        b.slopes.update({k: _renamed_in(slope=x, old=old, new=new) for k, x in model.slopes.items() if old in x.nodes})
        b.lifts.update(
            {
                k: replace(x, bottom=_ref(ref=x.bottom, old=old, new=new.id), top=_ref(ref=x.top, old=old, new=new.id))
                for k, x in model.lifts.items()
                if old in {x.bottom, x.top}
            }
        )
        del b.nodes[old]
        return b.done()
    else:
        assert_never(same)


def _renamed_in(*, slope: Slope, old: str, new: Node) -> Slope:
    """A slope holding a node instead of another, its vertex there on the node, and at an end its sketch end too."""
    i = slope.nodes.index(old)
    coords, sketch = slope.coords.copy(), slope.sketch.copy()
    coords[slope.breaks[i], :] = (new.lon, new.lat, new.z)
    sketch[[k for k, j in ((0, 0), (-1, len(slope.nodes) - 1)) if j == i], :] = (new.lon, new.lat)
    nodes = tuple(_ref(ref=n, old=old, new=new.id) for n in slope.nodes)
    return replace(slope, nodes=nodes, coords=coords, sketch=sketch)


def _ref(*, ref: str, old: str, new: str) -> str:
    """A node reference with one node replaced by another."""
    if ref == old:
        return new
    elif ref != old:
        return ref
    else:
        msg = "unreachable: a reference is the node or not"
        raise ValueError(msg)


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
    foot, s_at, cum = _landing(slope=slope, at=at)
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
