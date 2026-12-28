# Copyright (c) 2026 Michael Medek
"""Where a point lands on the design: the terrain under it, and the node a slope line splits at beside it.

Drags, placed stations, sketch ends and imported ends land alike: within the merge distance of a slope's line on that
line, split there by a shared node.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final, assert_never
from weakref import WeakKeyDictionary

import numpy as np

from skicore.constants import COORD_STEP_M, METRES_PER_DEG
from skicore.errors import ContractError
from skicore.geo import F64, content_key, frame_for, pair_distance, project_onto_segments
from skicore.glide import AT_REST, push_head
from skicore.junctions import Approaches, approaches, crossings, node_stops, runs_of, search_of, starts
from skicore.model import Builder, Lift, Model, Node, Slope, successor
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


@dataclass(frozen=True, eq=False)
class _SlopeBoxes:
    """A design's slope ids and slopes in id order with the (west, south, east, north) box of each line, lon and lat."""

    ids: tuple[str, ...]
    slopes: tuple[Slope, ...]
    boxes: F64  # (n, 4)


# Designs are immutable and every landing asks which slopes pass near a point, so each design's boxes are stacked once.
_DESIGN_BOXES: "WeakKeyDictionary[Model, _SlopeBoxes]" = WeakKeyDictionary()
_SLOPE_BOX: "WeakKeyDictionary[Slope, tuple[float, float, float, float]]" = WeakKeyDictionary()
# The designs stacked last, newest first: a landing changes a slope or two of a design at a time, so a design with the
# same slope ids starts from their boxes and reads only the slopes that changed.
_RECENT_BOXES: list[_SlopeBoxes] = []
# CHOICE architecture: the recent designs kept, the design a landing works on and the few it derived last.
RECENT_DESIGNS: Final = 4


def _slope_box(*, slope: Slope) -> tuple[float, float, float, float]:
    """The (west, south, east, north) box of a slope's line, read once per slope: slopes are immutable."""
    known = slope in _SLOPE_BOX
    if not known:
        ll = slope.coords[:, :2]
        lo, hi = np.min(ll, axis=0), np.max(ll, axis=0)
        _SLOPE_BOX[slope] = (lo.item(0), lo.item(1), hi.item(0), hi.item(1))
    elif known:
        pass  # read once per slope
    else:
        assert_never(known)
    return _SLOPE_BOX[slope]


def _design_boxes(*, model: Model) -> _SlopeBoxes:
    """The design's slopes in id order and their boxes."""
    known = model in _DESIGN_BOXES
    if not known:
        items = sorted(model.slopes.items())
        ids, slopes = tuple(k for k, _ in items), tuple(s for _, s in items)
        stacked = _SlopeBoxes(ids=ids, slopes=slopes, boxes=_stacked(ids=ids, slopes=slopes))
        _DESIGN_BOXES[model] = stacked
        _RECENT_BOXES.insert(0, stacked)
        del _RECENT_BOXES[RECENT_DESIGNS:]
    elif known:
        pass  # stacked once per design
    else:
        assert_never(known)
    return _DESIGN_BOXES[model]


def _stacked(*, ids: tuple[str, ...], slopes: tuple[Slope, ...]) -> F64:
    """The boxes of the slopes, from a recent design with the same slope ids where one exists."""
    like = [b for b in _RECENT_BOXES if b.ids == ids]
    if not like:
        return np.asarray([_slope_box(slope=s) for s in slopes], dtype=np.float64).reshape(-1, 4)
    elif like:
        base = like[0]
        changed = [k for k, (s, was) in enumerate(zip(slopes, base.slopes, strict=True)) if s is not was]
        boxes = base.boxes.copy()
        boxes[changed] = np.asarray([_slope_box(slope=slopes[k]) for k in changed], dtype=np.float64).reshape(-1, 4)
        return boxes
    else:
        msg = "unreachable: a recent design has the same slopes or none"
        raise ValueError(msg)


def _slopes_near(*, model: Model, lonlat: F64, reach: float) -> list[Slope]:
    """The design's slopes in id order whose box comes within a distance of the point in its own frame, m.

    A segment lies inside its line's box, so a line whose box stays farther than the distance in either axis passes no
    nearer; the coordinate step covers every rounding of the frame.
    """
    near = _design_boxes(model=model)
    lon, lat = lonlat.item(0), lonlat.item(1)
    d_lon = (reach + COORD_STEP_M) / frame_for(lonlat=lonlat[None, :]).kx
    d_lat = (reach + COORD_STEP_M) / METRES_PER_DEG
    b = near.boxes
    inside = (b[:, 0] <= lon + d_lon) & (b[:, 2] >= lon - d_lon) & (b[:, 1] <= lat + d_lat) & (b[:, 3] >= lat - d_lat)
    return [s for s, ok in zip(near.slopes, inside.tolist(), strict=True) if ok]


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
    others = [s for s in _slopes_near(model=model, lonlat=lonlat, reach=within) if not besides & set(s.nodes)]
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

    A landing point within the merge distance of a chain node along the line is that node and the design stays as it is;
    elsewhere it becomes a vertex of the line, on the terrain, unless it is one already.

    Args:
        model: The design.
        slope_id: The slope to split.
        at: The clicked or dropped point, lon/lat.
        merge_m: The learned merge distance: a node closer to another is the same node.
        window: The loaded DEM window the new vertex stands on.
    """
    landed = landing_vertex(model=model, slope_id=slope_id, at=at, merge_m=merge_m, window=window)
    if isinstance(landed, str):
        return EditResult(model=model, new_id=landed, detached=())
    elif isinstance(landed, tuple):
        return _split_at(model=model, slope=landed)
    else:
        assert_never(landed)


def landing_vertex(
    *, model: Model, slope_id: str, at: F64, merge_m: float, window: DemWindow
) -> str | tuple[Slope, int]:
    """Where a point lands on a slope's line: the chain node within the merge distance along it, or the vertex there.

    Args:
        model: The design.
        slope_id: The slope.
        at: The point, lon/lat.
        merge_m: The learned merge distance: a node closer to another is the same node.
        window: The loaded DEM window the new vertex stands on.

    Returns:
        The chain node's id, or the slope with the landing point as a vertex of its line and that vertex's index.
    """
    s = model.slopes[slope_id]
    foot, s_at, cum = _landing(slope=s, at=at)
    gaps = np.abs(cum[list(s.breaks)] - s_at)
    nearest = int(np.argmin(gaps))
    on_node = gaps.item(nearest) <= merge_m
    if on_node:
        return s.nodes[nearest]
    elif not on_node:
        return _with_vertex(slope=s, foot=foot, s_at=s_at, cum=cum, window=window)
    else:
        assert_never(on_node)


def _with_vertex(*, slope: Slope, foot: F64, s_at: float, cum: F64, window: DemWindow) -> tuple[Slope, int]:
    """The slope with its landing point as a line vertex, and that vertex's index; a vertex already there is kept.

    Raises:
        ContractError: The terrain under the slope's own line is missing.
    """
    # A vertex within the coordinate step, the finest place the data resolves, is the landing point itself: a vertex
    # beside it would make a segment of no length. A chain vertex there comes first, so no chain node gets a second
    # one a hair beside it, which a later merge of the two would turn into a segment from a node to itself.
    chain = np.asarray(slope.breaks, dtype=np.intp)
    held = int(chain[np.argmin(np.abs(cum[chain] - s_at))])
    near = int(np.argmin(np.abs(cum - s_at)))
    at_chain = bool(abs(cum.item(held) - s_at) <= COORD_STEP_M)
    at_vertex = bool(abs(cum.item(near) - s_at) <= COORD_STEP_M)
    k = int(np.searchsorted(cum, s_at))
    if at_chain:
        return slope, held
    elif at_vertex:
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
    """How far a skier who starts the slope at rest has to push along it, m.

    Landing weighs the same lines again for every end it lands, as new slopes of equal lines, so each line's push is
    kept by its content with the terrain window and the rules it was measured on.
    """
    held = window in _PUSH and _PUSH[window][0] is rules
    if not held:
        _PUSH[window] = (rules, {})
    elif held:
        pass  # pushes on this terrain with these rules are kept already
    else:
        assert_never(held)
    pushes = _PUSH[window][1]
    key = content_key(arrays=(slope.coords[:, :2],))
    known = key in pushes
    if not known:
        full = len(pushes) >= PUSH_MEMO_LINES
        if full:
            pushes.clear()
        elif not full:
            pass  # room for one more line
        else:
            assert_never(full)
        pushes[key] = _push_at_rest(slope=slope, window=window, rules=rules)
    elif known:
        pass  # measured on this terrain with these rules before
    else:
        assert_never(known)
    return pushes[key]


# The push at rest of each line on one terrain window by one rule set, by the line's content; the window is held
# weakly, so a replaced window leaves memory with its pushes.
_PUSH: "WeakKeyDictionary[DemWindow, tuple[Rules, dict[bytes, float]]]" = WeakKeyDictionary()
# CHOICE architecture: the most lines whose push the memo keeps, far beyond the lines one lasso lands on, so a long
# session's memo stays a few megabytes; a full memo starts anew.
PUSH_MEMO_LINES: Final = 1 << 16


def _push_at_rest(*, slope: Slope, window: DemWindow, rules: Rules) -> float:
    """How far a skier who starts the slope at rest has to push along it, measured on its line, m."""
    frame = frame_for(lonlat=slope.coords[:, :2])
    xy = resample(xy=frame.xy_of(lonlat=slope.coords[:, :2]), step=rules.calibration.grid_route_m)
    m = measure(window=window, frame=frame, xy=xy, gradient_h=rules.calibration.learn_gradient_m)
    return push_head(m=m, entry_head=AT_REST)


def shared_crossings(*, model: Model, window: DemWindow, spacing: float, merge_m: float) -> Model:
    """Every place where two slopes meet between their chain nodes made one node both slopes share.

    Owner rule: slopes that meet share a node, where they cross or touch and once on every stretch along which they
    pass within the merge distance of each other sharing none; lifts pass above and share none.

    Args:
        model: The design.
        window: The loaded DEM window the meeting nodes stand on.
        spacing: The sample spacing of the meeting search, the routing step, m.
        merge_m: The learned merge distance: a meeting within it of a node is that node.
    """
    # A node at one meeting sets the other slope's vertex on it, off its line, which can make a new touch next to it:
    # the meetings are joined again until a pass changes nothing, so joining once more changes nothing.
    out, joined = _crossings_joined(model=model, window=window, search=(spacing, merge_m))
    while joined:
        out, joined = _crossings_joined(model=out, window=window, search=(spacing, merge_m))
    return out


def _crossings_joined(*, model: Model, window: DemWindow, search: tuple[float, float]) -> tuple[Model, bool]:
    """The design with a shared node at every crossing found in it, else at every near meeting, and whether it changed.

    A meeting a hair beside a node both slopes share already is that node and changes nothing, so the joins stop. The
    near meetings are sought only once no crossing is left, as a crossing's node joins the stretch around it.
    """
    spacing, merge_m = search
    ids = sorted(model.nodes)
    runs = runs_of(model=model, index={n: k for k, n in enumerate(ids)})
    found = search_of(runs=runs, nodes=model.lonlats(ids=ids))
    stops = node_stops(search=found, merge_m=merge_m)
    cross = crossings(search=found, spacing=spacing, stops=stops, merge_m=merge_m)
    out = model
    for k in range(cross.on_a.run.size):
        pair = (runs.ids[cross.on_a.run.item(k)], runs.ids[cross.on_b.run.item(k)])
        out = _crossed(model=out, slopes=pair, at=cross.on_a.lonlat[k, :], window=window)
    settled = out is model
    if not settled:
        return out, True
    elif settled:
        near = approaches(search=found, spacing=spacing, stops=stops, merge_m=merge_m)
        out = _approached(model=model, near=near, names=(runs.ids, tuple(ids)), on=(window, merge_m))
        return out, out is not model
    else:
        assert_never(settled)


def _approached(
    *, model: Model, near: Approaches, names: tuple[tuple[str, ...], tuple[str, ...]], on: tuple[DemWindow, float]
) -> Model:
    """The design with both slopes of every near meeting led through one node: one either holds there, else a new one.

    The meetings are found once for many joins, so one within the merge distance of a node an earlier join used waits
    for the next pass, which sees that node: no second node arises beside it.

    Args:
        model: The design.
        near: The near meetings.
        names: The slope id of every run index, and the node id of every node index.
        on: The loaded DEM window a new node and new vertices stand on, and the learned merge distance, m.
    """
    slope_ids, node_ids = names
    meetings = [
        (tuple(slope_ids[r] for r in near.node_runs[k].tolist()), node_ids[near.node.item(k)])
        for k in range(near.node.size)
    ] + [(tuple(slope_ids[r] for r in near.mid_runs[k].tolist()), near.mid[k, :]) for k in range(near.mid.shape[0])]
    out, used = model, np.zeros((0, 2))
    for pair, at in meetings:
        waits = _waits(model=out, at=at, used=used, merge_m=on[1])
        if waits:
            pass  # the next pass meets the two beside the node joined here
        elif not waits:
            was, place = out, _place(model=out, at=at)
            out = _met(model=out, slopes=(pair[0], pair[1]), at=at, window=on[0])
            joined = out is not was
            if joined:
                used = np.vstack((used, place))
            elif not joined:
                pass  # the two each hold a node of their own there, which joins nothing new beside it
            else:
                assert_never(joined)
        else:
            assert_never(waits)
    return out


def _waits(*, model: Model, at: str | F64, used: F64, merge_m: float) -> bool:
    """Whether a near meeting waits for the next pass: its node merged away, or it lies beside a node used already.

    Args:
        model: The design so far.
        at: The node of the meeting, or its place midway.
        used: (n, 2) the nodes this pass joined slopes at so far, lon/lat.
        merge_m: The learned merge distance, m.
    """
    gone = isinstance(at, str) and at not in model.nodes
    if gone:
        return True
    elif not gone:
        place = np.broadcast_to(_place(model=model, at=at), used.shape)
        return bool(np.any(pair_distance(a=place, b=used) <= merge_m))
    else:
        assert_never(gone)


def _place(*, model: Model, at: str | F64) -> F64:
    """Where a near meeting joins: its node, or its place midway."""
    if isinstance(at, str):
        return model.nodes[at].lonlat
    elif isinstance(at, np.ndarray):
        return at
    else:
        assert_never(at)


def _met(*, model: Model, slopes: tuple[str, str], at: str | F64, window: DemWindow) -> Model:
    """The design with both slopes led through a node either holds, or through a new node at a place between them."""
    if isinstance(at, str):
        return _met_at(model=model, slopes=slopes, node=model.nodes[at], window=window)
    elif isinstance(at, np.ndarray):
        return _met_midway(model=model, slopes=slopes, at=at, window=window)
    else:
        assert_never(at)


def _met_at(*, model: Model, slopes: tuple[str, str], node: Node, window: DemWindow) -> Model:
    """The design with each of two slopes that does not hold a node yet led through it, its vertex there moved onto it.

    Where a slope's own chain node is its nearest place to the node, the two slopes each hold a node of their own there,
    and two nodes of the design never merge into one here: the design stays as it is.
    """
    led = [
        _vertex_at(slope=model.slopes[sid], at=node.lonlat, window=window)
        for sid in slopes
        if node.id not in model.slopes[sid].nodes
    ]
    stays = not led or any(k in line.breaks for line, k in led)
    if stays:
        return model
    elif not stays:
        b = Builder.of(model=model)
        for line in led:
            _onto(b=b, line=line, node=node)
        return b.done()
    else:
        assert_never(stays)


def _met_midway(*, model: Model, slopes: tuple[str, str], at: F64, window: DemWindow) -> Model:
    """The design with two slopes joined by a new node at a place between them, on the terrain, both led through it.

    No chain node of either lies within the merge distance of the place, so its foot on each line is no chain vertex.

    Raises:
        ContractError: The terrain under the place is missing.
    """
    z = point_z(window=window, lonlat=at)
    if z is None:
        msg = f"slopes {slopes}: no terrain where they meet at {at.tolist()}"
        raise ContractError(msg)
    elif isinstance(z, float):
        b = Builder.of(model=model)
        node = b.nodes[b.new_node(lon=at.item(0), lat=at.item(1), z=z)]
        for sid in slopes:
            _onto(b=b, line=_vertex_at(slope=model.slopes[sid], at=at, window=window), node=node)
        return b.done()
    else:
        assert_never(z)


def _crossed(*, model: Model, slopes: tuple[str, str], at: F64, window: DemWindow) -> Model:
    """Two slopes joined at their crossing by one node there: a chain node either holds at that vertex, else a new one.

    A crossing on a chain vertex is that node, so no second node lands on one vertex and no segment has zero length.
    The crossings are found once for many joins, so one at a node an earlier join made both slopes share is that node.
    """
    a, b = (model.slopes[sid] for sid in slopes)
    line_a, ka = _vertex_at(slope=a, at=at, window=window)
    # The second slope is judged at the first one's vertex, exactly where it is then led through.
    line_b, kb = _vertex_at(slope=b, at=line_a.coords[ka, :2], window=window)
    on_b = kb in line_b.breaks
    if on_b:
        node = line_b.nodes[line_b.breaks.index(kb)]
        shared = node in a.nodes
        if shared:
            return model
        elif not shared:
            return line_through(model=model, slope_id=a.id, node_id=node, window=window)
        else:
            assert_never(shared)
    elif not on_b:
        first = _node_on(model=model, slope=(line_a, ka))
        return line_through(model=first.model, slope_id=b.id, node_id=first.new_id, window=window)
    else:
        assert_never(on_b)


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
        return _onto(b=Builder.of(model=model), line=(line, k), node=node)
    else:
        assert_never(held)


def _onto(*, b: Builder, line: tuple[Slope, int], node: Node) -> Model:
    """The builder's design with a slope's vertex at a node's foot moved onto the node, split there by it.

    A vertex that holds a chain node of the slope already is a broken caller, and the split refuses it.

    Args:
        b: The builder holding the node.
        line: The slope with the node's foot as a vertex of its line, and that vertex's index.
        node: The node.
    """
    line_k, k = line
    coords = line_k.coords.copy()
    coords[k, :] = (node.lon, node.lat, node.z)  # the vertex is the shared node itself, not its foot off it
    return _split_by(b=b, slope=(replace(line_k, coords=coords), k), nid=node.id).model


def _one_node(*, model: Model, old: str, new: Node) -> Model:
    """The design with a node at the place of another merged into it; the same node leaves it as it is."""
    same = old == new.id
    if same:
        return model
    elif not same:
        slopes = {k: _renamed_in(slope=x, old=old, new=new) for k, x in model.slopes.items() if old in x.nodes}
        lifts = {k: x for k, x in model.lifts.items() if old in {x.bottom, x.top}}
        return node_replaced(model=model, old=old, new=new.id, lifts=lifts, slopes=slopes)
    else:
        assert_never(same)


def node_replaced(*, model: Model, old: str, new: str, lifts: Mapping[str, Lift], slopes: Mapping[str, Slope]) -> Model:
    """The design with a node replaced by another at the lifts given, and with the slopes given.

    Args:
        model: The design.
        old: The node replaced, which leaves the design.
        new: The node that replaces it.
        lifts: The lifts at the old node, which move their station there onto the new one.
        slopes: The slopes through the old node, already through the new one.
    """
    renames = {old: new}
    b = Builder.of(model=model)
    for k, x in lifts.items():
        b.lifts[k] = replace(
            x, bottom=successor(ref=x.bottom, renames=renames), top=successor(ref=x.top, renames=renames)
        )
    b.slopes.update(slopes)
    del b.nodes[old]
    return b.done()


def _renamed_in(*, slope: Slope, old: str, new: Node) -> Slope:
    """A slope holding a node instead of another, its vertex there on the node, and at an end its sketch end too."""
    i = slope.nodes.index(old)
    coords, sketch = slope.coords.copy(), slope.sketch.copy()
    coords[slope.breaks[i], :] = (new.lon, new.lat, new.z)
    sketch[[k for k, j in ((0, 0), (-1, len(slope.nodes) - 1)) if j == i], :] = (new.lon, new.lat)
    nodes = tuple(successor(ref=n, renames={old: new.id}) for n in slope.nodes)
    return replace(slope, nodes=nodes, coords=coords, sketch=sketch)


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
        # A node on the line changes no geometry, so the slope keeps everything else.
        b.slopes[s.id] = replace(s, nodes=(*s.nodes[:j], nid, *s.nodes[j:]), breaks=tuple(sorted([*s.breaks, k])))
        return EditResult(model=b.done(), new_id=nid, detached=())
    else:
        assert_never(held)
