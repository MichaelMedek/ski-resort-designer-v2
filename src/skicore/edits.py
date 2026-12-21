# Copyright (c) 2026 Michael Medek
"""Every user edit of the model: routing a sketch, placing and retyping lifts, renaming, deleting, node and chain edits.

Each returns a new model (or EditResult) or a Refusal that leaves the session unchanged.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final, assert_never

import numpy as np

from skicore.capacity import published_valid
from skicore.constants import MERGE_SPAN_MAX_M, RESAMPLE_SKETCH_POINTS, SNAP_M
from skicore.derive import DeriveCache, lift_geometry
from skicore.errors import ContractError, Refusal
from skicore.geo import F64, LocalFrame, frame_for
from skicore.graph import SkiGraph
from skicore.kinds import RUN_CLASS_ORDER, LiftOrigin, LiftType, RefusalReason, RunClass
from skicore.lifts import LiftLine, build
from skicore.model import Builder, Lift, Model, Node, Slope
from skicore.polyline import LineMeasure, cumulative_length, drape, measure, points_to_polyline, resample_n
from skicore.router import admitted, orient_sketch, route_auto
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation, finite, gradient_at

SKETCH_MIN_POINTS: Final = 2  # a sketch needs two distinct points
SOLE_SEGMENT_NODES: Final = 2  # a slope of one segment has its two end nodes only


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
    known = bool(finite(values=z).all())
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
    return z.item(0)


def snapped_measure(*, window: DemWindow, frame: LocalFrame, xy: F64, rules: Rules) -> LineMeasure | None:
    """The measure of a finished run line whose two ends were moved onto their nodes.

    Only the ends left the finished line, so only they can newly meet unknown terrain under them or their gradient.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        xy: The line with its final ends, (n, 2) local metres.
        rules: The planner rules.

    Returns:
        The measure, or None when an end meets unknown terrain.
    """
    h = rules.calibration.learn_gradient_m
    ends = xy[[0, -1], :]
    gx, gy = gradient_at(window=window, frame=frame, xy=ends, h=h)
    if not finite(values=np.concatenate((drape(frame=frame, window=window, xy=ends), gx, gy))).all():
        return None
    return measure(window=window, frame=frame, xy=xy, gradient_h=h)


def _final_run(
    *, window: DemWindow, frame: LocalFrame, lonlat: F64, run_class: RunClass, rules: Rules
) -> F64 | Refusal:
    """A routed line on its final ends as slope coordinates, held to the router's admission of its class.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        lonlat: The line with its final ends, (n, 2) degrees.
        run_class: The class the line was routed as.
        rules: The planner rules.

    Returns:
        The (n, 3) coordinates, or the refusal of a line that meets unknown terrain, stops descending or exceeds the
        class's steep300 cap once its ends sit on their nodes.
    """
    m = snapped_measure(window=window, frame=frame, xy=frame.xy_of(lonlat=lonlat), rules=rules)
    if m is None:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    if not admitted(m=m, run_class=run_class, rules=rules):
        return _not_admitted(m=m, run_class=run_class, rules=rules)
    return np.column_stack([lonlat, elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1])])


def _not_admitted(*, m: LineMeasure, run_class: RunClass, rules: Rules) -> Refusal:
    """The refusal of a line its class does not admit; it names the cap when the line is too steep for it."""
    cap = rules.runs[run_class].cap300
    steep = m.steep300 > cap
    if steep:
        detail = {"best": round(m.steep300, 1), "cap": round(cap, 1), "class": run_class.value}
        return Refusal(reason=RefusalReason.NO_FEASIBLE_CLASS, detail=detail)
    elif not steep:
        return Refusal(reason=RefusalReason.NO_FEASIBLE_CLASS, detail={})
    else:
        assert_never(steep)


def nearest_node(*, model: Model, lonlat: F64, within: float, besides: frozenset[str]) -> str | None:
    """The node nearest to a point within the distance, other than the given ones; None when there is none.

    Args:
        model: The design.
        lonlat: The point, lon and lat.
        within: The largest distance, m.
        besides: The nodes never returned (the one being moved).
    """
    others = [n for n in sorted(model.nodes) if n not in besides]
    if not others:
        return None
    xy = frame_for(lonlat=lonlat[None, :]).xy_of(lonlat=np.asarray([model.nodes[n].lonlat for n in others]))
    d = np.hypot(xy[:, 0], xy[:, 1])
    k = int(np.argmin(d))
    near = d.item(k) <= within
    if near:
        return others[k]
    elif not near:
        return None
    else:
        assert_never(near)


def segments(*, slope: Slope) -> list[F64]:
    """The slope's segments between consecutive chain nodes, each including both end vertices."""
    return [slope.coords[a : b + 1] for a, b in zip(slope.breaks[:-1], slope.breaks[1:], strict=True)]


def beyond_expert(*, before: Model, after: Model, steep300: Mapping[str, float], rules: Rules) -> Refusal | None:
    """The refusal of an edit that leaves a new or changed slope steeper over 300 m than the expert cap.

    Such a slope is no safe piste of any class, so it is never built; a slope with a set or mapped difficulty kept its
    geometry and is not judged.

    Args:
        before: The design before the edit.
        after: The design after it.
        steep300: The steepest 300 m window of every slope after the edit, %.
        rules: The learned rules with the expert cap.
    """
    cap = rules.runs[RunClass.EXPERT].cap300
    for sid in sorted(after.slopes):
        s = after.slopes[sid]
        changed = sid not in before.slopes or not np.array_equal(before.slopes[sid].coords, s.coords)
        if changed and s.difficulty is None and steep300[sid] > cap:
            return Refusal(
                reason=RefusalReason.TOO_STEEP, detail={"steep": round(steep300[sid], 1), "cap": round(cap, 1)}
            )
    return None


def assemble(*, b: Builder, base: Slope, nodes: list[str], segs: list[F64], keep_id: bool) -> str:
    """Write a chain of segments as one slope; keep_id keeps the base slope's id, name and source."""
    coords = np.vstack([segs[0]] + [s[1:] for s in segs[1:]])
    breaks = np.concatenate([[0], np.cumsum([len(s) - 1 for s in segs])]).astype(int)
    if keep_id:
        sid, name, source = base.id, base.name, base.source
    elif not keep_id:
        sid, name, source = b.new_slope_id(), None, None
    else:
        assert_never(keep_id)
    b.slopes[sid] = Slope(
        id=sid,
        name=name,
        source=source,
        nodes=tuple(nodes),
        breaks=tuple(int(x) for x in breaks),
        coords=coords,
        sketch=base.sketch,
        difficulty=_kept_difficulty(coords=coords, base=base),
    )
    return sid


def _kept_difficulty(*, coords: F64, base: Slope) -> RunClass | None:
    """A set or published difficulty while the line is a stretch of the base line; else the terrain's."""
    stretch = _stretch_of(coords=coords, base=base.coords)
    if stretch:
        return base.difficulty
    elif not stretch:
        return None
    else:
        assert_never(stretch)


def _assemble_pieces(*, b: Builder, base: Slope, pieces: list[tuple[list[str], list[F64]]]) -> None:
    """Write every non-empty piece of a split chain as a slope; the first keeps the base slope's id, name and source."""
    for i, (nodes, segs) in enumerate([piece for piece in pieces if piece[1]]):
        assemble(b=b, base=base, nodes=nodes, segs=segs, keep_id=i == 0)


def _node_at(*, b: Builder, node: str | None, lonlat: F64, z: float) -> str:
    """The snapped node, or a new node at the point when there is none to snap to."""
    if node is None:
        return b.new_node(lon=float(lonlat[0]), lat=float(lonlat[1]), z=z)
    elif isinstance(node, str):
        return node
    else:
        assert_never(node)


def _stretch_of(*, coords: F64, base: F64) -> bool:
    """Whether a line is an unchanged stretch of consecutive vertices of another."""
    starts = np.flatnonzero(np.all(base == coords[0], axis=1))
    return any(
        k + len(coords) <= len(base) and np.array_equal(base[k : k + len(coords)], coords) for k in starts.tolist()
    )


# --- slopes ----------------------------------------------------------------------------------------------------


def distinct_points(*, lonlat: F64) -> F64:
    """The (lon, lat) rows of a drawn line without its consecutive repeats, as a click held still leaves them."""
    raw: F64 = np.asarray(lonlat, dtype=np.float64).reshape(-1, 2)
    out: F64 = raw[np.concatenate([[True], np.any(np.diff(raw, axis=0) != 0, axis=1)])]
    return out


def _sketch_points(*, sketch: F64, window: DemWindow) -> F64 | Refusal:
    """The distinct sketch points, each on known terrain."""
    pts = distinct_points(lonlat=sketch)
    if len(pts) < SKETCH_MIN_POINTS:
        return Refusal(reason=RefusalReason.SKETCH_TOO_SHORT, detail={})
    if points_z(window=window, lonlat=pts) is None:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    return pts


def route_slope(*, model: Model, sketch: F64, window: DemWindow, rules: Rules) -> EditResult | Refusal:
    """A sketch with any number of points becomes one realistic run; its ends snap to nodes within the snap distance."""
    pts = _sketch_points(sketch=sketch, window=window)
    if isinstance(pts, Refusal):
        return pts
    frame = frame_for(lonlat=pts)
    xy = orient_sketch(window=window, frame=frame, sketch_xy=frame.xy_of(lonlat=pts))
    if float(cumulative_length(xy=xy)[-1]) <= 0:
        return Refusal(reason=RefusalReason.SKETCH_TOO_SHORT, detail={})
    ends = [
        nearest_node(model=model, lonlat=frame.lonlat_of(xy=xy[[i]])[0], within=SNAP_M, besides=frozenset())
        for i in (0, -1)
    ]
    if ends[0] is not None and ends[0] == ends[1]:
        return Refusal(reason=RefusalReason.SKETCH_LOOP, detail={})
    for i, n in ((0, ends[0]), (-1, ends[1])):
        if n is not None:
            xy[i] = frame.xy_of(lonlat=model.nodes[n].lonlat[None, :])[0]
    res = route_auto(window=window, frame=frame, sketch_xy=xy, rules=rules, classes=RUN_CLASS_ORDER)
    if isinstance(res, Refusal):
        return res
    ll = frame.lonlat_of(xy=res.xy)
    for n, k in ((ends[0], 0), (ends[1], -1)):
        if n is not None:
            ll[k] = model.nodes[n].lonlat
    coords = _final_run(window=window, frame=frame, lonlat=ll, run_class=res.routed_as, rules=rules)
    if isinstance(coords, Refusal):
        return coords
    b = Builder.of(model=model)
    chain = [_node_at(b=b, node=n, lonlat=ll[k], z=float(coords[k, 2])) for n, k in ((ends[0], 0), (ends[1], -1))]
    sid = b.new_slope_id()
    b.slopes[sid] = Slope(
        id=sid,
        name=None,
        source=None,
        nodes=(chain[0], chain[1]),
        breaks=(0, len(ll) - 1),
        coords=coords,
        sketch=frame.lonlat_of(xy=xy),
        difficulty=None,
    )
    return EditResult(model=b.done(), new_id=sid, detached=())


def route_segment(*, seg: F64, start: F64, end: F64, window: DemWindow, rules: Rules) -> F64 | None:
    """Re-route one run segment from its previous line, resampled to the sketch points with the moved ends replaced."""
    frame = frame_for(lonlat=np.vstack([seg[:, :2], start[None, :], end[None, :]]))
    sk = resample_n(xy=frame.xy_of(lonlat=seg[:, :2]), n=RESAMPLE_SKETCH_POINTS)
    sk[0] = frame.xy_of(lonlat=start[None, :])[0]
    sk[-1] = frame.xy_of(lonlat=end[None, :])[0]
    if float(cumulative_length(xy=sk)[-1]) <= 0:
        return None
    res = route_auto(window=window, frame=frame, sketch_xy=sk, rules=rules, classes=RUN_CLASS_ORDER)
    if isinstance(res, Refusal):
        return None
    ll = frame.lonlat_of(xy=res.xy)
    ll[0], ll[-1] = start, end
    coords = _final_run(window=window, frame=frame, lonlat=ll, run_class=res.routed_as, rules=rules)
    if isinstance(coords, Refusal):
        return None
    return coords


# --- lifts -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class EditContext:
    """What a lift or node edit plans on: the terrain window, the rules and the session's derive cache."""

    window: DemWindow
    rules: Rules
    cache: DeriveCache


def place_lift(*, model: Model, a: F64, b: F64, lift_type: LiftType, ctx: EditContext) -> EditResult | Refusal:
    """Two clicks in either order; a click within the snap distance of a node reuses it; the lower one is the bottom.

    Args:
        model: The design.
        a: One clicked station, lon and lat.
        b: The other clicked station, lon and lat.
        lift_type: The type of the new lift.
        ctx: The terrain window and rules the lift is built on.
    """
    window, rules = ctx.window, ctx.rules
    clicks = np.vstack((a, b))
    z = points_z(window=window, lonlat=clicks)
    if z is None:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    na, nb = (nearest_node(model=model, lonlat=p, within=SNAP_M, besides=frozenset()) for p in clicks)
    if na is not None and na == nb:
        return Refusal(reason=RefusalReason.SAME_STATION, detail={})
    pa, pb = (_station_point(model=model, node=n, click=p) for n, p in ((na, a), (nb, b)))
    geo = build(line=LiftLine(a=pa, b=pb, lift_type=lift_type, origin=LiftOrigin.PLACED), window=window, rules=rules)
    if isinstance(geo, Refusal):
        return geo
    bld = Builder.of(model=model)
    refs = [_node_at(b=bld, node=n, lonlat=p, z=z.item(i)) for i, (n, p) in enumerate(((na, pa), (nb, pb)))]
    bottom, top = _upright(nodes=bld.nodes, a=refs[0], b=refs[1])
    lid = bld.new_lift_id()
    bld.lifts[lid] = Lift(
        id=lid,
        name=None,
        source=None,
        lift_type=lift_type,
        origin=LiftOrigin.PLACED,
        bottom=bottom,
        top=top,
        capacity=None,
        occupancy=None,
    )
    return EditResult(model=bld.done(), new_id=lid, detached=())


def _station_point(*, model: Model, node: str | None, click: F64) -> F64:
    """Where a station stands: at the node a click snapped to, else at the click."""
    if node is None:
        return click
    elif isinstance(node, str):
        return model.nodes[node].lonlat
    else:
        assert_never(node)


def _upright(*, nodes: Mapping[str, Node], a: str, b: str) -> tuple[str, str]:
    """Two stations as (bottom, top): the lower one is the bottom, and equal heights keep their order."""
    if nodes[a].z <= nodes[b].z:
        return a, b
    elif nodes[a].z > nodes[b].z:
        return b, a
    else:
        msg = f"unreachable: station heights {nodes[a].z} and {nodes[b].z} do not compare"
        raise ValueError(msg)


def _reestimated(*, lift: Lift, lift_type: LiftType, bottom: str, top: str) -> Lift:
    """A lift with new geometry or type, whose published or set capacity and occupancy no longer hold."""
    return replace(lift, lift_type=lift_type, bottom=bottom, top=top, capacity=None, occupancy=None)


def _rebuild_ok(*, lift: Lift, model: Model, window: DemWindow, rules: Rules, had_solution: bool) -> Refusal | None:
    """A moved or retyped lift must still be buildable; a real lift only refuses if it loses a layout it had."""
    geo = build(
        line=LiftLine(
            a=model.nodes[lift.bottom].lonlat,
            b=model.nodes[lift.top].lonlat,
            lift_type=lift.lift_type,
            origin=lift.origin,
        ),
        window=window,
        rules=rules,
    )
    if isinstance(geo, Refusal):
        return geo
    if had_solution and geo.solution is None:
        return Refusal(reason=RefusalReason.NO_PYLON_SOLUTION, detail={})
    return None


def change_lift_type(*, model: Model, lift_id: str, lift_type: LiftType, ctx: EditContext) -> Model | Refusal:
    """Retype a lift; it is estimated anew and must stay buildable.

    Args:
        model: The design.
        lift_id: The lift to retype.
        lift_type: Its new type.
        ctx: The terrain window, rules and derive cache the lift is rebuilt with.
    """
    window, rules, cache = ctx.window, ctx.rules, ctx.cache
    old = model.lifts[lift_id]
    had = lift_geometry(lift=old, model=model, window=window, rules=rules, cache=cache).solution is not None
    new = _reestimated(lift=old, lift_type=lift_type, bottom=old.bottom, top=old.top)
    refused = _rebuild_ok(lift=new, model=model, window=window, rules=rules, had_solution=had)
    if refused is not None:
        return refused
    b = Builder.of(model=model)
    b.lifts[lift_id] = new
    return b.done()


def edit(
    *, model: Model, object_id: str, name: str, difficulty: RunClass | None, capacity: float | None
) -> Model | Refusal:
    """Set an object's name, and a slope's difficulty or a lift's capacity when given (None keeps the current value).

    A set value holds until an edit changes the geometry. A capacity is a finite positive number of persons per hour.
    """
    b = Builder.of(model=model)
    _known_object(model=model, object_id=object_id)
    if object_id in b.slopes:
        if capacity is not None:
            msg = "a slope has no capacity to set"
            raise ContractError(msg)
        s = b.slopes[object_id]
        if difficulty is None:
            b.slopes[object_id] = replace(s, name=name)
        elif isinstance(difficulty, RunClass):
            b.slopes[object_id] = replace(s, name=name, difficulty=difficulty)
        else:
            assert_never(difficulty)
    elif object_id in b.lifts:
        if difficulty is not None:
            msg = "a lift has no difficulty to set"
            raise ContractError(msg)
        x = b.lifts[object_id]
        if capacity is None:
            b.lifts[object_id] = replace(x, name=name)
        elif published_valid(value=capacity):
            b.lifts[object_id] = replace(x, name=name, capacity=capacity)
        elif not published_valid(value=capacity):
            return Refusal(reason=RefusalReason.INVALID_CAPACITY, detail={"capacity": capacity})
        else:
            msg = f"unreachable: capacity {capacity}"
            raise ValueError(msg)
    else:
        msg = f"unreachable: {object_id} is a known object"
        raise ValueError(msg)
    return b.done()


def _known_object(*, model: Model, object_id: str) -> None:
    """An object id from the main thread names a slope or a lift; any other is a broken contract."""
    if object_id not in model.slopes and object_id not in model.lifts:
        msg = f"unknown object {object_id}"
        raise ContractError(msg)


def delete_object(*, model: Model, object_id: str) -> Model:
    """Delete a slope or a lift."""
    b = Builder.of(model=model)
    _known_object(model=model, object_id=object_id)
    if object_id in b.slopes:
        b.remove_slope(slope_id=object_id)
    elif object_id in b.lifts:
        b.remove_lift(lift_id=object_id)
    else:
        msg = f"unreachable: {object_id} is a known object"
        raise ValueError(msg)
    return b.done()


# --- node move -------------------------------------------------------------------------------------------------


def _reroute_chain(*, b: Builder, slope: Slope, moved: str, window: DemWindow, rules: Rules) -> bool:
    """Re-route the segments touching the moved node, and tell whether the slope detached.

    A segment that cannot follow keeps its exact geometry and ends on a new node at its old end, which detaches the
    slope there.
    """
    segs = segments(slope=slope)
    nodes = list(slope.nodes)
    pieces: list[tuple[list[str], list[F64]]] = [([nodes[0]], [])]
    detached = False
    for i, seg in enumerate(segs):
        a, z = nodes[i], nodes[i + 1]
        touched = moved in {a, z}
        new: F64 | None
        if touched:
            new = route_segment(seg=seg, start=b.nodes[a].lonlat, end=b.nodes[z].lonlat, window=window, rules=rules)
        elif not touched:
            new = seg
        else:
            assert_never(touched)
        if new is not None:
            pieces[-1][0].append(z)
            pieces[-1][1].append(new)
            continue
        detached = True
        a2 = _left_end(b=b, node=a, moved=moved, at=seg[0])
        z2 = _left_end(b=b, node=z, moved=moved, at=seg[-1])
        if a2 != a:
            pieces.append(([a2], []))
        pieces[-1][0].append(z2)
        pieces[-1][1].append(seg)
        if z2 != z:
            pieces.append(([z], []))
    del b.slopes[slope.id]
    _assemble_pieces(b=b, base=slope, pieces=pieces)
    return detached


def _left_end(*, b: Builder, node: str, moved: str, at: F64) -> str:
    """The end of a segment that could not follow the move: a new node where the moved one was, else unchanged."""
    if node == moved:
        return b.new_node(lon=float(at[0]), lat=float(at[1]), z=float(at[2]))
    elif node != moved:
        return node
    else:
        msg = f"unreachable: node {node}"
        raise ValueError(msg)


def _hub_linked_ends(*, model: Model, graph: SkiGraph, node_id: str) -> list[tuple[str, int]]:
    """(slope id, end index 0 or -1) of slopes whose end node a walk within the link distance joins to the node."""
    linked = graph.link_partners(node_id=node_id)
    out: list[tuple[str, int]] = []
    for s in model.slopes.values():
        if node_id in s.nodes:
            continue
        out.extend((s.id, end) for end in (0, -1) if s.nodes[end] in linked)
    return out


def move_node(*, model: Model, graph: SkiGraph, node_id: str, to: F64, ctx: EditContext) -> EditResult | Refusal:
    """Move a node: every lift at it is rebuilt, every slope ending there or hub-linked to it is re-routed.

    Slopes that cannot follow keep their geometry and detach. The move is refused only if a lift would lose its layout.

    Args:
        model: The design.
        graph: The derived graph, whose walks within the link distance tell which slope ends follow the node.
        node_id: The node to move.
        to: Its new place, lon and lat.
        ctx: The terrain window, rules and derive cache the edit plans on.
    """
    window, rules, cache = ctx.window, ctx.rules, ctx.cache
    z = point_z(window=window, lonlat=to)
    if z is None:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    b = Builder.of(model=model)
    b.nodes[node_id] = Node(id=node_id, lon=float(to[0]), lat=float(to[1]), z=z)
    moved_model = b.done()
    for lift in model.lifts.values():
        if node_id not in {lift.bottom, lift.top}:
            continue
        had = lift_geometry(lift=lift, model=model, window=window, rules=rules, cache=cache).solution is not None
        bottom, top = _upright(nodes=moved_model.nodes, a=lift.bottom, b=lift.top)
        rebuilt = _reestimated(lift=lift, lift_type=lift.lift_type, bottom=bottom, top=top)
        b.lifts[rebuilt.id] = rebuilt
        refused = _rebuild_ok(lift=rebuilt, model=moved_model, window=window, rules=rules, had_solution=had)
        if refused is not None:
            return refused
    # Re-routing has effects on the builder: every slope through the node is visited, and the detached ones are kept.
    detached = [
        s.id
        for s in list(b.slopes.values())
        if node_id in s.nodes and _reroute_chain(b=b, slope=s, moved=node_id, window=window, rules=rules)
    ]
    linked = _hub_linked_ends(model=model, graph=graph, node_id=node_id)
    detached += _follow_hub_links(b=b, linked=linked, node_id=node_id, window=window, rules=rules)
    return EditResult(model=b.done(), new_id=node_id, detached=tuple(dict.fromkeys(detached)))


def _follow_hub_links(
    *, b: Builder, linked: list[tuple[str, int]], node_id: str, window: DemWindow, rules: Rules
) -> list[str]:
    """Slopes whose end is hub-linked to the moved node re-route to it; those that cannot keep their geometry.

    Returns:
        The slopes that detached, in order.
    """
    detached: list[str] = []
    for sid, end in linked:
        s = b.slopes[sid]
        if node_id in s.nodes:
            continue  # its other end already follows the node: a chain never joins a node to itself
        segs = segments(slope=s)
        if end == 0:
            seg, start, stop = segs[0], b.nodes[node_id].lonlat, b.nodes[s.nodes[1]].lonlat
        elif end == -1:
            seg, start, stop = segs[-1], b.nodes[s.nodes[-2]].lonlat, b.nodes[node_id].lonlat
        else:
            msg = f"unreachable: slope end {end}"
            raise ValueError(msg)
        new = route_segment(seg=seg, start=start, end=stop, window=window, rules=rules)
        if new is None:
            detached.append(sid)
            continue
        chain = list(s.nodes)
        chain[end] = node_id
        new_segs = list(segs)
        new_segs[end] = new
        assemble(b=b, base=s, nodes=chain, segs=new_segs, keep_id=True)
    return detached


# --- chain operations ------------------------------------------------------------------------------------------


def _merge_refusal(*, model: Model, node_ids: list[str]) -> Refusal | None:
    group = set(node_ids)
    # A lift's two stations never become one node, whatever their distance; this is checked before the span.
    if any(x.bottom in group and x.top in group for x in model.lifts.values()):
        return Refusal(reason=RefusalReason.MERGE_LIFT_STATIONS, detail={})
    pts = np.asarray([model.nodes[n].lonlat for n in node_ids])
    xy = frame_for(lonlat=pts).xy_of(lonlat=pts)
    span = float(np.max(np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])))
    if span > MERGE_SPAN_MAX_M:
        return Refusal(
            reason=RefusalReason.MERGE_SPAN_TOO_LARGE, detail={"span": round(span), "limit": MERGE_SPAN_MAX_M}
        )
    for s in model.slopes.values():
        idx = [i for i, n in enumerate(s.nodes) if n in group]
        if len(idx) > 1 and (max(idx) - min(idx) > 1 or len(s.nodes) == SOLE_SEGMENT_NODES):
            return Refusal(reason=RefusalReason.MERGE_CLOSES_LOOP, detail={})  # the path would turn into a loop
    return None


def _merge_slopes(*, b: Builder, group: set[str], target: str, window: DemWindow, rules: Rules) -> Refusal | None:
    """Every chain through a merged node passes the target at its new place, re-routed like a node move.

    A segment whose ends stay where they are keeps its line, one between two merged nodes collapses, and every other
    segment at the target is re-routed to it; a segment that cannot descend there refuses the whole merge.

    Args:
        b: The builder holding the target at its new place, changed in place.
        group: The merged nodes.
        target: The node they become.
        window: The loaded DEM window.
        rules: The planner rules.

    Returns:
        None, or the refusal when a slope cannot follow.
    """
    for s in list(b.slopes.values()):
        if not group & set(s.nodes):
            continue
        chain = [_merged(node=n, group=group, target=target) for n in s.nodes]
        nodes, segs = [chain[0]], []
        for i, seg in enumerate(segments(slope=s)):
            a, z = chain[i], chain[i + 1]
            if a == z:
                continue  # the segment between two merged nodes collapses into the target
            start, end = b.nodes[a].lonlat, b.nodes[z].lonlat
            new: F64 | None = seg
            if not (np.array_equal(seg[0, :2], start) and np.array_equal(seg[-1, :2], end)):
                new = route_segment(seg=seg, start=start, end=end, window=window, rules=rules)
            if new is None:
                return Refusal(reason=RefusalReason.MERGE_NO_DESCENT, detail={})
            nodes.append(z)
            segs.append(new)
        assemble(b=b, base=s, nodes=nodes, segs=segs, keep_id=True)
    return None


def _merged(*, node: str, group: set[str], target: str) -> str:
    """The node a chain or station passes after a merge: the target for every merged node."""
    if node in group:
        return target
    elif node not in group:
        return node
    else:
        msg = f"unreachable: node {node}"
        raise ValueError(msg)


def _merge_target(*, group: set[str]) -> str:
    """The node a merge keeps: the smallest id."""
    return min(group)


def _merge_lifts(
    *, b: Builder, group: set[str], had: dict[str, bool], window: DemWindow, rules: Rules
) -> Model | Refusal:
    """Every lift at a merged node moves to the target, lower station at the bottom, and must stay buildable.

    All are moved first, so each rebuild sees the merged model; had tells which lifts had a pylon layout before.
    """
    target = _merge_target(group=group)
    moved: list[tuple[Lift, bool]] = []
    for lift in list(b.lifts.values()):
        if lift.bottom not in group and lift.top not in group:
            continue
        bottom, top = _upright(
            nodes=b.nodes,
            a=_merged(node=lift.bottom, group=group, target=target),
            b=_merged(node=lift.top, group=group, target=target),
        )
        new = _reestimated(lift=lift, lift_type=lift.lift_type, bottom=bottom, top=top)
        b.lifts[lift.id] = new
        moved.append((new, had[lift.id]))
    merged = b.done()
    for new, had_solution in moved:
        refused = _rebuild_ok(lift=new, model=merged, window=window, rules=rules, had_solution=had_solution)
        if refused is not None:
            return refused
    return merged


def merge_nodes(*, model: Model, node_ids: list[str], ctx: EditContext) -> Model | Refusal:
    """Merge into one node at the component-wise median, every slope at it re-routed like a node move.

    Refused above the span limit, where a path would close, or where a slope cannot descend to the merged node.
    """
    window, rules, cache = ctx.window, ctx.rules, ctx.cache
    refused = _merge_refusal(model=model, node_ids=node_ids)
    if refused is not None:
        return refused
    med = np.median(np.asarray([model.nodes[n].lonlat for n in node_ids]), axis=0)
    z = point_z(window=window, lonlat=med)
    if z is None:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    group = set(node_ids)
    target = _merge_target(group=group)
    had = {
        x.id: lift_geometry(lift=x, model=model, window=window, rules=rules, cache=cache).solution is not None
        for x in model.lifts.values()
        if x.bottom in group or x.top in group
    }
    b = Builder.of(model=model)
    b.nodes[target] = Node(id=target, lon=float(med[0]), lat=float(med[1]), z=z)
    refused = _merge_slopes(b=b, group=group, target=target, window=window, rules=rules)
    if refused is not None:
        return refused
    for n in node_ids:
        if n != target:
            del b.nodes[n]
    return _merge_lifts(b=b, group=group, had=had, window=window, rules=rules)


def _users(*, model: Model, node_id: str) -> tuple[list[str], list[str]]:
    return [s.id for s in model.slopes.values() if node_id in s.nodes], [
        x.id for x in model.lifts.values() if node_id in {x.bottom, x.top}
    ]


def delete_nodes(*, model: Model, node_ids: list[str]) -> Model | Refusal:
    """Delete nodes: an interior node fuses its two segments, a clean end of a multi-segment path trims it.

    Stations, shared junctions and sole segments cannot be deleted this way.
    """
    b = Builder.of(model=model)
    for nid in node_ids:
        current = b.done()
        slopes, lifts = _users(model=current, node_id=nid)
        if lifts:
            return Refusal(reason=RefusalReason.NODE_NOT_DELETABLE, detail={"why": "lift station"})
        if len(slopes) != 1:
            return Refusal(reason=RefusalReason.NODE_NOT_DELETABLE, detail={"why": "shared junction"})
        s = current.slopes[slopes[0]]
        k = s.nodes.index(nid)
        segs = segments(slope=s)
        if len(segs) == 1:
            return Refusal(reason=RefusalReason.NODE_NOT_DELETABLE, detail={"why": "sole segment"})
        nodes = list(s.nodes)
        if k == 0:
            assemble(b=b, base=s, nodes=nodes[1:], segs=segs[1:], keep_id=True)
        elif k == len(nodes) - 1:
            assemble(b=b, base=s, nodes=nodes[:-1], segs=segs[:-1], keep_id=True)
        elif 0 < k < len(nodes) - 1:
            fused = np.vstack([segs[k - 1], segs[k][1:]])
            assemble(
                b=b,
                base=s,
                nodes=nodes[:k] + nodes[k + 1 :],
                segs=[*segs[: k - 1], fused, *segs[k + 1 :]],
                keep_id=True,
            )
        else:
            msg = f"unreachable: chain index {k}"
            raise ValueError(msg)
    return b.done()


def cut_connection(*, model: Model, a: str, b_node: str) -> Model | Refusal:
    """Remove the segment joining two adjacent nodes; the path splits into the chains before and after it."""
    for s in model.slopes.values():
        for i in range(len(s.nodes) - 1):
            if {s.nodes[i], s.nodes[i + 1]} == {a, b_node}:
                segs = segments(slope=s)
                bld = Builder.of(model=model)
                pieces = [(list(s.nodes[: i + 1]), segs[:i]), (list(s.nodes[i + 1 :]), segs[i + 1 :])]
                remains = any(ss for _, ss in pieces)
                if remains:
                    del bld.slopes[s.id]
                    _assemble_pieces(b=bld, base=s, pieces=pieces)
                elif not remains:  # its sole segment: the slope goes, and a real one is remembered as deleted
                    bld.remove_slope(slope_id=s.id)
                else:
                    assert_never(remains)
                return bld.done()
    return Refusal(reason=RefusalReason.NOT_ADJACENT, detail={})


def insert_node(*, model: Model, slope_id: str, at: F64) -> EditResult | Refusal:
    """Project the point onto the slope and split there; refused within the snap distance of a chain node."""
    s = model.slopes[slope_id]
    frame = frame_for(lonlat=s.coords[:, :2])
    line = frame.xy_of(lonlat=s.coords[:, :2])
    cum = cumulative_length(xy=line)
    _, s_proj = points_to_polyline(points_xy=frame.xy_of(lonlat=at[None, :]), line_xy=line)
    k = int(np.argmin(np.abs(cum - s_proj[0])))
    gap = float(np.min(np.abs(cum[list(s.breaks)] - cum[k])))
    if gap <= SNAP_M:
        return Refusal(reason=RefusalReason.INSERT_TOO_CLOSE, detail={"distance": round(gap), "limit": SNAP_M})
    b = Builder.of(model=model)
    nid = b.new_node(lon=float(s.coords[k, 0]), lat=float(s.coords[k, 1]), z=float(s.coords[k, 2]))
    j = int(np.searchsorted(np.asarray(s.breaks), k))
    b.slopes[s.id] = Slope(
        id=s.id,
        name=s.name,
        source=s.source,
        nodes=(*s.nodes[:j], nid, *s.nodes[j:]),
        breaks=tuple(sorted([*s.breaks, k])),
        coords=s.coords,
        sketch=s.sketch,
        difficulty=s.difficulty,  # a node on the line changes no geometry
    )
    return EditResult(model=b.done(), new_id=nid, detached=())
