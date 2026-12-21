# Copyright (c) 2026 Michael Medek
"""Every user edit of the model: routing a sketch, placing and retyping lifts, renaming, deleting, node and chain edits.

Each returns a new model (or EditResult) or a Refusal that leaves the session unchanged.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final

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


def point_z(*, window: DemWindow, lonlat: F64) -> float | None:
    """The elevation of a user point, or None where the terrain has no value there (no-data or beyond coverage)."""
    z = float(elevation(window=window, lon=lonlat[:1], lat=lonlat[1:2])[0])
    return z if np.isfinite(z) else None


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
        cap = rules.runs[run_class].cap300
        over = {"best": round(m.steep300, 1), "cap": round(cap, 1), "class": run_class.value}
        return Refusal(reason=RefusalReason.NO_FEASIBLE_CLASS, detail=over if m.steep300 > cap else {})
    return np.column_stack([lonlat, elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1])])


def nearest_node_except(*, model: Model, lonlat: F64, within: float, node_id: str) -> str | None:
    """The node nearest to a point within the distance, other than the given one; None when there is none."""
    others = [n for n in model.nodes if n != node_id]
    if not others:
        return None
    frame = frame_for(lonlat=lonlat[None, :])
    xy = frame.xy_of(lonlat=np.asarray([model.nodes[n].lonlat for n in others]))
    d = np.hypot(xy[:, 0], xy[:, 1])
    k = int(np.argmin(d))
    return others[k] if d[k] <= within else None


def nearest_node(*, model: Model, lonlat: F64, within: float) -> str | None:
    """The node nearest to a point within the distance; None when there is none."""
    if not model.nodes:
        return None
    ids = sorted(model.nodes)
    pts = np.asarray([model.nodes[n].lonlat for n in ids])
    frame = frame_for(lonlat=np.vstack([pts, lonlat[None, :]]))
    d = np.hypot(*(frame.xy_of(lonlat=pts) - frame.xy_of(lonlat=lonlat[None, :])[0]).T)
    k = int(np.argmin(d))
    return ids[k] if d[k] <= within else None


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
    sid = base.id if keep_id else b.new_slope_id()
    b.slopes[sid] = Slope(
        id=sid,
        name=base.name if keep_id else None,
        source=base.source if keep_id else None,
        nodes=tuple(nodes),
        breaks=tuple(int(x) for x in breaks),
        coords=coords,
        sketch=base.sketch,
        # A set or published difficulty holds while the line is a stretch of the base line; new geometry lets the
        # terrain decide again.
        difficulty=base.difficulty if _stretch_of(coords=coords, base=base.coords) else None,
    )
    return sid


def _stretch_of(*, coords: F64, base: F64) -> bool:
    """Whether a line is an unchanged stretch of consecutive vertices of another."""
    starts = np.flatnonzero(np.all(base == coords[0], axis=1))
    return any(
        k + len(coords) <= len(base) and np.array_equal(base[k : k + len(coords)], coords) for k in starts.tolist()
    )


# --- slopes ----------------------------------------------------------------------------------------------------


def _sketch_points(*, sketch: F64, window: DemWindow) -> F64 | Refusal:
    """The distinct sketch points, each on known terrain."""
    pts: F64 = np.asarray(sketch, dtype=np.float64).reshape(-1, 2)
    pts = pts[np.concatenate([[True], np.any(np.diff(pts, axis=0) != 0, axis=1)])]
    if len(pts) < SKETCH_MIN_POINTS:
        return Refusal(reason=RefusalReason.SKETCH_TOO_SHORT, detail={})
    for p in pts:
        if point_z(window=window, lonlat=p) is None:
            return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    return np.asarray(pts, dtype=np.float64)


def route_slope(*, model: Model, sketch: F64, window: DemWindow, rules: Rules) -> EditResult | Refusal:
    """A sketch with any number of points becomes one realistic run; its ends snap to nodes within 30 m."""
    pts = _sketch_points(sketch=sketch, window=window)
    if isinstance(pts, Refusal):
        return pts
    frame = frame_for(lonlat=pts)
    xy = orient_sketch(window=window, frame=frame, sketch_xy=frame.xy_of(lonlat=pts))
    if float(cumulative_length(xy=xy)[-1]) <= 0:
        return Refusal(reason=RefusalReason.SKETCH_TOO_SHORT, detail={})
    ends = [nearest_node(model=model, lonlat=frame.lonlat_of(xy=xy[[i]])[0], within=SNAP_M) for i in (0, -1)]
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
    chain = [
        n if n is not None else b.new_node(lon=float(ll[k, 0]), lat=float(ll[k, 1]), z=float(coords[k, 2]))
        for n, k in ((ends[0], 0), (ends[1], -1))
    ]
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
    """Re-route one run segment from its previous line, resampled to 6 points with the moved ends replaced."""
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
    return None if isinstance(coords, Refusal) else coords


# --- lifts -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class EditContext:
    """What a lift or node edit plans on: the terrain window, the rules and the session's derive cache."""

    window: DemWindow
    rules: Rules
    cache: DeriveCache


def place_lift(*, model: Model, a: F64, b: F64, lift_type: LiftType, ctx: EditContext) -> EditResult | Refusal:
    """Two clicks in either order; a click within 30 m of a node reuses it; the lower station is the bottom.

    Args:
        model: The design.
        a: One clicked station, lon and lat.
        b: The other clicked station, lon and lat.
        lift_type: The type of the new lift.
        ctx: The terrain window and rules the lift is built on.
    """
    window, rules = ctx.window, ctx.rules
    for p in (a, b):
        if point_z(window=window, lonlat=p) is None:
            return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    na, nb = (nearest_node(model=model, lonlat=p, within=SNAP_M) for p in (a, b))
    if na is not None and na == nb:
        return Refusal(reason=RefusalReason.SAME_STATION, detail={})
    pa = model.nodes[na].lonlat if na is not None else a
    pb = model.nodes[nb].lonlat if nb is not None else b
    geo = build(line=LiftLine(a=pa, b=pb, lift_type=lift_type, origin=LiftOrigin.PLACED), window=window, rules=rules)
    if isinstance(geo, Refusal):
        return geo
    bld = Builder.of(model=model)
    refs = []
    for n, p in ((na, pa), (nb, pb)):
        if n is not None:
            refs.append(n)
        else:
            refs.append(
                bld.new_node(
                    lon=float(p[0]), lat=float(p[1]), z=float(elevation(window=window, lon=p[:1], lat=p[1:2])[0])
                )
            )
    za, zb = bld.nodes[refs[0]].z, bld.nodes[refs[1]].z
    bottom, top = (refs[0], refs[1]) if za <= zb else (refs[1], refs[0])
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
    new = Lift(
        id=old.id,
        name=old.name,
        source=old.source,
        lift_type=lift_type,
        origin=old.origin,
        bottom=old.bottom,
        top=old.top,
        capacity=None,  # a new type is estimated anew
        occupancy=None,
    )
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
    if object_id in b.slopes:
        if capacity is not None:
            msg = "a slope has no capacity to set"
            raise ContractError(msg)
        s = b.slopes[object_id]
        b.slopes[object_id] = Slope(
            id=s.id,
            name=name,
            source=s.source,
            nodes=s.nodes,
            breaks=s.breaks,
            coords=s.coords,
            sketch=s.sketch,
            difficulty=difficulty if difficulty is not None else s.difficulty,
        )
    elif object_id in b.lifts:
        if difficulty is not None:
            msg = "a lift has no difficulty to set"
            raise ContractError(msg)
        x = b.lifts[object_id]
        if capacity is not None and not published_valid(value=capacity):
            return Refusal(reason=RefusalReason.INVALID_CAPACITY, detail={"capacity": capacity})
        elif capacity is not None:
            b.lifts[object_id] = replace(x, name=name, capacity=capacity)
        elif capacity is None:
            b.lifts[object_id] = replace(x, name=name)
        else:
            raise ValueError(capacity)
    else:
        msg = f"unknown object {object_id}"
        raise ContractError(msg)
    return b.done()


def delete_object(*, model: Model, object_id: str) -> Model:
    """Delete a slope or a lift."""
    b = Builder.of(model=model)
    if object_id in b.slopes:
        b.remove_slope(slope_id=object_id)
    else:
        b.remove_lift(lift_id=object_id)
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
        new: F64 | None = seg
        if moved in {a, z}:
            new = route_segment(seg=seg, start=b.nodes[a].lonlat, end=b.nodes[z].lonlat, window=window, rules=rules)
        if new is not None:
            pieces[-1][0].append(z)
            pieces[-1][1].append(new)
            continue
        detached = True
        a2 = b.new_node(lon=float(seg[0, 0]), lat=float(seg[0, 1]), z=float(seg[0, 2])) if a == moved else a
        z2 = b.new_node(lon=float(seg[-1, 0]), lat=float(seg[-1, 1]), z=float(seg[-1, 2])) if z == moved else z
        if a2 != a:
            pieces.append(([a2], []))
        pieces[-1][0].append(z2)
        pieces[-1][1].append(seg)
        if z2 != z:
            pieces.append(([z], []))
    del b.slopes[slope.id]
    first = True
    for piece_nodes, piece_segs in pieces:
        if piece_segs:
            assemble(b=b, base=slope, nodes=piece_nodes, segs=piece_segs, keep_id=first)
            first = False
    return detached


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
        graph: The derived graph, whose hub links tell which slope ends follow the node.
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
        flip = moved_model.nodes[lift.bottom].z > moved_model.nodes[lift.top].z
        rebuilt = Lift(
            id=lift.id,
            name=lift.name,
            source=lift.source,
            lift_type=lift.lift_type,
            origin=lift.origin,
            bottom=lift.top if flip else lift.bottom,
            top=lift.bottom if flip else lift.top,
            capacity=None,  # a rebuilt lift is estimated anew
            occupancy=None,
        )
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
        seg = segs[0] if end == 0 else segs[-1]
        start = b.nodes[node_id].lonlat if end == 0 else b.nodes[s.nodes[-2]].lonlat
        stop = b.nodes[s.nodes[1]].lonlat if end == 0 else b.nodes[node_id].lonlat
        new = route_segment(seg=seg, start=start, end=stop, window=window, rules=rules)
        if new is None:
            detached.append(sid)
            continue
        chain = list(s.nodes)
        chain[end] = node_id
        new_segs = [new, *segs[1:]] if end == 0 else [*segs[:-1], new]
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
        chain = [target if n in group else n for n in s.nodes]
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


def _merge_lifts(
    *, b: Builder, group: set[str], had: dict[str, bool], window: DemWindow, rules: Rules
) -> Model | Refusal:
    """Every lift at a merged node moves to the target, lower station at the bottom, and must stay buildable.

    All are moved first, so each rebuild sees the merged model; had tells which lifts had a pylon layout before.
    """
    target = min(group)  # the merged node keeps the smallest id
    moved: list[tuple[Lift, bool]] = []
    for lift in list(b.lifts.values()):
        if lift.bottom not in group and lift.top not in group:
            continue
        lo = target if lift.bottom in group else lift.bottom
        hi = target if lift.top in group else lift.top
        if b.nodes[lo].z > b.nodes[hi].z:
            lo, hi = hi, lo
        new = Lift(
            id=lift.id,
            name=lift.name,
            source=lift.source,
            lift_type=lift.lift_type,
            origin=lift.origin,
            bottom=lo,
            top=hi,
            capacity=None,
            occupancy=None,
        )
        b.lifts[lift.id] = new
        moved.append((new, had[lift.id]))
    merged = b.done()
    for new, had_solution in moved:
        refused = _rebuild_ok(lift=new, model=merged, window=window, rules=rules, had_solution=had_solution)
        if refused is not None:
            return refused
    return merged


def merge_nodes(
    *, model: Model, node_ids: list[str], window: DemWindow, rules: Rules, cache: DeriveCache
) -> Model | Refusal:
    """Merge into one node at the component-wise median, every slope at it re-routed like a node move.

    Refused above the span limit, where a path would close, or where a slope cannot descend to the merged node.
    """
    refused = _merge_refusal(model=model, node_ids=node_ids)
    if refused is not None:
        return refused
    med = np.median(np.asarray([model.nodes[n].lonlat for n in node_ids]), axis=0)
    z = point_z(window=window, lonlat=med)
    if z is None:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    target = min(node_ids)  # the merged node keeps the smallest id
    group = set(node_ids)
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
        else:
            fused = np.vstack([segs[k - 1], segs[k][1:]])
            assemble(
                b=b,
                base=s,
                nodes=nodes[:k] + nodes[k + 1 :],
                segs=[*segs[: k - 1], fused, *segs[k + 1 :]],
                keep_id=True,
            )
    return b.done()


def cut_connection(*, model: Model, a: str, b_node: str) -> Model | Refusal:
    """Remove the segment joining two adjacent nodes; the path splits into the chains before and after it."""
    for s in model.slopes.values():
        for i in range(len(s.nodes) - 1):
            if {s.nodes[i], s.nodes[i + 1]} == {a, b_node}:
                segs = segments(slope=s)
                bld = Builder.of(model=model)
                del bld.slopes[s.id]
                before, after = (list(s.nodes[: i + 1]), segs[:i]), (list(s.nodes[i + 1 :]), segs[i + 1 :])
                first = True
                for nodes, ss in (before, after):
                    if ss:
                        assemble(b=bld, base=s, nodes=nodes, segs=ss, keep_id=first)
                        first = False
                if s.source_id is not None and first:
                    bld.slopes[s.id] = s
                    bld.remove_slope(slope_id=s.id)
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
