# Copyright (c) 2026 Michael Medek
"""Every user edit of the model: routing a sketch, placing and retyping lifts, renaming, deleting, node and chain edits.

Each returns a new model (or EditResult) as Done, or a Refusal that leaves the session unchanged.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final, TypeVar, assert_never

import numpy as np

from skicore.capacity import CapacityRange, capacity_range
from skicore.constants import CHAIR_SEATS, PERCENT, RESAMPLE_SKETCH_POINTS, STEEP_LONG_M
from skicore.derive import DeriveCache, lift_geometry, measure_line, measure_slope, slope_class
from skicore.errors import ContractError, Done, Refusal
from skicore.geo import F64, LocalFrame, frame_for
from skicore.junctions import slope_arc
from skicore.kinds import (
    RUN_CLASS_ORDER,
    LiftOrigin,
    LiftType,
    Outcome,
    RefusalReason,
    RunClass,
)
from skicore.landing import EditResult, point_z, points_z
from skicore.lifts import LiftGeometry, LiftLine, bottom_first, build
from skicore.model import Builder, Lift, Model, Node, Slope, Source, stretch_of
from skicore.polyline import (
    LineMeasure,
    cumulative_length,
    distinct_points,
    drape,
    measure,
    resample_n,
)
from skicore.router import (
    Corridor,
    RoutedRun,
    admitted,
    build_corridor,
    orient_sketch,
    route_auto,
    route_class,
    sketch_fits,
)
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation, gradient_at

SKETCH_MIN_POINTS: Final = 2  # a sketch needs two distinct points
SOLE_SEGMENT_NODES: Final = 2  # a slope of one segment has its two end nodes only
Named = TypeVar("Named", Slope, Lift)  # an object that carries a name
Kept = TypeVar("Kept")  # a lift's value an edit sets or keeps: its capacity, its seats or its riding down


@dataclass(frozen=True, eq=False)
class EditContext:
    """What a lift, node or chain edit plans on: the terrain window, the rules and the session's derive cache."""

    window: DemWindow
    rules: Rules
    cache: DeriveCache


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
    known = bool(np.isfinite(np.concatenate((drape(frame=frame, window=window, xy=ends), gx, gy))).all())
    if not known:
        return None
    elif known:
        return measure(window=window, frame=frame, xy=xy, gradient_h=h)
    else:
        assert_never(known)


def _final_run(
    *, window: DemWindow, frame: LocalFrame, lonlat: F64, run_class: RunClass, rules: Rules
) -> Done[F64] | Refusal:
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
    elif isinstance(m, LineMeasure):
        ok = admitted(m=m, run_class=run_class, rules=rules)
        if not ok:
            return _not_admitted(m=m, run_class=run_class, rules=rules)
        elif ok:
            return Done(value=np.column_stack([lonlat, elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1])]))
        else:
            assert_never(ok)
    else:
        assert_never(m)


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
    elif others:
        xy = frame_for(lonlat=lonlat[None, :]).xy_of(lonlat=model.lonlats(ids=others))
        d = np.hypot(xy[:, 0], xy[:, 1])
        k = int(np.argmin(d))
        near = d.item(k) <= within
        if near:
            return others[k]
        elif not near:
            return None
        else:
            assert_never(near)
    else:
        msg = "unreachable: there are other nodes or none"
        raise ValueError(msg)


def segments(*, slope: Slope) -> list[F64]:
    """The slope's segments between consecutive chain nodes, each including both end vertices."""
    return [slope.coords[a : b + 1] for a, b in zip(slope.breaks[:-1], slope.breaks[1:], strict=True)]


def beyond_black(
    *, before: Model, after: Model, steep300: tuple[Mapping[str, float], Mapping[str, float]], rules: Rules
) -> Refusal | None:
    """The refusal of an edit that makes a new or changed slope steeper over 300 m than black's cap and than it was.

    Such a slope is no safe piste of any class, while a real run already that steep stays one as long as the edit makes
    it no steeper; a slope that kept its set or mapped difficulty is no steeper and is not judged.

    Args:
        before: The design before the edit.
        after: The design after it.
        steep300: The steepest 300 m window of every slope before and after the edit, %.
        rules: The learned rules with black's cap and the terrain's height noise.
    """
    cap = rules.runs[RunClass.BLACK].cap300
    was, now = steep300
    steepest = next(
        (
            sid
            for sid in sorted(after.slopes)
            if _changed(before=before, sid=sid, coords=after.slopes[sid].coords)
            and after.slopes[sid].difficulty is None
            and now[sid] > cap
            and (sid not in was or steeper(now=now[sid], was=was[sid], rules=rules))
        ),
        None,
    )
    if steepest is None:
        return None
    elif isinstance(steepest, str):
        return Refusal(reason=RefusalReason.TOO_STEEP, detail={"steep": round(now[steepest], 1), "cap": round(cap, 1)})
    else:
        assert_never(steepest)


def steeper(*, now: float, was: float, rules: Rules) -> bool:
    """Whether a line's steepest 300 m window drops more than it did by more than the terrain's height noise.

    Two measures of one stretch of terrain differ by less than that, so only a larger rise is a steeper line.

    Args:
        now: The line's steep300 after the edit, %.
        was: Its steep300 before, %.
        rules: The learned rules with the height noise.
    """
    return (now - was) * STEEP_LONG_M / PERCENT > rules.hubs.level_eps_m


def _changed(*, before: Model, sid: str, coords: F64) -> bool:
    """Whether a slope is new or its line differs from the one it had before the edit."""
    return sid not in before.slopes or not np.array_equal(before.slopes[sid].coords, coords)


def assemble(*, b: Builder, base: Slope, chain: tuple[list[str], list[F64]], keep_id: bool, ctx: EditContext) -> str:
    """Write a chain of segments as one slope; keep_id keeps the base slope's id, name and sources.

    Args:
        b: The builder, changed in place.
        base: The slope the chain was edited from.
        chain: The chain nodes and the segments between them, each including both end vertices.
        keep_id: Whether the slope keeps the base slope's id, name and sources.
        ctx: The terrain window, rules and derive cache the kept difficulty is judged on.
    """
    nodes, segs = chain
    coords = np.vstack([segs[0]] + [s[1:] for s in segs[1:]])
    breaks = np.concatenate([[0], np.cumsum([len(s) - 1 for s in segs])]).astype(int)
    if keep_id:
        sid, name, placeholder, sources = base.id, base.name, base.placeholder, base.sources
    elif not keep_id:
        sid, name, placeholder, sources = b.new_slope_id(), None, False, ()
    else:
        assert_never(keep_id)
    b.slopes[sid] = Slope(
        id=sid,
        name=name,
        placeholder=placeholder,
        sources=sources,
        nodes=tuple(nodes),
        breaks=tuple(int(x) for x in breaks),
        coords=coords,
        sketch=base.sketch,
        difficulty=_kept_difficulty(coords=coords, sources=sources, base=base, ctx=ctx),
    )
    return sid


def _kept_difficulty(*, coords: F64, sources: tuple[Source, ...], base: Slope, ctx: EditContext) -> RunClass | None:
    """A set or published difficulty while the edited line, with its slope's sources, stays within it; else None."""
    if base.difficulty is None:
        return None
    elif isinstance(base.difficulty, RunClass):
        stretch = stretch_of(coords=coords, base=base.coords)
        if stretch:
            return base.difficulty
        elif not stretch:
            return _within_class(coords=(coords, sources), base=base, run_class=base.difficulty, ctx=ctx)
        else:
            assert_never(stretch)
    else:
        assert_never(base.difficulty)


def _within_class(
    *, coords: tuple[F64, tuple[Source, ...]], base: Slope, run_class: RunClass, ctx: EditContext
) -> RunClass | None:
    """The class while the edited line keeps within the class's cap over 300 m or is no steeper than its line was.

    So an edit changes the class only where the new line's terrain demands it: a mapped grade that its real line
    already exceeds holds while the edit makes the line no steeper.

    Args:
        coords: The edited line and the sources of its slope, whose tunnels it may pass through.
        base: The slope before the edit, with the line the class held on.
        run_class: The set or published class.
        ctx: The terrain window, rules and derive cache the lines are measured with.
    """
    rules = ctx.rules
    line, sources = coords
    now = measure_line(coords=line, sources=sources, window=ctx.window, rules=rules, cache=ctx.cache).steep300
    was = measure_slope(slope=base, window=ctx.window, rules=rules, cache=ctx.cache).steep300
    within = now <= rules.runs[run_class].cap300 or not steeper(now=now, was=was, rules=rules)
    if within:
        return run_class
    elif not within:
        return None
    else:
        assert_never(within)


def _assemble_pieces(*, b: Builder, base: Slope, pieces: list[tuple[list[str], list[F64]]], ctx: EditContext) -> None:
    """Write every non-empty piece of a split chain as a slope; the first keeps the base slope's id, name, sources."""
    for i, (nodes, segs) in enumerate([piece for piece in pieces if piece[1]]):
        assemble(b=b, base=base, chain=(nodes, segs), keep_id=i == 0, ctx=ctx)


def joined_at(*, model: Model, nodes: frozenset[str], ctx: EditContext) -> Model:
    """The design with every unbroken chain of slope pieces through the given pass-through nodes joined into one slope.

    Owner rule (nodes stand only where they matter): the chain takes the name, difficulty and id of its single longest
    original piece, the difficulty kept on the joined line as an edit keeps one, and keeps every piece's sources in
    skiing order; the nodes are gone. A chain stops before a piece that would lead it back to one of its own nodes.

    Args:
        model: The design.
        nodes: Pass-through nodes, each with one slope piece arriving, one leaving and no lift station.
        ctx: The terrain window, rules and derive cache the kept difficulty is judged on.
    """
    starting = {s.nodes[0]: s for s in model.slopes.values() if s.nodes[0] in nodes}
    b = Builder.of(model=model)
    for head in [s for s in model.slopes.values() if s.nodes[0] not in nodes]:
        _join_chain(b=b, chain=_chain_from(head=head, starting=starting), nodes=nodes, ctx=ctx)
    return b.done()


def _chain_from(*, head: Slope, starting: Mapping[str, Slope]) -> list[Slope]:
    """The unbroken chain from a slope on: each next slope starts at the pass-through node the last one ends at."""
    chain, seen, last = [head], set(head.nodes), head
    while last.nodes[-1] in starting and not set(starting[last.nodes[-1]].nodes[1:]) & seen:
        last = starting[last.nodes[-1]]
        chain.append(last)
        seen |= set(last.nodes)
    return chain


def _join_chain(*, b: Builder, chain: list[Slope], nodes: frozenset[str], ctx: EditContext) -> None:
    """Write a chain of slopes as one slope without its inner pass-through nodes; one without any stays as it is."""
    inner = [n for s in chain for n in s.nodes[1:]][:-1]
    joins = any(n in nodes for n in inner)
    if joins:
        offsets = np.cumsum([0] + [len(s.coords) - 1 for s in chain[:-1]])
        chain_nodes = [chain[0].nodes[0], *(n for s in chain for n in s.nodes[1:])]
        breaks = [0, *(int(o) + k for s, o in zip(chain, offsets.tolist(), strict=True) for k in s.breaks[1:])]
        kept = [k for k, n in enumerate(chain_nodes) if k in {0, len(chain_nodes) - 1} or n not in nodes]
        coords = np.vstack([chain[0].coords, *(s.coords[1:] for s in chain[1:])])
        sketch = np.vstack([s.sketch for s in chain])
        sketch = sketch[np.concatenate(([True], np.any(sketch[1:] != sketch[:-1], axis=1)))]
        longest = max(chain, key=lambda s: float(slope_arc(slope=s)[-1]))  # the first of equals, the highest
        for s in chain:
            del b.slopes[s.id]  # joined, not deleted: every source lives on in the joined slope
        sources = tuple(x for s in chain for x in s.sources)
        b.slopes[longest.id] = Slope(
            id=longest.id,
            name=longest.name,
            placeholder=longest.placeholder,
            sources=sources,
            nodes=tuple(chain_nodes[k] for k in kept),
            breaks=tuple(breaks[k] for k in kept),
            coords=coords,
            sketch=sketch,
            difficulty=_kept_difficulty(coords=coords, sources=sources, base=longest, ctx=ctx),
        )
    elif not joins:
        pass  # no pass-through node inside the chain: it is one slope as it stands
    else:
        assert_never(joins)


def _node_at(*, b: Builder, node: str | None, lonlat: F64, z: float) -> str:
    """The snapped node, or a new node at the point when there is none to snap to."""
    if node is None:
        return b.new_node(lon=float(lonlat[0]), lat=float(lonlat[1]), z=z)
    elif isinstance(node, str):
        return node
    else:
        assert_never(node)


# --- slopes ----------------------------------------------------------------------------------------------------


def _sketch_points(*, sketch: F64, window: DemWindow) -> Done[F64] | Refusal:
    """The distinct sketch points, each on known terrain."""
    pts = distinct_points(lonlat=sketch)
    if len(pts) < SKETCH_MIN_POINTS:
        return Refusal(reason=RefusalReason.SKETCH_TOO_SHORT, detail={})
    elif len(pts) >= SKETCH_MIN_POINTS:
        z = points_z(window=window, lonlat=pts)
        if z is None:
            return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
        elif isinstance(z, np.ndarray):
            return Done(value=pts)
        else:
            assert_never(z)
    else:
        msg = f"unreachable: {len(pts)} sketch points"
        raise ValueError(msg)


def route_slope(*, model: Model, sketch: F64, window: DemWindow, rules: Rules) -> Done[EditResult] | Refusal:
    """A sketch with any number of points becomes one realistic run; its ends snap to nodes within the snap distance."""
    distinct = _sketch_points(sketch=sketch, window=window)
    if distinct.kind == Outcome.REFUSED:
        return distinct
    elif distinct.kind == Outcome.DONE:
        return _route_oriented(model=model, pts=distinct.value, window=window, rules=rules)
    else:
        assert_never(distinct)


def _route_oriented(*, model: Model, pts: F64, window: DemWindow, rules: Rules) -> Done[EditResult] | Refusal:
    """The distinct sketch points oriented downhill, refused when they span no length."""
    frame = frame_for(lonlat=pts)
    xy = orient_sketch(window=window, frame=frame, sketch_xy=frame.xy_of(lonlat=pts))
    short = float(cumulative_length(xy=xy)[-1]) <= 0
    if short:
        return Refusal(reason=RefusalReason.SKETCH_TOO_SHORT, detail={})
    elif not short:
        return _route_snapped(model=model, frame=frame, xy=xy, window=window, rules=rules)
    else:
        assert_never(short)


def _route_snapped(
    *, model: Model, frame: LocalFrame, xy: F64, window: DemWindow, rules: Rules
) -> Done[EditResult] | Refusal:
    """The oriented sketch with its ends snapped to nodes, routed and finished on them; a sketch on one node refuses."""
    ends = [
        nearest_node(model=model, lonlat=frame.lonlat_of(xy=xy[[i]])[0], within=rules.hubs.merge_m, besides=frozenset())
        for i in (0, -1)
    ]
    loop = ends[0] is not None and ends[0] == ends[1]
    if loop:
        return Refusal(reason=RefusalReason.SKETCH_LOOP, detail={})
    elif not loop:
        _snap_sketch(model=model, frame=frame, xy=xy, ends=ends)
        routed = route_auto(window=window, frame=frame, sketch_xy=xy, rules=rules, classes=RUN_CLASS_ORDER)
        if routed.kind == Outcome.REFUSED:
            return routed
        elif routed.kind == Outcome.DONE:
            res = routed.value
            ll = frame.lonlat_of(xy=res.xy)
            _snap_line(model=model, ll=ll, ends=ends)
            final = _final_run(window=window, frame=frame, lonlat=ll, run_class=res.routed_as, rules=rules)
            if final.kind == Outcome.REFUSED:
                return final
            elif final.kind == Outcome.DONE:
                return _new_slope(model=model, ends=ends, ll=ll, coords=final.value, sketch=frame.lonlat_of(xy=xy))
            else:
                assert_never(final)
        else:
            assert_never(routed)
    else:
        assert_never(loop)


def _snap_sketch(*, model: Model, frame: LocalFrame, xy: F64, ends: list[str | None]) -> None:
    """Move the sketch's ends, in place, onto the nodes they snapped to."""
    for i, n in ((0, ends[0]), (-1, ends[1])):
        if n is not None:
            xy[i] = frame.xy_of(lonlat=model.nodes[n].lonlat[None, :])[0]
        elif n is None:
            pass  # the other case leaves everything as it is
        else:
            assert_never(n)


def _snap_line(*, model: Model, ll: F64, ends: list[str | None]) -> None:
    """Move the routed line's ends, in place, onto the nodes the sketch snapped to."""
    for n, k in ((ends[0], 0), (ends[1], -1)):
        if n is not None:
            ll[k] = model.nodes[n].lonlat
        elif n is None:
            pass  # the other case leaves everything as it is
        else:
            assert_never(n)


def _new_slope(*, model: Model, ends: list[str | None], ll: F64, coords: F64, sketch: F64) -> Done[EditResult]:
    """The finished run as a new slope between its snapped or new end nodes."""
    b = Builder.of(model=model)
    chain = [_node_at(b=b, node=n, lonlat=ll[k], z=float(coords[k, 2])) for n, k in ((ends[0], 0), (ends[1], -1))]
    sid = b.new_slope_id()
    b.slopes[sid] = Slope(
        id=sid,
        name=None,
        placeholder=False,
        sources=(),
        nodes=(chain[0], chain[1]),
        breaks=(0, len(ll) - 1),
        coords=coords,
        sketch=sketch,
        difficulty=None,
    )
    return Done(value=EditResult(model=b.done(), new_id=sid, detached=()))


def route_segment(*, seg: F64, start: F64, end: F64, run_class: RunClass, ctx: EditContext) -> F64 | None:
    """Re-route one run segment from its previous line, resampled to the sketch points with the moved ends replaced.

    It is routed as the slope's class and as the next steeper class only where that class cannot follow, so an edit
    never trades the class for a line that merely follows the old one more closely; None where no class can.

    Args:
        seg: The previous segment, including both end vertices.
        start: Its new top, lon and lat.
        end: Its new bottom, lon and lat.
        run_class: The class of the slope it belongs to.
        ctx: The terrain window and rules it is routed with.
    """
    frame = frame_for(lonlat=np.vstack([seg[:, :2], start[None, :], end[None, :]]))
    sk = resample_n(xy=frame.xy_of(lonlat=seg[:, :2]), n=RESAMPLE_SKETCH_POINTS)
    sk[0] = frame.xy_of(lonlat=start[None, :])[0]
    sk[-1] = frame.xy_of(lonlat=end[None, :])[0]
    cor = _segment_corridor(frame=frame, sketch_xy=sk, ctx=ctx)
    if cor is None:
        return None
    elif isinstance(cor, Corridor):
        classes = RUN_CLASS_ORDER[RUN_CLASS_ORDER.index(run_class) :]
        # Lazily, so the steeper classes are routed only while the easier ones cannot follow.
        lines = (_class_segment(cor=cor, run_class=c, start=start, end=end, ctx=ctx) for c in classes)
        return next((x for x in lines if x is not None), None)
    else:
        assert_never(cor)


def _segment_corridor(*, frame: LocalFrame, sketch_xy: F64, ctx: EditContext) -> Corridor | None:
    """The corridor of a re-routed segment; None for one of no length, beyond the planning budget or off the terrain."""
    routable = float(cumulative_length(xy=sketch_xy)[-1]) > 0 and sketch_fits(sketch_xy=sketch_xy, rules=ctx.rules)
    if routable:
        return build_corridor(window=ctx.window, frame=frame, sketch_xy=sketch_xy, rules=ctx.rules)
    elif not routable:
        return None
    else:
        assert_never(routable)


def _class_segment(*, cor: Corridor, run_class: RunClass, start: F64, end: F64, ctx: EditContext) -> F64 | None:
    """The segment routed as one class on its final ends, held to that class's admission; None where it fails."""
    routed = route_class(window=ctx.window, cor=cor, run_class=run_class, rules=ctx.rules, glide=False).run
    if routed is None:
        return None
    elif isinstance(routed, RoutedRun):
        ll = cor.frame.lonlat_of(xy=routed.xy)
        ll[0], ll[-1] = start, end
        final = _final_run(window=ctx.window, frame=cor.frame, lonlat=ll, run_class=run_class, rules=ctx.rules)
        if final.kind == Outcome.REFUSED:
            return None
        elif final.kind == Outcome.DONE:
            return final.value
        else:
            assert_never(final)
    else:
        assert_never(routed)


def _class_now(*, slope: Slope, ctx: EditContext) -> RunClass:
    """The slope's class before the edit, as the derivation gives it."""
    m = measure_slope(slope=slope, window=ctx.window, rules=ctx.rules, cache=ctx.cache)
    return slope_class(slope=slope, m=m, rules=ctx.rules)


# --- lifts -----------------------------------------------------------------------------------------------------


def place_lift(*, model: Model, a: F64, b: F64, lift_type: LiftType, ctx: EditContext) -> Done[EditResult] | Refusal:
    """Two clicks; a click within the snap distance of a node reuses it; the first is the bottom unless clearly higher.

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
    elif isinstance(z, np.ndarray):
        na, nb = (nearest_node(model=model, lonlat=p, within=rules.hubs.merge_m, besides=frozenset()) for p in clicks)
        same = na is not None and na == nb
        if same:
            return Refusal(reason=RefusalReason.SAME_STATION, detail={})
        elif not same:
            pa, pb = (_station_point(model=model, node=n, click=p) for n, p in ((na, a), (nb, b)))
            line = LiftLine(a=pa, b=pb, lift_type=lift_type, origin=LiftOrigin.PLACED)
            geo = build(line=line, window=window, rules=rules)
            if geo.kind == Outcome.REFUSED:
                return geo
            elif geo.kind == Outcome.DONE:
                return _new_lift(
                    model=model,
                    stations=((na, pa), (nb, pb)),
                    z=z,
                    lift_type=lift_type,
                    eps=rules.hubs.level_eps_m,
                )
            else:
                assert_never(geo)
        else:
            assert_never(same)
    else:
        assert_never(z)


def _new_lift(
    *,
    model: Model,
    stations: tuple[tuple[str | None, F64], tuple[str | None, F64]],
    z: F64,
    lift_type: LiftType,
    eps: float,
) -> Done[EditResult]:
    """A built lift as a new lift between its snapped or new station nodes, oriented by the one lift rule.

    Args:
        model: The design.
        stations: Each clicked station's snapped node (None for none) and its point, in the order clicked.
        z: The terrain elevation under each click.
        lift_type: The type of the new lift.
        eps: The terrain's height noise, m.
    """
    bld = Builder.of(model=model)
    refs = [_node_at(b=bld, node=n, lonlat=p, z=z.item(i)) for i, (n, p) in enumerate(stations)]
    bottom, top = _upright(nodes=bld.nodes, a=refs[0], b=refs[1], eps=eps)
    lid = bld.new_lift_id()
    bld.lifts[lid] = Lift(
        id=lid,
        name=None,
        placeholder=False,
        sources=(),
        lift_type=lift_type,
        bottom=bottom,
        top=top,
        capacity=None,
        seats=None,
        rides_down=False,  # a placed lift rides up only until Edit sets it to ride down (owner rule)
    )
    return Done(value=EditResult(model=bld.done(), new_id=lid, detached=()))


def _station_point(*, model: Model, node: str | None, click: F64) -> F64:
    """Where a station stands: at the node a click snapped to, else at the click."""
    if node is None:
        return click
    elif isinstance(node, str):
        return model.nodes[node].lonlat
    else:
        assert_never(node)


def _upright(*, nodes: Mapping[str, Node], a: str, b: str, eps: float) -> tuple[str, str]:
    """Two stations as (bottom, top): the first is the bottom unless it lies higher than the second beyond the noise."""
    up = bottom_first(z=np.asarray((nodes[a].z, nodes[b].z), dtype=np.float64), eps=eps)
    if up:
        return a, b
    elif not up:
        return b, a
    else:
        assert_never(up)


def _reestimated(*, old: Lift, new: Lift, before: Mapping[str, Node], after: Mapping[str, Node]) -> Lift:
    """A lift after an edit: its published or set capacity holds until its type changes or a station moves.

    Args:
        old: The lift before the edit.
        new: The lift after the edit, with its new type and stations.
        before: The nodes before the edit, where the old stations stand.
        after: The nodes after the edit, where the new stations stand.
    """
    unchanged = (
        new.lift_type == old.lift_type
        and _same_place(a=before[old.bottom], b=after[new.bottom])
        and _same_place(a=before[old.top], b=after[new.top])
    )
    if unchanged:
        return new
    elif not unchanged:
        return replace(new, capacity=None)
    else:
        assert_never(unchanged)


def _retyped(*, lift: Lift, lift_type: LiftType) -> Lift:
    """A lift as another type: its published or set seats and its riding down hold until its type changes.

    Then the new type's carrier size applies and it rides up only; retyped to its own type, it keeps them.
    """
    retyped = lift_type != lift.lift_type
    if retyped:
        return replace(lift, lift_type=lift_type, seats=None, rides_down=False)
    elif not retyped:
        return lift
    else:
        assert_never(retyped)


def _same_place(*, a: Node, b: Node) -> bool:
    """Whether two nodes stand at exactly the same point, so a station did not move."""
    return (a.lon, a.lat, a.z) == (b.lon, b.lat, b.z)


def _edited_build(*, lift: Lift, model: Model, window: DemWindow, rules: Rules) -> Done[LiftGeometry] | Refusal:
    """A lift after the user's edit, judged as the user placed it, so the edit is refused and never breaks a contract.

    Only a real lift shorter than three minimum spacings keeps the straight cable its data gives it, on known terrain.
    """
    a, b = model.nodes[lift.bottom].lonlat, model.nodes[lift.top].lonlat
    placed = build(
        line=LiftLine(a=a, b=b, lift_type=lift.lift_type, origin=LiftOrigin.PLACED), window=window, rules=rules
    )
    short_real = (
        lift.origin == LiftOrigin.REAL
        and placed.kind == Outcome.REFUSED
        and placed.reason == RefusalReason.LIFT_TOO_SHORT
    )
    if short_real:
        return build(
            line=LiftLine(a=a, b=b, lift_type=lift.lift_type, origin=LiftOrigin.REAL), window=window, rules=rules
        )
    elif not short_real:
        return placed
    else:
        assert_never(short_real)


def _rebuild_ok(*, lift: Lift, model: Model, window: DemWindow, rules: Rules, had_solution: bool) -> Refusal | None:
    """A moved or retyped lift must still be buildable; a short real lift only refuses if it loses a layout it had."""
    geo = _edited_build(lift=lift, model=model, window=window, rules=rules)
    if geo.kind == Outcome.REFUSED:
        return geo
    elif geo.kind == Outcome.DONE:
        lost = had_solution and geo.value.solution is None
        if lost:
            return Refusal(reason=RefusalReason.NO_PYLON_SOLUTION, detail={})
        elif not lost:
            return None
        else:
            assert_never(lost)
    else:
        assert_never(geo)


def change_lift_type(*, model: Model, lift_id: str, lift_type: LiftType, ctx: EditContext) -> Done[Model] | Refusal:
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
    new = _reestimated(old=old, new=_retyped(lift=old, lift_type=lift_type), before=model.nodes, after=model.nodes)
    refused = _rebuild_ok(lift=new, model=model, window=window, rules=rules, had_solution=had)
    if isinstance(refused, Refusal):
        return refused
    elif refused is None:
        b = Builder.of(model=model)
        b.lifts[lift_id] = new
        return Done(value=b.done())
    else:
        assert_never(refused)


def _with_name(*, obj: Named, name: str | None) -> Named:
    """The object with the name the user set, which is never a placeholder; None keeps its name as it is."""
    if name is None:
        return obj
    elif isinstance(name, str):
        return replace(obj, name=name, placeholder=False)
    else:
        assert_never(name)


@dataclass(frozen=True)
class PropertyEdit:
    """What one edit of an object's properties sets; each None keeps the current value."""

    name: str | None
    difficulty: RunClass | None  # a slope's
    capacity: float | None  # a lift's, persons per hour
    seats: int | None  # a chairlift's, persons per chair
    rides_down: bool | None  # a lift's


def edit(*, model: Model, object_id: str, props: PropertyEdit) -> Done[Model] | Refusal:
    """Set an object's name, and a slope's difficulty or a lift's capacity, seats and whether it rides down.

    A circulating lift's capacity is a whole number of capacity steps within its type's range and an aerial tram has
    none to set; anything else is refused, the only refusals. Any lift of any type may be set to ride down or not. A chairlift's seats
    are one of the chair sizes, as Edit offers them. A set value holds as the model states.
    """
    b = Builder.of(model=model)
    _known_object(model=model, object_id=object_id)
    if object_id in b.slopes:
        b.slopes[object_id] = _edited_slope(slope=_with_name(obj=b.slopes[object_id], name=props.name), props=props)
    elif object_id in b.lifts:
        lift = _edited_lift(lift=_with_name(obj=b.lifts[object_id], name=props.name), props=props)
        if isinstance(lift, Refusal):
            return lift
        elif isinstance(lift, Lift):
            b.lifts[object_id] = lift
        else:
            assert_never(lift)
    else:
        msg = f"unreachable: {object_id} is a known object"
        raise ValueError(msg)
    return Done(value=b.done())


def _edited_slope(*, slope: Slope, props: PropertyEdit) -> Slope:
    """A slope with the difficulty an edit sets; a capacity, seats or riding down are no slope's, a broken contract."""
    if props.capacity is not None or props.seats is not None or props.rides_down is not None:
        msg = "a slope has no capacity, seats or riding down to set"
        raise ContractError(msg)
    elif props.difficulty is None:
        return slope
    elif isinstance(props.difficulty, RunClass):
        return replace(slope, difficulty=props.difficulty)
    else:
        assert_never(props.difficulty)


def _edited_lift(*, lift: Lift, props: PropertyEdit) -> Lift | Refusal:
    """A lift with the capacity, seats and riding down an edit sets, or the refusal of one no lift of its type can hold.

    Seats on another type than a chairlift, or of no chair size, are a broken contract: Edit offers none.
    """
    capacity, seats, down = props.capacity, props.seats, props.rides_down
    refused = _capacity_refusal(lift_type=lift.lift_type, capacity=capacity)
    seated = seats is None or (lift.lift_type == LiftType.CHAIRLIFT and seats in CHAIR_SEATS)
    if props.difficulty is not None:
        msg = "a lift has no difficulty to set"
        raise ContractError(msg)
    elif not seated:
        msg = f"a {lift.lift_type} takes no {seats} seats; only a chairlift seats one of {CHAIR_SEATS}"
        raise ContractError(msg)
    elif isinstance(refused, Refusal):
        return refused
    elif refused is None:
        return replace(
            lift,
            capacity=_set_or_kept(value=capacity, current=lift.capacity),
            seats=_set_or_kept(value=seats, current=lift.seats),
            rides_down=_kept_flag(value=down, current=lift.rides_down),
        )
    else:
        assert_never(refused)


def _capacity_refusal(*, lift_type: LiftType, capacity: float | None) -> Refusal | None:
    """The refusal of a capacity no edit sets; None where the edit sets none or one it may.

    An aerial tram's capacity follows from its length, so any is refused; a circulating lift's is a whole number of
    capacity steps within its type's range.
    """
    span = capacity_range(lift_type=lift_type)
    if capacity is None:
        return None
    elif span is None:
        return Refusal(reason=RefusalReason.TRAM_CAPACITY, detail={"capacity": capacity})
    elif isinstance(span, CapacityRange):
        return _off_range(capacity=capacity, span=span)
    else:
        assert_never(span)


def _off_range(*, capacity: float, span: CapacityRange) -> Refusal | None:
    """The refusal of a capacity that is no whole number of steps within the range; else None."""
    within = capacity % span.step == 0 and span.least <= capacity <= span.greatest
    if within:
        return None
    elif not within:
        return Refusal(
            reason=RefusalReason.INVALID_CAPACITY,
            detail={"capacity": capacity, "least": span.least, "greatest": span.greatest, "step": span.step},
        )
    else:
        assert_never(within)


def _kept_flag(*, value: bool | None, current: bool) -> bool:
    """The flag an edit sets, or the current one where it sets none."""
    if value is None:
        return current
    elif isinstance(value, bool):
        return value
    else:
        assert_never(value)


def _set_or_kept(*, value: Kept | None, current: Kept | None) -> Kept | None:
    """The value an edit sets, or the current one where it sets none."""
    if value is None:
        return current
    elif value is not None:
        return value
    else:
        msg = "unreachable: an edit sets a value or none"
        raise ValueError(msg)


def _known_object(*, model: Model, object_id: str) -> None:
    """An object id from the main thread names a slope or a lift; any other is a broken contract."""
    known = object_id in model.slopes or object_id in model.lifts
    if not known:
        msg = f"unknown object {object_id}"
        raise ContractError(msg)
    elif known:
        return
    else:
        assert_never(known)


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


def _reroute_chain(*, b: Builder, slope: Slope, moved: str, ctx: EditContext) -> bool:
    """Re-route the segments touching the moved node, and tell whether the slope detached.

    A segment that cannot follow keeps its exact geometry and ends on a new node at its old end, which detaches the
    slope there.
    """
    segs = segments(slope=slope)
    nodes = list(slope.nodes)
    run_class = _class_now(slope=slope, ctx=ctx)
    pieces: list[tuple[list[str], list[F64]]] = [([nodes[0]], [])]
    detached = False
    for i, seg in enumerate(segs):
        a, z = nodes[i], nodes[i + 1]
        touched = moved in {a, z}
        new: F64 | None
        if touched:
            new = route_segment(seg=seg, start=b.nodes[a].lonlat, end=b.nodes[z].lonlat, run_class=run_class, ctx=ctx)
        elif not touched:
            new = seg
        else:
            assert_never(touched)
        if isinstance(new, np.ndarray):
            pieces[-1][0].append(z)
            pieces[-1][1].append(new)
        elif new is None:
            detached = True
            a2 = _left_end(b=b, node=a, moved=moved, at=seg[0])
            z2 = _left_end(b=b, node=z, moved=moved, at=seg[-1])
            # A left end that is a new node starts a piece of its own, before and after the kept segment.
            pieces.extend([([a2], [])] * (a2 != a))
            pieces[-1][0].append(z2)
            pieces[-1][1].append(seg)
            pieces.extend([([z], [])] * (z2 != z))
        else:
            assert_never(new)
    del b.slopes[slope.id]
    _assemble_pieces(b=b, base=slope, pieces=pieces, ctx=ctx)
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


def move_node(*, model: Model, node_id: str, to: F64, ctx: EditContext) -> Done[EditResult] | Refusal:
    """Move a node: every lift at it is rebuilt, every slope through it is re-routed, and nothing else moves.

    Slopes that cannot follow keep their geometry and detach. The move is refused only if a lift would lose its layout.

    Args:
        model: The design.
        node_id: The node to move.
        to: Its new place, lon and lat.
        ctx: The terrain window, rules and derive cache the edit plans on.
    """
    window = ctx.window
    z = point_z(window=window, lonlat=to)
    if z is None:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    elif isinstance(z, float):
        node = Node(id=node_id, lon=float(to[0]), lat=float(to[1]), z=z)
        return _move_to(model=model, node=node, ctx=ctx)
    else:
        assert_never(z)


def _move_to(*, model: Model, node: Node, ctx: EditContext) -> Done[EditResult] | Refusal:
    """The node at its new place: its lifts rebuilt, refused when one loses its layout; then its slopes re-routed."""
    node_id = node.id
    b = Builder.of(model=model)
    b.nodes[node_id] = node
    moved_model = b.done()
    at_node = [x for x in model.lifts.values() if node_id in {x.bottom, x.top}]
    # Lazily, so the lifts are rebuilt in order and the first refusal stops the rebuilds, as each rebuild writes b.
    rebuilds = (_rebuild_moved(b=b, lift=x, model=model, moved_model=moved_model, ctx=ctx) for x in at_node)
    refused = next((r for r in rebuilds if r is not None), None)
    if isinstance(refused, Refusal):
        return refused
    elif refused is None:
        # Re-routing has effects on the builder: every slope through the node is visited, the detached ones kept.
        detached = [
            s.id
            for s in list(b.slopes.values())
            if node_id in s.nodes and _reroute_chain(b=b, slope=s, moved=node_id, ctx=ctx)
        ]
        return Done(value=EditResult(model=b.done(), new_id=node_id, detached=tuple(dict.fromkeys(detached))))
    else:
        assert_never(refused)


def _rebuild_moved(*, b: Builder, lift: Lift, model: Model, moved_model: Model, ctx: EditContext) -> Refusal | None:
    """Write a lift at the moved node into the builder, oriented by the one lift rule, and tell whether it refuses.

    Args:
        b: The builder of the moved design, changed in place.
        lift: A lift with a station at the moved node.
        model: The design before the move.
        moved_model: The design with the node at its new place.
        ctx: The terrain window, rules and derive cache the lift is rebuilt with.
    """
    window, rules, cache = ctx.window, ctx.rules, ctx.cache
    had = lift_geometry(lift=lift, model=model, window=window, rules=rules, cache=cache).solution is not None
    bottom, top = _upright(nodes=moved_model.nodes, a=lift.bottom, b=lift.top, eps=rules.hubs.level_eps_m)
    rebuilt = _reestimated(
        old=lift, new=replace(lift, bottom=bottom, top=top), before=model.nodes, after=moved_model.nodes
    )
    b.lifts[rebuilt.id] = rebuilt
    return _rebuild_ok(lift=rebuilt, model=moved_model, window=window, rules=rules, had_solution=had)


# --- chain operations ------------------------------------------------------------------------------------------


def _merge_refusal(*, model: Model, node_ids: list[str], rules: Rules) -> Refusal | None:
    """Why nodes cannot become one: a lift's two stations, a span beyond the walk distance, or a path that would close.

    Two nodes farther apart than the longest real walk between two places (the learned walk distance) are no single
    place.
    """
    group = set(node_ids)
    # A lift's two stations never become one node, whatever their distance; this is checked before the span.
    stations = any(x.bottom in group and x.top in group for x in model.lifts.values())
    if stations:
        return Refusal(reason=RefusalReason.MERGE_LIFT_STATIONS, detail={})
    elif not stations:
        return _span_refusal(model=model, node_ids=node_ids, group=group, rules=rules)
    else:
        assert_never(stations)


def _span_refusal(*, model: Model, node_ids: list[str], group: set[str], rules: Rules) -> Refusal | None:
    """Why nodes no lift joins cannot become one: a span beyond the walk distance, or a path that would close."""
    pts = np.asarray([model.nodes[n].lonlat for n in node_ids])
    xy = frame_for(lonlat=pts).xy_of(lonlat=pts)
    span = float(np.max(np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])))
    limit = rules.hubs.walk_m
    wide = span > limit
    if wide:
        return Refusal(reason=RefusalReason.MERGE_SPAN_TOO_LARGE, detail={"span": round(span), "limit": round(limit)})
    elif not wide:
        closes = any(_closes_loop(slope=s, group=group) for s in model.slopes.values())
        if closes:
            return Refusal(reason=RefusalReason.MERGE_CLOSES_LOOP, detail={})  # the path would turn into a loop
        elif not closes:
            return None
        else:
            assert_never(closes)
    else:
        assert_never(wide)


def _closes_loop(*, slope: Slope, group: set[str]) -> bool:
    """Whether merging the nodes would turn the slope's path into a loop."""
    idx = [i for i, n in enumerate(slope.nodes) if n in group]
    return len(idx) > 1 and (max(idx) - min(idx) > 1 or len(slope.nodes) == SOLE_SEGMENT_NODES)


def _merge_slopes(*, b: Builder, group: set[str], target: str, ctx: EditContext) -> Refusal | None:
    """Every chain through a merged node passes the target at its new place, re-routed like a node move.

    A segment whose ends stay where they are keeps its line, one between two merged nodes collapses, and every other
    segment at the target is re-routed to it; a segment that cannot descend there refuses the whole merge.

    Args:
        b: The builder holding the target at its new place, changed in place.
        group: The merged nodes.
        target: The node they become.
        ctx: The terrain window, rules and derive cache the slopes are re-routed with.

    Returns:
        None, or the refusal when a slope cannot follow.
    """
    through = [s for s in list(b.slopes.values()) if group & set(s.nodes)]
    # Lazily, so the slopes are written in order and the first refusal stops the merge, as each one writes b.
    merges = (
        _merge_slope(
            b=b,
            slope=s,
            chain=[_merged(node=n, group=group, target=target) for n in s.nodes],
            ctx=ctx,
        )
        for s in through
    )
    return next((r for r in merges if r is not None), None)


def _merge_slope(*, b: Builder, slope: Slope, chain: list[str], ctx: EditContext) -> Refusal | None:
    """One chain through a merged node written along its merged nodes, or the refusal when a segment cannot descend.

    Args:
        b: The builder holding the target at its new place, changed in place.
        slope: The slope through a merged node.
        chain: Its chain nodes after the merge.
        ctx: The terrain window, rules and derive cache it is re-routed with.
    """
    run_class = _class_now(slope=slope, ctx=ctx)
    nodes, segs = [chain[0]], []
    # The segment between two merged nodes collapses into the target.
    kept = [(seg, chain[i], chain[i + 1]) for i, seg in enumerate(segments(slope=slope)) if chain[i] != chain[i + 1]]
    for seg, a, z in kept:
        start, end = b.nodes[a].lonlat, b.nodes[z].lonlat
        new: F64 | None = seg
        if not (np.array_equal(seg[0, :2], start) and np.array_equal(seg[-1, :2], end)):
            new = route_segment(seg=seg, start=start, end=end, run_class=run_class, ctx=ctx)
        elif np.array_equal(seg[0, :2], start) and np.array_equal(seg[-1, :2], end):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
        if new is None:
            return Refusal(reason=RefusalReason.MERGE_NO_DESCENT, detail={})
        elif isinstance(new, np.ndarray):
            nodes.append(z)
            segs.append(new)
        else:
            assert_never(new)
    assemble(b=b, base=slope, chain=(nodes, segs), keep_id=True, ctx=ctx)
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
    *, b: Builder, before: Mapping[str, Node], group: set[str], had: dict[str, bool], ctx: EditContext
) -> Done[Model] | Refusal:
    """Every lift at a merged node moves to the target, oriented by the one lift rule, and must stay buildable.

    All are moved first, so each rebuild sees the merged model; had tells which lifts had a pylon layout before.
    """
    target = _merge_target(group=group)
    moved: list[tuple[Lift, bool]] = []
    for lift in [x for x in list(b.lifts.values()) if x.bottom in group or x.top in group]:
        bottom, top = _upright(
            nodes=b.nodes,
            a=_merged(node=lift.bottom, group=group, target=target),
            b=_merged(node=lift.top, group=group, target=target),
            eps=ctx.rules.hubs.level_eps_m,
        )
        new = _reestimated(old=lift, new=replace(lift, bottom=bottom, top=top), before=before, after=b.nodes)
        b.lifts[lift.id] = new
        moved.append((new, had[lift.id]))
    merged = b.done()
    rebuilds = (
        _rebuild_ok(lift=new, model=merged, window=ctx.window, rules=ctx.rules, had_solution=had_solution)
        for new, had_solution in moved
    )
    refused = next((r for r in rebuilds if r is not None), None)
    if isinstance(refused, Refusal):
        return refused
    elif refused is None:
        return Done(value=merged)
    else:
        assert_never(refused)


def merge_nodes(*, model: Model, node_ids: list[str], ctx: EditContext) -> Done[Model] | Refusal:
    """Merge into one node at the component-wise median, every slope at it re-routed like a node move.

    Refused above the walk distance, where a path would close, or where a slope cannot descend to the merged node.
    """
    refused = _merge_refusal(model=model, node_ids=node_ids, rules=ctx.rules)
    if isinstance(refused, Refusal):
        return refused
    elif refused is None:
        med = np.median(np.asarray([model.nodes[n].lonlat for n in node_ids]), axis=0)
        z = point_z(window=ctx.window, lonlat=med)
        if z is None:
            return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
        elif isinstance(z, float):
            return _merge_at(model=model, node_ids=node_ids, med=med, z=z, ctx=ctx)
        else:
            assert_never(z)
    else:
        assert_never(refused)


def _merge_at(*, model: Model, node_ids: list[str], med: F64, z: float, ctx: EditContext) -> Done[Model] | Refusal:
    """The merge at the median point on known terrain: its slopes re-routed, then its lifts rebuilt.

    Args:
        model: The design.
        node_ids: The nodes to merge.
        med: Their component-wise median, lon and lat.
        z: The terrain elevation there.
        ctx: The terrain window, rules and derive cache the edit plans on.
    """
    window, rules, cache = ctx.window, ctx.rules, ctx.cache
    group = set(node_ids)
    target = _merge_target(group=group)
    had = {
        x.id: lift_geometry(lift=x, model=model, window=window, rules=rules, cache=cache).solution is not None
        for x in model.lifts.values()
        if x.bottom in group or x.top in group
    }
    b = Builder.of(model=model)
    b.nodes[target] = Node(id=target, lon=float(med[0]), lat=float(med[1]), z=z)
    refused = _merge_slopes(b=b, group=group, target=target, ctx=ctx)
    if isinstance(refused, Refusal):
        return refused
    elif refused is None:
        for n in node_ids:
            if n != target:
                del b.nodes[n]
            elif n == target:
                pass  # the other case leaves everything as it is
            else:
                msg = "unreachable: the condition holds or not"
                raise ValueError(msg)
        return _merge_lifts(b=b, before=model.nodes, group=group, had=had, ctx=ctx)
    else:
        assert_never(refused)


def _users(*, model: Model, node_id: str) -> tuple[list[str], list[str]]:
    return [s.id for s in model.slopes.values() if node_id in s.nodes], [
        x.id for x in model.lifts.values() if node_id in {x.bottom, x.top}
    ]


def delete_nodes(*, model: Model, node_ids: list[str], ctx: EditContext) -> Done[Model] | Refusal:
    """Delete nodes: an interior node fuses its two segments, a clean end of a multi-segment path trims it.

    Stations, shared junctions and sole segments cannot be deleted this way.
    """
    b = Builder.of(model=model)
    # Lazily, so the nodes are deleted in order and the first refusal stops the deletion, as each one writes b.
    refusals = (_delete_node(b=b, node_id=nid, ctx=ctx) for nid in node_ids)
    refused = next((r for r in refusals if r is not None), None)
    if isinstance(refused, Refusal):
        return refused
    elif refused is None:
        return Done(value=b.done())
    else:
        assert_never(refused)


def _delete_node(*, b: Builder, node_id: str, ctx: EditContext) -> Refusal | None:
    """Delete one node from the builder's design, or refuse a station or a shared junction."""
    current = b.done()
    slopes, lifts = _users(model=current, node_id=node_id)
    if lifts:
        return Refusal(reason=RefusalReason.NODE_NOT_DELETABLE, detail={"why": "lift station"})
    elif len(slopes) != 1:
        return Refusal(reason=RefusalReason.NODE_NOT_DELETABLE, detail={"why": "shared junction"})
    elif len(slopes) == 1:
        return _delete_chain_node(b=b, slope=current.slopes[slopes[0]], node_id=node_id, ctx=ctx)
    else:
        msg = f"unreachable: {len(slopes)} slopes at node {node_id}"
        raise ValueError(msg)


def _delete_chain_node(*, b: Builder, slope: Slope, node_id: str, ctx: EditContext) -> Refusal | None:
    """Trim a clean end of the one slope through the node or fuse its two segments there; a sole segment refuses."""
    s = slope
    k = s.nodes.index(node_id)
    segs = segments(slope=s)
    if len(segs) == 1:
        return Refusal(reason=RefusalReason.NODE_NOT_DELETABLE, detail={"why": "sole segment"})
    elif len(segs) != 1:
        nodes = list(s.nodes)
        if k == 0:
            assemble(b=b, base=s, chain=(nodes[1:], segs[1:]), keep_id=True, ctx=ctx)
        elif k == len(nodes) - 1:
            assemble(b=b, base=s, chain=(nodes[:-1], segs[:-1]), keep_id=True, ctx=ctx)
        elif 0 < k < len(nodes) - 1:
            fused = np.vstack([segs[k - 1], segs[k][1:]])
            assemble(
                b=b,
                base=s,
                chain=(nodes[:k] + nodes[k + 1 :], [*segs[: k - 1], fused, *segs[k + 1 :]]),
                keep_id=True,
                ctx=ctx,
            )
        else:
            msg = f"unreachable: chain index {k}"
            raise ValueError(msg)
        return None
    else:
        msg = f"unreachable: {len(segs)} segments"
        raise ValueError(msg)


def cut_connection(*, model: Model, a: str, b_node: str, ctx: EditContext) -> Done[Model] | Refusal:
    """Remove the segment joining two adjacent nodes; the path splits into the chains before and after it."""
    hit = next(
        (
            (s, i)
            for s in model.slopes.values()
            for i in range(len(s.nodes) - 1)
            if {s.nodes[i], s.nodes[i + 1]} == {a, b_node}
        ),
        None,
    )
    if hit is None:
        return Refusal(reason=RefusalReason.NOT_ADJACENT, detail={})
    elif isinstance(hit, tuple):
        return _cut(model=model, slope=hit[0], i=hit[1], ctx=ctx)
    else:
        assert_never(hit)


def _cut(*, model: Model, slope: Slope, i: int, ctx: EditContext) -> Done[Model]:
    """The slope split at its segment i, which goes; a slope of that sole segment goes as a whole."""
    s = slope
    segs = segments(slope=s)
    bld = Builder.of(model=model)
    pieces = [(list(s.nodes[: i + 1]), segs[:i]), (list(s.nodes[i + 1 :]), segs[i + 1 :])]
    remains = any(ss for _, ss in pieces)
    if remains:
        del bld.slopes[s.id]
        _assemble_pieces(b=bld, base=s, pieces=pieces, ctx=ctx)
    elif not remains:  # its sole segment: the slope goes, and a real one is remembered as deleted
        bld.remove_slope(slope_id=s.id)
    else:
        assert_never(remains)
    return Done(value=bld.done())
