# Copyright (c) 2026 Michael Medek
"""The one function that derives everything from the model; nothing else computes derived data.

It derives classes, lift geometry, graph, core flags, capacities, widths, names and stats.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TypeAliasType, assert_never

import numpy as np

from skicore.areas import AreaData
from skicore.capacity import CapacityRange, capacity_range, carrier_spacing, carriers, held_carriers, lift_capacity
from skicore.classify import classify
from skicore.cores import CoreGroup, Homes, ResortCore, lift_homes, resort_core
from skicore.crossings import crossing_covers, laying_order, lift_crossings
from skicore.earthwork import SideCut, needs_unrealistic, side_cut
from skicore.errors import ContractError
from skicore.geo import F64, frame_for, memoized
from skicore.glide import (
    GlideMemo,
    Joins,
    entry_heads,
    joins_of,
    memo_glide,
    new_glide_memo,
    node_head,
    profile_key,
    prune_glides,
    slope_passes,
)
from skicore.grading import (
    GradedMemo,
    SlopeGrading,
    StoodLifts,
    graded_design,
    graded_triangles,
    new_graded_memo,
    prune_graded,
)
from skicore.graph import Core, SkiGraph, build_graph, core
from skicore.kinds import Outcome, Reach, RunClass, Stage
from skicore.lifts import (
    NOTHING_BENEATH,
    Beneath,
    LiftGeometry,
    LiftLine,
    build,
    build_over,
    graded_plan,
    graded_under,
    layout_warnings,
    range_notes,
)
from skicore.loading import mapped_end_tol, mapped_node_tol, same_object_tol
from skicore.model import Builder, Lift, Model, Slope, Source
from skicore.places import ObjectNames
from skicore.polyline import LineMeasure, measure, sub_measure
from skicore.progress import Progress
from skicore.rules import Rules
from skicore.stations import station_covers, station_levels, station_shifts, stepped_ends
from skicore.terrain import DemWindow
from skicore.tunnels import Tunnel, find_tunnels, passed, through_tunnels
from skicore.width import run_widths

# The loaded area ids, and every real lift's id with its source id.
HomesKey = TypeAliasType("HomesKey", tuple[tuple[str, ...], tuple[tuple[str, str], ...]])


@dataclass
class DeriveCache:
    """Pure functions of geometry, memoised across derivations and pruned to the current model."""

    measures: dict[bytes, LineMeasure]
    lifts: dict[tuple[str, bytes], LiftGeometry]
    glides: GlideMemo
    tunnels: dict[bytes, tuple[Tunnel, ...]]  # by a real run's imported line
    mapped: dict[bytes, bool]  # whether a slope is skied as mapped, by its plan line, sources and chain vertices
    graded: GradedMemo  # every slope's and platform's graded rows
    # The lift keys the derivation before the last one used, kept through one more pruning, so an undo, which derives
    # that design again, reuses its layouts instead of laying every lift out anew.
    previous_lifts: set[tuple[str, bytes]]
    # The loaded resorts of every real lift, by the loaded areas and the real lifts' sources: the latest and the one
    # before it, so an edit matches no lift again and an undo of a deletion reuses the match before it.
    homes: dict[HomesKey, Homes]


def new_cache() -> DeriveCache:
    """An empty cache, one per session."""
    return DeriveCache(
        measures={},
        lifts={},
        glides=new_glide_memo(),
        tunnels={},
        mapped={},
        graded=new_graded_memo(),
        previous_lifts=set(),
        homes={},
    )


def cached_homes(
    *, cache: DeriveCache, model: Model, areas: Mapping[str, AreaData], tol: float, merge_m: float
) -> Homes:
    """Per real lift, the loaded resorts that list its feature, matched once per set of areas and real lift sources.

    Args:
        cache: The session's cache, which keeps the latest match and the one before it.
        model: The design.
        areas: The loaded resorts by id.
        tol: The same-object tolerance that matches a real lift to its loaded feature, m.
        merge_m: The learned merge distance, which keeps a piste mapped again out of the import, m.
    """
    key = (tuple(sorted(areas)), tuple(sorted((x.id, s.id) for x in model.lifts.values() for s in x.sources)))
    hit = key in cache.homes
    if hit:
        homes = cache.homes[key]
    elif not hit:
        homes = lift_homes(model=model, areas=list(areas.values()), tol=tol, merge_m=merge_m)
    else:
        assert_never(hit)
    before = [(k, v) for k, v in cache.homes.items() if k != key]
    cache.homes = dict([*before[-1:], (key, homes)])
    return homes


def in_core(*, reach: Reach | None) -> bool | None:
    """Whether an object lies inside a core area, from how it stands to them; None while none exists.

    Args:
        reach: How the object stands to the core areas.
    """
    if reach is None:
        return None
    elif isinstance(reach, Reach):
        return reach == Reach.CORE
    else:
        assert_never(reach)


@dataclass(frozen=True, eq=False)
class SegmentInfo:
    """One segment of a slope between consecutive chain nodes, with its own figures and warnings.

    Its measure, the class its own terrain gives, and the push and side cut of its stretch, each None where it glides
    or keeps within the cut limit.
    """

    m: LineMeasure
    terrain_class: RunClass
    push: float | None
    earthwork: SideCut | None


@dataclass(frozen=True, eq=False)
class SlopeInfo:
    """One slope's derived facts: its class, measure, width, core flags, push, earthwork and name."""

    run_class: RunClass
    m: LineMeasure
    width: F64  # terrain-feasible, never above it
    reach: Reach | None  # its longest segment's; None while no core area exists to judge by
    push: float | None  # m of head a skier pushes on a slope that is not real, beyond the height noise; else None
    earthwork: SideCut | None  # the side cut of a slope off its mapped line needing unrealistic earthwork; else None
    name: str
    segments: tuple[SegmentInfo, ...]  # one per pair of consecutive chain nodes, top first
    tunnels: tuple[Tunnel, ...]  # the tunnels its line passes through, in skiing order

    @property
    def in_core(self) -> bool | None:
        """Whether the slope lies inside a core area; None while none exists."""
        return in_core(reach=self.reach)


@dataclass(frozen=True, eq=False)
class LiftInfo:
    """One lift's derived facts: its geometry, capacity, range notes, core flags and name."""

    geo: LiftGeometry
    capacity: float  # persons per hour
    persons: int  # per chair, cabin or hanger: its published or set persons, else its type's
    speed: float  # m/s, the horizontal line speed v = L / T
    carrier_spacing: float | None  # whole m between carriers along the rope; None for a shuttle of two cabins
    capacity_range: CapacityRange | None  # the capacities an edit may set; None for a shuttle, which has none
    notes: list[dict[str, str]]
    warnings: list[dict[str, str]]
    reach: Reach | None  # None while no core area exists to judge by
    name: str
    levels: tuple[float, float]  # the bottom and top station platform's level, m

    @property
    def in_core(self) -> bool | None:
        """Whether the lift lies inside a core area; None while none exists."""
        return in_core(reach=self.reach)


@dataclass(frozen=True, eq=False)
class Loaded:
    """What a design is derived on: the loaded terrain, and per real lift the loaded resorts that list its feature."""

    window: DemWindow
    homes: Homes  # which tell a resort's islands


@dataclass(frozen=True, eq=False)
class Derived:
    """Everything derived from one model."""

    graph: SkiGraph
    core: Core
    cores: tuple[CoreGroup, ...]  # the core areas with their own and their loose objects, in summary order
    slopes: Mapping[str, SlopeInfo]
    lifts: Mapping[str, LiftInfo]


def _line_key(*, coords: F64, sources: tuple[Source, ...]) -> bytes:
    """A line's plan with the imported lines of its sources, whose tunnels it may pass through."""
    return b"".join([np.ascontiguousarray(coords[:, :2]).tobytes(), *(s.line.tobytes() for s in sources)])


def measure_slope(*, slope: Slope, window: DemWindow, rules: Rules, cache: DeriveCache) -> LineMeasure:
    """The slope's line measure on the terrain and through its tunnels, memoised by its plan line and sources."""
    return measure_line(coords=slope.coords, sources=slope.sources, window=window, rules=rules, cache=cache)


def measure_line(
    *, coords: F64, sources: tuple[Source, ...], window: DemWindow, rules: Rules, cache: DeriveCache
) -> LineMeasure:
    """A run line's measure, memoised by its plan line and sources, so the slope it becomes is measured once.

    It lies on the terrain, and on the floor of every tunnel of its sources it passes through.

    Args:
        coords: The line, one row per vertex with lon and lat first.
        sources: The sources of the slope it belongs to; empty for a drawn or proposed line.
        window: The loaded terrain window.
        rules: The learned rules.
        cache: The session's derivation cache.
    """
    return memoized(
        table=cache.measures,
        key=_line_key(coords=coords, sources=sources),
        make=lambda: _measured_line(coords=coords, sources=sources, window=window, rules=rules, cache=cache),
    )


def _measured_line(
    *, coords: F64, sources: tuple[Source, ...], window: DemWindow, rules: Rules, cache: DeriveCache
) -> LineMeasure:
    """A run line's measure in its own frame, on the floors of its tunnels, made only on a cache miss."""
    frame = frame_for(lonlat=coords[:, :2])
    xy = frame.xy_of(lonlat=coords[:, :2])
    m = measure(window=window, frame=frame, xy=xy, gradient_h=rules.calibration.learn_gradient_m)
    tunnels = line_tunnels(coords=coords, sources=sources, window=window, rules=rules, cache=cache)
    return through_tunnels(m=m, frame=frame, tunnels=tunnels, tol=same_object_tol(rules=rules))


def source_tunnels(*, source: Source, window: DemWindow, rules: Rules, cache: DeriveCache) -> tuple[Tunnel, ...]:
    """The tunnels of a real run's imported line, memoised by the line; recomputed from it on every load."""
    return memoized(
        table=cache.tunnels,
        key=source.line.tobytes(),
        make=lambda: find_tunnels(
            lonlat=source.line,
            window=window,
            eps=rules.hubs.level_eps_m,
            step=rules.calibration.learn_resample_m,
        ),
    )


def line_tunnels(
    *, coords: F64, sources: tuple[Source, ...], window: DemWindow, rules: Rules, cache: DeriveCache
) -> tuple[Tunnel, ...]:
    """The tunnels of a line's sources it passes through: an edit that moves it off one leaves it on the surface.

    Args:
        coords: The line, one row per vertex with lon and lat first.
        sources: The sources of the slope it belongs to.
        window: The loaded terrain window.
        rules: The learned rules.
        cache: The session's derivation cache.
    """
    tunnels = tuple(t for s in sources for t in source_tunnels(source=s, window=window, rules=rules, cache=cache))
    frame = frame_for(lonlat=coords[:, :2])
    return passed(xy=frame.xy_of(lonlat=coords[:, :2]), frame=frame, tunnels=tunnels, tol=same_object_tol(rules=rules))


def slope_class(*, slope: Slope, m: LineMeasure, rules: Rules) -> RunClass:
    """The slope's class: its published or set difficulty where there is one, otherwise the terrain's.

    Args:
        slope: The slope.
        m: Its line measure.
        rules: The learned rules with the class boundaries.
    """
    return slope.run_class(terrain=classify(steep300=m.steep300, rules=rules))


def _lift_key(*, lift: Lift, model: Model) -> tuple[str, bytes]:
    ends = np.vstack([model.nodes[lift.bottom].lonlat, model.nodes[lift.top].lonlat])
    return _line_lift_key(lift=lift, ends=ends, beneath=NOTHING_BENEATH)


def _line_lift_key(*, lift: Lift, ends: F64, beneath: Beneath) -> tuple[str, bytes]:
    passes = beneath.passes.ropes.tobytes() + b"|" + beneath.passes.lanes.tobytes()
    key = b"|".join((ends.tobytes() + beneath.covers.tobytes(), beneath.graded.tobytes(), passes))
    return lift.lift_type.value + ":" + lift.origin.value, key


def lift_geometry(*, lift: Lift, model: Model, window: DemWindow, rules: Rules, cache: DeriveCache) -> LiftGeometry:
    """The lift as built between its nodes; a stored lift always has a geometry (a real lift is never refused)."""
    return memoized(
        table=cache.lifts,
        key=_lift_key(lift=lift, model=model),
        make=lambda: _built_lift(lift=lift, model=model, window=window, rules=rules),
    )


def _built_lift(*, lift: Lift, model: Model, window: DemWindow, rules: Rules) -> LiftGeometry:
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
    if geo.kind == Outcome.REFUSED:
        msg = f"stored lift {lift.id} cannot be built: {geo.reason}"
        raise ContractError(msg)
    elif geo.kind == Outcome.DONE:
        return geo.value
    else:
        assert_never(geo)


def _prune(*, cache: DeriveCache, model: Model, lift_keys: set[tuple[str, bytes]]) -> None:
    keep_m = {_line_key(coords=s.coords, sources=s.sources) for s in model.slopes.values()}
    used = {_lift_key(lift=x, model=model) for x in model.lifts.values()} | lift_keys
    keep_l = used | cache.previous_lifts
    for k in [k for k in cache.measures if k not in keep_m]:
        del cache.measures[k]
    keep_t = {s.line.tobytes() for x in model.slopes.values() for s in x.sources}
    for k in [k for k in cache.tunnels if k not in keep_t]:
        del cache.tunnels[k]
    keep_s = {_mapped_key(slope=s) for s in model.slopes.values()}
    for k in [k for k in cache.mapped if k not in keep_s]:
        del cache.mapped[k]
    for k2 in [k for k in cache.lifts if k not in keep_l]:
        del cache.lifts[k2]
    cache.previous_lifts = used
    prune_glides(memo=cache.glides)
    prune_graded(memo=cache.graded)


@dataclass(frozen=True, eq=False)
class _Stood:
    """Every lift built where its stations stand, their platform levels, and the cache keys of those builds."""

    geos: dict[str, LiftGeometry]
    levels: dict[str, tuple[float, float]]
    keys: set[tuple[str, bytes]]


@dataclass(frozen=True, eq=False)
class _Builds:
    """What rebuilding a lift where its stations stand needs, and the cache keys of the builds made so far."""

    window: DemWindow
    rules: Rules
    cache: DeriveCache
    keys: set[tuple[str, bytes]]


def _stood(*, model: Model, base: dict[str, LiftGeometry], slopes: SlopeGrading, builds: _Builds) -> _Stood:
    """Every lift built from its stations moved clear of the others, its cable clearing their tops and lower ropes.

    Owner rule: beyond its stations' boxes every cable clears the final shown surface, the terrain raised to every
    slope's and station platform's graded fill; the stations, their boxes and the platforms never depend on a
    layout, so the earthwork is graded once they stand, and every lift is laid out over it. Where two lines cross,
    the one whose rope runs higher there carries its carriers over the other's rope and carriers by its clearance.

    Args:
        model: The design model.
        base: Every lift built between its nodes.
        slopes: Every slope's width and tunnels, which its graded rows take.
        builds: The terrain, the rules and the derivation cache the lifts are rebuilt with.
    """
    if not base:
        return _Stood(geos={}, levels={}, keys=set())
    elif base:
        shifts = station_shifts(
            geos=base,
            imported={k: np.vstack([np.zeros((0, 2)), *(s.line for s in model.lifts[k].sources)]) for k in base},
        )
        stepped = {
            k: _rebuilt(
                lift=model.lifts[k],
                geo=g,
                line=np.vstack(stepped_ends(geo=g, shifts=(shifts[k, False], shifts[k, True]))),
                beneath=NOTHING_BENEATH,
                builds=builds,
            )
            for k, g in base.items()
        }
        levels = station_levels(geos=stepped, merge=builds.rules.hubs.merge_m)
        covers = station_covers(geos=stepped, levels=levels)
        graded = graded_plan(
            graded=graded_triangles(
                rows=graded_design(
                    model=model,
                    lifts=StoodLifts(geos=stepped, levels=levels),
                    slopes=slopes,
                    on=(builds.window, builds.rules),
                    memo=builds.cache.graded,
                ).rows()
            )
        )
        beneath = {
            k: Beneath(
                covers=covers[k],
                graded=graded_under(a=g.bottom[:2], b=g.top[:2], plan=graded),
                passes=NOTHING_BENEATH.passes,
            )
            for k, g in stepped.items()
        }
        own = {
            k: _rebuilt(
                lift=model.lifts[k], geo=g, line=np.vstack([g.bottom[:2], g.top[:2]]), beneath=beneath[k], builds=builds
            )
            for k, g in stepped.items()
        }
        return _Stood(
            geos=_over_crossings(model=model, own=own, beneath=beneath, builds=builds), levels=levels, keys=builds.keys
        )
    else:
        msg = "unreachable: the design has lifts or none"
        raise ValueError(msg)


def _over_crossings(
    *, model: Model, own: dict[str, LiftGeometry], beneath: Mapping[str, Beneath], builds: _Builds
) -> dict[str, LiftGeometry]:
    """Every lift that passes over another laid out again over the ropes it crosses above, after the lifts below it.

    Owner rule: of two lift lines that cross, the one whose rope runs higher there on its own layout carries its
    carriers over the other's rope and carriers by its clearance; the lift below is laid out first, so the one above
    clears its final rope. A lift that passes over none keeps its own layout.

    Args:
        model: The design model.
        own: Every lift laid out over the other stations and the earthwork alone.
        beneath: What each lift's cable clears besides the terrain, the ropes it crosses above aside.
        builds: The terrain, the rules and the derivation cache the lifts are rebuilt with.
    """
    crossings = lift_crossings(geos=own)
    geos = dict(own)
    for k in laying_order(crossings=crossings):
        g = geos[k]
        geos[k] = _rebuilt(
            lift=model.lifts[k],
            geo=g,
            line=np.vstack([g.bottom[:2], g.top[:2]]),
            beneath=replace(beneath[k], passes=crossing_covers(lift_id=k, crossings=crossings, geos=geos)),
            builds=builds,
        )
    return geos


def _rebuilt(*, lift: Lift, geo: LiftGeometry, line: F64, beneath: Beneath, builds: _Builds) -> LiftGeometry:
    """A lift rebuilt between other ends (lon, lat) or over other stations and the graded earthwork, memoised.

    One whose new line no layout holds keeps its line between its nodes, so a station that cannot move there never
    refuses a valid design.
    """
    moved = (
        not np.array_equal(line, np.vstack([geo.bottom[:2], geo.top[:2]]))
        or beneath.covers.size > 0
        or beneath.graded.size > 0
        or beneath.passes.lanes.size > 0
    )
    if not moved:
        return geo
    elif moved:
        key = _line_lift_key(lift=lift, ends=line, beneath=beneath)
        builds.keys.add(key)
        return memoized(
            table=builds.cache.lifts,
            key=key,
            make=lambda: _kept_or_built(lift=lift, geo=geo, line=line, beneath=beneath, builds=builds),
        )
    else:
        assert_never(moved)


def _kept_or_built(*, lift: Lift, geo: LiftGeometry, line: F64, beneath: Beneath, builds: _Builds) -> LiftGeometry:
    built = build_over(
        line=LiftLine(a=line[0], b=line[1], lift_type=lift.lift_type, origin=lift.origin),
        beneath=beneath,
        window=builds.window,
        rules=builds.rules,
    )
    if built.kind == Outcome.REFUSED:
        return geo
    elif built.kind == Outcome.DONE:
        return _same_way(built=built.value, line=line, geo=geo)
    else:
        assert_never(built)


def _same_way(*, built: LiftGeometry, line: F64, geo: LiftGeometry) -> LiftGeometry:
    """The rebuilt lift where it still runs from the line's first end, else the lift as it was.

    A moved station stands on other terrain, so two stations level within the noise could swap roles in the rebuild;
    the lift's bottom and top stay those of its nodes.
    """
    kept = bool(np.array_equal(built.bottom[:2], line[0]))
    if kept:
        return built
    elif not kept:
        return geo
    else:
        assert_never(kept)


@dataclass(frozen=True, eq=False)
class _Network:
    """The derived network every slope and lift reads its flags from."""

    widths: Mapping[str, F64]  # every slope's terrain-feasible width per vertex
    pushes: Mapping[str, float | None]  # every slope's push beyond the height noise, by its entry head
    earthworks: Mapping[str, SideCut | None]  # every slope's side cut where it needs unrealistic earthwork
    segments: Mapping[str, tuple[SegmentInfo, ...]]  # every slope's segments with their own figures and warnings
    tunnels: Mapping[str, tuple[Tunnel, ...]]  # every slope's tunnels its line passes through
    reaches: Mapping[str, Reach | None]  # every slope's and lift's; None while no core area exists to judge by


def _measures(
    *, slopes: list[Slope], window: DemWindow, rules: Rules, cache: DeriveCache, progress: Progress
) -> dict[str, LineMeasure]:
    measures: dict[str, LineMeasure] = {}
    for i, s in enumerate(slopes):
        measures[s.id] = measure_slope(slope=s, window=window, rules=rules, cache=cache)
        progress.advance(stage=Stage.CLASSIFY, done=i + 1, total=len(slopes))
    return measures


def _geometries(
    *, model: Model, window: DemWindow, rules: Rules, cache: DeriveCache, progress: Progress
) -> dict[str, LiftGeometry]:
    lifts = list(model.lifts.values())
    geos: dict[str, LiftGeometry] = {}
    for i, lift in enumerate(lifts):
        geos[lift.id] = lift_geometry(lift=lift, model=model, window=window, rules=rules, cache=cache)
        progress.advance(stage=Stage.LIFTS, done=i + 1, total=len(lifts))
    return geos


def needs_push(*, m: LineMeasure, rules: Rules, skied: "Skied") -> float | None:
    """The push a skier needs on a slope not on its mapped line, where it exceeds the height noise; None otherwise.

    Generated lines are admitted only where a skier glides, so the warning marks a sketched or edited slope; a real
    slope on its mapped line is skied as mapped and never carries it, a real slope whose line an edit changed can.

    Args:
        m: The slope's line measure.
        rules: The planner rules.
        skied: How a skier comes down the slope, and the glides kept across derivations.

    Returns:
        The push, m of head, or None.
    """
    g = memo_glide(m=m, line=profile_key(m=m), entry_head=skied.entry_head, joins=skied.joins, memo=skied.memo)
    return _warned_push(mapped=skied.mapped, push=g.push, rules=rules)


def skied_as_mapped(*, slope: Slope, rules: Rules) -> bool:
    """Whether a slope is real and runs along its mapped line, so it is skied and built as mapped."""
    return slope.on_mapped_line(
        tol=same_object_tol(rules=rules), end_tol=mapped_end_tol(rules=rules), node_tol=mapped_node_tol(rules=rules)
    )


def _mapped_key(*, slope: Slope) -> bytes:
    """A slope's plan line and sources with its chain vertices: all its run along its mapped line is judged by."""
    chain = np.asarray(slope.breaks, dtype=np.int64).tobytes()
    return _line_key(coords=slope.coords, sources=slope.sources) + b"|" + chain


def _mapped_slope(*, slope: Slope, rules: Rules, cache: DeriveCache) -> bool:
    """Whether a slope is skied as mapped, judged once per line and memoised, as its push and earthwork both read it.

    Args:
        slope: The slope.
        rules: The planner rules.
        cache: The session's derivation cache.
    """
    return memoized(
        table=cache.mapped, key=_mapped_key(slope=slope), make=lambda: skied_as_mapped(slope=slope, rules=rules)
    )


def _warned_push(*, mapped: bool, push: float, rules: Rules) -> float | None:
    """A push the slope warns of: beyond the height noise, on a slope not skied as mapped; None otherwise."""
    if mapped:
        return None
    elif not mapped:
        pushes = push > rules.hubs.level_eps_m
        if pushes:
            return push
        elif not pushes:
            return None
        else:
            assert_never(pushes)
    else:
        assert_never(mapped)


@dataclass(frozen=True, eq=False)
class Skied:
    """How a skier comes down a slope: the heads it carries in and past its joins, and the glides kept meanwhile."""

    entry_head: float  # m
    joins: Joins
    mapped: bool  # whether the slope is skied as mapped, so it warns of no push or earthwork
    memo: GlideMemo


def slope_segments(
    *, slope: Slope, m: LineMeasure, run_class: RunClass, rules: Rules, skied: Skied
) -> tuple[SegmentInfo, ...]:
    """The segments of a slope between its consecutive chain nodes, each measured from the slope's own draped line.

    A segment's push is the push of the skier's one way down the whole slope over its stretch, momentum joining at
    any node included, so the warnings follow the skier down the whole slope; its earthwork is judged at its class.

    Args:
        slope: The slope.
        m: Its line measure.
        run_class: Its class.
        rules: The planner rules.
        skied: How a skier comes down it, and the glides kept across derivations.

    Returns:
        Its segments, top first.
    """
    g = memo_glide(m=m, line=profile_key(m=m), entry_head=skied.entry_head, joins=skied.joins, memo=skied.memo)
    out: list[SegmentInfo] = []
    for a, b in pairwise(slope.breaks):
        sub = sub_measure(m=m, start=a, end=b)
        out.append(
            SegmentInfo(
                m=sub,
                terrain_class=classify(steep300=sub.steep300, rules=rules),
                push=_warned_push(mapped=skied.mapped, push=float(g.pushed[b] - g.pushed[a]), rules=rules),
                earthwork=heavy_earthwork(mapped=skied.mapped, m=sub, run_class=run_class, rules=rules),
            )
        )
    return tuple(out)


def heavy_earthwork(*, mapped: bool, m: LineMeasure, run_class: RunClass, rules: Rules) -> SideCut | None:
    """The side cut of a slope off its mapped line that needs unrealistic earthwork anywhere; else None.

    Unrealistic earthwork is rare on real runs, so the warning marks slopes built across a sidehill; a real slope on its
    mapped line is built as mapped and never carries it.

    Args:
        mapped: Whether the slope is skied as mapped.
        m: Its line measure.
        run_class: Its class.
        rules: The planner rules.

    Returns:
        Its deepest vertical side cut and the length that needs it, or None.
    """
    if mapped:
        return None
    elif not mapped:
        heavy = needs_unrealistic(m=m, run_class=run_class, rules=rules)
        if heavy:
            return side_cut(m=m, run_class=run_class, rules=rules)
        elif not heavy:
            return None
        else:
            assert_never(heavy)
    else:
        assert_never(mapped)


def _slope_info(*, slope: Slope, m: LineMeasure, run_class: RunClass, net: _Network) -> SlopeInfo:
    return SlopeInfo(
        run_class=run_class,
        m=m,
        width=net.widths[slope.id],
        reach=net.reaches[slope.id],
        push=net.pushes[slope.id],
        earthwork=net.earthworks[slope.id],
        segments=net.segments[slope.id],
        name=own_name(name=slope.name, object_id=slope.id),
        tunnels=net.tunnels[slope.id],
    )


def _lift_info(*, lift: Lift, stood: _Stood, net: _Network, rules: Rules, name: str) -> LiftInfo:
    g = stood.geos[lift.id]
    notes, ranges = range_notes(geo=g, rules=rules)
    warnings = ranges + layout_warnings(geo=g)
    capacity = lift_capacity(lift_type=lift.lift_type, capacity=lift.capacity, ride=g.ride_time)
    persons = carriers(lift_type=lift.lift_type, persons=lift.persons)
    spacing = carrier_spacing(lift_type=lift.lift_type, capacity=capacity, persons=lift.persons)
    held_carriers(lift_type=lift.lift_type, capacity=capacity, persons=persons, spacing=spacing)
    return LiftInfo(
        geo=g,
        capacity=capacity,
        persons=persons,
        speed=g.length / g.ride_time,
        carrier_spacing=spacing,
        capacity_range=capacity_range(lift_type=lift.lift_type),
        notes=notes,
        warnings=warnings,
        reach=net.reaches[lift.id],
        name=name,
        levels=stood.levels[lift.id],
    )


def _skied(
    *, model: Model, graph: SkiGraph, measures: Mapping[str, LineMeasure], rules: Rules, cache: DeriveCache
) -> dict[str, Skied]:
    """Per slope the head a skier carries into its start and the heads that join it at the nodes it passes."""
    slopes = list(model.slopes.values())
    entries = entry_heads(model=model, graph=graph, measures=measures, memo=cache.glides)
    passes = slope_passes(graph=graph, slopes=slopes, measures=measures)
    return {
        s.id: Skied(
            entry_head=node_head(heads=entries, node=s.nodes[0]),
            joins=joins_of(passes=passes[s.id], heads=entries),
            mapped=_mapped_slope(slope=s, rules=rules, cache=cache),
            memo=cache.glides,
        )
        for s in slopes
    }


def _resorts(
    *, model: Model, graph: SkiGraph, measures: Mapping[str, LineMeasure], stood: _Stood, homes: Homes
) -> ResortCore:
    """The core areas that are resorts, each loaded resort's islands weighed by their slope and lift length."""
    lengths = {k: m.length for k, m in measures.items()} | {k: g.length for k, g in stood.geos.items()}
    return resort_core(model=model, graph=graph, core=core(graph=graph, model=model), lengths=lengths, homes=homes)


def derive(*, model: Model, loaded: Loaded, rules: Rules, cache: DeriveCache, progress: Progress) -> Derived:
    """Everything derived from the model, recomputed from geometry after each edit.

    Args:
        model: The design model.
        loaded: The loaded terrain window and the loaded resorts of its real lifts.
        rules: The learned rules.
        cache: Geometry memoised across derivations, pruned to this model.
        progress: Receives the classify, lift and network stages.

    Returns:
        The graph, the core and per-slope and per-lift information.
    """
    slopes = list(model.slopes.values())
    measures = _measures(slopes=slopes, window=loaded.window, rules=rules, cache=cache, progress=progress)
    classes = {s.id: slope_class(slope=s, m=measures[s.id], rules=rules) for s in slopes}
    graded = SlopeGrading(
        widths=run_widths(cross={s.id: measures[s.id].cross for s in slopes}, classes=classes, runs=rules.runs),
        tunnels={
            s.id: line_tunnels(coords=s.coords, sources=s.sources, window=loaded.window, rules=rules, cache=cache)
            for s in slopes
        },
    )
    stood = _stood(
        model=model,
        base=_geometries(model=model, window=loaded.window, rules=rules, cache=cache, progress=progress),
        slopes=graded,
        builds=_Builds(window=loaded.window, rules=rules, cache=cache, keys=set()),
    )
    graph = build_graph(model=model, window=loaded.window, rules=rules)
    resorts = _resorts(model=model, graph=graph, measures=measures, stood=stood, homes=loaded.homes)
    progress.advance(stage=Stage.NETWORK, done=1, total=1)
    skied = _skied(model=model, graph=graph, measures=measures, rules=rules, cache=cache)
    pushes = {s.id: needs_push(m=measures[s.id], rules=rules, skied=skied[s.id]) for s in slopes}
    earthworks = {
        s.id: heavy_earthwork(mapped=skied[s.id].mapped, m=measures[s.id], run_class=classes[s.id], rules=rules)
        for s in slopes
    }
    segments = {
        s.id: slope_segments(
            slope=s,
            m=measures[s.id],
            run_class=classes[s.id],
            rules=rules,
            skied=skied[s.id],
        )
        for s in slopes
    }
    net = _Network(
        widths=graded.widths,
        pushes=pushes,
        earthworks=earthworks,
        segments=segments,
        tunnels=graded.tunnels,
        reaches=resorts.reaches,
    )
    slope_info = {s.id: _slope_info(slope=s, m=measures[s.id], run_class=classes[s.id], net=net) for s in slopes}
    lift_info = {
        x.id: _lift_info(
            lift=x,
            stood=stood,
            net=net,
            rules=rules,
            name=own_name(name=x.name, object_id=x.id),
        )
        for x in model.lifts.values()
    }
    _prune(cache=cache, model=model, lift_keys=stood.keys)
    return Derived(graph=graph, core=resorts.core, cores=resorts.groups, slopes=slope_info, lifts=lift_info)


def renamed(*, derived: Derived, names: Mapping[str, str]) -> Derived:
    """The derivation with the given objects' names changed at once; a name is no input of any other derived quantity.

    Args:
        derived: The derivation.
        names: Object id -> its new name; every id names a derived slope or lift.

    Raises:
        ContractError: An id names no derived object.
    """
    unknown = set(names) - set(derived.slopes) - set(derived.lifts)
    if unknown:
        msg = f"unknown objects {sorted(unknown)}"
        raise ContractError(msg)
    elif not unknown:
        slopes = {k: replace(derived.slopes[k], name=n) for k, n in names.items() if k in derived.slopes}
        lifts = {k: replace(derived.lifts[k], name=n) for k, n in names.items() if k in derived.lifts}
        return replace(derived, slopes={**derived.slopes, **slopes}, lifts={**derived.lifts, **lifts})
    else:
        msg = "unreachable: some id names no derived object or every id names one"
        raise ValueError(msg)


def own_name(*, name: str | None, object_id: str) -> str:
    """An object's name: every derived model is named first, so one without a name is a broken invariant."""
    if name is None:
        msg = f"object {object_id} reached the derivation without a name"
        raise ContractError(msg)
    elif isinstance(name, str):
        return name
    else:
        assert_never(name)


def with_names(*, model: Model, names: ObjectNames) -> Model:
    """The model with every unnamed object given its name, a place name it keeps or a placeholder that waits."""
    b = Builder.of(model=model)
    unnamed_slopes = [(sid, s) for sid, s in model.slopes.items() if s.name is None]
    unnamed_lifts = [(lid, x) for lid, x in model.lifts.items() if x.name is None]
    b.slopes.update(
        {k: replace(s, name=names.slopes[k], placeholder=k in names.placeholders) for k, s in unnamed_slopes}
    )
    b.lifts.update({k: replace(x, name=names.lifts[k], placeholder=k in names.placeholders) for k, x in unnamed_lifts})
    return b.done()
