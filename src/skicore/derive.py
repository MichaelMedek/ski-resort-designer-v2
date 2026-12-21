# Copyright (c) 2026 Michael Medek
"""The one function that derives everything from the model; nothing else computes derived data.

It derives classes, lift geometry, graph, core flags, capacities, widths, names and stats.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from skicore.capacity import LiftCapacity, lift_capacity
from skicore.classify import classify
from skicore.errors import ContractError, Refusal
from skicore.geo import F64, frame_for
from skicore.graph import Core, SkiGraph, build_graph, core
from skicore.kinds import LiftOrigin, RunClass, Stage
from skicore.lifts import LiftGeometry, LiftLine, build, range_notes
from skicore.model import Builder, Lift, Model, Slope
from skicore.places import ObjectNames
from skicore.polyline import LineMeasure, measure
from skicore.progress import Progress
from skicore.rules import Rules
from skicore.terrain import DemWindow
from skicore.width import run_widths


@dataclass
class DeriveCache:
    """Pure functions of geometry, memoised across derivations and pruned to the current model."""

    measures: dict[bytes, LineMeasure]
    lifts: dict[tuple[str, bytes], LiftGeometry]


def new_cache() -> DeriveCache:
    return DeriveCache(measures={}, lifts={})


@dataclass(frozen=True, eq=False)
class SlopeInfo:
    run_class: RunClass
    m: LineMeasure
    width: F64  # terrain-feasible, never above it
    in_core: bool | None
    one_way: bool | None
    name: str


@dataclass(frozen=True, eq=False)
class LiftInfo:
    geo: LiftGeometry
    capacity: LiftCapacity
    notes: list[dict[str, str]]
    warnings: list[dict[str, str]]
    in_core: bool | None
    one_way: bool | None
    name: str


@dataclass(frozen=True, eq=False)
class Derived:
    graph: SkiGraph
    core: Core
    slopes: Mapping[str, SlopeInfo]
    lifts: Mapping[str, LiftInfo]


def _slope_key(*, slope: Slope) -> bytes:
    return np.ascontiguousarray(slope.coords[:, :2]).tobytes()


def measure_slope(*, slope: Slope, window: DemWindow, rules: Rules, cache: DeriveCache) -> LineMeasure:
    key = _slope_key(slope=slope)
    if key not in cache.measures:
        frame = frame_for(lonlat=slope.coords[:, :2])
        cache.measures[key] = measure(
            window=window,
            frame=frame,
            xy=frame.xy_of(lonlat=slope.coords[:, :2]),
            gradient_h=rules.calibration.learn_gradient_m,
        )
    return cache.measures[key]


def _lift_key(*, lift: Lift, model: Model) -> tuple[str, bytes]:
    ends = np.vstack([model.nodes[lift.bottom].lonlat, model.nodes[lift.top].lonlat])
    return lift.lift_type.value + ":" + lift.origin.value, ends.tobytes()


def lift_geometry(*, lift: Lift, model: Model, window: DemWindow, rules: Rules, cache: DeriveCache) -> LiftGeometry:
    """The lift as built from its stations; a stored lift always has a geometry (a real lift is never refused)."""
    key = _lift_key(lift=lift, model=model)
    if key not in cache.lifts:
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
            msg = f"stored lift {lift.id} cannot be built: {geo.reason}"
            raise ContractError(msg)
        cache.lifts[key] = geo
    return cache.lifts[key]


def _prune(*, cache: DeriveCache, model: Model) -> None:
    keep_m = {_slope_key(slope=s) for s in model.slopes.values()}
    keep_l = {_lift_key(lift=x, model=model) for x in model.lifts.values()}
    for k in [k for k in cache.measures if k not in keep_m]:
        del cache.measures[k]
    for k2 in [k for k in cache.lifts if k not in keep_l]:
        del cache.lifts[k2]


@dataclass(frozen=True, eq=False)
class _Network:
    """The derived network every slope and lift reads its flags from."""

    graph: SkiGraph
    core: Core
    widths: Mapping[str, F64]  # every slope's terrain-feasible width per vertex

    def flags(self, *, u: str, v: str) -> tuple[bool | None, bool | None]:
        """Core membership and one-way flag of an object from u to v; None for both without a core."""
        if not self.core.exists:
            return None, None
        iu, iv = self.graph.index(node_id=u), self.graph.index(node_id=v)
        return self.core.in_core(u=iu, v=iv), self.core.one_way(u=iu, v=iv)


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


def _slope_info(*, slope: Slope, m: LineMeasure, run_class: RunClass, net: _Network, name: str) -> SlopeInfo:
    ic, ow = net.flags(u=slope.nodes[0], v=slope.nodes[-1])
    return SlopeInfo(
        run_class=run_class,
        m=m,
        width=net.widths[slope.id],
        in_core=ic,
        one_way=ow,
        name=name,
    )


def _lift_info(*, lift: Lift, g: LiftGeometry, net: _Network, rules: Rules, name: str) -> LiftInfo:
    notes, warnings = range_notes(geo=g, rules=rules)
    ic, ow = net.flags(u=lift.bottom, v=lift.top)
    capacity = lift_capacity(
        lift_type=lift.lift_type, capacity=lift.capacity, occupancy=lift.occupancy, ride=g.ride_time, rules=rules
    )
    return LiftInfo(geo=g, capacity=capacity, notes=notes, warnings=warnings, in_core=ic, one_way=ow, name=name)


def derive(*, model: Model, window: DemWindow, rules: Rules, cache: DeriveCache, progress: Progress) -> Derived:
    """Everything derived from the model, recomputed from geometry after each edit.

    Args:
        model: The design model.
        window: The loaded terrain window.
        rules: The learned rules.
        cache: Geometry memoised across derivations, pruned to this model.
        progress: Receives the classify, lift and network stages.

    Returns:
        The graph, the core and per-slope and per-lift information.
    """
    slopes = list(model.slopes.values())
    measures = _measures(slopes=slopes, window=window, rules=rules, cache=cache, progress=progress)
    # The published or user-set class where there is one, otherwise the terrain's.
    classes = {s.id: s.run_class(terrain=classify(steep300=measures[s.id].steep300, rules=rules)) for s in slopes}
    geos = _geometries(model=model, window=window, rules=rules, cache=cache, progress=progress)
    graph = build_graph(model=model, window=window, rules=rules)
    the_core = core(graph=graph, model=model)
    widths = run_widths(cross={s.id: measures[s.id].cross for s in slopes}, classes=classes)
    progress.advance(stage=Stage.NETWORK, done=1, total=1)
    net = _Network(
        graph=graph,
        core=the_core,
        widths=widths,
    )
    slope_info = {
        s.id: _slope_info(
            slope=s, m=measures[s.id], run_class=classes[s.id], net=net, name=own_name(name=s.name, object_id=s.id)
        )
        for s in slopes
    }
    lift_info = {
        x.id: _lift_info(lift=x, g=geos[x.id], net=net, rules=rules, name=own_name(name=x.name, object_id=x.id))
        for x in model.lifts.values()
    }
    _prune(cache=cache, model=model)
    return Derived(graph=graph, core=the_core, slopes=slope_info, lifts=lift_info)


__all__ = ["LiftOrigin", "derive"]


def renamed(*, derived: Derived, object_id: str, name: str) -> Derived:
    """The derivation with one object's name changed; a name is no input of any other derived quantity."""
    if object_id in derived.slopes:
        return replace(derived, slopes={**derived.slopes, object_id: replace(derived.slopes[object_id], name=name)})
    if object_id in derived.lifts:
        return replace(derived, lifts={**derived.lifts, object_id: replace(derived.lifts[object_id], name=name)})
    msg = f"unknown object {object_id}"
    raise ContractError(msg)


def own_name(*, name: str | None, object_id: str) -> str:
    """An object's name: every derived model is named first, so one without a name is a broken invariant."""
    if name is not None:
        return name
    if name is None:
        msg = f"object {object_id} reached the derivation without a name"
        raise ContractError(msg)
    msg = "unreachable: a name is a string or None"
    raise ValueError(msg)


def with_names(*, model: Model, names: ObjectNames) -> Model:
    """The model with every unnamed object given its name, which it keeps from now on."""
    b = Builder.of(model=model)
    for sid, s in model.slopes.items():
        if s.name is None:
            b.slopes[sid] = Slope(
                id=s.id,
                name=names.slopes[sid],
                source=s.source,
                nodes=s.nodes,
                breaks=s.breaks,
                coords=s.coords,
                sketch=s.sketch,
                difficulty=s.difficulty,
            )
    for lid, x in model.lifts.items():
        if x.name is None:
            b.lifts[lid] = Lift(
                id=x.id,
                name=names.lifts[lid],
                source=x.source,
                lift_type=x.lift_type,
                origin=x.origin,
                bottom=x.bottom,
                top=x.top,
                capacity=x.capacity,
                occupancy=x.occupancy,
            )
    return b.done()
