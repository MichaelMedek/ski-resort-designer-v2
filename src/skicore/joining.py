# Copyright (c) 2026 Michael Medek
"""Freeride routes and children's lifts that join a resort's network, each judged alone against the resort.

Owner rule (import): a freeride route, imported as black whatever use it is mapped for, or a children's lift, imported
as a surface lift, joins where it takes slopes and lifts at least as long as itself out of Disconnected and Dead ends,
so one metre of it makes at least one metre of valid slopes and lifts whole.
"""

from dataclasses import dataclass, replace
from typing import assert_never, override

import numpy as np
from numpy.typing import NDArray

from skicore.areas import AreaData, RealLift, RealRun, joining_candidates
from skicore.cores import judged_stretch
from skicore.geo import F64, pair_distance
from skicore.graph import SkiGraph, build_graph, core_on
from skicore.kinds import Kind, Stage
from skicore.loading import (
    AreaLoad,
    at_crossings,
    import_areas,
    lift_identity,
    match_sources,
    run_identity,
    same_object_tol,
    source_lines,
)
from skicore.model import Model, frozen_map
from skicore.polyline import cumulative_length
from skicore.progress import Progress
from skicore.rules import Rules
from skicore.terrain import DemWindow

Candidate = RealRun | RealLift


@dataclass
class _Joins(Progress):
    """The trial import's progress, reported as the stage that judges the candidates."""

    shown: Progress

    @override
    def advance(self, *, stage: Stage, done: int, total: int) -> None:
        del stage
        self.shown.advance(stage=Stage.JOINS, done=done, total=total)


@dataclass(frozen=True, eq=False)
class _Objects:
    """The design's slopes and lifts but the candidates' own, each by the stretch it is judged by and its length, m."""

    u: NDArray[np.intp]
    v: NDArray[np.intp]
    length: F64


def with_joining(
    *, areas: list[AreaData], design: tuple[Model, list[AreaData]], on: tuple[DemWindow, Rules], progress: Progress
) -> list[AreaData]:
    """The areas with every freeride route and children's lift that joins their network admitted.

    All of them are imported together once, as the import imports any feature, and each is judged on that design
    alone: the resort without any of them against the resort with it.

    Args:
        areas: The areas to import.
        design: The design they are imported onto, and the areas it holds already.
        on: The loaded terrain and the rules.
        progress: Receives the stage that judges the candidates.
    """
    found = [joining_candidates(area=a) for a in areas]
    some = any(runs or lifts for runs, lifts in found)
    if some:
        trial = [
            replace(a, joining_runs=a.joining_runs + runs, joining_lifts=a.joining_lifts + lifts)
            for a, (runs, lifts) in zip(areas, found, strict=True)
        ]
        model = _trial(areas=trial, design=design, on=on, progress=_Joins(shown=progress))
        candidates = ([x for runs, _ in found for x in runs], [x for _, lifts in found for x in lifts])
        owned = _owned(model=model, candidates=candidates, rules=on[1])
        joins = _joins(model=model, graph=build_graph(model=model, window=on[0], rules=on[1]), owned=owned)
        # A candidate two areas list is one feature: judged once, it is admitted for every area that lists it.
        admitted = {run_identity(run=x) for x in candidates[0] if id(x) in joins}
        admitted |= {lift_identity(lift=x) for x in candidates[1] if id(x) in joins}
        return [
            replace(
                a,
                joining_runs=a.joining_runs + tuple(x for x in runs if run_identity(run=x) in admitted),
                joining_lifts=a.joining_lifts + tuple(x for x in lifts if lift_identity(lift=x) in admitted),
            )
            for a, (runs, lifts) in zip(areas, found, strict=True)
        ]
    elif not some:
        return areas
    else:
        assert_never(some)


def _trial(
    *, areas: list[AreaData], design: tuple[Model, list[AreaData]], on: tuple[DemWindow, Rules], progress: Progress
) -> Model:
    """The design with every candidate imported, its ends landed and its crossings shared, as an import does."""
    base, loaded = design
    window, rules = on
    imported = import_areas(
        model=base, load=AreaLoad(areas=areas, loaded=loaded), window=window, rules=rules, progress=progress
    )
    return at_crossings(model=imported, window=window, rules=rules)


def _owned(*, model: Model, candidates: tuple[list[RealRun], list[RealLift]], rules: Rules) -> dict[int, list[str]]:
    """Per candidate, by object identity, the design objects imported from it, matched by their imported lines.

    Args:
        model: The trial design, every candidate imported.
        candidates: The freeride routes and the children's lifts.
        rules: The same-object tolerance.
    """
    runs, lifts = candidates
    stored = {
        Kind.SLOPE: [(k, s) for k, x in model.slopes.items() for s in x.sources],
        Kind.LIFT: [(k, s) for k, x in model.lifts.items() for s in x.sources],
    }
    match = match_sources(
        stored={kind: [s for _, s in rows] for kind, rows in stored.items()},
        fresh=source_lines(runs=runs, lifts=lifts),
        tol=same_object_tol(rules=rules),
    )
    of: dict[Kind, list[Candidate]] = {Kind.SLOPE: list(runs), Kind.LIFT: list(lifts)}
    out: dict[int, list[str]] = {id(x): [] for x in (*runs, *lifts)}
    for kind in (Kind.SLOPE, Kind.LIFT):
        for (k, _), j in zip(stored[kind], match[kind], strict=True):
            if j is None:
                pass  # a resort object, no candidate's
            elif isinstance(j, int):
                out[id(of[kind][j])].append(k)
            else:
                assert_never(j)
    return out


def _joins(*, model: Model, graph: SkiGraph, owned: dict[int, list[str]]) -> frozenset[int]:
    """The candidates, by object identity, whose own objects take at least their own length out of the loose ones."""
    held = frozenset(k for ks in owned.values() for k in ks)
    entity = np.asarray(graph.edge_entity, dtype=object)
    base = ~np.isin(entity, sorted(held))
    objects = _measured(model=model, graph=graph, held=held)
    loose = _loose(graph=graph, model=model, keep=(base, held), objects=objects)
    return frozenset(
        key
        for key, ks in owned.items()
        if ks
        and _freed(graph=graph, model=model, keep=(base | np.isin(entity, ks), held - set(ks)), loose=(loose, objects))
        >= sum(_length(model=model, graph=graph, object_id=k) for k in ks)
    )


def _freed(
    *,
    graph: SkiGraph,
    model: Model,
    keep: tuple[NDArray[np.bool_], frozenset[str]],
    loose: tuple[NDArray[np.bool_], _Objects],
) -> float:
    """The length of the loose objects one candidate's own objects bring into a core area, m."""
    was, objects = loose
    now = _loose(graph=graph, model=model, keep=keep, objects=objects)
    return float(np.sum(objects.length[was & ~now]))


def _measured(*, model: Model, graph: SkiGraph, held: frozenset[str]) -> _Objects:
    """Every slope and lift but the candidates' own, by the stretch the resort summary judges it by, and its length."""
    slopes = [x for k, x in model.slopes.items() if k not in held]
    lifts = [x for k, x in model.lifts.items() if k not in held]
    ends = [judged_stretch(slope=x, frame=graph.frame) for x in slopes] + [(x.bottom, x.top) for x in lifts]
    ids = [x.id for x in slopes] + [x.id for x in lifts]
    return _Objects(
        u=np.asarray([graph.index(node_id=a) for a, _ in ends], dtype=np.intp),
        v=np.asarray([graph.index(node_id=b) for _, b in ends], dtype=np.intp),
        length=np.asarray([_length(model=model, graph=graph, object_id=k) for k in ids], dtype=np.float64),
    )


def _length(*, model: Model, graph: SkiGraph, object_id: str) -> float:
    """A slope's length along its line or a lift's between its stations, in plan, as the resort summary weighs them."""
    if object_id in model.slopes:
        return float(cumulative_length(xy=graph.frame.xy_of(lonlat=model.slopes[object_id].coords[:, :2]))[-1])
    elif object_id in model.lifts:
        lift = model.lifts[object_id]
        return float(pair_distance(a=model.lonlats(ids=[lift.bottom]), b=model.lonlats(ids=[lift.top])).item(0))
    else:
        msg = f"unreachable: object {object_id} is a slope or a lift"
        raise ValueError(msg)


def _loose(
    *, graph: SkiGraph, model: Model, keep: tuple[NDArray[np.bool_], frozenset[str]], objects: _Objects
) -> NDArray[np.bool_]:
    """Per object whether it lies outside every core area on the used edges, without the lifts left out."""
    edges, out = keep
    lifts = {k: x for k, x in model.lifts.items() if k not in out}
    net = core_on(graph=graph, model=replace(model, lifts=frozen_map(d=lifts)), edges=edges)
    return np.asarray(~net.in_core(u=objects.u, v=objects.v), dtype=np.bool_)
