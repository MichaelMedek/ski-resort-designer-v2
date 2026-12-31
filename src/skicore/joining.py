# Copyright (c) 2026 Michael Medek
"""Freeride routes and children's lifts that join a resort's network, each judged alone against the resort.

Owner rule (import): a freeride route, imported as black whatever use or grooming it is mapped for, or a children's
lift, imported as a surface lift, joins where it takes slopes and lifts at least as long as itself out of Disconnected
and Dead ends, so one metre of it makes at least one metre of valid slopes and lifts whole.
"""

from dataclasses import dataclass, replace
from typing import assert_never, override

import numpy as np

from skicore.areas import AreaData, RealLift, RealRun, joining_candidates
from skicore.cores import lift_homes, resort_core
from skicore.geo import pair_distance
from skicore.graph import build_graph, core
from skicore.kinds import Kind, Reach, Stage
from skicore.loading import (
    AreaLoad,
    Identity,
    at_crossings,
    import_areas,
    lift_identity,
    match_sources,
    run_identity,
    same_object_tol,
    source_lines,
)
from skicore.model import Model, empty_model, frozen_map
from skicore.progress import Progress
from skicore.rules import Rules
from skicore.terrain import DemWindow


@dataclass
class _Joins(Progress):
    """A trial import's progress, reported as its share of the one stage that judges the candidates of every trial."""

    shown: Progress
    part: tuple[int, int]  # this trial's place among the trials, and their number, so the stage never goes back

    @override
    def advance(self, *, stage: Stage, done: int, total: int) -> None:
        del stage
        k, n = self.part
        self.shown.advance(stage=Stage.JOINS, done=k * total + done, total=n * total)


def with_joining(
    *, areas: list[AreaData], loaded: list[AreaData], on: tuple[DemWindow, Rules], progress: Progress
) -> list[AreaData]:
    """The areas with every freeride route and children's lift that joins their network admitted.

    Each candidate is judged once against exactly the areas that list it, imported with all their candidates: the resort
    with it alone against the resort without any, so every load and reload decides the same. Where two candidates
    meet, each sees the other's landing nodes on that one trial design.

    Args:
        areas: The areas to import, their lifts split at their mid stations.
        loaded: The areas loaded before, which may list a candidate too.
        on: The loaded terrain and the rules.
        progress: Receives the stage that judges the candidates.
    """
    every = [*loaded, *areas]
    listed = {k: _candidate_ids(area=a) for k, a in enumerate(every)}
    groups: dict[tuple[int, ...], set[Identity]] = {}
    for key in {x for ids in listed.values() for x in ids}:
        groups.setdefault(tuple(k for k, ids in listed.items() if key in ids), set()).add(key)
    # A candidate only areas loaded before list was judged at their load, and no area loading now lists it.
    trials = sorted(holders for holders in groups if max(holders) >= len(loaded))
    admitted = {
        key
        for k, holders in enumerate(trials)
        for key in groups[holders]
        & _judged(areas=[every[i] for i in holders], on=on, progress=_Joins(shown=progress, part=(k, len(trials))))
    }
    return [_admitted(area=a, admitted=frozenset(admitted)) for a in areas]


def _candidate_ids(*, area: AreaData) -> frozenset[Identity]:
    """The feature identities of an area's candidates, admitted ones included."""
    runs, lifts = joining_candidates(area=replace(area, joining_runs=(), joining_lifts=()))
    return frozenset([run_identity(run=x) for x in runs] + [lift_identity(lift=x) for x in lifts])


def _admitted(*, area: AreaData, admitted: frozenset[Identity]) -> AreaData:
    """The area with the candidates it lists that join admitted, every copy of one alike."""
    runs, lifts = joining_candidates(area=replace(area, joining_runs=(), joining_lifts=()))
    return replace(
        area,
        joining_runs=tuple(x for x in runs if run_identity(run=x) in admitted),
        joining_lifts=tuple(x for x in lifts if lift_identity(lift=x) in admitted),
    )


def _judged(*, areas: list[AreaData], on: tuple[DemWindow, Rules], progress: Progress) -> frozenset[Identity]:
    """The candidates of the areas that join, judged on the areas alone with every candidate imported once."""
    window, rules = on
    found = [joining_candidates(area=replace(a, joining_runs=(), joining_lifts=())) for a in areas]
    trial = [replace(a, joining_runs=r, joining_lifts=x) for a, (r, x) in zip(areas, found, strict=True)]
    imported = import_areas(
        model=empty_model(alpinfans_version=""),
        load=AreaLoad(areas=trial, loaded=[]),
        window=window,
        rules=rules,
        progress=progress,
    )
    model = at_crossings(model=imported, window=window, rules=rules)
    owned = _owned(model=model, candidates=found, rules=rules)
    held = frozenset(k for ks in owned.values() for k in ks)
    # Every candidate listed as admitted, so a children's lift has its home whether its area loaded before or not.
    base = _reaches(model=_without(model=model, objects=held), areas=trial, on=on)
    return frozenset(
        key
        for key, ks in owned.items()
        if ks
        and _freed(
            base=base,
            now=_reaches(model=_without(model=model, objects=held - set(ks)), areas=trial, on=on),
            model=model,
        )
        >= sum(_length(model=model, object_id=k) for k in ks)
    )


def _owned(
    *, model: Model, candidates: list[tuple[tuple[RealRun, ...], tuple[RealLift, ...]]], rules: Rules
) -> dict[Identity, list[str]]:
    """Per candidate feature, the design objects imported from it, matched by their imported lines."""
    runs = list({run_identity(run=x): x for r, _ in candidates for x in r}.values())
    lifts = list({lift_identity(lift=x): x for _, ls in candidates for x in ls}.values())
    stored = {
        Kind.SLOPE: [(k, s) for k, x in model.slopes.items() for s in x.sources],
        Kind.LIFT: [(k, s) for k, x in model.lifts.items() for s in x.sources],
    }
    match = match_sources(
        stored={kind: [s for _, s in rows] for kind, rows in stored.items()},
        fresh=source_lines(runs=runs, lifts=lifts),
        tol=same_object_tol(rules=rules),
    )
    keys = {Kind.SLOPE: [run_identity(run=x) for x in runs], Kind.LIFT: [lift_identity(lift=x) for x in lifts]}
    out: dict[Identity, list[str]] = {key: [] for kind in keys for key in keys[kind]}
    for kind in (Kind.SLOPE, Kind.LIFT):
        for (k, _), j in zip(stored[kind], match[kind], strict=True):
            if j is None:
                pass  # a resort object, no candidate's
            elif isinstance(j, int):
                out[keys[kind][j]].append(k)
            else:
                assert_never(j)
    return out


def _without(*, model: Model, objects: frozenset[str]) -> Model:
    """The design without the given slopes and lifts, and without the nodes only they hold."""
    slopes = {k: x for k, x in model.slopes.items() if k not in objects}
    lifts = {k: x for k, x in model.lifts.items() if k not in objects}
    used = {n for x in slopes.values() for n in x.nodes} | {n for x in lifts.values() for n in (x.bottom, x.top)}
    nodes = {k: x for k, x in model.nodes.items() if k in used}
    return replace(model, slopes=frozen_map(d=slopes), lifts=frozen_map(d=lifts), nodes=frozen_map(d=nodes))


def _reaches(*, model: Model, areas: list[AreaData], on: tuple[DemWindow, Rules]) -> dict[str, Reach | None]:
    """How every slope and lift stands to the resort's kept islands, as the resort summary judges it."""
    window, rules = on
    graph = build_graph(model=model, window=window, rules=rules)
    lengths = {k: _length(model=model, object_id=k) for k in (*model.slopes, *model.lifts)}
    homes = lift_homes(model=model, areas=areas, tol=same_object_tol(rules=rules), merge_m=rules.hubs.merge_m)
    return dict(
        resort_core(model=model, graph=graph, core=core(graph=graph, model=model), lengths=lengths, homes=homes).reaches
    )


def _freed(*, base: dict[str, Reach | None], now: dict[str, Reach | None], model: Model) -> float:
    """The length of the resort's objects that are loose without any candidate and inside a kept island with one, m."""
    return sum(_length(model=model, object_id=k) for k, r in base.items() if r != Reach.CORE and now[k] == Reach.CORE)


def _length(*, model: Model, object_id: str) -> float:
    """A slope's length along its line or a lift's between its stations, in plan, as the resort summary weighs them."""
    if object_id in model.slopes:
        coords = model.slopes[object_id].coords[:, :2]
        return float(np.sum(pair_distance(a=coords[:-1], b=coords[1:])))
    elif object_id in model.lifts:
        lift = model.lifts[object_id]
        return float(pair_distance(a=model.lonlats(ids=[lift.bottom]), b=model.lonlats(ids=[lift.top])).item(0))
    else:
        msg = f"unreachable: object {object_id} is a slope or a lift"
        raise ValueError(msg)
