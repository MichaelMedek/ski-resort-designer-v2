# Copyright (c) 2026 Michael Medek
"""The core areas as the summary shows them: each core's own objects, the loose objects nearest it, and its name.

A loose object (disconnected or one-way) belongs to the core nearest it in the plane: it has no way into any core or
a way in one direction only, so the network gives no distance to every core, while the plane gives one to each.
"""

import itertools
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Final, TypeAliasType, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.spatial import cKDTree

from skicore.areas import AreaData, importable
from skicore.constants import ISLAND_SHARE
from skicore.geo import F64, LocalFrame, ball_pairs, line_segments, project_onto_segments, segments_cross
from skicore.graph import REACH_ORDER, Core, SkiGraph, adjacency, core_of, reached
from skicore.kinds import Kind, Reach
from skicore.loading import Identity, lift_identity, match_sources, source_lines, unique_features
from skicore.model import Model, Slope, id_number
from skicore.places import (
    IndexPlaces,
    Taken,
    Tiers,
    free_name,
    layer_places,
    name_candidates,
    name_parts,
    place_index,
)
from skicore.polyline import cumulative_length

CORE_ID_PREFIX: Final = "core-"  # a core's id names its lift of the lowest number, kept while that lift stays in it
LOOSE: Final = -1  # the label of an object in no core

Homes = TypeAliasType("Homes", Mapping[str, frozenset[str]])  # per real lift, the loaded resorts that list its feature
# The graph's adjacency forward and backward, which tell what a way leads to from a circuit and into it.
Ways = TypeAliasType("Ways", tuple[csr_array[np.float64, tuple[int, int]], csr_array[np.float64, tuple[int, int]]])


@dataclass(frozen=True, eq=False)
class CoreGroup:
    """One core area: its own slopes and lifts, the loose ones nearest it, and the resorts it is a part of."""

    id: str
    slopes: tuple[str, ...]
    lifts: tuple[str, ...]
    loose_slopes: tuple[str, ...]  # disconnected or one-way, no nearer to another core
    loose_lifts: tuple[str, ...]
    resorts: tuple[str, ...]  # the loaded resorts it is a part of, most of its lifts first; none: no real resort


@dataclass(frozen=True, eq=False)
class ResortCore:
    """The core areas that are resorts, each with its objects in summary order, and how every object stands to them."""

    core: Core
    groups: tuple[CoreGroup, ...]
    reaches: Mapping[str, Reach | None]  # every slope's and lift's; None while no core area exists to judge by


@dataclass(frozen=True, eq=False)
class _Objects:
    """Every slope, then every lift: its id, whether a lift, its core label (LOOSE outside), its plan line and ends."""

    ids: list[str]
    is_lift: list[bool]
    label: NDArray[np.int64]
    lines: list[F64]
    u: NDArray[np.intp]  # graph index of the start of the stretch it is judged by
    v: NDArray[np.intp]  # graph index of that stretch's end


@dataclass(frozen=True, eq=False)
class _Circuits:
    """A design's core areas: every object, each area's lifts, the summary order and each object's own or near area."""

    objs: _Objects
    lifts: dict[int, list[str]]
    order: list[int]
    owner: NDArray[np.int64]


def judged_stretch(*, slope: Slope, frame: LocalFrame) -> tuple[str, str]:
    """The two nodes of the stretch a slope is judged by: its longest between consecutive nodes, the first of equals.

    Owner rule: a slope is Disconnected or a One-way trip exactly where its longest stretch is, so a short tail never
    marks a run whose longest part leads into the core; a lift is judged by its stations.

    Args:
        slope: The slope.
        frame: The plane its stretches are measured in.
    """
    along = cumulative_length(xy=frame.xy_of(lonlat=slope.coords[:, :2]))
    i = int(np.argmax(np.diff(along[np.asarray(slope.breaks, dtype=np.intp)])))
    return slope.nodes[i], slope.nodes[i + 1]


def _objects(*, model: Model, graph: SkiGraph, core: Core) -> _Objects:
    rows = [(s.id, False, *judged_stretch(slope=s, frame=graph.frame), s.coords[:, :2]) for s in model.slopes.values()]
    rows += [(x.id, True, x.bottom, x.top, model.lonlats(ids=[x.bottom, x.top])) for x in model.lifts.values()]
    u = np.asarray([graph.index(node_id=r[2]) for r in rows], dtype=np.intp)
    v = np.asarray([graph.index(node_id=r[3]) for r in rows], dtype=np.intp)
    inside = core.in_core(u=u, v=v)
    return _Objects(
        ids=[r[0] for r in rows],
        is_lift=[r[1] for r in rows],
        label=np.where(inside, core.labels[u].astype(np.int64), LOOSE),
        lines=[r[4] for r in rows],
        u=u,
        v=v,
    )


def _projected(*, points: F64, a: F64, b: F64, reach: F64, by_point: bool) -> tuple[NDArray[np.intp], F64]:
    """The distance of every point to every segment whose middle lies within reach, and each pair's query index.

    by_point queries around each point (reach per point), otherwise around each segment's middle (reach per segment).
    """
    if by_point:
        rows, found = ball_pairs(tree=cKDTree((a + b) / 2), points=points, r=reach)
    elif not by_point:
        rows, found = ball_pairs(tree=cKDTree(points), points=(a + b) / 2, r=reach)
    else:
        assert_never(by_point)
    if by_point:
        d = project_onto_segments(points_xy=points[rows], a=a[found], b=b[found])[0]
    elif not by_point:
        d = project_onto_segments(points_xy=points[found], a=a[rows], b=b[rows])[0]
    else:
        assert_never(by_point)
    return rows, np.asarray(d, dtype=np.float64)


def line_gaps(*, loose: list[F64], own: list[F64]) -> F64:
    """Each loose line's least distance to the core's lines: 0 where they cross, else from a vertex to a segment.

    Only segments whose middle lies within a known bound plus half their length are projected; since lines can cross
    between vertices, segments whose middles lie within their two half lengths are tested for a crossing too.
    """
    la, lb, lowner = line_segments(lines=loose)
    ca, cb, _ = line_segments(lines=own)
    points, vertices = np.vstack(loose), np.vstack(own)
    powner = np.repeat(np.arange(len(loose), dtype=np.intp), [len(x) for x in loose])
    bound, _ = cKDTree(vertices).query(points, k=1)
    reach = np.asarray(bound, dtype=np.float64) + float(np.max(np.hypot(*(cb - ca).T))) / 2
    rows, d = _projected(points=points, a=ca, b=cb, reach=reach, by_point=True)
    gap = np.full(len(loose), np.inf)
    np.minimum.at(gap, powner[rows], d)
    back = gap[lowner] + np.hypot(*(lb - la).T) / 2
    rows, d = _projected(points=vertices, a=la, b=lb, reach=back, by_point=False)
    np.minimum.at(gap, lowner[rows], d)
    np.minimum.at(gap, lowner[_crossing(loose=(la, lb), own=(ca, cb))], 0.0)
    return gap


def _crossing(*, loose: tuple[F64, F64], own: tuple[F64, F64]) -> NDArray[np.intp]:
    """The loose segments that cross a segment of the core's lines, each pair's middles within their half lengths."""
    la, lb = loose
    ca, cb = own
    half = np.hypot(*(lb - la).T) / 2 + float(np.max(np.hypot(*(cb - ca).T))) / 2
    rows, found = ball_pairs(tree=cKDTree((ca + cb) / 2), points=(la + lb) / 2, r=half)
    return rows[segments_cross(a0=la[rows], a1=lb[rows], b0=ca[found], b1=cb[found])]


def _nearest_core(*, objs: _Objects, graph: SkiGraph, order: list[int]) -> NDArray[np.intp]:
    """The rank of the core nearest each loose object: the least plane distance between their lines' segments.

    Of cores at one distance the first in summary order takes the object.
    """
    loose_ids = np.flatnonzero(objs.label == LOOSE).tolist()
    loose = [graph.frame.xy_of(lonlat=objs.lines[k]) for k in loose_ids]
    gap = np.empty((len(loose), len(order)))
    for rank, label in enumerate(order):
        own = [graph.frame.xy_of(lonlat=objs.lines[k]) for k in np.flatnonzero(objs.label == label).tolist()]
        gap[:, rank] = line_gaps(loose=loose, own=own)
    return np.asarray(np.argmin(gap, axis=1), dtype=np.intp)


def resort_core(*, model: Model, graph: SkiGraph, core: Core, lengths: Mapping[str, float], homes: Homes) -> ResortCore:
    """The core areas that are resorts, each with its objects; none while the design holds no lift circuit.

    Owner design: a loaded resort's first island in summary order is the resort itself, and each further one a part of
    it where its own share of the resort's slope and lift length is above the island share; a smaller island is no
    resort, so its objects are loose objects of the nearest resort. A core of no real resort is one of its own.

    Args:
        model: The design.
        graph: Its graph.
        core: Every strong component holding both stations of a lift.
        lengths: Every slope's and lift's length, m.
        homes: Per real lift, the loaded resorts that list its feature.

    Returns:
        The core areas, and each with its own and its loose objects in summary order: the longest summed lift length
        first, then by the number of its anchor lift.
    """
    if not core.exists:
        return ResortCore(core=core, groups=(), reaches=dict.fromkeys([*model.slopes, *model.lifts]))
    elif core.exists:
        return _resort_core(model=model, graph=graph, core=core, lengths=lengths, homes=homes)
    else:
        assert_never(core.exists)


def _resort_core(
    *, model: Model, graph: SkiGraph, core: Core, lengths: Mapping[str, float], homes: Homes
) -> ResortCore:
    """The resort parts of a design that holds a lift circuit, its circuits grouped anew only where one is dropped."""
    found = _circuits(model=model, graph=graph, core=core, lift_length=lengths)
    votes = {c: _home_resorts(lifts=found.lifts[c], model=model, homes=homes) for c in found.order}
    islands = {rid: [c for c in found.order if rid in votes[c]] for rid in model.resort_ids}
    length = np.asarray([lengths[k] for k in found.objs.ids], dtype=np.float64)
    ways = (
        adjacency(n=graph.n_nodes, u=graph.edge_u, v=graph.edge_v),
        adjacency(n=graph.n_nodes, u=graph.edge_v, v=graph.edge_u),
    )
    parts = {
        rid: _parts(islands=cs, found=found, labels=core.labels, length=length, ways=ways)
        for rid, cs in islands.items()
    }
    kept = frozenset(c for c in found.order if not votes[c]) | {c for cs in parts.values() for c in cs}
    resorts = {c: tuple(rid for rid in votes[c] if c in parts[rid]) for c in kept}
    whole = kept == core.core_labels
    if whole:
        return ResortCore(
            core=core, groups=_groups(found=found, resorts=resorts), reaches=_reaches(objs=found.objs, core=core)
        )
    elif not whole:
        kept_core = core_of(graph=graph, labels=core.labels, cores=kept)
        regrouped = _circuits(model=model, graph=graph, core=kept_core, lift_length=lengths)
        return ResortCore(
            core=kept_core,
            groups=_groups(found=regrouped, resorts=resorts),
            reaches=_reaches(objs=regrouped.objs, core=kept_core),
        )
    else:
        assert_never(whole)


def _reaches(*, objs: _Objects, core: Core) -> dict[str, Reach | None]:
    """How every object stands to the core areas, by the stretch it is judged by."""
    ranks = core.reaches(u=objs.u, v=objs.v)
    return {k: REACH_ORDER[r] for k, r in zip(objs.ids, ranks.tolist(), strict=True)}


def _parts(*, islands: list[int], found: _Circuits, labels: NDArray[np.int32], length: F64, ways: Ways) -> list[int]:
    """A resort's islands that are parts of it, its first first: each further one, judged alone, where it matters.

    An island matters where its own length, its circuit's objects and the loose objects a way joins to it and to no
    other circuit, is above the island share of the slope and lift length of the resort's islands and the loose
    objects nearest them.
    """
    total = float(length[np.isin(found.owner, islands)].sum())
    return islands[:1] + [
        c
        for c in islands[1:]
        if _own_length(label=c, found=found, labels=labels, length=length, ways=ways) > ISLAND_SHARE * total
    ]


def _own_length(*, label: int, found: _Circuits, labels: NDArray[np.int32], length: F64, ways: Ways) -> float:
    """An island's own length: its circuit's objects and the loose objects a way joins to it and to no other circuit."""
    objs = found.objs
    mine = _joined(objs=objs, labels=labels, circuits=[label], ways=ways)
    theirs = _joined(objs=objs, labels=labels, circuits=[c for c in found.order if c != label], ways=ways)
    alone = (objs.label == LOOSE) & mine & ~theirs
    return float(length[(objs.label == label) | alone].sum())


def _joined(*, objs: _Objects, labels: NDArray[np.int32], circuits: list[int], ways: Ways) -> NDArray[np.bool_]:
    """Per object, whether a way leads from the given circuits to its start or from its end into them."""
    sources = np.flatnonzero(np.isin(labels, circuits))
    forward, backward = ways
    return reached(adj=forward, sources=sources)[objs.u] | reached(adj=backward, sources=sources)[objs.v]


def _circuits(*, model: Model, graph: SkiGraph, core: Core, lift_length: Mapping[str, float]) -> _Circuits:
    """A design's core areas with their objects, in summary order, each loose object with its nearest area."""
    objs = _objects(model=model, graph=graph, core=core)
    lifts = _core_lifts(objs=objs, labels=core.core_labels)
    order = _order(lifts=lifts, lift_length=lift_length)
    return _Circuits(objs=objs, lifts=lifts, order=order, owner=_owners(objs=objs, graph=graph, order=order))


def _core_lifts(*, objs: _Objects, labels: frozenset[int]) -> dict[int, list[str]]:
    """Per core area, its lifts in the order of their number."""
    return {
        label: sorted(
            (objs.ids[k] for k in np.flatnonzero(objs.label == label).tolist() if objs.is_lift[k]),
            key=lambda lid: id_number(object_id=lid),
        )
        for label in labels
    }


def _order(*, lifts: Mapping[int, list[str]], lift_length: Mapping[str, float]) -> list[int]:
    """The core areas in summary order: the longest summed lift length first, then by their anchor lift number."""
    return sorted(lifts, key=lambda c: (-sum(lift_length[x] for x in lifts[c]), id_number(object_id=lifts[c][0])))


def _owners(*, objs: _Objects, graph: SkiGraph, order: list[int]) -> NDArray[np.int64]:
    """Each object's core area: its own, or for a loose one the nearest."""
    owner = objs.label.copy()
    loose = np.flatnonzero(objs.label == LOOSE)
    if loose.size:
        owner[loose] = np.asarray(order, dtype=np.int64)[_nearest_core(objs=objs, graph=graph, order=order)]
    elif not loose.size:
        pass  # the other case leaves everything as it is
    else:
        assert_never(loose.size)
    return owner


def _groups(*, found: _Circuits, resorts: Mapping[int, tuple[str, ...]]) -> tuple[CoreGroup, ...]:
    """Every core area with its own objects, the loose ones nearest to it and its resorts, in summary order."""
    objs = found.objs
    groups = []
    for label in found.order:
        own = np.flatnonzero(objs.label == label).tolist()
        near = np.flatnonzero((found.owner == label) & (objs.label == LOOSE)).tolist()
        groups.append(
            CoreGroup(
                id=CORE_ID_PREFIX + found.lifts[label][0],
                slopes=tuple(objs.ids[k] for k in own if not objs.is_lift[k]),
                lifts=tuple(objs.ids[k] for k in own if objs.is_lift[k]),
                loose_slopes=tuple(objs.ids[k] for k in near if not objs.is_lift[k]),
                loose_lifts=tuple(objs.ids[k] for k in near if objs.is_lift[k]),
                resorts=resorts[label],
            )
        )
    return tuple(groups)


def lift_homes(*, model: Model, areas: Collection[AreaData], tol: float, merge_m: float) -> dict[str, frozenset[str]]:
    """Per real lift, the loaded resorts that list its feature; a lift two resorts share is listed by both.

    A real lift is matched to its feature by the line it was imported with, so a data rebuild that moves a station or
    changes the id keeps its vote; one no loaded feature matches has none.

    Args:
        model: The design.
        areas: The loaded resorts.
        tol: The same-object tolerance that matches a real object to its loaded feature, m.
        merge_m: The learned merge distance, which keeps a piste mapped again out of the import, m.
    """
    holders: dict[Identity, set[str]] = {}
    for a in areas:
        for x in importable(area=a, merge_m=merge_m).lifts:
            holders.setdefault(lift_identity(lift=x), set()).add(a.id)
    _, lifts = unique_features(areas=list(areas), merge_m=merge_m)
    real = [(x.id, source) for x in model.lifts.values() for source in x.sources]
    match = match_sources(
        stored={Kind.SLOPE: [], Kind.LIFT: [source for _, source in real]},
        fresh=source_lines(runs=[], lifts=lifts),
        tol=tol,
    )
    return {
        lid: frozenset(holders[lift_identity(lift=lifts[j])])
        for (lid, _), j in zip(real, match[Kind.LIFT], strict=True)
        if j is not None
    }


def _home_resorts(*, lifts: list[str], model: Model, homes: Homes) -> list[str]:
    """Every loaded resort a core's real lifts come from, most lifts first; none without real lifts.

    A tie goes to the first loaded; a real lift whose feature the loaded resorts no longer list votes for none.
    """
    votes: Counter[str] = Counter()
    for lid in lifts:
        if lid in homes:
            votes.update(homes[lid])
        elif lid not in homes:
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
    return sorted((rid for rid in model.resort_ids if votes[rid] > 0), key=lambda rid: -votes[rid])


@dataclass(frozen=True, eq=False)
class NameInputs:
    """What names the cores: the design, its loaded resorts and the search index's places."""

    model: Model
    areas: Collection[AreaData]
    index: IndexPlaces


@dataclass
class _Namer:
    """The names the resorts hold and the design's places, indexed once a core first needs one."""

    inputs: NameInputs
    taken: Taken  # the place parts of the resorts' names, which no core of no resort takes
    places: Tiers | None

    def place(self, *, group: CoreGroup) -> str:
        """The nearest free place to the core's highest lift station, a real point of the place layer first."""
        model = self.inputs.model
        if self.places is None:
            i = self.inputs
            self.places = Tiers(
                points=place_index(places=layer_places(areas=i.areas)), farther=place_index(places=i.index.places)
            )
        elif isinstance(self.places, Tiers):
            pass  # the places are read once
        else:
            assert_never(self.places)
        top = max((model.nodes[model.lifts[lid].top] for lid in group.lifts), key=lambda n: n.z)
        # A core is named like a place, never like a facility: the bare place.
        at = top.lonlat.reshape(1, 2)
        texts = name_candidates(tiers=self.places, anchors=at, noun="")
        name = free_name(candidates=texts, taken=self.taken)
        if isinstance(name, str):
            return name
        elif name is None:
            # Every place is taken by an earlier core: it shares the nearest, and its number tells the two apart.
            return next(name_candidates(tiers=self.places, anchors=at, noun=""))
        else:
            assert_never(name)


def core_names(*, groups: tuple[CoreGroup, ...], inputs: NameInputs) -> tuple[str, ...]:
    """Every core's unique name: its resorts' names joined by " + ", else the nearest free place, then numbered.

    A name several cores hold, a resort's parts, two loaded resorts of one name or cores that share a place, is followed
    in each by its number among them, from 1 in summary order ("Les Portes du Soleil 2").
    """
    names = {a.id: a.name for a in inputs.areas}
    held = {p for g in groups for rid in g.resorts for p in name_parts(name=names[rid])}
    namer = _Namer(inputs=inputs, taken=Taken(real=set(), own=held), places=None)
    return numbered(names=[_core_names(group=g, names=names, namer=namer) for g in groups])


def _core_names(*, group: CoreGroup, names: Mapping[str, str], namer: _Namer) -> list[str]:
    """One core's names: its resorts', a name two of them share once, or its nearest free place where it has none."""
    real = bool(group.resorts)
    if real:
        return list(dict.fromkeys(names[rid] for rid in group.resorts))
    elif not real:
        return [namer.place(group=group)]
    else:
        assert_never(real)


def numbered(*, names: list[list[str]]) -> tuple[str, ...]:
    """Every core's name, its names joined by " + ", each that several cores hold followed by its number among them.

    Two cores whose names agree hold each of them both, so each carries a number of its own there and the names differ;
    a numbered name another core holds as its own takes the next number free, in summary order, so every name is unique.

    Args:
        names: Per core in summary order, its names, none twice.
    """
    holders = Counter(n for ns in names for n in ns)
    seen: Counter[str] = Counter()
    out: list[str] = []
    for ns in names:
        seen.update(ns)
        out.append(" + ".join(_numbered_name(name=n, holders=holders[n], number=seen[n]) for n in ns))
    return _unique(names=out)


def _unique(*, names: list[str]) -> tuple[str, ...]:
    """The names, each one an earlier name holds already followed by the next number that makes it unique."""
    taken: set[str] = set()
    out: list[str] = []
    for name in names:
        clash = name in taken
        if clash:
            free = (f"{name} {k}" for k in itertools.count(2))
            unique = next(x for x in free if x not in taken and x not in names)
        elif not clash:
            unique = name
        else:
            assert_never(clash)
        taken.add(unique)
        out.append(unique)
    return tuple(out)


def _numbered_name(*, name: str, holders: int, number: int) -> str:
    """A name, followed by its number among the cores that hold it where more than one does."""
    alone = holders == 1
    if alone:
        return name
    elif not alone:
        return f"{name} {number}"
    else:
        assert_never(alone)
