# Copyright (c) 2026 Michael Medek
"""The core areas as the summary shows them: each core's own objects, the loose objects nearest it, and its name.

A loose object (disconnected or one-way) belongs to the core nearest it in the plane: it has no way into any core or
a way in one direction only, so the network gives no distance to every core, while the plane gives one to each.
"""

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from skicore.areas import AreaData, importable
from skicore.geo import F64, ball_pairs, line_segments, project_onto_segments, segments_cross
from skicore.graph import Core, SkiGraph
from skicore.kinds import Kind
from skicore.loading import Identity, lift_identity, match_sources, source_lines, unique_features
from skicore.model import Model, id_number
from skicore.places import (
    DIGIT,
    IndexPlaces,
    Taken,
    Tiers,
    free_name,
    layer_places,
    name_candidates,
    name_parts,
    place_index,
)

CORE_ID_PREFIX: Final = "core-"  # a core's id names its lift of the lowest number, kept while that lift stays in it
LOOSE: Final = -1  # the label of an object in no core


@dataclass(frozen=True, eq=False)
class CoreGroup:
    """One core area: its own slopes and lifts, and the loose ones nearest it."""

    id: str
    slopes: tuple[str, ...]
    lifts: tuple[str, ...]
    loose_slopes: tuple[str, ...]  # disconnected or one-way, no nearer to another core
    loose_lifts: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class _Objects:
    """Every slope, then every lift: its id, whether it is a lift, its core label (LOOSE outside), its plan line."""

    ids: list[str]
    is_lift: list[bool]
    label: NDArray[np.int64]
    lines: list[F64]


def _objects(*, model: Model, graph: SkiGraph, core: Core) -> _Objects:
    rows = [(s.id, False, s.nodes[0], s.nodes[-1], s.coords[:, :2]) for s in model.slopes.values()]
    rows += [(x.id, True, x.bottom, x.top, model.lonlats(ids=[x.bottom, x.top])) for x in model.lifts.values()]
    u = np.asarray([graph.index(node_id=r[2]) for r in rows], dtype=np.intp)
    v = np.asarray([graph.index(node_id=r[3]) for r in rows], dtype=np.intp)
    inside = np.asarray([core.in_core(u=a, v=b) for a, b in zip(u.tolist(), v.tolist(), strict=True)], dtype=np.bool_)
    return _Objects(
        ids=[r[0] for r in rows],
        is_lift=[r[1] for r in rows],
        label=np.where(inside, core.labels[u].astype(np.int64), LOOSE),
        lines=[r[4] for r in rows],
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

    A segment nearer a point than a known bound has its middle within the bound plus half its length, so only those
    segments are projected: the nearest core vertex bounds each loose vertex's search, and the gap found that way
    bounds the search from the core's vertices back to the loose segments. Two lines can cross between their vertices,
    so segments whose middles lie within their two half lengths are tested for a crossing too.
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


def core_groups(
    *, model: Model, graph: SkiGraph, core: Core, lift_length: Mapping[str, float]
) -> tuple[CoreGroup, ...]:
    """Every core area with its objects, the largest by lift length first; none while the design holds no core.

    Args:
        model: The design.
        graph: Its graph.
        core: Its core areas.
        lift_length: Every lift's length, m.

    Returns:
        The cores in summary order: the longest summed lift length first, then by the number of their anchor lift.
    """
    if not core.exists:
        return ()
    elif core.exists:
        return _groups(model=model, graph=graph, core=core, lift_length=lift_length)
    else:
        assert_never(core.exists)


def _groups(*, model: Model, graph: SkiGraph, core: Core, lift_length: Mapping[str, float]) -> tuple[CoreGroup, ...]:
    """The core areas of a design that holds one, each with its own objects and the loose ones nearest to it."""
    objs = _objects(model=model, graph=graph, core=core)
    lifts = {
        label: sorted(
            (objs.ids[k] for k in np.flatnonzero(objs.label == label).tolist() if objs.is_lift[k]),
            key=lambda lid: id_number(object_id=lid),
        )
        for label in core.core_labels
    }
    order = sorted(
        core.core_labels, key=lambda c: (-sum(lift_length[x] for x in lifts[c]), id_number(object_id=lifts[c][0]))
    )
    owner = objs.label.copy()
    loose = np.flatnonzero(objs.label == LOOSE)
    if loose.size:
        owner[loose] = np.asarray(order, dtype=np.int64)[_nearest_core(objs=objs, graph=graph, order=order)]
    elif not loose.size:
        pass  # the other case leaves everything as it is
    else:
        assert_never(loose.size)
    groups = []
    for label in order:
        own = np.flatnonzero(objs.label == label).tolist()
        near = np.flatnonzero((owner == label) & (objs.label == LOOSE)).tolist()
        groups.append(
            CoreGroup(
                id=CORE_ID_PREFIX + lifts[label][0],
                slopes=tuple(objs.ids[k] for k in own if not objs.is_lift[k]),
                lifts=tuple(objs.ids[k] for k in own if objs.is_lift[k]),
                loose_slopes=tuple(objs.ids[k] for k in near if not objs.is_lift[k]),
                loose_lifts=tuple(objs.ids[k] for k in near if objs.is_lift[k]),
            )
        )
    return tuple(groups)


def _homes(*, model: Model, areas: Collection[AreaData], tol: float) -> dict[str, frozenset[str]]:
    """Per real lift, the loaded resorts that list its feature; a lift two resorts share is listed by both.

    A real lift is matched to its feature by the line it was imported with, the whole-line assignment of the same
    object, so a data rebuild that moves a station or changes the id keeps its vote; one no loaded feature matches has
    none.
    """
    holders: dict[Identity, set[str]] = {}
    for a in areas:
        for x in importable(area=a).lifts:
            holders.setdefault(lift_identity(lift=x), set()).add(a.id)
    _, lifts = unique_features(areas=list(areas))
    real = [(x.id, source) for x in model.lifts.values() if (source := x.source) is not None]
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


def _home_resorts(*, group: CoreGroup, model: Model, homes: Mapping[str, frozenset[str]]) -> list[str]:
    """Every loaded resort a core's real lifts come from, most lifts first; none without real lifts.

    A tie goes to the first loaded; a real lift whose feature the loaded resorts no longer list votes for none.
    """
    votes: Counter[str] = Counter()
    for lid in group.lifts:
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
    tol: float  # the same-object tolerance that matches a real object to its loaded feature, m


@dataclass
class _Namer:
    """The names given so far and the design's places, indexed once a core first needs one."""

    inputs: NameInputs
    taken: Taken  # the place parts of the names earlier cores hold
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
            # Every place is taken by an earlier core: a core's name only labels the summary, so it shares the nearest.
            return next(name_candidates(tiers=self.places, anchors=at, noun=""))
        else:
            assert_never(name)

    def free(self, *, name: str) -> bool:
        """Whether a resort's name is free: its place parts clash with no earlier core's and it holds no number."""
        parts = name_parts(name=name)
        return not self.taken.clashes(parts=parts) and not DIGIT.search(name)

    def take(self, *, name: str) -> str:
        """Hold a free resort's name."""
        self.taken.own.update(name_parts(name=name))
        return name


def core_names(*, groups: tuple[CoreGroup, ...], inputs: NameInputs) -> tuple[str, ...]:
    """Every core's name, unique and without a number: its home resorts' names joined by " + ", else the nearest place.

    A core that joins several loaded resorts names them all, the one most of its lifts come from first, each unless an
    earlier core holds it; a core none of whose home resorts is free, or one without real lifts, takes the nearest place
    to its highest lift station that no earlier core holds.
    """
    homes = _homes(model=inputs.model, areas=inputs.areas, tol=inputs.tol)
    names = {a.id: a.name for a in inputs.areas}
    namer = _Namer(inputs=inputs, taken=Taken(real=set(), own=set()), places=None)
    out: list[str] = []
    for g in groups:
        own = _home_names(group=g, homes=homes, names=names, namer=namer)
        if own:
            out.append(" + ".join(own))
        elif not own:
            out.append(namer.place(group=g))
        else:
            msg = "unreachable: a core has a free home resort or none"
            raise ValueError(msg)
    return tuple(out)


def _home_names(
    *, group: CoreGroup, homes: Mapping[str, frozenset[str]], names: Mapping[str, str], namer: _Namer
) -> list[str]:
    """The free names of a core's home resorts, the largest first, each held as soon as it is free."""
    out: list[str] = []
    for rid in _home_resorts(group=group, model=namer.inputs.model, homes=homes):
        free = namer.free(name=names[rid])
        if free:
            out.append(namer.take(name=names[rid]))
        elif not free:
            continue
        else:
            assert_never(free)
    return out
