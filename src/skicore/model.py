# Copyright (c) 2026 Michael Medek
"""The immutable design model: nodes, slopes and lifts with the user's own facts only; everything else is derived."""

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeVar, assert_never

import numpy as np

from skicore.capacity import checked_persons
from skicore.errors import ContractError
from skicore.geo import F64, Arr, frame_for
from skicore.kinds import Kind, LiftOrigin, LiftType, RunClass
from skicore.polyline import points_to_polyline

K = TypeVar("K")
V = TypeVar("V")
SLOPE_MIN_NODES: Final = 2  # a slope runs between at least two chain nodes
# The id of each counted kind: its prefix and its number, a node id "n<number>" and so on.
ID_PREFIX: Final[Mapping[Kind, str]] = MappingProxyType({Kind.NODE: "n", Kind.SLOPE: "s", Kind.LIFT: "l"})
assert len(set(ID_PREFIX.values())) == len(ID_PREFIX)  # one prefix names one kind, so an id tells its kind
_PREFIX_KIND: Final[Mapping[str, Kind]] = MappingProxyType({prefix: kind for kind, prefix in ID_PREFIX.items()})


@dataclass(frozen=True)
class Node:
    """A point slopes and lifts end at, in lon, lat and terrain height z."""

    id: str
    lon: float
    lat: float
    z: float

    @property
    def lonlat(self) -> F64:
        """The node's position as a (2,) array."""
        return np.asarray([self.lon, self.lat])


@dataclass(frozen=True, eq=False)
class Source:
    """A real object's alpinfans identity: its source id and the line it was imported with.

    The line is the evidence of the identity, kept apart from the design geometry, so an edited object is still matched
    to its own source after a data rebuild changes the ids.
    """

    id: str
    line: F64  # (n, 2) lon, lat: a run's imported line, a lift's two stations bottom first


def source_id_of(*, sources: tuple[Source, ...]) -> str | None:
    """The alpinfans id of a real object's first source, in skiing order; None for an object that has none."""
    real = bool(sources)
    if real:
        return sources[0].id
    elif not real:
        return None
    else:
        assert_never(real)


def _along(*, at: F64, mapped: F64, tol: tuple[float, float, float], chain: Arr) -> bool:
    """Whether a line runs along a mapped line in order, its carried stretches beyond the mapped ends, both in metres.

    Args:
        at: The line's vertices.
        mapped: The mapped line.
        tol: The same-object tolerance, the tolerance of an end and that of a chain vertex between them, m.
        chain: Per vertex between the ends whether it holds a chain node.
    """
    same, end_tol, node_tol = tol
    on_gap, on_arc = points_to_polyline(points_xy=at[1:-1], line_xy=mapped)
    carried_gap, _ = points_to_polyline(points_xy=at[1:-1], line_xy=np.vstack((at[0], mapped, at[-1])))
    end_gap, _ = points_to_polyline(points_xy=at[[0, -1]], line_xy=mapped)
    on = on_gap <= same
    along = on_arc[on]
    # In order along the mapped line within the same-object tolerance, so carried vertices that all project onto a
    # mapped end jitter by less than it.
    ordered = bool(np.all(np.maximum.accumulate(along) - along <= same))
    # A carried stretch lies beyond a mapped end: before the first vertex on the mapped line or after the last.
    seen = np.cumsum(on)
    beyond = (seen == 0) | ((seen == int(np.sum(on))) & ~on)
    # A meeting leads a line through a node beside it, which moves that chain vertex alone off the mapped line.
    met = chain & (on_gap <= node_tol)
    inner = bool(np.all(on | met | (beyond & (carried_gap <= end_tol)))) and ordered
    return inner and bool(np.all(end_gap <= end_tol))


def has_flat_segment(*, coords: F64, breaks: tuple[int, ...]) -> bool:
    """Whether a segment between two chain nodes of a line has no length: all its vertices at one place.

    Args:
        coords: The line's vertices, (n, 2+) lon, lat first.
        breaks: The vertex index at each chain node.
    """
    return any(bool(np.all(coords[i : j + 1, :2] == coords[i, :2])) for i, j in itertools.pairwise(breaks))


@dataclass(frozen=True, eq=False)
class Slope:
    """A chain of segments between consecutive chain nodes; breaks[i] is the coords index at nodes[i]."""

    id: str
    name: str | None  # None: the generated name applies
    placeholder: bool  # whether the name is a placeholder that waits for the place rule; a set name never is one
    sources: tuple[Source, ...]  # one per feature it was imported from, in skiing order; empty: drawn or proposed
    nodes: tuple[str, ...]
    breaks: tuple[int, ...]
    coords: F64  # (n, 3) lon, lat, z
    sketch: F64  # (k, 2) lon, lat, oriented downhill like the slope
    difficulty: RunClass | None  # published or set by the user; None: the terrain's class

    def __post_init__(self) -> None:
        """Check the chain: two or more nodes, breaks covering every vertex, no segment from a node to itself."""
        if len(self.nodes) < SLOPE_MIN_NODES or len(self.nodes) != len(self.breaks):
            msg = f"slope {self.id}: chain of {len(self.nodes)} nodes and {len(self.breaks)} breaks"
            raise ContractError(msg)
        elif (
            self.breaks[0] != 0
            or self.breaks[-1] != len(self.coords) - 1
            or list(self.breaks) != sorted(set(self.breaks))
        ):
            msg = f"slope {self.id}: breaks {self.breaks} do not cover {len(self.coords)} vertices"
            raise ContractError(msg)
        elif loop := any(a == b for a, b in zip(self.nodes[:-1], self.nodes[1:], strict=True)):
            msg = f"slope {self.id}: a segment joins a node to itself"
            raise ContractError(msg)
        elif has_flat_segment(coords=self.coords, breaks=self.breaks):
            msg = f"slope {self.id}: a segment between chain nodes has no length"
            raise ContractError(msg)
        elif not loop:
            return
        else:
            assert_never(loop)

    @property
    def source_id(self) -> str | None:
        """The alpinfans id of a real slope's first part; None for a drawn or proposed one."""
        return source_id_of(sources=self.sources)

    def on_mapped_line(self, *, tol: float, end_tol: float, node_tol: float) -> bool:
        """Whether the slope is real and runs along the mapped line it was imported with, in order.

        The mapped line of a slope joined at pass-through nodes is its parts' mapped lines in skiing order. Each end
        lies within the end tolerance of the mapped line; every inner vertex on the mapped line lies within the
        same-object tolerance of it, in order along it, a chain vertex a meeting led off it within the node tolerance,
        and the rest, the stretches the import carries on to a station beyond the first and the last of those, within
        the end tolerance of the mapped line carried straight on to the two ends; an edit that re-routes a real slope
        keeps its sources but not this.

        Args:
            tol: The same-object tolerance, m.
            end_tol: The tolerance of an end, m: the link distance it is carried within plus the same-object one.
            node_tol: The tolerance of a chain vertex between the ends, m.
        """
        real = bool(self.sources)
        if not real:
            return False
        elif real:
            line = np.vstack([s.line for s in self.sources])
            frame = frame_for(lonlat=line)
            chain = np.zeros(len(self.coords), dtype=np.bool_)
            chain[list(self.breaks)] = True
            return _along(
                at=frame.xy_of(lonlat=self.coords[:, :2]),
                mapped=frame.xy_of(lonlat=line),
                tol=(tol, end_tol, node_tol),
                chain=chain[1:-1],
            )
        else:
            assert_never(real)

    def run_class(self, *, terrain: RunClass) -> RunClass:
        """The slope's class: its published or user-set difficulty where there is one, otherwise the terrain's.

        Args:
            terrain: The class its terrain gives.
        """
        if self.difficulty is not None:
            return self.difficulty
        elif self.difficulty is None:
            return terrain
        else:
            assert_never(self.difficulty)


@dataclass(frozen=True)
class Lift:
    """A lift between two nodes: its type and how it came about, with an optional set name, capacity and persons.

    A published or set capacity holds until an edit changes the lift's geometry or type, and a chairlift's or surface
    lift's published or set persons per carrier and a set riding down until an edit changes its type.
    """

    id: str
    name: str | None  # None: the generated name applies
    placeholder: bool  # whether the name is a placeholder that waits for the place rule; a set name never is one
    sources: tuple[Source, ...]  # the one feature it was imported from; empty: placed or proposed
    lift_type: LiftType
    bottom: str
    top: str
    capacity: float | None  # published or set by the user, pph; None: its type's default, a tram's from its ride
    persons: int | None  # a chair's or hanger's published or set persons, of its type's sizes; None: its type's
    rides_down: (
        bool  # whether riders also ride it down: as the import's or a lasso tool's way-back check or Edit set it
    )

    def __post_init__(self) -> None:
        """Check the identity and the persons: a real lift is imported from one feature, its carriers of its type."""
        single = len(self.sources) <= 1
        if not single:
            msg = f"lift {self.id}: {len(self.sources)} sources, a lift is imported from one feature"
            raise ContractError(msg)
        elif single:
            checked_persons(lift_type=self.lift_type, persons=self.persons, where=f"lift {self.id}")
        else:
            assert_never(single)

    @property
    def origin(self) -> LiftOrigin:
        """REAL for an imported lift, which has a source; PLACED for every lift the user placed or accepted."""
        real = bool(self.sources)
        if not real:
            return LiftOrigin.PLACED
        elif real:
            return LiftOrigin.REAL
        else:
            assert_never(real)

    @property
    def source_id(self) -> str | None:
        """The alpinfans id of a real lift; None for a placed or proposed one."""
        return source_id_of(sources=self.sources)


@dataclass(frozen=True, eq=False)
class Deleted:
    """A source of a real object the user deleted, with its imported line, so it stays deleted after an id change.

    A deleted slope joined at pass-through nodes leaves one per part.
    """

    kind: Kind  # slope or lift: only objects of one kind can match
    source: Source


@dataclass(frozen=True, eq=False)
class Model:
    """One immutable design: loaded resorts, every node, slope and lift, the deleted real objects, the id counters."""

    alpinfans_version: str
    resort_ids: tuple[str, ...]
    nodes: Mapping[str, Node]
    slopes: Mapping[str, Slope]
    lifts: Mapping[str, Lift]
    deleted: tuple[Deleted, ...]
    counters: Mapping[str, int]  # per kind of ID_PREFIX: the last number handed out

    def lonlats(self, *, ids: Iterable[str]) -> F64:
        """The (n, 2) lon/lat of the given nodes in their order, read without a per-node array."""
        out: F64 = np.asarray([(self.nodes[n].lon, self.nodes[n].lat) for n in ids], dtype=np.float64)
        return out.reshape(-1, 2)


def id_number(*, object_id: str) -> int:
    """The number of an object id, its counter when it was handed out: "l10" is 10, so l2 comes before l10.

    Raises:
        ContractError: The id lacks a prefix of ID_PREFIX or its ASCII number.
    """
    prefix = object_id[:1]
    number = object_id[1:]
    valid = prefix in ID_PREFIX.values() and number.isascii() and number.isdigit()
    if not valid:
        msg = f"object id {object_id!r}: no prefix and number"
        raise ContractError(msg)
    elif valid:
        return int(number)
    else:
        assert_never(valid)


def id_kind(*, object_id: str) -> Kind:
    """The kind an object id names, by its prefix: "l10" is a lift; id_number refuses one with no prefix and number."""
    id_number(object_id=object_id)
    return _PREFIX_KIND[object_id[:1]]


def stretch_of(*, coords: F64, base: F64) -> bool:
    """Whether a line is an unchanged stretch of consecutive vertices of another.

    Args:
        coords: The line, one row per vertex.
        base: The line it may be a stretch of, with the same columns.
    """
    starts = np.flatnonzero(np.all(base == coords[0], axis=1))
    return any(
        k + len(coords) <= len(base) and np.array_equal(base[k : k + len(coords)], coords) for k in starts.tolist()
    )


def frozen_map(*, d: dict[K, V]) -> Mapping[K, V]:
    """An immutable mapping in key order, so every model iterates alike however it was built.

    Every derivation then visits the objects in the same order.
    """
    return MappingProxyType(dict(sorted(d.items())))


def successor(*, ref: str, renames: Mapping[str, str]) -> str:
    """The node a reference names once nodes are replaced: the node that replaced it, else itself."""
    replaced = ref in renames
    if replaced:
        return renames[ref]
    elif not replaced:
        return ref
    else:
        assert_never(replaced)


def empty_model(*, alpinfans_version: str) -> Model:
    """A design with nothing in it yet."""
    return Model(
        alpinfans_version=alpinfans_version,
        resort_ids=(),
        nodes=frozen_map(d={}),
        slopes=frozen_map(d={}),
        lifts=frozen_map(d={}),
        deleted=(),
        counters=frozen_map(d={kind.value: 0 for kind in ID_PREFIX}),
    )


@dataclass
class Builder:
    """A mutable working copy for one edit; done() freezes it and checks every reference."""

    alpinfans_version: str
    resort_ids: list[str]
    nodes: dict[str, Node]
    slopes: dict[str, Slope]
    lifts: dict[str, Lift]
    deleted: list[Deleted]
    counters: dict[str, int]

    @classmethod
    def of(cls, *, model: Model) -> "Builder":
        """A working copy of a model."""
        return cls(
            alpinfans_version=model.alpinfans_version,
            resort_ids=list(model.resort_ids),
            nodes=dict(model.nodes),
            slopes=dict(model.slopes),
            lifts=dict(model.lifts),
            deleted=list(model.deleted),
            counters=dict(model.counters),
        )

    def _next(self, *, kind: Kind) -> str:
        self.counters[kind.value] += 1
        return f"{ID_PREFIX[kind]}{self.counters[kind.value]}"

    def new_node(self, *, lon: float, lat: float, z: float) -> str:
        """Add a node under a fresh id and return that id."""
        nid = self._next(kind=Kind.NODE)
        self.nodes[nid] = Node(id=nid, lon=lon, lat=lat, z=z)
        return nid

    def new_slope_id(self) -> str:
        """A fresh slope id."""
        return self._next(kind=Kind.SLOPE)

    def new_lift_id(self) -> str:
        """A fresh lift id."""
        return self._next(kind=Kind.LIFT)

    def remove_slope(self, *, slope_id: str) -> None:
        """Remove a slope; a real one is remembered as deleted by every source, so it stays deleted after a reload."""
        s = self.slopes.pop(slope_id)
        self.deleted.extend(Deleted(kind=Kind.SLOPE, source=x) for x in s.sources)

    def remove_lift(self, *, lift_id: str) -> None:
        """Remove a lift; a real one is remembered as deleted by its source, so it stays deleted after a reload."""
        lift = self.lifts.pop(lift_id)
        self.deleted.extend(Deleted(kind=Kind.LIFT, source=x) for x in lift.sources)

    def done(self) -> Model:
        """Freeze the copy into a model without unreferenced nodes; an unknown node reference is a broken contract."""
        used = {n for s in self.slopes.values() for n in s.nodes} | {
            n for x in self.lifts.values() for n in (x.bottom, x.top)
        }
        missing = used - self.nodes.keys()
        if missing:
            msg = f"model references unknown nodes {sorted(missing)[:5]}"
            raise ContractError(msg)
        elif not missing:
            return Model(
                alpinfans_version=self.alpinfans_version,
                resort_ids=tuple(self.resort_ids),
                nodes=frozen_map(d={k: v for k, v in self.nodes.items() if k in used}),  # an unreferenced node is none
                slopes=frozen_map(d=self.slopes),
                lifts=frozen_map(d=self.lifts),
                deleted=tuple(self.deleted),
                counters=frozen_map(d=self.counters),
            )
        else:
            msg = "unreachable: the model references unknown nodes or none"
            raise ValueError(msg)
