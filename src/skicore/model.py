# Copyright (c) 2026 Michael Medek
"""The immutable design model: nodes, slopes and lifts with the user's own facts only; everything else is derived."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeVar, assert_never

import numpy as np

from skicore.errors import ContractError
from skicore.geo import F64, frame_for
from skicore.kinds import Kind, LiftOrigin, LiftType, RunClass
from skicore.polyline import points_to_polyline

K = TypeVar("K")
V = TypeVar("V")
SLOPE_MIN_NODES: Final = 2  # a slope runs between at least two chain nodes
# The id of each counted kind: its prefix and its number, a node id "n<number>" and so on.
ID_PREFIX: Final[Mapping[Kind, str]] = MappingProxyType({Kind.NODE: "n", Kind.SLOPE: "s", Kind.LIFT: "l"})
assert len(set(ID_PREFIX.values())) == len(ID_PREFIX)  # one prefix names one kind, so an id tells its kind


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


def source_id_of(*, source: Source | None) -> str | None:
    """The alpinfans id of a real object's source; None for an object that has none."""
    if source is None:
        return None
    elif isinstance(source, Source):
        return source.id
    else:
        assert_never(source)


@dataclass(frozen=True, eq=False)
class Slope:
    """A chain of segments between consecutive chain nodes; breaks[i] is the coords index at nodes[i]."""

    id: str
    name: str | None  # None: the generated name applies
    placeholder: bool  # whether the name is a placeholder that waits for the place rule; a set name never is one
    source: Source | None  # None: drawn or proposed, not real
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
        elif any(
            bool(np.all(self.coords[i : j + 1, :2] == self.coords[i, :2]))
            for i, j in zip(self.breaks[:-1], self.breaks[1:], strict=True)
        ):
            msg = f"slope {self.id}: a segment between chain nodes has no length"
            raise ContractError(msg)
        elif not loop:
            return
        else:
            assert_never(loop)

    @property
    def source_id(self) -> str | None:
        """The alpinfans id of a real slope; None for a drawn or proposed one."""
        return source_id_of(source=self.source)

    def on_mapped_line(self, *, tol: float, end_tol: float) -> bool:
        """Whether the slope is real and runs along the mapped line it was imported with, in order.

        Every vertex between its two ends lies within the same-object tolerance of the mapped line, in order along it,
        and each end within the end tolerance: the import resamples the line by up to half a routing step and clusters
        its ends onto shared nodes, so the ends may lie farther off, never farther than that. The whole line is judged,
        so a slope without a vertex between its ends is mapped only while its ends are. Only such a slope is skied and
        built as mapped; an edit that re-routes a real slope's line keeps its source but not this.

        Args:
            tol: The same-object tolerance, m.
            end_tol: The tolerance of an end, m: the merge distance it is clustered within plus the same-object one.
        """
        if self.source is None:
            return False
        elif isinstance(self.source, Source):
            frame = frame_for(lonlat=self.source.line)
            gap, arc = points_to_polyline(
                points_xy=frame.xy_of(lonlat=self.coords[:, :2]), line_xy=frame.xy_of(lonlat=self.source.line)
            )
            bound = np.full(gap.size, tol)
            bound[[0, -1]] = end_tol
            return bool(np.all(gap <= bound) and np.all(np.diff(arc[1:-1]) >= 0))
        else:
            assert_never(self.source)

    def run_class(self, *, terrain: RunClass) -> RunClass:
        """The slope's class: its published or user-set difficulty where there is one, otherwise the terrain's.

        Args:
            terrain: The class its terrain gives.

        Returns:
            The class every width and route reads.
        """
        if self.difficulty is not None:
            return self.difficulty
        elif self.difficulty is None:
            return terrain
        else:
            assert_never(self.difficulty)


@dataclass(frozen=True)
class Lift:
    """A lift between two nodes: its type and how it came about, with an optional set name, capacity and occupancy.

    A published capacity or occupancy, or a set capacity, holds until an edit changes the lift's geometry or type.
    """

    id: str
    name: str | None  # None: the generated name applies
    placeholder: bool  # whether the name is a placeholder that waits for the place rule; a set name never is one
    source: Source | None  # None: placed or proposed, not real
    lift_type: LiftType
    bottom: str
    top: str
    capacity: float | None  # published or set by the user, pph; None: estimated from its carriers
    occupancy: float | None  # published persons per carrier; None: the type's median

    @property
    def origin(self) -> LiftOrigin:
        """REAL for an imported lift, which has a source; PLACED for every lift the user placed or accepted."""
        if self.source is None:
            return LiftOrigin.PLACED
        elif isinstance(self.source, Source):
            return LiftOrigin.REAL
        else:
            assert_never(self.source)

    @property
    def source_id(self) -> str | None:
        """The alpinfans id of a real lift; None for a placed or proposed one."""
        return source_id_of(source=self.source)


@dataclass(frozen=True, eq=False)
class Deleted:
    """A real object the user deleted: its source with the imported geometry, so it stays deleted after an id change."""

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


def stretch_of(*, coords: F64, base: F64) -> bool:
    """Whether a line is an unchanged stretch of consecutive vertices of another.

    Args:
        coords: The line, one row per vertex.
        base: The line it may be a stretch of, with the same columns.

    Returns:
        Whether some run of consecutive rows of base equals coords exactly.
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
        """Remove a slope; a real one is remembered as deleted, so it stays deleted after a reload."""
        s = self.slopes.pop(slope_id)
        if s.source is not None:
            self.deleted.append(Deleted(kind=Kind.SLOPE, source=s.source))
        elif s.source is None:
            pass  # the other case leaves everything as it is
        else:
            assert_never(s.source)

    def remove_lift(self, *, lift_id: str) -> None:
        """Remove a lift; a real one is remembered as deleted, so it stays deleted after a reload."""
        lift = self.lifts.pop(lift_id)
        if lift.source is not None:
            self.deleted.append(Deleted(kind=Kind.LIFT, source=lift.source))
        elif lift.source is None:
            pass  # the other case leaves everything as it is
        else:
            assert_never(lift.source)

    def done(self) -> Model:
        """Freeze the copy into a model without unreferenced nodes; an unknown node reference is a broken contract."""
        used = {n for s in self.slopes.values() for n in s.nodes} | {
            n for x in self.lifts.values() for n in (x.bottom, x.top)
        }
        missing = used - set(self.nodes)
        if missing:
            msg = f"model references unknown nodes {sorted(missing)[:5]}"
            raise ContractError(msg)
        elif not missing:
            nodes = {k: v for k, v in self.nodes.items() if k in used}  # an unreferenced node is no node
            return Model(
                alpinfans_version=self.alpinfans_version,
                resort_ids=tuple(self.resort_ids),
                nodes=frozen_map(d=nodes),
                slopes=frozen_map(d=self.slopes),
                lifts=frozen_map(d=self.lifts),
                deleted=tuple(self.deleted),
                counters=frozen_map(d=self.counters),
            )
        else:
            msg = "unreachable: the model references unknown nodes or none"
            raise ValueError(msg)
