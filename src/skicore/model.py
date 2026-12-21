# Copyright (c) 2026 Michael Medek
"""The immutable design model: nodes, slopes and lifts with the user's own facts only; everything else is derived."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, TypeVar

import numpy as np

from skicore.errors import ContractError
from skicore.geo import F64
from skicore.kinds import Kind, LiftOrigin, LiftType, RunClass

K = TypeVar("K")
V = TypeVar("V")
SLOPE_MIN_NODES: Final = 2  # a slope runs between at least two chain nodes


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


@dataclass(frozen=True, eq=False)
class Slope:
    """A chain of segments between consecutive chain nodes; breaks[i] is the coords index at nodes[i]."""

    id: str
    name: str | None  # None: the generated name applies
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
        if (
            self.breaks[0] != 0
            or self.breaks[-1] != len(self.coords) - 1
            or list(self.breaks) != sorted(set(self.breaks))
        ):
            msg = f"slope {self.id}: breaks {self.breaks} do not cover {len(self.coords)} vertices"
            raise ContractError(msg)
        if any(a == b for a, b in zip(self.nodes[:-1], self.nodes[1:], strict=True)):
            msg = f"slope {self.id}: a segment joins a node to itself"
            raise ContractError(msg)

    @property
    def source_id(self) -> str | None:
        """The alpinfans id of a real slope; None for a drawn or proposed one."""
        if self.source is None:
            return None
        return self.source.id

    def run_class(self, *, terrain: RunClass) -> RunClass:
        """The slope's class: its published or user-set difficulty where there is one, otherwise the terrain's.

        Args:
            terrain: The class its terrain gives.

        Returns:
            The class every width and route reads.
        """
        if self.difficulty is not None:
            return self.difficulty
        return terrain


@dataclass(frozen=True)
class Lift:
    """A lift between two nodes: its type and how it came about, with an optional set name, capacity and occupancy.

    A published capacity or occupancy, or a set capacity, holds until an edit changes the lift's geometry or type.
    """

    id: str
    name: str | None
    source: Source | None  # None: placed or proposed, not real
    lift_type: LiftType
    origin: LiftOrigin  # REAL for imported lifts, PLACED for every lift the user placed or accepted
    bottom: str
    top: str
    capacity: float | None  # published or set by the user, pph; None: estimated from its carriers
    occupancy: float | None  # published persons per carrier; None: the type's median

    @property
    def source_id(self) -> str | None:
        """The alpinfans id of a real lift; None for a placed or proposed one."""
        if self.source is None:
            return None
        return self.source.id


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
    counters: Mapping[str, int]  # "node", "slope", "lift": the last number handed out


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
        counters=frozen_map(d={"node": 0, "slope": 0, "lift": 0}),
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
    counters: dict[str, int] = field(default_factory=dict)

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

    def _next(self, *, kind: str, prefix: str) -> str:
        self.counters[kind] += 1
        return f"{prefix}{self.counters[kind]}"

    def new_node(self, *, lon: float, lat: float, z: float) -> str:
        """Add a node under a fresh id and return that id."""
        nid = self._next(kind="node", prefix="n")
        self.nodes[nid] = Node(id=nid, lon=lon, lat=lat, z=z)
        return nid

    def new_slope_id(self) -> str:
        """A fresh slope id."""
        return self._next(kind="slope", prefix="s")

    def new_lift_id(self) -> str:
        """A fresh lift id."""
        return self._next(kind="lift", prefix="l")

    def remove_slope(self, *, slope_id: str) -> None:
        """Remove a slope; a real one is remembered as deleted, so it stays deleted after a reload."""
        s = self.slopes.pop(slope_id)
        if s.source is not None:
            self.deleted.append(Deleted(kind=Kind.SLOPE, source=s.source))

    def remove_lift(self, *, lift_id: str) -> None:
        """Remove a lift; a real one is remembered as deleted, so it stays deleted after a reload."""
        lift = self.lifts.pop(lift_id)
        if lift.source is not None:
            self.deleted.append(Deleted(kind=Kind.LIFT, source=lift.source))

    def done(self) -> Model:
        """Freeze the copy into a model without unreferenced nodes; an unknown node reference is a broken contract."""
        used = {n for s in self.slopes.values() for n in s.nodes} | {
            n for x in self.lifts.values() for n in (x.bottom, x.top)
        }
        missing = used - set(self.nodes)
        if missing:
            msg = f"model references unknown nodes {sorted(missing)[:5]}"
            raise ContractError(msg)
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
