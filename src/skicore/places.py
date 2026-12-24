# Copyright (c) 2026 Michael Medek
"""Real places, chosen by distance: the named points of the place layer, nearest first.

A name splits into segments at a spaced dash or a comma. A generated name is the nearest free place and its type noun;
free means its place part equals no real name's part and neither contains nor lies inside another name's part.
"""

import itertools
import re
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Final, assert_never

import numpy as np

from skicore.areas import AreaData
from skicore.constants import (
    NAME_TYPE_NOUNS,
    SPHERE_RADIUS_M,
)
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.jsonvalue import Json, json_arr, json_num, json_str
from skicore.kinds import Kind
from skicore.model import Model
from skicore.placeholders import placeholders

# A spaced hyphen, en or em dash parts station segments; a comma lists places, each its own segment.
SEGMENT_SPLIT: Final = re.compile(r"\s+[-\u2013\u2014]\s+|\s*,\s*")
ARABIC: Final = re.compile(r"[1-9]\d*")
ROMAN: Final = re.compile(r"(?=[IVXLC])(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
DIGIT: Final = re.compile(r"\d")  # a generated name holds no number
INDEX_ROW_SIZE: Final = 8  # [id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km]


FORMAT: Final = "Cf"  # the Unicode category of invisible format characters (zero-width space, joiners, marks)


def normalised(*, name: str) -> str:
    """A name in Unicode canonical composition without invisible format characters, which no reader sees."""
    return "".join(c for c in unicodedata.normalize("NFC", name) if unicodedata.category(c) != FORMAT)


def segments(*, name: str) -> list[str]:
    """The station segments of a normalised name, in the order it writes them; an empty name has none."""
    return [s.strip() for s in SEGMENT_SPLIT.split(normalised(name=name)) if s.strip()]


def without_ordinal(*, text: str) -> str:
    """The text without its trailing Arabic or Roman ordinal; a text that is only a number keeps it."""
    head, _, last = text.strip().rpartition(" ")
    numbered = bool(head.strip()) and bool(ARABIC.fullmatch(last) or ROMAN.fullmatch(last))
    if numbered:
        return head.rstrip()
    elif not numbered:
        return text.strip()
    else:
        assert_never(numbered)


def name_parts(*, name: str) -> frozenset[str]:
    """The place parts of a name: its segments without type noun and ordinal, case-folded; what names must not share."""
    parts = (without_ordinal(text=s) for s in segments(name=without_noun(name=name)))
    return frozenset(x.casefold() for x in parts if x)


def without_noun(*, name: str) -> str:
    """A name without the type noun it ends in, compared in any letter case: the noun repeats across names."""
    folded = name.casefold()
    nouns = [n for n in NAME_TYPE_NOUNS.values() if folded.endswith(" " + n.casefold())]
    if not nouns:
        return name.rstrip()  # a real or edited name need not end in a type noun
    elif len(nouns) == 1:
        return name[: len(name) - len(nouns[0])].rstrip()
    else:
        msg = f"unreachable: {name!r} ends in one type noun at most"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class Taken:
    """The place parts a design's names hold: a real name's in the data, every other name's."""

    real: set[str]  # real names share parts among themselves ("Furglersee", "Furglerblick"): only the same part clashes
    own: set[str]  # generated and drawn objects' names: a part that contains or is contained in one clashes

    def clashes(self, *, parts: Collection[str]) -> bool:
        """Whether a part equals a real name's part, or contains or is contained in another name's part."""
        return bool(self.real & set(parts)) or any(a in b or b in a for a in parts for b in self.own)


@dataclass(frozen=True)
class Place:
    """One place and where its name puts it."""

    text: str
    lonlat: F64  # (2,) lon, lat


def own_places(*, name: str, point: F64) -> tuple[Place, ...]:
    """A resort's own places: every segment of its name at its index point; they name core areas, never objects."""
    return tuple(Place(text=without_ordinal(text=s), lonlat=point) for s in segments(name=name))


def sphere_xyz(*, lonlat: F64) -> F64:
    """Points on the sphere of the planner's degree length: a chord between two is their plain distance, m."""
    lon, lat = np.radians(lonlat[:, 0]), np.radians(lonlat[:, 1])
    out: F64 = SPHERE_RADIUS_M * np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    return out


@dataclass(frozen=True, eq=False)
class PlaceIndex:
    """Places with their positions on the sphere."""

    texts: tuple[str, ...]
    xyz: F64  # (n, 3)


def place_index(*, places: Sequence[Place]) -> PlaceIndex:
    """The index over the places; a design without a place layer gives an empty one."""
    lonlat = np.asarray([p.lonlat for p in places], dtype=np.float64).reshape(-1, 2)
    return PlaceIndex(texts=tuple(p.text for p in places), xyz=sphere_xyz(lonlat=lonlat))


def by_distance(*, index: PlaceIndex, anchors: F64) -> list[tuple[float, str]]:
    """Every place with its plain distance to the nearest anchor, m, the nearest first and then by text."""
    at = sphere_xyz(lonlat=anchors.reshape(-1, 2))
    gaps = np.linalg.norm(index.xyz[:, None, :] - at[None, :, :], axis=2).min(axis=1, initial=np.inf)
    return sorted(zip(gaps.tolist(), index.texts, strict=True))


@dataclass(frozen=True, eq=False)
class Tiers:
    """The places in the order a name looks for them: the real points, then, for a core area only, the resorts."""

    points: PlaceIndex  # the named points of the loaded areas' place layers
    farther: PlaceIndex  # every resort's own places of the search index; empty for a slope or lift


def ordered_places(*, tiers: Tiers, anchors: F64) -> Iterator[str]:
    """Every distinct place that holds no number, in the order a name takes it.

    The real points come first, nearest first; then the resorts' own places, the nearer first.
    """
    points = by_distance(index=tiers.points, anchors=anchors)
    seen: set[str] = set()
    for _, text in itertools.chain(points, _lazy(index=tiers.farther, anchors=anchors)):
        if text not in seen and not DIGIT.search(text):
            seen.add(text)
            yield text
        elif not (text not in seen and not DIGIT.search(text)):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)


def _lazy(*, index: PlaceIndex, anchors: F64) -> Iterator[tuple[float, str]]:
    """The places by distance, ordered only once a name reaches them."""
    yield from by_distance(index=index, anchors=anchors)


@dataclass(frozen=True, eq=False)
class IndexPlaces:
    """What the search index gives the names: its places, and each resort's own places by id."""

    places: tuple[Place, ...]  # every resort's own places, at its index point
    own: dict[str, tuple[Place, ...]]  # per resort id, every segment of its name at its index point


def index_places(*, rows: list[Json]) -> IndexPlaces:
    """Every resort's own places of the search index, each at its resort's index point, together and by id.

    The index is read whole at boot, so it always yields places; one that yields none breaks the data contract.
    """
    out: list[Place] = []
    own: dict[str, tuple[Place, ...]] = {}
    for k, row in enumerate(rows):
        rid, own_row = _index_row(row=row, where=f"index row {k}")
        out.extend(own_row)
        own[rid] = own_row
    if not out:
        msg = "the search index yields no place"
        raise ContractError(msg)
    elif out:
        return IndexPlaces(places=tuple(out), own=own)
    else:
        msg = "unreachable: the search index yields places or none"
        raise ValueError(msg)


_IndexRow = tuple[str, tuple[Place, ...]]


def _index_row(*, row: Json, where: str) -> _IndexRow:
    """One search index row: its resort id and its own places."""
    r = json_arr(value=row, where=where)
    if len(r) != INDEX_ROW_SIZE:
        msg = f"{where}: expected {INDEX_ROW_SIZE} fields, got {len(r)}"
        raise ContractError(msg)
    elif len(r) == INDEX_ROW_SIZE:
        return _index_fields(r=r, where=where)
    else:
        msg = "unreachable: the row holds its fields or not"
        raise ValueError(msg)


def _index_fields(*, r: list[Json], where: str) -> _IndexRow:
    """The fields of a search index row of the documented size."""
    point = np.asarray([json_num(value=r[3], where=f"{where} lng"), json_num(value=r[4], where=f"{where} lat")])
    name = json_str(value=r[1], where=f"{where} name")
    rid = json_str(value=r[0], where=f"{where} id")
    own = own_places(name=name, point=point)
    box = [json_num(value=v, where=f"{where} bbox") for v in json_arr(value=r[5], where=f"{where} bbox")]
    if len(box) != len(("w", "s", "e", "n")):
        msg = f"{where}: a bounding box holds four numbers, got {len(box)}"
        raise ContractError(msg)
    elif len(box) == len(("w", "s", "e", "n")):
        return rid, own
    else:
        msg = "unreachable: the bounding box holds four numbers or not"
        raise ValueError(msg)


@dataclass(frozen=True)
class ObjectNames:
    """The name of every slope and lift of a design: its own, or the one the place rule gives it."""

    slopes: dict[str, str]
    lifts: dict[str, str]
    placeholders: frozenset[str]  # the objects whose name is a placeholder, which a later naming replaces


def name_candidates(*, tiers: Tiers, anchors: F64, noun: str) -> Iterator[str]:
    """Every name the place rule can give an object at its anchors, the most fitting first: one place each.

    Args:
        tiers: The places.
        anchors: The anchors, (k, 2) lon, lat: a lift's top station, a slope's start and end.
        noun: What follows the place: a space and the object's type noun, or nothing for a core area.
    """
    for text in ordered_places(tiers=tiers, anchors=anchors):
        yield text + noun


def type_noun(*, kind: Kind) -> str:
    """What follows the place in an object's name: a space and the English noun of its kind (owner rule)."""
    return " " + NAME_TYPE_NOUNS[kind]


def free_name(*, candidates: Iterator[str], taken: Taken) -> str | None:
    """The first candidate whose place parts clash with no part the design holds, which it then holds.

    None when the candidates end: every place in memory is taken.
    """
    for name in candidates:
        parts = name_parts(name=name)
        free = bool(parts) and not taken.clashes(parts=parts)
        if free:
            taken.own.update(parts)
            return name
        elif not free:
            pass  # a candidate without a place part, or one whose part the design holds, gives way to the next
        else:
            assert_never(free)
    return None


def layer_places(*, areas: Iterable[AreaData]) -> list[Place]:
    """The named points of the loaded areas' place layers, each as its name puts it."""
    return [Place(text=normalised(name=x.name), lonlat=x.lonlat) for a in areas for x in a.places]


def held_parts(*, model: Model) -> Taken:
    """The place parts the design's names hold: its real objects', and every other object's but a placeholder's."""
    named = [(s.name, s.source is not None) for s in model.slopes.values() if not s.placeholder]
    named += [(x.name, x.source is not None) for x in model.lifts.values() if not x.placeholder]
    held = [(n, is_real) for n, is_real in named if n is not None]
    real = {x for n, is_real in held if is_real for x in name_parts(name=n)}
    own = {x for n, is_real in held if not is_real for x in name_parts(name=n)}
    return Taken(real=real, own=own)


def object_names(*, model: Model, areas: Collection[AreaData]) -> ObjectNames:
    """Every object's name: its own, or the first free name the place rule gives at its anchors.

    A lift is named from its top station, a slope from its start and end; unnamed lifts, then slopes, in id order, each
    against every name the design holds so far.

    Args:
        model: The design.
        areas: The loaded areas, whose place layers name the objects.
    """
    out = ObjectNames(
        slopes={k: s.name for k, s in model.slopes.items() if s.name is not None},
        lifts={k: x.name for k, x in model.lifts.items() if x.name is not None},
        placeholders=frozenset(),
    )
    slopes = [s for s in model.slopes.values() if s.name is None]
    lifts = [x for x in model.lifts.values() if x.name is None]
    if not slopes and not lifts:
        return out
    elif slopes or lifts:
        namer = _ObjectNamer.of(areas=areas)
        taken = held_parts(model=model)
        found: dict[str, str | None] = {}
        for x in lifts:
            at = model.nodes[x.top].lonlat.reshape(1, 2)
            found[x.id] = namer.name(anchors=at, kind=Kind.LIFT, taken=taken)
        for s in slopes:
            found[s.id] = namer.name(anchors=s.coords[[0, -1], :2], kind=Kind.SLOPE, taken=taken)
        # Where every place is taken, an object keeps a placeholder, which a later naming replaces once a place frees.
        kinds = {x.id: Kind.LIFT for x in lifts if found[x.id] is None}
        kinds.update({s.id: Kind.SLOPE for s in slopes if found[s.id] is None})
        held = [*out.lifts.values(), *out.slopes.values(), *(n for n in found.values() if n is not None)]
        given = {**{k: n for k, n in found.items() if n is not None}, **placeholders(kinds=kinds, held=held)}
        out.lifts.update({x.id: given[x.id] for x in lifts})
        out.slopes.update({s.id: given[s.id] for s in slopes})
        return replace(out, placeholders=frozenset(kinds))
    else:
        msg = "unreachable: the design holds unnamed objects or none"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class _ObjectNamer:
    """What names a design's objects: the real points of the place layer, and only they."""

    tiers: Tiers  # the real points; never a resort's name
    spent: list[bool]  # whether every place in memory is taken, so no later object looks again

    @staticmethod
    def of(*, areas: Collection[AreaData]) -> "_ObjectNamer":
        """The namer of the loaded areas' place layers."""
        tiers = Tiers(points=place_index(places=layer_places(areas=areas)), farther=place_index(places=[]))
        return _ObjectNamer(tiers=tiers, spent=[False])

    def name(self, *, anchors: F64, kind: Kind, taken: Taken) -> str | None:
        """The first free name at the anchors, which the design then holds; None once every place is taken."""
        spent = self.spent[0]
        if spent:
            return None
        elif not spent:
            names = name_candidates(tiers=self.tiers, anchors=anchors, noun=type_noun(kind=kind))
            name = free_name(candidates=names, taken=taken)
            self.spent[0] = name is None
            return name
        else:
            assert_never(spent)
