# Copyright (c) 2026 Michael Medek
"""Real places read from real names by the learned name rules, anchored where each name puts them, chosen by distance.

A name splits into station segments at a spaced dash; a segment loses its facility words and facility suffixes, and
what remains is a place when one of its words is or ends in a toponymic generic.
"""

import itertools
import re
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from skicore.constants import NAME_WORD_MIN_LETTERS, SPHERE_RADIUS_M
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.jsonvalue import Json, json_arr, json_num, json_str
from skicore.kinds import Ordinal
from skicore.model import Model
from skicore.rules import NameRules

SEGMENT_SPLIT: Final = re.compile(r"\s+[-\u2013\u2014]\s+")  # a spaced hyphen, en or em dash parts station segments
WORD: Final = re.compile(r"[^\W\d_]+")  # a maximal run of letters
EDGE: Final = re.compile(r"^[\s,;:/.\u2013\u2014-]+|[\s,;:/\u2013\u2014-]+$")  # separators and space around a place
ARABIC: Final = re.compile(r"[1-9]\d*")
ROMAN: Final = re.compile(r"(?=[IVXLC])(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
_ROMAN_VALUES: Final = (("XC", 90), ("L", 50), ("XL", 40), ("X", 10), ("IX", 9), ("V", 5), ("IV", 4), ("I", 1))
INDEX_ROW_SIZE: Final = 8  # [id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km]


def segments(*, name: str) -> list[str]:
    """The station segments of a name, in the order it writes them; an empty name has none."""
    return [s.strip() for s in SEGMENT_SPLIT.split(name) if s.strip()]


@dataclass(frozen=True)
class Numbered:
    """A text split into its base and its trailing ordinal, if it has one."""

    base: str
    ordinal: Ordinal | None
    number: int  # 0 without an ordinal


def split_ordinal(*, text: str) -> Numbered:
    """The text without its trailing ordinal, and the ordinal; a text that is only a number keeps it."""
    head, _, last = text.strip().rpartition(" ")
    for form, pattern in ((Ordinal.ARABIC, ARABIC), (Ordinal.ROMAN, ROMAN)):
        if head.strip() and pattern.fullmatch(last):
            return Numbered(base=head.rstrip(), ordinal=form, number=ordinal_value(text=last, ordinal=form))
    return Numbered(base=text.strip(), ordinal=None, number=0)


def words(*, text: str) -> list[str]:
    """The lower-case words of a text: runs of at least two letters."""
    return [m.group().lower() for m in WORD.finditer(text) if len(m.group()) >= NAME_WORD_MIN_LETTERS]


@dataclass(frozen=True)
class _Token:
    """One kept word of a segment: where it stands, where its text ends once a facility suffix is cut, its reading."""

    index: int  # its position among the words of the segment
    start: int
    cut: int  # the end of the text it keeps
    stop: int  # its end in the text
    word: str  # the kept text in lower case


def _tokens(*, text: str, rules: NameRules) -> list[_Token]:
    """The words a place keeps: every word but the facility words, each cut before the facility suffix it ends in."""
    out: list[_Token] = []
    for k, m in enumerate(WORD.finditer(text)):
        w = m.group().lower()
        cut = next((s for s in rules.suffixes_longest_first if w.endswith(s)), "")
        if w not in rules.facility_word_set and w != cut:
            out.append(
                _Token(index=k, start=m.start(), cut=m.end() - len(cut), stop=m.end(), word=w[: len(w) - len(cut)])
            )
    return out


def _joined(*, text: str, kept: list[_Token]) -> str:
    """The kept words with the text between neighbours, and one space where a dropped word stood between them."""
    parts = [text[kept[0].start : kept[0].cut]]
    for a, b in itertools.pairwise(kept):
        if b.index == a.index + 1:
            parts.append(text[a.stop : b.start])
        if b.index > a.index + 1:
            parts.append(" ")
        parts.append(text[b.start : b.cut])
    out = "".join(parts)
    # A place that ends inside brackets ("Grünten (Rettenberg)") keeps the bracket its last word closes.
    if out.count("(") > out.count(")"):
        return out + ")"
    if out.count("(") <= out.count(")"):
        return out
    msg = "unreachable: bracket counts compare"
    raise ValueError(msg)


def segment_place(*, segment: str, rules: NameRules) -> str | None:
    """The place one segment names, as written, or None when no word of what remains is or ends in a generic.

    Words starting in lower case at either end are function words of the name ("Piste de la Combe" names "Combe"),
    never part of the place.
    """
    base = split_ordinal(text=segment).base
    kept = _tokens(text=base, rules=rules)
    while kept and base[kept[0].start].islower():
        kept.pop(0)
    while kept and base[kept[-1].start].islower():
        kept.pop()
    if any(len(t.word) >= NAME_WORD_MIN_LETTERS and t.word.endswith(rules.generics) for t in kept):
        return EDGE.sub("", _joined(text=base, kept=kept))
    return None


@dataclass(frozen=True)
class Place:
    """One place and where its name puts it."""

    text: str
    lonlat: F64  # (2,) lon, lat


def _anchored(*, segment: str, lonlat: F64, rules: NameRules) -> list[Place]:
    text = segment_place(segment=segment, rules=rules)
    if text is None:
        return []
    return [Place(text=text, lonlat=lonlat)]


def lift_places(*, name: str, bottom: F64, top: F64, rules: NameRules) -> list[Place]:
    """A lift's places: its first and last segment at its bottom and top station, a single segment at its top."""
    segs = segments(name=name)
    if not segs:
        return []
    if len(segs) == 1:
        return _anchored(segment=segs[0], lonlat=top, rules=rules)
    if len(segs) > 1:
        return [
            *_anchored(segment=segs[0], lonlat=bottom, rules=rules),
            *_anchored(segment=segs[-1], lonlat=top, rules=rules),
        ]
    msg = f"unreachable: {len(segs)} segments"
    raise ValueError(msg)


def run_places(*, name: str, start: F64, rules: NameRules) -> list[Place]:
    """A run's places: every segment of its name at its start."""
    return [p for s in segments(name=name) for p in _anchored(segment=s, lonlat=start, rules=rules)]


def resort_places(*, name: str, point: F64, rules: NameRules) -> list[Place]:
    """A resort's places: every segment of its name at its index point."""
    return [p for s in segments(name=name) for p in _anchored(segment=s, lonlat=point, rules=rules)]


def sphere_xyz(*, lonlat: F64) -> F64:
    """Points on the sphere of the planner's degree length: a chord between two is their plain distance, m."""
    lon, lat = np.radians(lonlat[:, 0]), np.radians(lonlat[:, 1])
    out: F64 = SPHERE_RADIUS_M * np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    return out


@dataclass(frozen=True, eq=False)
class PlaceIndex:
    """Every place in memory with a k-d tree over its positions."""

    texts: tuple[str, ...]
    tree: cKDTree


def place_index(*, places: list[Place]) -> PlaceIndex:
    """The index over the places; none at all is a broken contract, the search index always yields some."""
    if not places:
        msg = "no name in memory yields a place"
        raise ContractError(msg)
    xyz = sphere_xyz(lonlat=np.asarray([p.lonlat for p in places], dtype=np.float64))
    return PlaceIndex(texts=tuple(p.text for p in places), tree=cKDTree(xyz))


def nearest_places(*, index: PlaceIndex, lonlat: F64) -> tuple[NDArray[np.intp], F64]:
    """The nearest place to each point by plain distance: its index in the place list and its distance, m."""
    d, i = cast("tuple[F64, NDArray[np.intp]]", index.tree.query(sphere_xyz(lonlat=lonlat.reshape(-1, 2))))
    return i, d


def ordinal_value(*, text: str, ordinal: Ordinal) -> int:
    """The number an ordinal of the given form writes."""
    if ordinal == Ordinal.ARABIC:
        return int(text)
    if ordinal == Ordinal.ROMAN:
        total, rest = 0, text
        for letters, value in _ROMAN_VALUES:
            while rest.startswith(letters):
                total, rest = total + value, rest[len(letters) :]
        return total
    msg = f"unreachable: ordinal form {ordinal!r}"
    raise ValueError(msg)


def ordinal_text(*, number: int, ordinal: Ordinal) -> str:
    """A number written in the learned ordinal form."""
    if ordinal == Ordinal.ARABIC:
        return str(number)
    if ordinal == Ordinal.ROMAN:
        out, rest = "", number
        for letters, value in _ROMAN_VALUES:
            while rest >= value:
                out, rest = out + letters, rest - value
        return out
    msg = f"unreachable: ordinal form {ordinal!r}"
    raise ValueError(msg)


def numbered(*, place: str, taken: frozenset[str], rules: NameRules) -> str:
    """The place as the name, or with the smallest learned ordinal that no object of its kind already has."""
    if place not in taken:
        return place
    number = rules.ordinal_first
    while f"{place} {ordinal_text(number=number, ordinal=rules.ordinal)}" in taken:
        number += 1
    return f"{place} {ordinal_text(number=number, ordinal=rules.ordinal)}"


def index_places(*, rows: list[Json], rules: NameRules) -> tuple[Place, ...]:
    """The places the search index names, each at its resort's index point.

    The index is read whole at boot, so it always yields places; one that yields none breaks the data contract.
    """
    out: list[Place] = []
    for k, row in enumerate(rows):
        where = f"index row {k}"
        r = json_arr(value=row, where=where)
        if len(r) != INDEX_ROW_SIZE:
            msg = f"{where}: expected {INDEX_ROW_SIZE} fields, got {len(r)}"
            raise ContractError(msg)
        point = np.asarray([json_num(value=r[3], where=f"{where} lng"), json_num(value=r[4], where=f"{where} lat")])
        out.extend(resort_places(name=json_str(value=r[1], where=f"{where} name"), point=point, rules=rules))
    if not out:
        msg = "the search index yields no place"
        raise ContractError(msg)
    return tuple(out)


def object_places(*, model: Model, rules: NameRules) -> list[tuple[str, Place]]:
    """The places the names of the design's real slopes and lifts give, each with the id of its object."""
    out: list[tuple[str, Place]] = []
    for s in model.slopes.values():
        if s.source is not None and s.name is not None:
            out.extend((s.id, p) for p in run_places(name=s.name, start=s.coords[0, :2], rules=rules))
    for x in model.lifts.values():
        if x.source is not None and x.name is not None:
            bottom, top = model.nodes[x.bottom].lonlat, model.nodes[x.top].lonlat
            out.extend((x.id, p) for p in lift_places(name=x.name, bottom=bottom, top=top, rules=rules))
    return out


@dataclass(frozen=True)
class ObjectNames:
    """The name of every slope and lift of a design: its own, or the one the place rule gives it."""

    slopes: dict[str, str]
    lifts: dict[str, str]


def object_names(*, model: Model, index: tuple[Place, ...], rules: NameRules) -> ObjectNames:
    """Every object's name: its own, or the place nearest its anchor, numbered against its kind's names.

    A lift takes the place nearest its top station, a slope the place nearest its start; unnamed objects are named
    in id order, each against the names its kind holds so far.
    """
    out = ObjectNames(
        slopes={k: s.name for k, s in model.slopes.items() if s.name is not None},
        lifts={k: x.name for k, x in model.lifts.items() if x.name is not None},
    )
    slopes = [s for s in model.slopes.values() if s.name is None]
    lifts = [x for x in model.lifts.values() if x.name is None]
    if not slopes and not lifts:
        return out
    places = place_index(places=[*(p for _, p in object_places(model=model, rules=rules)), *index])
    _name_after(
        names=out.slopes,
        ids=[s.id for s in slopes],
        points=[s.coords[0, :2] for s in slopes],
        places=places,
        rules=rules,
    )
    tops = [model.nodes[x.top].lonlat for x in lifts]
    _name_after(names=out.lifts, ids=[x.id for x in lifts], points=tops, places=places, rules=rules)
    return out


def _name_after(
    *, names: dict[str, str], ids: list[str], points: list[F64], places: PlaceIndex, rules: NameRules
) -> None:
    """Name each object after the place nearest its point, numbered against the names already given."""
    if not ids:
        return
    nearest, _ = nearest_places(index=places, lonlat=np.asarray(points, dtype=np.float64))
    for object_id, i in zip(ids, nearest.tolist(), strict=True):
        names[object_id] = numbered(place=places.texts[i], taken=frozenset(names.values()), rules=rules)
