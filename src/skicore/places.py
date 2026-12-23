# Copyright (c) 2026 Michael Medek
"""Real places, chosen by distance: the named points of the place layer first, then the places real names put.

A name splits into segments at a spaced dash or a comma. A generated name writes the nearest free place in a learned
form; free means its place part neither contains nor is contained in the place part of any other name of the design.
"""

import itertools
import re
import unicodedata
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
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
from skicore.loading import match_sources, source_lines, unique_features
from skicore.model import Model, Source
from skicore.placeholders import is_placeholder, placeholders
from skicore.rules import NameRules

# A spaced hyphen, en or em dash parts station segments; a comma lists places, each its own segment.
SEGMENT_SPLIT: Final = re.compile(r"\s+[-\u2013\u2014]\s+|\s*,\s*")
WORD: Final = re.compile(r"[^\W\d_]+")  # a maximal run of letters
EDGE: Final = re.compile(r"^[\s,;:/.\u2013\u2014-]+|[\s,;:/\u2013\u2014-]+$")  # separators and space around a place
ARABIC: Final = re.compile(r"[1-9]\d*")
ROMAN: Final = re.compile(r"(?=[IVXLC])(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
DIGIT: Final = re.compile(r"\d")  # a generated name holds no number
SEGMENT_JOIN: Final = " - "  # two places written as two station segments
PAIR: Final = 2  # Definition: a pair writes two places as two station segments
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


def words(*, text: str, rules: NameRules) -> list[str]:
    """The lower-case words of a text: runs of at least a word's letters."""
    return [m.group().lower() for m in WORD.finditer(text) if len(m.group()) >= rules.word_min_letters]


@dataclass(frozen=True)
class Token:
    """One kept word of a segment: where it stands, where its text ends once a facility suffix is cut, its reading."""

    index: int  # its position among the words of the segment
    start: int
    cut: int  # the end of the text it keeps
    stop: int  # its end in the text
    word: str  # the kept text in lower case


def tokens(*, text: str, rules: NameRules) -> list[Token]:
    """The words a place keeps: every word but the facility words, each cut before the facility suffix it ends in."""
    out: list[Token] = []
    for k, m in enumerate(WORD.finditer(text)):
        w = m.group().lower()
        cut = next((s for s in rules.suffixes_longest_first if w.endswith(s)), "")
        if w not in rules.facility_word_set and w != cut:
            out.append(
                Token(index=k, start=m.start(), cut=m.end() - len(cut), stop=m.end(), word=w[: len(w) - len(cut)])
            )
    return out


def _joined(*, text: str, kept: list[Token]) -> str:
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


def _edge(*, base: str, token: Token, rules: NameRules) -> bool:
    """Whether a word at an edge of what remains is no part of a place: a function word or a label."""
    return base[token.start].islower() or len(token.word) < rules.word_min_letters


def _kept(*, segment: str, rules: NameRules) -> tuple[str, list[Token]]:
    """A segment without its ordinal, and its kept words once function words and labels at either end are dropped."""
    base = without_ordinal(text=segment)
    kept = tokens(text=base, rules=rules)
    while kept and _edge(base=base, token=kept[0], rules=rules):
        kept.pop(0)
    while kept and _edge(base=base, token=kept[-1], rules=rules):
        kept.pop()
    return base, kept


def place_part(*, segment: str, rules: NameRules) -> str | None:
    """What a segment writes of a place, as written: its kept words; None when it keeps none ("Lift", "Piste")."""
    base, kept = _kept(segment=segment, rules=rules)
    if kept:
        return EDGE.sub("", _joined(text=base, kept=kept))
    elif not kept:
        return None
    else:
        msg = "unreachable: a segment keeps words or none"
        raise ValueError(msg)


def segment_place(*, segment: str, rules: NameRules) -> str | None:
    """The place one segment names, as written, or None when it names none.

    Lower-case words at either end are function words ("Piste de la Combe" names "Combe"), single letters labels; the
    rest is a place by a generic or a local word, as a word many areas' names hold ("Panorama", "Nord") only describes.
    """
    base, kept = _kept(segment=segment, rules=rules)
    full = [t for t in kept if len(t.word) >= rules.word_min_letters]
    generic = any(t.word.endswith(rules.generics) for t in full)
    local = any(t.word not in rules.common_set for t in full)
    named = generic or local
    if named:
        return EDGE.sub("", _joined(text=base, kept=kept))
    elif not named:
        return None
    else:
        assert_never(named)


def name_parts(*, name: str, rules: NameRules) -> frozenset[str]:
    """The place parts of a name, case-folded and without its type noun: what two names must never share."""
    parts = (place_part(segment=s, rules=rules) for s in segments(name=without_noun(name=name)))
    return frozenset(x.casefold() for x in parts if x is not None)


def without_noun(*, name: str) -> str:
    """A name without the type noun it ends in, compared in any letter case: the noun repeats across names."""
    folded = name.casefold()
    noun = next((n for n in NAME_TYPE_NOUNS.values() if folded.endswith(" " + n.casefold())), "")
    return name[: len(name) - len(noun)].rstrip()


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


def _anchored(*, segment: str, lonlat: F64, rules: NameRules) -> list[Place]:
    text = segment_place(segment=segment, rules=rules)
    if text is None:
        return []
    elif isinstance(text, str):
        return [Place(text=text, lonlat=lonlat)]
    else:
        assert_never(text)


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


def own_places(*, name: str, point: F64) -> tuple[Place, ...]:
    """A loaded resort's own places: every segment of its name at its index point, with or without a generic.

    A resort is always a place for its own objects, so a resort whose name holds no generic still names them.
    """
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
    """The index over the places; a design without a place layer or without real names gives an empty one."""
    lonlat = np.asarray([p.lonlat for p in places], dtype=np.float64).reshape(-1, 2)
    return PlaceIndex(texts=tuple(p.text for p in places), xyz=sphere_xyz(lonlat=lonlat))


def by_distance(*, index: PlaceIndex, anchors: F64) -> list[tuple[float, str]]:
    """Every place with its plain distance to the nearest anchor, m, the nearest first and then by text."""
    at = sphere_xyz(lonlat=anchors.reshape(-1, 2))
    gaps = np.linalg.norm(index.xyz[:, None, :] - at[None, :, :], axis=2).min(axis=1, initial=np.inf)
    return sorted(zip(gaps.tolist(), index.texts, strict=True))


@dataclass(frozen=True, eq=False)
class Tiers:
    """The places in the order a name looks for them: real points, then real names' places, then farther resorts."""

    points: PlaceIndex  # the named points of the loaded areas' place layers
    names: PlaceIndex  # the places of the design's real names and of the extended resort's own name
    farther: PlaceIndex  # the places every resort name of the search index yields


def ordered_places(*, tiers: Tiers, anchors: F64, reach_m: float) -> Iterator[str]:
    """Every distinct place that holds no number, in the order a name takes it.

    The real points within the reach of an anchor come first, nearest first; then the places of real names within
    the reach; then both beyond it, nearest first; last, the search index's resort places, the nearer first.
    """
    points = by_distance(index=tiers.points, anchors=anchors)
    names = by_distance(index=tiers.names, anchors=anchors)
    near = [x for x in points if x[0] <= reach_m] + [x for x in names if x[0] <= reach_m]
    beyond = sorted(x for x in (*points, *names) if x[0] > reach_m)
    seen: set[str] = set()
    for _, text in itertools.chain(near, beyond, _lazy(index=tiers.farther, anchors=anchors)):
        if text not in seen and not DIGIT.search(text):
            seen.add(text)
            yield text


def _lazy(*, index: PlaceIndex, anchors: F64) -> Iterator[tuple[float, str]]:
    """The places by distance, ordered only once a name reaches them."""
    yield from by_distance(index=index, anchors=anchors)


@dataclass(frozen=True, eq=False)
class IndexPlaces:
    """What the search index gives the names: its places, and each resort's own places by id."""

    places: tuple[Place, ...]  # every place an index name yields, at its resort's index point
    own: dict[str, tuple[Place, ...]]  # per resort id, every segment of its name at its index point


def index_places(*, rows: list[Json], rules: NameRules) -> IndexPlaces:
    """The places the search index names, each at its resort's index point, and every resort's own places.

    The index is read whole at boot, so it always yields places; one that yields none breaks the data contract.
    """
    out: list[Place] = []
    own: dict[str, tuple[Place, ...]] = {}
    for k, row in enumerate(rows):
        rid, places, own_row = _index_row(row=row, where=f"index row {k}", rules=rules)
        out.extend(places)
        own[rid] = own_row
    if not out:
        msg = "the search index yields no place"
        raise ContractError(msg)
    elif out:
        return IndexPlaces(places=tuple(out), own=own)
    else:
        msg = "unreachable: the search index yields places or none"
        raise ValueError(msg)


_IndexRow = tuple[str, list[Place], tuple[Place, ...]]


def _index_row(*, row: Json, where: str, rules: NameRules) -> _IndexRow:
    """One search index row: its resort id, the places its name yields and its own places."""
    r = json_arr(value=row, where=where)
    if len(r) != INDEX_ROW_SIZE:
        msg = f"{where}: expected {INDEX_ROW_SIZE} fields, got {len(r)}"
        raise ContractError(msg)
    elif len(r) == INDEX_ROW_SIZE:
        return _index_fields(r=r, where=where, rules=rules)
    else:
        msg = "unreachable: the row holds its fields or not"
        raise ValueError(msg)


def _index_fields(*, r: list[Json], where: str, rules: NameRules) -> _IndexRow:
    """The fields of a search index row of the documented size."""
    point = np.asarray([json_num(value=r[3], where=f"{where} lng"), json_num(value=r[4], where=f"{where} lat")])
    name = json_str(value=r[1], where=f"{where} name")
    places = resort_places(name=name, point=point, rules=rules)
    rid = json_str(value=r[0], where=f"{where} id")
    own = own_places(name=name, point=point)
    box = [json_num(value=v, where=f"{where} bbox") for v in json_arr(value=r[5], where=f"{where} bbox")]
    if len(box) != len(("w", "s", "e", "n")):
        msg = f"{where}: a bounding box holds four numbers, got {len(box)}"
        raise ContractError(msg)
    elif len(box) == len(("w", "s", "e", "n")):
        return rid, places, own
    else:
        msg = "unreachable: the bounding box holds four numbers or not"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class DataNames:
    """Every loaded importable feature as the source it is matched by, with its name in the data, per kind."""

    sources: dict[Kind, list[Source]]
    names: dict[Kind, list[str]]


def original_names(*, areas: Iterable[AreaData]) -> DataNames:
    """The name of every loaded importable feature, each once by its complete identity, with the line it is matched by.

    alpinfans ids are not unique, so distinct features can share an id and their ends; each keeps its own name.
    """
    runs, lifts = unique_features(areas=list(areas))
    return DataNames(
        sources=source_lines(runs=runs, lifts=lifts),
        names={Kind.SLOPE: [r.name for r in runs], Kind.LIFT: [x.name for x in lifts]},
    )


def real_names(*, model: Model, data: DataNames, tol: float) -> dict[str, str]:
    """The data's name of every real slope and lift of a design; one whose feature the data no longer holds has none.

    Each real object is matched to a loaded feature by its whole imported line, one to one per kind, exactly as a
    loaded design rematches its real objects, so a feature shifted by a data build or sharing an id keeps its name.

    Args:
        model: The design.
        data: The loaded features and their names.
        tol: The same-object tolerance, m.

    Returns:
        Object id -> its name in the data, "" for none.
    """
    real: dict[Kind, list[tuple[str, Source]]] = {
        Kind.SLOPE: [(k, x.source) for k, x in model.slopes.items() if x.source is not None],
        Kind.LIFT: [(k, x.source) for k, x in model.lifts.items() if x.source is not None],
    }
    match = match_sources(
        stored={kind: [src for _, src in objs] for kind, objs in real.items()}, fresh=data.sources, tol=tol
    )
    out: dict[str, str] = {}
    for kind, objs in real.items():
        for (oid, _), j in zip(objs, match[kind], strict=True):
            out[oid] = _name_at(names=data.names[kind], j=j)
    return out


def _name_at(*, names: list[str], j: int | None) -> str:
    """The name of the matched feature, "" where none matched."""
    if j is None:
        return ""
    elif isinstance(j, int):
        return names[j]
    else:
        assert_never(j)


def source_places(*, model: Model, names: dict[str, str], rules: NameRules) -> list[tuple[str, Place]]:
    """The places the data's names of the design's real slopes and lifts give, at their imported lines.

    A real object keeps its source line as imported (a run's line in its skiing direction, a lift's stations bottom
    first) whatever an edit does to its name or geometry, so only the data names places, where the data puts them.

    Returns:
        Each place with the id of its object.
    """
    out: list[tuple[str, Place]] = []
    for s in model.slopes.values():
        if s.source is not None:
            out.extend((s.id, p) for p in run_places(name=names[s.id], start=s.source.line[0], rules=rules))
    for x in model.lifts.values():
        if x.source is not None:
            bottom, top = x.source.line[0], x.source.line[-1]
            out.extend((x.id, p) for p in lift_places(name=names[x.id], bottom=bottom, top=top, rules=rules))
    return out


def _own(*, model: Model, index: IndexPlaces) -> list[Place]:
    """The places of the design's resorts' own names.

    Raises:
        ContractError: A loaded resort is not in the search index.
    """
    unknown = sorted(set(model.resort_ids) - set(index.own))
    if unknown:
        msg = f"loaded resorts {unknown} are not in the search index, which every resort is loaded from"
        raise ContractError(msg)
    elif not unknown:
        return [p for rid in model.resort_ids for p in index.own[rid]]
    else:
        msg = "unreachable: some loaded resort is unknown or none is"
        raise ValueError(msg)


def design_places(
    *, model: Model, index: IndexPlaces, areas: Collection[AreaData], rules: NameRules, tol: float
) -> list[tuple[str, Place]]:
    """Every place a design's objects are named after, each with the id of the object it comes from ("" for none).

    Args:
        model: The design.
        index: The places of the search index.
        areas: Every loaded resort area, whose original names name places.
        rules: The learned name rules.
        tol: The same-object tolerance that matches a real object to its loaded feature, m.

    Returns:
        The places of the real objects and of every loaded resort's own name; another resort's name names nothing.
    """
    names = real_names(model=model, data=original_names(areas=areas), tol=tol)
    real = source_places(model=model, names=names, rules=rules)
    return [*real, *(("", p) for p in _own(model=model, index=index))]


@dataclass(frozen=True)
class ObjectNames:
    """The name of every slope and lift of a design: its own, or the one the place rule gives it."""

    slopes: dict[str, str]
    lifts: dict[str, str]


def name_candidates(*, tiers: Tiers, anchors: F64, noun: str, rules: NameRules) -> Iterator[str]:
    """Every name the place rule can give an object at its anchors, the most fitting first: one place each.

    Args:
        tiers: The places.
        anchors: The anchors, (k, 2) lon, lat: a lift's top station, a slope's start and end.
        noun: What follows the place: a space and the object's type noun, or nothing for a core area.
        rules: The learned name rules: the reach.
    """
    for text in ordered_places(tiers=tiers, anchors=anchors, reach_m=rules.reach_m):
        yield text + noun


def type_noun(*, kind: str) -> str:
    """What follows the place in an object's name: a space and the English noun of its kind (owner rule)."""
    return " " + NAME_TYPE_NOUNS[kind]


def name_key(*, name: str) -> str:
    """What two names must not share: their station segments in any order and any letter case."""
    return SEGMENT_JOIN.join(sorted(s.casefold() for s in segments(name=name)))


def free_name(*, candidates: Iterator[str], taken: Taken, rules: NameRules) -> str | None:
    """The first candidate whose place parts clash with no part the design holds, which it then holds.

    None when the candidates end: every place in memory is taken.
    """
    for name in candidates:
        parts = name_parts(name=name, rules=rules)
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


def held_parts(*, model: Model, rules: NameRules) -> Taken:
    """The place parts the design's names hold: its real objects', and every other object's but a placeholder's."""
    named = [(s.name, s.source is not None) for s in model.slopes.values()]
    named += [(x.name, x.source is not None) for x in model.lifts.values()]
    held = [(n, is_real) for n, is_real in named if n is not None and not is_placeholder(name=n)]
    real = {x for n, is_real in held if is_real for x in name_parts(name=n, rules=rules)}
    own = {x for n, is_real in held if not is_real for x in name_parts(name=n, rules=rules)}
    return Taken(real=real, own=own)


def object_names(*, model: Model, areas: Collection[AreaData], rules: NameRules, tol: float) -> ObjectNames:
    """Every object's name: its own, or the first free name the place rule gives at its anchors.

    A lift is named from its top station, a slope from its start and end; unnamed lifts, then slopes, in id order, each
    against every name the design holds so far.

    Args:
        model: The design.
        areas: The loaded areas, whose place layers and real names name the objects.
        rules: The learned name rules.
        tol: The same-object tolerance that matches a real object to its loaded feature, m.
    """
    out = ObjectNames(
        slopes={k: s.name for k, s in model.slopes.items() if s.name is not None},
        lifts={k: x.name for k, x in model.lifts.items() if x.name is not None},
    )
    slopes = [s for s in model.slopes.values() if s.name is None]
    lifts = [x for x in model.lifts.values() if x.name is None]
    if not slopes and not lifts:
        return out
    elif slopes or lifts:
        namer = _ObjectNamer.of(model=model, areas=areas, rules=rules, tol=tol)
        taken = held_parts(model=model, rules=rules)
        found: dict[str, str | None] = {}
        for x in lifts:
            at = model.nodes[x.top].lonlat.reshape(1, 2)
            found[x.id] = namer.name(anchors=at, kind=x.lift_type.value, taken=taken)
        for s in slopes:
            found[s.id] = namer.name(anchors=s.coords[[0, -1], :2], kind=Kind.SLOPE.value, taken=taken)
        # Where every place is taken, an object keeps a placeholder, which a later naming replaces once a place frees.
        kinds = {x.id: x.lift_type.value for x in lifts if found[x.id] is None}
        kinds.update({s.id: Kind.SLOPE.value for s in slopes if found[s.id] is None})
        held = [*out.lifts.values(), *out.slopes.values(), *(n for n in found.values() if n is not None)]
        given = {**{k: n for k, n in found.items() if n is not None}, **placeholders(kinds=kinds, held=held)}
        out.lifts.update({x.id: given[x.id] for x in lifts})
        out.slopes.update({s.id: given[s.id] for s in slopes})
        return out
    else:
        msg = "unreachable: the design holds unnamed objects or none"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class _ObjectNamer:
    """What names a design's objects: the real points and the places of its real names."""

    tiers: Tiers  # the real points, then the places of the design's real names; never a resort's name
    rules: NameRules
    spent: list[bool]  # whether every place in memory is taken, so no later object looks again

    @staticmethod
    def of(*, model: Model, areas: Collection[AreaData], rules: NameRules, tol: float) -> "_ObjectNamer":
        """The namer of a design: its real names read into places once."""
        data = real_names(model=model, data=original_names(areas=areas), tol=tol)
        tiers = Tiers(
            points=place_index(places=layer_places(areas=areas)),
            names=place_index(places=[p for _, p in source_places(model=model, names=data, rules=rules)]),
            farther=place_index(places=[]),
        )
        return _ObjectNamer(tiers=tiers, rules=rules, spent=[False])

    def name(self, *, anchors: F64, kind: str, taken: Taken) -> str | None:
        """The first free name at the anchors, which the design then holds; None once every place is taken."""
        spent = self.spent[0]
        if spent:
            return None
        elif not spent:
            names = name_candidates(tiers=self.tiers, anchors=anchors, noun=type_noun(kind=kind), rules=self.rules)
            name = free_name(candidates=names, taken=taken, rules=self.rules)
            self.spent[0] = name is None
            return name
        else:
            assert_never(spent)
