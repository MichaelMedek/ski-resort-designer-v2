# Copyright (c) 2026 Michael Medek
"""Learn the names section of rules.json from the real names of the learning domains (laptop only, deterministic).

A statistic counts presences (a word on one kind of object in one area, or an area's distinct word or segment), so a
name repeated along a mapped tour counts once; each test is one-sided binomial at the constants' significance.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

import numpy as np
from scipy.stats import binom
from sets import IndexRow, area, index_json

from skicore.constants import NAME_TEST_ALPHA, TYPICAL_PCT
from skicore.jsonvalue import Json
from skicore.kinds import NAME_GROUPS, NAME_KINDS, Kind, LiftType
from skicore.loading import lift_stations
from skicore.places import (
    WORD,
    Place,
    index_places,
    lift_places,
    run_places,
    segments,
    sphere_xyz,
    tokens,
    without_ordinal,
)
from skicore.rules import NameRules

HALF = 0.5  # a majority: more than half of the presences
LIFT_KINDS = frozenset(t.value for t in LiftType)

Presence = tuple[str, str, object]  # (item, kind or group, the unit it is present in)
Form = tuple[str, str, tuple[str, str]]  # (item, group, (area, the distinct word or segment it is present in))
Counts = dict[str, Counter[str]]  # item -> kind or group -> its number of distinct presences


# The definition of a word, which the planner reads from the names section: learning and naming share it.
WORD_MIN_LETTERS: Final = 2
WORD_OBJECTIVE: Final = (
    "Definition: a word is a maximal run of at least this many letters; a single letter is a label or an initial."
)


@dataclass(frozen=True)
class Segment:
    """One station segment of a real name, without its trailing ordinal, in the area and kind of its object."""

    area_id: str
    kind: str  # a lift type or the slope
    words: tuple[str, ...]  # lower case, in order
    lowered: tuple[bool, ...]  # whether each word is written starting in lower case


def group_of(*, kind: str) -> str:
    """The suffix group of a name kind: the slope, or a lift of any type."""
    if kind == Kind.SLOPE.value:
        return Kind.SLOPE.value
    if kind in LIFT_KINDS:
        return Kind.LIFT.value
    msg = f"unreachable: name kind {kind!r}"
    raise ValueError(msg)


def significant(*, x: int, n: int, p: float) -> bool:
    """Whether x of n presences are significantly more than a share p predicts (one-sided binomial test).

    Returns:
        True at or below the significance level.
    """
    if x == 0:
        return False
    if x > 0:
        return float(binom.sf(x - 1, n, p)) <= NAME_TEST_ALPHA
    msg = f"unreachable: negative count {x}"
    raise ValueError(msg)


def _segment(*, area_id: str, kind: str, text: str) -> Segment:
    found = [m.group() for m in WORD.finditer(without_ordinal(text=text))]
    kept = [w for w in found if len(w) >= WORD_MIN_LETTERS]
    return Segment(
        area_id=area_id,
        kind=kind,
        words=tuple(w.lower() for w in kept),
        lowered=tuple(w[0].islower() for w in kept),
    )


def learning_segments(*, rows: tuple[IndexRow, ...]) -> tuple[list[Segment], list[tuple[str, str, str]]]:
    """Every distinct segment of the real names of each area's importable features, and every (area, kind, name).

    Returns:
        The segments and the distinct (area, kind, name) triples.
    """
    out: set[Segment] = set()
    names: set[tuple[str, str, str]] = set()
    for row in rows:
        a = area(area_id=row.id)
        named = {(x.lift_type.value, x.name) for x in a.lifts} | {(Kind.SLOPE.value, x.name) for x in a.runs}
        for kind, name in named:
            names.add((row.id, kind, name))
            out.update(_segment(area_id=row.id, kind=kind, text=seg) for seg in segments(name=name))
    kept = [s for s in out if s.words]
    return sorted(kept, key=lambda s: (s.area_id, s.kind, s.words, s.lowered)), sorted(names)


def _counts(*, presences: Iterable[Presence]) -> Counts:
    """The number of distinct presences of each item per kind or group."""
    out: Counts = defaultdict(Counter)
    for item, key, _ in set(presences):
        out[item][key] += 1
    return out


def _shares(*, counts: Counts, keys: tuple[str, ...]) -> dict[str, float]:
    """Each kind's (or group's) share of all presences."""
    total: Counter[str] = Counter()
    for by_key in counts.values():
        total.update(by_key)
    n = sum(total[k] for k in keys)
    return {k: total[k] / n for k in keys}


def specific(*, by_key: Counter[str], shares: dict[str, float]) -> str | None:
    """The one kind (or group) an item is almost only present on, or None.

    Almost only: its presences there are significantly more than the kind's share of all presences predicts, and
    significantly more than half of its presences; the second test needs many presences.

    Returns:
        The kind, or None.
    """
    n = sum(by_key.values())
    hits = [k for k, x in by_key.items() if significant(x=x, n=n, p=shares[k]) and significant(x=x, n=n, p=HALF)]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        return None
    msg = f"unreachable: two kinds hold a majority of {dict(by_key)}"
    raise ValueError(msg)


def word_presences(*, segs: list[Segment]) -> list[Presence]:
    """Every (word, kind, area): a word present on one kind of object in one learning area."""
    return [(w, s.kind, s.area_id) for s in segs for w in s.words]


def group_shares(*, segs: list[Segment]) -> dict[str, float]:
    """Each group's share of all word presences."""
    by_group = [(w, group_of(kind=k), a) for w, k, a in word_presences(segs=segs)]
    return _shares(counts=_counts(presences=by_group), keys=NAME_GROUPS)


def facility_words(*, segs: list[Segment]) -> dict[str, list[str]]:
    """The words of real names almost only present on one kind: one lift type, or the slope.

    Returns:
        The sorted facility words per kind.
    """
    counts = _counts(presences=word_presences(segs=segs))
    shares = _shares(counts=counts, keys=NAME_KINDS)
    out: dict[str, list[str]] = {k: [] for k in NAME_KINDS}
    for w, by_kind in counts.items():
        k = specific(by_key=by_kind, shares=shares)
        if k is not None:
            out[k].append(w)
    return {k: sorted(v) for k, v in out.items()}


@dataclass(frozen=True)
class Compounds:
    """The word endings that close compounds, and every word each of them closes."""

    closed: dict[str, set[str]]  # productive ending -> every distinct word it closes
    productive: frozenset[str]  # endings that close significantly more free-stem words than a random cut gives


def compounds(*, segs: list[Segment]) -> Compounds:
    """The productive word endings: those that close compounds.

    A cut into a stem and an ending, each at least a word long, is a compound when its stem is a free word (written on
    its own); an ending is productive when significantly more of its cuts have a free stem than the overall share.
    """
    free = {w for s in segs for w in s.words}
    lo = WORD_MIN_LETTERS
    cuts = [(w[:i], w[i:]) for w in sorted(free) for i in range(lo, len(w) - lo + 1)]
    p_free = sum(stem in free for stem, _ in cuts) / len(cuts)
    ends: defaultdict[str, set[str]] = defaultdict(set)
    joined: defaultdict[str, set[str]] = defaultdict(set)
    for stem, end in cuts:
        ends[end].add(stem + end)
        if stem in free:
            joined[end].add(stem + end)
    productive = frozenset(e for e, ws in joined.items() if significant(x=len(ws), n=len(ends[e]), p=p_free))
    return Compounds(closed={e: ends[e] for e in productive}, productive=productive)


def compound_presences(*, segs: list[Segment], comp: Compounds) -> list[Form]:
    """Every (ending, group, (area, word)): a word a productive ending closes, in a name of the group in one area."""
    out: list[Form] = []
    for s in segs:
        for w in s.words:
            out.extend((e, group_of(kind=s.kind), (s.area_id, w)) for e in comp.productive if w in comp.closed[e])
    return out


def facility_suffixes(*, segs: list[Segment], comp: Compounds) -> dict[str, list[str]]:
    """The productive endings whose compounds are almost only present on one group.

    Returns:
        The sorted facility suffixes per group.
    """
    shares = group_shares(segs=segs)
    out: dict[str, list[str]] = {g: [] for g in NAME_GROUPS}
    for e, by_group in _counts(presences=compound_presences(segs=segs, comp=comp)).items():
        g = specific(by_key=by_group, shares=shares)
        if g is not None:
            out[g].append(e)
    return {g: sorted(v) for g, v in out.items()}


def function_words(*, segs: list[Segment]) -> set[str]:
    """Words written in lower case after the first word of a segment significantly more often than not."""
    inner: Counter[str] = Counter()
    lower: Counter[str] = Counter()
    for s in segs:
        for w, low in zip(s.words[1:], s.lowered[1:], strict=True):
            inner[w] += 1
            lower[w] += int(low)
    return {w for w, n in inner.items() if significant(x=lower[w], n=n, p=HALF)}


def heads(*, segs: list[Segment]) -> set[str]:
    """Words heading a segment of several words significantly more often than a word's share of the heads predicts."""
    positions = sum(len(s.words) for s in segs)
    p_head = sum(1 for s in segs if len(s.words) > 1) / positions
    head: Counter[str] = Counter(s.words[0] for s in segs if len(s.words) > 1)
    held: Counter[str] = Counter(w for s in segs for w in set(s.words))
    return {w for w, n in held.items() if significant(x=head[w], n=n, p=p_head)}


@dataclass(frozen=True)
class Facilities:
    """The learned facility words and suffixes, and the function words: none of them is a toponymic generic."""

    words: dict[str, list[str]]
    suffixes: dict[str, list[str]]
    function: set[str]

    def excludes(self, *, word: str) -> bool:
        """Whether a word is a facility word, a function word, or is or ends in a facility suffix.

        Returns:
            True when the word can be no generic.
        """
        named = {w for ws in self.words.values() for w in ws} | self.function
        return word in named or any(word.endswith(e) for es in self.suffixes.values() for e in es)


def generics(*, segs: list[Segment], comp: Compounds, facilities: Facilities) -> list[str]:
    """The productive endings and head words present in lift and slope names alike in many areas.

    A form is a distinct compound a generic closes or segment it heads. Many: its forms span enough areas for the
    presence sign test to be significant. Alike: present on lifts and on slopes, and almost only on neither group.

    Returns:
        The sorted generics.
    """
    shares = group_shares(segs=segs)
    lead = heads(segs=segs)
    presences = compound_presences(segs=segs, comp=comp)
    presences += [
        (s.words[0], group_of(kind=s.kind), (s.area_id, " ".join(s.words)))
        for s in segs
        if len(s.words) > 1 and s.words[0] in lead
    ]
    areas: defaultdict[str, set[str]] = defaultdict(set)
    for g, _, unit in presences:
        areas[g].add(unit[0])
    out: list[str] = []
    for g, by_group in _counts(presences=presences).items():
        on_both = all(by_group[k] > 0 for k in NAME_GROUPS)
        many = significant(x=len(areas[g]), n=len(areas[g]), p=HALF)
        if on_both and many and specific(by_key=by_group, shares=shares) is None and not facilities.excludes(word=g):
            out.append(g)
    return sorted(out)


def common_words(*, names: list[tuple[str, str, str]], rules: NameRules) -> list[str]:
    """The words present in many learning areas, which name no place.

    A place is local, so a word that the names of so many areas hold that the sign test of presence alone is
    significant describes ("Panoramabahn", "Les Chamois", "Nordabfahrt") rather than naming where it stands.

    Args:
        names: The distinct (area, kind, name) of the learning domains.
        rules: The learned facility words and suffixes, which cut a word's stem.

    Returns:
        The sorted common words.
    """
    held: defaultdict[str, set[str]] = defaultdict(set)
    for area_id, _, name in names:
        for seg in segments(name=name):
            for k in tokens(text=without_ordinal(text=seg), rules=rules):
                held[k.word].add(area_id)
    return sorted(
        w for w, a in held.items() if len(w) >= rules.word_min_letters and significant(x=len(a), n=len(a), p=HALF)
    )


def _area_places(*, area_id: str, rules: NameRules) -> list[tuple[int, Place]]:
    """The places the real names of one area give where they put them, each with its feature's number."""
    a = area(area_id=area_id)
    out: list[tuple[int, Place]] = []
    for k, x in enumerate(a.lifts):
        st = lift_stations(lift=x)
        out.extend((k, q) for q in lift_places(name=x.name, bottom=st[0], top=st[-1], rules=rules))
    for k, r in enumerate(a.runs, start=len(a.lifts)):
        out.extend((k, q) for q in run_places(name=r.name, start=r.lonlat[0], rules=rules))
    return out


def place_reach(*, rows: tuple[IndexRow, ...], rules: NameRules) -> float:
    """How far a real name typically reaches for its place, m.

    For every place a real name puts somewhere, the plain distance to the nearest place of the same text that another
    feature of its area or the search index puts elsewhere; the reach is the upper typical percentile of them.

    Args:
        rows: The learning domains.
        rules: The learned extraction.

    Returns:
        The reach, m.
    """
    index = index_places(rows=index_json(), rules=rules).places
    gaps: list[float] = []
    for row in rows:
        owned = [*_area_places(area_id=row.id, rules=rules), *((-1, q) for q in index)]
        texts = np.asarray([q.text for _, q in owned])
        owners = np.asarray([k for k, _ in owned])
        xyz = sphere_xyz(lonlat=np.asarray([q.lonlat for _, q in owned], dtype=np.float64))
        for i, (k, q) in enumerate(owned):
            other = (texts == q.text) & (owners != k)
            if k >= 0 and np.any(other):
                gaps.append(float(np.min(np.linalg.norm(xyz[other] - xyz[i], axis=1))))
    return round(float(np.percentile(gaps, TYPICAL_PCT)), 1)


def name_rules(*, rows: tuple[IndexRow, ...]) -> dict[str, Json]:
    """The learned names section: facility words and suffixes, toponymic generics and the place forms.

    Args:
        rows: The learning domains.
    """
    segs, names = learning_segments(rows=rows)
    comp = compounds(segs=segs)
    facilities = Facilities(
        words=facility_words(segs=segs),
        suffixes=facility_suffixes(segs=segs, comp=comp),
        function=function_words(segs=segs),
    )
    found = generics(segs=segs, comp=comp, facilities=facilities)
    # The common words, forms and reach are read with the extraction learned so far, which reads no form and no reach.
    cutting = NameRules(
        facility_words=MappingProxyType({k: tuple(v) for k, v in facilities.words.items()}),
        facility_suffixes=MappingProxyType({g: tuple(v) for g, v in facilities.suffixes.items()}),
        generics=tuple(found),
        common_words=(),
        reach_m=0.0,
        word_min_letters=WORD_MIN_LETTERS,
    )
    extraction = replace(cutting, common_words=tuple(common_words(names=names, rules=cutting)))
    return {
        "facility_words": {k: list(v) for k, v in facilities.words.items()},
        "facility_suffixes": {g: list(v) for g, v in facilities.suffixes.items()},
        "generics": list(found),
        "common_words": list(extraction.common_words),
        "reach_m": place_reach(rows=rows, rules=extraction),
        "word_min_letters": {"value": WORD_MIN_LETTERS, "objective": WORD_OBJECTIVE},
    }
