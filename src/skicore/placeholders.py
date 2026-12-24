# Copyright (c) 2026 Michael Medek
"""The placeholder names of accepted objects: "New <adjectives> <noun> <type>", until the place rule names them.

An accept never waits for names: each new object takes a placeholder no object of the design holds, drawn by a
generator seeded from the design, and the background naming then gives it its place name. Whether a name is a
placeholder is the object's own stored fact, never read from its text, so a name the user types is never one.
"""

import itertools
import zlib
from collections.abc import Iterable, Iterator
from typing import assert_never

import numpy as np

from skicore.constants import NAME_TYPE_NOUNS, PLACEHOLDER_ADJECTIVES, PLACEHOLDER_NOUNS, PLACEHOLDER_PREFIX


def _words(*, count: int) -> Iterator[tuple[str, ...]]:
    """The adjective sequences of one length: distinct adjectives while the vocabulary holds them, then repeats.

    The lengths grow without bound, so the vocabulary never runs out and never needs a number.
    """
    distinct = count <= len(PLACEHOLDER_ADJECTIVES)
    if distinct:
        return itertools.combinations(PLACEHOLDER_ADJECTIVES, count)
    elif not distinct:
        return itertools.combinations_with_replacement(PLACEHOLDER_ADJECTIVES, count)
    else:
        assert_never(distinct)


def _stems(*, count: int) -> list[str]:
    """Every "New <adjectives> <noun>" with that many adjectives."""
    return [
        " ".join((PLACEHOLDER_PREFIX, *adjectives, noun))
        for adjectives in _words(count=count)
        for noun in PLACEHOLDER_NOUNS
    ]


def _free_stems(*, need: int, held: set[str]) -> list[str]:
    """The stems no held name carries with any type noun, of the fewest adjectives that offer at least `need`."""
    nouns = set(NAME_TYPE_NOUNS.values())
    free: list[str] = []
    for count in itertools.count(start=1):
        free += [s for s in _stems(count=count) if not any(f"{s} {n}" in held for n in nouns)]
        enough = len(free) >= need
        if enough:
            return free
        elif not enough:
            pass  # every stem of this length is held: the next length offers more
        else:
            assert_never(enough)
    msg = "unreachable: the stem lengths never end"
    raise ValueError(msg)


def placeholders(*, kinds: dict[str, str], held: Iterable[str]) -> dict[str, str]:
    """A placeholder for each new object, unique in the design, drawn from the combinations no object holds.

    The generator is seeded by the new objects' ids, so the same accept on the same design gives the same names; the
    vocabulary is unbounded, so any number of objects gets one.

    Args:
        kinds: Object id -> its kind word key: a lift type or "slope", in the order the ids are named.
        held: Every name the design holds.
    """
    free = _free_stems(need=len(kinds), held=set(held))
    rng = np.random.default_rng(zlib.crc32("\n".join(kinds).encode()))
    picks = rng.choice(len(free), size=len(kinds), replace=False).tolist()
    return {oid: f"{free[j]} {NAME_TYPE_NOUNS[kind]}" for (oid, kind), j in zip(kinds.items(), picks, strict=True)}
