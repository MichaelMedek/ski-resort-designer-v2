# Copyright (c) 2026 Michael Medek
"""The placeholder names of accepted objects: "New <adjective> <noun> <type>", until the place rule names them.

An accept never waits for names: each new object takes a placeholder no object of the design holds, drawn by a
generator seeded from the design, and the background naming then gives it its place name.
"""

import re
import zlib
from collections.abc import Iterable
from typing import Final

import numpy as np

from skicore.constants import NAME_TYPE_NOUNS, PLACEHOLDER_ADJECTIVES, PLACEHOLDER_NOUNS, PLACEHOLDER_PREFIX
from skicore.errors import ContractError

PATTERN: Final = re.compile(
    rf"{PLACEHOLDER_PREFIX} (?P<adjective>{'|'.join(PLACEHOLDER_ADJECTIVES)}) (?P<noun>{'|'.join(PLACEHOLDER_NOUNS)}) "
    rf"(?:{'|'.join(re.escape(w) for w in NAME_TYPE_NOUNS.values())})"
)


def is_placeholder(*, name: str) -> bool:
    """Whether a name is a placeholder: it waits for the place rule, and a name the user sets never is one."""
    return PATTERN.fullmatch(name) is not None


def _held(*, names: Iterable[str]) -> set[tuple[str, str]]:
    """The adjective and noun of every placeholder the names hold."""
    return {(m["adjective"], m["noun"]) for n in names if (m := PATTERN.fullmatch(n)) is not None}


def placeholders(*, kinds: dict[str, str], held: Iterable[str]) -> dict[str, str]:
    """A placeholder for each new object, unique in the design, drawn from the combinations no object holds.

    The generator is seeded by the new objects' ids, so the same accept on the same design gives the same names.

    Args:
        kinds: Object id -> its kind word key: a lift type or "slope", in the order the ids are named.
        held: Every name the design holds.

    Raises:
        ContractError: The vocabulary holds fewer free combinations than new objects.
    """
    taken = _held(names=held)
    free = [(a, n) for a in PLACEHOLDER_ADJECTIVES for n in PLACEHOLDER_NOUNS if (a, n) not in taken]
    if len(free) < len(kinds):
        msg = f"{len(kinds)} new objects but only {len(free)} free placeholders"
        raise ContractError(msg)
    elif len(free) >= len(kinds):
        rng = np.random.default_rng(zlib.crc32("\n".join(kinds).encode()))
        picks = rng.choice(len(free), size=len(kinds), replace=False).tolist()
        return {
            oid: f"{PLACEHOLDER_PREFIX} {free[j][0]} {free[j][1]} {NAME_TYPE_NOUNS[kind]}"
            for (oid, kind), j in zip(kinds.items(), picks, strict=True)
        }
    else:
        msg = "unreachable: the vocabulary holds enough placeholders or not"
        raise ValueError(msg)
