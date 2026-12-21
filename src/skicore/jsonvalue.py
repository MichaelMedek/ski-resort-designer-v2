# Copyright (c) 2026 Michael Medek
"""The one recursive JSON type and its strict narrowing helpers: parsed data is narrowed at the boundary or crashes.

Every helper raises a ContractError that starts with the caller's ``where``, so the crash names the failing location.
"""

import json
import math
from collections import Counter
from typing import TypeAlias

from skicore.errors import ContractError

Json: TypeAlias = "bool | int | float | str | list[Json] | dict[str, Json] | None"


def _unique_keys(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
    """One parsed object; a repeated key breaks the document instead of silently keeping its last value."""
    out = dict(pairs)
    if len(out) != len(pairs):
        repeated = sorted(k for k, n in Counter(k for k, _ in pairs).items() if n > 1)
        msg = f"JSON object repeats the keys {repeated}"
        raise ContractError(msg)
    return out


def load_json(*, text: str) -> Json:
    """Parse JSON text; the parser only ever builds values of the Json shape.

    Args:
        text: The JSON document.
    """
    try:
        value: Json = json.loads(text, object_pairs_hook=_unique_keys)
    except RecursionError as e:  # the parser's own nesting limit: the document is broken, not the code
        msg = f"JSON document of {len(text)} characters nests deeper than the parser allows"
        raise ContractError(msg) from e
    return value


def json_obj(*, value: Json, where: str) -> dict[str, Json]:
    """Narrow to an object.

    Args:
        value: The parsed value.
        where: The location named in the error, for example ``rules.json meta``.
    """
    if not isinstance(value, dict):
        msg = f"{where}: expected an object"
        raise ContractError(msg)
    return value


def json_keys(*, value: Json, keys: frozenset[str], where: str) -> dict[str, Json]:
    """Narrow to an object with exactly the given keys.

    Args:
        value: The parsed value.
        keys: The keys the object holds, no more and no fewer.
        where: The location named in the error.
    """
    d = json_obj(value=value, where=where)
    missing, extra = keys - set(d), set(d) - keys
    if missing or extra:
        msg = f"{where}: missing {sorted(missing)}, unexpected {sorted(extra)}"
        raise ContractError(msg)
    return d


def json_arr(*, value: Json, where: str) -> list[Json]:
    """Narrow to an array.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if not isinstance(value, list):
        msg = f"{where}: expected an array"
        raise ContractError(msg)
    return value


def json_num(*, value: Json, where: str) -> float:
    """Narrow to a finite number; a boolean is not a number, and NaN or Infinity (which Python's parser reads) is none.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        msg = f"{where}: expected a finite number"
        raise ContractError(msg)
    return float(value)


def json_int(*, value: Json, where: str) -> int:
    """Narrow to an integer; a boolean is not an integer.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{where}: expected an integer"
        raise ContractError(msg)
    return value


def json_str(*, value: Json, where: str) -> str:
    """Narrow to a string.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if not isinstance(value, str):
        msg = f"{where}: expected a string"
        raise ContractError(msg)
    return value


def json_opt_str(*, value: Json, where: str) -> str | None:
    """Narrow to a string or null.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if value is None:
        return None
    return json_str(value=value, where=where)


def json_strs(*, value: Json, where: str) -> list[str]:
    """Narrow to an array of strings, such as ids.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    return [json_str(value=x, where=where) for x in json_arr(value=value, where=where)]


def json_nums(*, value: Json, where: str) -> list[float]:
    """Narrow to an array of finite numbers, such as one point.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    return [json_num(value=x, where=where) for x in json_arr(value=value, where=where)]


def json_rows(*, value: Json, where: str) -> list[list[float]]:
    """Narrow to an array of number arrays, such as a line of points; each caller checks the row count and width.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    return [json_nums(value=p, where=where) for p in json_arr(value=value, where=where)]
