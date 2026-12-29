# Copyright (c) 2026 Michael Medek
"""The one recursive JSON type and its strict narrowing helpers: parsed data is narrowed at the boundary or crashes.

Every helper raises a ContractError that starts with the caller's ``where``, so the crash names the failing location.
"""

import json
import math
from collections import Counter
from typing import Final, TypeAlias, assert_never

import numpy as np

from skicore.errors import ContractError
from skicore.geo import F64
from skicore.kinds import RunClass

Json: TypeAlias = "bool | int | float | str | list[Json] | dict[str, Json] | None"
LINE_MIN_ROWS: Final = 2  # a line has at least its two ends
JSON_VALUE: Final = (bool, int, float, str, list, dict)  # every Json type but null, so `isinstance` partners `is None`


def _unique_keys(pairs: list[tuple[str, Json]]) -> dict[str, Json]:
    """One parsed object; a repeated key breaks the document instead of silently keeping its last value."""
    out = dict(pairs)
    if len(out) != len(pairs):
        repeated = sorted(k for k, n in Counter(k for k, _ in pairs).items() if n > 1)
        msg = f"JSON object repeats the keys {repeated}"
        raise ContractError(msg)
    elif len(out) == len(pairs):
        return out
    else:
        msg = "unreachable: the object repeats a key or not"
        raise ValueError(msg)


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
    if isinstance(value, dict):
        return value
    elif not isinstance(value, dict):
        msg = f"{where}: expected an object"
        raise ContractError(msg)
    else:
        assert_never(value)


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
    elif not missing and not extra:
        return d
    else:
        msg = "unreachable: the keys match or not"
        raise ValueError(msg)


def json_with_keys(*, value: Json, keys: frozenset[str], where: str) -> dict[str, Json]:
    """Narrow to an object that holds at least the given keys; a source may publish more.

    Args:
        value: The parsed value.
        keys: The keys the object must hold.
        where: The location named in the error.
    """
    d = json_obj(value=value, where=where)
    missing = keys - set(d)
    if missing:
        msg = f"{where}: missing {sorted(missing)}"
        raise ContractError(msg)
    elif not missing:
        return d
    else:
        msg = "unreachable: some key is missing or none is"
        raise ValueError(msg)


def json_arr(*, value: Json, where: str) -> list[Json]:
    """Narrow to an array.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if isinstance(value, list):
        return value
    elif not isinstance(value, list):
        msg = f"{where}: expected an array"
        raise ContractError(msg)
    else:
        assert_never(value)


def json_num(*, value: Json, where: str) -> float:
    """Narrow to a finite number; a boolean is not a number, and NaN or Infinity (which Python's parser reads) is none.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        msg = f"{where}: expected a finite number"
        raise ContractError(msg)
    elif isinstance(value, int | float):
        return float(value)
    else:
        assert_never(value)


def json_int(*, value: Json, where: str) -> int:
    """Narrow to an integer; a boolean is not an integer.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{where}: expected an integer"
        raise ContractError(msg)
    elif isinstance(value, int):
        return value
    else:
        assert_never(value)


def json_str(*, value: Json, where: str) -> str:
    """Narrow to a string.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if isinstance(value, str):
        return value
    elif not isinstance(value, str):
        msg = f"{where}: expected a string"
        raise ContractError(msg)
    else:
        assert_never(value)


def json_bool(*, value: Json, where: str) -> bool:
    """Narrow to a boolean.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if not isinstance(value, bool):
        msg = f"{where}: expected a boolean"
        raise ContractError(msg)
    elif isinstance(value, bool):
        return value
    else:
        assert_never(value)


def json_opt_bool(*, value: Json, where: str) -> bool | None:
    """Narrow to a boolean or null, a value left unset.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if value is None:
        return None
    elif isinstance(value, JSON_VALUE):
        return json_bool(value=value, where=where)
    else:
        assert_never(value)


def json_opt_str(*, value: Json, where: str) -> str | None:
    """Narrow to a string or null.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if value is None:
        return None
    elif isinstance(value, JSON_VALUE):
        return json_str(value=value, where=where)
    else:
        assert_never(value)


def json_opt_num(*, value: Json, where: str) -> float | None:
    """Narrow to a finite number or null, the value a source omitted.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if value is None:
        return None
    elif isinstance(value, JSON_VALUE):
        return json_num(value=value, where=where)
    else:
        assert_never(value)


def json_opt_int(*, value: Json, where: str) -> int | None:
    """Narrow to an integer or null, a whole count left unset.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    if value is None:
        return None
    elif isinstance(value, JSON_VALUE):
        return json_int(value=value, where=where)
    else:
        assert_never(value)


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


def json_line(*, value: Json, cols: int, where: str) -> F64:
    """Narrow to a line: at least two rows of exactly `cols` numbers, such as [lon, lat] positions.

    Args:
        value: The parsed value.
        cols: The numbers per row.
        where: The location named in the error.
    """
    rows = json_rows(value=value, where=where)
    shaped = len(rows) >= LINE_MIN_ROWS and all(len(p) == cols for p in rows)
    if not shaped:
        msg = f"{where}: expected at least two rows of {cols} numbers"
        raise ContractError(msg)
    elif shaped:
        return np.asarray(rows, dtype=np.float64)
    else:
        assert_never(shaped)


def json_opt_run_class(*, value: Json, where: str) -> RunClass | None:
    """Narrow to a run class name or null; any other value breaks the contract.

    Args:
        value: The parsed value.
        where: The location named in the error.
    """
    name = json_opt_str(value=value, where=where)
    if name is None:
        return None
    elif isinstance(name, str):
        if name not in {c.value for c in RunClass}:
            msg = f"{where}: expected a run class or null"
            raise ContractError(msg)
        elif name in {c.value for c in RunClass}:
            return RunClass(name)
        else:
            msg = f"unreachable: {name!r} is a run class or not"
            raise ValueError(msg)
    else:
        assert_never(name)
