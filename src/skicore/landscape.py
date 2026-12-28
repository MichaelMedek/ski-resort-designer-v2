# Copyright (c) 2026 Michael Medek
"""The dataset's landscape cells: the contract every cell file holds, which the data build writes and the planner reads.

A cell is one square of the quarter-degree grid with one bit mask per layer, one pixel per arc second centred inside it.
"""

import base64
import re
import zlib
from enum import StrEnum
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.constants import COORD_DECIMALS, UNASSIGNED_CELL_DEG
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_keys, json_str
from skicore.terrain import ARCSEC_PER_DEG


class MaskLayer(StrEnum):
    """A mask layer of the landscape cells: OpenStreetMap areas rasterised at one arc second, under its own key."""

    FOREST = "forest"
    WATER = "water"


ROW_KEYS: Final = frozenset({"cell", "bbox"})  # a cell's keys besides its mask layers
MASK_SIDE: Final = round(UNASSIGNED_CELL_DEG * ARCSEC_PER_DEG)  # pixels per cell side: one per arc second
MASK_BYTES: Final = MASK_SIDE * MASK_SIDE // 8  # the bit-packed mask
assert MASK_SIDE * MASK_SIDE % 8 == 0
Cell = tuple[int, int]  # (column, row) of the quarter-degree grid, floor(lon / size), floor(lat / size)
CELL_NAME: Final = re.compile(r"(?P<column>-?\d+)_(?P<row>-?\d+)")


def cell_key(*, cell: Cell) -> str:
    """The cell's name, as the unassigned grid names it: `<column>_<row>`."""
    return f"{cell[0]}_{cell[1]}"


def cell_box(*, cell: Cell) -> list[float]:
    """The cell's [w, s, e, n] at the dataset's coordinate precision."""
    i, j = cell
    c = UNASSIGNED_CELL_DEG
    return [round(v * c, COORD_DECIMALS) for v in (i, j, i + 1, j + 1)]


def parse_cell_key(*, key: str) -> Cell:
    """The cell a name `<column>_<row>` names; any other name breaks the contract."""
    named = CELL_NAME.fullmatch(key)
    if named is None:
        msg = f"{key!r} names no cell <column>_<row>"
        raise ContractError(msg)
    elif isinstance(named, re.Match):
        return int(named["column"]), int(named["row"])
    else:
        assert_never(named)


def need(*, ok: bool, where: str, rule: str) -> None:
    """Hold a rule of the contract, else a ContractError naming where it broke."""
    if not ok:
        msg = f"{where}: {rule}"
        raise ContractError(msg)
    elif ok:
        return
    else:
        assert_never(ok)


def decode_mask(*, text: str, where: str) -> NDArray[np.bool_]:
    """The contract's mask, rows north to south; anything but a deflated mask of one cell is a ContractError."""
    try:
        raw = zlib.decompress(base64.b64decode(text, validate=True))
    except (ValueError, zlib.error) as e:  # the boundary: a broken cell file
        msg = f"{where} is no base64 deflated mask"
        raise ContractError(msg) from e
    if len(raw) != MASK_BYTES:
        msg = f"{where} holds {len(raw)} bytes, not {MASK_BYTES}"
        raise ContractError(msg)
    elif len(raw) == MASK_BYTES:
        return np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).astype(np.bool_).reshape(MASK_SIDE, MASK_SIDE)
    else:
        msg = "unreachable: the mask has its length or not"
        raise ValueError(msg)


def validate_cell(*, doc: Json, cell: Cell, layers: tuple[MaskLayer, ...]) -> dict[MaskLayer, NDArray[np.bool_]]:
    """A landscape cell file of the given mask layers exactly as the contract defines it, else a ContractError.

    A mask layer beyond the given ones breaks the contract as any other key does.

    Returns:
        Each layer's mask, rows north to south, columns west to east, one pixel per arc second centred inside the box.
    """
    key = cell_key(cell=cell)
    d = json_keys(value=doc, keys=ROW_KEYS | {m.value for m in layers}, where=f"landscape {key}")
    need(ok=json_str(value=d["cell"], where=f"{key} cell") == key, where=key, rule="its own cell name")
    need(ok=d["bbox"] == cell_box(cell=cell), where=key, rule=f"the bbox {cell_box(cell=cell)}")
    return {m: decode_mask(text=json_str(value=d[m.value], where=f"{key} {m}"), where=f"{key} {m}") for m in layers}
