# Copyright (c) 2026 Michael Medek
"""The dataset's landscape cells: OpenStreetMap masks of forest and standing water per quarter-degree cell.

Read from the same Geofabrik extracts as the place layer, in one pass per extract; every cell an indexed area's terrain
window touches gets a file, and every written file is read back through the contract check before the build goes on.
Each mask layer is one entry of a closed table: the areas it rasterises, and whether the published dataset holds it.
"""

import base64
import concurrent.futures
import json
import math
import operator
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Final, assert_never

import numpy as np
import osmium
from build_places import inside_rings
from numpy.typing import NDArray

from skicore.constants import COORD_DECIMALS, UNASSIGNED_CELL_DEG, WINDOW_MARGIN_DEG
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.jsonvalue import Json, json_arr, json_keys, json_str, load_json
from skicore.terrain import ARCSEC_PER_DEG, Bounds, DemWindow, coverage, elevation
from skicore.terrain_file import cache_path, read_window


class MaskLayer(StrEnum):
    """A mask layer of the landscape cells: OpenStreetMap areas rasterised at one arc second, under its own key."""

    FOREST = "forest"
    WATER = "water"


# A tag rule holds for an area when each of its keys carries one of the rule's values, None standing for the key absent.
TagRule = Mapping[str, frozenset[str | None]]
# The areas each mask layer rasterises: those one of its rules holds for. Water is standing water, a lake, reservoir or
# pond, and water of unpublished kind, which OpenStreetMap documents as such; rivers, canals and basins are not.
MASK_TAGS: Final[Mapping[MaskLayer, tuple[TagRule, ...]]] = MappingProxyType(
    {
        MaskLayer.FOREST: ({"landuse": frozenset({"forest"})}, {"natural": frozenset({"wood"})}),
        MaskLayer.WATER: ({"natural": frozenset({"water"}), "water": frozenset({None, "lake", "reservoir", "pond"})},),
    }
)
assert set(MASK_TAGS) == set(MaskLayer)
# The mask layers the published dataset holds, in their key order: adding a layer to the dataset is one entry here, with
# the same entry in the app's table and the dataset contract.
PUBLISHED_MASKS: Final = (MaskLayer.FOREST, MaskLayer.WATER)
# The keys osmium assembles areas from: each key a mask rule needs present.
AREA_KEYS: Final = tuple(
    sorted({k for rules in MASK_TAGS.values() for rule in rules for k, allowed in rule.items() if None not in allowed})
)
ROW_KEYS: Final = frozenset({"cell", "bbox"})  # a cell's keys besides its mask layers
MASK_SIDE: Final = round(UNASSIGNED_CELL_DEG * ARCSEC_PER_DEG)  # pixels per cell side: one per arc second
MASK_BYTES: Final = MASK_SIDE * MASK_SIDE // 8  # the bit-packed mask
assert MASK_SIDE * MASK_SIDE % 8 == 0
COVER_STEP_ARCSEC: Final = 30  # CHOICE protocol: the probe spacing of the check that a cell lies inside the extracts
EXTRACT_WORKERS: Final = 4  # CHOICE architecture: extracts read at once (each holds its node locations in memory)
Cell = tuple[int, int]  # (column, row) of the quarter-degree grid, floor(lon / size), floor(lat / size)


def cell_key(*, cell: Cell) -> str:
    """The cell's name, as the unassigned grid names it: `<column>_<row>`."""
    return f"{cell[0]}_{cell[1]}"


def cell_box(*, cell: Cell) -> list[float]:
    """The cell's [w, s, e, n] at the dataset's coordinate precision."""
    i, j = cell
    c = UNASSIGNED_CELL_DEG
    return [round(v * c, COORD_DECIMALS) for v in (i, j, i + 1, j + 1)]


def window_cells(*, boxes: Iterable[list[float]]) -> frozenset[Cell]:
    """Every cell a terrain window touches: each area's bounding box plus the resort window margin."""
    m, c = WINDOW_MARGIN_DEG, UNASSIGNED_CELL_DEG
    return frozenset(
        (i, j)
        for w, s, e, n in boxes
        for i in range(math.floor((w - m) / c), math.floor((e + m) / c) + 1)
        for j in range(math.floor((s - m) / c), math.floor((n + m) / c) + 1)
    )


def coverage_cells() -> frozenset[Cell]:
    """Every cell the terrain's coverage reaches, the cells a terrain the app can load may touch."""
    c = coverage()
    lo, hi = cell_of(lon=c.west, lat=c.south), cell_of(lon=c.east, lat=c.north)
    return frozenset((i, j) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1))


def _band(*, row: int) -> DemWindow:
    """The EuroDEM over one row of cells across the whole coverage, read once for all its cells."""
    c = coverage()
    s, n = row * UNASSIGNED_CELL_DEG, (row + 1) * UNASSIGNED_CELL_DEG
    return read_window(
        path=cache_path(), bounds=Bounds(west=c.west, south=max(c.south, s), east=c.east, north=min(c.north, n))
    )


def uncovered(*, cells: frozenset[Cell], rings: list[F64]) -> list[str]:
    """The cells holding land outside every extract's polygon, whose landscape the extracts would miss.

    Probes sit at the centre of every COVER_STEP_ARCSEC square; a probe outside every polygon is land where the EuroDEM
    holds an elevation above sea level there, and open sea or no terrain otherwise, where an empty cell is the truth.
    """
    g = ((np.arange(0, MASK_SIDE, COVER_STEP_ARCSEC) + COVER_STEP_ARCSEC / 2) / ARCSEC_PER_DEG).astype(np.float64)
    out = []
    bands: dict[int, DemWindow] = {}
    for cell in sorted(cells, key=operator.itemgetter(1, 0)):
        w, s, _, _ = cell_box(cell=cell)
        xs, ys = np.meshgrid(w + g, s + g)
        lon, lat = xs.ravel(), ys.ravel()
        beyond = inside_rings(lon=lon, lat=lat, rings=rings) == 0
        fresh = cell[1] not in bands
        if fresh:
            bands.clear()  # one band at a time: the cells come row by row
            bands[cell[1]] = _band(row=cell[1])
        elif not fresh:
            pass  # the band of this row is read already
        else:
            assert_never(fresh)
        z = elevation(window=bands[cell[1]], lon=lon[beyond], lat=lat[beyond])
        land = bool(np.any(np.isfinite(z) & (z > 0)))
        if land:
            out.append(cell_key(cell=cell))
        elif not land:
            pass  # inside the extracts, or open sea and no terrain beyond them
        else:
            assert_never(land)
    return sorted(out)


# --- the OpenStreetMap pass ----------------------------------------------------------------------------------------


@dataclass(eq=False)
class Landscape:
    """What the pass collects for the wanted cells: mask pixels, rows south to north, and the areas filling them."""

    wanted: frozenset[Cell]
    layers: tuple[MaskLayer, ...]
    masks: dict[MaskLayer, dict[Cell, NDArray[np.bool_]]]
    areas: dict[MaskLayer, defaultdict[Cell, set[int]]]  # each layer's area ids per cell
    stats: Counter[str] = field(default_factory=Counter)


def new_landscape(*, wanted: frozenset[Cell], layers: tuple[MaskLayer, ...]) -> Landscape:
    """An empty collection of the mask layers for the wanted cells."""
    return Landscape(
        wanted=wanted,
        layers=layers,
        masks={m: {c: np.zeros((MASK_SIDE, MASK_SIDE), dtype=np.bool_) for c in wanted} for m in layers},
        areas={m: defaultdict(set) for m in layers},
    )


def _ring(*, nodes: Iterable[osmium.osm.NodeRef]) -> F64:
    """A ring's vertices as (lon, lat) rows."""
    return np.asarray([(n.lon, n.lat) for n in nodes], dtype=np.float64)


def cell_of(*, lon: float, lat: float) -> Cell:
    """The cell holding a position."""
    return math.floor(lon / UNASSIGNED_CELL_DEG), math.floor(lat / UNASSIGNED_CELL_DEG)


def _crossings(*, rings: list[F64]) -> tuple[NDArray[np.int64], F64]:
    """Where the rings' edges cross each pixel-centre row, in global arc seconds: (row, x) per crossing.

    A row's centre counts when it lies in an edge's half-open height range, so a closed ring crosses each row an even
    number of times and the even-odd rule holds for outer and inner rings together.
    """
    a = np.vstack([r[:-1] for r in rings]) * ARCSEC_PER_DEG
    b = np.vstack([r[1:] for r in rings]) * ARCSEC_PER_DEG
    lo, hi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    m0 = np.ceil(lo - 0.5).astype(np.int64)
    cnt = np.ceil(hi - 0.5).astype(np.int64) - m0
    edge = np.repeat(np.arange(len(a)), cnt)
    row = np.repeat(m0, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    p, q = a[edge], b[edge]
    x = p[:, 0] + (row + 0.5 - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1])
    return row, x


def fill_mask(*, rings: list[F64], masks: dict[Cell, NDArray[np.bool_]]) -> list[Cell]:
    """Rasterise one polygon (outer and inner rings, closed) into the masks of the wanted cells it covers, even-odd.

    A pixel is inside when its centre lies inside; a crossing toggles every pixel from the first centre right of it.

    Args:
        rings: The polygon's rings, each closed.
        masks: One layer's mask of each wanted cell, rows south to north, which this fills.

    Returns:
        The wanted cells the polygon fills a pixel of.
    """
    row, x = _crossings(rings=rings)
    every = np.vstack(rings)
    lo_cell = cell_of(lon=float(every[:, 0].min()), lat=float(every[:, 1].min()))
    hi_cell = cell_of(lon=float(every[:, 0].max()), lat=float(every[:, 1].max()))
    k = np.ceil(x - 0.5).astype(np.int64)
    filled = []
    for cell in (
        (i, j) for i in range(lo_cell[0], hi_cell[0] + 1) for j in range(lo_cell[1], hi_cell[1] + 1) if (i, j) in masks
    ):
        hit = _fill_cell(row=row, k=k, cell=cell, mask=masks[cell])
        if hit:
            filled.append(cell)
        elif not hit:
            pass  # the polygon's box reaches the cell, its area does not
        else:
            assert_never(hit)
    return filled


def _fill_cell(*, row: NDArray[np.int64], k: NDArray[np.int64], cell: Cell, mask: NDArray[np.bool_]) -> bool:
    """OR one polygon's crossings into one cell's mask, over the polygon's own box only; whether a pixel filled."""
    c0, r0 = cell[0] * MASK_SIDE, cell[1] * MASK_SIDE
    sel = (row >= r0) & (row < r0 + MASK_SIDE)
    rows, ks = row[sel] - r0, np.clip(k[sel], c0, c0 + MASK_SIDE) - c0
    ra, rb = int(rows.min(initial=MASK_SIDE)), int(rows.max(initial=-1)) + 1
    ka, kb = int(ks.min(initial=MASK_SIDE)), int(ks.max(initial=0))
    empty = rb <= ra or kb <= ka
    if empty:
        return False
    elif not empty:
        acc = np.zeros((rb - ra, kb - ka + 1), dtype=np.int32)
        np.add.at(acc, (rows - ra, ks - ka), 1)
        inside = (np.cumsum(acc, axis=1) & 1)[:, :-1].astype(np.bool_)
        mask[ra:rb, ka:kb] |= inside
        return bool(inside.any())
    else:
        assert_never(empty)


def _mask_area(*, area: osmium.osm.Area, land: Landscape, layer: MaskLayer) -> None:
    """Rasterise one area into a mask layer; overlapping extracts set the same pixels again, and its id counts once."""
    rings = [r for outer in area.outer_rings() for r in (outer, *area.inner_rings(outer))]
    for cell in fill_mask(rings=[_ring(nodes=r) for r in rings], masks=land.masks[layer]):
        land.areas[layer][cell].add(area.id)


def _tag(*, tags: osmium.osm.TagList, key: str) -> str | None:
    """A tag's value, None where the key is absent."""
    if key in tags:
        value: str = tags[key]
        return value
    elif key not in tags:
        return None
    else:
        msg = "unreachable: a key is tagged or not"
        raise ValueError(msg)


def in_layer(*, tags: osmium.osm.TagList, layer: MaskLayer) -> bool:
    """Whether an area belongs to a mask layer: one of the layer's tag rules holds for it."""
    return any(all(_tag(tags=tags, key=k) in allowed for k, allowed in rule.items()) for rule in MASK_TAGS[layer])


def _area(*, area: osmium.osm.Area, land: Landscape) -> None:
    """An area of some mask layers or of none; an area without an outer ring has no surface."""
    ringed = area.num_rings()[0] > 0
    land.stats["areas without an outer ring, no surface"] += int(not ringed)
    for layer in (m for m in land.layers if ringed and in_layer(tags=area.tags, layer=m)):
        _mask_area(area=area, land=land, layer=layer)


def read_extract(*, path: Path, land: Landscape) -> None:
    """One pass over an extract: its mask areas.

    The C++ filters assemble areas only from features of the area keys, and pass Python only those.
    """
    fp = (
        osmium.FileProcessor(str(path))
        .with_locations()
        .with_areas(osmium.filter.KeyFilter(*AREA_KEYS))
        .with_filter(osmium.filter.KeyFilter(*AREA_KEYS))
    )
    # An area's ways and relations are read as the area itself, and a tagged node has no surface.
    for area in (obj for obj in fp if isinstance(obj, osmium.osm.Area)):
        _area(area=area, land=land)


# --- the cell files ------------------------------------------------------------------------------------------------


def encode_mask(*, mask: NDArray[np.bool_]) -> str:
    """A mask with rows south to north as the contract writes it.

    Rows north to south, bits packed most significant first, zlib-deflated, base64.
    """
    return base64.b64encode(zlib.compress(np.packbits(mask[::-1].ravel()).tobytes(), level=9)).decode("ascii")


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


def _row(*, value: Json, size: int, where: str) -> list[Json]:
    row = json_arr(value=value, where=where)
    if len(row) != size:
        msg = f"{where}: a row holds {size} fields, got {len(row)}"
        raise ContractError(msg)
    elif len(row) == size:
        return row
    else:
        msg = "unreachable: the row has its length or not"
        raise ValueError(msg)


def _need(*, ok: bool, where: str, rule: str) -> None:
    if not ok:
        msg = f"{where}: {rule}"
        raise ContractError(msg)
    elif ok:
        return
    else:
        assert_never(ok)


def validate_cell(*, doc: Json, cell: Cell, layers: tuple[MaskLayer, ...]) -> dict[MaskLayer, NDArray[np.bool_]]:
    """A landscape cell file of the given mask layers exactly as the contract defines it, else a ContractError.

    A mask layer beyond the given ones breaks the contract as any other key does.

    Returns:
        Each layer's mask, rows north to south, columns west to east, one pixel per arc second centred inside the box.
    """
    key = cell_key(cell=cell)
    d = json_keys(value=doc, keys=ROW_KEYS | {m.value for m in layers}, where=f"landscape {key}")
    _need(ok=json_str(value=d["cell"], where=f"{key} cell") == key, where=key, rule="its own cell name")
    _need(ok=d["bbox"] == cell_box(cell=cell), where=key, rule=f"the bbox {cell_box(cell=cell)}")
    return {m: decode_mask(text=json_str(value=d[m.value], where=f"{key} {m}"), where=f"{key} {m}") for m in layers}


def parse_cell_key(*, key: str) -> Cell:
    """The cell a name `<column>_<row>` names."""
    i, j = key.split("_")
    return int(i), int(j)


def validate_index(*, doc: Json) -> list[Cell]:
    """landscape.json: one [cell, [w, s, e, n]] row per cell, each box its cell's own."""
    cells = []
    for k, r in enumerate(json_arr(value=doc, where="landscape.json")):
        row = _row(value=r, size=2, where=f"landscape.json[{k}]")
        cell = parse_cell_key(key=json_str(value=row[0], where=f"landscape.json[{k}] cell"))
        _need(ok=row[1] == cell_box(cell=cell), where=f"landscape.json[{k}]", rule="the cell's own box")
        cells.append(cell)
    _need(ok=len(set(cells)) == len(cells), where="landscape.json", rule="each cell once")
    return cells


@dataclass(frozen=True)
class CellReport:
    """One written cell: its file size, and each mask layer's areas and pixels."""

    cell: Cell
    size: int
    areas: dict[MaskLayer, int]
    pixels: dict[MaskLayer, int]


def write_cell(*, land: Landscape, cell: Cell, out: Path) -> CellReport:
    """Write one cell file and read it back through the contract check; a broken file fails the build."""
    doc: dict[str, Json] = {
        "cell": cell_key(cell=cell),
        "bbox": list[Json](cell_box(cell=cell)),
        **{m.value: encode_mask(mask=land.masks[m][cell]) for m in land.layers},
    }
    path = out / "landscape" / f"{cell_key(cell=cell)}.json"
    path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    masks = validate_cell(doc=load_json(text=path.read_text(encoding="utf-8")), cell=cell, layers=land.layers)
    return CellReport(
        cell=cell,
        size=path.stat().st_size,
        areas={m: len(land.areas[m][cell]) for m in land.layers},
        pixels={m: int(masks[m].sum()) for m in land.layers},
    )


def read_one(*, path: Path, wanted: frozenset[Cell], layers: tuple[MaskLayer, ...]) -> Landscape:
    """The landscape of the mask layers one extract holds for the wanted cells it reaches."""
    land = new_landscape(wanted=wanted, layers=layers)
    read_extract(path=path, land=land)
    return land


def _read_job(job: tuple[Path, frozenset[Cell], tuple[MaskLayer, ...]]) -> Landscape:
    """One extract in a worker process; a pool calls with one positional value."""
    return read_one(path=job[0], wanted=job[1], layers=job[2])


def merge(*, into: Landscape, part: Landscape) -> None:
    """Add one extract's landscape to the whole: mask pixels OR-ed, mask area ids united."""
    for layer in into.layers:
        for cell, mask in part.masks[layer].items():
            into.masks[layer][cell] |= mask
        for cell, ids in part.areas[layer].items():
            into.areas[layer][cell] |= ids
    into.stats.update(part.stats)


def collect(
    *, jobs: list[tuple[Path, frozenset[Cell]]], wanted: frozenset[Cell], done: Callable[[str], None]
) -> Landscape:
    """Every extract read for the wanted cells it reaches, EXTRACT_WORKERS at once, merged in completion order.

    The pass collects the mask layers the published dataset holds.

    Args:
        jobs: Each extract with the wanted cells its polygon's box reaches.
        wanted: Every wanted cell.
        done: Told each extract's file name once it is merged.
    """
    land = new_landscape(wanted=wanted, layers=PUBLISHED_MASKS)
    with concurrent.futures.ProcessPoolExecutor(max_workers=EXTRACT_WORKERS) as pool:
        futures = {pool.submit(_read_job, (path, cells, PUBLISHED_MASKS)): path.name for path, cells in jobs}
        for f in concurrent.futures.as_completed(futures):
            merge(into=land, part=f.result())
            done(futures[f])
    return land


def extract_cells(*, rings: list[F64], wanted: frozenset[Cell]) -> frozenset[Cell]:
    """The wanted cells an extract's polygon box reaches, the only ones its pass collects."""
    every = np.vstack(rings)
    lo = cell_of(lon=float(every[:, 0].min()), lat=float(every[:, 1].min()))
    hi = cell_of(lon=float(every[:, 0].max()), lat=float(every[:, 1].max()))
    return frozenset(c for c in wanted if lo[0] <= c[0] <= hi[0] and lo[1] <= c[1] <= hi[1])


def write_landscape(*, land: Landscape, out: Path) -> list[CellReport]:
    """Write every wanted cell and landscape.json into the dataset folder, each file checked as it is written."""
    (out / "landscape").mkdir(parents=True, exist_ok=True)
    reports = [write_cell(land=land, cell=c, out=out) for c in sorted(land.wanted)]
    index: list[Json] = [[cell_key(cell=c), list[Json](cell_box(cell=c))] for c in sorted(land.wanted)]
    (out / "landscape.json").write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    validate_index(doc=load_json(text=(out / "landscape.json").read_text(encoding="utf-8")))
    return reports


def _shares(*, reports: list[CellReport], country: Mapping[Cell, str], layer: MaskLayer) -> str:
    """One mask layer's share of the cells per country, as a report line."""
    share: defaultdict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in reports:
        share[country[r.cell]][0] += r.pixels[layer]
        share[country[r.cell]][1] += MASK_SIDE * MASK_SIDE
    return f"landscape {layer} share per country: " + ", ".join(
        f"{cc} {100 * px / total:.1f} %" for cc, (px, total) in sorted(share.items())
    )


def report_lines(*, reports: list[CellReport], country: Mapping[Cell, str], stats: Counter[str]) -> list[str]:
    """The build report: bytes per cell, mask area counts, and each mask's share per country."""
    sizes = np.asarray([r.size for r in reports], dtype=np.float64)
    layers = sorted({m for r in reports for m in r.pixels})  # every cell of a build holds the same layers
    areas = ", ".join(f"{sum(r.areas[m] for r in reports)} {m} areas" for m in layers)
    big = sorted(reports, key=lambda r: -r.size)[:5]
    return [
        (
            f"landscape: {len(reports)} cells, {sizes.sum() / 1e6:.1f} MB; per cell min {sizes.min() / 1e3:.0f} KB, "
            f"median {np.median(sizes) / 1e3:.0f} KB, p95 {np.percentile(sizes, 95) / 1e3:.0f} KB, max "
            f"{sizes.max() / 1e3:.0f} KB"
        ),
        f"landscape largest cells: {[(cell_key(cell=r.cell), f'{r.size / 1e6:.1f} MB') for r in big]}",
        f"landscape: {areas} over cells",
        *(_shares(reports=reports, country=country, layer=m) for m in layers),
        f"landscape exclusions: {dict(stats)}",
    ]
