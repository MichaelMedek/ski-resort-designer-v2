# Copyright (c) 2026 Michael Medek
"""The landscape cells: extraction from OpenStreetMap, the contract every cell holds, the crash on a broken one.

The mask layers are one closed table, and the published dataset holds each of them: forest, and water as standing
water, extracted and checked the same way.
"""

import json
from pathlib import Path

import numpy as np
import osmium
import pytest
from build_landscape import (
    AREA_KEYS,
    MASK_TAGS,
    PUBLISHED_MASKS,
    Landscape,
    collect,
    coverage_cells,
    encode_mask,
    read_one,
    uncovered,
    validate_index,
    write_landscape,
)
from conftest import HF_DATA, ROOT
from numpy.typing import NDArray

from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_obj, load_json
from skicore.landscape import MASK_SIDE, Cell, MaskLayer, cell_box, cell_key, validate_cell

WEST: Cell = (40, 188)  # 10.00-10.25 E, 47.00-47.25 N
EAST: Cell = (41, 188)
FOREST_ONLY = (MaskLayer.FOREST,)
WEB_FIXTURES = ROOT / "tests" / "web" / "fixtures" / "hf"


class _Pbf:
    """A tiny extract written with pyosmium: nodes get ids in order, a closed way repeats its first node."""

    def __init__(self) -> None:
        self.nodes: list[tuple[float, float]] = []
        self.ways: list[tuple[list[int], dict[str, str]]] = []
        self.relations: list[tuple[list[tuple[str, int, str]], dict[str, str]]] = []

    def way(self, *, points: list[tuple[float, float]], tags: dict[str, str]) -> int:
        closed = points[0] == points[-1]
        ids = [len(self.nodes) + k + 1 for k in range(len(points) - int(closed))]
        self.nodes.extend(points[: len(ids)])
        self.ways.append(([*ids, *ids[: int(closed)]], tags))
        return len(self.ways)

    def save(self, *, path: Path) -> None:
        with osmium.SimpleWriter(str(path)) as w:
            for k, (lon, lat) in enumerate(self.nodes):
                w.add_node(osmium.osm.mutable.Node(id=k + 1, location=(lon, lat), version=1))
            for k, (refs, tags) in enumerate(self.ways):
                w.add_way(osmium.osm.mutable.Way(id=k + 1, nodes=refs, tags=tags, version=1))
            for k, (members, tags) in enumerate(self.relations):
                w.add_relation(osmium.osm.mutable.Relation(id=k + 1, members=members, tags=tags, version=1))


def _square(*, w: float, s: float, e: float, n: float) -> list[tuple[float, float]]:
    return [(w, s), (e, s), (e, n), (w, n), (w, s)]


@pytest.fixture(scope="module")
def extracted(tmp_path_factory: pytest.TempPathFactory) -> tuple[Landscape, dict[Cell, Json]]:
    """A synthetic extract run through the extraction: forests around two neighbouring cells, and a house and roads.

    Buildings and roads are no part of the landscape, so the house and the roads leave no trace in the cells.
    """
    pbf = _Pbf()
    outer = pbf.way(points=_square(w=10.01, s=47.01, e=10.02, n=47.02), tags={})
    hole = pbf.way(points=_square(w=10.0125, s=47.0125, e=10.015, n=47.015), tags={})
    pbf.relations.append(([("w", outer, "outer"), ("w", hole, "inner")], {"type": "multipolygon", "landuse": "forest"}))
    pbf.way(points=_square(w=10.245, s=47.1, e=10.255, n=47.105), tags={"natural": "wood"})
    pbf.way(points=_square(w=10.1, s=47.1, e=10.1002, n=47.1002), tags={"building": "house"})
    pbf.way(points=[(10.24, 47.2), (10.26, 47.2)], tags={"highway": "residential"})
    root = tmp_path_factory.mktemp("landscape")
    pbf.save(path=root / "tiny.osm.pbf")
    both = frozenset({WEST, EAST})
    land = collect(jobs=[(root / "tiny.osm.pbf", both)] * 2, wanted=both, done=lambda _: None)
    write_landscape(land=land, out=root)
    docs = {c: load_json(text=(root / "landscape" / f"{cell_key(cell=c)}.json").read_text()) for c in (WEST, EAST)}
    return land, docs


def test_a_forest_multipolygon_fills_every_pixel_centre_inside_it_and_none_of_its_hole(
    extracted: tuple[Landscape, dict[Cell, Json]],
) -> None:
    _, docs = extracted
    west = validate_cell(doc=docs[WEST], cell=WEST, layers=PUBLISHED_MASKS)[MaskLayer.FOREST]
    east = validate_cell(doc=docs[EAST], cell=EAST, layers=PUBLISHED_MASKS)[MaskLayer.FOREST]
    # 36 x 36 arc seconds less the 9 x 9 hole, plus the wood's 18 x 18 west of the cell edge; the rest east of it.
    assert int(west.sum()) == 36 * 36 - 9 * 9 + 18 * 18
    assert int(east.sum()) == 18 * 18
    row = MASK_SIDE - 1 - round((47.015 - 47.0) * 3600)  # rows run north to south: the hole's top row
    assert not west[row + 1, round(0.0125 * 3600)]
    assert west[row + 1, round(0.0105 * 3600)]


def test_a_cell_holds_its_masks_only_and_no_building_or_road(extracted: tuple[Landscape, dict[Cell, Json]]) -> None:
    _, docs = extracted
    for doc in docs.values():
        assert list(json_obj(value=doc, where="cell")) == ["cell", "bbox", "forest", "water"]


def test_every_cell_of_the_terrain_coverage_and_no_other_is_written_and_holds_the_contract() -> None:
    listed = validate_index(doc=load_json(text=(HF_DATA / "landscape.json").read_text(encoding="utf-8")))
    assert set(listed) == coverage_cells()
    folder = HF_DATA / "landscape"
    shares = [
        float(
            validate_cell(
                doc=load_json(text=(folder / f"{cell_key(cell=c)}.json").read_text()), cell=c, layers=PUBLISHED_MASKS
            )[MaskLayer.FOREST].mean()
        )
        for c in listed
    ]
    assert max(shares) > 0, "OpenStreetMap maps forest around the Alpine resorts"


def _valid() -> dict[str, Json]:
    return {
        "cell": cell_key(cell=WEST),
        "bbox": list[Json](cell_box(cell=WEST)),
        "forest": encode_mask(mask=np.zeros((MASK_SIDE, MASK_SIDE), dtype=np.bool_)),
        "water": encode_mask(mask=np.zeros((MASK_SIDE, MASK_SIDE), dtype=np.bool_)),
    }


# Each broken cell: the key it breaks and the broken value.
BROKEN: dict[str, tuple[str, Json]] = {
    "a mask one row short": ("forest", encode_mask(mask=np.zeros((MASK_SIDE - 8, MASK_SIDE), dtype=np.bool_))),
    "a mask that is no base64": ("forest", "not base64!"),
    "another cell's box": ("bbox", list[Json](cell_box(cell=EAST))),
    "an extra key": ("lakes", []),
    "a buildings key": ("buildings", []),
    "a roads key": ("roads", []),
}


def test_a_valid_cell_holds_the_contract() -> None:
    assert not validate_cell(doc=load_json(text=json.dumps(_valid())), cell=WEST, layers=PUBLISHED_MASKS)[
        MaskLayer.FOREST
    ].any()


@pytest.mark.parametrize("why", sorted(BROKEN))
def test_a_broken_cell_is_a_contract_error(why: str) -> None:
    key, value = BROKEN[why]
    doc = _valid()
    doc[key] = value
    with pytest.raises(ContractError):
        validate_cell(doc=load_json(text=json.dumps(doc)), cell=WEST, layers=PUBLISHED_MASKS)


def test_a_cell_with_land_beyond_the_extracts_stops_the_build_and_open_sea_does_not() -> None:
    ring = np.asarray(_square(w=10.0, s=47.0, e=10.25, n=47.25), dtype=np.float64)
    assert uncovered(cells=frozenset({WEST, EAST}), rings=[ring]) == [cell_key(cell=EAST)]
    adriatic: Cell = (54, 175)  # 13.50-13.75 E, 43.75-44.00 N, open sea off the Marche coast
    assert uncovered(cells=frozenset({adriatic}), rings=[ring]) == []


def test_the_mask_layers_are_one_closed_table_and_the_published_dataset_holds_forest_and_water() -> None:
    assert set(MASK_TAGS) == set(MaskLayer)
    assert PUBLISHED_MASKS == (MaskLayer.FOREST, MaskLayer.WATER), "the app reads exactly the published keys"
    assert AREA_KEYS == ("landuse", "natural"), "osmium assembles areas only of keys a rule needs"


@pytest.fixture(scope="module")
def watered(tmp_path_factory: pytest.TempPathFactory) -> dict[MaskLayer, NDArray[np.bool_]]:
    """A synthetic extract of lakes, a pond, a river and a wood, read with water as a further mask layer."""
    pbf = _Pbf()
    lake = pbf.way(points=_square(w=10.01, s=47.01, e=10.02, n=47.02), tags={})
    island = pbf.way(points=_square(w=10.0125, s=47.0125, e=10.015, n=47.015), tags={})
    pbf.relations.append(
        ([("w", lake, "outer"), ("w", island, "inner")], {"type": "multipolygon", "natural": "water", "water": "lake"})
    )
    pbf.way(points=_square(w=10.05, s=47.05, e=10.055, n=47.055), tags={"natural": "water"})
    pbf.way(points=_square(w=10.06, s=47.05, e=10.065, n=47.055), tags={"natural": "water", "water": "reservoir"})
    pbf.way(points=_square(w=10.07, s=47.05, e=10.08, n=47.055), tags={"natural": "water", "water": "river"})
    pbf.way(points=_square(w=10.09, s=47.05, e=10.095, n=47.055), tags={"water": "pond"})
    pbf.way(points=_square(w=10.1, s=47.1, e=10.105, n=47.105), tags={"natural": "wood"})
    root = tmp_path_factory.mktemp("water")
    pbf.save(path=root / "water.osm.pbf")
    land = read_one(path=root / "water.osm.pbf", wanted=frozenset({WEST}), layers=PUBLISHED_MASKS)
    write_landscape(land=land, out=root)
    doc = load_json(text=(root / "landscape" / f"{cell_key(cell=WEST)}.json").read_text())
    assert list(json_obj(value=doc, where="cell")) == ["cell", "bbox", "forest", "water"]
    with pytest.raises(ContractError):
        validate_cell(doc=doc, cell=WEST, layers=FOREST_ONLY)  # a reader of forest alone refuses the water key
    return validate_cell(doc=doc, cell=WEST, layers=PUBLISHED_MASKS)


def test_water_masks_standing_water_with_its_islands_open_and_no_river(
    watered: dict[MaskLayer, NDArray[np.bool_]],
) -> None:
    # The lake less its island, then the untagged water and the reservoir, 18 x 18 each; no river, no bare water=pond.
    assert int(watered[MaskLayer.WATER].sum()) == 36 * 36 - 9 * 9 + 2 * 18 * 18
    assert int(watered[MaskLayer.FOREST].sum()) == 18 * 18, "a layer's areas fill its own mask only"
    row = MASK_SIDE - 1 - round((47.0525 - 47.0) * 3600)
    assert not watered[MaskLayer.WATER][row, round(0.075 * 3600)], "a river is no standing water"
    assert watered[MaskLayer.WATER][row, round(0.0525 * 3600)]


@pytest.mark.parametrize("why", ["a water mask one row short", "a water mask that is no base64", "no water mask"])
def test_a_broken_water_mask_is_a_contract_error(why: str) -> None:
    doc = _valid()
    if why == "a water mask one row short":
        doc["water"] = encode_mask(mask=np.zeros((MASK_SIDE - 8, MASK_SIDE), dtype=np.bool_))
    elif why == "a water mask that is no base64":
        doc["water"] = "not base64!"
    elif why == "no water mask":
        del doc["water"]
    else:
        msg = f"unreachable: {why}"
        raise ValueError(msg)
    with pytest.raises(ContractError):
        validate_cell(doc=load_json(text=json.dumps(doc)), cell=WEST, layers=PUBLISHED_MASKS)


def test_the_web_fixture_cells_hold_the_published_contract() -> None:
    """The browser tests serve these cells; both languages' checks accept the same files."""
    listed = validate_index(doc=load_json(text=(WEB_FIXTURES / "landscape.json").read_text(encoding="utf-8")))
    assert listed
    for c in listed:
        doc = load_json(text=(WEB_FIXTURES / "landscape" / f"{cell_key(cell=c)}.json").read_text(encoding="utf-8"))
        validate_cell(doc=doc, cell=c, layers=PUBLISHED_MASKS)
