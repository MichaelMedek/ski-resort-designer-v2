# Copyright (c) 2026 Michael Medek
"""Lakes: the shore at the half level of the water mask, the level at the lowest shore, the water off every belt.

The masks are drawn into one landscape cell over a terrain rising evenly to the east, so a lake's lowest shore is its
westernmost; a lake off the loaded terrain has no level, and one the terrain's edge cuts shows the water on it.
"""

import base64
import math
import zlib

import numpy as np
import pytest
from conftest import HF_DATA, call, load_window
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from skicore.api import Session
from skicore.constants import ROPE_LONLAT_DECIMALS, SHORE_SPAN_POINTS
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_obj, load_json
from skicore.lakes import Lakes, lakes_json, trace, water_masks
from skicore.landscape import MASK_SIDE, cell_box, cell_key
from skicore.terrain import ARCSEC_PER_DEG, Bounds, DemRect, DemWindow, elevation
from skicore.terrain_file import cache_path, read_window

CELL = (41, 187)  # 10.25-10.50 E, 46.75-47.00 N
WEST, NORTH = CELL[0] * 0.25, (CELL[1] + 1) * 0.25
# The terrain holds lakes A, B and C, not E far west of it.
BOUNDS = Bounds(west=10.33, south=46.8, east=10.45, north=46.92)
LAKE_A = (slice(400, 404), slice(400, 406))  # 4 rows by 6 columns of the mask, rows north to south
POND_B = (slice(500, 501), slice(500, 501))
LAKE_C = (slice(600, 607), slice(600, 607))  # with an island at its centre
ISLAND = (603, 603)
LAKE_E = (slice(400, 403), slice(20, 23))
# The protocol sends lon and lat to seven decimals, so a cut lies on a belt's edge to within half the last one.
ROUNDED = 10.0**-ROPE_LONLAT_DECIMALS


def _mask() -> NDArray[np.bool_]:
    mask = np.zeros((MASK_SIDE, MASK_SIDE), dtype=np.bool_)
    for lake in (LAKE_A, POND_B, LAKE_C, LAKE_E):
        mask[lake] = True
    mask[ISLAND] = False
    return mask


def _text(*, mask: NDArray[np.bool_]) -> str:
    """A mask as the cell files hold it: rows north to south, bits packed, deflated, base64."""
    return base64.b64encode(zlib.compress(np.packbits(mask.ravel()).tobytes())).decode("ascii")


def _doc(*, mask: NDArray[np.bool_]) -> dict[str, Json]:
    return {"cell": cell_key(cell=CELL), "bbox": list(cell_box(cell=CELL)), "water": _text(mask=mask)}


@pytest.fixture(scope="module")
def ramp() -> DemWindow:
    """The loaded terrain over the lakes, rising one metre per DEM column to the east."""
    rect = read_window(path=cache_path(), bounds=BOUNDS).rects[0]
    rows, cols = rect.values.shape
    values = (1000.0 + np.tile(np.arange(cols, dtype=np.float32), (rows, 1))).astype(np.float32)
    return DemWindow(rects=(DemRect(values=values, row0=rect.row0, col0=rect.col0),))


@pytest.fixture(scope="module")
def lakes(ramp: DemWindow) -> Lakes:
    return trace(masks=water_masks(docs=[_doc(mask=_mask())]), window=ramp)


def _arcsec(*, lonlat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Points in the cell's mask pixels: columns east and rows north of its south-west corner, centres at halves."""
    return np.asarray((lonlat - [WEST, NORTH - 0.25]) * ARCSEC_PER_DEG)


def test_each_lake_s_shore_runs_through_its_pixel_edges_within_half_a_pixel_of_the_half_level(lakes: Lakes) -> None:
    """A span starts and ends halfway between a marked and an unmarked pixel centre and keeps within its square."""
    mask = _mask()[::-1]  # rows south to north
    spans = _arcsec(lonlat=lakes.spans)
    assert spans.shape[1] == SHORE_SPAN_POINTS
    ends = np.concatenate((spans[:, 0], spans[:, -1]))
    # Each end lies on a pixel edge, one of its coordinates whole and the other at a pixel's centre.
    whole = np.isclose(ends, np.round(ends), atol=1e-6)
    assert np.all(whole[:, 0] != whole[:, 1])
    # The pixel east of or above the edge, and the one on its other side.
    inner = np.where(whole, np.round(ends), np.round(ends - 0.5)).astype(np.intp)
    across = inner - whole.astype(np.intp)
    assert np.all(mask[inner[:, 1], inner[:, 0]] != mask[across[:, 1], across[:, 0]])
    # Every point keeps within half a pixel of the straight half-level line between its span's ends.
    a, b = spans[:, :1], spans[:, -1:]
    d = b - a
    t = np.clip(np.sum((spans - a) * d, axis=2) / np.sum(d * d, axis=2), 0.0, 1.0)
    off = np.linalg.norm(spans - (a + t[..., None] * d), axis=2)
    assert off.max() < 0.5
    # No water lies beyond half a pixel of the marked pixels' squares.
    marked = np.argwhere(mask)[:, ::-1] + 0.5
    water = np.concatenate([_arcsec(lonlat=points).reshape(-1, 2) for _, points in lakes.pieces])
    far, _ = cKDTree(marked).query(water, p=np.inf)
    assert far.max() <= 1.0 + 1e-9


def test_every_shore_span_keeps_its_water_on_its_left(lakes: Lakes) -> None:
    """The pond of one pixel has four spans round its centre, each turning left about it."""
    centre = np.array([POND_B[1].start + 0.5, MASK_SIDE - POND_B[0].start - 0.5])
    spans = _arcsec(lonlat=lakes.spans)
    pond = spans[np.all(np.abs(spans - centre) <= 1, axis=(1, 2))]
    step, towards = pond[:, -1] - pond[:, 0], centre - pond[:, 0]
    assert pond.shape[0] == 4
    assert np.all(step[:, 0] * towards[:, 1] - step[:, 1] * towards[:, 0] > 0)


def test_each_lake_lies_at_its_lowest_shore_and_a_lake_beyond_the_terrain_has_no_level(
    lakes: Lakes, ramp: DemWindow
) -> None:
    """The level is the lowest terrain on the shore, its westernmost point here; lake E lies beyond the terrain."""
    assert np.sum(np.isfinite(lakes.level)) == 3
    for lake in np.flatnonzero(np.isfinite(lakes.level)):
        shore = lakes.spans[lakes.span_lake == lake].reshape(-1, 2)
        z = elevation(window=ramp, lon=shore[:, 0], lat=shore[:, 1])
        assert lakes.level[lake] == pytest.approx(z.min())
        west = shore[np.argmin(shore[:, 0])]
        assert lakes.level[lake] == pytest.approx(
            float(elevation(window=ramp, lon=west[:1], lat=west[1:])[0]), abs=1e-6
        )
    # Lake A's westernmost shore lies within half a pixel of the west edge of its westernmost pixels.
    a = lakes.spans[lakes.span_lake == np.argmin(np.where(np.isfinite(lakes.level), lakes.level, np.inf))]
    assert abs(_arcsec(lonlat=a.reshape(-1, 2))[:, 0].min() - LAKE_A[1].start) < 0.5


def _inside(*, points: NDArray[np.float64], fans: list[list[float]]) -> NDArray[np.bool_]:
    """Which points lie inside any fan of triangles from its first point."""
    hit = np.zeros(points.shape[0], dtype=np.bool_)
    for flat in fans:
        fan = np.asarray(flat).reshape(-1, 2)
        for m in range(1, fan.shape[0] - 1):
            a, b, c = fan[0], fan[m], fan[m + 1]
            v0, v1, v2 = c - a, b - a, points - a
            den = v0[0] * v1[1] - v1[0] * v0[1]
            u = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den
            v = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den
            hit |= (u >= 0) & (v >= 0) & (u + v <= 1)
    return hit


def _lowest(*, shown: list[dict[str, object]]) -> dict[str, object]:
    """The lowest lake as the protocol sends it: lake A, the westernmost on the rising terrain."""
    levels = [lake["level"] for lake in shown]
    assert all(isinstance(level, float) for level in levels)
    return shown[int(np.argmin(np.asarray(levels, dtype=np.float64)))]


def _probe() -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Points over lake A in lon and lat, and which lie well inside its shore, away from its rounded corners."""
    xs, ys = np.meshgrid(np.linspace(400.2, 405.8, 57), np.linspace(400.2, 403.8, 37))
    points = np.column_stack((WEST + xs.ravel() / ARCSEC_PER_DEG, NORTH - ys.ravel() / ARCSEC_PER_DEG))
    return points, (np.abs(xs.ravel() - 403) < 2.4) & (np.abs(ys.ravel() - 402) < 1.4)


def test_a_lake_under_a_slope_belt_draws_no_water_and_no_edge_there(lakes: Lakes) -> None:
    """A slope across lake A overrides it: its water and its edge give way to the belt, and stay beside it."""
    lon = WEST + (np.array([401.7, 402.4, 403.6, 404.3]) / ARCSEC_PER_DEG)  # bank, belt, belt, bank, across
    lat = NORTH - np.array([396.0, 398.0, 406.0, 408.0]) / ARCSEC_PER_DEG  # end bank, vertex, vertex, end bank
    rows = [[[x, y, 1500.0] for x in lon] for y in lat]
    a = _lowest(shown=lakes_json(lakes=lakes, earthwork=[{"kind": "slope", "id": "s", "rows": rows}]))
    water, edge = a["water"], a["edge"]
    assert isinstance(water, list)
    assert isinstance(edge, list)
    probe, deep = _probe()
    on_belt = (probe[:, 0] > lon[1] + ROUNDED) & (probe[:, 0] < lon[2] - ROUNDED)
    hit = _inside(points=probe, fans=water)
    assert not np.any(hit[on_belt])
    assert np.all(hit[~on_belt & deep])
    shore = np.concatenate([np.asarray(line).reshape(-1, 2) for line in edge])
    assert not np.any((shore[:, 0] > lon[1] + ROUNDED) & (shore[:, 0] < lon[2] - ROUNDED))
    # A notch only digs, so the water stays over it.
    unmoved = _lowest(shown=lakes_json(lakes=lakes, earthwork=[{"kind": "notch", "id": "l", "rows": rows}]))
    assert unmoved["water"] == _lowest(shown=lakes_json(lakes=lakes, earthwork=[]))["water"]


@pytest.mark.parametrize(
    "broken",
    [
        {"cell": "41_187", "bbox": [10.25, 46.75, 10.5, 47.0], "water": "not base64!"},
        {"cell": "41_187", "bbox": [10.25, 46.75, 10.5, 47.0], "water": base64.b64encode(b"short").decode()},
        {"cell": "41_187", "bbox": [10.25, 46.75, 10.5, 47.0]},
        {"cell": "41_187", "bbox": [10.0, 46.75, 10.25, 47.0], "water": ""},
        {"cell": "41-187", "bbox": [10.25, 46.75, 10.5, 47.0], "water": ""},
        {"cell": "41_187", "bbox": [10.25, 46.75, 10.5, 47.0], "water": "", "forest": ""},
    ],
)
def test_a_broken_water_mask_breaks_the_contract(broken: dict[str, Json]) -> None:
    """Every cell the planner reads holds its own name and box and one deflated mask of one cell, nothing else."""
    with pytest.raises(ContractError):
        water_masks(docs=[broken])


def test_a_cell_handed_over_twice_breaks_the_contract() -> None:
    with pytest.raises(ContractError, match="each cell once"):
        water_masks(docs=[_doc(mask=_mask()), _doc(mask=_mask())])


def _cells(*, window: DemWindow) -> list[dict[str, Json]]:
    """The water of every landscape cell under the loaded terrain exactly as its file holds it."""
    b = window.bounds()
    cells = [
        (c, r)
        for c in range(math.floor(b.west / 0.25), math.floor(b.east / 0.25) + 1)
        for r in range(math.floor(b.south / 0.25), math.floor(b.north / 0.25) + 1)
    ]
    files = [
        json_obj(value=load_json(text=(HF_DATA / "landscape" / f"{cell_key(cell=c)}.json").read_text()), where="cell")
        for c in cells
    ]
    return [{k: f[k] for k in ("cell", "bbox", "water")} for f in files]


def _flats(*, value: object) -> list[list[float]]:
    """A lake's fans or polylines as the protocol sends them, flat lists of lon and lat."""
    assert isinstance(value, list)
    assert all(isinstance(flat, list) for flat in value)
    return value


def _points(*, flats: list[list[float]]) -> NDArray[np.float64]:
    """Every point of flat lists of lon and lat."""
    return np.concatenate([np.asarray(flat, dtype=np.float64).reshape(-1, 2) for flat in flats])


def test_lake_geneva_off_le_bouveret_shows_flat_at_its_level_up_to_the_edge_of_the_loaded_terrain() -> None:
    """Regression: a lake far larger than the loaded terrain, whose shore leaves it, showed no water at all.

    Its water on the terrain lies at its lowest shore there, ends where the terrain ends and has no edge along that cut.
    """
    window = read_window(path=cache_path(), bounds=Bounds(west=6.75, south=46.25, east=6.93, north=46.45))
    shown = lakes_json(lakes=trace(masks=water_masks(docs=_cells(window=window)), window=window), earthwork=[])
    off_le_bouveret = np.array([[6.84, 46.40]])
    lake = next(lake for lake in shown if np.any(_inside(points=off_le_bouveret, fans=_flats(value=lake["water"]))))
    surface = float(elevation(window=window, lon=off_le_bouveret[:, 0], lat=off_le_bouveret[:, 1])[0])
    assert lake["level"] == pytest.approx(surface)
    b = window.bounds()
    water = _points(flats=_flats(value=lake["water"]))
    assert np.all((water >= [b.west, b.south]) & (water <= [b.east, b.north]))
    # The lake reaches the terrain's north edge along some ten kilometres, which its edge never follows.
    north = water[:, 1] > b.north - 1.0 / ARCSEC_PER_DEG
    assert np.ptp(water[north, 0]) > 0.1
    edge = _points(flats=_flats(value=lake["edge"]))
    assert np.sum(edge[:, 1] > b.north - 1.0 / ARCSEC_PER_DEG) < SHORE_SPAN_POINTS * 2


def test_ski_signs_read_the_water_of_the_cells_under_the_terrain_and_crash_on_a_broken_one(
    hochzeiger: Session,
) -> None:
    """The planner reads the cells' water masks at the protocol's boundary and answers every lake on the terrain."""
    docs: list[Json] = list(_cells(window=load_window(name="hochzeiger")))
    lakes = call(session=hochzeiger, method="ski_signs", args={"water": docs}, buf=None)["lakes"]
    assert all(math.isfinite(lake["level"].num) and len(lake["water"]) > 0 for lake in lakes.items)
    with pytest.raises(ContractError):
        call(session=hochzeiger, method="ski_signs", args={"water": [{"cell": "x"}]}, buf=None)
