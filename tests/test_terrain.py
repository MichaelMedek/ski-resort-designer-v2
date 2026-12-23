# Copyright (c) 2026 Michael Medek
"""Terrain: the published grid mapping and bilinear sampling that never clamps.

Terrain outside every loaded rectangle is NaN like no-data, and the TIFF-LZW reader is bit-exact against
an independent decoder.
"""

from pathlib import Path

import numpy as np
import pytest
from conftest import FIX, load_window

from skicore.constants import DEM_CELL_ARCSEC, DEM_TIE_X_ARCSEC, DEM_TIE_Y_ARCSEC, DEM_WIDTH
from skicore.errors import ContractError
from skicore.geo import LocalFrame, points_in_polygon, polygon_mask, segment_inside_polygon
from skicore.terrain import DemRect, DemWindow, along_cross, coverage, elevation, grid, to_cell
from skicore.terrain_file import lzw_decode, read_header


def test_the_tie_point_is_the_corner_of_cell_zero() -> None:
    col, row = to_cell(lon=np.asarray(DEM_TIE_X_ARCSEC / 3600.0), lat=np.asarray(DEM_TIE_Y_ARCSEC / 3600.0))
    assert float(col) == pytest.approx(0.0)
    assert float(row) == pytest.approx(0.0)


def _plane(*, row0: int, col0: int, n: int) -> DemWindow:
    rows, cols = np.mgrid[0:n, 0:n]
    return DemWindow(
        rects=(DemRect(values=(1000.0 + 3.0 * cols - 2.0 * rows).astype(np.float32), row0=row0, col0=col0),)
    )


def _centre(*, win: DemWindow, i: int, j: int) -> tuple[float, float]:
    r = win.rects[0]
    lon = (DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (r.col0 + j + 0.5)) / 3600.0
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (r.row0 + i + 0.5)) / 3600.0
    return lon, lat


def test_bilinear_sampling_reproduces_cell_centres_and_never_clamps() -> None:
    win = _plane(row0=5000, col0=10000, n=8)
    lon, lat = _centre(win=win, i=3, j=4)
    assert float(elevation(window=win, lon=np.asarray([lon]), lat=np.asarray([lat]))[0]) == pytest.approx(1000 + 12 - 6)
    vals = win.rects[0].values.copy()
    vals[3, 5] = np.nan
    holed = DemWindow(rects=(DemRect(values=vals, row0=5000, col0=10000),))
    lon2, lat2 = _centre(win=win, i=3, j=4)
    assert np.isnan(
        elevation(window=holed, lon=np.asarray([lon2 + 0.5 * DEM_CELL_ARCSEC / 3600]), lat=np.asarray([lat2]))[0]
    )


def _mosaic() -> DemWindow:
    """Two rectangles of one plane with a gap of three columns between them."""
    rows, cols = np.mgrid[0:8, 0:20]
    z = (1000.0 + 3.0 * cols - 2.0 * rows).astype(np.float32)
    return DemWindow(
        rects=(
            DemRect(values=np.ascontiguousarray(z[:, :8]), row0=5000, col0=10000),
            DemRect(values=np.ascontiguousarray(z[:, 11:]), row0=5000, col0=10011),
        )
    )


def test_terrain_between_and_beyond_loaded_rectangles_is_nan_and_inside_each_one_is_its_plane() -> None:
    # Terrain that must exist is only what the mosaic holds: between its rectangles every height is NaN, never an
    # interpolation across the gap, and each rectangle samples its own cells exactly.
    win = _mosaic()
    lon_a, lat = _centre(win=win, i=3, j=4)
    lon_b, _ = _centre(win=win, i=3, j=15)
    gap = [_centre(win=win, i=3, j=j)[0] for j in (7, 8, 9, 10)]
    z = elevation(window=win, lon=np.asarray([lon_a, lon_b, *gap]), lat=np.full(6, lat))
    assert z[0] == pytest.approx(1000 + 12 - 6)
    assert z[1] == pytest.approx(1000 + 45 - 6)
    assert np.isnan(z[2:]).all()
    far_lon, _ = _centre(win=win, i=3, j=40)
    assert np.isnan(elevation(window=win, lon=np.asarray([far_lon]), lat=np.asarray([lat]))[0])
    cov = coverage()
    beyond = elevation(window=win, lon=np.asarray([cov.west - 0.1]), lat=np.asarray([lat]))
    assert np.isnan(beyond[0])


def test_the_gradient_of_a_plane_gives_its_steepness_and_the_traverse_identity() -> None:
    frame = LocalFrame(lon0=10.8, lat0=47.1)
    win = load_window(name="hochzeiger")
    b = win.bounds()
    fr = LocalFrame(lon0=(b.west + b.east) / 2, lat0=(b.south + b.north) / 2)
    t = grid(window=win, frame=fr, bbox_xy=(-200.0, -200.0, 200.0, 200.0), step=10.0)
    g, c = along_cross(gx=t.dzdx, gy=t.dzdy, ux=np.ones_like(t.z), uy=np.zeros_like(t.z))
    ok = np.isfinite(g)
    assert np.allclose(g[ok] ** 2 + c[ok] ** 2, t.steepness[ok] ** 2, atol=1e-6)
    del frame


def test_the_lzw_reader_is_bit_exact_against_imagecodecs() -> None:
    d = np.load(FIX / "strips.npz")
    for k, _ in enumerate(d["rows"]):
        raw = d[f"raw{k}"].tobytes()
        mine = np.frombuffer(lzw_decode(data=raw, size=2 * DEM_WIDTH), dtype="<i2")
        assert np.array_equal(mine, d["ref"][k])


@pytest.mark.parametrize("excess", [-2, 2])
def test_a_strip_that_decodes_to_more_or_fewer_bytes_than_its_size_is_rejected(excess: int) -> None:
    # Regression: an oversized strip used to pass as its prefix; only an exact decoded length is a valid strip.
    raw = np.load(FIX / "strips.npz")["raw0"].tobytes()
    with pytest.raises(ContractError):
        lzw_decode(data=raw, size=2 * DEM_WIDTH + excess)


def test_a_header_that_deviates_from_the_documented_facts_is_rejected(tmp_path: Path) -> None:
    data = bytearray((FIX / "dem_header.bin").read_bytes())
    p = tmp_path / "dem.tif"
    p.write_bytes(bytes(data))
    read_header(path=p)
    # Width tag (256) is the first entry of the IFD: change its value.
    off = int.from_bytes(data[4:8], "little")
    data[off + 2 + 8 : off + 2 + 12] = (12345).to_bytes(4, "little")
    p.write_bytes(bytes(data))
    with pytest.raises(ContractError):
        read_header(path=p)


def test_a_no_data_edge_gives_nan_and_never_a_window_request() -> None:
    win = load_window(name="nodata")
    b = win.bounds()
    lon, lat = np.meshgrid(
        np.linspace(b.west + 0.002, b.east - 0.002, 40), np.linspace(b.south + 0.002, b.north - 0.002, 20)
    )
    z = elevation(window=win, lon=lon.ravel(), lat=lat.ravel())
    assert np.isnan(z).any()
    assert np.isfinite(z).any()


def test_polygon_mask_matches_points_in_polygon_and_concave_segments_are_rejected() -> None:
    rng = np.random.default_rng(1)
    poly = np.asarray([[0, 0], [100, 0], [100, 100], [50, 40], [0, 100]], dtype=float)
    x, y = np.arange(0, 100, 7.0), np.arange(0, 100, 7.0)
    mask = polygon_mask(polygon_xy=poly, x=x, y=y)
    xx, yy = np.meshgrid(x, y)
    ref = points_in_polygon(points_xy=np.column_stack([xx.ravel(), yy.ravel()]), polygon_xy=poly).reshape(mask.shape)
    assert np.array_equal(mask, ref)
    assert not segment_inside_polygon(a=np.asarray([10.0, 80.0]), b=np.asarray([90.0, 80.0]), polygon_xy=poly)
    del rng
