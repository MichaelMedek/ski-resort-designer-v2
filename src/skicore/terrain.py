# Copyright (c) 2026 Michael Medek
"""The loaded terrain: bilinear elevation on cell centres, the local terrain grid, gradient and along/cross grades.

The terrain is a mosaic of disjoint rectangles of DEM cells. Elevation is defined only where all four cells are known;
it is never clamped: a cell outside every loaded rectangle, beyond the coverage or on no-data is undefined (NaN).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, assert_never, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from skicore.constants import (
    DEM_CELL_ARCSEC,
    DEM_HEIGHT,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    DEM_WIDTH,
    METRES_PER_DEG,
    PERCENT,
)
from skicore.errors import ContractError
from skicore.geo import F64, LocalFrame, bearing_of
from skicore.jsonvalue import Json, json_arr, json_int, json_obj

ARCSEC_PER_DEG: Final = 3600.0
CELL_NS_M: Final = METRES_PER_DEG * DEM_CELL_ARCSEC / ARCSEC_PER_DEG  # a DEM cell's north-south side at any latitude, m
GRID_NDIM: Final = 2  # a DEM window and a terrain grid are 2-D


@dataclass(frozen=True)
class Bounds:
    """A geographic bounding box in degrees."""

    west: float
    south: float
    east: float
    north: float


def to_cell(*, lon: F64, lat: F64) -> tuple[F64, F64]:
    """Fractional (col, row) of the full DEM grid for geographic points.

    Args:
        lon: Longitudes in degrees.
        lat: Latitudes in degrees.
    """
    col = (ARCSEC_PER_DEG * np.asarray(lon) - DEM_TIE_X_ARCSEC) / DEM_CELL_ARCSEC
    row = (DEM_TIE_Y_ARCSEC - ARCSEC_PER_DEG * np.asarray(lat)) / DEM_CELL_ARCSEC
    return col, row


def coverage() -> Bounds:
    """The DEM coverage."""
    w = DEM_TIE_X_ARCSEC / ARCSEC_PER_DEG
    n = DEM_TIE_Y_ARCSEC / ARCSEC_PER_DEG
    return Bounds(
        west=w,
        south=n - DEM_HEIGHT * DEM_CELL_ARCSEC / ARCSEC_PER_DEG,
        east=w + DEM_WIDTH * DEM_CELL_ARCSEC / ARCSEC_PER_DEG,
        north=n,
    )


def cell_range(*, bounds: Bounds) -> tuple[int, int, int, int]:
    """The cells whose centres bilinear sampling inside the bounds needs, limited to the coverage.

    Args:
        bounds: The geographic bounds to sample.

    Returns:
        (row0, row1, col0, col1), half-open.

    Raises:
        ContractError: The bounds lie outside the DEM coverage.
    """
    c0, r0 = to_cell(lon=np.asarray(bounds.west, dtype=np.float64), lat=np.asarray(bounds.north, dtype=np.float64))
    c1, r1 = to_cell(lon=np.asarray(bounds.east, dtype=np.float64), lat=np.asarray(bounds.south, dtype=np.float64))
    row0 = max(0, int(np.floor(float(r0) - 0.5)))
    col0 = max(0, int(np.floor(float(c0) - 0.5)))
    row1 = min(DEM_HEIGHT, int(np.floor(float(r1) - 0.5)) + 2)
    col1 = min(DEM_WIDTH, int(np.floor(float(c1) - 0.5)) + 2)
    outside = row0 >= row1 or col0 >= col1
    if outside:
        msg = f"window {bounds} lies outside the DEM coverage"
        raise ContractError(msg)
    elif not outside:
        return row0, row1, col0, col1
    else:
        assert_never(outside)


@dataclass(frozen=True, eq=False)
class DemRect:
    """A rectangle of DEM cells: values (rows, cols) float32 with NaN for no-data, starting at (row0, col0)."""

    values: NDArray[np.float32]
    row0: int
    col0: int

    def __post_init__(self) -> None:
        """Check the window against the coverage.

        Raises:
            ContractError: The values are not a 2-D float32 array or exceed the coverage.
        """
        grid = self.values.ndim == GRID_NDIM and self.values.dtype == np.dtype(np.float32)
        if not grid:
            msg = "a DEM rectangle is a 2-D float32 array"
            raise ContractError(msg)
        elif grid:
            r, c = np.size(self.values, 0), np.size(self.values, 1)
            exceeds = self.row0 < 0 or self.col0 < 0 or self.row0 + r > DEM_HEIGHT or self.col0 + c > DEM_WIDTH
            if exceeds:
                msg = f"DEM window rows {self.row0}+{r}, cols {self.col0}+{c} exceed the coverage"
                raise ContractError(msg)
            elif not exceeds:
                return
            else:
                assert_never(exceeds)
        else:
            assert_never(grid)

    def bounds(self) -> Bounds:
        """The geographic extent of the window's cells."""
        r, c = np.size(self.values, 0), np.size(self.values, 1)
        return Bounds(
            west=(DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * self.col0) / ARCSEC_PER_DEG,
            south=(DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (self.row0 + r)) / ARCSEC_PER_DEG,
            east=(DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (self.col0 + c)) / ARCSEC_PER_DEG,
            north=(DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * self.row0) / ARCSEC_PER_DEG,
        )

    @property
    def rows(self) -> int:
        """The number of rows."""
        return int(np.size(self.values, 0))

    @property
    def cols(self) -> int:
        """The number of columns."""
        return int(np.size(self.values, 1))

    def meta(self) -> dict[str, int]:
        """The rectangle's placement, as the worker sends it.

        Returns:
            {row0, col0, rows, cols}.
        """
        return {"row0": self.row0, "col0": self.col0, "rows": self.rows, "cols": self.cols}

    def overlap(self, *, other: "DemRect") -> int:
        """The number of cells this rectangle shares with another."""
        r = min(self.row0 + self.rows, other.row0 + other.rows) - max(self.row0, other.row0)
        c = min(self.col0 + self.cols, other.col0 + other.cols) - max(self.col0, other.col0)
        return max(r, 0) * max(c, 0)


@dataclass(frozen=True, eq=False)
class DemWindow:
    """The loaded terrain: disjoint rectangles of DEM cells; elevation outside every one of them is NaN."""

    rects: tuple[DemRect, ...]

    def __post_init__(self) -> None:
        """Check the mosaic: at least one rectangle, no two sharing a cell.

        Raises:
            ContractError: The mosaic is empty or two rectangles overlap.
        """
        if not self.rects:
            msg = "a terrain mosaic holds at least one rectangle"
            raise ContractError(msg)
        elif isinstance(
            pair := next(
                ((a, b) for k, a in enumerate(self.rects) for b in self.rects[k + 1 :] if a.overlap(other=b)), None
            ),
            tuple,
        ):
            msg = f"terrain rectangles {pair[0].meta()} and {pair[1].meta()} overlap"
            raise ContractError(msg)
        elif pair is None:
            return
        else:
            assert_never(pair)

    def bounds(self) -> Bounds:
        """The geographic bounding box of every loaded rectangle."""
        b = [r.bounds() for r in self.rects]
        return Bounds(
            west=min(x.west for x in b),
            south=min(x.south for x in b),
            east=max(x.east for x in b),
            north=max(x.north for x in b),
        )

    def meta(self) -> dict[str, list[dict[str, int]]]:
        """The mosaic's placement, as the worker sends it: {rects: [{row0, col0, rows, cols}, ...]}."""
        return {"rects": [r.meta() for r in self.rects]}

    def buffer(self) -> NDArray[np.float32]:
        """Every rectangle's values, row-major, concatenated in rectangle order, as the worker sends them."""
        return np.concatenate([r.values.ravel() for r in self.rects])

    def covers(self, *, other: "DemWindow") -> bool:
        """Whether every cell of another mosaic is a cell of this one (its rectangles are disjoint, so counts add)."""
        return all(sum(b.overlap(other=a) for b in self.rects) == a.rows * a.cols for a in other.rects)

    def cells(self, *, i: NDArray[np.intp], j: NDArray[np.intp]) -> F64:
        """The value of each cell (row i, column j); NaN outside every rectangle or on no-data."""
        out = np.full(np.shape(i), np.nan, dtype=np.float64)
        for r in self.rects:
            rows, cols = r.values.shape
            di, dj = i - r.row0, j - r.col0
            # A negative offset wraps to an unsigned value beyond every size; a flat gather beats boolean indexing.
            m = (di.astype(np.uintp) < rows) & (dj.astype(np.uintp) < cols)
            np.copyto(out, r.values.take(np.where(m, di * cols + dj, 0)), where=m)
        return out


def window_from_meta(*, meta: Mapping[str, Json], values: NDArray[np.float32]) -> DemWindow:
    """Build the worker's terrain mosaic.

    Args:
        meta: {rects: [{row0, col0, rows, cols}, ...]}.
        values: The flat Float32Array of every rectangle's values in rectangle order, NaN for no-data.

    Raises:
        ContractError: An entry is not an integer, or the value count disagrees with the rectangles.
    """
    flat = np.asarray(values, dtype=np.float32)
    rects: list[DemRect] = []
    at = 0
    for k, raw in enumerate(json_arr(value=meta["rects"], where="DEM meta rects")):
        r = json_obj(value=raw, where=f"DEM meta rects[{k}]")
        row0, col0, rows, cols = (
            json_int(value=r[key], where=f"DEM meta rects[{k}].{key}") for key in ("row0", "col0", "rows", "cols")
        )
        fits = rows > 0 and cols > 0 and at + rows * cols <= flat.size
        if not fits:
            msg = f"DEM meta rects[{k}] of {rows} x {cols} does not fit the {flat.size} values"
            raise ContractError(msg)
        elif fits:
            rects.append(DemRect(values=flat[at : at + rows * cols].reshape(rows, cols), row0=row0, col0=col0))
            at += rows * cols
        else:
            assert_never(fits)
    if at != flat.size:
        msg = f"the terrain holds {flat.size} values, its rectangles {at}"
        raise ContractError(msg)
    elif at == flat.size:
        return DemWindow(rects=tuple(rects))
    else:
        msg = "unreachable: the rectangles hold every value or not"
        raise ValueError(msg)


def elevation(*, window: DemWindow, lon: F64, lat: F64) -> F64:
    """Bilinear elevation on cell centres; NaN where any of the four cells is unloaded, no-data or beyond coverage.

    Args:
        window: The loaded terrain.
        lon: Longitudes in degrees.
        lat: Latitudes in degrees.

    Returns:
        The elevation of each point, at least 1-D.
    """
    lon, lat = np.atleast_1d(np.asarray(lon, dtype=np.float64)), np.atleast_1d(np.asarray(lat, dtype=np.float64))
    col, row = to_cell(lon=lon, lat=lat)
    out = np.full(np.shape(lon), np.nan, dtype=np.float64)
    ok = np.isfinite(col) & np.isfinite(row)
    out[ok] = _bilinear(window=window, u=col[ok] - 0.5, v=row[ok] - 0.5)
    return out


def _bilinear(*, window: DemWindow, u: F64, v: F64) -> F64:
    """Bilinear interpolation at fractional (column, row) positions of the cell centres; NaN where a corner is.

    A point whose four corners lie in one rectangle is interpolated there in one compiled pass; a point whose corners
    lie in different rectangles of the mosaic reads them from the mosaic, the same bilinear weights either way.
    """
    j0, i0 = np.floor(u), np.floor(v)
    j, i = j0.astype(np.intp), i0.astype(np.intp)
    out = np.full(u.shape, np.nan, dtype=np.float64)
    pending = np.ones(u.shape, dtype=np.bool_)
    for r in window.rects:
        rows, cols = r.values.shape
        # A negative offset wraps to an unsigned value beyond every size, as in the cell lookup.
        held = pending & ((i - r.row0).astype(np.uintp) < rows - 1) & ((j - r.col0).astype(np.uintp) < cols - 1)
        out[held] = map_coordinates(
            r.values, (v[held] - r.row0, u[held] - r.col0), output=np.float64, order=1, prefilter=False
        )
        pending &= ~held
    # Most points lie inside one rectangle, so the mosaic lookup runs only for those that straddle two.
    straddles = bool(pending.any())
    if straddles:
        out[pending] = _mosaic_bilinear(window=window, u=u[pending], v=v[pending])
    elif not straddles:
        pass  # every point was interpolated inside one rectangle
    else:
        assert_never(straddles)
    return out


def _mosaic_bilinear(*, window: DemWindow, u: F64, v: F64) -> F64:
    """Bilinear interpolation with the four corners read from the whole mosaic, NaN where a corner is unloaded."""
    j0, i0 = np.floor(u), np.floor(v)
    fu, fv = u - j0, v - i0
    j, i = j0.astype(np.intp), i0.astype(np.intp)
    corner = window.cells(i=np.concatenate((i, i, i + 1, i + 1)), j=np.concatenate((j, j + 1, j, j + 1)))
    z00, z01, z10, z11 = corner.reshape(4, -1)  # the four corners in one lookup
    top = (1.0 - fu) * z00 + fu * z01
    bottom = (1.0 - fu) * z10 + fu * z11
    return np.asarray((1.0 - fv) * top + fv * bottom)


def patch_edges(*, a: F64, b: F64) -> tuple[NDArray[np.intp], F64]:
    """Where straight lines (lon, lat) cross an edge of a bilinear patch, strictly between their ends.

    The patches are the squares between neighbouring cell centres; between two neighbouring crossings a line stays
    inside one patch, where the bilinear height along it is a quadratic.

    Args:
        a: (n, 2) lon/lat of the first ends.
        b: (n, 2) lon/lat of the second ends.

    Returns:
        The line of each crossing and its share along that line from a to b, grouped by axis, not sorted.
    """
    ca, ra = to_cell(lon=a[:, 0], lat=a[:, 1])
    cb, rb = to_cell(lon=b[:, 0], lat=b[:, 1])
    lines: list[NDArray[np.intp]] = []
    shares: list[F64] = []
    for x0, x1 in ((ca - 0.5, cb - 0.5), (ra - 0.5, rb - 0.5)):
        first = np.asarray(np.floor(np.minimum(x0, x1)), dtype=np.intp) + 1
        count = np.maximum(np.asarray(np.ceil(np.maximum(x0, x1)), dtype=np.intp) - first, 0)
        line = np.repeat(np.arange(x0.size, dtype=np.intp), count)
        k = first[line] + np.arange(line.size, dtype=np.intp) - np.repeat(np.cumsum(count) - count, count)
        lines.append(line)
        shares.append(np.asarray((k - x0[line]) / (x1 - x0)[line], dtype=np.float64))
    return np.concatenate(lines), np.concatenate(shares)


@dataclass(frozen=True, eq=False)
class TerrainGrid:
    """A regular local grid: cell centres x0 + j*step, y0 + i*step; z, gradient, steepness and fall bearing."""

    x0: float
    y0: float
    step: float
    z: F64
    dzdx: F64
    dzdy: F64

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, cols) of the grid."""
        rows, cols = np.size(self.z, 0), np.size(self.z, 1)
        return (rows, cols)

    @property
    def steepness(self) -> F64:
        """Steepness in percent."""
        return np.asarray(PERCENT * np.hypot(self.dzdx, self.dzdy))

    @property
    def fall_bearing(self) -> F64:
        """Fall-line bearing in degrees clockwise from north."""
        return fall_bearing(gx=self.dzdx, gy=self.dzdy)


def fall_bearing(*, gx: F64, gy: F64) -> F64:
    """The fall-line bearing of terrain gradients, degrees clockwise from north."""
    return bearing_of(dx=-gx, dy=-gy)


def along_cross(*, gx: F64, gy: F64, ux: F64, uy: F64) -> tuple[F64, F64]:
    """Along-grade g (positive downhill) and cross-slope c, both %, of travel along unit vectors on terrain gradients.

    Args:
        gx: dz/dx of the terrain.
        gy: dz/dy of the terrain.
        ux: East components of the travel directions.
        uy: North components of the travel directions.
    """
    g = -PERCENT * (gx * ux + gy * uy)
    steep = PERCENT * np.hypot(gx, gy)
    return np.asarray(g), np.asarray(np.sqrt(np.maximum(steep**2 - g**2, 0.0)))


def grid(
    *, window: DemWindow, frame: LocalFrame, bbox_xy: tuple[float, float, float, float], step: float
) -> TerrainGrid:
    """Sample the window on a regular local grid.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        bbox_xy: (x_min, y_min, x_max, y_max) in local metres.
        step: The grid spacing in metres.

    Returns:
        The terrain grid with its gradient (NaN when the grid is a single row or column).
    """
    nx = int(np.floor((bbox_xy[2] - bbox_xy[0]) / step)) + 1
    ny = int(np.floor((bbox_xy[3] - bbox_xy[1]) / step)) + 1
    xs = bbox_xy[0] + step * np.arange(nx, dtype=np.float64)
    ys = bbox_xy[1] + step * np.arange(ny, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)
    lon, lat = frame.to_lonlat(x=xx.ravel(), y=yy.ravel())
    z = elevation(window=window, lon=lon, lat=lat).reshape(ny, nx)
    if min(nx, ny) > 1:
        # numpy types the gradient of a 2-D array loosely; it is one float64 array per axis.
        dzdy, dzdx = cast("tuple[F64, F64]", np.gradient(z, step))
    elif min(nx, ny) <= 1:
        dzdy, dzdx = np.full_like(z, np.nan), np.full_like(z, np.nan)
    else:
        msg = "unreachable: a grid has more than one row and column or not"
        raise ValueError(msg)
    return TerrainGrid(x0=xs.item(0), y0=ys.item(0), step=step, z=z, dzdx=np.asarray(dzdx), dzdy=np.asarray(dzdy))


def gradient_at(*, window: DemWindow, frame: LocalFrame, xy: F64, h: float) -> tuple[F64, F64]:
    """Central-difference gradient at local points.

    Args:
        window: The loaded DEM window.
        frame: The local metric frame.
        xy: (n, 2) local points.
        h: The difference spacing in metres.

    Returns:
        (dz/dx, dz/dy) per point.
    """
    pts = gradient_ring(xy=xy, h=h)
    lon, lat = frame.to_lonlat(x=pts[:, 0], y=pts[:, 1])
    return gradient_of(z=elevation(window=window, lon=lon, lat=lat), h=h)


def gradient_ring(*, xy: F64, h: float) -> F64:
    """The points a central-difference gradient reads: h east, west, north and south of each point, (4n, 2).

    Args:
        xy: (n, 2) local points.
        h: The difference spacing in metres.
    """
    steps: list[list[float]] = [[h, 0.0], [-h, 0.0], [0.0, h], [0.0, -h]]
    offsets = np.asarray(steps, dtype=np.float64)
    return np.asarray((xy[:, None, :] + offsets[None, :, :]).reshape(-1, 2))


def gradient_of(*, z: F64, h: float) -> tuple[F64, F64]:
    """The central-difference gradient (dz/dx, dz/dy) per point from the heights of its `gradient_ring` points.

    Args:
        z: (4n,) heights at the ring points, in ring order.
        h: The difference spacing in metres.
    """
    ring = z.reshape(-1, 4)
    return np.asarray((ring[:, 0] - ring[:, 1]) / (2 * h)), np.asarray((ring[:, 2] - ring[:, 3]) / (2 * h))
