# Copyright (c) 2026 Michael Medek
"""The DEM window: bilinear elevation on cell centres, the local terrain grid, gradient and along/cross grades.

Elevation is defined only where all four cells are known; it is never clamped. A request for cells outside the
loaded window but inside the DEM coverage raises NeedsWindowError (the session grows the window and repeats); cells
beyond the coverage or on no-data are simply undefined (NaN).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from skicore.constants import DEM_CELL_ARCSEC, DEM_HEIGHT, DEM_TIE_X_ARCSEC, DEM_TIE_Y_ARCSEC, DEM_WIDTH
from skicore.errors import ContractError, NeedsWindowError
from skicore.geo import F64, LocalFrame
from skicore.jsonvalue import Json, json_int

ARCSEC_PER_DEG: Final = 3600.0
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

    Returns:
        The fractional column and row of each point.
    """
    col = (ARCSEC_PER_DEG * np.asarray(lon) - DEM_TIE_X_ARCSEC) / DEM_CELL_ARCSEC
    row = (DEM_TIE_Y_ARCSEC - ARCSEC_PER_DEG * np.asarray(lat)) / DEM_CELL_ARCSEC
    return col, row


def coverage() -> Bounds:
    """The DEM coverage.

    Returns:
        The bounds of the whole published grid.
    """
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
    if row0 >= row1 or col0 >= col1:
        msg = f"window {bounds} lies outside the DEM coverage"
        raise ContractError(msg)
    return row0, row1, col0, col1


@dataclass(frozen=True, eq=False)
class DemWindow:
    """A rectangle of DEM cells: values (rows, cols) float32 with NaN for no-data, starting at (row0, col0)."""

    values: NDArray[np.float32]
    row0: int
    col0: int

    def __post_init__(self) -> None:
        """Check the window against the coverage.

        Raises:
            ContractError: The values are not a 2-D float32 array or exceed the coverage.
        """
        if self.values.ndim != GRID_NDIM or self.values.dtype != np.dtype(np.float32):
            msg = "a DEM window is a 2-D float32 array"
            raise ContractError(msg)
        r, c = np.size(self.values, 0), np.size(self.values, 1)
        if self.row0 < 0 or self.col0 < 0 or self.row0 + r > DEM_HEIGHT or self.col0 + c > DEM_WIDTH:
            msg = f"DEM window rows {self.row0}+{r}, cols {self.col0}+{c} exceed the coverage"
            raise ContractError(msg)

    def bounds(self) -> Bounds:
        """The geographic extent of the window's cells.

        Returns:
            The window bounds.
        """
        r, c = np.size(self.values, 0), np.size(self.values, 1)
        return Bounds(
            west=(DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * self.col0) / ARCSEC_PER_DEG,
            south=(DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (self.row0 + r)) / ARCSEC_PER_DEG,
            east=(DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (self.col0 + c)) / ARCSEC_PER_DEG,
            north=(DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * self.row0) / ARCSEC_PER_DEG,
        )

    def meta(self) -> dict[str, int]:
        """The window's placement, as the worker sends it.

        Returns:
            {row0, col0, rows, cols}.
        """
        r, c = np.size(self.values, 0), np.size(self.values, 1)
        return {"row0": self.row0, "col0": self.col0, "rows": r, "cols": c}


def window_from_meta(*, meta: Mapping[str, Json], values: NDArray[np.float32]) -> DemWindow:
    """Build the worker's window.

    Args:
        meta: {row0, col0, rows, cols}.
        values: The flat Float32Array, NaN for no-data.

    Returns:
        The DEM window.

    Raises:
        ContractError: A meta entry is not an integer or the value count disagrees with it.
    """
    row0, col0, rows, cols = (json_int(value=meta[k], where=f"DEM meta {k}") for k in ("row0", "col0", "rows", "cols"))
    flat = np.asarray(values, dtype=np.float32)
    if flat.size != rows * cols:
        msg = f"DEM window holds {flat.size} values, meta says {rows} x {cols}"
        raise ContractError(msg)
    return DemWindow(values=flat.reshape(rows, cols), row0=row0, col0=col0)


def _cell_masks(*, window: DemWindow, u: F64, v: F64) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Mark the samples whose four cells lie inside the coverage, and those inside the window.

    Returns:
        (covered, in_window) masks.
    """
    j, i = np.asarray(np.floor(u), dtype=np.float64), np.asarray(np.floor(v), dtype=np.float64)
    covered = (i >= 0) & (j >= 0) & (i + 1 <= DEM_HEIGHT - 1) & (j + 1 <= DEM_WIDTH - 1)
    rows, cols = np.size(window.values, 0), np.size(window.values, 1)
    li, lj = i - window.row0, j - window.col0
    in_window = (li >= 0) & (lj >= 0) & (li + 1 <= rows - 1) & (lj + 1 <= cols - 1)
    return covered, in_window


def elevation(*, window: DemWindow, lon: F64, lat: F64) -> F64:
    """Bilinear elevation on cell centres; NaN where any of the four cells is unknown or beyond the coverage.

    Args:
        window: The loaded DEM window.
        lon: Longitudes in degrees.
        lat: Latitudes in degrees.

    Returns:
        The elevation of each point, at least 1-D.

    Raises:
        NeedsWindowError: A point needs cells outside the window that the coverage holds.
    """
    lon, lat = np.atleast_1d(np.asarray(lon, dtype=np.float64)), np.atleast_1d(np.asarray(lat, dtype=np.float64))
    col, row = to_cell(lon=lon, lat=lat)
    u, v = col - 0.5, row - 0.5
    covered, in_window = _cell_masks(window=window, u=u, v=v)
    missing = covered & ~in_window & np.isfinite(u) & np.isfinite(v)
    if np.any(missing):
        raise NeedsWindowError(
            west=float(np.amin(lon[missing])),
            south=float(np.amin(lat[missing])),
            east=float(np.amax(lon[missing])),
            north=float(np.amax(lat[missing])),
        )
    out = np.full(np.shape(lon), np.nan, dtype=np.float64)
    ok = covered & in_window
    if np.any(ok):
        coords = np.vstack((v[ok] - window.row0, u[ok] - window.col0))
        # Interpolated in double precision straight from the float32 window: no per-call copy of the whole window.
        out[ok] = map_coordinates(window.values, coords, order=1, mode="constant", cval=np.nan, output=np.float64)
    return out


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
        return np.asarray(100.0 * np.hypot(self.dzdx, self.dzdy))

    @property
    def fall_bearing(self) -> F64:
        """Fall-line bearing in degrees clockwise from north."""
        deg: F64 = np.degrees(np.arctan2(-self.dzdx, -self.dzdy))
        bearing: F64 = np.mod(deg, 360.0)
        return bearing

    def along_cross(self, *, ux: F64, uy: F64) -> tuple[F64, F64]:
        """Along-grade g (positive downhill) and cross-slope c for travel along unit vectors (ux, uy).

        Args:
            ux: East components of the travel directions.
            uy: North components of the travel directions.

        Returns:
            (g, c) in percent.
        """
        g = -100.0 * (self.dzdx * ux + self.dzdy * uy)
        s = self.steepness
        c: F64 = np.sqrt(np.maximum(s * s - g * g, 0.0))
        return g, c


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
    steps: list[list[float]] = [[h, 0.0], [-h, 0.0], [0.0, h], [0.0, -h]]
    offsets = np.asarray(steps, dtype=np.float64)
    pts = (xy[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
    lon, lat = frame.to_lonlat(x=pts[:, 0], y=pts[:, 1])
    z = elevation(window=window, lon=lon, lat=lat).reshape(-1, 4)
    return np.asarray((z[:, 0] - z[:, 1]) / (2 * h)), np.asarray((z[:, 2] - z[:, 3]) / (2 * h))


def finite(*, values: F64) -> NDArray[np.bool_]:
    """Mark the known terrain.

    Args:
        values: Elevations or derived values.

    Returns:
        True where finite.
    """
    return np.isfinite(values)
