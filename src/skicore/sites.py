# Copyright (c) 2026 Michael Medek
"""The ground a lift station stands on, measured alike on real stations and on proposed ones.

A site is the terrain within the site radius, rock the ground steeper than any real run crosses; a site whose steepest
ground or relief lies beyond every real station of its role, or not loaded, is not buildable, and within that support
commonness ranks it. Its share of rock has no learned table: it marks a rocky crest at plan time.
"""

from dataclasses import dataclass
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.commonness import log_two_sided, log_upper
from skicore.constants import DEM_CELL_ARCSEC, PERCENT
from skicore.geo import F64, lon_scale
from skicore.kinds import SITE_RANKED, SITE_TWO_SIDED, SiteMeasure, StationRole
from skicore.rules import Rules
from skicore.terrain import ARCSEC_PER_DEG, CELL_NS_M, DemWindow, to_cell

Ints = NDArray[np.intp]
# ENG, theory: the place radius. The grid resolves no relief between two points closer than one north-south post
# spacing (W sampling theorem), so they stand on one place: a station's site, and a summit or a valley floor, are read
# within it, alike by learning and by the planner.
PLACE_M: Final = CELL_NS_M


def disc_cells(*, lonlat: F64, radius: float) -> tuple[Ints, Ints]:
    """The (row, column) of every DEM cell whose centre lies within the radius of a point.

    Args:
        lonlat: The point (lon, lat).
        radius: The radius, m.
    """
    col, row = to_cell(lon=lonlat[:1], lat=lonlat[1:])
    side = cell_sides(lat=lonlat.item(1))
    jj, ii = (_span(at=c.item(0), half=radius / s) for c, s in zip((col, row), side, strict=True))
    jj, ii = np.meshgrid(jj, ii)
    near = np.hypot((jj + 0.5 - col.item(0)) * side[0], (ii + 0.5 - row.item(0)) * side[1]) <= radius  # cell centres
    return ii[near], jj[near]


def cell_sides(*, lat: float) -> tuple[float, float]:
    """A DEM cell's east-west and north-south side at a latitude, m."""
    return (
        lon_scale(lat=np.asarray([lat])).item(0) * DEM_CELL_ARCSEC / ARCSEC_PER_DEG,
        CELL_NS_M,
    )


def _span(*, at: float, half: float) -> Ints:
    """The grid indices within half cells of a fractional position, one cell beyond each way."""
    lo, hi = int(at) - int(np.ceil(half)) - 1, int(at) + int(np.ceil(half)) + 1
    return np.arange(lo, hi + 1, dtype=np.intp)


def cell_grades(*, window: DemWindow, i: Ints, j: Ints, lat: F64 | float) -> F64:
    """The terrain grade of DEM cells by central differences on the DEM grid, %.

    Args:
        window: The loaded DEM window.
        i: The cells' rows.
        j: Their columns.
        lat: The latitude whose cell sides apply, deg, broadcast against the cells.

    Returns:
        The grade per cell; NaN where a neighbouring cell has no terrain.
    """
    sx = lon_scale(lat=np.asarray(lat, dtype=np.float64)) * DEM_CELL_ARCSEC / ARCSEC_PER_DEG
    gx = (window.cells(i=i, j=j + 1) - window.cells(i=i, j=j - 1)) / (2.0 * sx)
    gy = (window.cells(i=i - 1, j=j) - window.cells(i=i + 1, j=j)) / (2.0 * CELL_NS_M)
    return np.asarray(PERCENT * np.hypot(gx, gy), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class Sites:
    """The site measures of stations, one value per station each; NaN where a site's ground is not loaded."""

    steepest: F64  # the steepest grade of the ground within the site, %
    relief: F64  # how far the highest ground within the site rises above the station, m
    rock: F64  # the share of that ground steeper than any real run crosses, read only for a rocky crest

    def of(self, *, measure: SiteMeasure) -> F64:
        """One learned measure of every station."""
        if measure == SiteMeasure.STEEPEST:
            return self.steepest
        elif measure == SiteMeasure.RELIEF:
            return self.relief
        else:
            assert_never(measure)

    def at(self, *, keep: NDArray[np.bool_]) -> "Sites":
        """The sites of the stations a mask keeps, so a measure is only ever read where it is known."""
        return Sites(steepest=self.steepest[keep], relief=self.relief[keep], rock=self.rock[keep])

    def rocky_crest(self, *, eps: float) -> NDArray[np.bool_]:
        """Per station whether its site is a rocky crest: it holds rock and no ground of it rises above it beyond eps.

        Such ground falls away on every side, so a station there stands on a rock summit or a rocky crest (owner rule).

        Args:
            eps: The height tolerance, a rise the terrain heights cannot tell from none, m.
        """
        return np.asarray((self.rock > 0.0) & (self.relief <= eps), dtype=np.bool_)


def site_measures(*, window: DemWindow, lonlat: F64, z: F64, radius: float, rock_grade: float) -> Sites:
    """The site of each station: its steepest ground, the ground rising above it and its share of rock.

    A site is every DEM cell centre within the radius of the station's cell centre at its own latitude, so it never
    depends on the other stations; all are read over the one stencil that holds the widest.

    Args:
        window: The loaded DEM window.
        lonlat: (n, 2) stations.
        z: Their heights, m.
        radius: The site radius, m.
        rock_grade: The steepest grade a real run crosses, %.
    """
    col, row = to_cell(lon=lonlat[:, 0], lat=lonlat[:, 1])
    lat = lonlat[:, 1:2]  # (n, 1): each station's own latitude
    sx = lon_scale(lat=lat) * DEM_CELL_ARCSEC / ARCSEC_PER_DEG
    hx = int(np.ceil(radius / float(np.min(sx, initial=np.inf))))  # the narrowest cells reach farthest
    hy = int(np.ceil(radius / CELL_NS_M))
    di, dj = (a.ravel() for a in np.meshgrid(np.arange(-hy, hy + 1), np.arange(-hx, hx + 1), indexing="ij"))
    disc = np.hypot(dj[None, :] * sx, di[None, :] * CELL_NS_M) <= radius  # (n, cells): each station's own site
    i = np.floor(row).astype(np.intp)[:, None] + di[None, :]
    j = np.floor(col).astype(np.intp)[:, None] + dj[None, :]
    ground = window.cells(i=i, j=j)
    grade = cell_grades(window=window, i=i, j=j, lat=lat)
    known = np.all(np.isfinite(ground) | ~disc, axis=1) & np.all(np.isfinite(grade) | ~disc, axis=1)
    with np.errstate(invalid="ignore"):
        return Sites(
            steepest=np.where(known, np.max(np.where(disc, grade, -np.inf), axis=1), np.nan),
            relief=np.where(known, np.max(np.where(disc, ground, -np.inf), axis=1) - z, np.nan),
            rock=np.where(known, np.sum(disc & (grade > rock_grade), axis=1) / np.sum(disc, axis=1), np.nan),
        )


def site_feasible(*, sites: Sites, role: StationRole, rules: Rules) -> NDArray[np.bool_]:
    """Whether each site is known and lies within the support of the real station sites of its role: their maximum.

    Args:
        sites: The sites.
        role: Whether they are tops or bottoms.
        rules: The learned site tables.
    """
    ok = np.ones(sites.steepest.shape, dtype=np.bool_)
    for measure, q in rules.sites.tables[role].items():
        ok &= sites.of(measure=measure) <= q.values[-1]  # NaN, ground not loaded, compares False
    return ok


def site_log_commonness(*, sites: Sites, role: StationRole, rules: Rules) -> F64:
    """The log of how common each site is among real stations of its role, from the tails of its ranked measures.

    Args:
        sites: Feasible sites.
        role: Whether they are tops or bottoms.
        rules: The learned site tables.
    """
    tables = rules.sites.tables[role]
    total = np.zeros(sites.steepest.shape, dtype=np.float64)
    for measure in SITE_RANKED:
        x = sites.of(measure=measure)
        two_sided = measure in SITE_TWO_SIDED
        if two_sided:
            total += log_two_sided(x=x, q=tables[measure])
        elif not two_sided:
            total += log_upper(x=x, q=tables[measure])
        else:
            assert_never(two_sided)
    return total
