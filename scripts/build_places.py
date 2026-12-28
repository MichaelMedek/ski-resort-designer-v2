# Copyright (c) 2026 Michael Medek
"""The dataset's place layer: every named peak, saddle, col, ridge, valley, hut, lake and locality of OSM extracts.

The extracts are Geofabrik's, downloaded by the owner; every area's terrain window must lie inside their polygons.
Each point gets its EuroDEM elevation, and an area holds every point inside its terrain window.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, assert_never

import numpy as np
import osmium

from skicore.areas import PLACE_ROW
from skicore.constants import COORD_DECIMALS, PLACE_TAGS, WINDOW_MARGIN_DEG
from skicore.geo import F64, points_in_polygon
from skicore.jsonvalue import Json
from skicore.kinds import PlaceKind
from skicore.terrain import Bounds, elevation
from skicore.terrain_file import cache_path, read_window

GEOFABRIK: Final = "https://download.geofabrik.de/"
# The Geofabrik extracts whose polygons together hold the land of every cell of the terrain's coverage, and so the
# terrain window of every area of the dataset, the smallest set that does: the Alpine countries and regions, those of
# the Jura, the Vosges, the Black Forest and the Dinarides, the French regions the coverage reaches west of them and
# Corsica, Italy whole (its regions leave out San Marino), Czechia and Slovakia at the coverage's northern and eastern
# edges. The coverage's open sea lies in no extract and holds no landscape.
EXTRACTS: Final = (
    "europe/austria",
    "europe/bosnia-herzegovina",
    "europe/croatia",
    "europe/czech-republic",
    "europe/france/alsace",
    "europe/france/bourgogne",
    "europe/france/champagne-ardenne",
    "europe/france/corse",
    "europe/france/franche-comte",
    "europe/france/languedoc-roussillon",
    "europe/france/lorraine",
    "europe/france/provence-alpes-cote-d-azur",
    "europe/france/rhone-alpes",
    "europe/germany/baden-wuerttemberg",
    "europe/germany/bayern",
    "europe/hungary",
    "europe/italy",
    "europe/liechtenstein",
    "europe/slovakia",
    "europe/slovenia",
    "europe/switzerland",
)
ELE_DECIMALS: Final = 1  # a decimetre: bilinear sampling interpolates the whole metres of the EuroDEM
Box = tuple[float, float, float, float]


def extract_file(*, folder: Path, region: str) -> Path:
    """Where the build reads one extract: <name>-latest.osm.pbf in the extract folder."""
    return folder / f"{region.rsplit('/', 1)[-1]}-latest.osm.pbf"


def poly_file(*, folder: Path, region: str) -> Path:
    """Where the build reads one extract's polygon: <name>.poly in the extract folder."""
    return folder / f"{region.rsplit('/', 1)[-1]}.poly"


def download_commands(*, folder: Path) -> list[str]:
    """The commands that download every extract and its polygon."""
    pbf = [f"curl -L -o {extract_file(folder=folder, region=r)} {GEOFABRIK}{r}-latest.osm.pbf" for r in EXTRACTS]
    return pbf + [f"curl -L -o {poly_file(folder=folder, region=r)} {GEOFABRIK}{r}.poly" for r in EXTRACTS]


@dataclass(frozen=True)
class OsmPlace:
    """One named point of an extract, before its elevation."""

    name: str
    kind: PlaceKind
    lon: float
    lat: float


def place_kind(*, tags: osmium.osm.TagList) -> PlaceKind | None:
    """The kind of a feature: that of the first place tag it carries, None for no place."""
    return next((kind for key, values, kind in PLACE_TAGS if key in tags and tags[key] in values), None)


def _named(*, tags: osmium.osm.TagList) -> str | None:
    """The feature's name, None when it has none or only a blank one."""
    if "name" not in tags:
        return None
    elif "name" in tags:
        return tags["name"].strip() or None
    else:
        msg = "unreachable: a feature is named or not"
        raise ValueError(msg)


def way_point(*, lonlat: F64) -> F64:
    """Where a way puts its name: its vertex nearest the mean of its vertices, a point on the line or the ring."""
    out: F64 = lonlat[int(np.argmin(np.hypot(*(lonlat - lonlat.mean(axis=0)).T)))]
    return out


@dataclass(frozen=True, eq=False)
class _Way:
    name: str
    kind: PlaceKind
    refs: tuple[int, ...]


def _place_ways(*, path: Path) -> list[_Way]:
    """Every named way of a place kind, with its node ids; the C++ filter passes named ways alone to Python."""
    named = osmium.FileProcessor(str(path), osmium.osm.WAY).with_filter(osmium.filter.KeyFilter("name"))
    out = []
    for w in (x for x in named if isinstance(x, osmium.osm.Way)):
        kind, name = place_kind(tags=w.tags), _named(tags=w.tags)
        if kind is not None and name is not None and len(w.nodes) > 0:
            out.append(_Way(name=name, kind=kind, refs=tuple(r.ref for r in w.nodes)))
        elif not (kind is not None and name is not None and len(w.nodes) > 0):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
    return out


def _named_nodes(*, path: Path) -> list[OsmPlace]:
    """Every named node of a place kind at its location."""
    named = osmium.FileProcessor(str(path), osmium.osm.NODE).with_filter(osmium.filter.KeyFilter("name"))
    out = []
    for n in (x for x in named if isinstance(x, osmium.osm.Node)):
        kind, name = place_kind(tags=n.tags), _named(tags=n.tags)
        if kind is not None and name is not None and n.location.valid():
            out.append(OsmPlace(name=name, kind=kind, lon=n.location.lon, lat=n.location.lat))
        elif not (kind is not None and name is not None and n.location.valid()):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
    return out


def _locations(*, path: Path, wanted: osmium.IdTracker) -> dict[int, tuple[float, float]]:
    """The location of every wanted node; the C++ id filter passes them alone to Python."""
    held = osmium.FileProcessor(str(path), osmium.osm.NODE).with_filter(wanted.id_filter())
    return {
        n.id: (n.location.lon, n.location.lat) for n in held if isinstance(n, osmium.osm.Node) and n.location.valid()
    }


def extract_places(*, path: Path) -> Iterator[OsmPlace]:
    """Every named place of one extract: its nodes, then its ways at their point; a way the extract cuts is none."""
    ways = _place_ways(path=path)
    wanted = osmium.IdTracker()
    for w in ways:
        for ref in w.refs:
            wanted.add_node(ref)
    where = _locations(path=path, wanted=wanted)
    yield from _named_nodes(path=path)
    for w in ways:
        if all(r in where for r in w.refs):
            lon, lat = way_point(lonlat=np.asarray([where[r] for r in w.refs], dtype=np.float64))
            yield OsmPlace(name=w.name, kind=w.kind, lon=float(lon), lat=float(lat))
        elif not (all(r in where for r in w.refs)):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)


def osm_places(*, paths: list[Path]) -> list[OsmPlace]:
    """Every named place of the extracts, each once by name, kind and position: neighbouring extracts overlap."""
    seen: dict[tuple[str, PlaceKind, float, float], OsmPlace] = {}
    for path in paths:
        for p in extract_places(path=path):
            seen.setdefault((p.name, p.kind, round(p.lon, COORD_DECIMALS), round(p.lat, COORD_DECIMALS)), p)
    return list(seen.values())


def read_poly(*, path: Path) -> list[F64]:
    """The outer rings of a Geofabrik polygon file; a ring whose name starts with "!" is a hole and is dropped."""
    rings: list[F64] = []
    ring: list[tuple[float, float]] = []
    hole = False
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        fields = line.split()
        if fields == ["END"] and ring:
            if not hole:
                rings.append(np.asarray(ring, dtype=np.float64))
            elif hole:
                pass  # a hole of the extract, which no place inside it lies in
            else:
                assert_never(hole)
            ring = []
        elif len(fields) == 1 and fields != ["END"]:
            hole = fields[0].startswith("!")
        elif len(fields) == len(("lon", "lat")):
            ring.append((float(fields[0]), float(fields[1])))
        elif fields in ([], ["END"]):
            pass  # a blank line, or the END after a ring or of the file
        else:
            msg = f"unreachable: a polygon file line is a ring name, a point, END or blank, not {line!r}"
            raise ValueError(msg)
    return rings


def inside_rings(*, lon: F64, lat: F64, rings: list[F64]) -> F64:
    """Whether each point lies inside any of the rings (even-odd rule), as 1.0 or 0.0."""
    points = np.column_stack((lon, lat))
    inside = np.zeros(lon.shape, dtype=np.bool_)
    for r in rings:
        inside |= points_in_polygon(points_xy=points, polygon_xy=r)
    return inside.astype(np.float64)


def covered(*, box: Box, rings: list[F64]) -> bool:
    """Whether an area's terrain window lies inside the extracts' polygons: its corners, edge midpoints and centre."""
    w, s, e, n = box
    m = WINDOW_MARGIN_DEG
    xs, ys = np.meshgrid([w - m, (w + e) / 2, e + m], [s - m, (s + n) / 2, n + m])
    return bool(np.all(inside_rings(lon=xs.ravel(), lat=ys.ravel(), rings=rings)))


@dataclass(frozen=True, eq=False)
class PlaceLayer:
    """Every place with a terrain height: its rows as the dataset writes them, and its positions."""

    rows: list[list[Json]]
    lon: F64
    lat: F64
    rings: list[F64]  # the outer rings of every extract's polygon


def place_layer(*, places: list[OsmPlace], cover: Box, rings: list[F64]) -> PlaceLayer:
    """The places inside the DEM coverage with their EuroDEM elevation; one without terrain beneath it is none.

    Args:
        places: The extracts' places.
        cover: The DEM coverage (w, s, e, n).
        rings: The outer rings of the extracts' polygons.
    """
    w, s, e, n = cover
    inside = [p for p in places if w <= p.lon <= e and s <= p.lat <= n]
    lon = np.asarray([p.lon for p in inside], dtype=np.float64)
    lat = np.asarray([p.lat for p in inside], dtype=np.float64)
    window = read_window(
        path=cache_path(),
        bounds=Bounds(west=float(lon.min()), south=float(lat.min()), east=float(lon.max()), north=float(lat.max())),
    )
    ele = elevation(window=window, lon=lon, lat=lat)
    keep = np.isfinite(ele)
    rows: list[list[Json]] = [
        [p.name, p.kind.value, round(p.lon, COORD_DECIMALS), round(p.lat, COORD_DECIMALS), round(z, ELE_DECIMALS)]
        for p, z, k in zip(inside, ele.tolist(), keep.tolist(), strict=True)
        if k
    ]
    assert all(len(r) == len(PLACE_ROW) for r in rows)
    return PlaceLayer(rows=rows, lon=lon[keep], lat=lat[keep], rings=rings)


def area_places(*, layer: PlaceLayer, box: Box, where: str) -> list[Json]:
    """The rows of the places inside an area's terrain window: its bounding box plus the resort window margin.

    Raises:
        SystemExit: The window reaches beyond every extract, whose places it would then miss.
    """
    inside = covered(box=box, rings=layer.rings)
    if not inside:
        msg = f"{where}: its terrain window reaches beyond the OpenStreetMap extracts {list(EXTRACTS)}"
        raise SystemExit(msg)
    elif inside:
        w, s, e, n = box
        m = WINDOW_MARGIN_DEG
        held = (layer.lon >= w - m) & (layer.lon <= e + m) & (layer.lat >= s - m) & (layer.lat <= n + m)
        return [layer.rows[k] for k in np.flatnonzero(held).tolist()]
    else:
        assert_never(inside)
