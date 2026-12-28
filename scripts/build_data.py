# Copyright (c) 2026 Michael Medek
"""Build the HF areas dataset from the alpinfans skimap PMTiles; invalid files and failed quality gates fail the build.

Features are clipped to their z14 tile box and stitched per id with every attribute; an area gets alpinfans' members and
the unclaimed features of its real network, the rest go unassigned. Polygon runs are skipped, polygon lifts fail.
"""

import argparse
import concurrent.futures
import datetime as dt
import gzip
import json
import math
import shutil
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Final, Literal, TypedDict, assert_never, cast

import mapbox_vector_tile
import numpy as np
import requests
from build_landscape import cell_key as grid_key
from build_landscape import (
    cell_of,
    collect,
    coverage_cells,
    extract_cells,
    report_lines,
    uncovered,
    window_cells,
    write_landscape,
)
from build_places import (
    EXTRACTS,
    PlaceLayer,
    area_places,
    download_commands,
    extract_file,
    osm_places,
    place_layer,
    poly_file,
    read_poly,
)
from clip import LINE_MIN_POINTS, Point, clip
from huggingface_hub import HfApi
from numpy.typing import NDArray
from pmtiles.reader import MmapSource, all_tiles
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sets import HF_DIR, ROOT, inside, report

from skicore.areas import LIFT_FIELDS, NUMBER_FIELDS, RUN_FIELDS, AreaData, base_id, importable, validate
from skicore.constants import (
    BUILD_FRAGMENTED_MAX,
    BUILD_LIFT_LENGTH_MIN,
    COORD_DECIMALS,
    DEM_DOWNLOAD_TIMEOUT_S,
    HF_AREAS_REPO,
    RETRIES,
    RETRY_BACKOFF_S,
    STITCH_TOL_M,
    UNASSIGNED_ID_PREFIX,
)
from skicore.geo import F64, frame_for, pair_distance
from skicore.jsonvalue import Json, json_arr, json_num, json_nums, json_obj, json_rows, json_str, load_json
from skicore.loading import lift_stations
from skicore.places import sphere_xyz
from skicore.polyline import points_to_polyline
from skicore.rules import load_rules
from skicore.terrain import coverage

DATA = ROOT / "data"
SRC = DATA / "src"
PASSED = DATA / "hf.passed"  # outside data/hf, so it is never published
OSM_DIR = SRC / "osm"  # the Geofabrik extracts and their polygons, downloaded by the owner
AF = "https://explorer.alpinfans.com/"
AF_HEADERS = {"Origin": "https://explorer.alpinfans.com"}  # alpinfans answers CORS reads for its own origin
ZOOM = 14
REQUEST_TIMEOUT_S: Final = 60.0  # CHOICE architecture: one alpinfans or HF read, or a HEAD before a download
CHUNK_BYTES: Final = 1 << 20  # CHOICE architecture: the chunk a streamed download writes at once
Box = tuple[float, float, float, float]  # w, s, e, n
# The dataset card; a backslash joins source lines, so every sentence of the published card is one physical line.
CARD = """---
license: odbl
pretty_name: alpinfans ski areas (Alps)
viewer: false
tags:
- geojson
- ski
- openstreetmap
---

# alpinfans ski areas (Alps)

The alpinfans data plus the extracted OpenStreetMap place names and landscape: the lift and run lines of every \
alpinfans ski area inside the EuroDEM Alps coverage, the named terrain points around it, one GeoJSON per area, and \
the forest and standing water around them, one file per grid cell, for the Ski Resort Designer v2. \
Built from the alpinfans skimap tiles, data version {version}, and the Geofabrik OpenStreetMap extracts {extracts}, \
built {built} UTC.

- `index.json`: `[id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km]` per area with a name and an operating \
lift or confirmed downhill piste the Ski Resort Designer designs with, by downhill km.
- `areas/<id[0:2]>/<id>.geojson`: the area's lifts and runs with every alpinfans attribute as published, null where \
the tiles omit one, and its `places`: \
`[name, kind, lon, lat, ele]` for every named peak, saddle, col, ridge, valley, hut, lake and locality of \
OpenStreetMap \
inside the area's bounding box plus 0.05°, with its EuroDEM elevation.
- `unassigned.json` and `unassigned/<cell>.geojson`: lifts and runs that belong to no area, by grid cell.
- `landscape.json` and `landscape/<cell>.json`: `[cell, [w, s, e, n]]` per quarter-degree cell of the EuroDEM \
coverage (a cell of open sea holds an empty forest and no water), and per cell `{{cell, bbox, forest, water}}`: \
`forest` the OpenStreetMap forest and wood (`landuse=forest`, `natural=wood`) and `water` its standing water \
(`natural=water` as a lake, reservoir or pond, or of unpublished kind), each as a base64, zlib-deflated bit mask of \
one arc second, rows north to south, bits most significant first.

An area holds every feature alpinfans assigns it, plus every unassigned operating lift and confirmed downhill piste of \
its real network: one whose end lies within the learned merge distance of a run line or lift station of the area, \
directly or through other such features. A feature that joins nothing stays unassigned.

Attribution: data © OpenStreetMap contributors, via OpenSkiMap and alpinfans and, for the places and the landscape, \
via Geofabrik, under the ODbL; elevations © EuroGeographics (EuroDEM).
"""

# The pmtiles reader is unannotated: a memory-mapped byte reader, and every tile as ((z, x, y), gzipped bytes).
ByteReader = Callable[[int, int], bytes]
mmap_source = cast("Callable[[BinaryIO], ByteReader]", MmapSource)
every_tile = cast("Callable[[ByteReader], Iterator[tuple[tuple[int, int, int], bytes]]]", all_tiles)


class LineGeometry(TypedDict):
    """A GeoJSON LineString."""

    type: Literal["LineString"]
    coordinates: list[list[float]]


class MultiLineGeometry(TypedDict):
    """A GeoJSON MultiLineString."""

    type: Literal["MultiLineString"]
    coordinates: list[list[list[float]]]


class GeoFeature(TypedDict):
    """One dataset feature: a line and every contract attribute."""

    type: Literal["Feature"]
    geometry: LineGeometry | MultiLineGeometry
    properties: dict[str, Json]


class Args(argparse.Namespace):
    """The command line."""

    force: bool
    upload: bool


def dem_box() -> Box:
    """The DEM coverage in degrees as a (w, s, e, n) box."""
    b = coverage()
    return b.west, b.south, b.east, b.north


def _get_json_once(*, url: str) -> Json:
    r = requests.get(url, headers=AF_HEADERS, timeout=REQUEST_TIMEOUT_S)
    r.raise_for_status()
    # The response body is a JSON document, and the parser only ever builds values of the Json shape.
    return cast("Json", r.json())


def get_json(*, url: str) -> Json:
    """A read from alpinfans with the bounded retry for external transient failures: RETRIES retries, linear backoff.

    The first attempt and its RETRIES retries make RETRIES + 1 attempts; retry k waits RETRY_BACKOFF_S * k first.

    Args:
        url: The alpinfans URL.
    """
    for retry in range(1, RETRIES + 1):
        try:
            return _get_json_once(url=url)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(RETRY_BACKOFF_S * retry)
    return _get_json_once(url=url)  # the last retry: its failure reaches the caller


def download(*, url: str, path: Path) -> None:
    """One streamed GET, resumed from a partial file; the size must match the server's.

    Args:
        url: The file's URL.
        path: The local file.

    Raises:
        SystemExit: The local size differs from the server's.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, headers=AF_HEADERS, timeout=REQUEST_TIMEOUT_S)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    if path.exists():
        have = path.stat().st_size
    elif not path.exists():
        have = 0
    else:
        msg = "unreachable: a partial file exists or not"
        raise ValueError(msg)
    if have < total:
        with requests.get(
            url, headers={**AF_HEADERS, "Range": f"bytes={have}-"}, stream=True, timeout=DEM_DOWNLOAD_TIMEOUT_S
        ) as r:
            r.raise_for_status()
            with path.open("ab") as f:
                for chunk in r.iter_content(chunk_size=CHUNK_BYTES):
                    f.write(chunk)
    elif not (have < total):
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)
    complete = path.stat().st_size == total
    if not complete:
        msg = f"{path.name}: {path.stat().st_size} bytes, expected {total}"
        raise SystemExit(msg)
    elif complete:
        return
    else:
        assert_never(complete)


# --- tiles -> clipped pieces ---------------------------------------------------------------------------------------


def _to_lonlat(*, line: list[Point], x: int, y: int, ext: float) -> list[Point]:
    """Tile units of tile (x, y) to lon/lat."""
    n = 2.0**ZOOM
    out: list[Point] = []
    for px, py in line:
        lon = (x + px / ext) / n * 360.0 - 180.0
        lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + py / ext) / n))))
        out.append((lon, lat))
    return out


@dataclass
class Feature:
    """One tile feature's contract attributes and its clipped pieces from every tile."""

    kind: str
    props: dict[str, Json]
    pieces: list[list[Point]] = field(default_factory=list)


@dataclass
class TileStats:
    """What the tile reading saw: the contract attributes the tiles omit and the texts they encode as integers."""

    tiles: int = 0
    polygon_runs: set[str] = field(default_factory=set)
    omitted: Counter[str] = field(default_factory=Counter)  # tile pieces per contract attribute the tiles omit
    text_as_number: Counter[str] = field(default_factory=Counter)  # String fields the tiles encode as integers


def attributes(*, props: dict[str, Json], kind: str, keys: tuple[str, ...], stats: TileStats) -> dict[str, Json]:
    """Every attribute of a tile feature as the source publishes it, with the tiles' encoding undone.

    Declared String fields the tiles encode as integers become their text again; a contract attribute the tiles omit
    is null, never an invented value, and every other attribute is copied unchanged.

    Returns:
        The attributes by key.

    Raises:
        SystemExit: A text field holds neither text nor an integer.
    """
    out: dict[str, Json] = {}
    for k, v in props.items():
        text = k in keys and k not in NUMBER_FIELDS
        if not text or isinstance(v, str):
            out[k] = v
        elif isinstance(v, bool) or not isinstance(v, int):  # bool is an int subclass, never text
            msg = f"{kind} {props['id']}: {k} is {v!r}"
            raise SystemExit(msg)
        elif isinstance(v, int):
            stats.text_as_number[f"{kind}.{k}"] += 1
            out[k] = str(v)
        else:
            assert_never(v)
    omitted = [k for k in keys if k not in props]
    stats.omitted.update(f"{kind}.{k}" for k in omitted)
    return out | dict.fromkeys(omitted)


def tile_lines(*, geometry: dict[str, Json], kind: str, fid: Json, where: str) -> list[list[Point]] | None:
    """The lines of a tile feature in tile units.

    A polygon run (a piste area) has no line and is the one allowed exclusion; a lift is always a line.

    Args:
        geometry: The tile feature's geometry.
        kind: lift or run.
        fid: The feature id, for the message.
        where: Where the feature sits, for the message.

    Returns:
        The lines, or None for a polygon run.

    Raises:
        SystemExit: A polygon lift, or a geometry that is neither a line nor a polygon.
    """
    gtype = json_str(value=geometry["type"], where=where)
    if gtype in {"Polygon", "MultiPolygon"} and kind == "run":
        return None
    elif gtype in {"Polygon", "MultiPolygon"}:
        msg = f"{kind} {fid}: a {gtype} lift breaks the source contract (a lift is a line)"
        raise SystemExit(msg)
    elif gtype not in {"LineString", "MultiLineString"}:
        msg = f"{kind} {fid}: unexpected geometry {gtype}"
        raise SystemExit(msg)
    elif gtype in {"LineString", "MultiLineString"}:
        return _line_rows(geometry=geometry, gtype=gtype, where=where)
    else:
        msg = f"unreachable: geometry {gtype} is a polygon, a line or neither"
        raise ValueError(msg)


def _line_rows(*, geometry: dict[str, Json], gtype: str, where: str) -> list[list[Point]]:
    """The lines of a LineString or MultiLineString geometry in tile units."""
    coords = json_arr(value=geometry["coordinates"], where=where)
    if gtype == "LineString":
        lines = [coords]
    elif gtype == "MultiLineString":
        lines = [json_arr(value=c, where=where) for c in coords]
    else:
        msg = f"unreachable: geometry {gtype} is a line or several"
        raise ValueError(msg)
    return [[(a, b) for a, b in json_rows(value=line, where=where)] for line in lines]


def _tile_features(
    *, tile: dict[str, Json], x: int, y: int, feats: dict[tuple[str, str, str], Feature], stats: TileStats
) -> None:
    layers = (("lifts", "lift", LIFT_FIELDS), ("runs", "run", RUN_FIELDS))
    for layer, kind, keys in ((layer, kind, keys) for layer, kind, keys in layers if layer in tile):
        where = f"tile {x}/{y} {layer}"
        content = json_obj(value=tile[layer], where=where)
        ext = json_num(value=content["extent"], where=where)
        for item in json_arr(value=content["features"], where=where):
            ft = json_obj(value=item, where=where)
            props = json_obj(value=ft["properties"], where=where)
            lines = tile_lines(
                geometry=json_obj(value=ft["geometry"], where=where), kind=kind, fid=props["id"], where=where
            )
            if lines is None:
                stats.polygon_runs.add(str(props["id"]))
            elif isinstance(lines, list):
                attrs = attributes(props=props, kind=kind, keys=keys, stats=stats)
                # By (kind, id, attributes): alpinfans ids are not unique, distinct features of either kind share them.
                key = (kind, json_str(value=attrs["id"], where=where), json.dumps(attrs, sort_keys=True))
                if key not in feats:
                    feats[key] = Feature(kind=kind, props=attrs)
                elif not (key not in feats):
                    pass  # the other case leaves everything as it is
                else:
                    msg = "unreachable: the condition holds or not"
                    raise ValueError(msg)
                feats[key].pieces.extend(
                    _to_lonlat(line=piece, x=x, y=y, ext=ext) for line in lines for piece in clip(pts=line, ext=ext)
                )
            else:
                assert_never(lines)


def read_tiles(
    *, path: Path, box: tuple[float, float, float, float]
) -> tuple[dict[tuple[str, str, str], Feature], TileStats]:
    """All lift and run pieces of the z14 tiles that touch the box, clipped to their tile.

    Args:
        path: The skimap PMTiles file.
        box: The box (w, s, e, n) in degrees.

    Returns:
        The features by (kind, id, attributes), and what the reading saw.
    """
    n = 2**ZOOM
    x_lo = int((box[0] + 180.0) / 360.0 * n)
    x_hi = int((box[2] + 180.0) / 360.0 * n)
    y_lo = int((1.0 - math.asinh(math.tan(math.radians(box[3]))) / math.pi) / 2.0 * n)
    y_hi = int((1.0 - math.asinh(math.tan(math.radians(box[1]))) / math.pi) / 2.0 * n)
    feats: dict[tuple[str, str, str], Feature] = {}
    stats = TileStats()
    with path.open("rb") as f:
        tiles = every_tile(mmap_source(f))
        for x, y, data in (
            (x, y, data) for (z, x, y), data in tiles if z == ZOOM and x_lo <= x <= x_hi and y_lo <= y <= y_hi
        ):
            stats.tiles += 1
            # The decoder builds only dicts, lists, numbers and strings, so a tile is a value of the Json shape.
            tile = cast(
                "Json", mapbox_vector_tile.decode(gzip.decompress(data), default_options={"y_coord_down": True})
            )
            _tile_features(tile=json_obj(value=tile, where=f"tile {x}/{y}"), x=x, y=y, feats=feats, stats=stats)
    return feats, stats


# --- stitching -------------------------------------------------------------------------------------------------------


def _dist_m(*, a: Point, b: Point) -> float:
    return float(pair_distance(a=np.asarray([a], dtype=np.float64), b=np.asarray([b], dtype=np.float64)).item(0))


def _length_m(*, line: list[Point]) -> float:
    xy = np.asarray(line, dtype=np.float64)
    return float(np.sum(pair_distance(a=xy[:-1], b=xy[1:])))


def _joined(*, chain: list[Point], piece: list[Point]) -> list[Point] | None:
    """The chain grown by a piece that meets one of its ends within the tolerance, in either direction.

    Returns:
        The grown chain, or None when no end of the piece meets an end of the chain.
    """
    if _dist_m(a=chain[-1], b=piece[0]) <= STITCH_TOL_M:
        return [*chain, *piece[1:]]
    elif _dist_m(a=chain[-1], b=piece[-1]) <= STITCH_TOL_M:
        return [*chain, *piece[::-1][1:]]
    elif _dist_m(a=chain[0], b=piece[-1]) <= STITCH_TOL_M:
        return piece[:-1] + chain
    elif _dist_m(a=chain[0], b=piece[0]) <= STITCH_TOL_M:
        return piece[::-1][:-1] + chain
    elif not _dist_m(a=chain[0], b=piece[0]) <= STITCH_TOL_M:
        return None
    else:
        msg = "unreachable: an end of the piece meets an end of the chain or none does"
        raise ValueError(msg)


def stitch(*, pieces: list[list[Point]]) -> list[list[Point]]:
    """Greedy endpoint chaining within the stitch tolerance; what stays apart is a genuine part.

    Args:
        pieces: The clipped pieces of one feature.

    Returns:
        The stitched parts, longest first.
    """
    todo = sorted(pieces, key=lambda p: _length_m(line=p), reverse=True)
    parts: list[list[Point]] = []
    while todo:
        chain = todo.pop(0)
        grown = True
        while grown:
            # The first piece, in order, that joins the chain; the scan stops there.
            joins = enumerate(_joined(chain=chain, piece=p) for p in todo)
            hit = next(((i, joined) for i, joined in joins if joined is not None), None)
            if hit is None:
                grown = False
            elif isinstance(hit, tuple):
                chain = hit[1]
                todo.pop(hit[0])
                grown = True
            else:
                assert_never(hit)
        parts.append(chain)
    return parts


def _rounded(*, line: list[Point]) -> list[list[float]]:
    out: list[list[float]] = []
    for lon, lat in line:
        p = [round(lon, COORD_DECIMALS), round(lat, COORD_DECIMALS)]
        if not out or out[-1] != p:
            out.append(p)
        elif not (not out or out[-1] != p):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
    return out


def geojson_features(*, feat: Feature) -> list[GeoFeature]:
    """The dataset features of one stitched tile feature.

    A run part is one LineString feature (`id#k` for genuine parts); a lift is one feature, MultiLineString when its
    mapped line has gaps, so its two stations stay the ends of the whole line.

    Args:
        feat: The tile feature.

    Raises:
        ValueError: The kind is neither lift nor run.
    """
    parts = [p for p in (_rounded(line=x) for x in stitch(pieces=feat.pieces)) if len(p) >= LINE_MIN_POINTS]
    props: dict[str, Json] = {"kind": feat.kind, **feat.props}
    if feat.kind == "lift":
        geom: LineGeometry | MultiLineGeometry
        if len(parts) == 1:
            geom = {"type": "LineString", "coordinates": parts[0]}
        elif len(parts) != 1:
            geom = {"type": "MultiLineString", "coordinates": parts}
        else:
            msg = "unreachable: a lift has one part or not"
            raise ValueError(msg)
        return [{"type": "Feature", "geometry": geom, "properties": props}]
    elif feat.kind == "run" and len(parts) == 1:
        return [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": parts[0]}, "properties": props}]
    elif feat.kind == "run":
        return [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": part},
                "properties": {**props, "id": f"{props['id']}#{k + 1}"},
            }
            for k, part in enumerate(parts)
        ]
    elif feat.kind not in {"lift", "run"}:
        raise ValueError(feat.kind)
    else:
        msg = f"unreachable: kind {feat.kind} is a lift, a run or neither"
        raise ValueError(msg)


def extent(*, features: list[GeoFeature]) -> Box:
    """The bounding box of the features' lines.

    Args:
        features: Dataset features.

    Returns:
        Their box (w, s, e, n).
    """
    pts: list[list[float]] = []
    for f in features:
        g = f["geometry"]
        if g["type"] == "LineString":
            pts += g["coordinates"]
        elif g["type"] == "MultiLineString":
            pts += [p for part in g["coordinates"] for p in part]
        else:
            assert_never(g)
    a = np.asarray(pts, dtype=np.float64)
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())


def union(*, a: Box, b: Box) -> Box:
    """The box around two boxes.

    Args:
        a: One box (w, s, e, n).
        b: The other box.
    """
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


# --- membership ----------------------------------------------------------------------------------------------------


def area_files(*, version: str, ids: list[str]) -> dict[str, Json]:
    """The alpinfans file of every area (cached locally): its bbox and the feature ids it lists.

    Args:
        version: The alpinfans data version.
        ids: The area ids.

    Returns:
        Each area's file by area id.
    """
    folder = SRC / "af" / version / "area"
    folder.mkdir(parents=True, exist_ok=True)

    def one(aid: str) -> tuple[str, Json]:
        path = folder / f"{aid}.json"
        if not path.exists():
            path.write_text(json.dumps(get_json(url=f"{AF}data/{version}/area/{aid}.json")))
        elif path.exists():
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
        return aid, load_json(text=path.read_text())

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(one, ids))


def listing_key(*, kind: str, props: dict[str, Json]) -> tuple[Json, ...]:
    """What an alpinfans area listing says about a feature; ids alone are not unique.

    A lift is listed by id, name, type and area, a run by id, name and difficulty.

    Args:
        kind: lift or run.
        props: The feature's attributes.

    Raises:
        ValueError: The kind is neither lift nor run.
    """
    if kind == "lift":
        return ("lift", props["id"], props["name"], props["type"], props["area"])
    elif kind == "run":
        return ("run", props["id"], props["name"], props["diff"])
    elif kind not in {"lift", "run"}:
        raise ValueError(kind)
    else:
        msg = f"unreachable: kind {kind} is a lift, a run or neither"
        raise ValueError(msg)


def listed(*, area: Json) -> set[tuple[Json, ...]]:
    """The listing keys of every lift and run an alpinfans area file lists.

    Args:
        area: The area file.
    """
    a = json_obj(value=area, where="area file")
    lifts = {
        listing_key(kind="lift", props=json_obj(value=x, where="area lift"))
        for x in json_arr(value=a["lifts"], where="area lifts")
    }
    runs: set[tuple[Json, ...]] = set()
    for item in json_arr(value=a["runs"], where="area runs"):
        r = json_obj(value=item, where="area run")
        runs |= {
            listing_key(kind="run", props={"id": i, "name": r["name"], "diff": r["diff"]})
            for i in json_arr(value=r["ids"], where="area run ids")
        }
    return lifts | runs


@dataclass
class Build:
    """The features of every area and unassigned cell, and what was not written."""

    areas: dict[str, list[GeoFeature]]  # area id -> features
    cells: dict[str, list[GeoFeature]]  # unassigned cell key -> features
    report: dict[str, dict[str, int]]


def cell_key(*, lonlat: list[float]) -> str:
    """The unassigned grid cell of a position.

    Args:
        lonlat: The position [lon, lat].
    """
    return grid_key(cell=cell_of(lon=lonlat[0], lat=lonlat[1]))


def first_point(*, feature: GeoFeature) -> list[float]:
    """The first position of a feature's line.

    Args:
        feature: A dataset feature.

    Returns:
        Its first position [lon, lat].
    """
    g = feature["geometry"]
    if g["type"] == "LineString":
        return g["coordinates"][0]
    elif g["type"] == "MultiLineString":
        return g["coordinates"][0][0]
    else:
        assert_never(g)


def _unassigned(
    *, out: list[GeoFeature], cover: Box, cells: defaultdict[str, list[GeoFeature]], lost: Counter[str]
) -> None:
    """File the features of one unassigned tile feature under their cell, or count them lost beyond the coverage."""
    covered = inside(box=extent(features=out), within=cover)
    if covered:
        cells[cell_key(lonlat=first_point(feature=out[0]))].extend(out)
    elif not covered:
        lost["unassigned beyond the coverage"] += 1
    else:
        assert_never(covered)


def _claims(*, meta: dict[str, Json]) -> defaultdict[tuple[Json, ...], set[str]]:
    """The areas whose alpinfans file lists each listing key."""
    claims: defaultdict[tuple[Json, ...], set[str]] = defaultdict(set)
    for aid, a in meta.items():
        for lk in listed(area=a):
            claims[lk].add(aid)
    return claims


def assign(*, feats: dict[tuple[str, str, str], Feature], meta: dict[str, Json], cover: Box) -> Build:
    """Membership by each feature's own area attribute plus alpinfans' listed ids; unclaimed features by cell.

    Args:
        feats: The stitched tile features.
        meta: Each area's alpinfans file by area id.
        cover: The DEM coverage (w, s, e, n).

    Returns:
        The features of every area and cell.
    """
    claims = _claims(meta=meta)
    areas: defaultdict[str, list[GeoFeature]] = defaultdict(list)
    cells: defaultdict[str, list[GeoFeature]] = defaultdict(list)
    lost: Counter[str] = Counter()
    for _, f in sorted(feats.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        out = geojson_features(feat=f)
        if out:
            mine = set(claims[listing_key(kind=f.kind, props=f.props)])
            area = json_str(value=f.props["area"], where=f"{f.kind} area")
            if area in meta:
                mine.add(area)
            elif area not in meta:
                pass  # the other case leaves everything as it is
            else:
                msg = "unreachable: the condition holds or not"
                raise ValueError(msg)
            if mine:
                for aid in sorted(mine):
                    areas[aid].extend(out)
            elif not area:
                _unassigned(out=out, cover=cover, cells=cells, lost=lost)
            elif area:
                lost["area outside the coverage"] += 1
            else:
                msg = f"unreachable: a {f.kind} is claimed, unassigned or of an area beyond the coverage"
                raise ValueError(msg)
        elif not out:
            lost["degenerate line"] += 1
        else:
            msg = "unreachable: a feature has lines or not"
            raise ValueError(msg)
    return Build(areas=dict(areas), cells=dict(cells), report={"not written": dict(lost)})


# --- the real network of an area -----------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Net:
    """The features the planner designs with: each one's ends, its reach and the areas holding it.

    A run reaches along its whole line, a lift only at its two stations; an end is a run's first or last point or a
    lift station. Features are told apart by id and geometry, as alpinfans ids are not unique.
    """

    features: list[GeoFeature]
    ends: list[F64]  # (2, 2) lon, lat per feature
    reach: list[F64]  # (n, 2) lon, lat per feature
    is_run: list[bool]
    areas: list[frozenset[str]]  # the areas holding it; none for an unassigned feature


def _feature_key(*, feature: GeoFeature) -> str:
    return json.dumps([feature["properties"]["id"], feature["geometry"]], separators=(",", ":"))


def _network_part(*, feature: GeoFeature) -> tuple[F64, F64, bool] | None:
    """A feature's ends, reach and whether it is a run, where the planner designs with it; None for any other."""
    doc = {"type": "FeatureCollection", "id": "f", "name": "", "bbox": list(extent(features=[feature])), "places": []}
    doc["features"] = [feature]
    a = importable(area=validate(geojson=load_json(text=json.dumps(doc))))
    if a.runs:
        line = a.runs[0].lonlat
        return line[[0, -1]], line, True
    elif a.lifts:
        stations = lift_stations(lift=a.lifts[0])
        return stations, stations, False
    elif not a.lifts:
        return None
    else:
        msg = "unreachable: a feature is a designed run, a designed lift or neither"
        raise ValueError(msg)


def _net(*, b: Build) -> _Net:
    """Every network feature of the build once, with the areas that hold it."""
    owners: dict[str, set[str]] = defaultdict(set)
    found: dict[str, GeoFeature] = {}
    for aid, fs in b.areas.items():
        for f in fs:
            key = _feature_key(feature=f)
            owners[key].add(aid)
            found[key] = f
    for fs in b.cells.values():
        for f in fs:
            found.setdefault(_feature_key(feature=f), f)
    net = _Net(features=[], ends=[], reach=[], is_run=[], areas=[])
    for key, f in found.items():
        part = _network_part(feature=f)
        if part is not None:
            net.features.append(f)
            net.ends.append(part[0])
            net.reach.append(part[1])
            net.is_run.append(part[2])
            net.areas.append(frozenset(owners[key]))
        elif part is None:
            pass  # the other case leaves everything as it is
        else:
            assert_never(part)
    return net


def _reach_points(*, net: _Net, step: float) -> tuple[F64, NDArray[np.intp]]:
    """Points along every reach no farther apart than the step, with the feature each lies on."""
    pts: list[F64] = []
    owner: list[NDArray[np.intp]] = []
    for k, (line, run) in enumerate(zip(net.reach, net.is_run, strict=True)):
        if run:
            seg = pair_distance(a=line[:-1], b=line[1:])
            n = np.maximum(np.ceil(seg / step).astype(np.intp), 1)
            t = np.concatenate([np.arange(m) / m for m in n.tolist()])
            i = np.repeat(np.arange(len(seg)), n)
            dense = np.vstack([line[i] + t[:, None] * (line[i + 1] - line[i]), line[-1:]])
        elif not run:
            dense = line
        else:
            assert_never(run)
        pts.append(dense)
        owner.append(np.full(len(dense), k, dtype=np.intp))
    return np.vstack(pts), np.concatenate(owner)


def _gap(*, net: _Net, i: int, j: int) -> float:
    """The plane distance from the nearer end of feature i to the reach of feature j."""
    reach = net.reach[j]
    frame = frame_for(lonlat=np.vstack([reach, net.ends[i]]))
    ends = frame.xy_of(lonlat=net.ends[i])
    if net.is_run[j]:
        return float(np.amin(points_to_polyline(points_xy=ends, line_xy=frame.xy_of(lonlat=reach))[0]))
    if not net.is_run[j]:
        return float(np.amin(pair_distance(a=np.repeat(net.ends[i], 2, axis=0), b=np.tile(reach, (2, 1)))))
    msg = "unreachable: a reach is a run's line or a lift's stations"
    raise ValueError(msg)


def _joins(*, net: _Net, merge_m: float) -> list[tuple[int, int]]:
    """Every pair of network features, one of them unassigned, where an end of one lies within merge_m of the other.

    Merge distance is how far apart real ends are still one node, so such a feature continues the other's network.
    The points along each reach only find the candidates; the exact distance decides, so their spacing changes nothing.
    """
    step = merge_m / 2
    pts, owner = _reach_points(net=net, step=step)
    tree = cKDTree(sphere_xyz(lonlat=pts))
    ends = np.vstack(net.ends)
    end_owner = np.repeat(np.arange(len(net.ends)), 2)
    # A reach point lies within half a step of every point of its line, and a chord is never longer than the plane
    # distance by more than a step at these lengths, so this radius finds every candidate.
    near = cast("list[list[int]]", list(tree.query_ball_point(sphere_xyz(lonlat=ends), r=merge_m + step)))
    loose = np.asarray([not a for a in net.areas], dtype=np.bool_)
    pairs = {
        (int(end_owner[e]), int(owner[q]))
        for e, hits in enumerate(near)
        for q in hits
        if owner[q] != end_owner[e] and (loose[end_owner[e]] or loose[owner[q]])
    }
    return sorted((i, j) for i, j in pairs if _gap(net=net, i=i, j=j) <= merge_m)


def attach_unassigned(*, b: Build, merge_m: float) -> tuple[Build, dict[str, list[GeoFeature]]]:
    """Give each area the unassigned features of its real network, and keep every other one unassigned.

    A feature joins via a chain of unassigned network features, each end within merge_m of the next one's run line or
    lift station (the rule that makes real ends one node); only geometry decides, never a box.

    Args:
        b: The build with alpinfans' own membership.
        merge_m: The learned merge distance, m.

    Returns:
        The build with the attached features moved into their areas, and the attached features by area id.
    """
    net = _net(b=b)
    n = len(net.features)
    pairs = _joins(net=net, merge_m=merge_m)
    loose = [not a for a in net.areas]
    inner = [(i, j) for i, j in pairs if loose[i] and loose[j]]
    graph = csr_array((np.ones(len(inner)), ([i for i, _ in inner], [j for _, j in inner])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    reached: defaultdict[int, set[str]] = defaultdict(set)
    # Each join of an unassigned feature to an area's feature, either way round: the chain it starts reaches that area.
    edges = [(i, j) for i, j in pairs if loose[i] and not loose[j]] + [
        (j, i) for i, j in pairs if loose[j] and not loose[i]
    ]
    for free, member in edges:
        reached[int(label[free])] |= net.areas[member]
    joining = [k for k in range(n) if loose[k] and reached[int(label[k])]]
    attached: defaultdict[str, list[GeoFeature]] = defaultdict(list)
    for k in joining:
        for aid in sorted(reached[int(label[k])]):
            attached[aid].append(net.features[k])
    moved = {_feature_key(feature=net.features[k]) for k in joining}
    areas = dict(b.areas)
    for aid, fs in attached.items():
        areas[aid] = [*_members(b=b, aid=aid), *fs]
    cells = {
        key: kept for key, fs in b.cells.items() if (kept := [f for f in fs if _feature_key(feature=f) not in moved])
    }
    return Build(areas=areas, cells=cells, report=b.report), dict(attached)


# --- writing -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Content:
    """What a collection holds: its lift and run features, and the rows of its place layer."""

    features: list[GeoFeature]
    places: list[Json]


def write_collection(*, path: Path, fid: str, name: str, box: tuple[float, ...], content: Content) -> AreaData:
    """Write one FeatureCollection after the planner's own validator passed it.

    Args:
        path: The target file.
        fid: The collection id.
        name: The collection name.
        box: Its bounding box (w, s, e, n).
        content: Its features and its place rows.

    Returns:
        The collection as the planner validates it.
    """
    doc: dict[str, object] = {
        "type": "FeatureCollection",
        "id": fid,
        "name": name,
        "bbox": [round(v, COORD_DECIMALS) for v in box],
    }
    doc["features"] = content.features
    doc["places"] = content.places
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    data = validate(geojson=load_json(text=text))  # exactly the bytes written
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return data


def searchable(*, area: AreaData) -> bool:
    """Whether a search offers the area: it has a name and the planner designs with one of its lifts or runs.

    Args:
        area: A written area.

    Returns:
        Whether the index lists it.
    """
    used = importable(area=area)
    return bool(area.name.strip()) and bool(used.lifts or used.runs)


def quality(*, feats: dict[tuple[str, str, str], Feature]) -> dict[str, float]:
    """Median stitched lift length / alpinfans length, and the share of lifts with more than one part.

    Args:
        feats: The stitched tile features.
    """
    ratios: list[float] = []
    parts: list[int] = []
    for f in (x for x in feats.values() if x.kind == "lift"):
        stitched = stitch(pieces=f.pieces)
        parts.append(len(stitched))
        length = json_num(value=f.props["length"], where="lift length")
        if length > 0:
            ratios.append(sum(_length_m(line=p) for p in stitched) / length)
        elif not (length > 0):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
    r = np.asarray(ratios, dtype=np.float64)
    return {
        "lifts": len(parts),
        "length_ratio_p10": float(np.percentile(r, 10)),
        "length_ratio_median": float(np.median(r)),
        "length_ratio_p90": float(np.percentile(r, 90)),
        "fragmented_share": float(np.mean(np.asarray(parts, dtype=np.int64) > 1)),
    }


def overlaps(*, areas: dict[str, list[GeoFeature]], names: dict[str, str]) -> list[tuple[str, str, int]]:
    """Area pairs that share base feature ids (umbrella areas), with the shared count.

    Args:
        areas: The written features by area id.
        names: The area names by area id.

    Returns:
        (name, name, shared count), most shared first.
    """
    owners: defaultdict[str, set[str]] = defaultdict(set)
    for aid, fs in areas.items():
        for f in fs:
            owners[base_id(source_id=json_str(value=f["properties"]["id"], where="feature id"))].add(aid)
    pairs: Counter[tuple[str, str]] = Counter()
    for own in owners.values():
        for a in own:
            for b in own:
                if a < b:
                    pairs[a, b] += 1
                elif not (a < b):
                    pass  # the other case leaves everything as it is
                else:
                    msg = "unreachable: the condition holds or not"
                    raise ValueError(msg)
    return [(names[a], names[b], k) for (a, b), k in pairs.most_common()]


def published_version() -> str | None:
    """The alpinfans version of the published dataset.

    Returns:
        The version, None before its first publication.
    """
    r = requests.get(
        f"https://huggingface.co/datasets/{HF_AREAS_REPO}/resolve/main/version.json", timeout=REQUEST_TIMEOUT_S
    )
    if r.status_code in {401, 404}:
        return None
    elif r.status_code not in {401, 404}:
        r.raise_for_status()
        doc = json_obj(value=cast("Json", r.json()), where="published version.json")
        return str(doc["alpinfans_version"])
    else:
        msg = "unreachable: the dataset is published or not"
        raise ValueError(msg)


def upload() -> None:
    """Publish data/hf; only a complete build that passed the quality gates is ever published.

    Raises:
        SystemExit: data/hf is not a complete build that passed the gates.
    """
    doc = json_obj(value=load_json(text=(HF_DIR / "version.json").read_text()), where="version.json")
    version = doc["alpinfans_version"]
    passed = PASSED.exists() and PASSED.read_text() == version
    if not passed:
        msg = "data/hf is not a complete build that passed the quality gates; run the build first"
        raise SystemExit(msg)
    elif passed:
        api = HfApi()
        api.create_repo(repo_id=HF_AREAS_REPO, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            repo_id=HF_AREAS_REPO,
            repo_type="dataset",
            folder_path=str(HF_DIR),
            delete_patterns=["areas/**", "unassigned/**", "landscape/**"],
            commit_message="Rebuild from the alpinfans skimap tiles",
        )
    else:
        assert_never(passed)


def _members(*, b: Build, aid: str) -> list[GeoFeature]:
    """The features of one area; an area without lift or run lines is written empty."""
    if aid in b.areas:
        return b.areas[aid]
    if aid not in b.areas:
        return []
    msg = f"unreachable: area {aid} has features or not"
    raise ValueError(msg)


def _area_box(*, own: Box, fs: list[GeoFeature]) -> Box:
    """An area's box: its own alpinfans box grown to hold every one of its features."""
    if fs:
        return union(a=own, b=extent(features=fs))
    if not fs:
        return own
    msg = "unreachable: an area has features or not"
    raise ValueError(msg)


@dataclass(frozen=True)
class Written:
    """The areas a build wrote: the index rows a search offers, every written area's features and the unlisted names."""

    index: list[list[Json]]  # by downhill km
    features: dict[str, list[GeoFeature]]
    unlisted: list[str]  # the names of the written areas a search does not offer


def _write_areas(*, b: Build, meta: dict[str, Json], near: list[list[Json]], cover: Box, layer: PlaceLayer) -> Written:
    """Write every area that lies inside the coverage; the index lists those a search offers.

    Returns:
        The index rows, the written features and the unlisted area names.
    """
    index: list[list[Json]] = []
    written: dict[str, list[GeoFeature]] = {}
    unlisted: list[str] = []
    by_id = {json_str(value=r[0], where="areas.json id"): r for r in near}
    for aid in sorted(meta):
        fs = _members(b=b, aid=aid)
        own = json_nums(value=json_obj(value=meta[aid], where=aid)["bbox"], where=f"{aid} bbox")
        box = _area_box(own=(own[0], own[1], own[2], own[3]), fs=fs)
        covered = inside(box=box, within=cover)
        if covered:
            r = by_id[aid]
            name = json_str(value=r[1], where=f"{aid} name")
            content = Content(features=fs, places=area_places(layer=layer, box=box, where=f"{aid} {name}"))
            offered = searchable(
                area=write_collection(
                    path=HF_DIR / "areas" / aid[:2] / f"{aid}.geojson", fid=aid, name=name, box=box, content=content
                )
            )
            rounded: list[Json] = [round(v, COORD_DECIMALS) for v in box]
            if offered:
                index.append([aid, r[1], r[2], r[4], r[5], rounded, r[10], r[8]])
            elif not offered:
                unlisted.append(name)
            else:
                assert_never(offered)
            written[aid] = fs
        elif not covered:
            continue
        else:
            assert_never(covered)
    index.sort(key=lambda row: (-json_num(value=row[7], where="downhill km"), str(row[0])))
    return Written(index=index, features=written, unlisted=sorted(unlisted))


def _write_cells(*, b: Build) -> list[list[Json]]:
    """Write every unassigned cell."""
    cells: list[list[Json]] = []
    for key, fs in sorted(b.cells.items()):
        box = extent(features=fs)
        write_collection(
            path=HF_DIR / "unassigned" / f"{key}.geojson",
            fid=f"{UNASSIGNED_ID_PREFIX}{key}",
            name="",
            box=box,
            content=Content(features=fs, places=[]),  # a cell belongs to no resort, whose terrain window holds places
        )
        rounded: list[Json] = [round(v, COORD_DECIMALS) for v in box]
        cells.append([key, rounded])
    return cells


def _gated_features(*, tiles: Path, cover: Box) -> dict[tuple[str, str, str], Feature]:
    """Read the tiles and report them; nothing goes on when the quality gates are missed.

    Raises:
        SystemExit: A quality gate is missed.
    """
    feats, stats = read_tiles(path=tiles, box=cover)
    report(line=f"{stats.tiles} tiles, {len(feats)} line features, {len(stats.polygon_runs)} polygon runs skipped")
    report(line=f"contract attributes the tiles omit, written as null (tile pieces): {dict(stats.omitted)}")
    report(line=f"text fields encoded as integers (tile pieces): {dict(stats.text_as_number)}")
    q = quality(feats=feats)
    report(line=json.dumps(q))
    missed = q["length_ratio_median"] < BUILD_LIFT_LENGTH_MIN or q["fragmented_share"] > BUILD_FRAGMENTED_MAX
    if missed:
        msg = f"quality gates missed, nothing written: {q}"
        raise SystemExit(msg)
    elif not missed:
        return feats
    else:
        assert_never(missed)


def network_build(*, feats: dict[tuple[str, str, str], Feature], meta: dict[str, Json], cover: Box) -> Build:
    """The membership alpinfans gives, with every unclaimed feature of an area's real network given to that area.

    Args:
        feats: The stitched tile features.
        meta: Each area's alpinfans file by area id.
        cover: The DEM coverage (w, s, e, n).

    Returns:
        The features of every area and cell.
    """
    merge_m = load_rules(text=(ROOT / "rules.json").read_text(encoding="utf-8")).hubs.merge_m
    b, attached = attach_unassigned(b=assign(feats=feats, meta=meta, cover=cover), merge_m=merge_m)
    report(line=f"{sum(map(len, attached.values()))} unassigned features join the network of {len(attached)} areas")
    return b


def build(*, force: bool) -> None:
    """Build data/hf from the current alpinfans version and mark it as passed.

    Args:
        force: Rebuild although this alpinfans version is published.

    Raises:
        SystemExit: The version is already published and force is not set.
    """
    version = str(json_obj(value=get_json(url=f"{AF}data/version.json"), where="alpinfans version.json")["v"])
    blocked = version == published_version() and not force
    if blocked:
        msg = f"alpinfans {version} is already published; pass --force to rebuild"
        raise SystemExit(msg)
    elif not blocked:
        _build_version(version=version)
    else:
        assert_never(blocked)


def _build_version(*, version: str) -> None:
    """Build data/hf from one alpinfans version and mark it as passed."""
    cover = dem_box()
    tiles = SRC / f"skimap-{version}.pmtiles"
    download(url=f"{AF}tiles/skimap-{version}.pmtiles", path=tiles)
    rows = [
        json_arr(value=r, where="areas.json")
        for r in json_arr(value=get_json(url=f"{AF}data/{version}/areas.json"), where="areas.json")
    ]
    near = [
        r
        for r in rows
        if cover[0] <= json_num(value=r[4], where="areas.json lng") <= cover[2]
        and cover[1] <= json_num(value=r[5], where="areas.json lat") <= cover[3]
    ]
    meta = area_files(version=version, ids=[json_str(value=r[0], where="areas.json id") for r in near])
    report(line=f"alpinfans {version}: {len(near)} areas with their point in the coverage")
    feats = _gated_features(tiles=tiles, cover=cover)
    layer = _place_layer(cover=cover)
    PASSED.unlink(missing_ok=True)
    b = network_build(feats=feats, meta=meta, cover=cover)
    for stale in (d for d in ("areas", "unassigned", "landscape") if (HF_DIR / d).exists()):
        shutil.rmtree(HF_DIR / stale)  # this build's own output, rewritten completely
    HF_DIR.mkdir(parents=True, exist_ok=True)
    w = _write_areas(b=b, meta=meta, near=near, cover=cover, layer=layer)
    cells = _write_cells(b=b)
    landscape(index=w.index, rings=layer.rings)
    built = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    (HF_DIR / "index.json").write_text(json.dumps(w.index, ensure_ascii=False, separators=(",", ":")))
    (HF_DIR / "unassigned.json").write_text(json.dumps(cells, separators=(",", ":")))
    (HF_DIR / "version.json").write_text(
        json.dumps({"alpinfans_version": version, "built_utc": built, "n_areas": len(w.index)})
    )
    (HF_DIR / "README.md").write_text(
        CARD.format(version=version, built=built, extracts=", ".join(r.rsplit("/", 1)[-1] for r in EXTRACTS))
    )
    names = {json_str(value=r[0], where="areas.json id"): json_str(value=r[1], where="areas.json name") for r in near}
    shared = overlaps(areas=w.features, names=names)
    report(line=f"{len(w.index)} areas, {len(cells)} unassigned cells; not written: {b.report['not written']}")
    report(line=f"{len(shared)} area pairs share base feature ids; the largest: {shared[:10]}")
    named = [x for x in w.unlisted if x.strip()]
    report(line=f"unlisted in the index: {len(w.unlisted) - len(named)} unnamed areas and {len(named)} named areas")
    report(line=f"named areas the planner designs nothing with: {json.dumps(named, ensure_ascii=False)}")
    PASSED.write_text(version)  # the build is complete and passed its gates


def _place_layer(*, cover: Box) -> PlaceLayer:
    """The place layer of the OpenStreetMap extracts the owner downloaded.

    Raises:
        SystemExit: An extract or its polygon is missing.
    """
    files = [f(folder=OSM_DIR, region=r) for r in EXTRACTS for f in (extract_file, poly_file)]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        msg = f"OpenStreetMap extracts are missing: {missing}; download them first:\n" + "\n".join(
            download_commands(folder=OSM_DIR)
        )
        raise SystemExit(msg)
    elif not missing:
        rings = [ring for r in EXTRACTS for ring in read_poly(path=poly_file(folder=OSM_DIR, region=r))]
        places = osm_places(paths=[extract_file(folder=OSM_DIR, region=r) for r in EXTRACTS])
        layer = place_layer(places=places, cover=cover, rings=rings)
        report(line=f"{len(layer.rows)} named places with terrain from {len(EXTRACTS)} OpenStreetMap extracts")
        return layer
    else:
        msg = "unreachable: some extract is missing or none is"
        raise ValueError(msg)


def landscape(*, index: list[list[Json]], rings: list[F64]) -> None:
    """Write the landscape cell of every cell of the terrain's coverage, and report them.

    Args:
        index: The index rows, [id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km].
        rings: The outer rings of the extracts' polygons.

    Raises:
        SystemExit: A cell holds land beyond the extracts, whose landscape it would then miss.
    """
    boxes = {json_str(value=r[0], where="index id"): json_nums(value=r[5], where="index bbox") for r in index}
    wanted = coverage_cells()
    beyond = uncovered(cells=wanted, rings=rings)
    if beyond:
        msg = f"landscape cells {beyond} hold land beyond the OpenStreetMap extracts {list(EXTRACTS)}"
        raise SystemExit(msg)
    elif not beyond:
        jobs = [
            (
                extract_file(folder=OSM_DIR, region=r),
                extract_cells(rings=read_poly(path=poly_file(folder=OSM_DIR, region=r)), wanted=wanted),
            )
            for r in EXTRACTS
        ]
        land = collect(jobs=jobs, wanted=wanted, done=lambda name: report(line=f"landscape: {name} read"))
        reports = write_landscape(land=land, out=HF_DIR)
        votes: defaultdict[tuple[int, int], Counter[str]] = defaultdict(Counter)
        for r in index:
            for c in window_cells(boxes=[boxes[json_str(value=r[0], where="index id")]]):
                votes[c][json_str(value=r[2], where="index cc")] += 1
        country = {c: _majority(votes=votes[c]) for c in wanted}
        for line in report_lines(reports=reports, country=country, stats=land.stats):
            report(line=line)
    else:
        msg = "unreachable: some cell reaches beyond the extracts or none does"
        raise ValueError(msg)


def _majority(*, votes: Counter[str]) -> str:
    """The country most resorts touching a cell lie in, first by code on a tie; a cell no resort touches has none."""
    if not votes:
        return "no resort"
    elif votes:
        return min(votes, key=lambda cc: (-votes[cc], cc))
    else:
        msg = "unreachable: a cell has votes or none"
        raise ValueError(msg)


def main() -> None:
    """Build data/hf, or publish it with --upload."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild although this alpinfans version is published")
    ap.add_argument("--upload", action="store_true", help="publish data/hf to Hugging Face (the owner runs this)")
    args = ap.parse_args(namespace=Args())
    if args.upload:
        upload()
    elif not args.upload:
        build(force=args.force)
    else:
        assert_never(args.upload)


if __name__ == "__main__":
    main()
elif __name__ != "__main__":
    pass  # the other case leaves everything as it is
else:
    msg = "unreachable: the condition holds or not"
    raise ValueError(msg)
