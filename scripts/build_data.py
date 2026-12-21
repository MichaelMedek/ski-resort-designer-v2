# Copyright (c) 2026 Michael Medek
"""Build the HF areas dataset from the alpinfans skimap PMTiles (laptop only, run by hand).

Every z14 feature is clipped to its exact tile box and its parts are stitched per feature id. An area holds every
feature whose own `area` attribute names it plus every feature alpinfans lists for it; features no area claims go
into unassigned grid cells. Every attribute and status is kept; polygon runs (no line) are skipped, and a polygon
lift fails the build. Every written file passes the planner's own validator, and the build fails on the quality gates.

    python scripts/build_data.py            # local build into data/hf with the quality figures
    python scripts/build_data.py --upload   # the owner publishes data/hf to Hugging Face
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
from itertools import pairwise, starmap
from pathlib import Path
from typing import BinaryIO, Final, Literal, TypedDict, assert_never, cast

import mapbox_vector_tile
import numpy as np
import requests
from huggingface_hub import HfApi
from pmtiles.reader import MmapSource, all_tiles
from sets import report

from skicore.areas import LIFT_FIELDS, NUMBER_FIELDS, RUN_FIELDS, base_id, validate
from skicore.constants import (
    BUILD_FRAGMENTED_MAX,
    BUILD_LIFT_LENGTH_MIN,
    COORD_DECIMALS,
    DEM_CELL_ARCSEC,
    DEM_HEIGHT,
    DEM_TIE_X_ARCSEC,
    DEM_TIE_Y_ARCSEC,
    DEM_WIDTH,
    HF_AREAS_REPO,
    METRES_PER_DEG,
    RETRIES,
    RETRY_BACKOFF_S,
    STITCH_TOL_M,
    UNASSIGNED_CELL_DEG,
)
from skicore.jsonvalue import Json, json_arr, json_num, json_nums, json_obj, json_rows, json_str, load_json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SRC = DATA / "src"
HF_DIR = DATA / "hf"
PASSED = DATA / "hf.passed"  # outside data/hf, so it is never published
AF = "https://explorer.alpinfans.com/"
AF_HEADERS = {"Origin": "https://explorer.alpinfans.com"}  # alpinfans answers CORS reads for its own origin
ZOOM = 14
LINE_MIN_POINTS: Final = 2  # a line needs two distinct positions
Box = tuple[float, float, float, float]  # w, s, e, n
Point = tuple[float, float]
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

Lift and run lines of every alpinfans ski area inside the EuroDEM Alps coverage, one GeoJSON per area, for the Ski \
Resort Designer v2. Built from the alpinfans skimap tiles, data version {version}, built {built} UTC.

- `index.json`: `[id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km]` per area, by downhill km.
- `areas/<id[0:2]>/<id>.geojson`: the area's lifts and runs with every alpinfans attribute.
- `unassigned.json` and `unassigned/<cell>.geojson`: lifts and runs that alpinfans assigns to no area, by grid cell.

Attribution: data © OpenStreetMap contributors, via OpenSkiMap and alpinfans, under the ODbL.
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


def coverage() -> Box:
    """The DEM coverage in degrees.

    Returns:
        The coverage (w, s, e, n).
    """
    w = DEM_TIE_X_ARCSEC / 3600.0
    n = DEM_TIE_Y_ARCSEC / 3600.0
    return w, n - DEM_HEIGHT * DEM_CELL_ARCSEC / 3600.0, w + DEM_WIDTH * DEM_CELL_ARCSEC / 3600.0, n


def inside(*, box: Box, within: Box) -> bool:
    """Whether a box lies inside another.

    Args:
        box: The inner box (w, s, e, n).
        within: The outer box (w, s, e, n).

    Returns:
        True when box lies inside within, edges included.
    """
    return within[0] <= box[0] and within[1] <= box[1] and box[2] <= within[2] and box[3] <= within[3]


def _get_json_once(*, url: str) -> Json:
    r = requests.get(url, headers=AF_HEADERS, timeout=60)
    r.raise_for_status()
    # The response body is a JSON document, and the parser only ever builds values of the Json shape.
    return cast("Json", r.json())


def get_json(*, url: str) -> Json:
    """A read from alpinfans with the bounded retry for external transient failures (3 attempts, linear backoff).

    Args:
        url: The alpinfans URL.

    Returns:
        The parsed document.
    """
    for attempt in range(RETRIES):
        try:
            return _get_json_once(url=url)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(RETRY_BACKOFF_S * (attempt + 1))
    return _get_json_once(url=url)


def download(*, url: str, path: Path) -> None:
    """One streamed GET, resumed from a partial file; the size must match the server's.

    Args:
        url: The file's URL.
        path: The local file.

    Raises:
        SystemExit: The local size differs from the server's.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    head = requests.head(url, headers=AF_HEADERS, timeout=60)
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
        with requests.get(url, headers={**AF_HEADERS, "Range": f"bytes={have}-"}, stream=True, timeout=180) as r:
            r.raise_for_status()
            with path.open("ab") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    if path.stat().st_size != total:
        msg = f"{path.name}: {path.stat().st_size} bytes, expected {total}"
        raise SystemExit(msg)


# --- tiles -> clipped pieces ---------------------------------------------------------------------------------------


def _segment(*, x0: float, y0: float, x1: float, y1: float, ext: float) -> tuple[float, float] | None:
    """The parameter interval of a segment inside the box [0, ext]^2 (Liang-Barsky).

    Returns:
        The interval (t0, t1), or None when the segment misses the box.
    """
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0), (dx, ext - x0), (-dy, y0), (dy, ext - y0)):
        if p == 0:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        elif p > 0:
            t1 = min(t1, t)
        else:
            msg = f"unreachable: a non-zero direction {p} is negative or positive"
            raise ValueError(msg)
        if t0 > t1:
            return None
    return t0, t1


def _clip(*, pts: list[Point], ext: float) -> list[list[Point]]:
    """Clip a polyline in tile units to the exact tile box [0, ext]^2.

    Returns:
        The pieces inside the box.
    """
    out: list[list[Point]] = []
    cur: list[Point] = []
    for (x0, y0), (x1, y1) in pairwise(pts):
        span = _segment(x0=x0, y0=y0, x1=x1, y1=y1, ext=ext)
        if span is None:
            if len(cur) >= LINE_MIN_POINTS:
                out.append(cur)
            cur = []
            continue
        t0, t1 = span
        a = (x0 + t0 * (x1 - x0), y0 + t0 * (y1 - y0))
        b = (x0 + t1 * (x1 - x0), y0 + t1 * (y1 - y0))
        if not cur or cur[-1] != a:
            if len(cur) >= LINE_MIN_POINTS:
                out.append(cur)
            cur = [a]
        cur.append(b)
        if t1 < 1.0:
            out.append(cur)
            cur = []
    if len(cur) >= LINE_MIN_POINTS:
        out.append(cur)
    return [c for c in out if len(set(c)) >= LINE_MIN_POINTS]


def _to_lonlat(*, line: list[Point], x: int, y: int, ext: float) -> list[Point]:
    """Tile units of tile (x, y) to lon/lat.

    Returns:
        The line in degrees.
    """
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
    """What the tile reading saw and how often it had to fill in an unpublished value."""

    tiles: int = 0
    polygon_runs: set[str] = field(default_factory=set)
    unpublished: Counter[str] = field(default_factory=Counter)  # tile pieces per attribute the tiles omit
    text_as_number: Counter[str] = field(default_factory=Counter)  # String fields the tiles encode as integers


def _unpublished(*, key: str) -> Json:
    """The value alpinfans publishes for one it has not: 0 for a number, an empty text for a text."""
    if key in NUMBER_FIELDS:
        return 0
    if key not in NUMBER_FIELDS:
        return ""
    msg = f"unreachable: {key} is a number field or not"
    raise ValueError(msg)


def attributes(*, props: dict[str, Json], kind: str, keys: tuple[str, ...], stats: TileStats) -> dict[str, Json]:
    """Every contract attribute of a tile feature, with the tiles' encoding undone.

    Declared String fields the tiles encode as integers become their text again; attributes the tiles omit are
    alpinfans' unpublished values.

    Returns:
        The attributes by contract key.

    Raises:
        SystemExit: A text field holds neither text nor an integer.
    """
    out: dict[str, Json] = {}
    for k in keys:
        if k not in props:
            stats.unpublished[f"{kind}.{k}"] += 1
            out[k] = _unpublished(key=k)
        elif k not in NUMBER_FIELDS and not isinstance(props[k], str):
            if isinstance(props[k], bool) or not isinstance(props[k], int):  # bool is an int subclass, never text
                msg = f"{kind} {props['id']}: {k} is {props[k]!r}"
                raise SystemExit(msg)
            stats.text_as_number[f"{kind}.{k}"] += 1
            out[k] = str(props[k])
        elif k in NUMBER_FIELDS or isinstance(props[k], str):
            out[k] = props[k]
        else:
            msg = f"unreachable: {kind} {k} is unpublished, a number as text or as published"
            raise ValueError(msg)
    return out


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
    if gtype in {"Polygon", "MultiPolygon"}:
        if kind == "run":
            return None
        msg = f"{kind} {fid}: a {gtype} lift breaks the source contract (a lift is a line)"
        raise SystemExit(msg)
    if gtype not in {"LineString", "MultiLineString"}:
        msg = f"{kind} {fid}: unexpected geometry {gtype}"
        raise SystemExit(msg)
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
    for layer, kind, keys in (("lifts", "lift", LIFT_FIELDS), ("runs", "run", RUN_FIELDS)):
        if layer not in tile:
            continue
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
                continue
            attrs = attributes(props=props, kind=kind, keys=keys, stats=stats)
            # By (kind, id, attributes): alpinfans ids are not unique, distinct features of either kind share them.
            key = (kind, json_str(value=attrs["id"], where=where), json.dumps(attrs, sort_keys=True))
            if key not in feats:
                feats[key] = Feature(kind=kind, props=attrs)
            for line in lines:
                for piece in _clip(pts=line, ext=ext):
                    feats[key].pieces.append(_to_lonlat(line=piece, x=x, y=y, ext=ext))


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
        for (z, x, y), data in every_tile(mmap_source(f)):
            if z != ZOOM or not (x_lo <= x <= x_hi and y_lo <= y <= y_hi):
                continue
            stats.tiles += 1
            # The decoder builds only dicts, lists, numbers and strings, so a tile is a value of the Json shape.
            tile = cast(
                "Json", mapbox_vector_tile.decode(gzip.decompress(data), default_options={"y_coord_down": True})
            )
            _tile_features(tile=json_obj(value=tile, where=f"tile {x}/{y}"), x=x, y=y, feats=feats, stats=stats)
    return feats, stats


# --- stitching -------------------------------------------------------------------------------------------------------


def _dist_m(a: Point, b: Point) -> float:
    kx = METRES_PER_DEG * math.cos(math.radians((a[1] + b[1]) / 2))
    return math.hypot((a[0] - b[0]) * kx, (a[1] - b[1]) * METRES_PER_DEG)


def _length_m(line: list[Point]) -> float:
    return sum(starmap(_dist_m, pairwise(line)))


def _joined(*, chain: list[Point], piece: list[Point]) -> list[Point] | None:
    """The chain grown by a piece that meets one of its ends within the tolerance, in either direction.

    Returns:
        The grown chain, or None when no end of the piece meets an end of the chain.
    """
    if _dist_m(chain[-1], piece[0]) <= STITCH_TOL_M:
        return [*chain, *piece[1:]]
    if _dist_m(chain[-1], piece[-1]) <= STITCH_TOL_M:
        return [*chain, *piece[::-1][1:]]
    if _dist_m(chain[0], piece[-1]) <= STITCH_TOL_M:
        return piece[:-1] + chain
    if _dist_m(chain[0], piece[0]) <= STITCH_TOL_M:
        return piece[::-1][:-1] + chain
    return None


def stitch(*, pieces: list[list[Point]]) -> list[list[Point]]:
    """Greedy endpoint chaining within the stitch tolerance; what stays apart is a genuine part.

    Args:
        pieces: The clipped pieces of one feature.

    Returns:
        The stitched parts, longest first.
    """
    todo = sorted(pieces, key=_length_m, reverse=True)
    parts: list[list[Point]] = []
    while todo:
        chain = todo.pop(0)
        grown = True
        while grown:
            grown = False
            for i, p in enumerate(todo):
                joined = _joined(chain=chain, piece=p)
                if joined is None:
                    continue
                chain = joined
                todo.pop(i)
                grown = True
                break
        parts.append(chain)
    return parts


def _rounded(line: list[Point]) -> list[list[float]]:
    out: list[list[float]] = []
    for lon, lat in line:
        p = [round(lon, COORD_DECIMALS), round(lat, COORD_DECIMALS)]
        if not out or out[-1] != p:
            out.append(p)
    return out


def geojson_features(*, feat: Feature) -> list[GeoFeature]:
    """The dataset features of one stitched tile feature.

    A run part is one LineString feature (`id#k` for genuine parts); a lift is one feature, MultiLineString when its
    mapped line has gaps, so its two stations stay the ends of the whole line.

    Args:
        feat: The tile feature.

    Returns:
        Its dataset features.

    Raises:
        ValueError: The kind is neither lift nor run.
    """
    parts = [p for p in (_rounded(x) for x in stitch(pieces=feat.pieces)) if len(p) >= LINE_MIN_POINTS]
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
    if feat.kind == "run":
        if len(parts) == 1:
            return [
                {"type": "Feature", "geometry": {"type": "LineString", "coordinates": parts[0]}, "properties": props}
            ]
        return [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": part},
                "properties": {**props, "id": f"{props['id']}#{k + 1}"},
            }
            for k, part in enumerate(parts)
        ]
    raise ValueError(feat.kind)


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

    Returns:
        Their union.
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
        return aid, load_json(text=path.read_text())

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(one, ids))


def listing_key(*, kind: str, props: dict[str, Json]) -> tuple[Json, ...]:
    """What an alpinfans area listing says about a feature; ids alone are not unique.

    A lift is listed by id, name, type and area, a run by id, name and difficulty.

    Args:
        kind: lift or run.
        props: The feature's attributes.

    Returns:
        The listing key.

    Raises:
        ValueError: The kind is neither lift nor run.
    """
    if kind == "lift":
        return ("lift", props["id"], props["name"], props["type"], props["area"])
    if kind == "run":
        return ("run", props["id"], props["name"], props["diff"])
    raise ValueError(kind)


def listed(*, area: Json) -> set[tuple[Json, ...]]:
    """The listing keys of every lift and run an alpinfans area file lists.

    Args:
        area: The area file.

    Returns:
        Its listing keys.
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

    Returns:
        The cell key.
    """
    return f"{math.floor(lonlat[0] / UNASSIGNED_CELL_DEG)}_{math.floor(lonlat[1] / UNASSIGNED_CELL_DEG)}"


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
    return g["coordinates"][0][0]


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


def assign(*, feats: dict[tuple[str, str, str], Feature], meta: dict[str, Json], cover: Box) -> Build:
    """Membership by each feature's own area attribute plus alpinfans' listed ids; unclaimed features by cell.

    Args:
        feats: The stitched tile features.
        meta: Each area's alpinfans file by area id.
        cover: The DEM coverage (w, s, e, n).

    Returns:
        The features of every area and cell.
    """
    claims: defaultdict[tuple[Json, ...], set[str]] = defaultdict(set)
    for aid, a in meta.items():
        for lk in listed(area=a):
            claims[lk].add(aid)
    areas: defaultdict[str, list[GeoFeature]] = defaultdict(list)
    cells: defaultdict[str, list[GeoFeature]] = defaultdict(list)
    lost: Counter[str] = Counter()
    for _, f in sorted(feats.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        out = geojson_features(feat=f)
        if not out:
            lost["degenerate line"] += 1
            continue
        mine = set(claims[listing_key(kind=f.kind, props=f.props)])
        area = json_str(value=f.props["area"], where=f"{f.kind} area")
        if area in meta:
            mine.add(area)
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
    return Build(areas=dict(areas), cells=dict(cells), report={"not written": dict(lost)})


# --- writing -------------------------------------------------------------------------------------------------------


def write_collection(*, path: Path, fid: str, name: str, box: tuple[float, ...], features: list[GeoFeature]) -> None:
    """Write one FeatureCollection after the planner's own validator passed it.

    Args:
        path: The target file.
        fid: The collection id.
        name: The collection name.
        box: Its bounding box (w, s, e, n).
        features: Its features.
    """
    doc: dict[str, object] = {
        "type": "FeatureCollection",
        "id": fid,
        "name": name,
        "bbox": [round(v, COORD_DECIMALS) for v in box],
    }
    doc["features"] = features
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    validate(geojson=load_json(text=text))  # exactly the bytes written
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def quality(*, feats: dict[tuple[str, str, str], Feature]) -> dict[str, float]:
    """Median stitched lift length / alpinfans length, and the share of lifts with more than one part.

    Args:
        feats: The stitched tile features.

    Returns:
        The quality figures by name.
    """
    ratios: list[float] = []
    parts: list[int] = []
    for f in feats.values():
        if f.kind != "lift":
            continue
        stitched = stitch(pieces=f.pieces)
        parts.append(len(stitched))
        length = json_num(value=f.props["length"], where="lift length")
        if length > 0:
            ratios.append(sum(_length_m(p) for p in stitched) / length)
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
    return [(names[a], names[b], k) for (a, b), k in pairs.most_common()]


def published_version() -> str | None:
    """The alpinfans version of the published dataset.

    Returns:
        The version, None before its first publication.
    """
    r = requests.get(f"https://huggingface.co/datasets/{HF_AREAS_REPO}/resolve/main/version.json", timeout=60)
    if r.status_code in {401, 404}:
        return None
    r.raise_for_status()
    doc = json_obj(value=cast("Json", r.json()), where="published version.json")
    return str(doc["alpinfans_version"])


def upload() -> None:
    """Publish data/hf; only a complete build that passed the quality gates is ever published.

    Raises:
        SystemExit: data/hf is not a complete build that passed the gates.
    """
    doc = json_obj(value=load_json(text=(HF_DIR / "version.json").read_text()), where="version.json")
    version = doc["alpinfans_version"]
    if not PASSED.exists() or PASSED.read_text() != version:
        msg = "data/hf is not a complete build that passed the quality gates; run the build first"
        raise SystemExit(msg)

    api = HfApi()
    api.create_repo(repo_id=HF_AREAS_REPO, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        repo_id=HF_AREAS_REPO,
        repo_type="dataset",
        folder_path=str(HF_DIR),
        delete_patterns=["areas/**", "unassigned/**"],
        commit_message="Rebuild from the alpinfans skimap tiles",
    )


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


def _write_areas(
    *, b: Build, meta: dict[str, Json], near: list[list[Json]], cover: Box
) -> tuple[list[list[Json]], dict[str, list[GeoFeature]]]:
    """Write every area that lies inside the coverage.

    Returns:
        The index rows, by downhill km, and the written features by area id.
    """
    index: list[list[Json]] = []
    written: dict[str, list[GeoFeature]] = {}
    by_id = {json_str(value=r[0], where="areas.json id"): r for r in near}
    for aid in sorted(meta):
        fs = _members(b=b, aid=aid)
        w, s, e, n = json_nums(value=json_obj(value=meta[aid], where=aid)["bbox"], where=f"{aid} bbox")
        box = _area_box(own=(w, s, e, n), fs=fs)
        if not inside(box=box, within=cover):
            continue
        r = by_id[aid]
        name = json_str(value=r[1], where=f"{aid} name")
        write_collection(path=HF_DIR / "areas" / aid[:2] / f"{aid}.geojson", fid=aid, name=name, box=box, features=fs)
        rounded: list[Json] = [round(v, COORD_DECIMALS) for v in box]
        index.append([aid, r[1], r[2], r[4], r[5], rounded, r[10], r[8]])
        written[aid] = fs
    index.sort(key=lambda row: (-json_num(value=row[7], where="downhill km"), str(row[0])))
    return index, written


def _write_cells(*, b: Build) -> list[list[Json]]:
    """Write every unassigned cell.

    Returns:
        The unassigned.json rows.
    """
    cells: list[list[Json]] = []
    for key, fs in sorted(b.cells.items()):
        box = extent(features=fs)
        write_collection(
            path=HF_DIR / "unassigned" / f"{key}.geojson", fid=f"cell:{key}", name="", box=box, features=fs
        )
        rounded: list[Json] = [round(v, COORD_DECIMALS) for v in box]
        cells.append([key, rounded])
    return cells


def _gated_features(*, tiles: Path, cover: Box) -> dict[tuple[str, str, str], Feature]:
    """Read the tiles and report them; nothing goes on when the quality gates are missed.

    Returns:
        The stitched tile features.

    Raises:
        SystemExit: A quality gate is missed.
    """
    feats, stats = read_tiles(path=tiles, box=cover)
    report(line=f"{stats.tiles} tiles, {len(feats)} line features, {len(stats.polygon_runs)} polygon runs skipped")
    report(line=f"unpublished attributes (tile pieces): {dict(stats.unpublished)}")
    report(line=f"text fields encoded as integers (tile pieces): {dict(stats.text_as_number)}")
    q = quality(feats=feats)
    report(line=json.dumps(q))
    if q["length_ratio_median"] < BUILD_LIFT_LENGTH_MIN or q["fragmented_share"] > BUILD_FRAGMENTED_MAX:
        msg = f"quality gates missed, nothing written: {q}"
        raise SystemExit(msg)
    return feats


def build(*, force: bool) -> None:
    """Build data/hf from the current alpinfans version and mark it as passed.

    Args:
        force: Rebuild although this alpinfans version is published.

    Raises:
        SystemExit: The version is already published and force is not set.
    """
    version = str(json_obj(value=get_json(url=f"{AF}data/version.json"), where="alpinfans version.json")["v"])
    if version == published_version() and not force:
        msg = f"alpinfans {version} is already published; pass --force to rebuild"
        raise SystemExit(msg)
    cover = coverage()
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
    PASSED.unlink(missing_ok=True)
    b = assign(feats=feats, meta=meta, cover=cover)
    for stale in ("areas", "unassigned"):  # this build's own output, rewritten completely
        if (HF_DIR / stale).exists():
            shutil.rmtree(HF_DIR / stale)
    HF_DIR.mkdir(parents=True, exist_ok=True)
    index, written = _write_areas(b=b, meta=meta, near=near, cover=cover)
    cells = _write_cells(b=b)
    built = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    (HF_DIR / "index.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")))
    (HF_DIR / "unassigned.json").write_text(json.dumps(cells, separators=(",", ":")))
    (HF_DIR / "version.json").write_text(
        json.dumps({"alpinfans_version": version, "built_utc": built, "n_areas": len(index)})
    )
    (HF_DIR / "README.md").write_text(CARD.format(version=version, built=built))
    names = {json_str(value=r[0], where="areas.json id"): json_str(value=r[1], where="areas.json name") for r in near}
    shared = overlaps(areas=written, names=names)
    report(line=f"{len(index)} areas, {len(cells)} unassigned cells; not written: {b.report['not written']}")
    report(line=f"{len(shared)} area pairs share base feature ids; the largest: {shared[:10]}")
    PASSED.write_text(version)  # the build is complete and passed its gates


def main() -> None:
    """Build data/hf, or publish it with --upload."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild although this alpinfans version is published")
    ap.add_argument("--upload", action="store_true", help="publish data/hf to Hugging Face (the owner runs this)")
    args = ap.parse_args(namespace=Args())
    if args.upload:
        upload()
        return
    build(force=args.force)


if __name__ == "__main__":
    main()
