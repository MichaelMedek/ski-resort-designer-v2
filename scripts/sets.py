# Copyright (c) 2026 Michael Medek
"""The reproducible learning and validation sets, read from the local dataset build (the files HF publishes).

Sets are separated by feature identity, (kind, base id), never by area id: sub-areas of learning domains share
features with other areas.
"""

import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from skicore.areas import AreaData, base_id, importable, validate
from skicore.constants import (
    LEARN_BBOX,
    LEARN_CENTRE_LAT,
    LEARN_CENTRE_LON,
    LEARN_COUNTRIES,
    LEARN_MIN_KM,
    LEARN_N_RESORTS,
    LEARN_UMBRELLA_NAMES,
    LEARN_UNTAKEN_MIN,
    VALID_BBOX,
    VALID_COUNTRIES,
    VALID_KM,
    VALID_MIN_LIFTS,
    VALID_N_RESORTS,
)
from skicore.jsonvalue import Json, json_arr, json_int, json_num, json_nums, json_obj, json_str, load_json

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = ROOT / "data" / "hf"
OUTPUT = ROOT / "output"
SELECTION_RULE = (
    "descending downhill km; country AT/CH/FR/IT/DE/SI; centre 5.5-16.5 E, 44-48.2 N; >= 25 km; bbox inside "
    "4.6-16.9 E, 42.8-48.4 N; not an umbrella pass; >= 60 % of its features not taken by an earlier domain; 60 domains"
)


def report(*, line: str) -> None:
    """Write one report line to stdout at once, so progress shows while a long run works.

    Args:
        line: The line without its newline.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


@dataclass(frozen=True)
class IndexRow:
    """One row of the HF search index."""

    id: str
    name: str
    cc: str
    lng: float
    lat: float
    bbox: tuple[float, float, float, float]
    n_lifts: int
    km: float


def _need_build() -> None:
    if not (HF_DIR / "index.json").exists():
        msg = f"{HF_DIR} holds no dataset build; run scripts/build_data.py first"
        raise SystemExit(msg)


def index_row(*, value: Json) -> IndexRow:
    """One index row narrowed at the boundary: a fractional lift count or a boolean is a broken contract.

    Returns:
        The row.
    """
    r = json_arr(value=value, where="index.json row")
    b = json_nums(value=r[5], where="index.json bbox")
    return IndexRow(
        id=json_str(value=r[0], where="index.json id"),
        name=json_str(value=r[1], where="index.json name"),
        cc=json_str(value=r[2], where="index.json cc"),
        lng=json_num(value=r[3], where="index.json lng"),
        lat=json_num(value=r[4], where="index.json lat"),
        bbox=(b[0], b[1], b[2], b[3]),
        n_lifts=json_int(value=r[6], where="index.json nLifts"),
        km=json_num(value=r[7], where="index.json downhill_km"),
    )


@cache
def index_json() -> list[Json]:
    """The search index of the local dataset build exactly as HF publishes it, the rows the app boots with.

    Returns:
        Every index row as JSON.
    """
    _need_build()
    return json_arr(value=load_json(text=(HF_DIR / "index.json").read_text()), where="index.json")


@cache
def index() -> tuple[IndexRow, ...]:
    """The search index of the local dataset build, sorted by downhill km descending.

    Returns:
        Every index row.
    """
    return tuple(index_row(value=r) for r in index_json())


def _version_field(*, key: str) -> str:
    version = json_obj(value=load_json(text=(HF_DIR / "version.json").read_text()), where="version.json")
    return json_str(value=version[key], where=f"version.json {key}")


def alpinfans_version() -> str:
    """The alpinfans data version of the local build.

    Returns:
        The version string.
    """
    _need_build()
    return _version_field(key="alpinfans_version")


def built_utc() -> str:
    """When the local build was made.

    Returns:
        The UTC build time.
    """
    return _version_field(key="built_utc")


def area_path(*, area_id: str) -> Path:
    """Where the local build holds one area file.

    Args:
        area_id: The alpinfans area id.

    Returns:
        The file path, laid out as on HF.
    """
    return HF_DIR / "areas" / area_id[:2] / f"{area_id}.geojson"


@cache
def area_json(*, area_id: str) -> Json:
    """One area file exactly as HF publishes it.

    Args:
        area_id: The alpinfans area id.

    Returns:
        The parsed GeoJSON FeatureCollection.
    """
    return load_json(text=area_path(area_id=area_id).read_text())


@cache
def full_area(area_id: str) -> AreaData:
    """Every feature of one area, validated against the HF contract.

    Args:
        area_id: The alpinfans area id.

    Returns:
        The validated area.
    """
    return validate(geojson=area_json(area_id=area_id))


@cache
def area(area_id: str) -> AreaData:
    """The part of an area the planner designs with.

    Args:
        area_id: The alpinfans area id.

    Returns:
        The importable part of the validated area.
    """
    return importable(area=full_area(area_id))


def _feature_id(*, feature: Json) -> tuple[str, str]:
    props = json_obj(value=json_obj(value=feature, where="feature")["properties"], where="feature properties")
    kind = json_str(value=props["kind"], where="feature kind")
    return kind, base_id(source_id=json_str(value=props["id"], where="feature id"))


@cache
def feature_ids(*, area_id: str) -> frozenset[tuple[str, str]]:
    """The feature identities of one area.

    Args:
        area_id: The alpinfans area id.

    Returns:
        Every (kind, base id) of the area's features.
    """
    feats = json_arr(value=json_obj(value=area_json(area_id=area_id), where=area_id)["features"], where=area_id)
    return frozenset(_feature_id(feature=f) for f in feats)


def _inside(*, box: tuple[float, ...], within: tuple[float, ...]) -> bool:
    return within[0] <= box[0] and within[1] <= box[1] and box[2] <= within[2] and box[3] <= within[3]


@cache
def learning_set() -> tuple[IndexRow, ...]:
    """The learning domains, chosen by the documented selection rule.

    Returns:
        The learning domains in index order.

    Raises:
        SystemExit: The build holds fewer domains than the rule needs.
    """
    taken: set[tuple[str, str]] = set()
    chosen: list[IndexRow] = []
    for row in index():
        if len(chosen) == LEARN_N_RESORTS:
            break
        if row.cc not in LEARN_COUNTRIES or row.km < LEARN_MIN_KM or row.name in LEARN_UMBRELLA_NAMES:
            continue
        if not (
            LEARN_CENTRE_LON[0] <= row.lng <= LEARN_CENTRE_LON[1]
            and LEARN_CENTRE_LAT[0] <= row.lat <= LEARN_CENTRE_LAT[1]
        ):
            continue
        if not _inside(box=row.bbox, within=LEARN_BBOX):
            continue
        ids = feature_ids(area_id=row.id)
        if not ids or len(ids - taken) / len(ids) < LEARN_UNTAKEN_MIN:
            continue
        chosen.append(row)
        taken |= ids
    if len(chosen) != LEARN_N_RESORTS:
        msg = f"the learning set has only {len(chosen)} domains"
        raise SystemExit(msg)
    return tuple(chosen)


def _union_ids(*, rows: tuple[IndexRow, ...]) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for r in rows:
        out |= feature_ids(area_id=r.id)
    return out


@cache
def validation_set() -> tuple[IndexRow, ...]:
    """The validation areas: after the learning domains in index order and sharing no feature with them.

    Returns:
        The validation areas in index order.

    Raises:
        SystemExit: The build holds fewer areas than the rule needs.
    """
    learn = learning_set()
    taken = _union_ids(rows=learn)
    rows = index()
    chosen: list[IndexRow] = []
    for row in rows[rows.index(learn[-1]) + 1 :]:
        if len(chosen) == VALID_N_RESORTS:
            break
        if row.cc not in VALID_COUNTRIES or not (VALID_KM[0] <= row.km <= VALID_KM[1]):
            continue
        if row.n_lifts < VALID_MIN_LIFTS or not _inside(box=row.bbox, within=VALID_BBOX):
            continue
        ids = feature_ids(area_id=row.id)
        if ids & taken:
            continue
        chosen.append(row)
        taken |= ids
    if len(chosen) != VALID_N_RESORTS:
        msg = f"the validation set has only {len(chosen)} areas"
        raise SystemExit(msg)
    return tuple(chosen)


def assert_disjoint() -> None:
    """Stop when the learning and validation sets share a feature.

    Raises:
        SystemExit: The sets share at least one feature.
    """
    learn = _union_ids(rows=learning_set())
    valid = _union_ids(rows=validation_set())
    if learn & valid:
        msg = f"learning and validation sets share {len(learn & valid)} features"
        raise SystemExit(msg)
