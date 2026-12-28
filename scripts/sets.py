# Copyright (c) 2026 Michael Medek
"""The reproducible learning and validation sets, read from the local dataset build (the files HF publishes).

Sets are separated by complete feature identity, (kind, base id, geometry), never by area id: sub-areas of learning
domains share features with other areas, and distinct features share alpinfans ids.
"""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import assert_never

import numpy as np

from skicore.areas import AreaData, importable, operating, validate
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
    WINDOW_MARGIN_DEG,
)
from skicore.geo import LocalFrame, frame_for
from skicore.jsonvalue import Json, json_arr, json_int, json_num, json_nums, json_obj, json_str, load_json
from skicore.loading import Identity, lift_identity, run_identity
from skicore.terrain import Bounds, DemWindow
from skicore.terrain_file import cache_path, read_window

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = ROOT / "data" / "hf"
OUTPUT = ROOT / "output"
SELECTION_RULE = (
    "descending downhill km; country AT/CH/FR/IT/DE/SI; centre 5.5-16.5 E, 44-48.2 N; >= 25 km; bbox inside "
    "4.6-16.9 E, 42.8-48.4 N; not an umbrella pass; >= 60 % of its features not taken by an earlier domain; 60 domains"
)


def area_bounds(*, boxes: Sequence[Sequence[float]]) -> Bounds:
    """The terrain the app loads for areas: the union of their (w, s, e, n) boxes plus the window margin."""
    m = WINDOW_MARGIN_DEG
    return Bounds(
        west=min(b[0] for b in boxes) - m,
        south=min(b[1] for b in boxes) - m,
        east=max(b[2] for b in boxes) + m,
        north=max(b[3] for b in boxes) + m,
    )


@cache
def area_window(*, boxes: tuple[tuple[float, float, float, float], ...]) -> DemWindow:
    """The cached DEM over the terrain the app loads for areas of these (w, s, e, n) boxes, read once per box set."""
    return read_window(path=cache_path(), bounds=area_bounds(boxes=boxes))


def area_frame(*, a: AreaData) -> LocalFrame:
    """The local frame centred on an area's bounding box, the one its sample lines live in."""
    w, s, e, n = a.bbox
    return frame_for(lonlat=np.asarray(((w, s), (e, n)), dtype=np.float64))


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
    built = (HF_DIR / "index.json").exists()
    if not built:
        msg = f"{HF_DIR} holds no dataset build; run scripts/build_data.py first"
        raise SystemExit(msg)
    elif built:
        return
    else:
        assert_never(built)


def index_row(*, value: Json) -> IndexRow:
    """One index row narrowed at the boundary: a fractional lift count or a boolean is a broken contract."""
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
    """The search index of the local dataset build exactly as HF publishes it, the rows the app boots with."""
    _need_build()
    return json_arr(value=load_json(text=(HF_DIR / "index.json").read_text()), where="index.json")


@cache
def index() -> tuple[IndexRow, ...]:
    """The search index of the local dataset build, sorted by downhill km descending."""
    return tuple(index_row(value=r) for r in index_json())


def _version_field(*, key: str) -> str:
    version = json_obj(value=load_json(text=(HF_DIR / "version.json").read_text()), where="version.json")
    return json_str(value=version[key], where=f"version.json {key}")


def alpinfans_version() -> str:
    """The alpinfans data version of the local build."""
    _need_build()
    return _version_field(key="alpinfans_version")


def built_utc() -> str:
    """When the local build was made."""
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
    """
    return load_json(text=area_path(area_id=area_id).read_text())


@cache
def full_area(area_id: str) -> AreaData:
    """Every feature of one area, validated against the HF contract.

    Args:
        area_id: The alpinfans area id.
    """
    return validate(geojson=area_json(area_id=area_id))


@cache
def area(area_id: str) -> AreaData:
    """The part of an area learning reads: its operating lifts and operating, confirmed downhill pistes.

    Learning reads raw data only, so a piste mapped again stays in: the learned merge distance that leaves it out of
    the import decides nothing learning reads.

    Args:
        area_id: The alpinfans area id.

    Returns:
        The operating part of the validated area.
    """
    return operating(area=full_area(area_id=area_id))


def designed_area(*, area_id: str, merge_m: float) -> AreaData:
    """The part of an area the planner designs with, as the app imports it, by which the validation judges the app.

    Args:
        area_id: The alpinfans area id.
        merge_m: The merge distance of the rules under test, m.

    Returns:
        The importable part of the validated area, each piste mapped once.
    """
    return importable(area=full_area(area_id=area_id), merge_m=merge_m)


@cache
def feature_ids(*, area_id: str) -> frozenset[Identity]:
    """The complete feature identities of one area, as import and learning identify a feature.

    Args:
        area_id: The alpinfans area id.

    Returns:
        Every (kind, base id, geometry) of the area's features.
    """
    a = full_area(area_id=area_id)
    return frozenset([*(run_identity(run=r) for r in a.runs), *(lift_identity(lift=x) for x in a.lifts)])


def inside(*, box: tuple[float, ...], within: tuple[float, ...]) -> bool:
    """Whether a (w, s, e, n) box lies inside another, edges included.

    Args:
        box: The inner box.
        within: The outer box.

    Returns:
        True when box lies inside within.
    """
    return within[0] <= box[0] and within[1] <= box[1] and box[2] <= within[2] and box[3] <= within[3]


def _learn_candidate(*, row: IndexRow) -> bool:
    """A domain of the learning countries and size, no umbrella, centred in the learning region and inside its box."""
    return (
        not (row.cc not in LEARN_COUNTRIES or row.km < LEARN_MIN_KM or row.name in LEARN_UMBRELLA_NAMES)
        and LEARN_CENTRE_LON[0] <= row.lng <= LEARN_CENTRE_LON[1]
        and LEARN_CENTRE_LAT[0] <= row.lat <= LEARN_CENTRE_LAT[1]
        and inside(box=row.bbox, within=LEARN_BBOX)
    )


def _valid_candidate(*, row: IndexRow) -> bool:
    """An area of the validation countries, size and lift count inside the validation box."""
    return (
        row.cc in VALID_COUNTRIES
        and VALID_KM[0] <= row.km <= VALID_KM[1]
        and not (row.n_lifts < VALID_MIN_LIFTS or not inside(box=row.bbox, within=VALID_BBOX))
    )


@cache
def learning_set() -> tuple[IndexRow, ...]:
    """The learning domains in index order, chosen by the documented selection rule."""
    return _greedy(
        rows=[x for x in index() if _learn_candidate(row=x)],
        n=LEARN_N_RESORTS,
        taken=set(),
        accept=lambda ids, taken: bool(ids) and len(ids - taken) / len(ids) >= LEARN_UNTAKEN_MIN,
        what="learning set",
    )


def _greedy(
    *,
    rows: list[IndexRow],
    n: int,
    taken: set[Identity],
    accept: Callable[[frozenset[Identity], set[Identity]], bool],
    what: str,
) -> tuple[IndexRow, ...]:
    """The first n rows in order that `accept` admits against the features taken so far, each adding its own.

    Raises:
        SystemExit: Fewer than n rows are admitted.
    """
    chosen: list[IndexRow] = []
    for row in rows:
        if len(chosen) != n:
            ids = feature_ids(area_id=row.id)
            admitted = accept(ids, taken)
            if admitted:
                chosen.append(row)
                taken |= ids
            elif not admitted:
                continue
            else:
                assert_never(admitted)
        elif len(chosen) == n:
            break
        else:
            msg = f"unreachable: the {what} is full or not"
            raise ValueError(msg)
    if len(chosen) != n:
        msg = f"the {what} has only {len(chosen)} areas"
        raise SystemExit(msg)
    elif len(chosen) == n:
        return tuple(chosen)
    else:
        msg = f"unreachable: the {what} holds the count of its rule or not"
        raise ValueError(msg)


def _union_ids(*, rows: tuple[IndexRow, ...]) -> set[Identity]:
    out: set[Identity] = set()
    for r in rows:
        out |= feature_ids(area_id=r.id)
    return out


@cache
def validation_set() -> tuple[IndexRow, ...]:
    """The validation areas in index order: after the learning domains and sharing no feature with them."""
    learn = learning_set()
    rows = index()
    return _greedy(
        rows=[x for x in rows[rows.index(learn[-1]) + 1 :] if _valid_candidate(row=x)],
        n=VALID_N_RESORTS,
        taken=_union_ids(rows=learn),
        accept=lambda ids, taken: not ids & taken,
        what="validation set",
    )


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
    elif not learn & valid:
        return
    else:
        msg = "unreachable: the sets share a feature or not"
        raise ValueError(msg)
