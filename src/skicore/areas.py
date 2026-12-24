# Copyright (c) 2026 Michael Medek
"""The HF area contract: exact validation of one area GeoJSON, and the import rule of what the planner uses.

Any other kind, a missing key or a non-finite coordinate is a ContractError, never a skip.
"""

import json
from dataclasses import dataclass, replace
from typing import Final, assert_never

import numpy as np

from skicore.constants import (
    ALPINFANS_EXCLUDED_LIFT_TYPES,
    ALPINFANS_LIFT_TYPE,
    IMPORT_EXCLUDED_GROOMING,
    IMPORT_RUN_GRADES,
    IMPORT_RUN_USES,
    IMPORT_STATUS,
)
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.jsonvalue import (
    Json,
    json_arr,
    json_keys,
    json_line,
    json_num,
    json_nums,
    json_obj,
    json_opt_num,
    json_opt_str,
    json_str,
    json_with_keys,
)
from skicore.kinds import LiftType, PlaceKind

AREA_KEYS = frozenset({"type", "id", "name", "bbox", "features", "places"})
FEATURE_KEYS = frozenset({"type", "geometry", "properties"})
# The one definition of every feature attribute besides its kind, texts then numbers, for the build and the import.
LIFT_TEXTS = ("id", "name", "ref", "type", "status", "area")
LIFT_NUMBERS = ("capacity", "duration", "occupancy", "bubble", "heating", "sections", "length", "ele_min", "ele_max")
# The published counts and measures of a lift the planner reads: always a number, 0 means unpublished, a negative value
# is none of them. Every other number is null where the source omits it; a feature carries every source attribute.
LIFT_PUBLISHED = ("capacity", "duration", "occupancy", "length")
assert set(LIFT_PUBLISHED) <= set(LIFT_NUMBERS)
LIFT_NULLABLE = tuple(k for k in LIFT_NUMBERS if k not in LIFT_PUBLISHED)
RUN_TEXTS = ("id", "name", "ref", "diff", "use", "groom", "status", "conv", "area")
# The texts every feature holds: its identity, and a lift's type, which places it in the lift-type table. Every other
# text is null where the source omits it, never an invented empty text, as the build writes it.
LIFT_REQUIRED = ("id", "type")
RUN_REQUIRED = ("id",)
assert set(LIFT_REQUIRED) <= set(LIFT_TEXTS)
assert set(RUN_REQUIRED) <= set(RUN_TEXTS)
RUN_NUMBERS = ("lit", "oneway")
LIFT_FIELDS = LIFT_TEXTS + LIFT_NUMBERS
RUN_FIELDS = RUN_TEXTS + RUN_NUMBERS
NUMBER_FIELDS = frozenset(LIFT_NUMBERS + RUN_NUMBERS)
LIFT_KEYS = frozenset({"kind", *LIFT_FIELDS})
RUN_KEYS = frozenset({"kind", *RUN_FIELDS})
POSITION_SIZE: Final = 2  # [lon, lat]
MULTI_MIN_PARTS: Final = 2  # a MultiLineString has at least two parts
BBOX_SIZE: Final = 4  # [w, s, e, n]
# The one definition of a row of the place layer, for the build and the import.
PLACE_ROW: Final = ("name", "kind", "lon", "lat", "ele")


@dataclass(frozen=True, eq=False)
class RealLift:
    """One alpinfans lift inside the lift-type table, with its mapped parts."""

    source_id: str
    name: str | None  # None: the source omits it
    af_type: str
    lift_type: LiftType
    status: str | None  # None: the source omits it
    capacity: float  # 0 means unpublished
    duration: float  # s, 0 means unpublished
    occupancy: float
    length: float
    parts: tuple[F64, ...]  # (n, 2) lon, lat per mapped part, in the order the source holds them


@dataclass(frozen=True, eq=False)
class RealRun:
    """One alpinfans run line."""

    source_id: str
    name: str | None  # each text None where the source omits it
    diff: str | None
    use: str | None
    groom: str | None
    status: str | None
    lonlat: F64  # (n, 2)


@dataclass(frozen=True, eq=False)
class RealPlace:
    """One named terrain point of the place layer: a peak, saddle, pass, ridge, hut, lake or locality."""

    name: str
    kind: PlaceKind
    lonlat: F64  # (2,) lon, lat
    ele: float  # m, the EuroDEM elevation at the point


@dataclass(frozen=True, eq=False)
class AreaData:
    """One validated resort area."""

    id: str
    name: str
    bbox: tuple[float, float, float, float]
    lifts: tuple[RealLift, ...]
    runs: tuple[RealRun, ...]
    excluded: tuple[str, ...]  # source ids of the lifts outside the lift-type table, listed to the user
    places: tuple[RealPlace, ...]  # the named terrain points within the area's terrain window


def base_id(*, source_id: str) -> str:
    """Strip the multi-part suffix.

    Args:
        source_id: An alpinfans feature id, possibly with the suffix #k.

    Returns:
        The id without the multi-part suffix #k.
    """
    return source_id.split("#", 1)[0]


def _str(*, obj: dict[str, Json], key: str, where: str) -> str:
    return json_str(value=obj[key], where=f"{where}.{key}")


def _opt_str(*, obj: dict[str, Json], key: str, where: str) -> str | None:
    return json_opt_str(value=obj[key], where=f"{where}.{key}")


def _texts(*, obj: dict[str, Json], texts: tuple[str, ...], required: tuple[str, ...], where: str) -> None:
    """Check a feature's texts: each a string, or null where the source omits one the feature need not hold."""
    for key in required:
        _str(obj=obj, key=key, where=where)
    for key in (k for k in texts if k not in required):
        _opt_str(obj=obj, key=key, where=where)


def _num(*, obj: dict[str, Json], key: str, where: str) -> float:
    return json_num(value=obj[key], where=f"{where}.{key}")


def _parts(*, geometry: Json, where: str, multi: bool) -> tuple[F64, ...]:
    g = json_keys(value=geometry, keys=frozenset({"type", "coordinates"}), where=f"{where}.geometry")
    if g["type"] == "LineString":
        return (json_line(value=g["coordinates"], cols=POSITION_SIZE, where=where),)
    elif g["type"] == "MultiLineString" and multi:
        parts = json_arr(value=g["coordinates"], where=where)
        if len(parts) < MULTI_MIN_PARTS:
            msg = f"{where}: a MultiLineString holds at least two parts"
            raise ContractError(msg)
        elif len(parts) >= MULTI_MIN_PARTS:
            return tuple(json_line(value=c, cols=POSITION_SIZE, where=f"{where}[{k}]") for k, c in enumerate(parts))
        else:
            msg = "unreachable: a MultiLineString holds two parts or fewer"
            raise ValueError(msg)
    elif g["type"] != "MultiLineString" or not multi:
        msg = f"{where}: geometry {g['type']!r} is not allowed here"
        raise ContractError(msg)
    else:
        msg = f"unreachable: geometry {g['type']!r} is a line, an allowed multi-line or not allowed"
        raise ValueError(msg)


@dataclass
class _Collect:
    lifts: list[RealLift]
    runs: list[RealRun]
    excluded: list[str]
    # (kind, id, geometry): alpinfans ids are not unique, so only the same feature twice is a duplicate.
    seen: set[tuple[str, str, str]]


def _lift(*, p: dict[str, Json], parts: tuple[F64, ...], where: str, out: _Collect) -> str:
    for key in LIFT_NULLABLE:
        json_opt_num(value=p[key], where=f"{where}.{key}")
    negative = next((key for key in LIFT_PUBLISHED if _num(obj=p, key=key, where=where) < 0), None)
    if isinstance(negative, str):
        msg = f"{where}.{negative}: a published value is never negative (0 means unpublished)"
        raise ContractError(msg)
    elif negative is None:
        return _typed_lift(p=p, parts=parts, where=where, out=out)
    else:
        assert_never(negative)


def _typed_lift(*, p: dict[str, Json], parts: tuple[F64, ...], where: str, out: _Collect) -> str:
    """Collect a lift with valid published values by its alpinfans type: excluded, in the lift-type table or neither."""
    _texts(obj=p, texts=LIFT_TEXTS, required=LIFT_REQUIRED, where=where)
    sid = _str(obj=p, key="id", where=where)
    af_type = _str(obj=p, key="type", where=where)
    if af_type in ALPINFANS_EXCLUDED_LIFT_TYPES:
        out.excluded.append(sid)
    elif af_type in ALPINFANS_LIFT_TYPE:
        out.lifts.append(
            RealLift(
                source_id=sid,
                name=_opt_str(obj=p, key="name", where=where),
                af_type=af_type,
                lift_type=ALPINFANS_LIFT_TYPE[af_type],
                status=_opt_str(obj=p, key="status", where=where),
                capacity=_num(obj=p, key="capacity", where=where),
                duration=_num(obj=p, key="duration", where=where),
                occupancy=_num(obj=p, key="occupancy", where=where),
                length=_num(obj=p, key="length", where=where),
                parts=parts,
            )
        )
    elif af_type not in ALPINFANS_LIFT_TYPE:
        msg = f"{where}: lift type {af_type!r} is outside the lift-type table"
        raise ContractError(msg)
    else:
        msg = f"unreachable: lift type {af_type!r} is excluded, in the table or outside it"
        raise ValueError(msg)
    return sid


def _run(*, p: dict[str, Json], line: F64, where: str) -> RealRun:
    for key in RUN_NUMBERS:
        json_opt_num(value=p[key], where=f"{where}.{key}")
    _texts(obj=p, texts=RUN_TEXTS, required=RUN_REQUIRED, where=where)
    return RealRun(
        source_id=_str(obj=p, key="id", where=where),
        name=_opt_str(obj=p, key="name", where=where),
        diff=_opt_str(obj=p, key="diff", where=where),
        use=_opt_str(obj=p, key="use", where=where),
        groom=_opt_str(obj=p, key="groom", where=where),
        status=_opt_str(obj=p, key="status", where=where),
        lonlat=line,
    )


def _feature(*, feat: Json, where: str, out: _Collect) -> None:
    f = json_keys(value=feat, keys=FEATURE_KEYS, where=where)
    if f["type"] != "Feature":
        msg = f"{where}: type {f['type']!r} is not Feature"
        raise ContractError(msg)
    elif "kind" not in (props := json_obj(value=f["properties"], where=f"{where}.properties")):
        msg = f"{where}: properties without kind"
        raise ContractError(msg)
    elif "kind" in props:
        _kind_feature(f=f, props=props, where=where, out=out)
    else:
        msg = "unreachable: the properties hold a kind or not"
        raise ValueError(msg)


def _kind_feature(*, f: dict[str, Json], props: dict[str, Json], where: str, out: _Collect) -> None:
    """Collect a feature of a known type with a kind: a lift or a run, never a duplicate."""
    kind = json_str(value=props["kind"], where=f"{where}.properties.kind")
    if kind == "lift":
        p = json_with_keys(value=props, keys=LIFT_KEYS, where=f"{where}.properties")
        sid = _lift(p=p, parts=_parts(geometry=f["geometry"], where=where, multi=True), where=where, out=out)
    elif kind == "run":
        p = json_with_keys(value=props, keys=RUN_KEYS, where=f"{where}.properties")
        (line,) = _parts(geometry=f["geometry"], where=where, multi=False)
        run = _run(p=p, line=line, where=where)
        out.runs.append(run)
        sid = run.source_id
    elif kind not in {"lift", "run"}:
        msg = f"{where}: unknown kind {kind!r}"
        raise ContractError(msg)
    else:
        msg = f"unreachable: kind {kind!r} is a lift, a run or unknown"
        raise ValueError(msg)
    key = (kind, sid, json.dumps(f["geometry"]))
    if key in out.seen:
        msg = f"{where}: duplicate {kind} {sid}"
        raise ContractError(msg)
    elif key not in out.seen:
        out.seen.add(key)
    else:
        msg = "unreachable: the feature is a duplicate or not"
        raise ValueError(msg)


def validate(*, geojson: Json) -> AreaData:
    """Validate one HF area file exactly.

    Args:
        geojson: The parsed file.

    Raises:
        ContractError: Any deviation from the area contract.
    """
    area = json_keys(value=geojson, keys=AREA_KEYS, where="area")
    if area["type"] != "FeatureCollection":
        msg = f"area: type {area['type']!r} is not FeatureCollection"
        raise ContractError(msg)
    elif area["type"] == "FeatureCollection":
        return _collection(area=area)
    else:
        msg = "unreachable: the area is a FeatureCollection or not"
        raise ValueError(msg)


def _collection(*, area: dict[str, Json]) -> AreaData:
    """Validate an area FeatureCollection: its id, its bounding box and every feature."""
    area_id = _str(obj=area, key="id", where="area")
    where0 = f"area {area_id}"
    box = json_nums(value=area["bbox"], where=f"{where0}.bbox")
    if len(box) != BBOX_SIZE:
        msg = f"{where0}.bbox: expected [w, s, e, n]"
        raise ContractError(msg)
    elif not (ordered := box[0] <= box[2] and box[1] <= box[3]):
        msg = f"{where0}.bbox: west <= east and south <= north required"
        raise ContractError(msg)
    elif ordered:
        features = json_arr(value=area["features"], where=f"{where0}.features")
        out = _Collect(lifts=[], runs=[], excluded=[], seen=set())
        for i, feat in enumerate(features):
            _feature(feat=feat, where=f"{where0}.features[{i}]", out=out)
        return AreaData(
            id=area_id,
            name=_str(obj=area, key="name", where="area"),
            bbox=(box[0], box[1], box[2], box[3]),
            lifts=tuple(out.lifts),
            runs=tuple(out.runs),
            excluded=tuple(out.excluded),
            places=_places(value=area["places"], where=f"{where0}.places"),
        )
    else:
        assert_never(ordered)


def _places(*, value: Json, where: str) -> tuple[RealPlace, ...]:
    """The place layer of a collection: every row [name, kind, lon, lat, ele]."""
    return tuple(_place(value=row, where=f"{where}[{k}]") for k, row in enumerate(json_arr(value=value, where=where)))


def _place(*, value: Json, where: str) -> RealPlace:
    """One place row; a blank name, an unknown kind or a non-finite number breaks the contract."""
    row = json_arr(value=value, where=where)
    if len(row) != len(PLACE_ROW):
        msg = f"{where}: a place row holds {list(PLACE_ROW)}, got {len(row)} fields"
        raise ContractError(msg)
    elif not (name := json_str(value=row[0], where=f"{where}.name")).strip():
        msg = f"{where}: a place has a name"
        raise ContractError(msg)
    elif (kind := json_str(value=row[1], where=f"{where}.kind")) not in set(PlaceKind):
        msg = f"{where}: unknown place kind {kind!r}"
        raise ContractError(msg)
    elif kind in set(PlaceKind):
        lon, lat = json_num(value=row[2], where=f"{where}.lon"), json_num(value=row[3], where=f"{where}.lat")
        ele = json_num(value=row[4], where=f"{where}.ele")
        return RealPlace(name=name, kind=PlaceKind(kind), lonlat=np.asarray([lon, lat], dtype=np.float64), ele=ele)
    else:
        msg = f"unreachable: place kind {kind!r} is known or not"
        raise ValueError(msg)


def run_grade(*, run: RealRun) -> str:
    """The alpinfans grade of a run that has one: every imported or classified run; reading none is a broken invariant.

    Args:
        run: A run whose grade the caller already knows the source publishes.
    """
    if run.diff is None:
        msg = f"run {run.source_id}: its grade is read, but the source omits it"
        raise ContractError(msg)
    elif isinstance(run.diff, str):
        return run.diff
    else:
        assert_never(run.diff)


def importable(*, area: AreaData) -> AreaData:
    """Keep the part of an area the planner designs with.

    Args:
        area: A validated area.

    Returns:
        The area with only its operating lifts and operating, confirmed downhill pistes.
    """
    return replace(
        area,
        lifts=tuple(x for x in area.lifts if x.status in IMPORT_STATUS),
        runs=tuple(
            x
            for x in area.runs
            if x.status in IMPORT_STATUS
            and x.use in IMPORT_RUN_USES
            and x.diff in IMPORT_RUN_GRADES
            and x.groom not in IMPORT_EXCLUDED_GROOMING
        ),
    )
