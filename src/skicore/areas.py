# Copyright (c) 2026 Michael Medek
"""The HF area contract: exact validation of one area GeoJSON, and the import rule of what the planner uses.

Any other kind, a missing key or a non-finite coordinate is a ContractError, never a skip.
"""

import json
from dataclasses import dataclass, replace
from typing import Final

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
from skicore.jsonvalue import Json, json_arr, json_keys, json_num, json_nums, json_obj, json_rows, json_str
from skicore.kinds import LiftType

AREA_KEYS = frozenset({"type", "id", "name", "bbox", "features"})
FEATURE_KEYS = frozenset({"type", "geometry", "properties"})
# The one definition of every feature attribute besides its kind, texts then numbers, for the build and the import.
LIFT_TEXTS = ("id", "name", "ref", "type", "status", "area")
LIFT_NUMBERS = ("capacity", "duration", "occupancy", "bubble", "heating", "sections", "length", "ele_min", "ele_max")
RUN_TEXTS = ("id", "name", "ref", "diff", "use", "groom", "status", "conv", "area")
RUN_NUMBERS = ("lit", "oneway")
LIFT_FIELDS = LIFT_TEXTS + LIFT_NUMBERS
RUN_FIELDS = RUN_TEXTS + RUN_NUMBERS
NUMBER_FIELDS = frozenset(LIFT_NUMBERS + RUN_NUMBERS)
LIFT_KEYS = frozenset({"kind", *LIFT_FIELDS})
RUN_KEYS = frozenset({"kind", *RUN_FIELDS})
LINE_MIN_POSITIONS: Final = 2  # a line has at least two positions
POSITION_SIZE: Final = 2  # [lon, lat]
MULTI_MIN_PARTS: Final = 2  # a MultiLineString has at least two parts
BBOX_SIZE: Final = 4  # [w, s, e, n]


@dataclass(frozen=True, eq=False)
class RealLift:
    """One alpinfans lift inside the lift-type table, with its mapped parts."""

    source_id: str
    name: str
    af_type: str
    lift_type: LiftType
    status: str
    capacity: float  # 0 means unpublished
    duration: float  # s, 0 means unpublished
    occupancy: float
    length: float
    parts: tuple[F64, ...]  # (n, 2) lon, lat per mapped part, in the order the source holds them


@dataclass(frozen=True, eq=False)
class RealRun:
    """One alpinfans run line."""

    source_id: str
    name: str
    diff: str
    use: str
    groom: str
    status: str
    lonlat: F64  # (n, 2)


@dataclass(frozen=True, eq=False)
class AreaData:
    """One validated area or unassigned cell."""

    id: str
    name: str
    bbox: tuple[float, float, float, float]
    lifts: tuple[RealLift, ...]
    runs: tuple[RealRun, ...]
    excluded: tuple[str, ...]  # source ids of the lifts outside the lift-type table, listed to the user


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


def _num(*, obj: dict[str, Json], key: str, where: str) -> float:
    return json_num(value=obj[key], where=f"{where}.{key}")


def _line(*, coords: Json, where: str) -> F64:
    """A line of at least two [lon, lat] positions."""
    points = json_rows(value=coords, where=where)
    if len(points) < LINE_MIN_POSITIONS:
        msg = f"{where}: a line needs at least two positions"
        raise ContractError(msg)
    if any(len(p) != POSITION_SIZE for p in points):
        msg = f"{where}: positions are [lon, lat]"
        raise ContractError(msg)
    return np.asarray(points, dtype=np.float64)


def _parts(*, geometry: Json, where: str, multi: bool) -> tuple[F64, ...]:
    g = json_keys(value=geometry, keys=frozenset({"type", "coordinates"}), where=f"{where}.geometry")
    if g["type"] == "LineString":
        return (_line(coords=g["coordinates"], where=where),)
    if g["type"] == "MultiLineString" and multi:
        parts = json_arr(value=g["coordinates"], where=where)
        if len(parts) < MULTI_MIN_PARTS:
            msg = f"{where}: a MultiLineString holds at least two parts"
            raise ContractError(msg)
        return tuple(_line(coords=c, where=f"{where}[{k}]") for k, c in enumerate(parts))
    msg = f"{where}: geometry {g['type']!r} is not allowed here"
    raise ContractError(msg)


@dataclass
class _Collect:
    lifts: list[RealLift]
    runs: list[RealRun]
    excluded: list[str]
    # (kind, id, geometry): alpinfans ids are not unique, so only the same feature twice is a duplicate.
    seen: set[tuple[str, str, str]]


def _lift(*, p: dict[str, Json], parts: tuple[F64, ...], where: str, out: _Collect) -> str:
    for key in LIFT_NUMBERS:
        _num(obj=p, key=key, where=where)
    for key in LIFT_TEXTS:
        _str(obj=p, key=key, where=where)
    sid = _str(obj=p, key="id", where=where)
    af_type = _str(obj=p, key="type", where=where)
    if af_type in ALPINFANS_EXCLUDED_LIFT_TYPES:
        out.excluded.append(sid)
    elif af_type in ALPINFANS_LIFT_TYPE:
        out.lifts.append(
            RealLift(
                source_id=sid,
                name=_str(obj=p, key="name", where=where),
                af_type=af_type,
                lift_type=ALPINFANS_LIFT_TYPE[af_type],
                status=_str(obj=p, key="status", where=where),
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
        _num(obj=p, key=key, where=where)
    for key in RUN_TEXTS:
        _str(obj=p, key=key, where=where)
    return RealRun(
        source_id=_str(obj=p, key="id", where=where),
        name=_str(obj=p, key="name", where=where),
        diff=_str(obj=p, key="diff", where=where),
        use=_str(obj=p, key="use", where=where),
        groom=_str(obj=p, key="groom", where=where),
        status=_str(obj=p, key="status", where=where),
        lonlat=line,
    )


def _feature(*, feat: Json, where: str, out: _Collect) -> None:
    f = json_keys(value=feat, keys=FEATURE_KEYS, where=where)
    if f["type"] != "Feature":
        msg = f"{where}: type {f['type']!r} is not Feature"
        raise ContractError(msg)
    props = json_obj(value=f["properties"], where=f"{where}.properties")
    if "kind" not in props:
        msg = f"{where}: properties without kind"
        raise ContractError(msg)
    kind = json_str(value=props["kind"], where=f"{where}.properties.kind")
    if kind == "lift":
        p = json_keys(value=props, keys=LIFT_KEYS, where=f"{where}.properties")
        sid = _lift(p=p, parts=_parts(geometry=f["geometry"], where=where, multi=True), where=where, out=out)
    elif kind == "run":
        p = json_keys(value=props, keys=RUN_KEYS, where=f"{where}.properties")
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
    out.seen.add(key)


def validate(*, geojson: Json) -> AreaData:
    """Validate one HF area or unassigned-cell file exactly.

    Args:
        geojson: The parsed file.

    Returns:
        The validated area.

    Raises:
        ContractError: Any deviation from the area contract.
    """
    area = json_keys(value=geojson, keys=AREA_KEYS, where="area")
    if area["type"] != "FeatureCollection":
        msg = f"area: type {area['type']!r} is not FeatureCollection"
        raise ContractError(msg)
    area_id = _str(obj=area, key="id", where="area")
    where0 = f"area {area_id}"
    box = json_nums(value=area["bbox"], where=f"{where0}.bbox")
    if len(box) != BBOX_SIZE:
        msg = f"{where0}.bbox: expected [w, s, e, n]"
        raise ContractError(msg)
    if not (box[0] <= box[2] and box[1] <= box[3]):
        msg = f"{where0}.bbox: west <= east and south <= north required"
        raise ContractError(msg)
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
    )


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
