# Copyright (c) 2026 Michael Medek
"""The HF area contract: exact validation of one area GeoJSON, and the import rule of what the planner uses.

Any other kind, a missing key or a non-finite coordinate is a ContractError, never a skip.
"""

import json
from dataclasses import dataclass, replace
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from skicore.constants import (
    ALPINFANS_CHILDREN_LIFT_TYPES,
    ALPINFANS_DIFFICULTY,
    ALPINFANS_EXCLUDED_LIFT_TYPES,
    ALPINFANS_LIFT_TYPE,
    FREERIDE_RUN_GRADE,
    IMPORT_EXCLUDED_GROOMING,
    IMPORT_RUN_GRADES,
    IMPORT_RUN_USES,
    IMPORT_STATUS,
    THREE_S_FROM,
    THREE_S_LEAST_PLACES,
    UNCLASSIFIED_RUN_GRADE,
)
from skicore.errors import ContractError
from skicore.geo import F64, REACH_ROW_VALUES, frame_for, line_segments, pair_distance, reach_intervals, row_blocks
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
from skicore.kinds import LiftType, PlaceKind, RunClass
from skicore.polyline import distinct_points, segment_lengths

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
    children: tuple[RealLift, ...]  # its children's lifts as surface lifts, imported only where one joins
    mapped: tuple[RealLift, ...]  # its lifts as mapped, before any is split at a mid station
    joining_runs: tuple[RealRun, ...]  # the freeride routes that join its network
    joining_lifts: tuple[RealLift, ...]  # the children's lifts that join its network


def base_id(*, source_id: str) -> str:
    """Strip the multi-part suffix.

    Args:
        source_id: An alpinfans feature id, possibly with the suffix #k.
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
    children: list[RealLift]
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
    if af_type in ALPINFANS_CHILDREN_LIFT_TYPES:
        out.excluded.append(sid)
        out.children.append(_real_lift(p=p, parts=parts, where=where, typed=(af_type, LiftType.SURFACE_LIFT)))
    elif af_type in ALPINFANS_EXCLUDED_LIFT_TYPES:
        out.excluded.append(sid)
    elif af_type in ALPINFANS_LIFT_TYPE:
        lift_type = mapped_lift_type(af_type=af_type, occupancy=_num(obj=p, key="occupancy", where=where))
        out.lifts.append(_real_lift(p=p, parts=parts, where=where, typed=(af_type, lift_type)))
    elif af_type not in ALPINFANS_LIFT_TYPE:
        msg = f"{where}: lift type {af_type!r} is outside the lift-type table"
        raise ContractError(msg)
    else:
        msg = f"unreachable: lift type {af_type!r} is excluded, in the table or outside it"
        raise ValueError(msg)
    return sid


def mapped_lift_type(*, af_type: str, occupancy: float) -> LiftType:
    """The planner's lift type of a lift of the lift-type table: its type's, a gondola of large cabins a 3S lift's.

    Args:
        af_type: Its alpinfans type, one of the lift-type table.
        occupancy: Its published places per cabin, 0 for unpublished.
    """
    large = af_type == THREE_S_FROM and occupancy >= THREE_S_LEAST_PLACES
    if large:
        return LiftType.THREE_S
    elif not large:
        return ALPINFANS_LIFT_TYPE[af_type]
    else:
        assert_never(large)


def _real_lift(*, p: dict[str, Json], parts: tuple[F64, ...], where: str, typed: tuple[str, LiftType]) -> RealLift:
    """A lift feature with its mapped alpinfans type and the planner's lift type it is imported as."""
    af_type, lift_type = typed
    return RealLift(
        source_id=_str(obj=p, key="id", where=where),
        name=_opt_str(obj=p, key="name", where=where),
        af_type=af_type,
        lift_type=lift_type,
        status=_opt_str(obj=p, key="status", where=where),
        capacity=_num(obj=p, key="capacity", where=where),
        duration=_num(obj=p, key="duration", where=where),
        occupancy=_num(obj=p, key="occupancy", where=where),
        length=_num(obj=p, key="length", where=where),
        parts=parts,
    )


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
        out = _Collect(lifts=[], runs=[], excluded=[], children=[], seen=set())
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
            children=tuple(out.children),
            mapped=tuple(out.lifts),
            joining_runs=(),
            joining_lifts=(),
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


def run_class(*, run: RealRun) -> RunClass | None:
    """The class an imported run publishes: its grade's, or None for an unclassified continuation, the terrain's.

    Args:
        run: An imported run.
    """
    grade = run_grade(run=run)
    if grade in ALPINFANS_DIFFICULTY:
        return ALPINFANS_DIFFICULTY[grade]
    elif grade == UNCLASSIFIED_RUN_GRADE:
        return None
    elif grade == FREERIDE_RUN_GRADE:
        return RunClass.BLACK  # a freeride route that joins the network is imported as black
    else:
        msg = f"unreachable: run {run.source_id} of grade {grade} is imported"
        raise ValueError(msg)


def operating(*, area: AreaData) -> AreaData:
    """Keep the kinds of features the planner designs with: what the data build, the search index and learning read.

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


def importable(*, area: AreaData, merge_m: float) -> AreaData:
    """Keep the part of an area the planner designs with, as the import and the validation that judges it read it.

    Of its operating features, a piste lying over its whole length within the merge distance of a longer piste kept,
    or of an equally long one listed before it, is that piste mapped again: it is left out, and the dataset keeps it.
    The longest piste always stays, so an area offers a feature exactly when its operating part holds one.

    Args:
        area: A validated area.
        merge_m: The learned merge distance, m.

    Returns:
        The area with only its operating lifts and its operating, confirmed downhill pistes, each mapped once.
    """
    used = operating(area=area)
    again = mapped_again(lines=[x.lonlat for x in used.runs], merge_m=merge_m)
    kept = tuple(x for x, twice in zip(used.runs, again.tolist(), strict=True) if not twice)
    runs = kept + _continuations(area=area, kept=kept, merge_m=merge_m)
    return replace(used, runs=runs + area.joining_runs, lifts=used.lifts + area.joining_lifts)


def joining_candidates(*, area: AreaData) -> tuple[tuple[RealRun, ...], tuple[RealLift, ...]]:
    """The operating freeride routes, whatever use they are mapped for, and children's lifts not admitted yet.

    Owner rule (import): each joins the network where, judged alone against the resort without any of them, it takes
    slopes and lifts at least as long as itself out of Disconnected and Dead ends.

    Args:
        area: A validated area.

    Returns:
        The freeride routes, and the children's lifts as surface lifts.
    """
    held = {id(x) for x in (*area.joining_runs, *area.joining_lifts)}
    runs = tuple(
        x for x in area.runs if x.status in IMPORT_STATUS and x.diff == FREERIDE_RUN_GRADE and id(x) not in held
    )
    lifts = tuple(x for x in area.children if x.status in IMPORT_STATUS and id(x) not in held)
    return runs, lifts


def _continuations(*, area: AreaData, kept: tuple[RealRun, ...], merge_m: float) -> tuple[RealRun, ...]:
    """The operating unclassified downhill pieces that continue a kept graded piste of their name.

    Owner rule (import): such a piece shares an end of that piste within the merge distance; one mapped again beside the
    pistes kept stays out like any other.

    Args:
        area: A validated area.
        kept: Its graded pistes the import keeps.
        merge_m: The learned merge distance, m.
    """
    loose = [
        x
        for x in area.runs
        if x.status in IMPORT_STATUS
        and x.use in IMPORT_RUN_USES
        and x.diff == UNCLASSIFIED_RUN_GRADE
        and x.groom not in IMPORT_EXCLUDED_GROOMING
        and x.name
    ]
    ends: dict[str, list[F64]] = {}
    for x in kept:
        ends.setdefault(str(x.name), []).append(x.lonlat[[0, -1]])
    named = [x for x in loose if x.name in ends]
    meets = [_meets(at=x.lonlat[[0, -1]], ends=np.vstack(ends[str(x.name)]), merge_m=merge_m) for x in named]
    joined = [x for x, met in zip(named, meets, strict=True) if met]
    again = mapped_again(lines=[x.lonlat for x in kept] + [x.lonlat for x in joined], merge_m=merge_m)[len(kept) :]
    return tuple(x for x, twice in zip(joined, again.tolist(), strict=True) if not twice)


def _meets(*, at: F64, ends: F64, merge_m: float) -> bool:
    """Whether either of a line's two ends lies within the merge distance of one of the given ends."""
    a = np.repeat(at, len(ends), axis=0)
    b = np.tile(ends, (len(at), 1))
    return bool(np.any(pair_distance(a=a, b=b) <= merge_m))


def mapped_again(*, lines: list[F64], merge_m: float) -> NDArray[np.bool_]:
    """Per line, whether it is a line mapped again: every point of it within merge_m of a line kept before it.

    Lines are taken longest first, in their given order among equal lengths, so only a kept line keeps another one
    out; all of them are measured in the frame of their bounding box.

    Args:
        lines: The lon/lat lines, (n, 2) each.
        merge_m: The merge distance, m.

    Returns:
        The (len(lines),) flags.
    """
    if not lines:
        return np.zeros(0, dtype=np.bool_)
    elif lines:
        distinct = [distinct_points(lonlat=x) for x in lines]  # a repeated point is no segment
        frame = frame_for(lonlat=np.vstack(distinct))
        return _kept_first(xy=[frame.xy_of(lonlat=x) for x in distinct], merge_m=merge_m)
    else:
        msg = "unreachable: an area holds runs or none"
        raise ValueError(msg)


def _kept_first(*, xy: list[F64], merge_m: float) -> NDArray[np.bool_]:
    """Per line in one frame, whether it lies wholly within merge_m of a line kept before it, longest first."""
    length = np.asarray([float(np.sum(segment_lengths(xy=x))) for x in xy], dtype=np.float64)
    order = np.lexsort((np.arange(len(xy)), -length))
    rank = np.empty(len(xy), dtype=np.intp)
    rank[order] = np.arange(len(xy), dtype=np.intp)
    covers: list[list[int]] = [[] for _ in xy]
    for i, j in _covering(xy=xy, rank=rank, reach=merge_m):
        covers[i].append(j)
    again = np.zeros(len(xy), dtype=np.bool_)
    for i in order.tolist():
        again[i] = any(not again[j] for j in covers[i])
    return again


def line_pieces(*, xy: list[F64], step: float) -> tuple[F64, F64, NDArray[np.intp]]:
    """Every segment of the lines cut into equal pieces no longer than the step, the lines unchanged.

    Returns:
        The pieces' (P, 2) starts, (P, 2) ends and (P,) lines.
    """
    a, b, owner = line_segments(lines=xy)
    n = np.maximum(np.ceil(np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]) / step), 1.0).astype(np.intp)
    seg = np.repeat(np.arange(len(a), dtype=np.intp), n)
    k = np.arange(len(seg), dtype=np.intp) - np.repeat(np.cumsum(n) - n, n)
    d = b[seg] - a[seg]
    return a[seg] + (k / n[seg])[:, None] * d, a[seg] + ((k + 1) / n[seg])[:, None] * d, owner[seg]


def _covering(*, xy: list[F64], rank: NDArray[np.intp], reach: float) -> list[tuple[int, int]]:
    """Every pair (i, j) of a line i lying wholly within reach of a line j taken before it, exactly.

    A piece no longer than the reach comes within reach of another only where their midpoints lie within twice the
    reach, so a k-d tree of the midpoints finds every pair that can matter.
    """
    p0, p1, owner = line_pieces(xy=xy, step=reach)
    near = cKDTree((p0 + p1) / 2).query_pairs(r=2.0 * reach, output_type="ndarray").astype(np.intp)
    a = np.concatenate((near[:, 0], near[:, 1]))
    b = np.concatenate((near[:, 1], near[:, 0]))
    before = rank[owner[b]] < rank[owner[a]]  # only a line taken before covers, never the line itself
    a, b = a[before], b[before]
    lo, hi = np.empty(len(a)), np.empty(len(a))
    for blk in row_blocks(rows=len(a), values_per_row=REACH_ROW_VALUES):
        lo[blk], hi[blk] = reach_intervals(p0=p0[a[blk]], p1=p1[a[blk]], q0=p0[b[blk]], q1=p1[b[blk]], r=reach)
    met = lo <= hi
    whole = _covered_pieces(piece=a[met], line=owner[b[met]], lo=lo[met], hi=hi[met])
    held = np.column_stack((owner[a[met][whole]], owner[b[met][whole]]))
    pairs, count = np.unique(held, axis=0, return_counts=True)
    every = count == np.bincount(owner, minlength=len(xy))[pairs[:, 0]]
    return [(int(i), int(j)) for i, j in pairs[every].tolist()]


def _covered_pieces(*, piece: NDArray[np.intp], line: NDArray[np.intp], lo: F64, hi: F64) -> NDArray[np.intp]:
    """One row of every piece and line whose parts [lo, hi] within reach of the line's pieces cover the piece.

    Sorted by piece, line and lower share, the parts of one piece and line cover it when the first starts at 0, none
    starts beyond every upper share before it, and the greatest upper share is 1.

    Returns:
        The rows.
    """
    order = np.lexsort((lo, line, piece))
    piece, line, lo, hi = piece[order], line[order], lo[order], hi[order]
    start = np.ones(len(piece), dtype=np.bool_)
    start[1:] = (piece[1:] != piece[:-1]) | (line[1:] != line[:-1])
    end = np.ones(len(piece), dtype=np.bool_)
    end[:-1] = start[1:]
    group = np.cumsum(start) - 1
    shift = 2.0 * group  # each group's shares apart from the next, so one running maximum serves them all
    reached = np.maximum.accumulate(hi + shift) - shift
    gap = np.zeros(len(piece), dtype=np.bool_)
    gap[1:] = ~start[1:] & (lo[1:] > reached[:-1])
    heads = np.flatnonzero(start)
    gapped = np.bincount(group, weights=gap, minlength=len(heads)) > 0
    whole = (lo[heads] <= 0.0) & ~gapped & (reached[np.flatnonzero(end)] >= 1.0)  # the shares are clipped to [0, 1]
    return np.asarray(order[heads[whole]], dtype=np.intp)
