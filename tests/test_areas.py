# Copyright (c) 2026 Michael Medek
"""The HF area contract: fixture areas validate and any deviation is a ContractError.

Railways are the listed exclusion; repeated alpinfans ids are distinct features unless kind, id and geometry all agree.
Real objects keep their source identity by the line they were imported with, through deletions, edits and rebuilds.
"""

import copy
from collections.abc import Callable

import numpy as np
import pytest
from backtest import session_for
from build_data import TileStats, attributes, tile_lines
from conftest import call, load_area, load_window, loaded_session, meta_of, spare_resort_ids
from sets import area as learning_area
from sets import index_row
from test_graph import SOELDEN, app_load

from skicore.api import Session
from skicore.areas import RealRun, importable, mapped_lift_type, operating, validate
from skicore.constants import ALPINFANS_LIFT_TYPE, METRES_PER_DEG
from skicore.errors import ContractError
from skicore.geo import F64, frame_for, pair_distance
from skicore.jsonvalue import Json, json_arr, json_num, json_obj, json_str, load_json
from skicore.kinds import LiftType
from skicore.loading import lift_stations, same_object_tol, same_objects
from skicore.model import Lift, Source
from skicore.polyline import points_to_polyline, resample, segment_lengths
from skicore.rules import Rules

Area = dict[str, Json]
# The pieces alpinfans maps again on the hairpin of Sölden's run 3b, by id prefix: a few metres each, lying on the
# long line, they joined two nodes about 5 m apart there.
SOELDEN_HAIRPIN = frozenset({"600aa6bcb8", "0f349527e6", "87b838f360", "bd1505bc16"})
# The step the tests sample a line at to measure its farthest point from another, m: far below every merge distance.
DENSE_M = 0.05


def _features(*, area: Area) -> list[Json]:
    return json_arr(value=area["features"], where="features")


def _props(*, feat: dict[str, Json]) -> dict[str, Json]:
    return json_obj(value=feat["properties"], where="properties")


def _geometry(*, feat: dict[str, Json]) -> dict[str, Json]:
    return json_obj(value=feat["geometry"], where="geometry")


def _first(*, area: Area, kind: str) -> dict[str, Json]:
    feats = [json_obj(value=f, where="feature") for f in _features(area=area)]
    return next(f for f in feats if _props(feat=f)["kind"] == kind)


def _coords(*, feat: dict[str, Json]) -> list[Json]:
    return json_arr(value=_geometry(feat=feat)["coordinates"], where="coordinates")


def _point(*, value: Json) -> tuple[float, float]:
    lon, lat = json_arr(value=value, where="position")
    return json_num(value=lon, where="lon"), json_num(value=lat, where="lat")


def _unknown_kind(a: Area) -> None:
    _props(feat=_first(area=a, kind="run"))["kind"] = "trail"


def _missing_id(a: Area) -> None:
    _props(feat=_first(area=a, kind="lift")).pop("id")


def _non_finite_coordinate(a: Area) -> None:
    json_arr(value=_coords(feat=_first(area=a, kind="run"))[0], where="position")[0] = float("nan")


def _unknown_lift_type(a: Area) -> None:
    _props(feat=_first(area=a, kind="lift"))["type"] = "zipline"


def _missing_bbox(a: Area) -> None:
    a.pop("bbox")


def _negative_capacity(a: Area) -> None:
    _props(feat=_first(area=a, kind="lift"))["capacity"] = -1200


def _negative_occupancy(a: Area) -> None:
    _props(feat=_first(area=a, kind="lift"))["occupancy"] = -4


def _duplicate_feature(a: Area) -> None:
    feats = _features(area=a)
    feats.append(copy.deepcopy(feats[0]))


@pytest.mark.parametrize("name", ["hochzeiger", "lermoos", "biberwier"])
def test_every_fixture_area_validates(name: str) -> None:
    a = validate(geojson=load_area(name=name))
    assert a.lifts
    assert a.runs


@pytest.mark.parametrize(
    "mutate",
    [
        _unknown_kind,
        _missing_id,
        _non_finite_coordinate,
        _unknown_lift_type,
        _missing_bbox,
        _duplicate_feature,
        _negative_capacity,
        _negative_occupancy,
    ],
    ids=[
        "unknown kind",
        "missing id",
        "non-finite coordinate",
        "unknown lift type",
        "missing bbox",
        "duplicate feature",
        "negative capacity",  # regression: learning read a negative published value as unpublished
        "negative occupancy",
    ],
)
def test_a_broken_contract_is_a_contract_error(mutate: Callable[[Area], None]) -> None:
    area = copy.deepcopy(load_area(name="hochzeiger"))
    mutate(area)
    with pytest.raises(ContractError):
        validate(geojson=area)


@pytest.mark.parametrize("af_type", ["railway", "rope_tow", "magic_carpet"])
def test_railways_and_childrens_lifts_are_the_listed_exclusions(af_type: str) -> None:
    """Owner rule: children's lifts (rope tows, moving carpets) are never imported, like railways."""
    area = copy.deepcopy(load_area(name="hochzeiger"))
    props = _props(feat=_first(area=area, kind="lift"))
    props["type"] = af_type
    data = validate(geojson=area)
    assert props["id"] in data.excluded
    assert props["id"] not in {x.source_id for x in data.lifts}


@pytest.mark.parametrize("af_type", ["goods", "zip_line"])
def test_a_material_ropeway_or_zip_line_type_is_a_contract_error(af_type: str) -> None:
    """Material ropeways and zip lines have no type in OpenSkiMap's closed set; one arriving is a contract change."""
    area = copy.deepcopy(load_area(name="hochzeiger"))
    _props(feat=_first(area=area, kind="lift"))["type"] = af_type
    with pytest.raises(ContractError, match="outside the lift-type table"):
        validate(geojson=area)


def test_a_feature_carries_every_source_attribute_and_null_where_the_source_omits_one() -> None:
    """Regression: the build copied a fixed key list and wrote an invented 0 or "" for an omitted attribute."""
    stats = TileStats()
    props: dict[str, Json] = {"id": "l", "ref": 7, "ele_max": 2100, "operator": "Bergbahnen"}
    out = attributes(props=props, kind="lift", keys=("id", "ref", "ele_min", "ele_max"), stats=stats)
    assert out == {"id": "l", "ref": "7", "ele_max": 2100, "operator": "Bergbahnen", "ele_min": None}
    assert stats.omitted == {"lift.ele_min": 1}
    area = copy.deepcopy(load_area(name="hochzeiger"))
    lift = _props(feat=_first(area=area, kind="lift"))
    lift |= {"ele_min": None, "operator": "Bergbahnen"}
    assert lift["id"] in {x.source_id for x in validate(geojson=area).lifts}
    lift["capacity"] = None  # a number the planner reads: alpinfans publishes 0 for an unpublished one, never null
    with pytest.raises(ContractError, match="capacity"):
        validate(geojson=area)


def test_a_repeated_id_with_other_geometry_is_a_distinct_feature() -> None:
    """Regression: alpinfans ids are not unique (a run and a rope tow, or two runs, share one)."""
    area = copy.deepcopy(load_area(name="hochzeiger"))
    run = copy.deepcopy(_first(area=area, kind="run"))
    moved: list[Json] = []
    for p in _coords(feat=run):
        lon, lat = _point(value=p)
        moved.append([lon + 0.01, lat])
    _geometry(feat=run)["coordinates"] = moved
    _features(area=area).append(run)
    assert len(validate(geojson=area).runs) == len(validate(geojson=load_area(name="hochzeiger")).runs) + 1


def test_the_planner_designs_with_operating_lifts_and_downhill_runs(rules: Rules) -> None:
    area = copy.deepcopy(load_area(name="hochzeiger"))
    _props(feat=_first(area=area, kind="lift"))["status"] = "disused"
    _props(feat=_first(area=area, kind="run"))["use"] = "nordic"
    full, used = validate(geojson=area), importable(area=validate(geojson=area), merge_m=rules.hubs.merge_m)
    assert len(used.lifts) == len([x for x in full.lifts if x.status == "operating"])
    assert all(r.use == "downhill" and r.status == "operating" for r in used.runs)


def test_a_lift_mapped_as_a_closed_loop_gets_its_farthest_vertices_as_stations() -> None:
    """Regression: a real lift mapped as a loop whose first and last points coincide must load."""
    area = copy.deepcopy(load_area(name="hochzeiger"))
    lift = _first(area=area, kind="lift")
    line = _coords(feat=lift)
    lift["geometry"] = {"type": "LineString", "coordinates": [line[0], line[-1], line[0]]}
    data = validate(geojson=area)
    real = next(x for x in data.lifts if x.source_id == _props(feat=lift)["id"])
    st = lift_stations(lift=real)
    assert {(st.item(0, 0), st.item(0, 1)), (st.item(1, 0), st.item(1, 1))} == {
        _point(value=line[0]),
        _point(value=line[-1]),
    }


@pytest.mark.parametrize("af_type", sorted(k for k, t in ALPINFANS_LIFT_TYPE.items() if t == LiftType.AERIAL_TRAM))
def test_every_alpinfans_shuttle_type_loads_and_builds_as_an_aerial_tram(rules_text: str, af_type: str) -> None:
    """Owner rule: the planner has no rail shuttle; a real one loads as an aerial tram, a known limitation."""
    area = copy.deepcopy(load_area(name="hochzeiger"))
    lift = _first(area=area, kind="lift")
    _props(feat=lift)["type"] = af_type
    s = loaded_session(rules_text=rules_text, areas=[area], win=load_window(name="hochzeiger"))
    lid = next(k for k, x in s.model.lifts.items() if x.source_id == _props(feat=lift)["id"])
    assert s.model.lifts[lid].lift_type == LiftType.AERIAL_TRAM
    assert s.der().lifts[lid].geo.lift_type == LiftType.AERIAL_TRAM
    assert {t.value for t in LiftType} == {"surface_lift", "chairlift", "gondola", "three_s", "aerial_tram"}


@pytest.mark.parametrize(
    ("af_type", "places", "lift_type"),
    [
        ("gondola", 28.0, LiftType.THREE_S),
        ("gondola", 20.0, LiftType.THREE_S),
        ("gondola", 19.0, LiftType.GONDOLA),
        ("gondola", 0.0, LiftType.GONDOLA),
        ("mixed_lift", 28.0, LiftType.GONDOLA),
        ("cable_car", 30.0, LiftType.AERIAL_TRAM),
    ],
)
def test_an_alpinfans_gondola_of_twenty_places_or_more_loads_as_a_3s_lift(
    rules_text: str, af_type: str, places: float, lift_type: LiftType
) -> None:
    """Owner rule: alpinfans maps a 3S lift as a gondola, so a gondola of at least 20 places per cabin is a 3S lift.

    A funitel of as large cabins loads as one too; a gondola of fewer or unpublished places, any other type, and a
    cable car of as many keep their own type.
    """
    assert mapped_lift_type(af_type=af_type, occupancy=places) == lift_type
    area = copy.deepcopy(load_area(name="hochzeiger"))
    lift = _first(area=area, kind="lift")
    _props(feat=lift)["type"] = af_type
    _props(feat=lift)["occupancy"] = places
    s = loaded_session(rules_text=rules_text, areas=[area], win=load_window(name="hochzeiger"))
    lid = next(k for k, x in s.model.lifts.items() if x.source_id == _props(feat=lift)["id"])
    assert s.model.lifts[lid].lift_type == lift_type


def _area_of(*, aid: str, features: list[Json]) -> Area:
    """A small extra area holding the given features."""
    return {**load_area(name="hochzeiger"), "id": aid, "name": aid, "features": features}


def _load(*, session: Session, areas: list[Area]) -> None:
    win = load_window(name="hochzeiger")
    out = call(
        session=session,
        method="load_areas",
        args={"areas": areas, "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
    )
    assert "state" in out, out.value


def _shifted(*, feat: dict[str, Json], east_m: float, fid: str) -> dict[str, Json]:
    """A copy of a run feature under another id, shifted east by east_m."""
    line = [_point(value=p) for p in _coords(feat=feat)]
    east = east_m / (METRES_PER_DEG * float(np.cos(np.radians(float(np.mean([p[1] for p in line]))))))
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [[round(lon + east, 6), lat] for lon, lat in line]},
        "properties": {**_props(feat=feat), "id": fid, "area": "other"},
    }


def test_a_distinct_run_beside_a_deleted_one_is_imported_on_every_later_load(hochzeiger: Session) -> None:
    """Regression: a deletion competes with every loaded and incoming feature, not only the incoming ones.

    The deleted run is still loaded, so a distinct run lying within the same-object tolerance of it, loaded later, is
    never taken for the deleted one, on the first later load or on the next.
    """
    slope = next(x for x in hochzeiger.model.slopes.values() if len(x.sources) == 1)
    feats = [json_obj(value=f, where="feature") for f in _features(area=load_area(name="hochzeiger"))]
    feat = next(f for f in feats if _props(feat=f)["id"] == slope.source_id)
    call(session=hochzeiger, method="delete_object", args={"object_id": slope.id}, buf=None)
    (gone,) = hochzeiger.model.deleted
    near = _shifted(feat=feat, east_m=6.0, fid="near")
    beside = Source(id="near", line=np.asarray([_point(value=p) for p in _coords(feat=near)]))
    tol = same_object_tol(rules=hochzeiger.rules)
    assert same_objects(stored=[gone.source], fresh=[beside], tol=tol) == {0: 0}  # alone, it would be taken for it
    other, third = spare_resort_ids()  # extra loaded resorts, as a search loads only resorts of the index
    _load(session=hochzeiger, areas=[_area_of(aid=other, features=[near])])
    far = _shifted(feat=feat, east_m=-6.0, fid="far")
    _load(session=hochzeiger, areas=[_area_of(aid=third, features=[far])])
    ids = {x.source_id for x in hochzeiger.model.slopes.values()}
    assert {"near", "far"} <= ids
    assert slope.source_id not in ids
    assert [d.source.id for d in hochzeiger.model.deleted] == [slope.source_id]


def _rebuilt(*, area: Area) -> Area:
    """The area after a data rebuild that gave every feature a new id."""
    feats: list[Json] = []
    for f in _features(area=area):
        feat = json_obj(value=f, where="feature")
        props = _props(feat=feat)
        feats.append({**feat, "properties": {**props, "id": f"v2-{json_str(value=props['id'], where='id')}"}})
    return {**area, "features": feats}


def test_an_edited_real_lift_and_a_deletion_keep_their_source_after_a_rebuild_changes_the_ids(
    hochzeiger: Session, rules_text: str
) -> None:
    """Regression: a real object is re-matched by the line it was imported with, never by its edited geometry."""

    def lengthened(*, lift: Lift) -> bool:
        """Move the lift's top 40 m on along its line; whether the session took the move."""
        bottom, top = hochzeiger.model.nodes[lift.bottom].lonlat, hochzeiger.model.nodes[lift.top].lonlat
        to = top + (top - bottom) * 40.0 / float(np.hypot(*((top - bottom) * (METRES_PER_DEG, METRES_PER_DEG))))
        out = call(session=hochzeiger, method="move_node", args={"node_id": lift.top, "to": to.tolist()}, buf=None)
        return "state" in out

    # Lazily, lift by lift, so the moves stop at the first one taken, as the loop's break did.
    real = [x for x in hochzeiger.model.lifts.values() if x.sources]
    moved = next((hochzeiger.model.lifts[lift.id] for lift in real if lengthened(lift=lift)), None)
    assert moved is not None
    (source,) = moved.sources
    stations = np.vstack([hochzeiger.model.nodes[moved.bottom].lonlat, hochzeiger.model.nodes[moved.top].lonlat])
    tol = same_object_tol(rules=hochzeiger.rules)
    assert not same_objects(stored=[source], fresh=[Source(id="x", line=stations)], tol=tol)  # edited away
    gone = next(x for x in hochzeiger.model.slopes.values() if len(x.sources) == 1)
    call(session=hochzeiger, method="delete_object", args={"object_id": gone.id}, buf=None)
    text = call(session=hochzeiger, method="save", args={}, buf=None)["project_json"].text
    area = _rebuilt(area=load_area(name="hochzeiger"))
    win = load_window(name="hochzeiger")
    s = loaded_session(rules_text=rules_text, areas=[area], win=win)
    out = call(
        session=s,
        method="load_project",
        args={"project_json": text, "areas": [area], "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
    )
    assert "state" in out, out.value
    (again,) = s.model.lifts[moved.id].sources
    assert again.id == f"v2-{source.id}"
    np.testing.assert_array_equal(again.line, source.line)
    assert [d.source.id for d in s.model.deleted] == [f"v2-{gone.source_id}"]  # it stays deleted under its new id
    # Every real object, edited or not, is matched to its own rebuilt feature.
    assert all(src.id.startswith("v2-") for x in s.model.lifts.values() for src in x.sources)
    assert all(src.id.startswith("v2-") for x in s.model.slopes.values() for src in x.sources)


def test_a_polygon_lift_fails_the_data_build_and_a_polygon_run_is_the_one_skip() -> None:
    """Regression: only a polygon run (a piste area) is an allowed exclusion; a polygon lift breaks the contract."""
    ring: Json = [[[0, 0], [1, 0], [1, 1], [0, 0]]]
    assert tile_lines(geometry={"type": "Polygon", "coordinates": ring}, kind="run", fid="r", where="tile") is None
    polygons: tuple[tuple[str, Json], ...] = (("Polygon", ring), ("MultiPolygon", [ring]))
    for gtype, coords in polygons:
        with pytest.raises(SystemExit, match="lift"):
            tile_lines(geometry={"type": gtype, "coordinates": coords}, kind="lift", fid="l", where="tile")


def test_the_data_build_restores_an_integer_text_and_rejects_a_boolean_one() -> None:
    """Regression: a boolean passed the integer-to-text allowance (bool is an int subclass) and became "True"."""
    keys = ("id", "ref")
    stats = TileStats()
    assert attributes(props={"id": "r", "ref": 7}, kind="run", keys=keys, stats=stats)["ref"] == "7"
    with pytest.raises(SystemExit, match="ref"):
        attributes(props={"id": "r", "ref": True}, kind="run", keys=keys, stats=stats)


def test_an_index_row_with_a_fractional_or_boolean_lift_count_is_a_contract_error() -> None:
    """Regression: the lift count went through int() of a number, so a fractional count was silently truncated."""
    row: list[Json] = ["a", "A", "AT", 10.0, 47.0, [9.9, 46.9, 10.1, 47.1], 12, 30.5]
    assert index_row(value=row).n_lifts == 12
    for bad in (12.5, True):
        with pytest.raises(ContractError, match="nLifts"):
            index_row(value=[*row[:6], bad, row[7]])


def test_a_json_object_that_repeats_a_key_is_a_contract_error_not_its_last_value() -> None:
    """Regression: the parser kept the last value of a repeated key, so a broken file passed as a different one."""
    assert load_json(text='{"a": 1, "b": {"c": 2}}') == {"a": 1, "b": {"c": 2}}
    with pytest.raises(ContractError, match=r"repeats the keys \['a'\]"):
        load_json(text='{"a": 1, "b": 2, "a": 3}')
    with pytest.raises(ContractError, match=r"repeats the keys \['c'\]"):
        load_json(text='[{"c": 1, "c": 1}]')


def test_json_nested_beyond_the_parser_limit_is_a_contract_error() -> None:
    """Regression: a deeply nested document raised RecursionError, not a data fault the crash screen names."""
    # The parser's limit is the C stack, which differs by platform (macOS fails near 1e5, Linux parses 1e5 fine):
    # ten million levels leave under one byte of an 8 MiB stack per level, beyond every platform's limit.
    depth = 10_000_000
    with pytest.raises(ContractError, match="nests deeper than the parser allows"):
        load_json(text="[" * depth + "]" * depth)


def _length(*, run: RealRun) -> float:
    frame = frame_for(lonlat=run.lonlat)
    return float(np.sum(segment_lengths(xy=frame.xy_of(lonlat=run.lonlat))))


def _farthest(*, line: F64, of: F64) -> float:
    """How far the farthest point of a lon/lat line lies from another line, sampled densely in their frame."""
    frame = frame_for(lonlat=np.vstack((line, of)))
    points = resample(xy=frame.xy_of(lonlat=line), step=DENSE_M)
    return float(np.amax(points_to_polyline(points_xy=points, line_xy=frame.xy_of(lonlat=of))[0]))


def _sources(*, session: Session) -> set[str]:
    """The alpinfans ids of every loaded slope's sources."""
    return {src.id for x in session.model.slopes.values() for src in x.sources}


def _run_feature(*, like: dict[str, Json], fid: str, coordinates: list[Json]) -> dict[str, Json]:
    """A run feature with another's attributes under its own id and line."""
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coordinates},
        "properties": {**_props(feat=like), "id": fid},
    }


def _bent(*, line: list[Json], at: int, by_m: float) -> list[Json]:
    """The line's vertices around one, that vertex moved square to the line there by by_m."""
    (a_lon, a_lat), (lon, lat), (b_lon, b_lat) = (_point(value=line[k]) for k in (at - 1, at, at + 1))
    kx = METRES_PER_DEG * float(np.cos(np.radians(lat)))
    dx, dy = (b_lon - a_lon) * kx, (b_lat - a_lat) * METRES_PER_DEG
    norm = float(np.hypot(dx, dy))
    moved: list[Json] = [round(lon - dy / norm * by_m / kx, 6), round(lat + dx / norm * by_m / METRES_PER_DEG, 6)]
    return [*line[at - 2 : at], moved, *line[at + 1 : at + 3]]


def test_a_piste_mapped_again_loads_once_and_one_reaching_beyond_the_merge_distance_loads(
    rules_text: str, rules: Rules
) -> None:
    """Owner rule: a piste mapped again on a longer one, or on an equally long one listed before it, never loads.

    Such a piste lies over its whole length within the merge distance of the other, and the dataset keeps it. A piece
    on the longest run's line is left out, the same piece bent beyond the merge distance at one vertex loads, and of
    the longest run and its twin listed before it only the twin loads.
    """
    area = copy.deepcopy(load_area(name="hochzeiger"))
    feats = [json_obj(value=f, where="feature") for f in _features(area=area)]
    used = importable(area=validate(geojson=area), merge_m=rules.hubs.merge_m)
    longest = max(used.runs, key=lambda r: _length(run=r))
    feat = next(f for f in feats if _props(feat=f)["id"] == longest.source_id)
    line = _coords(feat=feat)
    k = len(line) // 2
    on = _run_feature(like=feat, fid="on", coordinates=line[k - 2 : k + 3])
    bent = _run_feature(like=feat, fid="bent", coordinates=_bent(line=line, at=k, by_m=2.0 * rules.hubs.merge_m))
    twin = _run_feature(like=feat, fid="twin", coordinates=line)
    area["features"] = [twin, *feats, on, bent]
    data = {r.source_id: r for r in validate(geojson=area).runs}
    assert _farthest(line=data["on"].lonlat, of=longest.lonlat) <= rules.hubs.merge_m
    assert _farthest(line=data["bent"].lonlat, of=longest.lonlat) > rules.hubs.merge_m
    loaded = _sources(session=loaded_session(rules_text=rules_text, areas=[area], win=load_window(name="hochzeiger")))
    assert {"twin", "bent"} <= loaded
    assert not {"on", longest.source_id} & loaded


def test_soeldens_run_3b_mapped_again_in_short_pieces_loads_once_with_only_real_junctions(
    rules_text: str, rules: Rules
) -> None:
    """Regression (owner, Sölden): alpinfans maps run 3b once whole and again as short pieces lying on its line.

    Each piece loaded as a slope of its own, and their ends on the long line made in-between nodes there, two of them
    about 5 m apart at the hairpin. No piece mapped again loads, every node of the long line is a lift station or a
    junction with another piste, and no two of them are one place. Learning reads raw data only, so the learning set
    reads exactly the operating pistes, the pieces mapped again among them.
    """
    load = app_load(area_id=SOELDEN)
    data = validate(geojson=load.areas[0])
    named = [r for r in data.runs if r.name == "3b"]
    long = max(named, key=lambda r: _length(run=r))
    near = {
        r.source_id for r in named if r is not long and _farthest(line=r.lonlat, of=long.lonlat) <= rules.hubs.merge_m
    }
    assert {k[:10] for k in near} >= SOELDEN_HAIRPIN  # the dataset keeps every piece as alpinfans maps it
    s = session_for(rules_text=rules_text, areas=load.areas, win=load.window)
    loaded = _sources(session=s)
    assert long.source_id in loaded
    assert not loaded & near
    learned = {r.source_id for r in learning_area(area_id=SOELDEN).runs}
    assert learned == {r.source_id for r in operating(area=data).runs}
    assert near <= learned
    assert loaded < learned
    (slope,) = [x for x in s.model.slopes.values() if any(src.id == long.source_id for src in x.sources)]
    stations = {n for x in s.model.lifts.values() for n in (x.bottom, x.top)}
    others = [x for x in s.model.slopes.values() if x.id != slope.id]
    assert all(n in stations or any(n in x.nodes for x in others) for n in slope.nodes)
    lonlat = s.model.lonlats(ids=slope.nodes)
    i, j = np.triu_indices(len(lonlat), k=1)
    assert float(np.amin(pair_distance(a=lonlat[i], b=lonlat[j]))) > rules.hubs.merge_m
