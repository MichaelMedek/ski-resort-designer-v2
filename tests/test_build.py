# Copyright (c) 2026 Michael Medek
"""The data build gives an area the unassigned features of its real network, decided by the geometry alone."""

import math

from build_data import Build, GeoFeature, attach_unassigned, searchable
from conftest import load_area
from sets import HF_DIR, index_json

from skicore.areas import validate
from skicore.constants import METRES_PER_DEG
from skicore.jsonvalue import Json, json_arr, json_obj, json_str, load_json

MERGE_M = 44.0
LAT = 47.0
EAST_PER_M = 1.0 / (METRES_PER_DEG * math.cos(math.radians(LAT)))  # degrees of longitude per metre at LAT


def _run(*, fid: str, line: list[list[float]], status: str) -> GeoFeature:
    props: dict[str, Json] = {"kind": "run", "id": fid, "name": fid, "ref": "", "diff": "intermediate"}
    props |= {"use": "downhill", "groom": "classic", "status": status, "conv": "", "area": "", "lit": 0, "oneway": 0}
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": line}, "properties": props}


def _south(*, lon: float, lat: float, m: float) -> list[list[float]]:
    return [[round(lon, 6), round(lat, 6)], [round(lon, 6), round(lat - m / METRES_PER_DEG, 6)]]


def _east(*, lon: float, m: float) -> float:
    return lon + m * EAST_PER_M


def test_an_unassigned_run_joins_the_area_whose_network_it_continues_and_a_lone_one_stays() -> None:
    """Regression: Ischgl's own valley runs were unassigned in alpinfans and so never loaded with Ischgl."""
    own = _run(fid="own", line=_south(lon=10.0, lat=LAT, m=1000.0), status="operating")
    mid = LAT - 500.0 / METRES_PER_DEG
    # Starts 20 m beside the middle of the area's run: within the merge distance, so it continues that network.
    branch = _run(fid="branch", line=_south(lon=_east(lon=10.0, m=20.0), lat=mid, m=800.0), status="operating")
    # Starts at the end of the branch: it joins through it.
    chained = _run(
        fid="chained",
        line=_south(lon=_east(lon=10.0, m=20.0), lat=mid - 800.0 / METRES_PER_DEG, m=400.0),
        status="operating",
    )
    # 500 m away from everything: it stays unassigned, as Vättnerberg does beside Pizol.
    lone = _run(fid="lone", line=_south(lon=_east(lon=10.0, m=500.0), lat=LAT, m=600.0), status="operating")
    # Touches the area's run but is no piste the planner designs with: it joins nothing.
    closed = _run(fid="closed", line=_south(lon=_east(lon=10.0, m=-20.0), lat=mid, m=300.0), status="abandoned")
    b = Build(areas={"A": [own]}, cells={"1_1": [branch, chained, lone, closed]}, report={})
    out, attached = attach_unassigned(b=b, merge_m=MERGE_M)
    assert [f["properties"]["id"] for f in attached["A"]] == ["branch", "chained"]
    assert [f["properties"]["id"] for f in out.areas["A"]] == ["own", "branch", "chained"]
    assert [f["properties"]["id"] for f in out.cells["1_1"]] == ["lone", "closed"]


def test_the_index_offers_only_named_areas_the_planner_designs_with() -> None:
    """Regression: the index listed unnamed areas and ones without a designable lift or piste (a second Ski Arlberg)."""
    area = load_area(name="hochzeiger")
    assert searchable(area=validate(geojson=area))
    assert not searchable(area=validate(geojson={**area, "name": " "}))
    feats = json_arr(value=area["features"], where="features")
    lifts = [
        f for f in feats if json_obj(value=json_obj(value=f, where="f")["properties"], where="p")["kind"] == "lift"
    ]
    assert not searchable(area=validate(geojson={**area, "features": []}))
    kids: list[Json] = []
    for f in lifts:
        lift = json_obj(value=f, where="f")
        kids.append({**lift, "properties": {**json_obj(value=lift["properties"], where="p"), "type": "rope_tow"}})
    assert not searchable(area=validate(geojson={**area, "features": kids}))
    assert searchable(area=validate(geojson={**area, "features": lifts}))


def test_the_built_index_lists_exactly_the_written_areas_a_search_offers() -> None:
    """Regression: the index offered 0-feature umbrella and duplicate entries (Avoriaz, a second Ski Arlberg)."""
    listed = {json_str(value=json_arr(value=r, where="row")[0], where="id") for r in index_json()}
    written = {p.stem: p for p in (HF_DIR / "areas").glob("*/*.geojson")}
    assert listed <= set(written)
    offered = {aid for aid, p in written.items() if searchable(area=validate(geojson=load_json(text=p.read_text())))}
    assert offered == listed
