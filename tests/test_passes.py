# Copyright (c) 2026 Michael Medek
"""Nodes stand only where they matter: an import joins the slope pieces of every pass-through node into one slope."""

import itertools
import json

import numpy as np
import pytest
from backtest import session_for
from conftest import call, load_area, load_window, loaded_session, meta_of, no_progress, spare_resort_ids
from sets import area, area_json, area_window

from skicore.api import Session, new_session
from skicore.errors import ContractError
from skicore.geo import F64, frame_for, pair_distance
from skicore.jsonvalue import Json, json_arr, json_line, json_obj, json_str, load_json
from skicore.kinds import RunClass
from skicore.model import Slope
from skicore.passes import pass_nodes
from skicore.polyline import cumulative_length

SOELDEN = "78e5f98d8527df7216b08962f372659abcd4f711"
RETTENBACH_M = 300.0  # how close run 30 passes the Schwarze Schneid I valley station at the Rettenbach car park


def _runs(*, a: dict[str, Json]) -> list[dict[str, Json]]:
    """The run features of an area file."""
    feats = [json_obj(value=f, where="feature") for f in json_arr(value=a["features"], where="features")]
    return [f for f in feats if json_obj(value=f["properties"], where="properties")["kind"] == "run"]


def _name_of(*, a: dict[str, Json]) -> dict[str, str]:
    """Every run feature's name by its id."""
    props = [json_obj(value=f["properties"], where="properties") for f in _runs(a=a)]
    return {json_str(value=p["id"], where="id"): json_str(value=p["name"], where="name") for p in props}


def _joined(*, s: Session) -> list[Slope]:
    """The slopes the import joined at pass-through nodes: those with more than one source."""
    return [x for x in s.model.slopes.values() if len(x.sources) > 1]


def _arc(*, line: F64) -> F64:
    """The length along a lon/lat line at each of its vertices, m."""
    return cumulative_length(xy=frame_for(lonlat=line).xy_of(lonlat=line))


def _no_pass_through(*, s: Session) -> bool:
    """Whether no node of the design is one where just one slope piece arrives and one leaves, without a station."""
    return not pass_nodes(model=s.model, among=frozenset(s.model.nodes), link_m=s.rules.hubs.link_m)


def _save(*, s: Session) -> str:
    """The session's design as its project file."""
    return call(session=s, method="save", args={}, buf=None)["project_json"].text


def test_two_pieces_of_different_names_join_under_the_longer_ones_name_and_keep_both_sources(
    hochzeiger: Session,
) -> None:
    """Owner rule: Hochzeiger's zur Stalderhütte runs on as the slightly longer zur Talabfahrt, nothing else meeting.

    The joined slope takes the longer piece's name and difficulty and keeps the shorter piece's source before its own,
    in skiing order, each with the line it was imported with; no pass-through node is left. (The short stub of the
    Sechszeiger-Abfahrt that ran on as the Familienabfahrt lies on its own long line, a piste mapped again that never
    loads, so that pass-through is gone.)
    """
    names = _name_of(a=load_area(name="hochzeiger"))
    (slope,) = _joined(s=hochzeiger)
    short, long = slope.sources
    assert [names[short.id], names[long.id]] == ["zur Stalderhütte", "zur Talabfahrt"]
    assert (slope.name, slope.difficulty) == ("zur Talabfahrt", RunClass.RED)
    assert _arc(line=short.line)[-1] < _arc(line=long.line)[-1]
    assert pair_distance(a=short.line[-1:], b=long.line[:1]).item(0) <= hochzeiger.rules.hubs.merge_m
    assert _no_pass_through(s=hochzeiger)


def _cut(*, line: F64, at_m: tuple[float, ...]) -> list[F64]:
    """A line cut at the vertices nearest the given lengths along it, each piece ending where the next starts."""
    arc = _arc(line=line)
    cuts = [0, *(int(np.argmin(np.abs(arc - m))) for m in at_m), len(line) - 1]
    return [line[a : b + 1] for a, b in itertools.pairwise(cuts)]


def _pieces_area(*, line: F64) -> tuple[dict[str, Json], F64]:
    """An area of three runs cut from a line at 300, 550 and 950 m along it, and the rest of the line below them."""
    top, mid, low, rest = _cut(line=line, at_m=(300.0, 550.0, 950.0))
    base = json_obj(value=_runs(a=load_area(name="hochzeiger"))[0]["properties"], where="properties")
    runs = (("top", "Oben", "easy", top), ("mid", "Mitte", "easy", mid), ("low", "Unten", "intermediate", low))
    features: list[Json] = [
        {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": piece.tolist()},
            "properties": {**base, "id": rid, "name": name, "diff": diff, "area": "pieces"},
        }
        for rid, name, diff, piece in runs
    ]
    aid, _ = spare_resort_ids()
    return {**load_area(name="hochzeiger"), "id": aid, "name": aid, "features": features}, rest


def test_a_chain_of_three_pieces_takes_its_single_longest_piece_and_a_drawn_pass_through_stays(
    hochzeiger: Session, rules_text: str
) -> None:
    """Owner rule: a chain of pieces of about 300, 250 and 400 m joins at once under its 400 m piece, never pairwise.

    The two upper pieces together are longer than the lowest, which still sets the name, the difficulty and the id. A
    slope the user draws on from the joined slope's foot keeps its node there: only the import joins pass-throughs.
    """
    names = _name_of(a=load_area(name="hochzeiger"))
    mapped = [
        src.line for x in hochzeiger.model.slopes.values() for src in x.sources if names[src.id] == "Familienabfahrt"
    ]
    family = max(mapped, key=lambda line: float(_arc(line=line)[-1]))
    pieces, rest = _pieces_area(line=family)  # the longest Familienabfahrt as mapped, in its skiing direction
    lines = [json_obj(value=f["geometry"], where="geometry")["coordinates"] for f in _runs(a=pieces)]
    lengths = [float(_arc(line=json_line(value=x, cols=2, where="run"))[-1]) for x in lines]
    assert lengths[2] == max(lengths) < lengths[0] + lengths[1]
    s = loaded_session(rules_text=rules_text, areas=[pieces], win=load_window(name="hochzeiger"))
    (slope,) = s.model.slopes.values()
    assert [src.id for src in slope.sources] == ["top", "mid", "low"]
    assert (slope.id, slope.name, slope.difficulty) == ("s3", "Unten", RunClass.RED)  # the pieces import in order
    assert len(slope.nodes) == 2
    out = call(session=s, method="route_slope", args={"sketch": rest.tolist()}, buf=None)
    assert "state" in out, out.value
    assert s.model.slopes[out["slope_id"].text].nodes[0] == slope.nodes[-1]
    assert pass_nodes(model=s.model, among=frozenset(s.model.nodes), link_m=s.rules.hubs.link_m) == [slope.nodes[-1]]


def _rebuilt(*, a: dict[str, Json]) -> dict[str, Json]:
    """The area after a data rebuild that gave every feature a new id."""
    feats: list[Json] = []
    for f in json_arr(value=a["features"], where="features"):
        feat = json_obj(value=f, where="feature")
        props = json_obj(value=feat["properties"], where="properties")
        feats.append({**feat, "properties": {**props, "id": f"v2-{json_str(value=props['id'], where='id')}"}})
    return {**a, "features": feats}


def _reloaded(*, rules_text: str, project: str) -> Session:
    """A design loaded onto Hochzeiger after a data rebuild that changed every feature id."""
    rebuilt = _rebuilt(a=load_area(name="hochzeiger"))
    win = load_window(name="hochzeiger")
    s = loaded_session(rules_text=rules_text, areas=[rebuilt], win=win)
    args = {"project_json": project, "areas": [rebuilt], "dem_meta": meta_of(win=win)}
    out = call(session=s, method="load_project", args=args, buf=win.buffer())
    assert "state" in out, out.value
    return s


def test_a_joined_slope_keeps_every_source_through_a_save_a_rebuild_and_its_deletion(
    hochzeiger: Session, rules_text: str
) -> None:
    """Owner rule: a joined slope is re-matched part by part, and deleting it leaves every part deleted once.

    The project file holds every part's source in skiing order; after a rebuild changed every id a load re-matches
    each part to its own feature, and a deleted joined slope stays deleted, no part of it imported again.
    """
    (slope,) = _joined(s=hochzeiger)
    ids = [src.id for src in slope.sources]
    text = _save(s=hochzeiger)
    stored = json_obj(value=json_obj(value=load_json(text=text), where="project")["slopes"], where="slopes")[slope.id]
    sources = json_arr(value=json_obj(value=stored, where="slope")["sources"], where="sources")
    assert [json_obj(value=x, where="source")["id"] for x in sources] == ids
    again = _reloaded(rules_text=rules_text, project=text)
    assert [src.id for src in again.model.slopes[slope.id].sources] == [f"v2-{k}" for k in ids]
    call(session=hochzeiger, method="delete_object", args={"object_id": slope.id}, buf=None)
    assert [d.source.id for d in hochzeiger.model.deleted] == ids
    gone = _reloaded(rules_text=rules_text, project=_save(s=hochzeiger))
    assert [d.source.id for d in gone.model.deleted] == [f"v2-{k}" for k in ids]
    assert not {f"v2-{k}" for k in ids} & {src.id for x in gone.model.slopes.values() for src in x.sources}


@pytest.mark.parametrize("broken", ["a source for sources", "two sources of a lift", "a source without its line"])
def test_a_project_file_with_broken_sources_is_a_contract_error(
    hochzeiger: Session, rules_text: str, broken: str
) -> None:
    """Fail fast: sources are a list of {id, line}, one per imported feature, and a lift is imported from one."""
    doc = json_obj(value=load_json(text=_save(s=hochzeiger)), where="project")
    (sid,) = [x.id for x in _joined(s=hochzeiger)]
    slope = json_obj(value=json_obj(value=doc["slopes"], where="slopes")[sid], where="slope")
    sources = json_arr(value=slope["sources"], where="sources")
    lid = next(k for k, x in sorted(hochzeiger.model.lifts.items()) if x.sources)
    lift = json_obj(value=json_obj(value=doc["lifts"], where="lifts")[lid], where="lift")
    if broken == "a source for sources":
        slope["sources"] = sources[0]
    elif broken == "two sources of a lift":
        lift["sources"] = [*json_arr(value=lift["sources"], where="sources"), sources[0]]
    elif broken == "a source without its line":
        del json_obj(value=sources[0], where="source")["line"]
    else:
        msg = f"unreachable: unknown breakage {broken}"
        raise ValueError(msg)
    with pytest.raises(ContractError):
        call(
            session=new_session(rules_json=rules_text, progress=no_progress),
            method="design_summary",
            args={"project_json": json.dumps(doc)},
            buf=None,
        )


@pytest.mark.slow
def test_run_30_beside_the_rettenbach_car_park_is_one_slope_without_its_two_pass_through_nodes(
    rules_text: str,
) -> None:
    """Regression (owner, Sölden): two nodes on the blue run 30 beside the Rettenbach car park passed it through.

    Their walks to the Gletscherexpress and Schwarze Schneid I valley stations gave no lift a way the run beside them
    does not give, so the mapped pieces of run 30 there that load are one slope, and no pass-through node is left; its
    17 m stub lies within the merge distance of the next piece, a piste mapped again that never loads.
    """
    a = area(area_id=SOELDEN)
    s = session_for(rules_text=rules_text, areas=[area_json(area_id=SOELDEN)], win=area_window(boxes=(a.bbox,)))
    station = next(s.model.nodes[x.bottom] for x in s.model.lifts.values() if x.name == "Schwarze Schneid I")
    beside = [
        len(x.sources)
        for x in s.model.slopes.values()
        if x.name == "30"
        and float(np.amin(pair_distance(a=x.coords[:, :2], b=np.broadcast_to(station.lonlat, x.coords[:, :2].shape))))
        < RETTENBACH_M
    ]
    assert 2 in beside, beside
    assert _no_pass_through(s=s)
