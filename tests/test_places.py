# Copyright (c) 2026 Michael Medek
"""Generated names are real places: the extraction of real names, the anchors, the numbering and the rule on the API.

The extraction runs on a fixed names section, so these tests read the rule, not the words a re-learning finds.
"""

import json

import numpy as np
import pytest
from conftest import booted_session, call, load_area, load_window, meta_of, no_progress

from skicore.api import Session, new_session
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_obj, load_json
from skicore.kinds import Ordinal
from skicore.places import (
    index_places,
    lift_places,
    numbered,
    place_index,
    run_places,
    segment_place,
    split_ordinal,
)
from skicore.rules import NameRules, Rules, load_rules

NAMES: dict[str, Json] = {
    "facility_words": {
        "surface_lift": [],
        "chairlift": ["tsd"],
        "gondola": [],
        "aerial_tram": [],
        "funicular": [],
        "slope": ["piste", "skiweg"],
    },
    "facility_suffixes": {"lift": ["bahn", "lift"], "slope": ["abfahrt", "weg"]},
    "generics": ["alm", "berg", "col", "horn", "plan"],
    "ordinal": "arabic",
    "ordinal_first": 2,
    "ordinal_names": {"arabic": 3, "roman": 1},
}


def _with_names(*, rules_text: str, names: dict[str, Json]) -> str:
    doc = json_obj(value=load_json(text=rules_text), where="rules.json")
    doc["names"] = names
    return json.dumps(doc)


@pytest.fixture(scope="module")
def fixed(rules_text: str) -> NameRules:
    return load_rules(text=_with_names(rules_text=rules_text, names=NAMES)).names


@pytest.mark.parametrize(
    ("segment", "place"),
    [
        ("Nockalmbahn", "Nockalm"),  # a facility suffix is cut
        ("Langalmabfahrt", "Langalm"),
        ("Skiweg Mutterberg", "Mutterberg"),  # a facility word is dropped
        ("Piste de la Col du Pré", "Col du Pré"),  # and so are the lower-case words left at its edge
        ("Col de Valvacin", "Col de Valvacin"),  # a generic heads the place as written
        ("Plan Praz 2", "Plan Praz"),  # an ordinal is no part of the place
        ("Grünten (Rettenberg)", "Grünten (Rettenberg)"),
        ("Hohlriederalm Lift", "Hohlriederalm"),  # a facility suffix standing alone is dropped
        ("Vizelle", None),  # no generic: no place
        ("TSD Plan", "Plan"),
    ],
)
def test_a_segment_of_a_real_name_yields_its_place(fixed: NameRules, segment: str, place: str | None) -> None:
    assert segment_place(segment=segment, rules=fixed) == place


def test_a_lift_name_puts_its_segments_at_its_stations_and_a_run_name_at_its_start(fixed: NameRules) -> None:
    bottom, top, start = np.asarray([10.0, 47.0]), np.asarray([10.01, 47.01]), np.asarray([10.02, 47.02])
    two = lift_places(name="Plan Praz - Nockalmbahn", bottom=bottom, top=top, rules=fixed)
    assert [(p.text, tuple(p.lonlat)) for p in two] == [("Plan Praz", (10.0, 47.0)), ("Nockalm", (10.01, 47.01))]
    one = lift_places(name="Nockalmbahn", bottom=bottom, top=top, rules=fixed)
    assert [(p.text, tuple(p.lonlat)) for p in one] == [("Nockalm", (10.01, 47.01))]
    run = run_places(name="Zwölferberg - Nordabfahrt", start=start, rules=fixed)
    assert [(p.text, tuple(p.lonlat)) for p in run] == [("Zwölferberg", (10.02, 47.02))]


def test_a_taken_name_takes_the_smallest_free_learned_ordinal(rules_text: str, fixed: NameRules) -> None:
    assert numbered(place="Plan", taken=frozenset({"Col"}), rules=fixed) == "Plan"
    assert numbered(place="Plan", taken=frozenset({"Plan"}), rules=fixed) == "Plan 2"
    assert numbered(place="Plan", taken=frozenset({"Plan", "Plan 2"}), rules=fixed) == "Plan 3"
    roman = load_rules(
        text=_with_names(
            rules_text=rules_text, names={**NAMES, "ordinal": "roman", "ordinal_names": {"arabic": 1, "roman": 3}}
        )
    )
    assert roman.names.ordinal == Ordinal.ROMAN
    assert numbered(place="Plan", taken=frozenset({"Plan", "Plan II"}), rules=roman.names) == "Plan III"


def test_the_nearest_place_names_and_none_at_all_is_a_contract_error(fixed: NameRules) -> None:
    rows: list[Json] = [["a", "Feldberg", "DE", 8.0, 47.9, [7.9, 47.8, 8.1, 48.0], 3, 10.0]]
    places = index_places(rows=rows, rules=fixed)
    assert [p.text for p in places] == ["Feldberg"]
    assert place_index(places=list(places)).texts == ("Feldberg",)
    with pytest.raises(ContractError):
        index_places(rows=[["b", "Vizelle", "IT", 8.0, 47.9, [7.9, 47.8, 8.1, 48.0], 1, 1.0]], rules=fixed)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("generics", ["berg", "alm"]),  # unsorted
        ("generics", ["Berg"]),  # not lower case
        ("generics", []),  # no generic names no place
        ("generics", ["bahn"]),  # a facility suffix is no generic
        ("ordinal", "greek"),
        ("ordinal_first", 0),
        ("ordinal_names", {"arabic": 1, "roman": 3}),  # the stored form is not the more frequent one
    ],
)
def test_a_names_section_outside_its_domain_is_a_contract_error(rules_text: str, key: str, value: Json) -> None:
    with pytest.raises(ContractError):
        load_rules(text=_with_names(rules_text=rules_text, names={**NAMES, key: value}))


def test_a_placed_lift_and_a_drawn_slope_are_named_after_a_place_and_keep_it(hochzeiger: Session, rules: Rules) -> None:
    b = hochzeiger.win().bounds()
    a = [b.west + 0.3 * (b.east - b.west), b.south + 0.3 * (b.north - b.south)]
    top = [a[0], a[1] + 0.012]
    first = call(session=hochzeiger, method="place_lift", args={"a": a, "b": top, "type": "chairlift"}, buf=None)
    second = call(
        session=hochzeiger,
        method="place_lift",
        args={"a": [a[0] + 0.004, a[1]], "b": [top[0] + 0.004, top[1]], "type": "chairlift"},
        buf=None,
    )
    names = {x["id"].text: x["name"].text for x in second["state"]["lifts"]}
    one, two = names[first["lift_id"].text], names[second["lift_id"].text]
    texts = (
        {p.text for p in hochzeiger.index}
        | {
            p.text
            for x in hochzeiger.model.lifts.values()
            if x.source is not None and x.name is not None
            for p in lift_places(
                name=x.name,
                bottom=hochzeiger.model.nodes[x.bottom].lonlat,
                top=hochzeiger.model.nodes[x.top].lonlat,
                rules=rules.names,
            )
        }
        | {
            p.text
            for x in hochzeiger.model.slopes.values()
            if x.source is not None and x.name is not None
            for p in run_places(name=x.name, start=x.coords[0, :2], rules=rules.names)
        }
    )
    assert {split_ordinal(text=one).base, split_ordinal(text=two).base} <= texts
    assert len(set(names.values())) == len(names)  # a lift never takes a name its kind already has


def test_a_boot_whose_index_yields_no_place_stops_the_app(rules_text: str) -> None:
    s = new_session(rules_json=rules_text, progress=no_progress)
    with pytest.raises(ContractError):
        call(
            session=s,
            method="boot",
            args={"index": [["b", "Vizelle", "IT", 8.0, 47.9, [7.9, 47.8, 8.1, 48.0], 1, 1.0]]},
            buf=None,
        )


def test_a_name_given_once_survives_a_reload_of_the_design(rules_text: str) -> None:
    win = load_window(name="hochzeiger")
    s = booted_session(rules_text=rules_text)
    out = call(
        session=s,
        method="load_areas",
        args={"areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.values.ravel(),
    )
    before = {x["id"].text: x["name"].text for x in out["state"]["lifts"]}
    saved = call(session=s, method="save", args={}, buf=None)["project_json"].text
    again = booted_session(rules_text=rules_text)
    loaded = call(
        session=again,
        method="load_project",
        args={"project_json": saved, "areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.values.ravel(),
    )
    assert {x["id"].text: x["name"].text for x in loaded["state"]["lifts"]} == before
