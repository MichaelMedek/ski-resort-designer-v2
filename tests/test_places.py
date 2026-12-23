# Copyright (c) 2026 Michael Medek
"""Generated names are real places: the extraction of real names, the anchors, unique places and the rule on the API.

The extraction runs on a fixed names section, so these tests read the rule, not the words a re-learning finds.
"""

import json
from typing import assert_never

import numpy as np
import pytest
from conftest import booted_session, call, load_area, load_index, load_window, loaded_session, meta_of, no_progress
from test_propose import lasso_of

from skicore.api import Session, new_session
from skicore.areas import validate
from skicore.constants import NAME_TYPE_NOUNS
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_arr, json_num, json_obj, json_str, load_json
from skicore.loading import same_object_tol
from skicore.placeholders import is_placeholder, placeholders
from skicore.places import (
    Place,
    Taken,
    Tiers,
    design_places,
    free_name,
    index_places,
    layer_places,
    lift_places,
    name_candidates,
    name_parts,
    original_names,
    place_index,
    real_names,
    run_places,
    segment_place,
    segments,
    source_places,
    without_noun,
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
    "common_words": ["chamois", "les", "nord", "panorama"],
    "reach_m": 1000.0,
    "word_min_letters": {"value": 2, "objective": "Definition: a word has at least two letters."},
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
        ("Vizelle", "Vizelle"),
        ("TSD Plan", "Plan"),
        ("Fimbabahn", "Fimba"),  # a local word is a place without a generic
        ("Panoramabahn", None),  # a common word names no place
        ("Les Chamois", None),
        ("Silvrettabahn A1", "Silvretta"),  # a single letter at the edge is a label
    ],
)
def test_a_segment_of_a_real_name_yields_its_place(fixed: NameRules, segment: str, place: str | None) -> None:
    assert segment_place(segment=segment, rules=fixed) == place


def test_a_name_is_read_in_canonical_composition_without_invisible_format_characters() -> None:
    # Regression: an index name holds a zero-width space ("Brand/\u200bBürserberg"), which reached generated names.
    assert segments(name="Brand/\u200bBu\u0308rserberg - Nockalm") == ["Brand/Bürserberg", "Nockalm"]


def test_a_lift_name_puts_its_segments_at_its_stations_and_a_run_name_at_its_start(fixed: NameRules) -> None:
    bottom, top, start = np.asarray([10.0, 47.0]), np.asarray([10.01, 47.01]), np.asarray([10.02, 47.02])
    two = lift_places(name="Plan Praz - Nockalmbahn", bottom=bottom, top=top, rules=fixed)
    assert [(p.text, tuple(p.lonlat)) for p in two] == [("Plan Praz", (10.0, 47.0)), ("Nockalm", (10.01, 47.01))]
    one = lift_places(name="Nockalmbahn", bottom=bottom, top=top, rules=fixed)
    assert [(p.text, tuple(p.lonlat)) for p in one] == [("Nockalm", (10.01, 47.01))]
    run = run_places(name="Zwölferberg - Nordabfahrt", start=start, rules=fixed)
    assert [(p.text, tuple(p.lonlat)) for p in run] == [("Zwölferberg", (10.02, 47.02))]


def _tiers(*, points: list[tuple[str, float, float]], names: list[tuple[str, float, float]]) -> Tiers:
    """Places as the namer orders them: real points, real names' places, and no farther resort."""
    return Tiers(
        points=place_index(places=[Place(text=t, lonlat=np.asarray([x, y])) for t, x, y in points]),
        names=place_index(places=[Place(text=t, lonlat=np.asarray([x, y])) for t, x, y in names]),
        farther=place_index(places=[]),
    )


HOME = (8.0, 47.9)  # where the fixture places lie


def _free(*, tiers: Tiers, taken: Taken, fixed: NameRules, at: tuple[float, float]) -> str | None:
    candidates = name_candidates(tiers=tiers, anchors=np.asarray([at]), noun=" Lift", rules=fixed)
    return free_name(candidates=candidates, taken=taken, rules=fixed)


def test_the_nearest_real_point_wins_over_a_nearer_real_name_and_a_taken_place_takes_the_next(
    fixed: NameRules,
) -> None:
    # Regression: lifts took places of real names 3 to 8 km away ("Piz Nair - Champatsch", the Fimbatal names);
    # a real point of the place layer within the reach comes first, then the real names' places, then farther ones.
    tiers = _tiers(
        points=[("Furgler", 8.004, 47.9), ("Col 2000", 8.001, 47.9), ("Hexenkopf", 8.02, 47.9)],
        names=[("Plötza", 8.0005, 47.9), ("Nockalm", 8.008, 47.9)],
    )
    taken = Taken(real=set(), own=set())
    got = [_free(tiers=tiers, taken=taken, fixed=fixed, at=HOME) for _ in range(4)]
    # A place with a number names nothing; beyond the reach of 1000 m the nearest place of either kind follows.
    assert got == ["Furgler Lift", "Plötza Lift", "Nockalm Lift", "Hexenkopf Lift"]
    assert _free(tiers=tiers, taken=taken, fixed=fixed, at=HOME) is None  # every place in memory is taken


def test_no_generated_name_shares_a_place_part_with_another_generated_name(fixed: NameRules) -> None:
    # Owner rule: "Plötza" and "Plötzabahn" are the same name; a generated place part never contains, nor is
    # contained in, the place part of another generated name, case-folded.
    tiers = _tiers(points=[("Plötza", 8.0, 47.9), ("plötzaboden", 8.001, 47.9), ("Seekopf", 8.002, 47.9)], names=[])
    taken = Taken(real=set(), own=set(name_parts(name="Plötzabahn", rules=fixed)))
    assert _free(tiers=tiers, taken=taken, fixed=fixed, at=HOME) == "Seekopf Lift"
    assert name_parts(name="Plötzabahn", rules=fixed) == {"plötza"}
    assert name_parts(name="Skiweg Plötza - Nockalmabfahrt", rules=fixed) == {"plötza", "nockalm"}


def test_a_real_name_blocks_only_its_own_place_part(fixed: NameRules) -> None:
    # Owner ruling: real names share parts among themselves (Furglersee, Furglerblick), so against a real name only the
    # same part clashes: a generated "Furgler" beside the real "Furglersee", never "Plötza" beside "Plötzaabfahrt".
    tiers = _tiers(points=[("Plötza", 8.0, 47.9), ("Furgler", 8.001, 47.9)], names=[])
    real = set(name_parts(name="Plötzaabfahrt", rules=fixed)) | set(name_parts(name="Furglersee", rules=fixed))
    assert _free(tiers=tiers, taken=Taken(real=real, own=set()), fixed=fixed, at=HOME) == "Furgler Lift"


def test_a_comma_joined_real_name_yields_each_place_and_is_never_copied_whole(fixed: NameRules) -> None:
    # Regression: Flumserberg names concatenated multi-name runs ("Sächser, Vorderleist, Zigerfurgglen - Vorderleist,
    # Zigerfurgglen"); a comma lists places, each its own segment, so a name takes one place, never the list.
    name = "Sächser, Vorderleist, Zigerfurgglen"
    assert segments(name=name) == ["Sächser", "Vorderleist", "Zigerfurgglen"]
    start = np.asarray([8.0, 47.9])
    texts = [p.text for p in run_places(name=name, start=start, rules=fixed)]
    assert texts == ["Sächser", "Vorderleist", "Zigerfurgglen"]
    tiers = _tiers(points=[], names=[(x, 8.0, 47.9) for x in texts])
    taken = Taken(real=set(), own=set())
    got = [str(_free(tiers=tiers, taken=taken, fixed=fixed, at=HOME)) for _ in texts]
    assert sorted(got) == sorted(f"{x} Lift" for x in texts)
    assert not any("," in n or " - " in n for n in got)


def test_an_index_that_yields_no_place_is_a_contract_error(fixed: NameRules) -> None:
    box: list[Json] = [7.9, 47.8, 8.1, 48.0]
    rows: list[Json] = [
        ["a", "Feldberg", "DE", 8.0, 47.9, box, 3, 10.0],
        ["b", "Nockalm", "AT", 8.1, 47.9, box, 3, 1.0],
    ]
    places = index_places(rows=rows, rules=fixed).places
    assert [p.text for p in places] == ["Feldberg", "Nockalm"]
    assert place_index(places=list(places)).texts == ("Feldberg", "Nockalm")
    with pytest.raises(ContractError):
        index_places(rows=[["c", "Les Chamois", "IT", 8.0, 47.9, box, 1, 1.0]], rules=fixed)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("generics", ["berg", "alm"]),  # unsorted
        ("generics", ["Berg"]),  # not lower case
        ("generics", []),  # no generic names no place
        ("generics", ["bahn"]),  # a facility suffix is no generic
        ("forms", {}),  # no learned form writes a generated name
        ("reach_m", 0.0),  # a reach is a positive distance
        ("common_words", ["Panorama"]),  # not lower case
        ("word_min_letters", {"value": 0, "objective": "no letters"}),  # a word has letters
        ("word_min_letters", 2),  # a definition states its objective
        ("word_min_letters", {"value": 4, "objective": "longer words"}),  # then "alm" and "col" are no words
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
    assert _is_place_name(name=one, s=hochzeiger, rules=rules)
    assert _is_place_name(name=two, s=hochzeiger, rules=rules)
    assert len(set(names.values())) == len(names)  # a lift never takes a name the design already has


def _is_place_name(*, name: str, s: Session, rules: Rules) -> bool:
    """Whether a generated name is a place in memory followed by the English noun of a kind."""
    texts = _place_texts(s=s, rules=rules) | {p.text for p in layer_places(areas=s.areas.values())}
    return any(f"{t} {n}" == name for t in texts for n in NAME_TYPE_NOUNS.values())


def _place_texts(*, s: Session, rules: Rules) -> set[str]:
    return {
        p.text
        for _, p in design_places(
            model=s.model, index=s.index, areas=s.areas.values(), rules=rules.names, tol=same_object_tol(rules=rules)
        )
    }


def _placed_lift_name(*, s: Session, top: list[float]) -> str:
    """The name a new chairlift whose top station stands at the point is given."""
    bottom = [top[0], top[1] - 0.008]
    out = call(session=s, method="place_lift", args={"a": bottom, "b": top, "type": "chairlift"}, buf=None)
    names = {x["id"].text: x["name"].text for x in out["state"]["lifts"]}
    return names[out["lift_id"].text]


def test_a_renamed_object_never_names_a_new_one(hochzeiger: Session, rules: Rules) -> None:
    # Regression: the places were read from the design's editable names, so a name the user typed became a place
    # that later objects were named after; only the data's original names, where the data maps them, are places.
    lift = next(x for x in sorted(hochzeiger.model.lifts.values(), key=lambda x: x.id) if x.source is not None)
    before = _place_texts(s=hochzeiger, rules=rules)
    out = call(
        session=hochzeiger,
        method="edit",
        args={"object_id": lift.id, "name": "Zauberalmbahn", "difficulty": None, "capacity": None},
        buf=None,
    )
    assert "state" in out
    assert lift_places(name="Zauberalmbahn", bottom=np.zeros(2), top=np.zeros(2), rules=rules.names)[0].text == (
        "Zauberalm"
    )
    assert _place_texts(s=hochzeiger, rules=rules) == before
    top: list[float] = hochzeiger.model.nodes[lift.top].lonlat.tolist()
    named = _placed_lift_name(s=hochzeiger, top=[top[0] + 0.0005, top[1]])
    assert "Zauberalm" not in named
    assert _is_place_name(name=named, s=hochzeiger, rules=rules)


def test_many_generated_lifts_in_one_area_all_take_names_that_share_no_place_part(
    hochzeiger: Session, rules: Rules
) -> None:
    # Regression: a taken place was numbered ("Höllkar 10", "Höllkar 11"), then "Plötza" sat beside "Plötzabahn"; every
    # generated name takes a place no other generated name holds, whatever its form, and holds no number.
    b = hochzeiger.win().bounds()
    before = set(hochzeiger.model.lifts)
    for k in range(12):
        bottom = [
            b.west + (0.3 + 0.02 * (k % 4)) * (b.east - b.west),
            b.south + (0.3 + 0.02 * (k // 4)) * (b.north - b.south),
        ]
        out = call(
            session=hochzeiger,
            method="place_lift",
            args={"a": bottom, "b": [bottom[0], bottom[1] + 0.006], "type": "chairlift"},
            buf=None,
        )
        assert "state" in out
    new = [x.name for k, x in hochzeiger.model.lifts.items() if k not in before]
    assert len(new) == 12
    parts = [name_parts(name=n, rules=rules.names) for n in new if n is not None]
    assert all(n is not None and not any(c.isdigit() for c in n) for n in new)
    for i, a in enumerate(parts):
        for j, b2 in enumerate(parts):
            assert i == j or not any(x in y or y in x for x in a for y in b2), (new[i], new[j])


def test_no_resort_name_ever_names_a_generated_object(hochzeiger: Session, rules: Rules) -> None:
    # Regression: the Fimbatal Extend of Ischgl named two lifts "Scuol Motta Naluns", and the review renders showed
    # "Silvretta Arena Run" for real unnamed Ischgl runs; a resort's name, loaded or not, is no local place.
    resorts = {p.text.casefold() for ps in hochzeiger.index.own.values() for p in ps}
    data = real_names(
        model=hochzeiger.model, data=original_names(areas=hochzeiger.areas.values()), tol=same_object_tol(rules=rules)
    )
    local = {p.text.casefold() for _, p in source_places(model=hochzeiger.model, names=data, rules=rules.names)}
    local |= {p.text.casefold() for p in layer_places(areas=hochzeiger.areas.values())}
    resorts -= local  # a real local place may share a resort's name
    named = {k: x.name for k, x in hochzeiger.model.lifts.items()}
    b = hochzeiger.win().bounds()
    for k in range(20):
        west = b.west + (0.25 + 0.04 * (k % 5)) * (b.east - b.west)
        south = b.south + (0.25 + 0.04 * (k // 5)) * (b.north - b.south)
        out = call(
            session=hochzeiger,
            method="place_lift",
            args={"a": [west, south], "b": [west, south + 0.006], "type": "chairlift"},
            buf=None,
        )
        assert "state" in out
    new = [str(x.name) for k, x in hochzeiger.model.lifts.items() if k not in named]
    generated = [str(s.name) for s in hochzeiger.model.slopes.values() if s.source is None]
    assert len(new) == len(range(20))
    assert not {without_noun(name=n).casefold() for n in (*new, *generated)} & resorts
    # A real object keeps its alpinfans name whatever is named around it.
    assert all(hochzeiger.model.lifts[k].name == n for k, n in named.items())


def test_a_generated_name_is_its_place_and_its_type_noun_and_the_noun_is_no_place(fixed: NameRules) -> None:
    # Owner rule: one pattern, the place and the English noun of the object's kind ("Furgler Lift", "Furgler Run");
    # the noun repeats across names, so two names share a place only through their places.
    tiers = _tiers(points=[], names=[("Grünten (Rettenberg)", 10.3, 47.5)])
    got = _free(tiers=tiers, taken=Taken(real=set(), own=set()), fixed=fixed, at=(10.3, 47.5))
    assert got == "Grünten (Rettenberg) Lift"
    assert name_parts(name="Furgler Lift", rules=fixed) == {"furgler"}
    assert name_parts(name="Hexenkopf Lift", rules=fixed) == {"hexenkopf"}
    assert name_parts(name="Furgler Run", rules=fixed) == name_parts(name="Furgler Lift", rules=fixed)


def test_a_generated_name_never_takes_a_name_the_user_set(hochzeiger: Session) -> None:
    b = hochzeiger.win().bounds()
    a = [b.west + 0.6 * (b.east - b.west), b.south + 0.3 * (b.north - b.south)]
    top = [a[0], a[1] + 0.008]

    def place() -> str:
        out = call(session=hochzeiger, method="place_lift", args={"a": a, "b": top, "type": "chairlift"}, buf=None)
        return out["lift_id"].text

    def rename(lift_id: str, name: str) -> None:
        args: dict[str, Json] = {"object_id": lift_id, "name": name, "difficulty": None, "capacity": None}
        assert "state" in call(session=hochzeiger, method="edit", args=args, buf=None)

    one, two = place(), place()
    first, second = hochzeiger.model.lifts[one].name, hochzeiger.model.lifts[two].name
    assert first is not None
    assert second is not None
    rename(lift_id=one, name="Mein Lift")
    rename(lift_id=two, name=first)  # the user takes the first free generated name for themselves
    three = place()
    assert hochzeiger.model.lifts[one].name == "Mein Lift"  # a rename is never overwritten
    assert hochzeiger.model.lifts[two].name == first
    third = hochzeiger.model.lifts[three].name
    assert third is not None
    assert not name_parts(name=third, rules=hochzeiger.rules.names) & name_parts(
        name=first, rules=hochzeiger.rules.names
    )


def test_a_boot_whose_index_yields_no_place_stops_the_app(rules_text: str) -> None:
    s = new_session(rules_json=rules_text, progress=no_progress)
    with pytest.raises(ContractError):
        call(
            session=s,
            method="boot",
            args={"index": [["b", "Les Chamois", "IT", 8.0, 47.9, [7.9, 47.8, 8.1, 48.0], 1, 1.0]]},
            buf=None,
        )


def test_a_name_given_once_survives_a_reload_of_the_design(rules_text: str) -> None:
    win = load_window(name="hochzeiger")
    s = booted_session(rules_text=rules_text)
    out = call(
        session=s,
        method="load_areas",
        args={"areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
    )
    before = {x["id"].text: x["name"].text for x in out["state"]["lifts"]}
    saved = call(session=s, method="save", args={}, buf=None)["project_json"].text
    again = booted_session(rules_text=rules_text)
    loaded = call(
        session=again,
        method="load_project",
        args={"project_json": saved, "areas": [load_area(name="hochzeiger")], "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
    )
    assert {x["id"].text: x["name"].text for x in loaded["state"]["lifts"]} == before


def test_two_runs_sharing_an_id_and_their_ends_each_keep_their_own_data_name(rules_text: str) -> None:
    """Regression: the data names were keyed by id and ends alone, so one of two such runs took the other's name."""
    doc = load_area(name="hochzeiger")
    feats = json_arr(value=doc["features"], where="features")
    run = next(
        f
        for f in (json_obj(value=x, where="feature") for x in feats)
        if json_obj(value=f["properties"], where="p")["kind"] == "run"
        and len(json_arr(value=json_obj(value=f["geometry"], where="g")["coordinates"], where="c")) >= 4
    )
    geom = json_obj(value=run["geometry"], where="geometry")
    coords = [json_arr(value=c, where="c") for c in json_arr(value=geom["coordinates"], where="coordinates")]
    detour: list[Json] = [
        coords[0],
        *([float(json_num(value=c[0], where="lon")) + 0.0004, c[1]] for c in coords[1:-1]),
        coords[-1],
    ]
    props = json_obj(value=run["properties"], where="properties")
    twin: dict[str, Json] = {
        **run,
        "geometry": {**geom, "coordinates": detour},
        "properties": {**props, "name": "Zwillingsabfahrt"},
    }
    s = loaded_session(
        rules_text=rules_text, areas=[{**doc, "features": [*feats, twin]}], win=load_window(name="hochzeiger")
    )
    names = real_names(model=s.model, data=original_names(areas=s.areas.values()), tol=same_object_tol(rules=s.rules))
    rid = json_str(value=props["id"], where="id")
    got = sorted(names[k] for k, x in s.model.slopes.items() if x.source is not None and x.source.id == rid)
    assert got == sorted([json_str(value=props["name"], where="name"), "Zwillingsabfahrt"])


def test_a_real_object_keeps_its_data_name_when_a_rebuild_shifts_its_feature(rules_text: str) -> None:
    """Regression: a feature a data build moved by a metre lost its data name.

    Data names were found by the exact ends of a line; they are matched by the whole line, one to one, as a loaded
    design rematches its real objects.
    """
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    doc = load_area(name="hochzeiger")
    shifted: list[Json] = []
    for raw in json_arr(value=doc["features"], where="features"):
        f = json_obj(value=raw, where="feature")
        geom = json_obj(value=f["geometry"], where="geometry")
        shifted.append({**f, "geometry": {**geom, "coordinates": _shift(coords=geom["coordinates"])}})
    data = original_names(areas=[validate(geojson={**doc, "features": shifted})])
    tol = same_object_tol(rules=s.rules)
    exact = real_names(model=s.model, data=original_names(areas=s.areas.values()), tol=tol)
    assert any(exact.values())
    assert real_names(model=s.model, data=data, tol=tol) == exact


def _shift(*, coords: Json) -> Json:
    """Positions moved about a metre east, as a data build may move a feature; nested lists keep their shape."""
    items = json_arr(value=coords, where="coordinates")
    is_position = not isinstance(items[0], list)
    if is_position:
        return [float(json_num(value=items[0], where="lon")) + 0.00001, *items[1:]]
    elif not is_position:
        return [_shift(coords=c) for c in items]
    else:
        assert_never(is_position)


def test_placeholders_are_unique_deterministic_and_never_numbered() -> None:
    kinds = {f"l{k}": "gondola" for k in range(40)} | {f"s{k}": "slope" for k in range(40)}
    held = ["New funny bear Lift"]
    got = placeholders(kinds=kinds, held=held)
    assert got == placeholders(kinds=kinds, held=held)  # seeded by the design, never by the clock
    combos = [n.split(" ")[1:3] for n in got.values()]
    assert len({tuple(c) for c in combos}) == len(combos)
    assert ["funny", "bear"] not in combos  # a combination the design holds is never drawn
    assert all(is_placeholder(name=n) for n in got.values())
    assert got["l0"].endswith(" Lift")
    assert got["s0"].endswith(" Run")
    assert not any(c.isdigit() for n in got.values() for c in n)
    assert not is_placeholder(name="New funny bear lift")  # a name the user types is no placeholder


@pytest.fixture(scope="module")
def accepted(rules_text: str) -> tuple[Session, list[str], dict[str, str]]:
    """A Hochzeiger extension accepted whole: the session, the new object ids and the names the accept answered."""
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out = call(session=s, method="extend", args={"lasso": lasso_of(name="hochzeiger", shrink=0.10)}, buf=None)
    before = set(s.model.slopes) | set(s.model.lifts)
    ids = [p["id"].text for p in out["state"]["proposals"]]
    answer = call(session=s, method="accept", args={"proposal_ids": ids}, buf=None)
    named = {x["id"].text: x["name"].text for x in (*answer["state"]["slopes"], *answer["state"]["lifts"])}
    new = sorted(k for k in named if k not in before)
    return s, new, named


def test_proposals_carry_no_names_and_an_accept_answers_with_placeholders_at_once(
    accepted: tuple[Session, list[str], dict[str, str]],
) -> None:
    _, new, named = accepted
    assert new
    assert all(is_placeholder(name=named[k]) for k in new)  # the accept never waits for a place name
    assert len({named[k] for k in new}) == len(new)


def test_the_background_naming_renames_every_placeholder_and_a_user_rename_wins(rules_text: str) -> None:
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out = call(session=s, method="extend", args={"lasso": lasso_of(name="hochzeiger", shrink=0.10)}, buf=None)
    before = set(s.model.lifts)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    new = sorted(k for k in s.model.lifts if k not in before)
    mine = new[0]
    args: dict[str, Json] = {"object_id": mine, "name": "Meine Bahn", "difficulty": None, "capacity": None}
    assert "state" in call(session=s, method="edit", args=args, buf=None)  # renamed before the names arrive
    saved_early = call(session=s, method="save", args={}, buf=None)["project_json"].text
    named = call(session=s, method="name_objects", args={"answers": []}, buf=None)
    names = {x["id"].text: x["name"].text for x in named["state"]["lifts"]}
    assert names[mine] == "Meine Bahn"  # the user's rename is never overwritten
    assert not any(is_placeholder(name=names[k]) for k in new)
    assert all(names[k] == s.model.lifts[k].name for k in new)
    saved = call(session=s, method="save", args={}, buf=None)["project_json"].text
    # A design saved before its names arrived holds its placeholders, and the next load names them again.
    again = booted_session(rules_text=rules_text)
    loaded = call(
        session=again,
        method="load_project",
        args={
            "project_json": saved_early,
            "areas": [load_area(name="hochzeiger")],
            "dem_meta": meta_of(win=load_window(name="hochzeiger")),
        },
        buf=load_window(name="hochzeiger").buffer(),
    )
    assert any(is_placeholder(name=x["name"].text) for x in loaded["state"]["lifts"] if x["id"].text in new)
    renamed = call(session=again, method="name_objects", args={"answers": []}, buf=None)
    # The same design names the same way, saved before or after its names arrived.
    assert {x["id"].text: x["name"].text for x in renamed["state"]["lifts"]} == names
    assert call(session=again, method="save", args={}, buf=None)["project_json"].text == saved


def test_an_object_for_which_every_place_is_taken_keeps_its_placeholder(rules_text: str) -> None:
    # The one documented real-world outcome of too few places: a search index of one resort and no place layer leave
    # most accepted objects without a free place, so they keep their placeholders; nothing is refused and nothing stops.
    area = load_area(name="hochzeiger")
    rows = [r for r in load_index() if json_arr(value=r, where="row")[0] == area["id"]]
    s = new_session(rules_json=rules_text, progress=no_progress)
    call(session=s, method="boot", args={"index": rows}, buf=None)
    win = load_window(name="hochzeiger")
    loaded = call(
        session=s,
        method="load_areas",
        args={"areas": [{**area, "places": []}], "dem_meta": meta_of(win=win)},
        buf=win.buffer(),
    )
    assert "state" in loaded
    out = call(session=s, method="extend", args={"lasso": lasso_of(name="hochzeiger", shrink=0.10)}, buf=None)
    before = set(s.model.lifts) | set(s.model.slopes)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    named = call(session=s, method="name_objects", args={"answers": []}, buf=None)
    new = [x["name"].text for x in (*named["state"]["slopes"], *named["state"]["lifts"]) if x["id"].text not in before]
    assert new
    assert any(is_placeholder(name=n) for n in new)
    assert len(set(new)) == len(new)
