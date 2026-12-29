# Copyright (c) 2026 Michael Medek
"""Generated names are real places: the points of the place layer, unique places and the rule on the API."""

import json

import numpy as np
import pytest
from conftest import (
    booted_session,
    call,
    load_area,
    load_index,
    load_window,
    loaded_session,
    meta_of,
    no_progress,
    shared_fixture,
)
from test_propose import lasso_of

from skicore.api import Session, new_session
from skicore.constants import NAME_TYPE_NOUNS, PLACEHOLDER_ADJECTIVES, PLACEHOLDER_NOUNS
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_arr, json_obj, load_json
from skicore.kinds import Kind
from skicore.placeholders import placeholders
from skicore.places import (
    Place,
    Taken,
    Tiers,
    free_name,
    index_places,
    layer_places,
    name_candidates,
    name_parts,
    place_index,
    segments,
    without_noun,
)
from skicore.rules import load_rules


def test_a_rules_file_with_learned_name_words_is_a_contract_error(rules_text: str) -> None:
    # Owner ruling: names come only from the place layer, so no learned word list of real names exists any more.
    doc = json_obj(value=load_json(text=rules_text), where="rules.json")
    with pytest.raises(ContractError):
        load_rules(text=json.dumps({**doc, "names": {}}))


def test_a_joint_sample_whose_lines_lie_on_one_line_is_a_contract_error(rules_text: str) -> None:
    # Regression: a joint sample passed with a spread in each measure alone, so lines whose log length and vertical lie
    # on one line reached the kernel as a singular covariance and failed only when a type was first ranked.
    doc = json_obj(value=load_json(text=rules_text), where="rules.json")
    commonness = json_obj(value=doc["commonness"], where="commonness")
    joint = json_obj(value=commonness["joint"], where="joint")
    first = min(joint)
    length = [100.0, 200.0, 400.0, 800.0]
    vertical: list[Json] = [10.0 * float(np.log(x)) for x in length]
    joint[first] = {"length": list[Json](length), "vertical": vertical}
    with pytest.raises(ContractError, match="one line"):
        load_rules(text=json.dumps(doc))


def test_a_name_is_read_in_canonical_composition_without_invisible_format_characters() -> None:
    # Regression: an index name holds a zero-width space ("Brand/\u200bBürserberg"), which reached generated names.
    assert segments(name="Brand/\u200bBu\u0308rserberg - Nockalm") == ["Brand/Bürserberg", "Nockalm"]


def _tiers(*, points: list[tuple[str, float, float]]) -> Tiers:
    """Places as the namer orders them: the real points of the place layer, and no resort."""
    return Tiers(
        points=place_index(places=[Place(text=t, lonlat=np.asarray([x, y])) for t, x, y in points]),
        farther=place_index(places=[]),
    )


HOME = (8.0, 47.9)  # where the fixture places lie


def _free(*, tiers: Tiers, taken: Taken, at: tuple[float, float]) -> str | None:
    candidates = name_candidates(tiers=tiers, anchors=np.asarray([at]), noun=" Lift")
    return free_name(candidates=candidates, taken=taken)


def test_the_nearest_real_point_wins_and_a_taken_place_takes_the_next() -> None:
    tiers = _tiers(points=[("Furgler", 8.004, 47.9), ("Col 2000", 8.001, 47.9), ("Hexenkopf", 8.02, 47.9)])
    taken = Taken(real=set(), own=set())
    got = [_free(tiers=tiers, taken=taken, at=HOME) for _ in range(2)]
    assert got == ["Furgler Lift", "Hexenkopf Lift"]  # a place with a number names nothing
    assert _free(tiers=tiers, taken=taken, at=HOME) is None  # every place in memory is taken


def test_no_generated_name_shares_a_place_part_with_another_generated_name() -> None:
    # Owner rule: a generated place part never contains, nor is contained in, another generated one, case-folded.
    tiers = _tiers(points=[("Plötza", 8.0, 47.9), ("plötzaboden", 8.001, 47.9), ("Seekopf", 8.002, 47.9)])
    taken = Taken(real=set(), own=set(name_parts(name="Plötza Lift")))
    assert _free(tiers=tiers, taken=taken, at=HOME) == "Seekopf Lift"
    assert name_parts(name="Plötza - Nockalm 2 Run") == {"plötza", "nockalm"}


def test_a_real_name_blocks_only_its_own_place_part() -> None:
    # Owner ruling: a generated name never equals a real name, which needs no learned word list: "Plötza" is taken by
    # the real "Plötza", while "Furgler" stays free beside the real "Furglersee".
    tiers = _tiers(points=[("Plötza", 8.0, 47.9), ("Furgler", 8.001, 47.9)])
    real = set(name_parts(name="Plötza")) | set(name_parts(name="Furglersee"))
    assert _free(tiers=tiers, taken=Taken(real=real, own=set()), at=HOME) == "Furgler Lift"


def test_an_index_that_yields_no_place_is_a_contract_error() -> None:
    box: list[Json] = [7.9, 47.8, 8.1, 48.0]
    rows: list[Json] = [
        ["a", "Feldberg", "DE", 8.0, 47.9, box, 3, 10.0],
        ["b", "Nockalm", "AT", 8.1, 47.9, box, 3, 1.0],
    ]
    places = index_places(rows=rows).places
    assert [p.text for p in places] == ["Feldberg", "Nockalm"]
    with pytest.raises(ContractError):
        index_places(rows=[["c", "", "IT", 8.0, 47.9, box, 1, 1.0]])


def test_a_placed_lift_and_a_drawn_slope_are_named_after_a_place_and_keep_it(hochzeiger: Session) -> None:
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
    assert _is_place_name(name=one, s=hochzeiger)
    assert _is_place_name(name=two, s=hochzeiger)
    assert len(set(names.values())) == len(names)  # a lift never takes a name the design already has


def _is_place_name(*, name: str, s: Session) -> bool:
    """Whether a generated name is a point of the place layer followed by the English noun of a kind."""
    texts = {p.text for p in layer_places(areas=s.areas.values())}
    return any(f"{t} {n}" == name for t in texts for n in NAME_TYPE_NOUNS.values())


def _placed_lift_name(*, s: Session, top: list[float]) -> str:
    """The name a new chairlift whose top station stands at the point is given."""
    bottom = [top[0], top[1] - 0.008]
    out = call(session=s, method="place_lift", args={"a": bottom, "b": top, "type": "chairlift"}, buf=None)
    names = {x["id"].text: x["name"].text for x in out["state"]["lifts"]}
    return names[out["lift_id"].text]


def test_a_renamed_object_never_names_a_new_one(hochzeiger: Session) -> None:
    # Regression: the places were read from the design's editable names, so a name the user typed became a place
    # that later objects were named after; only the points of the place layer are places.
    lift = next(x for x in sorted(hochzeiger.model.lifts.values(), key=lambda x: x.id) if x.sources)
    out = call(
        session=hochzeiger,
        method="edit",
        args={
            "object_id": lift.id,
            "name": "Zauberalmbahn",
            "difficulty": None,
            "capacity": None,
            "persons": None,
            "rides_down": False,
        },
        buf=None,
    )
    assert "state" in out
    top: list[float] = hochzeiger.model.nodes[lift.top].lonlat.tolist()
    named = _placed_lift_name(s=hochzeiger, top=[top[0] + 0.0005, top[1]])
    assert "Zauberalm" not in named
    assert _is_place_name(name=named, s=hochzeiger)


def test_many_generated_lifts_in_one_area_all_take_names_that_share_no_place_part(hochzeiger: Session) -> None:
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
    parts = [name_parts(name=n) for n in new if n is not None]
    assert all(n is not None and not any(c.isdigit() for c in n) for n in new)
    for i, a in enumerate(parts):
        for j, b2 in enumerate(parts):
            assert i == j or not any(x in y or y in x for x in a for y in b2), (new[i], new[j])


def test_no_resort_name_ever_names_a_generated_object(hochzeiger: Session) -> None:
    # Regression: the Fimbatal Extend of Ischgl named two lifts "Scuol Motta Naluns", and the review renders showed
    # "Silvretta Arena Run" for real unnamed Ischgl runs; a resort's name, loaded or not, is no local place.
    resorts = {p.text.casefold() for ps in hochzeiger.index.own.values() for p in ps}
    local = {p.text.casefold() for p in layer_places(areas=hochzeiger.areas.values())}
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
    generated = [str(s.name) for s in hochzeiger.model.slopes.values() if not s.sources]
    assert len(new) == len(range(20))
    assert not {without_noun(name=n).casefold() for n in (*new, *generated)} & resorts
    # A real object keeps its alpinfans name whatever is named around it.
    assert all(hochzeiger.model.lifts[k].name == n for k, n in named.items())


def test_a_generated_name_is_its_place_and_its_type_noun_and_the_noun_is_no_place() -> None:
    # Owner rule: one pattern, the place and the English noun of the object's kind ("Furgler Lift", "Furgler Run");
    # the noun repeats across names, so two names share a place only through their places.
    tiers = _tiers(points=[("Grünten (Rettenberg)", 10.3, 47.5)])
    got = _free(tiers=tiers, taken=Taken(real=set(), own=set()), at=(10.3, 47.5))
    assert got == "Grünten (Rettenberg) Lift"
    assert name_parts(name="Furgler Lift") == {"furgler"}
    assert name_parts(name="Furgler Run") == name_parts(name="Furgler Lift")


def test_a_generated_name_never_takes_a_name_the_user_set(hochzeiger: Session) -> None:
    b = hochzeiger.win().bounds()
    a = [b.west + 0.6 * (b.east - b.west), b.south + 0.3 * (b.north - b.south)]
    top = [a[0], a[1] + 0.008]

    def place() -> str:
        out = call(session=hochzeiger, method="place_lift", args={"a": a, "b": top, "type": "chairlift"}, buf=None)
        return out["lift_id"].text

    def rename(lift_id: str, name: str) -> None:
        args: dict[str, Json] = {
            "object_id": lift_id,
            "name": name,
            "difficulty": None,
            "capacity": None,
            "persons": None,
            "rides_down": False,
        }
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
    assert not name_parts(name=third) & name_parts(name=first)


def test_a_boot_whose_index_yields_no_place_stops_the_app(rules_text: str) -> None:
    s = new_session(rules_json=rules_text, progress=no_progress)
    with pytest.raises(ContractError):
        call(
            session=s,
            method="boot",
            args={"index": [["b", "", "IT", 8.0, 47.9, [7.9, 47.8, 8.1, 48.0], 1, 1.0]]},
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


def _stem(*, name: str) -> str:
    """A placeholder without its type noun: the combination it holds."""
    return name.rsplit(" ", 1)[0]


def test_placeholders_are_unique_deterministic_and_never_numbered() -> None:
    kinds = {f"l{k}": Kind.LIFT for k in range(40)} | {f"s{k}": Kind.SLOPE for k in range(40)}
    held = ["New funny bear Lift"]
    got = placeholders(kinds=kinds, held=held)
    assert got == placeholders(kinds=kinds, held=held)  # seeded by the design, never by the clock
    stems = [_stem(name=n) for n in got.values()]
    assert len(set(stems)) == len(stems)
    assert "New funny bear" not in stems  # a combination the design holds is never drawn
    assert all(n.startswith("New ") for n in got.values())
    assert got["l0"].endswith(" Lift")
    assert got["s0"].endswith(" Run")
    assert not any(c.isdigit() for n in got.values() for c in n)


def test_placeholders_never_run_out_and_never_take_a_number() -> None:
    # Regression: the vocabulary of one adjective and one animal was an undocumented object limit, a ContractError
    # once the design held every combination; longer combinations now follow, without any number.
    held = [f"New {a} {n} Lift" for a in PLACEHOLDER_ADJECTIVES for n in PLACEHOLDER_NOUNS]
    kinds = {f"s{k}": Kind.SLOPE for k in range(50)}
    got = placeholders(kinds=kinds, held=held)
    stems = {_stem(name=n) for n in got.values()}
    assert len(stems) == len(kinds)
    assert not stems & {_stem(name=n) for n in held}
    assert all(len(s.split(" ")) == len(["New", "a", "b", "c"]) for s in stems)  # two adjectives once one is spent
    assert not any(c.isdigit() for n in got.values() for c in n)


def _placeholder_names(*, s: Session) -> dict[str, str | None]:
    """The objects whose name is a placeholder, with that name."""
    slopes = {k: x.name for k, x in s.model.slopes.items() if x.placeholder}
    return slopes | {k: x.name for k, x in s.model.lifts.items() if x.placeholder}


@shared_fixture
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
    s, new, named = accepted
    assert new
    held = _placeholder_names(s=s)
    assert all(k in held for k in new)  # the accept never waits for a place name
    assert all(held[k] == named[k] for k in new)
    assert len({named[k] for k in new}) == len(new)


def test_the_background_naming_renames_every_placeholder_and_a_user_rename_wins(rules_text: str) -> None:
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out = call(session=s, method="extend", args={"lasso": lasso_of(name="hochzeiger", shrink=0.10)}, buf=None)
    before = set(s.model.lifts)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    new = sorted(k for k in s.model.lifts if k not in before)
    mine = new[0]
    args: dict[str, Json] = {
        "object_id": mine,
        "name": "Meine Bahn",
        "difficulty": None,
        "capacity": None,
        "persons": None,
        "rides_down": False,
    }
    assert "state" in call(session=s, method="edit", args=args, buf=None)  # renamed before the names arrive
    saved_early = call(session=s, method="save", args={}, buf=None)["project_json"].text
    named = call(session=s, method="name_objects", args={}, buf=None)
    names = {x["id"].text: x["name"].text for x in named["state"]["lifts"]}
    assert names[mine] == "Meine Bahn"  # the user's rename is never overwritten
    assert not any(s.model.lifts[k].placeholder for k in new)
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
    assert "state" in loaded
    assert any(again.model.lifts[k].placeholder for k in new)
    renamed = call(session=again, method="name_objects", args={}, buf=None)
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
    named = call(session=s, method="name_objects", args={}, buf=None)
    new = [x["name"].text for x in (*named["state"]["slopes"], *named["state"]["lifts"]) if x["id"].text not in before]
    assert new
    assert any(k not in before for k in _placeholder_names(s=s))
    assert len(set(new)) == len(new)


def test_a_user_name_shaped_like_a_placeholder_is_never_replaced(rules_text: str) -> None:
    # Regression: placeholder status was read from the text, so a name the user typed in the placeholder's form was
    # renamed by the next background naming; the status is the object's stored fact, and a set name never has it.
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out = call(session=s, method="extend", args={"lasso": lasso_of(name="hochzeiger", shrink=0.10)}, buf=None)
    before = set(s.model.lifts)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    mine = min(k for k in s.model.lifts if k not in before)
    shaped = "New funny bear Lift"
    args: dict[str, Json] = {
        "object_id": mine,
        "name": shaped,
        "difficulty": None,
        "capacity": None,
        "persons": None,
        "rides_down": False,
    }
    assert "state" in call(session=s, method="edit", args=args, buf=None)
    assert not s.model.lifts[mine].placeholder
    call(session=s, method="name_objects", args={}, buf=None)
    assert s.model.lifts[mine].name == shaped


def test_a_value_edit_without_a_typed_name_keeps_the_name_the_naming_gave_meanwhile(rules_text: str) -> None:
    # Regression: the panel sent the placeholder it showed with a capacity edit, which restored the obsolete
    # placeholder over the place name the background naming had given meanwhile; an untouched name is sent as null.
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out = call(session=s, method="extend", args={"lasso": lasso_of(name="hochzeiger", shrink=0.10)}, buf=None)
    before = set(s.model.lifts)
    call(session=s, method="accept", args={"proposal_ids": [p["id"].text for p in out["state"]["proposals"]]}, buf=None)
    mine = min(k for k in s.model.lifts if k not in before)
    call(session=s, method="name_objects", args={}, buf=None)
    given = s.model.lifts[mine].name
    args: dict[str, Json] = {
        "object_id": mine,
        "name": None,
        "difficulty": None,
        "capacity": 1500,
        "persons": None,
        "rides_down": False,
    }
    assert "state" in call(session=s, method="edit", args=args, buf=None)
    assert s.model.lifts[mine].name == given
    assert s.model.lifts[mine].capacity == 1500
