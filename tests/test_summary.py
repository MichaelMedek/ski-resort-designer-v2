# Copyright (c) 2026 Michael Medek
"""A search loads only a resort's own features, and the summary splits the design into its core areas."""

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from backtest import call
from conftest import J, booted_session, decoded, load_area, meta_of, pair_session
from sets import HF_DIR, area_json, area_window
from test_whole_resorts import CONNECTED_SHARE, connectivity

from skicore.api import Session
from skicore.areas import validate
from skicore.constants import COORD_DECIMALS
from skicore.cores import NameInputs, core_names, lift_homes
from skicore.derive import Loaded, derive
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_arr, json_nums, json_obj, json_str, load_json
from skicore.kinds import LiftType
from skicore.loading import same_object_tol
from skicore.model import Lift

PIZOL = "3c30eddac708122c98a1ad904d7a67fc8499b342"
FLUMSERBERG = "f9d49079770850663f3c200a1956a203489c57ac"
VAETTNERBERG = "Seilbahn Vättnerberg"  # a cable car south of Pizol that alpinfans assigns to no area
VAETTNERBERG_CELL = "37_187"


def _loaded(*, rules_text: str, ids: list[str]) -> tuple[Session, dict[str, Json]]:
    """A session with the resorts loaded one search after another on one window over all of them, and its state."""
    docs = [json_obj(value=area_json(area_id=i), where=i) for i in ids]
    boxes = tuple(tuple(json_nums(value=d["bbox"], where="bbox")) for d in docs)
    win = area_window(boxes=boxes)
    s = booted_session(rules_text=rules_text)
    out: dict[str, Json] = {}
    for d in docs:
        out = call(s=s, method="load_areas", args={"areas": [d], "dem_meta": meta_of(win=win)}, buf=win.buffer())
    return s, json_obj(value=out["state"], where="state")


def _names(*, state: dict[str, Json], kind: str) -> list[str]:
    return [str(json_obj(value=x, where=kind)["name"]) for x in json_arr(value=state[kind], where=kind)]


def test_a_search_loads_only_the_features_alpinfans_assigns_the_resort(rules_text: str) -> None:
    """Regression: Pizol showed the Vättnerberg cable car, a feature of no area that reached into its padded box."""
    cell = json_obj(
        value=load_json(text=(HF_DIR / "unassigned" / f"{VAETTNERBERG_CELL}.geojson").read_text(encoding="utf-8")),
        where="cell",
    )
    names = [
        json_obj(value=json_obj(value=f, where="f")["properties"], where="p")["name"]
        for f in json_arr(value=cell["features"], where="features")
    ]
    assert VAETTNERBERG in names  # the data still holds it, only never as part of a resort
    _, state = _loaded(rules_text=rules_text, ids=[PIZOL])
    assert VAETTNERBERG not in _names(state=state, kind="lifts")
    assert json_arr(value=state["area_ids"], where="area_ids") == [PIZOL]


def test_an_area_outside_the_search_index_is_a_broken_contract(rules_text: str) -> None:
    """A search loads only resorts of the index: a feature collection of no area never reaches the planner."""
    cell = load_json(text=(HF_DIR / "unassigned" / f"{VAETTNERBERG_CELL}.geojson").read_text(encoding="utf-8"))
    win = area_window(boxes=(tuple(json_nums(value=json_obj(value=cell, where="cell")["bbox"], where="bbox")),))
    s = booted_session(rules_text=rules_text)
    with pytest.raises(ContractError, match="no resorts of the search index"):
        call(s=s, method="load_areas", args={"areas": [cell], "dem_meta": meta_of(win=win)}, buf=win.buffer())
    assert not s.model.nodes


SPLIT_LON = 9.35
FIGURE_SUMS = ("n_slopes", "n_lifts", "total_slope_length", "total_lift_length")


def test_the_summary_splits_two_resorts_into_their_named_cores_that_add_up_to_the_whole(rules_text: str) -> None:
    """Each object counts toward exactly one core, its own or the nearest one in the plane for a loose object."""
    s, state = _loaded(rules_text=rules_text, ids=[PIZOL, FLUMSERBERG])
    summary = json_obj(value=state["summary"], where="summary")
    whole = json_obj(value=summary["whole"], where="whole")
    cores = [json_obj(value=c, where="core") for c in json_arr(value=summary["cores"], where="cores")]
    assert [c["name"] for c in cores] == ["Flumserberg", "Pizol"]  # the longer lift length first
    assert len({c["id"] for c in cores}) == len(cores)
    figures = [json_obj(value=c["figures"], where="figures") for c in cores]
    loose = [json_obj(value=c["loose"], where="loose") for c in cores]
    for key in FIGURE_SUMS:
        total = sum(float(str(f[key])) + float(str(lo[key])) for f, lo in zip(figures, loose, strict=True))
        assert total == pytest.approx(float(str(whole[key])), abs=len(cores) * 2), key
    listed = [
        str(json_obj(value=o, where="o")["id"])
        for lo in loose
        for key in ("disconnected", "dead_ends")
        for o in json_arr(value=json_obj(value=lo[key], where=key)["objects"], where="o")
    ]
    outside = [k for k, v in s.der().slopes.items() if v.in_core is False]
    outside += [k for k, v in s.der().lifts.items() if v.in_core is False]
    assert sorted(listed) == sorted(outside)
    # Regression (owner): every loose lift showed the gondola's mark; each carries its own type, a slope none.
    objects = [
        json_obj(value=o, where="o")
        for lo in loose
        for key in ("disconnected", "dead_ends")
        for o in json_arr(value=json_obj(value=lo[key], where=key)["objects"], where="o")
    ]
    types = {k: str(x.lift_type) for k, x in s.model.lifts.items()}
    assert all(o["lift_type"] == types[str(o["id"])] for o in objects if o["kind"] == "lift")
    assert all(o["lift_type"] is None for o in objects if o["kind"] == "slope")
    # Flumserberg lies west and Pizol east of 9.35 degrees east: each core's loose objects lie on its own side.
    for group, west in zip(s.der().cores, (True, False), strict=True):
        lon = [float(s.model.slopes[k].coords[:, 0].mean()) for k in group.loose_slopes]
        lon += [s.model.nodes[s.model.lifts[k].top].lon for k in group.loose_lifts]
        assert all((x < SPLIT_LON) == west for x in lon)


def test_a_core_keeps_its_home_resort_name_after_a_rebuild_moves_its_lift_stations_and_ids(rules_text: str) -> None:
    """Regression: the home resort matched each lift by its id and its stations rounded to the dataset precision.

    A rebuild that renames every lift and moves its line by two units of the last decimal left the cores without a home
    resort; the whole-line match of the same object keeps it.
    """
    s, _ = _loaded(rules_text=rules_text, ids=[PIZOL, FLUMSERBERG])
    shift = np.asarray([2 * 10.0**-COORD_DECIMALS, 0.0])
    rebuilt = [
        replace(
            a,
            lifts=tuple(
                replace(x, source_id=f"{x.source_id}-rebuilt", parts=tuple(p + shift for p in x.parts)) for x in a.lifts
            ),
        )
        for a in s.areas.values()
    ]
    homes = lift_homes(model=s.model, areas=rebuilt, tol=same_object_tol(rules=s.rules), merge_m=s.rules.hubs.merge_m)
    derived = derive(
        model=s.model, loaded=Loaded(window=s.win(), homes=homes), rules=s.rules, cache=s.cache, progress=s.progress
    )
    inputs = NameInputs(model=s.model, areas=rebuilt, index=s.index)
    assert core_names(groups=derived.cores, inputs=inputs) == ("Flumserberg", "Pizol")


ISCHGL = "af-pin26"
# The Samnaun valley runs into Laret and Compatsch: a skier reaches them from the core but has no lift or walk back.
# One piece of the Ischgl valley run ends in the village 440 m from the Silvrettabahn valley station, beyond every walk.
# The run from Samnaun Dorf to Ravaisch starts 366 m from the Musellalift valley station, beyond every walk: it leads
# into the core, and nothing leads to it. The Plan Run, 219 m from that station, is walked to both ways and in the core.
ISCHGL_DEAD_ENDS = frozenset(
    {
        "Laret Run",
        "Skiweg Compatsch",
        "61",
        "Piler Run",
        "Alp Trida-Samnaun Laret",
        "Skiweg Laret-West",
        "Mittelstation Silvrettabahn A1 - Ischgl",
        "Samnaun Dorf \u2013 Talstation Ravaisch",
    }
)


PORTES_DU_SOLEIL = "70b5c16a6a584808d97c9084dd340e4c8605acdb"
MAYRHOFEN = "0e7ba1fd10a2afbc6e188d1f9936f843cc665583"


def test_a_resort_of_two_islands_shows_two_numbered_parts_and_its_stubs_as_disconnected(rules_text: str) -> None:
    """Regression (owner): Les Portes du Soleil showed four resorts, its Morzine island and two stubs named by places.

    Morzine and Les Gets, which skiers reach by bus, is part 2; the single-lift stubs are no resort, so their objects
    are listed as disconnected, and still at least the connected share of the slopes and lifts are not Disconnected.
    """
    s, state = _loaded(rules_text=rules_text, ids=[PORTES_DU_SOLEIL])
    summary = json_obj(value=state["summary"], where="summary")
    cores = [json_obj(value=c, where="core") for c in json_arr(value=summary["cores"], where="cores")]
    assert [str(c["name"]) for c in cores] == ["Les Portes du Soleil 1", "Les Portes du Soleil 2"]
    gone = [
        o
        for c in cores
        for o in json_arr(
            value=json_obj(value=json_obj(value=c["loose"], where="loose")["disconnected"], where="d")["objects"],
            where="objects",
        )
    ]
    assert [o for o in gone if json_obj(value=o, where="o")["kind"] == "lift"]
    assert connectivity(s=s)[0] >= CONNECTED_SHARE


def test_mayrhofens_ahorn_island_is_its_second_part(rules_text: str) -> None:
    """Owner design: the Ahorn, which no run joins to the Penken and Rastkogel network, is Mayrhofen Hippach 2."""
    s, state = _loaded(rules_text=rules_text, ids=[MAYRHOFEN])
    summary = json_obj(value=state["summary"], where="summary")
    cores = [json_obj(value=c, where="core") for c in json_arr(value=summary["cores"], where="cores")]
    assert [str(c["name"]) for c in cores] == ["Mayrhofen Hippach 1", "Mayrhofen Hippach 2"]
    (ahorn,) = [k for k, x in s.der().lifts.items() if x.name == "Ahornbahn"]
    (penken,) = [k for k, x in s.der().lifts.items() if x.name == "Penkenbahn"]
    first, second = s.der().cores
    assert penken in first.lifts
    assert ahorn in second.lifts


@pytest.mark.slow
def test_ischgls_end_runs_are_dead_ends_not_disconnected(rules_text: str) -> None:
    """Regression: the summary counted runs a skier reaches from the core but cannot leave as disconnected.

    The runs that lead only into the core count as one-way dead ends too, never as disconnected.
    """
    _, state = _loaded(rules_text=rules_text, ids=[ISCHGL])
    slopes = [json_obj(value=x, where="slope") for x in json_arr(value=state["slopes"], where="slopes")]
    lifts = [json_obj(value=x, where="lift") for x in json_arr(value=state["lifts"], where="lifts")]
    assert {str(x["name"]) for x in slopes if x["reach"] == "dead_end"} == ISCHGL_DEAD_ENDS
    assert not [x["name"] for x in [*slopes, *lifts] if x["reach"] == "disconnected"]
    summary = json_obj(value=state["summary"], where="summary")
    loose = [
        json_obj(value=json_obj(value=c, where="c")["loose"], where="loose")
        for c in json_arr(value=summary["cores"], where="cores")
    ]
    lists = {key: [json_obj(value=lo[key], where=key) for lo in loose] for key in ("disconnected", "dead_ends")}
    named = {
        key: {str(json_obj(value=o, where="o")["name"]) for li in v for o in json_arr(value=li["objects"], where="o")}
        for key, v in lists.items()
    }
    assert named == {"disconnected": set(), "dead_ends": set(ISCHGL_DEAD_ENDS)}
    assert sum(int(str(li["n_slopes"])) for li in lists["dead_ends"]) == len(ISCHGL_DEAD_ENDS)


PAIR = ("lermoos", "biberwier")  # the fixture resorts of pair_session, Lermoos the one with more lifts


def _state(*, s: Session) -> J:
    """The session's state exactly as the worker sends it."""
    return decoded(text=json.dumps(s.state()), where="state")


def _resort_names() -> list[str]:
    """The names of the two fixture resorts, Lermoos first."""
    return [json_str(value=load_area(name=n)["name"], where=f"{n}.name") for n in PAIR]


def _homes(*, s: Session) -> dict[str, str]:
    """Per real lift of the design, the fixture resort whose feature it was imported from."""
    own = {x.source_id: n for n in PAIR for x in validate(geojson=load_area(name=n)).lifts}
    return {k: own[src.id] for k, x in s.model.lifts.items() for src in x.sources[:1] if src.id in own}


def _named_cores(*, s: Session) -> list[J]:
    """The summary's cores, each checked to be named for every resort whose real lifts it holds and to count them all.

    The resort most of its real lifts come from leads its name, the others follow joined by " + ".
    """
    homes = _homes(s=s)
    names = dict(zip(PAIR, _resort_names(), strict=True))
    cores = _state(s=s)["summary"]["cores"].items
    for group, core in zip(s.der().cores, cores, strict=True):
        votes = Counter(homes[k] for k in group.lifts if k in homes)
        assert core["name"].text == " + ".join(names[n] for n, _ in votes.most_common())
        by_type = Counter(s.model.lifts[k].lift_type.value for k in group.lifts)
        shown = core["figures"]["lifts_by_type"]
        assert {t.value: shown[t.value].num for t in LiftType} == {t.value: by_type[t.value] for t in LiftType}
        assert core["figures"]["n_lifts"].num == len(group.lifts)
        assert core["figures"]["n_slopes"].num == len(group.slopes)
        # The core names its own slopes and lifts, which its 🎯 Centre frames.
        assert [v.text for v in core["slopes"].items] == list(group.slopes)
        assert [v.text for v in core["lifts"].items] == list(group.lifts)
    return cores


def _totals(*, core: J) -> dict[str, float]:
    """A core's summed figures over its own and its loose objects together."""
    return {key: core["figures"][key].num + core["loose"][key].num for key in FIGURE_SUMS}


def _lift_named(*, s: Session, name: str) -> Lift:
    """The design's lift of a name."""
    return next(x for k, x in s.model.lifts.items() if s.der().lifts[k].name == name)


def _at(*, s: Session, node: str) -> list[float]:
    """A node's longitude and latitude, where a click lands on it."""
    n = s.model.nodes[node]
    return [n.lon, n.lat]


def _hand_join(*, s: Session) -> tuple[str, list[J]]:
    """Join the two fixture resorts by hand: the drawn slope down from Lermoos, then the gondola placed back up.

    Returns:
        The drawn slope's id, and the summary's cores between the two steps, the slope leading one way only.
    """
    top, valley = _lift_named(s=s, name="Hochmoos-Express").top, _lift_named(s=s, name="Marienbergbahn I").bottom
    drawn = call(s=s, method="route_slope", args={"sketch": [_at(s=s, node=top), _at(s=s, node=valley)]}, buf=None)
    assert "slope_id" in drawn, drawn
    one_way = _named_cores(s=s)
    args = {"a": _at(s=s, node=valley), "b": _at(s=s, node=top), "type": LiftType.GONDOLA.value}
    placed = call(s=s, method="place_lift", args=args, buf=None)
    assert "lift_id" in placed, placed
    return json_str(value=drawn["slope_id"], where="slope_id"), one_way


def _assert_combined(*, s: Session, apart: list[J], joined: J, slope_id: str) -> None:
    """The joined core's figures are the whole design's, and the two resorts' with the joining slope and gondola added.

    The gondola's stations stand wall to wall with the stations already on their nodes, which parts them a little, so
    the lifts are measured anew; the slopes and the counts add up exactly as they were.
    """
    whole = _state(s=s)["summary"]["whole"]
    assert _totals(core=joined) == pytest.approx({key: whole[key].num for key in FIGURE_SUMS}, abs=2)
    m = s.der().slopes[slope_id].m
    new = {"n_slopes": 1.0, "n_lifts": 1.0, "total_slope_length": m.length}
    combined = {key: sum(_totals(core=c)[key] for c in apart) + v for key, v in new.items()}
    assert {key: _totals(core=joined)[key] for key in new} == pytest.approx(combined, abs=len(apart) + 1)
    shown = joined["figures"]["lifts_by_type"]
    earlier = [c["figures"]["lifts_by_type"] for c in apart]
    added = Counter({LiftType.GONDOLA.value: 1})
    assert {t.value: shown[t.value].num for t in LiftType} == {
        t.value: sum(x[t.value].num for x in earlier) + added[t.value] for t in LiftType
    }


def test_a_hand_join_of_two_resorts_is_one_core_named_for_both_with_their_combined_figures(rules_text: str) -> None:
    """Owner rule: a joined core counts every lift of both resorts and names them both, the one of more lifts first.

    A slope drawn from the top of Lermoos's Hochmoos-Express down to the valley station of Biberwier's Marienbergbahn I
    leads one way only, so the two cores stand apart; a gondola placed back up between the two stations makes the two
    networks one, and its core holds the figures of both resorts and of the slope and lift that join them.
    """
    s = pair_session(rules_text=rules_text)
    names = _resort_names()
    apart = _named_cores(s=s)
    assert [c["name"].text for c in apart] == names
    slope_id, one_way = _hand_join(s=s)
    assert [c["name"].text for c in one_way] == names
    (joined,) = _named_cores(s=s)
    assert joined["name"].text == " + ".join(names)
    (group,) = s.der().cores
    assert sorted(group.lifts) == sorted(s.model.lifts)
    assert slope_id in group.slopes
    _assert_combined(s=s, apart=apart, joined=joined, slope_id=slope_id)


# CHOICE protocol: an Extend lasso over all of Biberwier and the southern slopes of Lermoos, so that runs from either
# reach towards the other resort's slopes: west, south, east and north, in degrees.
_BOTH_BOX = (10.845, 47.345, 10.905, 47.39)


def test_an_extend_over_two_resorts_never_joins_them_so_each_core_keeps_its_own_name(rules_text: str) -> None:
    """Owner rule: Extend only fills its lasso and never joins resorts, not by a run crossing the other's slope either.

    The SCC gate sees a crossing as the node accepting builds there, so no system that would join the two networks is
    proposed: accepted in full, the proposals leave each core named for its own resort, counting the lifts added to it.
    """
    s = pair_session(rules_text=rules_text)
    before = [frozenset(g.lifts) for g in s.der().cores]
    w, so, e, n = _BOTH_BOX
    call(s=s, method="extend", args={"lasso": [[w, so], [e, so], [e, n], [w, n]]}, buf=None)
    ids = [p.id for p in s.proposals]
    assert ids
    call(s=s, method="accept", args={"proposal_ids": ids}, buf=None)
    cores = _named_cores(s=s)
    assert sorted(c["name"].text for c in cores) == sorted(_resort_names())
    after = [frozenset(g.lifts) for g in s.der().cores]
    assert sorted(len([a for a in after if b <= a]) for b in before) == [1, 1]
    assert frozenset().union(*after) == frozenset(s.model.lifts)
