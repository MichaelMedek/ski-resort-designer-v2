# Copyright (c) 2026 Michael Medek
"""A search loads only a resort's own features, and the summary splits the design into its core areas."""

from dataclasses import replace

import numpy as np
import pytest
from backtest import call
from conftest import booted_session, meta_of
from sets import HF_DIR, area_json, area_window

from skicore.api import Session
from skicore.constants import COORD_DECIMALS
from skicore.cores import NameInputs, core_names
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_arr, json_nums, json_obj, load_json
from skicore.loading import same_object_tol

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
FIGURE_SUMS = ("n_slopes", "n_lifts", "total_slope_length", "total_lift_length", "total_drop", "total_rise")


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
    assert sum(int(str(lo["n_disconnected"])) for lo in loose) == whole["n_disconnected"]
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
    inputs = NameInputs(
        model=s.model, areas=rebuilt, index=s.index, tol=same_object_tol(rules=s.rules), merge_m=s.rules.hubs.merge_m
    )
    assert core_names(groups=s.der().cores, inputs=inputs) == ("Flumserberg", "Pizol")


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
        "Munt da Chierns Run",
        "Alp Trida-Samnaun Laret",
        "Skiweg Laret-West",
        "Mittelstation Silvrettabahn A1 - Ischgl",
        "Samnaun Dorf \u2013 Talstation Ravaisch",
    }
)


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
    whole = json_obj(value=summary["whole"], where="whole")
    assert (whole["n_disconnected"], whole["n_dead_end"]) == (0, len(ISCHGL_DEAD_ENDS))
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
