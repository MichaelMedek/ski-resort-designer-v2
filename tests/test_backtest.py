# Copyright (c) 2026 Michael Medek
"""The backtest regression on the validation resorts (slow; cached DEM and local build), and its fast contracts.

The rules domains, the identity-exact half split and the one-to-one recall run on committed fixtures.
"""

import json
import sys

import numpy as np
import pytest
from backtest import (
    half_split,
    hidden_capacity_json,
    kept_area_json,
    main,
    mapped,
    matched,
    session_for,
)
from conftest import load_area, load_window, loaded_session
from learn import connection_rows, connection_ways, held_out_ids, learning_inputs
from sets import area, area_json, area_path, area_window, feature_ids, full_area, learning_set, validation_set

from skicore.areas import importable, validate
from skicore.constants import COMMON_EXTREME_PCT, COMMON_PERCENTILES, COMMON_TAIL_PCT
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_arr, json_obj, load_json
from skicore.loading import run_identity
from skicore.rules import load_rules


@pytest.mark.slow
@pytest.mark.timeout(14400)
def test_the_backtest_meets_every_regression_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole backtest exactly as run by hand; a missed threshold exits with the misses."""
    monkeypatch.setattr(sys, "argv", ["backtest.py"])
    main()


@pytest.mark.slow
@pytest.mark.timeout(3600)
def test_every_validation_and_learning_domain_loads(rules_text: str) -> None:
    """Regression: big real domains must load (shared summits, short runs, repeated ids) without a crash."""
    for row in [*learning_set(), *validation_set()]:
        a = area(area_id=row.id)
        s = session_for(
            rules_text=rules_text,
            areas=[area_json(area_id=row.id)],
            win=area_window(boxes=(a.bbox,)),
        )
        assert s.model.lifts or s.model.slopes, row.name


def _mutated(*, rules_text: str, path: tuple[str, ...], value: Json) -> str:
    doc = json_obj(value=load_json(text=rules_text), where="rules.json")
    node = doc
    for key in path[:-1]:
        node = json_obj(value=node[key], where=key)
    node[path[-1]] = value
    return json.dumps(doc)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("calibration", "grid_route_m", "value"), 0),
        (("calibration", "grade_over_w", "value"), 0),
        (("calibration", "corridor_max_m", "value"), 100),  # below the corridor minimum
        (("calibration", "escalation_count", "value"), 2.5),
        (("calibration", "ext_run_gap_m", "value"), 0),
        (("commonness", "run_per_lift_m"), 0),
        (("commonness", "joint", "chairlift", "length"), [1000.0, 2000.0]),  # one vertical per length
        (("commonness", "joint", "gondola"), {"length": [900.0, 1800.0], "vertical": [300.0, 600.0]}),  # not its n
        (("runs", "easy", "cap100"), 10.0),
        (("runs", "easy", "cross_max"), 13.5),
        (("lifts", "gondola", "capacity", "p10"), 9000),
        (("lifts", "gondola", "share"), -0.1),
        (("lifts", "chairlift", "interval", "headway_s"), 0),
        (("lifts", "gondola", "interval", "per_person_s"), -0.5),
        (("lifts", "gondola", "interval"), None),
        (("lifts", "funicular", "interval"), {"headway_s": 5.0, "per_person_s": 0.5, "n": 3, "objective": "x"}),
        (("classify300",), [20.1, 20.1, 36.3, 40.1]),
        (("meta", "n_resorts"), 59),
        (("meta", "built_utc"), 20261221),
    ],
)
def test_a_parameter_outside_its_domain_is_a_contract_error(
    rules_text: str, path: tuple[str, ...], value: Json
) -> None:
    """Regression: zero steps and scales, equal bounds, unordered percentiles and coerced metadata loaded silently."""
    with pytest.raises(ContractError):
        load_rules(text=_mutated(rules_text=rules_text, path=path, value=value))


@pytest.mark.parametrize(
    ("lo", "hi"),
    [
        (COMMON_TAIL_PCT, COMMON_EXTREME_PCT),  # the upper tail: p95 = p99
        (COMMON_PERCENTILES - 1 - COMMON_EXTREME_PCT, COMMON_PERCENTILES - 1 - COMMON_TAIL_PCT),  # the lower: p1 = p5
    ],
)
def test_a_ranking_tail_tied_between_its_tail_and_extreme_percentile_is_a_contract_error(
    rules_text: str, lo: int, hi: int
) -> None:
    """The degenerate tail: equal tail and extreme percentiles of a continuous measure are a broken table, no atom."""
    doc = json_obj(value=load_json(text=rules_text), where="rules.json")
    lifts = json_obj(value=json_obj(value=doc["commonness"], where="commonness")["lifts"], where="lifts")
    values = json_arr(value=json_obj(value=lifts["chairlift"], where="chairlift")["length"], where="length")
    tied = [*values[: lo + 1], *([values[lo]] * (hi - lo)), *values[hi + 1 :]]
    with pytest.raises(ContractError, match="tail needs a spread"):
        load_rules(
            text=_mutated(rules_text=rules_text, path=("commonness", "lifts", "chairlift", "length"), value=tied)
        )


def test_the_half_split_withholds_every_hidden_feature_by_its_complete_identity() -> None:
    """Regression: features were kept by plain source id, which is not unique, so a hidden twin could stay loaded."""
    full = load_area(name="hochzeiger")
    a = importable(area=validate(geojson=full))
    keep, hide, _ = half_split(a=a)
    kept = json_arr(
        value=json_obj(value=kept_area_json(keep=keep, hide=hide, full=full), where="kept")["features"],
        where="features",
    )
    reread = importable(area=validate(geojson={**full, "features": kept}))
    assert len(reread.lifts) == len(keep.lifts)
    assert len(reread.runs) == len(keep.runs)
    assert hide.lifts
    assert hide.runs


def test_the_capacity_protocol_hides_every_published_capacity_and_nothing_else() -> None:
    full = load_area(name="hochzeiger")
    shown = validate(geojson=full)
    hidden = validate(geojson=hidden_capacity_json(full=full, where="hochzeiger"))
    assert any(x.capacity > 0 for x in shown.lifts)
    assert all(x.capacity == 0 for x in hidden.lifts)
    assert [(x.source_id, x.occupancy) for x in hidden.lifts] == [(x.source_id, x.occupancy) for x in shown.lifts]
    assert len(hidden.runs) == len(shown.runs)


def test_one_generated_top_recovers_at_most_one_hidden_top() -> None:
    hidden = [np.asarray([0.0, 0.0]), np.asarray([50.0, 0.0])]
    assert matched(hidden=hidden, generated=[np.asarray([25.0, 0.0])], radius=400.0) == 1
    assert matched(hidden=hidden, generated=[np.asarray([0.0, 10.0]), np.asarray([50.0, 10.0])], radius=400.0) == 2
    assert matched(hidden=hidden, generated=[np.asarray([0.0, 900.0])], radius=400.0) == 0


def test_the_learning_provenance_covers_every_area_file_learning_reads() -> None:
    # Regression: the walk distance is learned from every non-validation domain's connection ways, and learning reads
    # every validation domain's identities to hold them out, but the content hash covered only the learning set's
    # files, so changes to those inputs went unrecorded; the hash covers exactly what learning reads.
    inputs = set(learning_inputs(rows=learning_set()))
    read = {area_path(area_id=row.id) for row in (*learning_set(), *connection_rows(), *validation_set())}
    assert {p for p in inputs if p.suffix == ".geojson"} == read


def test_only_the_values_that_cannot_be_fitted_yet_stay_hand_set(rules_text: str) -> None:
    # Regression: twelve active routing and extension values kept a hand-set provenance; the uphill limit and the
    # corridor are learned, the peak count, the systems per round and their spacing follow from the build loop, and the
    # below-flat weight is fitted. Only the values the data cannot identify yet remain.
    cal = json_obj(value=json_obj(value=load_json(text=rules_text), where="rules.json")["calibration"], where="cal")
    hand_set = {k for k, v in cal.items() if json_obj(value=v, where=k)["fitted_on"] == "not fitted"}
    assert hand_set == set()
    assert not {"ext_peaks", "ext_per_round", "ext_system_spacing_m"} & set(cal)


def test_a_connection_way_a_validation_domain_holds_is_never_learned_from_an_overlapping_area() -> None:
    """Regression: connection ways were held out by area id, so an overlapping area still fed held-out ways in."""
    row = next(r for r in connection_rows() if connection_ways(rows=(r,), held_out=frozenset()))
    held = frozenset(run_identity(run=r) for r in full_area(area_id=row.id).runs)  # as if a validation domain held them
    assert connection_ways(rows=(row,), held_out=held) == []
    assert held_out_ids() >= feature_ids(area_id=validation_set()[0].id)


def test_the_sets_tell_apart_distinct_features_that_share_an_alpinfans_id() -> None:
    """Regression: the split knew a feature by kind and base id alone, so distinct features sharing an id merged."""
    ids = [feature_ids(area_id=row.id) for row in (*learning_set(), *validation_set())]
    assert any(len({(kind, base) for kind, base, _ in x}) < len(x) for x in ids)


def test_the_naming_protocol_keeps_each_mapped_name_on_its_own_feature_when_two_share_an_id(rules_text: str) -> None:
    """Regression: the map's names were looked up by base id, so an unnamed run sharing a named run's id kept a name."""
    doc = load_area(name="hochzeiger")
    feats = [json_obj(value=f, where="feature") for f in json_arr(value=doc["features"], where="features")]
    props = [json_obj(value=f["properties"], where="properties") for f in feats]
    a = importable(area=validate(geojson=doc))
    named = next(r for r in a.runs if r.name)
    unnamed = next(r for r in a.runs if not r.name)
    for p in props:
        if p["kind"] == "run" and p["id"] == unnamed.source_id:
            p["id"] = named.source_id
    shared = validate(geojson=doc)
    s = loaded_session(rules_text=rules_text, areas=[doc], win=load_window(name="hochzeiger"))
    model = mapped(s=s, a=shared)
    names = sorted(str(x.name) for x in model.slopes.values() if x.source_id == named.source_id)
    assert names == sorted([named.name, "None"])
