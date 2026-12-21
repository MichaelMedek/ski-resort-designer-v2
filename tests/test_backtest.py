# Copyright (c) 2026 Michael Medek
"""The backtest regression on the validation resorts (slow; cached DEM and local build), and its fast contracts.

The rules domains, the identity-exact half split and the one-to-one recall run on committed fixtures.
"""

import json
import sys

import numpy as np
import pytest
from backtest import half_split, hidden_capacity_json, kept_area_json, main, matched, session_for, window_for
from conftest import load_area
from sets import area, area_json, learning_set, validation_set

from skicore.areas import importable, validate
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_arr, json_obj, load_json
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
            win=window_for(boxes=((a.bbox[0], a.bbox[1], a.bbox[2], a.bbox[3]),)),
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
        (("calibration", "corridor_max_m", "value"), 160),
        (("calibration", "escalation_count", "value"), 2.5),
        (("calibration", "ext_band_share", "value"), 1.5),
        (("calibration", "ext_realism_min", "value"), -0.1),
        (("runs", "easy", "cap100"), 10.0),
        (("runs", "easy", "cross_max"), 13.5),
        (("runs", "easy", "terrain_band"), [20.0, 20.0]),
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


def test_a_realism_threshold_above_one_is_in_its_domain(rules_text: str) -> None:
    """Regression: the realism ratio was held to a share in [0, 1], but a run steeper than its target exceeds one."""
    path = ("calibration", "ext_realism_min", "value")
    assert load_rules(
        text=_mutated(rules_text=rules_text, path=path, value=1.25)
    ).calibration.ext_realism_min == pytest.approx(1.25)
