# Copyright (c) 2026 Michael Medek
"""Learning: it measures real lifts and runs by the same rules the planner imports and builds them with."""

import importlib.util
import math
from dataclasses import replace
from typing import TYPE_CHECKING, assert_never, cast

import calibrate
import numpy as np
import pytest
from calibrate import Calibration, r
from conftest import ROOT, load_area, load_window, loaded_session
from learn import (
    DomainPatterns,
    LiftContext,
    combined_lifts,
    commonness_rules,
    learning_steps,
    mean_speeds,
    published_calibration,
    sample_area,
    shape_exclusion,
)

from skicore.areas import validate
from skicore.constants import STEEP_LONG_M
from skicore.geo import pair_distance
from skicore.jsonvalue import json_nums, json_obj, load_json
from skicore.kinds import GENERATABLE, Kind, RunClass
from skicore.loading import identity
from skicore.rules import Rules
from skicore.terrain import elevation

if TYPE_CHECKING:
    from concurrent.futures import ProcessPoolExecutor
elif not TYPE_CHECKING:
    pass  # the other case leaves everything as it is
else:
    assert_never(TYPE_CHECKING)


def test_learning_and_import_orient_a_nearly_level_run_alike(rules_text: str, rules: Rules) -> None:
    """Regression: learning turned round every run whose end lay above its start, import only beyond the noise.

    The import keeps the mapped way as the line it was imported with and runs the slope through the node its mapped
    start was joined into, within the merge distance of it: its first vertex, or one inside a slope joined there.
    """
    a = validate(geojson=load_area(name="hochzeiger"))
    eps = rules.hubs.level_eps_m
    win = load_window(name="hochzeiger")
    level = []
    for run in a.runs:
        z = elevation(window=win, lon=run.lonlat[[0, -1], 0], lat=run.lonlat[[0, -1], 1])
        if 0.0 < z.item(1) - z.item(0) <= eps:
            level.append(run)
        elif not (0.0 < z.item(1) - z.item(0) <= eps):
            pass  # the other case leaves everything as it is
        else:
            msg = "unreachable: the condition holds or not"
            raise ValueError(msg)
    assert level  # the fixture holds runs whose mapped end lies within the noise above their start
    smp = sample_area(area_id=a.id, a=a, steps=learning_steps(), level_eps_m=eps)
    start = {e.key[0]: e.xy for e in smp.endpoints if e.key[1] == 0}
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=win)
    imported = {src.id: (src.line, x.coords[:, :2]) for x in s.model.slopes.values() for src in x.sources}
    for run in level:
        key = identity(kind=Kind.SLOPE, source_id=run.source_id, line=run.lonlat)
        assert np.allclose(start[key], smp.frame.xy_of(lonlat=run.lonlat[:1, :])[0, :])  # learning keeps the mapped way
        line, coords = imported[run.source_id]
        assert np.array_equal(line, run.lonlat)  # and so does import
        mapped_start = np.broadcast_to(run.lonlat[:1, :], coords.shape)
        assert float(np.amin(pair_distance(a=coords, b=mapped_start))) <= rules.hubs.merge_m


def test_a_measurement_that_is_no_number_stops_learning_and_an_infinite_extreme_does_not(rules: Rules) -> None:
    """Regression: a NaN measurement was silently dropped from its commonness table instead of stopping learning."""
    a = validate(geojson=load_area(name="hochzeiger"))
    smp = sample_area(area_id=a.id, a=a, steps=learning_steps(), level_eps_m=rules.hubs.level_eps_m)
    lifts = [replace(x, lift_type=t) for t in GENERATABLE for x in smp.lifts if x.length > 0]
    assert commonness_rules(lifts=lifts)
    with pytest.raises(SystemExit, match="no number"):
        commonness_rules(lifts=[*lifts, replace(lifts[0], sag=float("nan"))])
    assert commonness_rules(lifts=[*lifts, replace(lifts[0], sag=float("inf"))])


def test_the_joint_sample_holds_every_real_lift_of_its_type_once(rules: Rules) -> None:
    """The type posterior's density is estimated on exactly the lifts the type's tables count, as (length, vertical)."""
    a = validate(geojson=load_area(name="hochzeiger"))
    smp = sample_area(area_id=a.id, a=a, steps=learning_steps(), level_eps_m=rules.hubs.level_eps_m)
    lifts = [replace(x, lift_type=t) for t in GENERATABLE for x in smp.lifts if x.length > 0]
    joint = json_obj(value=commonness_rules(lifts=lifts)["joint"], where="joint")
    for t in GENERATABLE:
        mine = json_obj(value=joint[t.value], where=t.value)
        got = sorted(
            zip(json_nums(value=mine["length"], where="l"), json_nums(value=mine["vertical"], where="v"), strict=True)
        )
        want = sorted((r(x=x.length), r(x=x.rise)) for x in lifts if x.lift_type == t)
        assert got == want


def test_a_lift_type_runs_at_the_median_speed_of_its_real_lifts_with_a_published_ride_time(rules: Rules) -> None:
    """Regression: a hand-set line speed (5 m/s for every chairlift) misjudged real ride times."""
    a = validate(geojson=load_area(name="hochzeiger"))
    smp = sample_area(area_id=a.id, a=a, steps=learning_steps(), level_eps_m=rules.hubs.level_eps_m)
    lifts = [x for x in smp.lifts if x.length > 0]
    timed = [x for x in lifts if x.duration > 0]
    assert timed  # the fixture publishes ride times
    want = float(np.median([np.hypot(x.length, x.rise) / x.duration for x in timed]))
    untimed = replace(timed[0], duration=0.0)  # an unpublished ride time is no speed
    assert float(np.median(mean_speeds(lifts=[*lifts, untimed]))) == pytest.approx(want)


def test_every_run_spanning_the_long_window_is_a_learning_run_however_gentle(rules: Rules) -> None:
    """Regression: hand-set drop, mean-grade and sinuosity cut-offs dropped real pistes from the learning sample."""
    a = validate(geojson=load_area(name="hochzeiger"))
    m = sample_area(area_id=a.id, a=a, steps=learning_steps(), level_eps_m=rules.hubs.level_eps_m).runs[0].m
    assert not shape_exclusion(m=replace(m, length=STEEP_LONG_M, drop=1.0))
    assert shape_exclusion(m=replace(m, length=STEEP_LONG_M - 1.0))


def test_a_lift_two_learning_domains_share_counts_once_with_both_contexts() -> None:
    """Regression: the purpose statistics counted a lift of two overlapping learning domains twice.

    It counts once, with whatever either network gives it.
    """
    shared = (Kind.LIFT.value, "shared", b"stations")
    alone = (Kind.LIFT.value, "alone", b"stations")
    first = LiftContext(
        back=frozenset({RunClass.BLUE}), classes=frozenset({RunClass.BLUE}), connect=False, summit=True, valley=False
    )
    second = LiftContext(
        back=frozenset({RunClass.RED}),
        classes=frozenset({RunClass.RED}),
        connect=True,
        summit=True,
        valley=False,
    )
    per = [
        DomainPatterns(lifts={shared: first}),
        DomainPatterns(lifts={shared: second, alone: first}),
    ]
    got = combined_lifts(per=per)
    assert len(got) == 2
    joined = got[[alone, shared].index(shared)]
    assert joined.back == frozenset({RunClass.BLUE, RunClass.RED})
    assert joined.connect
    assert len(joined.classes) == 2


def test_the_alpinfans_query_skill_reads_zero_as_unpublished_and_rejects_a_negative_measurement() -> None:
    """Regression: the skill read a negative capacity or length as unpublished, hiding a changed source format."""
    spec = importlib.util.spec_from_file_location(
        "af_query", ROOT / ".claude" / "skills" / "alpinfans-ski-data" / "scripts" / "af_query.py"
    )
    assert spec is not None
    assert spec.loader is not None
    af = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(af)
    assert af.published_number(0, positive=True, what="capacity") is None
    assert af.published_number(None, positive=True, what="capacity") is None
    assert af.published_number(1200, positive=True, what="capacity") == pytest.approx(1200.0)
    assert af.published_number(-5.0, positive=False, what="ele_min") == pytest.approx(-5.0)
    with pytest.raises(af.SkillError, match="negative"):
        af.published_number(-1, positive=True, what="capacity")


def _unchanged(*, base: Calibration) -> Calibration:
    """A completion that keeps the calibration as given: the routes of the study are stubbed."""
    return base


@pytest.mark.parametrize(
    ("ceiling", "kept"),
    [("same class", "ceiling"), ("one class harder", "ceiling"), ("far harder", "floor"), ("lost", "floor")],
)
def test_the_grid_study_keeps_the_step_ceiling_only_while_every_run_stays_within_one_class(
    rules_text: str, rules: Rules, monkeypatch: pytest.MonkeyPatch, ceiling: str, kept: str
) -> None:
    """The routing step is the ceiling while re-routed runs keep their class at the floor within one, else the floor."""
    low, high = rules.classify300
    blue, red = low / 2, (low + high) / 2
    at_ceiling = {
        "same class": [low / 3, blue],
        "one class harder": [red, blue],
        "far harder": [high + 1.0, blue],
        "lost": [math.nan, blue],
    }[ceiling]
    routed = iter([[blue, blue], at_ceiling])  # the floor is routed first

    def evaluate(*, pool: object, rules_text: str, sample: object) -> tuple[None, list[float]]:
        del pool, rules_text, sample
        return None, next(routed)

    monkeypatch.setattr(calibrate, "evaluate", evaluate)
    doc = json_obj(value=load_json(text=rules_text), where="rules")
    fit = calibrate.Fit(
        pool=cast("ProcessPoolExecutor", None),
        rules_dict={k: v for k, v in doc.items() if k != "calibration"},
        complete=_unchanged,
    )
    step = calibrate.grid_study(fit=fit, cal=published_calibration(rules_text=rules_text), sample=[])
    assert step == {"ceiling": r(x=calibrate.STEP_CEILING_M), "floor": r(x=calibrate.STEP_FLOOR_M)}[kept]


def test_the_router_search_takes_a_trial_that_routes_as_close_with_a_side_gradient_more_like_real_runs(
    rules_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the search scored the distance alone, so the side-gradient terms were weighted by nothing they did.

    A trial as close to the real runs whose side gradient and earthwork come nearer to theirs is taken; one that pays
    for that with as much distance relatively is not.
    """
    doc = json_obj(value=load_json(text=rules_text), where="rules")
    start = calibrate.Score(routed=10, median=20.0, cross=4.0, earth=50.0)
    closer = calibrate.Score(routed=10, median=20.0, cross=2.0, earth=40.0)

    def evaluate(*, pool: object, rules_text: str, sample: object) -> tuple[calibrate.Score, list[float]]:
        del pool, sample
        cal = json_obj(value=json_obj(value=load_json(text=rules_text), where="rules")["calibration"], where="cal")
        w = json_obj(value=cal["router_w_cross"], where="router_w_cross")["value"]
        e = json_obj(value=cal["router_w_earth"], where="router_w_earth")["value"]
        trials = {
            (r(x=2 * start_w), start_e): closer,
            # +50 % distance for -25 % cross gap: no better overall.
            (r(x=start_w / 2), start_e): calibrate.Score(routed=10, median=30.0, cross=3.0, earth=50.0),
        }
        key = (cast("float", w), cast("float", e))
        if key in trials:
            return trials[key], []
        elif key not in trials:
            return start, []
        else:
            msg = f"unreachable: trial {key} is listed or not"
            raise ValueError(msg)

    published = published_calibration(rules_text=rules_text)
    start_w = cast("float", published["router_w_cross"]["value"])
    start_e = cast("float", published["router_w_earth"]["value"])
    monkeypatch.setattr(calibrate, "evaluate", evaluate)
    monkeypatch.setattr(calibrate, "SEARCH_PASSES", 1)
    fit = calibrate.Fit(
        pool=cast("ProcessPoolExecutor", None),
        rules_dict={k: v for k, v in doc.items() if k != "calibration"},
        complete=_unchanged,
    )
    cal, best = calibrate.coordinate_search(fit=fit, cal=published, sample=[])
    assert cal["router_w_cross"]["value"] == r(x=2 * start_w)
    assert cal["router_w_earth"]["value"] == start_e
    assert best == closer
