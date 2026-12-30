# Copyright (c) 2026 Michael Medek
"""Learning: one pass of statistics of the raw data and theory, reading no learned value and running no planner."""

import importlib.util
from dataclasses import replace

import numpy as np
import pytest
from calibrate import r
from conftest import ROOT, load_area
from learn import (
    DomainPatterns,
    LiftContext,
    build_rules,
    combined_lifts,
    commonness_rules,
    learn_tables,
    learning_steps,
    sample_area,
    shape_exclusion,
)
from learn import rules_text as published_text
from sets import area as learning_area
from test_graph import SOELDEN

from skicore.areas import validate
from skicore.constants import STEEP_LONG_M
from skicore.jsonvalue import json_nums, json_obj
from skicore.kinds import GENERATABLE, Kind, RunClass
from skicore.router import escalation_doublings, grade_penalty
from skicore.rules import Rules


def test_learning_orients_every_run_and_lift_by_the_sign_of_its_raw_end_heights() -> None:
    """Regression: learning oriented runs and lifts by the height noise, a value learned earlier in the same pass.

    Owner rule: learning reads only raw data and theory, so every run falls from its start to its end and every lift
    rises from its bottom to its top by their raw end heights, a tie keeping the mapped order.
    """
    a = learning_area(area_id=SOELDEN)
    smp = sample_area(area_id=a.id, a=a, steps=learning_steps())
    z = {e.key: e.z for e in smp.endpoints}
    runs = {e.key[0] for e in smp.endpoints if not e.is_lift}
    lifts = {e.key[0] for e in smp.endpoints if e.is_lift}
    assert runs
    assert lifts
    assert all(z[k, 0] >= z[k, 1] for k in runs)
    assert all(z[k, 0] <= z[k, 1] for k in lifts)


@pytest.mark.slow
@pytest.mark.timeout(14400)
def test_learning_twice_writes_the_same_rules() -> None:
    """Owner rule: every learned value is a statistic of the raw data and theory alone, learned anew by each pass.

    No value reads another, an earlier learning run or the planner, so a second pass writes exactly the first's file.
    """
    first = published_text(rules=build_rules(learned=learn_tables()))
    assert published_text(rules=build_rules(learned=learn_tables())) == first


def test_a_measurement_that_is_no_number_stops_learning_and_an_infinite_extreme_does_not() -> None:
    """Regression: a NaN measurement was silently dropped from its commonness table instead of stopping learning."""
    a = validate(geojson=load_area(name="hochzeiger"))
    smp = sample_area(area_id=a.id, a=a, steps=learning_steps())
    lifts = [replace(x, lift_type=t) for t in GENERATABLE for x in smp.lifts if x.length > 0]
    assert commonness_rules(lifts=lifts)
    with pytest.raises(SystemExit, match="no number"):
        commonness_rules(lifts=[*lifts, replace(lifts[0], sag=float("nan"))])
    assert commonness_rules(lifts=[*lifts, replace(lifts[0], sag=float("inf"))])


def test_the_joint_sample_holds_every_real_lift_of_its_type_once() -> None:
    """The type posterior's density is estimated on exactly the lifts the type's tables count, as (length, vertical)."""
    a = validate(geojson=load_area(name="hochzeiger"))
    smp = sample_area(area_id=a.id, a=a, steps=learning_steps())
    lifts = [replace(x, lift_type=t) for t in GENERATABLE for x in smp.lifts if x.length > 0]
    joint = json_obj(value=commonness_rules(lifts=lifts)["joint"], where="joint")
    for t in GENERATABLE:
        mine = json_obj(value=joint[t.value], where=t.value)
        got = sorted(
            zip(json_nums(value=mine["length"], where="l"), json_nums(value=mine["vertical"], where="v"), strict=True)
        )
        want = sorted((r(x=x.length), r(x=x.rise)) for x in lifts if x.lift_type == t)
        assert got == want


def test_every_run_spanning_the_long_window_is_a_learning_run_however_gentle() -> None:
    """Regression: hand-set drop, mean-grade and sinuosity cut-offs dropped real pistes from the learning sample."""
    a = validate(geojson=load_area(name="hochzeiger"))
    m = sample_area(area_id=a.id, a=a, steps=learning_steps()).runs[0].m
    gentle = np.linspace(1.0, 0.0, m.z.size)
    assert not shape_exclusion(m=replace(m, s=m.s * (STEEP_LONG_M / m.length), z=gentle))
    assert shape_exclusion(m=replace(m, s=m.s * ((STEEP_LONG_M - 1.0) / m.length), z=gentle))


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


def test_the_router_weights_are_theory_values_derived_at_load_and_no_planner_run_fits(rules: Rules) -> None:
    """Regression: a coordinate search fitted the router weights to the planner's own routes of the real runs.

    Owner rule: no learning step runs the planner. Every term costs one metre per metre at its bound, so the grade
    term is continuous at level ground and at the cap, and the escalation stops after the doublings by which the grade
    weight at the cap exceeds the other terms at their bounds: the unit terms for a generated line, whose precision is
    its corridor, more for a drawn sketch held within the merge distance.
    """
    cal = rules.calibration
    run = rules.runs[RunClass.RED]
    eps = 1e-9
    g = np.asarray([-eps, eps, run.cap100 - eps, run.cap100 + eps], dtype=np.float64)
    p = grade_penalty(g=g, run=run, rules=rules)
    assert p.item(0) == pytest.approx(p.item(1), abs=1e-6)
    assert p.item(2) == pytest.approx(p.item(3), abs=1e-6)
    generated = 1.0 + cal.router_w_cross + cal.router_w_sketch + cal.router_w_back
    drawn = (
        1.0
        + cal.router_w_cross
        + cal.router_w_sketch * (cal.corridor_max_m / rules.hubs.merge_m) ** 2
        + cal.router_w_back
    )
    for others in (generated, drawn):
        n = escalation_doublings(others=others, cal=cal)
        assert cal.grade_above_w * 2.0 ** (n - 1) <= others < cal.grade_above_w * 2.0**n
    assert escalation_doublings(others=drawn, cal=cal) > escalation_doublings(others=generated, cal=cal)
    assert cal.grid_route_m == cal.learn_resample_m
