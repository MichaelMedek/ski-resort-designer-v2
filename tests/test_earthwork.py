# Copyright (c) 2026 Michael Medek
"""Earthwork: the original app's belt model, ranked in routing, warned on sketches and gated on generated runs."""

import json
from typing import assert_never

import numpy as np
import pytest
from backtest import CONNECT_CASES, call, connect_session, tops_and_lasso
from conftest import call as call_api
from conftest import load_area, load_window, loaded_session

from skicore.api import Session
from skicore.constants import WIDTH_BAND, WidthBand
from skicore.earthwork import (
    buildable,
    edge_cut,
    equivalent_length,
    excess_ratio,
    longest_unrealistic,
    needs_unrealistic,
    side_cut,
)
from skicore.geo import frame_for
from skicore.jsonvalue import json_obj, load_json
from skicore.kinds import RunClass
from skicore.polyline import LineMeasure
from skicore.rules import Rules
from skicore.terrain import elevation
from skicore.width import cut_limit, slope_width

# The side-gradient regression: its traverses, and the share of their earthwork the learned weights keep at most.
SIDE_SKETCHES = 60
SIDE_EARTH_SHARE = 0.97
# The original app's constants: a 2.5 m excavator threshold and its (min, max) belt widths per colour of the three.
OLD_THRESHOLD_M = 2.5
OLD_BELTS = {"blue": (20.0, 35.0), "red": (25.0, 40.0), "black": (20.0, 35.0)}
OLD_WARNS_ABOVE = {"blue": 25.0, "red": 20.0, "black": 25.0}  # its documented side-slope triggers


def _line(*, s: list[float], cross: list[float]) -> LineMeasure:
    """A straight line along x with the given cross-slopes; only its stations and cross-slopes enter earthwork."""
    ss = np.asarray(s, dtype=np.float64)
    n = len(ss)
    zeros = np.zeros(n)
    return LineMeasure(
        xy=np.column_stack([ss, zeros]),
        z=zeros,
        s=ss,
        grade=np.zeros(n - 1),
        steepness=np.asarray(cross, dtype=np.float64),
        cross=np.asarray(cross, dtype=np.float64),
        bend=zeros,
        fall_bearing=zeros,
        length=float(ss[-1]),
        drop=0.0,
        steep100=0.0,
        steep300=0.0,
    )


def _e(*, cross: float, band: WidthBand, c_ok: float) -> float:
    return excess_ratio(cross_slope=np.asarray([cross]), bend=np.zeros(1), band=band, c_ok=c_ok).item()


def test_the_excavation_beyond_the_cut_limit_matches_the_old_belt_formulas_by_hand() -> None:
    """H = c W / 200 at the width W, never below W_min; V = W (H - H_th)^2 / (4 H) against V_ok = H_th W_max / 4."""
    band = WidthBand(w_max=40.0, w_min=25.0)
    c_ok = 10.0  # H_th = 10 * 40 / 200 = 2 m, V_ok = 2 * 40 / 4 = 20 m^3/m
    assert cut_limit(band=band, c_ok=c_ok) == pytest.approx(2.0)
    assert _e(cross=0.0, band=band, c_ok=c_ok) == pytest.approx(0.0)  # level ground
    assert _e(cross=5.0, band=band, c_ok=c_ok) == pytest.approx(0.0)  # full width, H = 1 m
    assert _e(cross=16.0, band=band, c_ok=c_ok) == pytest.approx(0.0)  # W = 25 m = W_min, H = 2 m: exactly at the limit
    # c = 32: W = W_min = 25, H = 4, V = 25 * 2^2 / 16 = 6.25, e = 0.3125
    np.testing.assert_allclose(_e(cross=32.0, band=band, c_ok=c_ok), 6.25 / 20.0)
    # c = 80: H = 10, V = 25 * 8^2 / 40 = 40, e = 2; a cut beyond the limit is the same on either side
    np.testing.assert_allclose(_e(cross=80.0, band=band, c_ok=c_ok), 2.0)
    np.testing.assert_allclose(_e(cross=-80.0, band=band, c_ok=c_ok), 2.0)


def test_the_cut_limit_starts_where_the_old_app_warned() -> None:
    """At the old app's 2.5 m threshold and belts, earthwork begins exactly above its documented side-slope triggers."""
    for colour, (w_min, w_max) in OLD_BELTS.items():
        band = WidthBand(w_max=w_max, w_min=w_min)
        c_ok = OLD_THRESHOLD_M * 200.0 / w_max  # the median cross-slope whose cut limit is 2.5 m
        np.testing.assert_allclose(cut_limit(band=band, c_ok=c_ok), OLD_THRESHOLD_M)
        trigger = OLD_WARNS_ABOVE[colour]
        assert _e(cross=trigger, band=band, c_ok=c_ok) <= 1e-12, colour
        assert _e(cross=trigger * 1.01, band=band, c_ok=c_ok) > 0.0, colour


def test_a_generated_line_may_cross_unrealistic_earthwork_only_on_a_short_stretch(rules: Rules) -> None:
    """The gate: a stretch where the cut beyond the limit exceeds a whole normal grading may be 100 m long, not more."""
    k = RunClass.RED
    s = [0.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0]
    short = _line(s=s, cross=[0.0, 200.0, 200.0, 200.0, 0.0, 0.0, 0.0])
    long = _line(s=s, cross=[0.0, 200.0, 200.0, 200.0, 200.0, 0.0, 0.0])
    assert longest_unrealistic(m=short, run_class=k, rules=rules) == pytest.approx(100.0)
    assert longest_unrealistic(m=long, run_class=k, rules=rules) == pytest.approx(150.0)
    assert buildable(m=short, run_class=k, rules=rules)
    assert not buildable(m=long, run_class=k, rules=rules)
    two = _line(s=s, cross=[200.0, 200.0, 200.0, 0.0, 200.0, 200.0, 200.0])  # two 100 m stretches, neither long
    assert buildable(m=two, run_class=k, rules=rules)
    flat = _line(s=s, cross=[0.0] * len(s))
    assert equivalent_length(m=flat, run_class=k, rules=rules) == pytest.approx(0.0)
    # The warning names the deepest vertical side cut where the earthwork is unrealistic and the length that needs it.
    cut = side_cut(m=long, run_class=k, rules=rules)
    assert cut.length == pytest.approx(250.0)  # every segment that touches one of the four unrealistic points


def test_the_side_cut_is_the_edge_cut_at_the_built_width_of_the_worst_point(rules: Rules) -> None:
    """Owner rule: the heavy-earthwork warning reads as the old app's excavator warning, H = |c| B / 200.

    H is taken at the worst point, with W the one width the piste is shown and built at.
    """
    k = RunClass.BLUE
    band, c_ok = WIDTH_BAND[k], rules.runs[k].cross_ok
    s = [0.0, 40.0, 80.0, 120.0, 160.0, 200.0]
    cross = [10.0, 150.0, -230.0, 180.0, 20.0, 5.0]
    line = _line(s=s, cross=cross)
    worst = abs(cross[2])
    built = float(slope_width(cross_slope=np.asarray([worst]), band=band, c_ok=c_ok).item())
    assert built == band.w_min  # the steep sidehill narrows the piste to its class minimum, never below
    cut = side_cut(m=line, run_class=k, rules=rules)
    assert cut.height == pytest.approx(worst * built / 200.0)
    assert cut.height == pytest.approx(
        float(np.max(edge_cut(cross_slope=np.asarray(cross), bend=np.zeros(len(cross)), band=band, c_ok=c_ok)))
    )
    assert cut.length == pytest.approx(160.0)  # the four segments around the three unrealistic points


# The sketch of the fixture's Zollberg Abfahrt: an ordinary run, whose cuts beyond the limit stay realistic.
_ORDINARY_SKETCH = [
    [10.782684, 47.143869],
    [10.783792466288274, 47.14569425662846],
    [10.783903280170398, 47.147830496026124],
    [10.782530841312795, 47.14971045559461],
    [10.782521162075254, 47.15170328426179],
    [10.781106475894324, 47.15356810930892],
]
# A traverse across the fixture's steepest flank, about 150 % steep: no line near it avoids unrealistic earthwork.
_SIDEHILL_SKETCH = [
    [10.785729, 47.142438],
    [10.784191, 47.142132],
    [10.782652, 47.141825],
    [10.781114, 47.141519],
    [10.779576, 47.141212],
    [10.778037, 47.140906],
]


def test_a_sketch_across_a_sidehill_is_built_with_its_earthwork_and_an_ordinary_one_warns_not(rules_text: str) -> None:
    """Regression: the warning fired on most sketches; now only a slope that needs unrealistic earthwork carries it.

    User sketches are never refused for earthwork; the built slope says how deep a vertical side cut it needs and over
    how long, and a real slope never warns.
    """
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out = call_api(session=s, method="route_slope", args={"sketch": _SIDEHILL_SKETCH}, buf=None)
    assert "state" in out, out.value
    sid = out["slope_id"].text
    (sl,) = [x for x in out["state"]["slopes"] if x["id"].text == sid]
    info = s.der().slopes[sid]
    assert needs_unrealistic(m=info.m, run_class=info.run_class, rules=s.rules)
    cut = side_cut(m=info.m, run_class=info.run_class, rules=s.rules)
    assert sl["earthwork"].value == {"height": round(cut.height, 1), "length": round(cut.length)}
    assert all(x["earthwork"].is_null for x in out["state"]["slopes"] if not x["source_id"].is_null)
    ordinary = call_api(session=s, method="route_slope", args={"sketch": _ORDINARY_SKETCH}, buf=None)
    assert "state" in ordinary, ordinary.value
    oid = ordinary["slope_id"].text
    (osl,) = [x for x in ordinary["state"]["slopes"] if x["id"].text == oid]
    oinfo = s.der().slopes[oid]
    assert equivalent_length(m=oinfo.m, run_class=oinfo.run_class, rules=s.rules) > 0.0  # it cuts beyond the limit,
    assert osl["earthwork"].is_null  # but realistically


def test_see_serfaus_joins_with_no_long_unrealistic_earthwork_and_warns_wherever_it_needs_some(rules_text: str) -> None:
    """Regression: the join's run from the Furgler summit crossed 215 m of unrealistic earthwork and showed none.

    Every run of the join keeps its unrealistic earthwork within the short window, and once accepted each of its slopes
    carries the heavy earthwork warning exactly where it needs unrealistic earthwork somewhere.
    """
    case = CONNECT_CASES[2]
    s = connect_session(rules_text=rules_text, case=case)
    _, lasso = tops_and_lasso(s=s, case=case)
    out = call(s=s, method="connect", args={"lasso": lasso}, buf=None)
    assert "state" in out
    for p in s.proposals:
        for r in p.runs:
            assert buildable(m=r.run.m, run_class=r.run.routed_as, rules=s.rules)
    before = set(s.model.slopes)
    accepted = call(s=s, method="accept", args={"proposal_ids": [p.id for p in s.proposals]}, buf=None)
    assert "state" in accepted
    d = s.der()
    for sid in set(s.model.slopes) - before:
        info = d.slopes[sid]
        warns = info.earthwork is not None
        assert warns == needs_unrealistic(m=info.m, run_class=info.run_class, rules=s.rules), s.model.slopes[sid].name


def _traverses(*, s: Session) -> list[list[list[float]]]:
    """60 two-point sketches across the fixture's flanks: 400-800 m, 12-30 % mean fall, in a fixed random order."""
    b = s.win().bounds()
    rng = np.random.default_rng(3)
    out: list[list[list[float]]] = []
    while len(out) < SIDE_SKETCHES:
        p = np.asarray([rng.uniform(b.west + 0.01, b.east - 0.01), rng.uniform(b.south + 0.01, b.north - 0.01)])
        ang, length = rng.uniform(0.0, 2.0 * np.pi), rng.uniform(400.0, 800.0)
        q = frame_for(lonlat=p[None, :]).lonlat_of(xy=np.asarray([[length * np.cos(ang), length * np.sin(ang)]]))[0]
        z = elevation(window=s.win(), lon=np.asarray([p[0], q[0]]), lat=np.asarray([p[1], q[1]]))
        fall = 100.0 * abs(float(z[0] - z[1])) / length
        across = bool(np.all(np.isfinite(z))) and 12.0 < fall < 30.0
        if across:
            out.append([p.tolist(), q.tolist()])
        elif not across:
            continue
        else:
            assert_never(across)
    return out


def _side_gradients(*, rules_text: str) -> dict[int, tuple[str, float, float]]:
    """Per traverse that routes, its class, its earthwork-equivalent length and its mean absolute cross-slope."""
    s = loaded_session(rules_text=rules_text, areas=[load_area(name="hochzeiger")], win=load_window(name="hochzeiger"))
    out: dict[int, tuple[str, float, float]] = {}
    for k, sketch in enumerate(_traverses(s=s)):
        reply = call_api(session=s, method="route_slope", args={"sketch": sketch}, buf=None)
        if "state" in reply:
            info = s.der().slopes[reply["slope_id"].text]
            le = equivalent_length(m=info.m, run_class=info.run_class, rules=s.rules)
            out[k] = (info.run_class.value, le, float(np.mean(np.abs(info.m.cross))))
            call_api(session=s, method="undo", args={}, buf=None)
        elif "refused" in reply:
            continue
        else:
            msg = f"unreachable: route_slope answered {reply.value}"
            raise ValueError(msg)
    return out


def test_the_router_prefers_the_lower_side_gradient_its_learned_weights_give(rules_text: str) -> None:
    """Owner rule, regression: the side terms of the edge cost almost never moved a routed line.

    Routed with the learned cross-slope and earthwork weights, traverses across the fixture's flanks that keep the
    class they get with both terms switched off cross clearly less side gradient: less earthwork and a lower median
    cross-slope.
    """
    doc = json_obj(value=load_json(text=rules_text), where="rules")
    cal = json_obj(value=doc["calibration"], where="rules.calibration")
    for key in ("router_w_cross", "router_w_earth"):
        json_obj(value=cal[key], where=key)["value"] = 0.0
    on, off = _side_gradients(rules_text=rules_text), _side_gradients(rules_text=json.dumps(doc))
    same = [k for k in on if k in off and on[k][0] == off[k][0]]
    assert len(same) >= SIDE_SKETCHES * 3 // 4
    le_on, le_off = (sum(x[k][1] for k in same) for x in (on, off))
    assert le_on < SIDE_EARTH_SHARE * le_off
    assert float(np.median([on[k][2] for k in same])) < float(np.median([off[k][2] for k in same]))


def test_a_level_piste_along_a_crest_fills_both_edges_and_on_a_planar_sidehill_cuts_as_before(rules: Rules) -> None:
    """Regression: the edge depth read the centreline cross-slope alone, about 0 on a knife-edge crest.

    A run along such a ridge looked free although its belt hangs in the air on both sides. The terrain across the line
    is z + c x / 100 + k x^2 / 2: on a planar sidehill (k = 0) the edge lies c B / 200 off as before, on a crest (c = 0,
    k < 0) both edges lie |k| B^2 / 8 below the level belt.
    """
    band = WIDTH_BAND[RunClass.RED]
    c_ok = rules.runs[RunClass.RED].cross_ok
    planar = edge_cut(cross_slope=np.asarray([30.0]), bend=np.zeros(1), band=band, c_ok=c_ok).item()
    built = float(slope_width(cross_slope=np.asarray([30.0]), band=band, c_ok=c_ok).item())
    assert planar == pytest.approx(30.0 * built / 200.0)
    crest = edge_cut(cross_slope=np.zeros(1), bend=np.asarray([-0.02]), band=band, c_ok=c_ok).item()
    assert crest == pytest.approx(0.02 * band.w_max**2 / 8.0)
    assert crest > 0.0
    gully = edge_cut(cross_slope=np.zeros(1), bend=np.asarray([0.02]), band=band, c_ok=c_ok).item()
    assert gully == pytest.approx(crest)
