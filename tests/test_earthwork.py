# Copyright (c) 2026 Michael Medek
"""Earthwork: the original app's belt model, ranked in routing, warned on sketches and gated on generated runs."""

from collections.abc import Callable
from typing import assert_never

import numpy as np
import pytest
from backtest import CONNECT_CASES, call, connect_session, tops_and_lasso
from conftest import call as call_api
from conftest import load_area, load_window, loaded_session
from numpy.typing import NDArray

from skicore.api import Session
from skicore.constants import BANK_SLOPE, DEM_CELL_ARCSEC, DEM_TIE_X_ARCSEC, DEM_TIE_Y_ARCSEC, WIDTH_BAND, WidthBand
from skicore.earthwork import (
    buildable,
    edge_cut,
    equivalent_length,
    excess_ratio,
    graded_rows,
    longest_unrealistic,
    needs_unrealistic,
    side_cut,
)
from skicore.geo import F64, LocalFrame, frame_for
from skicore.kinds import RunClass
from skicore.polyline import LineMeasure
from skicore.rules import Calibration, Rules
from skicore.terrain import ARCSEC_PER_DEG, DemRect, DemWindow, elevation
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


def _no_weight(_: Calibration) -> float:
    """A cost term switched off."""
    return 0.0


def test_the_router_prefers_the_lower_side_gradient_its_theory_weights_give(
    rules_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Owner rule, regression: the side terms of the edge cost almost never moved a routed line.

    Routed with the unit cross-slope and earthwork weights of theory, traverses across the fixture's flanks that keep
    the class they get with both terms switched off cross clearly less side gradient: less earthwork and a lower median
    cross-slope.
    """
    on = _side_gradients(rules_text=rules_text)
    for key in ("router_w_cross", "router_w_earth"):
        monkeypatch.setattr(Calibration, key, property(_no_weight))
    off = _side_gradients(rules_text=rules_text)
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


# A synthetic sidehill of DEM cells round its centre cell, and a level belt due south along its contour through it,
# a vertex at the centre of each cell row up to its rows either side of the centre.
HILL_ROW0, HILL_COL0, HILL_HALF_CELLS = 5000, 10000, 20
HILL_BASE_M, BELT_HALF_M, BELT_ROWS = 2000.0, 15.0, 4
# The cell row of each vertex of the belt, counted south from the centre's.
BELT_K = np.arange(-BELT_ROWS, BELT_ROWS + 1)


def _hill_cell(*, i: int, j: int) -> F64:
    """The (lon, lat) of a cell centre of the sidehill window."""
    lon = (DEM_TIE_X_ARCSEC + DEM_CELL_ARCSEC * (HILL_COL0 + j + 0.5)) / ARCSEC_PER_DEG
    lat = (DEM_TIE_Y_ARCSEC - DEM_CELL_ARCSEC * (HILL_ROW0 + i + 0.5)) / ARCSEC_PER_DEG
    return np.asarray((lon, lat), dtype=np.float64)


def _contour_belt(*, east: Callable[[F64, NDArray[np.int_]], F64], rules: Rules) -> tuple[F64, DemWindow, LocalFrame]:
    """The graded rows of a level belt due south along the contour of a sidehill level from north to south.

    Args:
        east: The terrain's height over the centre at x metres east of it in the cell row k rows south of the centre's,
            m; each vertex's banks run out along its cell row's centre, so they see that row alone.
        rules: The planner rules, for the bank's sample step.

    Returns:
        The rows, the terrain and the frame round the centre.
    """
    centre = _hill_cell(i=HILL_HALF_CELLS, j=HILL_HALF_CELLS)
    frame = LocalFrame(lon0=centre.item(0), lat0=centre.item(1))
    side = 2 * HILL_HALF_CELLS + 1
    x = frame.xy_of(lonlat=np.asarray([_hill_cell(i=HILL_HALF_CELLS, j=j) for j in range(side)]))[:, 0]
    k = np.arange(side) - HILL_HALF_CELLS
    values = np.broadcast_to(HILL_BASE_M + east(x[None, :], k[:, None]), (side, side))
    window = DemWindow(rects=(DemRect(values=values.astype(np.float32), row0=HILL_ROW0, col0=HILL_COL0),))
    lonlat = np.asarray([_hill_cell(i=HILL_HALF_CELLS + int(b), j=HILL_HALF_CELLS) for b in BELT_K])
    rows = graded_rows(
        line=np.column_stack((lonlat, np.full(BELT_K.size, HILL_BASE_M))),
        half=np.full(BELT_K.size, BELT_HALF_M),
        fills=True,
        end_banks=(True, True),
        on=(window, rules.calibration.learn_gradient_m),
    )
    return rows, window, frame


def _banks(*, rows: F64, window: DemWindow, frame: LocalFrame) -> dict[str, tuple[F64, F64, F64]]:
    """Per side, looking south (east on the left), each vertex's bank run-out, its toe's rise and the terrain there."""
    body = rows[1:-1]
    out = {}
    for name, edge, toe in (("east", 1, 0), ("west", 2, 3)):
        run = np.hypot(*(frame.xy_of(lonlat=body[:, toe]) - frame.xy_of(lonlat=body[:, edge])).T)
        ground = elevation(window=window, lon=body[:, toe, 0], lat=body[:, toe, 1])
        out[name] = (run, body[:, toe, 2] - body[:, edge, 2], ground - body[:, toe, 2])
    return out


def _vertical(*, bank: tuple[F64, F64, F64], face: float) -> None:
    """The bank stands vertical at its belt's edge: no toe beyond the edge, and its face runs to the terrain there."""
    run, rise, off = bank
    assert np.all(run < 1e-6)
    assert np.allclose(rise, face, atol=0.01)
    assert np.allclose(off, 0.0, atol=0.01)


def _sloped(*, bank: tuple[F64, F64, F64], sign: float) -> None:
    """The bank runs out at the norm slope, a cut rising and a fill falling, to its toe on the terrain."""
    run, rise, off = bank
    assert np.all(run > 1.0)
    assert np.allclose(rise, sign * BANK_SLOPE * run, atol=0.01)
    assert np.allclose(off, 0.0, atol=0.05)


def test_a_bank_stands_vertical_at_its_belts_edge_where_the_terrain_beyond_is_steeper_than_the_norm_slope(
    rules: Rules,
) -> None:
    """Owner rule: a bank whose terrain beyond its belt's edge is steeper than the norm slope stands vertical.

    It would never meet the terrain, or meet it only by running on into or off rock, so it is a rock cut or a retaining
    wall at the edge, and a bank that meets the terrain on gentler ground all along is unchanged. Regression (owner, the
    Ischgl and Scuol join in the ski view): such a cut bank ran on hundreds of metres into the rock as a canyon beside
    its slope, and such a fill bank off a cliff as a ledge in the air.
    """
    steep = 1.0  # a sidehill of 45 degrees, steeper than the norm bank slope
    rows, window, frame = _contour_belt(east=lambda x, _k: steep * x, rules=rules)
    banks = _banks(rows=rows, window=window, frame=frame)
    _vertical(bank=banks["east"], face=steep * BELT_HALF_M)
    _vertical(bank=banks["west"], face=-steep * BELT_HALF_M)
    gentle = 0.3  # gentler than the norm bank slope: both banks meet the terrain as before
    rows, window, frame = _contour_belt(east=lambda x, _k: gentle * x, rules=rules)
    banks = _banks(rows=rows, window=window, frame=frame)
    for name, sign in (("east", 1.0), ("west", -1.0)):
        _sloped(bank=banks[name], sign=sign)
        reach = gentle * BELT_HALF_M / (BANK_SLOPE - gentle)
        assert np.allclose(banks[name][0], reach, atol=0.01)
    # A ledge just gentler than the norm slope under a cliff: the cut bank would meet the ledge only beyond the cliff's
    # foot, so it would run on up the cliff, and it stands vertical; the fill bank down the even ledge meets it.
    ledge, cliff, foot = 0.6, 1.5, 60.0
    rows, window, frame = _contour_belt(
        east=lambda x, _k: np.where(x < foot, ledge * x, ledge * foot + cliff * (x - foot)), rules=rules
    )
    banks = _banks(rows=rows, window=window, frame=frame)
    _vertical(bank=banks["east"], face=ledge * BELT_HALF_M)
    _sloped(bank=banks["west"], sign=-1.0)


def _at(*, bank: tuple[F64, F64, F64], rows: NDArray[np.bool_]) -> tuple[F64, F64, F64]:
    """A side's banks at some of its vertices."""
    run, rise, off = bank
    return run[rows], rise[rows], off[rows]


def test_a_bank_stands_vertical_or_runs_out_along_its_whole_length_so_its_outer_edge_never_zigzags(
    rules: Rules,
) -> None:
    """Regression (Sölden's tunnel portals and the Ischgl and Scuol join in the ski view): a sawtooth beside a belt.

    Decided at each vertex alone, a bank on terrain alternating about the norm slope along its belt stood vertical at
    one vertex and ran out at the norm slope at the next, and each pair drew a triangle from the wall's top down to the
    belt's edge and out to the far toe, a sawtooth along the piste. The criterion, geometric: along one bank, a cut or a
    fill unbroken along an edge of its belt, the toes lie all on the belt's edge, a wall whose top runs on the terrain
    there, or all out on the terrain at the norm slope, so its outer edge never steps between the belt's edge and the
    terrain from one vertex to the next; banks of the two senses along one edge are each decided on their own.
    """
    steep, gentle = 1.0, 0.3  # steeper and gentler than the norm bank slope, row by row along the belt
    rows, window, frame = _contour_belt(east=lambda x, k: np.where(k % 2 == 0, steep, gentle) * x, rules=rules)
    banks = _banks(rows=rows, window=window, frame=frame)
    face = np.where(BELT_K % 2 == 0, steep, gentle) * BELT_HALF_M
    for name, sign in (("east", 1.0), ("west", -1.0)):
        run, rise, off = banks[name]
        assert np.all(run < 1e-6), name
        assert np.allclose(rise, sign * face, atol=0.01), name
        assert np.allclose(off, 0.0, atol=0.01), name
    # Steeper in the north and falling gently to the east in the south: on each edge a cut and a fill meet where the
    # edge crosses the terrain, the steep one a wall, the gentle one a bank at the norm slope, each along its length.
    rows, window, frame = _contour_belt(east=lambda x, k: np.where(k < 0, steep, -gentle) * x, rules=rules)
    banks = _banks(rows=rows, window=window, frame=frame)
    north = BELT_K < 0
    _vertical(bank=_at(bank=banks["east"], rows=north), face=steep * BELT_HALF_M)
    _sloped(bank=_at(bank=banks["east"], rows=~north), sign=-1.0)
    _vertical(bank=_at(bank=banks["west"], rows=north), face=-steep * BELT_HALF_M)
    _sloped(bank=_at(bank=banks["west"], rows=~north), sign=1.0)
