# Copyright (c) 2026 Michael Medek
"""Fit the routing step, the router weights and the grade-term constants on the learning set (laptop only).

Imported by learn.py --calibrate. The values listed as CHOICE in the free-parameter register are not fitted.

Every evaluated parameter vector is the complete one that would ship: the turn limit, the escalation and every other
learned or derived value are recomputed from each candidate before its runs are routed, and the shipped values carry
exactly the precision they were evaluated at.

- Routing grid: every candidate step is evaluated, and the largest one whose re-routed learning runs stay within one
  class boundary of a 5 m reference route is taken; the planning grid is twice the routing step.
- Router weights and grade-term constants: a coordinate search (factors 1/2 and 2, two passes, fixed seed) that
  minimises the median distance between re-routed and real learning runs (6-point sketches, inner 4 points jittered)
  without routing fewer of them within their cap. The over-cap grade term has one coefficient, per percentage point
  squared. The corridor stays its CHOICE design value: a fitted corridor is too narrow for the switchbacks a capped
  run needs, which was seen on the validation runs (the one design decision that used the validation set).
- The grid study and the search alternate until the routing step chosen under the fitted weights is the step they
  were fitted at.
- The search runs are drawn uniformly at random from every learning run of the protocol; the grid study uses the
  first of them, and the fitted vector is reported on further runs that no selection decision saw.
"""

import json
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, assert_never, cast

import numpy as np
from sets import area, report

from skicore.areas import AreaData
from skicore.classify import classify
from skicore.constants import (
    PROTOCOL_SEED,
    RESAMPLE_SKETCH_POINTS,
    ROUTER_SEARCH_RUNS,
    VALID_ROUTER_LEN_M,
    VALID_ROUTER_MIN_DROP_M,
    VALID_SKETCH_JITTER_M,
)
from skicore.geo import F64, LocalFrame, frame_for
from skicore.jsonvalue import Json, json_num
from skicore.kinds import RUN_CLASS_ORDER, RunClass
from skicore.polyline import mean_deviation, resample_n
from skicore.router import build_corridor, route_class
from skicore.rules import Rules, load_rules
from skicore.terrain import Bounds, DemWindow
from skicore.terrain_file import cache_path, read_window

if TYPE_CHECKING:
    from learn import LearnRun

SEARCHED = (
    "router_w_cross",
    "router_w_sketch",
    "router_w_back",
    "router_w_turn",
    "grade_below_w",
    "grade_above_w",
    "grade_over_w",
    "grade_uphill_base",
    "grade_uphill_slope",
)
GRID_STEPS = (5.0, 7.5, 10.0, 12.5, 15.0, 20.0)  # the resolution study's candidates; 5 m is the reference
GRID_RUNS = 40
WORKERS = 8
SEARCH_PASSES = 2
SEARCH_FACTORS = (0.5, 2.0)
DECIMALS = 4
WINDOW_PAD_DEG = 0.01  # terrain around an area for the gradient stencil of its outermost vertices

Entry = dict[str, Json]  # one calibration value with its objective and provenance
Calibration = dict[str, Entry]
Sample = tuple[str, RunClass, F64, F64]  # (area id, class, jittered sketch, real run)

_WINDOWS: dict[str, tuple[DemWindow, LocalFrame]] = {}  # per worker process


class Complete(Protocol):
    """Completes a calibration with every value learned or derived from its other values."""

    def __call__(self, *, base: Calibration) -> Calibration:
        """The complete calibration.

        Args:
            base: Every calibration entry; the learned and derived ones are replaced.
        """


@dataclass(frozen=True)
class Score:
    """How one parameter vector routes a sample."""

    routed: int
    median: float


def r(*, x: float) -> float:
    """Round a learned value to the published precision.

    Returns:
        The value rounded to DECIMALS.
    """
    return round(float(x), DECIMALS)


def entry(*, value: float, objective: str) -> Entry:
    """One calibration entry fitted on the learning set.

    Returns:
        The rounded value with its objective and provenance.
    """
    return {"value": r(x=value), "objective": objective, "fitted_on": "learning set"}


def load_window(*, a: AreaData) -> DemWindow:
    """One area's terrain, padded for the gradient stencil.

    Returns:
        The DEM window around the area's bounding box.
    """
    w, s, e, n = a.bbox
    p = WINDOW_PAD_DEG
    return read_window(path=cache_path(), bounds=Bounds(west=w - p, south=s - p, east=e + p, north=n + p))


def area_frame(*, a: AreaData) -> LocalFrame:
    """The frame an area's sample lines live in.

    Returns:
        The local frame centred on the area's bounding box.
    """
    return frame_for(lonlat=np.asarray(((a.bbox[0], a.bbox[1]), (a.bbox[2], a.bbox[3])), dtype=np.float64))


def jittered_sketch(*, xy: F64, rng: np.random.Generator) -> F64:
    """6 points of the real run with the inner 4 jittered by up to the protocol distance.

    Returns:
        The jittered sketch.
    """
    sk = resample_n(xy=xy, n=RESAMPLE_SKETCH_POINTS)
    sk[1:-1] += rng.uniform(-VALID_SKETCH_JITTER_M, VALID_SKETCH_JITTER_M, size=(RESAMPLE_SKETCH_POINTS - 2, 2))
    return sk


def _window(*, area_id: str) -> tuple[DemWindow, LocalFrame]:
    """One learning area's terrain and frame, loaded once per worker process.

    Returns:
        The window and the frame.
    """
    if area_id not in _WINDOWS:
        a = area(area_id=area_id)
        _WINDOWS[area_id] = (load_window(a=a), area_frame(a=a))
    return _WINDOWS[area_id]


def _route_one(task: tuple[str, str, RunClass, F64, F64]) -> tuple[bool, float, float]:
    """Route one sketch at its label's class.

    Returns:
        (routed within the cap, mean deviation to the real run, steep300).
    """
    rules_text, area_id, label, sketch, real = task
    rules = load_rules(text=rules_text)
    window, frame = _window(area_id=area_id)
    cor = build_corridor(window=window, frame=frame, sketch_xy=sketch, rules=rules)
    if cor is None:
        return False, float("inf"), float("nan")
    res = route_class(window=window, cor=cor, run_class=label, rules=rules)
    if res.run is None:
        return False, float("inf"), float("nan")
    return True, mean_deviation(line_xy=res.run.xy, ref_xy=real), res.run.m.steep300


def evaluate(*, pool: ProcessPoolExecutor, rules_text: str, sample: Sequence[Sample]) -> tuple[Score, list[float]]:
    """Route the sample under one parameter set.

    Returns:
        (routed count and median distance of the routed runs, steep300 per run).
    """
    tasks = [(rules_text, aid, cls, sk, real) for aid, cls, sk, real in sample]
    out = list(pool.map(_route_one, tasks, chunksize=4))
    routed = [d for ok, d, _ in out if ok]
    if routed:
        median = float(np.median(np.asarray(routed, dtype=np.float64)))
    elif not routed:
        median = float("inf")
    else:
        msg = "unreachable: some runs are routed or none"
        raise ValueError(msg)
    return Score(routed=len(routed), median=median), [s for _, _, s in out]


def _with(*, cal: Calibration, values: dict[str, float]) -> Calibration:
    """The calibration with some values replaced, their objectives kept.

    Returns:
        A new calibration.
    """
    out = {k: dict(v) for k, v in cal.items()}
    for k, v in values.items():
        out[k]["value"] = v
    return out


def _text(*, rules_dict: dict[str, Json], cal: Calibration) -> str:
    return json.dumps({**rules_dict, "calibration": cal})


def router_samples(*, runs: "list[LearnRun]", rng: np.random.Generator) -> tuple[list[Sample], list[Sample]]:
    """The protocol's learning runs (400-2500 m, >= 60 m drop, not expert) drawn uniformly at random, with sketches.

    Returns:
        The search runs and as many further runs for the report, as (area id, class, sketch, real run).

    Raises:
        ValueError: The learning set holds too few protocol runs.
    """
    pool = [
        x
        for x in runs
        if (
            VALID_ROUTER_LEN_M[0] <= x.m.length <= VALID_ROUTER_LEN_M[1]
            and x.m.drop >= VALID_ROUTER_MIN_DROP_M
            and x.label != RunClass.EXPERT
        )
    ]
    need = 2 * ROUTER_SEARCH_RUNS
    if len(pool) < need:
        msg = f"the learning set holds {len(pool)} protocol runs, the calibration needs {need}"
        raise ValueError(msg)
    order = cast("list[int]", rng.permutation(len(pool))[:need].tolist())
    picked = [(pool[i].area_id, pool[i].label, jittered_sketch(xy=pool[i].m.xy, rng=rng), pool[i].m.xy) for i in order]
    return picked[:ROUTER_SEARCH_RUNS], picked[ROUTER_SEARCH_RUNS:]


def _within_one_class(*, ref: list[float], s300: list[float], rules: Rules) -> bool:
    """Whether every run the reference step routes keeps its class within one boundary at the coarser step.

    Returns:
        True when no run is lost and none moves by more than one class.
    """
    ok = True
    for a, b in zip(ref, s300, strict=True):
        if math.isnan(a):
            continue  # not routed at the reference step either
        if math.isnan(b):
            ok = False  # the coarser step loses a run the reference routes
            continue
        ka = RUN_CLASS_ORDER.index(classify(steep300=a, rules=rules))
        kb = RUN_CLASS_ORDER.index(classify(steep300=b, rules=rules))
        ok &= abs(ka - kb) <= 1
    return ok


def _at_step(*, cal: Calibration, step: float, complete: Complete) -> Calibration:
    """The complete calibration at one routing step, the planning grid twice it.

    Returns:
        The calibration with the grid entries and everything derived from them.
    """
    grid = {
        "grid_route_m": entry(
            value=step,
            objective="largest routing step keeping re-routed learning runs within one class of the 5 m route",
        ),
        "grid_plan_m": entry(value=2 * step, objective="twice the routing step"),
    }
    return complete(base={**cal, **grid})


@dataclass(frozen=True)
class _Fit:
    """The process pool, the rules tables and the completion every candidate goes through."""

    pool: ProcessPoolExecutor
    rules_dict: dict[str, Json]
    complete: Complete


def grid_study(*, fit: _Fit, cal: Calibration, sample: list[Sample]) -> float:
    """The largest routing step whose runs stay within one class boundary of the 5 m reference routes.

    Returns:
        The routing step, m.
    """
    rules = load_rules(text=_text(rules_dict=fit.rules_dict, cal=cal))

    def s300(*, step: float) -> list[float]:
        text = _text(rules_dict=fit.rules_dict, cal=_at_step(cal=cal, step=step, complete=fit.complete))
        return evaluate(pool=fit.pool, rules_text=text, sample=sample)[1]

    ref = s300(step=GRID_STEPS[0])
    acceptable = [GRID_STEPS[0]]
    for step in GRID_STEPS[1:]:  # feasibility need not be monotonic in the step, so every candidate is evaluated
        ok = _within_one_class(ref=ref, s300=s300(step=step), rules=rules)
        if ok:
            report(line=f"  grid study: {step} m keeps every class within one boundary")
            acceptable.append(step)
        elif not ok:
            report(line=f"  grid study: {step} m does not keep every class within one boundary")
        else:
            assert_never(ok)
    return max(acceptable)


def coordinate_search(*, fit: _Fit, cal: Calibration, sample: list[Sample]) -> tuple[Calibration, Score]:
    """Coordinate search over the router weights and grade-term constants, each trial completed before routing.

    Returns:
        The complete calibration with the fitted values, and its score on the sample.
    """

    def score(*, values: dict[str, float]) -> Score:
        text = _text(rules_dict=fit.rules_dict, cal=fit.complete(base=_with(cal=cal, values=values)))
        return evaluate(pool=fit.pool, rules_text=text, sample=sample)[0]

    values = {k: r(x=json_num(value=cal[k]["value"], where=f"calibration {k}")) for k in SEARCHED}
    best = score(values=values)
    report(line=f"  router search start: median {best.median:.1f} m, routed {best.routed}/{len(sample)}")
    for _ in range(SEARCH_PASSES):
        for k in SEARCHED:
            for f in SEARCH_FACTORS:
                trial = {**values, k: r(x=values[k] * f)}  # the precision that ships is the one evaluated
                s = score(values=trial)
                if s.routed >= best.routed and s.median < best.median:
                    values, best = trial, s
                    report(line=f"  router search: {k} -> {trial[k]:.4g}, median {s.median:.1f} m, routed {s.routed}")
    objective = "coordinate search: median distance of re-routed to real learning runs, routed count kept"
    fitted = {k: entry(value=v, objective=objective) for k, v in values.items()}
    return fit.complete(base={**cal, **fitted}), best


def fit_all(
    *, runs: "list[LearnRun]", rules_dict: dict[str, Json], base: Calibration, complete: Complete
) -> Calibration:
    """Fit every former CHOICE value on the learning set, to a fixed point of the routing step and the weights.

    Returns:
        The complete fitted calibration.

    Raises:
        ValueError: The routing step cycles without a fixed point, or the shipped vector does not reproduce its score.
    """
    rng = np.random.default_rng(PROTOCOL_SEED)
    search, held_out = router_samples(runs=runs, rng=rng)
    grid_sample = search[:GRID_RUNS]  # a uniform random subset: the search runs are in random order
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        fit = _Fit(pool=pool, rules_dict=rules_dict, complete=complete)
        steps = [grid_study(fit=fit, cal=base, sample=grid_sample)]
        cal, best = coordinate_search(fit=fit, cal=_at_step(cal=base, step=steps[-1], complete=complete), sample=search)
        while (step := grid_study(fit=fit, cal=cal, sample=grid_sample)) != steps[-1]:
            if step in steps:
                msg = f"the routing step cycles through {[*steps, step]} m without a fixed point"
                raise ValueError(msg)
            steps.append(step)
            report(line=f"  the fitted weights choose a {step} m step: refitting the weights at it")
            cal, best = coordinate_search(fit=fit, cal=_at_step(cal=cal, step=step, complete=complete), sample=search)
        text = _text(rules_dict=rules_dict, cal=cal)
        if evaluate(pool=pool, rules_text=text, sample=search)[0] != best:
            msg = "the shipped calibration does not reproduce the score it was selected by"
            raise ValueError(msg)
        held = evaluate(pool=pool, rules_text=text, sample=held_out)[0]
    report(
        line=f"calibration at {steps[-1]} m on {len(held_out)} unseen learning runs: "
        f"median {held.median:.1f} m, routed {held.routed}/{len(held_out)}"
    )
    return cal


__all__ = ["fit_all"]
