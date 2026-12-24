# Copyright (c) 2026 Michael Medek
"""Fit the routing step, router weights and grade-term constants on the learning set (laptop, run by learn.py).

Each candidate is the complete vector that would ship, every other learned or derived value recomputed from it at the
precision evaluated; the grid study and the search alternate to a fixed point, reported on runs no selection saw.
"""

import json
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, assert_never, cast

import numpy as np
from sets import area, area_frame, area_window, report

from skicore.classify import classify
from skicore.constants import (
    PROTOCOL_SEED,
    RESAMPLE_SKETCH_POINTS,
    ROUTER_SEARCH_RUNS,
    VALID_ROUTER_LEN_M,
    VALID_ROUTER_MIN_DROP_M,
    VALID_SKETCH_JITTER_M,
)
from skicore.earthwork import equivalent_length
from skicore.geo import F64, LocalFrame
from skicore.jsonvalue import Json, json_num
from skicore.kinds import RUN_CLASS_ORDER, RunClass
from skicore.polyline import LineMeasure, mean_deviation, resample_n
from skicore.router import Corridor, RoutedRun, build_corridor, finish_line, route_class
from skicore.rules import Rules, load_rules
from skicore.terrain import CELL_NS_M, DemWindow, coverage

if TYPE_CHECKING:
    from learn import LearnRun
elif not TYPE_CHECKING:
    pass  # the names serve only as annotations, so nothing is imported at run time
else:
    assert_never(TYPE_CHECKING)

SEARCHED = (
    "router_w_cross",
    "router_w_earth",
    "router_w_sketch",
    "router_w_back",
    "router_w_turn",
    "grade_below_w",
    "grade_flat_w",
    "grade_above_w",
    "grade_over_w",
    "grade_uphill_base",
    "grade_uphill_slope",
)
# CHOICE protocol, terrain resolution: the routing step lies between half the finer DEM post spacing (the east-west
# one, at the coverage's northern edge) and half the coarser (north-south) spacing, two samples per post spacing.
STEP_FLOOR_M = CELL_NS_M * math.cos(math.radians(coverage().north)) / 2.0
STEP_CEILING_M = CELL_NS_M / 2.0
GRID_RUNS = 40
WORKERS = 8
SEARCH_PASSES = 2
SEARCH_FACTORS = (0.5, 2.0)
DECIMALS = 4

Entry = dict[str, Json]  # one calibration value with its objective and provenance
Calibration = dict[str, Entry]
Sample = tuple[str, RunClass, F64, F64]  # (area id, class, jittered sketch, real run)


class Complete(Protocol):
    """Completes a calibration with every value learned or derived from its other values."""

    def __call__(self, *, base: Calibration) -> Calibration:
        """The complete calibration.

        Args:
            base: Every calibration entry; the learned and derived ones are replaced.
        """


@dataclass(frozen=True)
class Score:
    """How one parameter vector routes a sample: how many runs, how close, and how alike their side gradient."""

    routed: int
    median: float  # median distance of the re-routed to the real runs, m
    cross: float  # mean gap of their mean absolute cross-slope, %
    earth: float  # mean gap of their earthwork-equivalent length, m


@dataclass(frozen=True)
class Routed:
    """One routed sample: within the cap or not, its distance, steep300 and its side-gradient gaps to the real run."""

    ok: bool
    distance: float
    steep300: float
    cross: float
    earth: float


MISS = Routed(ok=False, distance=float("inf"), steep300=float("nan"), cross=float("nan"), earth=float("nan"))


def r(*, x: float) -> float:
    """Round a learned value to the published precision."""
    return round(float(x), DECIMALS)


def entry(*, value: float, objective: str) -> Entry:
    """One calibration entry fitted on the learning set.

    Returns:
        The rounded value with its objective and provenance.
    """
    return {"value": r(x=value), "objective": objective, "fitted_on": "learning set"}


def derived(*, value: float, objective: str) -> Entry:
    """One calibration entry derived from theory alone, so no data enter it.

    Returns:
        The rounded value with its derivation and provenance.
    """
    return {"value": r(x=value), "objective": objective, "fitted_on": "derived from theory"}


def jittered_sketch(*, xy: F64, rng: np.random.Generator) -> F64:
    """6 points of the real run with the inner 4 jittered by up to the protocol distance."""
    sk = resample_n(xy=xy, n=RESAMPLE_SKETCH_POINTS)
    sk[1:-1] += rng.uniform(-VALID_SKETCH_JITTER_M, VALID_SKETCH_JITTER_M, size=(RESAMPLE_SKETCH_POINTS - 2, 2))
    return sk


def _window(*, area_id: str) -> tuple[DemWindow, LocalFrame]:
    """One learning area's terrain, read once per worker process, and its frame."""
    a = area(area_id=area_id)
    return area_window(boxes=(a.bbox,)), area_frame(a=a)


def _route_one(task: tuple[str, str, RunClass, F64, F64]) -> Routed:
    """Route one sketch at its label's class and compare it with the real run, finished the same way."""
    rules_text, area_id, label, sketch, real = task
    rules = load_rules(text=rules_text)
    window, frame = _window(area_id=area_id)
    cor = build_corridor(window=window, frame=frame, sketch_xy=sketch, rules=rules)
    if cor is None:
        return MISS
    elif isinstance(cor, Corridor):
        run = route_class(window=window, cor=cor, run_class=label, rules=rules, glide=False).run
        return _scored(run=run, real=finish_line(window=window, frame=frame, path_xy=real, rules=rules), rules=rules)
    else:
        assert_never(cor)


def _scored(*, run: RoutedRun | None, real: LineMeasure | None, rules: Rules) -> Routed:
    """One routed class against the real run, a miss when none routed; a real run always lies on known terrain."""
    if real is None:
        msg = "a real learning run lies on terrain without data"
        raise ValueError(msg)
    elif run is None:
        return MISS
    elif isinstance(run, RoutedRun):
        k = run.routed_as
        return Routed(
            ok=True,
            distance=mean_deviation(line_xy=run.xy, ref_xy=real.xy),
            steep300=run.m.steep300,
            cross=abs(float(np.mean(np.abs(run.m.cross))) - float(np.mean(np.abs(real.cross)))),
            earth=abs(
                equivalent_length(m=run.m, run_class=k, rules=rules)
                - equivalent_length(m=real, run_class=k, rules=rules)
            ),
        )
    else:
        assert_never(run)


def evaluate(*, pool: ProcessPoolExecutor, rules_text: str, sample: Sequence[Sample]) -> tuple[Score, list[float]]:
    """Route the sample under one parameter set.

    Returns:
        (routed count and median distance of the routed runs, steep300 per run).
    """
    tasks = [(rules_text, aid, cls, sk, real) for aid, cls, sk, real in sample]
    out = list(pool.map(_route_one, tasks, chunksize=4))
    routed = [x for x in out if x.ok]
    if routed:
        score = Score(
            routed=len(routed),
            median=float(np.median([x.distance for x in routed])),
            cross=float(np.mean([x.cross for x in routed])),
            earth=float(np.mean([x.earth for x in routed])),
        )
    elif not routed:
        score = Score(routed=0, median=float("inf"), cross=float("inf"), earth=float("inf"))
    else:
        msg = "unreachable: some runs are routed or none"
        raise ValueError(msg)
    return score, [x.steep300 for x in out]


def _with(*, cal: Calibration, values: dict[str, float]) -> Calibration:
    """The calibration with some values replaced, their objectives kept."""
    out = {k: dict(v) for k, v in cal.items()}
    for k, v in values.items():
        out[k]["value"] = v
    return out


def _text(*, rules_dict: dict[str, Json], cal: Calibration) -> str:
    return json.dumps({**rules_dict, "calibration": cal})


def router_samples(*, runs: "list[LearnRun]", rng: np.random.Generator) -> tuple[list[Sample], list[Sample]]:
    """The protocol's learning runs (400-2500 m, >= 60 m drop) drawn uniformly at random, with sketches.

    Returns:
        The search runs and as many further runs for the report, as (area id, class, sketch, real run).

    Raises:
        ValueError: The learning set holds too few protocol runs.
    """
    pool = [
        x
        for x in runs
        if (VALID_ROUTER_LEN_M[0] <= x.m.length <= VALID_ROUTER_LEN_M[1] and x.m.drop >= VALID_ROUTER_MIN_DROP_M)
    ]
    need = 2 * ROUTER_SEARCH_RUNS
    if len(pool) < need:
        msg = f"the learning set holds {len(pool)} protocol runs, the calibration needs {need}"
        raise ValueError(msg)
    elif len(pool) >= need:
        order = cast("list[int]", rng.permutation(len(pool))[:need].tolist())
        picked = [
            (pool[i].area_id, pool[i].label, jittered_sketch(xy=pool[i].m.xy, rng=rng), pool[i].m.xy) for i in order
        ]
        return picked[:ROUTER_SEARCH_RUNS], picked[ROUTER_SEARCH_RUNS:]
    else:
        msg = "unreachable: the learning set holds the runs the calibration needs or not"
        raise ValueError(msg)


def _within_one_class(*, ref: list[float], s300: list[float], rules: Rules) -> bool:
    """Whether every run the reference step routes keeps its class within one boundary at the coarser step.

    Returns:
        True when no run is lost and none moves by more than one class.
    """
    ok = True
    for a, b in zip(ref, s300, strict=True):
        if not math.isnan(a) and not math.isnan(b):
            ka = RUN_CLASS_ORDER.index(classify(steep300=a, rules=rules))
            kb = RUN_CLASS_ORDER.index(classify(steep300=b, rules=rules))
            ok &= abs(ka - kb) <= 1
        elif not math.isnan(a) and math.isnan(b):
            ok = False  # the coarser step loses a run the reference routes
        elif math.isnan(a):
            continue  # not routed at the reference step either
        else:
            msg = "unreachable: a run is routed at each step or not"
            raise ValueError(msg)
    return ok


def _at_step(*, cal: Calibration, step: float, complete: Complete) -> Calibration:
    """The complete calibration at one routing step; the planning grid, twice it, is derived from it.

    Returns:
        The calibration with the grid entries and everything derived from them.
    """
    grid = {
        "grid_route_m": entry(
            value=step,
            objective="step ceiling if re-routed learning runs keep their step-floor class within one, else the floor",
        ),
    }
    return complete(base={**cal, **grid})


@dataclass(frozen=True)
class Fit:
    """The process pool, the rules tables and the completion every candidate goes through."""

    pool: ProcessPoolExecutor
    rules_dict: dict[str, Json]
    complete: Complete


def grid_study(*, fit: Fit, cal: Calibration, sample: list[Sample]) -> float:
    """The step ceiling when its runs stay within one class boundary of the routes at the step floor, else the floor.

    Two samples per DEM post spacing: the floor is half the finer one (at the coverage's northern edge), the ceiling
    half the coarser; no step resolves the bilinear slope breaks, so accuracy decides. The planning grid is twice it.

    Returns:
        The routing step, m.
    """
    rules = load_rules(text=_text(rules_dict=fit.rules_dict, cal=cal))

    def s300(*, step: float) -> list[float]:
        text = _text(rules_dict=fit.rules_dict, cal=_at_step(cal=cal, step=step, complete=fit.complete))
        return evaluate(pool=fit.pool, rules_text=text, sample=sample)[1]

    floor, ceiling = r(x=STEP_FLOOR_M), r(x=STEP_CEILING_M)  # the precision that ships is the one evaluated
    ok = _within_one_class(ref=s300(step=floor), s300=s300(step=ceiling), rules=rules)
    if ok:
        report(line=f"  grid study: the {ceiling} m ceiling keeps every class within one boundary")
        return ceiling
    elif not ok:
        report(line=f"  grid study: the {ceiling} m ceiling does not keep every class within one boundary")
        return floor
    else:
        assert_never(ok)


def _relative(*, s: Score, start: Score) -> float:
    """The search objective: distance, side-gradient gap and earthwork gap, each relative to its value at the start.

    Raises:
        ValueError: A start value is zero, so the sample cannot scale that term.
    """
    scales = (start.median, start.cross, start.earth)
    if min(scales) <= 0:
        msg = f"the calibration sample gives a zero scale among {scales}"
        raise ValueError(msg)
    elif min(scales) > 0:
        return s.median / start.median + s.cross / start.cross + s.earth / start.earth
    else:
        msg = f"unreachable: the scales {scales} are positive or not"
        raise ValueError(msg)


def coordinate_search(*, fit: Fit, cal: Calibration, sample: list[Sample]) -> tuple[Calibration, Score]:
    """Coordinate search over the router weights and grade-term constants, each trial completed before routing.

    Factors 1/2 and 2 over fixed passes make the re-routed runs of jittered 6-point sketches under the learned
    corridor most like the real ones, never routing fewer: as close, and as alike in side gradient and earthwork, each
    term relative to its value at the start, so the data decides what a side gradient costs. Each grade term has one
    coefficient per pp squared.

    Returns:
        The complete calibration with the fitted values, and its score on the sample.
    """

    def score(*, values: dict[str, float]) -> Score:
        text = _text(rules_dict=fit.rules_dict, cal=fit.complete(base=_with(cal=cal, values=values)))
        return evaluate(pool=fit.pool, rules_text=text, sample=sample)[0]

    values = {k: r(x=json_num(value=cal[k]["value"], where=f"calibration {k}")) for k in SEARCHED}
    start = best = score(values=values)
    report(
        line=f"  router search start: median {best.median:.1f} m, cross gap {best.cross:.2f} %, "
        f"earth gap {best.earth:.1f} m, routed {best.routed}/{len(sample)}"
    )
    for _ in range(SEARCH_PASSES):
        for k in SEARCHED:
            for f in SEARCH_FACTORS:
                trial = {**values, k: r(x=values[k] * f)}  # the precision that ships is the one evaluated
                s = score(values=trial)
                if s.routed >= best.routed and _relative(s=s, start=start) < _relative(s=best, start=start):
                    values, best = trial, s
                    report(
                        line=f"  router search: {k} -> {trial[k]:.4g}, median {s.median:.1f} m, "
                        f"cross gap {s.cross:.2f} %, earth gap {s.earth:.1f} m, routed {s.routed}"
                    )
                elif not (s.routed >= best.routed and _relative(s=s, start=start) < _relative(s=best, start=start)):
                    pass  # the other case leaves everything as it is
                else:
                    msg = "unreachable: the condition holds or not"
                    raise ValueError(msg)
    objective = (
        "coordinate search: median distance, mean cross-slope gap and mean earthwork gap of re-routed to real "
        "learning runs, each relative to its start, routed count kept"
    )
    fitted = {k: entry(value=v, objective=objective) for k, v in values.items()}
    return fit.complete(base={**cal, **fitted}), best


def fit_all(
    *, runs: "list[LearnRun]", rules_dict: dict[str, Json], base: Calibration, complete: Complete
) -> Calibration:
    """Fit the routing step, router weights and grade terms on the learning set, to a fixed point of step and weights.

    Raises:
        ValueError: The routing step cycles without a fixed point, or the shipped vector does not reproduce its score.
    """
    rng = np.random.default_rng(PROTOCOL_SEED)
    search, held_out = router_samples(runs=runs, rng=rng)
    grid_sample = search[:GRID_RUNS]  # a uniform random subset: the search runs are in random order
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        fit = Fit(pool=pool, rules_dict=rules_dict, complete=complete)
        steps = [grid_study(fit=fit, cal=base, sample=grid_sample)]
        cal, best = coordinate_search(fit=fit, cal=_at_step(cal=base, step=steps[-1], complete=complete), sample=search)
        while (step := grid_study(fit=fit, cal=cal, sample=grid_sample)) != steps[-1]:
            if step in steps:
                msg = f"the routing step cycles through {[*steps, step]} m without a fixed point"
                raise ValueError(msg)
            elif step not in steps:
                steps.append(step)
                report(line=f"  the fitted weights choose a {step} m step: refitting the weights at it")
                cal, best = coordinate_search(
                    fit=fit, cal=_at_step(cal=cal, step=step, complete=complete), sample=search
                )
            else:
                msg = "unreachable: a step was chosen before or not"
                raise ValueError(msg)
        text = _text(rules_dict=rules_dict, cal=cal)
        reproduced = evaluate(pool=pool, rules_text=text, sample=search)[0] == best
        if not reproduced:
            msg = "the shipped calibration does not reproduce the score it was selected by"
            raise ValueError(msg)
        elif reproduced:
            held = evaluate(pool=pool, rules_text=text, sample=held_out)[0]
        else:
            assert_never(reproduced)
    report(
        line=f"calibration at {steps[-1]} m on {len(held_out)} unseen learning runs: median {held.median:.1f} m, "
        f"cross gap {held.cross:.2f} %, earth gap {held.earth:.1f} m, routed {held.routed}/{len(held_out)}"
    )
    return cal


__all__ = ["fit_all"]
