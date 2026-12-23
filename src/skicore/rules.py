# Copyright (c) 2026 Michael Medek
"""A typed, strictly validated view of rules.json: every learned or calibrated parameter, nothing else.

Any missing, extra or mistyped key is a ContractError.
"""

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import cached_property
from types import MappingProxyType
from typing import Final, assert_never

from skicore.constants import COMMON_EXTREME_PCT, COMMON_PERCENTILES, COMMON_TAIL_PCT, TYPICAL_PCT
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_arr, json_int, json_keys, json_num, json_obj, json_str, load_json
from skicore.kinds import (
    CARRIER,
    COMPASS_ORDER,
    GENERATABLE,
    NAME_GROUPS,
    NAME_KINDS,
    PROFILES,
    RANGE_MEASURES,
    RUN_CLASS_ORDER,
    SITE_RANKED,
    SITE_TWO_SIDED,
    Carrier,
    Compass,
    LiftMeasure,
    LiftType,
    RunClass,
    SiteMeasure,
    StationRole,
)

META_KEYS = frozenset(
    {
        "alpinfans_version",
        "built_utc",
        "learn_git_rev",
        "n_resorts",
        "resorts",
        "selection_rule",
        "kept_runs",
        "excluded",
    }
)
CAL_ENTRY_KEYS = frozenset({"value", "objective", "fitted_on"})
PAIR_SIZE: Final = 2  # a [lo, hi] range
CLASSIFY_BOUNDS: Final = 4  # the steep300 boundaries between the five run classes
SHARE_SUM_TOL: Final = 1e-6  # float rounding of the stored shares, not a modelling tolerance


@dataclass(frozen=True)
class RunRules:
    """Learned geometry of one run class: grade targets and caps, cross slope."""

    target: float
    cap100: float
    cap300: float
    cross_ok: float
    cross_max: float
    n: int


@dataclass(frozen=True)
class Ranges:
    """Extreme ranges of a lift type: length, inclination and vertical, beyond which no real lift exists."""

    length: tuple[float, float]
    inclination: tuple[float, float]
    vertical: tuple[float, float]


@dataclass(frozen=True)
class Pct5:
    """Five percentiles of a learned distribution."""

    p1: float
    p10: float
    p50: float
    p90: float
    p99: float


@dataclass(frozen=True)
class Pct3:
    """Three percentiles of a learned distribution."""

    p10: float
    p50: float
    p90: float


@dataclass(frozen=True)
class Interval:
    """The learned interval between a circulating lift's carriers: a headway plus a boarding time per person."""

    headway_s: float
    per_person_s: float
    n: int
    objective: str


@dataclass(frozen=True)
class LiftRules:
    """Learned ranges and limits of one lift type."""

    length: tuple[float, float]
    inclination: tuple[float, float]
    vertical: tuple[float, float]
    extreme: Ranges
    overshoot_max: float  # how far the ground under the line may rise above the top station, m
    counter_max: float  # the ground's largest cumulative descent along the line from bottom to top, m
    capacity: Pct5
    occupancy: Pct3
    speed: float  # mean travel speed between the stations: inclined length over the published ride time, m/s
    n: int
    share: float | None  # among serious lifts (chairlift, gondola, aerial tram); None for the surface lift
    interval: Interval | None  # exactly the interval carrier types have one


@dataclass(frozen=True)
class Quantiles:
    """Every whole percentile of a learned distribution, p0 to p100, non-decreasing."""

    values: tuple[float, ...]


@dataclass(frozen=True)
class LineSample:
    """The real lifts of one generatable type, each its horizontal length and vertical: the joint density's points."""

    length: tuple[float, ...]  # m, each > 0
    vertical: tuple[float, ...]  # m


@dataclass(frozen=True)
class Commonness:
    """The learned distributions that rank how common a generated design is; none of them gates one."""

    lifts: Mapping[LiftType, Mapping[LiftMeasure, Quantiles]]  # per generatable type and line measure
    joint: Mapping[LiftType, LineSample]  # per generatable type: its real lines, whose joint density picks the type
    serve_radius_m: float  # median distance from a real domain's skiable cell to its nearest run, m
    run_per_lift_m: float  # median over real domains of their run length per lift length, m per m
    lifts_per_km2: float  # median over the same domains of their lift count per skiable area, per km2
    purpose: Mapping[str, float]  # per purpose profile: its smoothed share of real lifts, relative to the commonest
    top_classes: float  # median number of run classes a real lift's top serves
    non_black_share: float  # median over real domains of their lifts a skier circulates on without a black run
    black_only_share: float  # share of real lift-to-lift connections on skis that need a black run


@dataclass(frozen=True)
class TramRules:
    """Aerial-tram dwell time at the stations."""

    dwell_s: float


@dataclass(frozen=True)
class Topology:
    """Learned distances between lift stations and run ends."""

    top_to_run_start_p75: float
    bottom_to_run_end_p75: float


@dataclass(frozen=True)
class HubRules:
    """The network's learned scales: end merge, walk link, long walk, height noise and station-transfer height."""

    merge_m: float  # ends closer than this are one node
    link_m: float  # a walk on any ground the noise allows
    walk_m: float  # the longest walk, on gentle ground only beyond link_m
    level_eps_m: float  # the terrain's height noise
    transfer_dz_m: float  # the height a walk between two lift stations may climb


@dataclass(frozen=True)
class NameRules:
    """The learned words of real names: facility words and suffixes, generics, common words and reach."""

    facility_words: Mapping[str, tuple[str, ...]]  # per name kind: every lift type and the slope
    facility_suffixes: Mapping[str, tuple[str, ...]]  # per name group: the lift and the slope
    generics: tuple[str, ...]
    common_words: tuple[str, ...]  # words the names of many areas hold: they describe, a place is local
    reach_m: float  # how far a real name typically reaches for its place, m
    word_min_letters: int  # a word is a run of at least this many letters (a definition)

    @cached_property
    def common_set(self) -> frozenset[str]:
        """The common words as a set."""
        return frozenset(self.common_words)

    @cached_property
    def facility_word_set(self) -> frozenset[str]:
        """Every facility word, whatever its kind."""
        return frozenset(w for ws in self.facility_words.values() for w in ws)

    @cached_property
    def suffixes_longest_first(self) -> tuple[str, ...]:
        """Every facility suffix, the longest first, so a word loses the longest suffix it ends in."""
        return tuple(sorted({s for ss in self.facility_suffixes.values() for s in ss}, key=lambda s: (-len(s), s)))


@dataclass(frozen=True)
class Calibration:
    """The calibrated values: learned on the learning set, derived from other values, or a listed CHOICE value."""

    grid_route_m: float
    learn_resample_m: float
    router_w_cross: float
    router_w_earth: float
    router_w_sketch: float
    router_w_back: float
    router_w_turn: float
    grade_uphill_base: float
    grade_uphill_slope: float
    grade_below_w: float
    grade_above_w: float
    grade_over_w: float  # the over-cap coefficient per percentage point squared
    grade_flat: float
    grade_flat_w: float  # the below-flat coefficient per percentage point squared
    max_turn_deg: float
    corridor_share: float
    corridor_min_m: float
    corridor_max_m: float
    route_edges_max: float  # the corridor edges of the longest real run: the route budget
    escalation_factor: float
    escalation_count: float
    ext_nms_m: float
    ext_run_gap_m: float
    ext_station_sep_m: float
    ext_opposite_gap_m: float
    ext_parallel_gap_m: float  # learned p5 distance between real lifts side by side in the same direction

    # The dependent values are defined by others, so they are derived, never stored beside them.
    @property
    def grid_plan_m(self) -> float:
        """The planning grid step: twice the routing step."""
        return 2.0 * self.grid_route_m

    @property
    def learn_gradient_m(self) -> float:
        """The gradient step: half the resample step, so each central difference spans one resample step."""
        return self.learn_resample_m / 2.0


CALIBRATION_KEYS = frozenset(f.name for f in fields(Calibration))
COUNT_KEYS = frozenset({"escalation_count", "route_edges_max"})  # stored as numbers, used as counts
# Steps, divisors, distances and lengths: zero or less has no meaning.
POSITIVE_KEYS = frozenset(
    {
        "grid_route_m",
        "learn_resample_m",
        "grade_over_w",
        "grade_above_w",
        "corridor_share",
        "corridor_min_m",
        "ext_nms_m",
        "ext_run_gap_m",
        "ext_station_sep_m",
        "max_turn_deg",
    }
)
# Weights, tolerances and the realism threshold: zero switches a term or gate off, a negative value would reward what
# it penalises. Realism is an ideal over an actual cost, so it exceeds 1 for a line steeper than its target: no share.
NON_NEGATIVE_KEYS = frozenset(
    {
        "router_w_cross",
        "router_w_earth",
        "router_w_sketch",
        "router_w_back",
        "router_w_turn",
        "grade_below_w",
        "grade_uphill_base",
        "grade_uphill_slope",
        "grade_flat",
        "grade_flat_w",
        "ext_opposite_gap_m",
        "ext_parallel_gap_m",
    }
)
ORDERED_KEYS = (("corridor_min_m", "corridor_max_m"),)
MAX_TURN_DEG: Final = 180.0
_DOMAIN_KEYS = POSITIVE_KEYS | NON_NEGATIVE_KEYS | COUNT_KEYS | {k for p in ORDERED_KEYS for k in p}
_SPECIAL_KEYS = frozenset({"escalation_factor"})  # their own domain checks in _calibration
assert _DOMAIN_KEYS | _SPECIAL_KEYS == CALIBRATION_KEYS, (
    f"calibration keys without a domain: {sorted(CALIBRATION_KEYS - _DOMAIN_KEYS - _SPECIAL_KEYS)}"
)


@dataclass(frozen=True)
class Meta:
    """Provenance of rules.json: the alpinfans version, build time and resort count."""

    alpinfans_version: str
    built_utc: str
    n_resorts: int


@dataclass(frozen=True)
class SiteRules:
    """The ground real lift stations stand on: the grade no real run crosses, and every site measure per role."""

    rock_grade: float  # the steepest DEM-cell grade any real run crosses, %
    tables: Mapping[StationRole, Mapping[SiteMeasure, Quantiles]]


@dataclass(frozen=True)
class Rules:
    """Every learned or calibrated parameter, validated."""

    meta: Meta
    runs: Mapping[RunClass, RunRules]
    classify300: tuple[float, float, float, float]
    aspect_weight: Mapping[Compass, float]
    lifts: Mapping[LiftType, LiftRules]
    commonness: Commonness
    sites: SiteRules
    tram: TramRules
    topology: Topology
    hubs: HubRules
    names: NameRules
    calibration: Calibration


TOP_KEYS = frozenset(f.name for f in fields(Rules))


# The rules file's narrowing: the shared JSON checks, each error naming the place in rules.json.
def _obj(*, v: Json, keys: frozenset[str], where: str) -> dict[str, Json]:
    return json_keys(value=v, keys=keys, where=f"rules.json {where}")


def _f(*, v: Json, where: str) -> float:
    return json_num(value=v, where=f"rules.json {where}")


def _i(*, v: Json, where: str) -> int:
    return json_int(value=v, where=f"rules.json {where}")


def _s(*, v: Json, where: str) -> str:
    return json_str(value=v, where=f"rules.json {where}")


def _need(*, ok: bool, where: str, rule: str) -> None:
    """A mathematical domain or relationship every parameter must satisfy; a violation is a broken contract."""
    if not ok:
        msg = f"rules.json {where}: {rule}"
        raise ContractError(msg)
    elif ok:
        return
    else:
        assert_never(ok)


def _pair(*, v: Json, where: str) -> tuple[float, float]:
    v = json_arr(value=v, where=f"rules.json {where}")
    _need(ok=len(v) == PAIR_SIZE, where=where, rule="expected [lo, hi]")
    lo, hi = _f(v=v[0], where=where), _f(v=v[1], where=where)
    _need(ok=lo < hi, where=where, rule="lo < hi required")
    return lo, hi


def _ordered(*, values: tuple[float, ...], where: str) -> None:
    """Percentiles of one distribution of positive quantities: positive and non-decreasing."""
    _need(ok=values[0] > 0, where=where, rule="percentiles must be positive")
    _need(ok=list(values) == sorted(values), where=where, rule="percentiles must not decrease")


def _run_rules(*, r: dict[str, Json], where: str) -> RunRules:
    out = RunRules(
        target=_f(v=r["target"], where=f"{where}.target"),
        cap100=_f(v=r["cap100"], where=f"{where}.cap100"),
        cap300=_f(v=r["cap300"], where=f"{where}.cap300"),
        cross_ok=_f(v=r["cross_ok"], where=f"{where}.cross_ok"),
        cross_max=_f(v=r["cross_max"], where=f"{where}.cross_max"),
        n=_i(v=r["n"], where=f"{where}.n"),
    )
    # The grade term divides by the target and by cap100 - target, the cross term by cross_max - cross_ok.
    _need(ok=0 < out.target < out.cap100, where=where, rule="0 < target < cap100 required")
    _need(ok=out.cap300 > 0, where=f"{where}.cap300", rule="must be positive")
    _need(ok=0 <= out.cross_ok < out.cross_max, where=where, rule="0 <= cross_ok < cross_max required")
    _need(ok=out.n >= 1, where=f"{where}.n", rule="learned from at least one run")
    return out


def _runs(*, v: Json) -> Mapping[RunClass, RunRules]:
    d = _obj(v=v, keys=frozenset(c.value for c in RunClass), where="runs")
    names = frozenset(f.name for f in fields(RunRules))
    out = {
        c: _run_rules(r=_obj(v=d[c.value], keys=names, where=f"runs.{c.value}"), where=f"runs.{c.value}")
        for c in RUN_CLASS_ORDER
    }
    return MappingProxyType(out)


def _ranges(*, r: dict[str, Json], where: str) -> tuple[Ranges, Ranges]:
    """The typical (p10-p90) and the extreme (p1-p99) ranges; the extreme range holds the typical one."""
    ex = _obj(v=r["extreme"], keys=frozenset({"length", "inclination", "vertical"}), where=f"{where}.extreme")
    typical = Ranges(**{k: _pair(v=r[k], where=f"{where}.{k}") for k in ("length", "inclination", "vertical")})
    extreme = Ranges(**{k: _pair(v=ex[k], where=f"{where}.extreme.{k}") for k in ("length", "inclination", "vertical")})
    for k in ("length", "inclination", "vertical"):
        t, e = getattr(typical, k), getattr(extreme, k)
        _need(ok=e[0] <= t[0] and t[1] <= e[1], where=f"{where}.extreme.{k}", rule="must hold the typical range")
    _need(ok=extreme.length[0] > 0, where=f"{where}.extreme.length", rule="lengths are positive")
    return typical, extreme


def _lift_rules(*, t: LiftType, r: dict[str, Json], where: str) -> LiftRules:
    cap = _obj(v=r["capacity"], keys=frozenset({"p1", "p10", "p50", "p90", "p99"}), where=f"{where}.capacity")
    occ = _obj(v=r["occupancy"], keys=frozenset({"p10", "p50", "p90"}), where=f"{where}.occupancy")
    share = r["share"]
    _need(ok=(share is None) == (t not in GENERATABLE), where=f"{where}.share", rule="exactly generated types have one")
    interval = r["interval"]
    _need(
        ok=(interval is None) == (CARRIER[t] != Carrier.INTERVAL),
        where=f"{where}.interval",
        rule="exactly the interval carrier types have one",
    )
    share_v: float | None
    if share is not None:
        share_v = _f(v=share, where=f"{where}.share")
    elif share is None:
        share_v = None
    else:
        assert_never(share)
    interval_v: Interval | None
    if interval is not None:
        interval_v = _interval(v=interval, where=f"{where}.interval")
    elif interval is None:
        interval_v = None
    else:
        assert_never(interval)
    typical, extreme = _ranges(r=r, where=where)
    out = LiftRules(
        length=typical.length,
        inclination=typical.inclination,
        vertical=typical.vertical,
        extreme=extreme,
        overshoot_max=_f(v=r["overshoot_max"], where=f"{where}.overshoot_max"),
        counter_max=_f(v=r["counter_max"], where=f"{where}.counter_max"),
        capacity=Pct5(**{k: _f(v=cap[k], where=f"{where}.capacity.{k}") for k in ("p1", "p10", "p50", "p90", "p99")}),
        occupancy=Pct3(**{k: _f(v=occ[k], where=f"{where}.occupancy.{k}") for k in ("p10", "p50", "p90")}),
        speed=_f(v=r["speed"], where=f"{where}.speed"),
        n=_i(v=r["n"], where=f"{where}.n"),
        share=share_v,
        interval=interval_v,
    )
    c, o = out.capacity, out.occupancy
    _ordered(values=(c.p1, c.p10, c.p50, c.p90, c.p99), where=f"{where}.capacity")
    _ordered(values=(o.p10, o.p50, o.p90), where=f"{where}.occupancy")
    _need(ok=out.counter_max >= 0, where=f"{where}.counter_max", rule="a cumulative descent is non-negative")
    _need(ok=out.speed > 0, where=f"{where}.speed", rule="a speed is positive")
    _need(ok=out.n >= 1, where=f"{where}.n", rule="learned from at least one lift")
    _need(ok=out.share is None or 0 <= out.share <= 1, where=f"{where}.share", rule="a share lies in [0, 1]")
    return out


def _interval(*, v: Json, where: str) -> Interval:
    d = _obj(v=v, keys=frozenset(f.name for f in fields(Interval)), where=where)
    out = Interval(
        headway_s=_f(v=d["headway_s"], where=f"{where}.headway_s"),
        per_person_s=_f(v=d["per_person_s"], where=f"{where}.per_person_s"),
        n=_i(v=d["n"], where=f"{where}.n"),
        objective=_s(v=d["objective"], where=f"{where}.objective"),
    )
    _need(ok=out.headway_s > 0 and out.per_person_s > 0, where=where, rule="headway and boarding time are positive")
    _need(ok=out.n >= 1, where=f"{where}.n", rule="learned from at least one lift")
    return out


def _lifts(*, v: Json) -> Mapping[LiftType, LiftRules]:
    d = _obj(v=v, keys=frozenset(t.value for t in LiftType), where="lifts")
    names = frozenset(f.name for f in fields(LiftRules))
    out = {
        t: _lift_rules(t=t, r=_obj(v=d[t.value], keys=names, where=f"lifts.{t.value}"), where=f"lifts.{t.value}")
        for t in LiftType
    }
    shares = sum(x.share for x in out.values() if x.share is not None)
    _need(ok=abs(shares - 1.0) <= SHARE_SUM_TOL, where="lifts", rule=f"serious-lift shares sum to {shares}, not 1")
    return MappingProxyType(out)


def _calibration(*, v: Json, runs: Mapping[RunClass, RunRules]) -> Calibration:
    d = _obj(v=v, keys=CALIBRATION_KEYS, where="calibration")
    values = {}
    for k in sorted(CALIBRATION_KEYS):
        e = _obj(v=d[k], keys=CAL_ENTRY_KEYS, where=f"calibration.{k}")
        for text in ("objective", "fitted_on"):
            _s(v=e[text], where=f"calibration.{k}.{text}")
        values[k] = _f(v=e["value"], where=f"calibration.{k}.value")
    cal = Calibration(**values)
    for k in POSITIVE_KEYS:
        _need(ok=values[k] > 0, where=f"calibration.{k}", rule="must be positive")
    for k in NON_NEGATIVE_KEYS:
        _need(ok=values[k] >= 0, where=f"calibration.{k}", rule="must not be negative")
    for k in COUNT_KEYS:
        _need(ok=count(value=values[k]) >= 1, where=f"calibration.{k}", rule="a count of at least 1")
    for lo, hi in ORDERED_KEYS:
        _need(ok=values[lo] < values[hi], where=f"calibration.{lo}", rule=f"must be below {hi}")
    _need(ok=cal.escalation_factor > 1, where="calibration.escalation_factor", rule="an escalation grows the weight")
    _need(ok=cal.max_turn_deg <= MAX_TURN_DEG, where="calibration.max_turn_deg", rule="a turn is at most 180 degrees")
    # F(g) vanishes at every class target and cap only when the flat grade lies at or below each target.
    _need(
        ok=all(cal.grade_flat <= r.target for r in runs.values()),
        where="calibration.grade_flat",
        rule="must not exceed a class target",
    )
    return cal


def _meta(*, v: Json, runs: Mapping[RunClass, RunRules]) -> Meta:
    meta = _obj(v=v, keys=META_KEYS, where="meta")
    resorts = json_arr(value=meta["resorts"], where="rules.json meta.resorts")
    for k, x in enumerate(resorts):
        row = _obj(v=x, keys=frozenset({"id", "name"}), where=f"meta.resorts[{k}]")
        _s(v=row["id"], where=f"meta.resorts[{k}].id")
        _s(v=row["name"], where=f"meta.resorts[{k}].name")
    excluded = json_obj(value=meta["excluded"], where="rules.json meta.excluded")
    for reason, x in excluded.items():
        w = f"meta.excluded.{reason}"
        _need(ok=_i(v=x, where=w) >= 0, where=w, rule="a count is non-negative")
    _s(v=meta["learn_git_rev"], where="meta.learn_git_rev")
    _s(v=meta["selection_rule"], where="meta.selection_rule")
    out = Meta(
        alpinfans_version=_s(v=meta["alpinfans_version"], where="meta.alpinfans_version"),
        built_utc=_s(v=meta["built_utc"], where="meta.built_utc"),
        n_resorts=_i(v=meta["n_resorts"], where="meta.n_resorts"),
    )
    _need(ok=out.n_resorts == len(resorts) >= 1, where="meta.n_resorts", rule="must count the listed resorts")
    kept = _i(v=meta["kept_runs"], where="meta.kept_runs")
    _need(ok=kept == sum(r.n for r in runs.values()), where="meta.kept_runs", rule="must equal the runs per class")
    return out


def _classify300(*, v: Json, runs: Mapping[RunClass, RunRules]) -> tuple[float, float, float, float]:
    bounds = json_arr(value=v, where="rules.json classify300")
    _need(ok=len(bounds) == CLASSIFY_BOUNDS, where="classify300", rule="expected four boundaries")
    b = [_f(v=x, where="classify300") for x in bounds]
    _need(ok=b[0] > 0 and all(x < y for x, y in itertools.pairwise(b)), where="classify300", rule="must increase")
    # cap300 = min(p75, upper boundary): a class's cap never lies above its upper boundary.
    for c, upper in zip(RUN_CLASS_ORDER, b, strict=False):
        _need(ok=runs[c].cap300 <= upper, where=f"runs.{c.value}.cap300", rule="must not exceed its upper boundary")
    return b[0], b[1], b[2], b[3]


def _aspect(*, v: Json) -> Mapping[Compass, float]:
    aspect = _obj(v=v, keys=frozenset(c.value for c in Compass), where="aspect_weight")
    out = {c: _f(v=aspect[c.value], where=f"aspect_weight.{c.value}") for c in COMPASS_ORDER}
    _need(ok=all(0 <= x <= 1 for x in out.values()), where="aspect_weight", rule="weights lie in [0, 1]")
    _need(ok=max(out.values()) == 1, where="aspect_weight", rule="the most frequent sector weighs 1")
    return MappingProxyType(out)


def _quantiles(*, v: Json, where: str, low: bool, high: bool) -> Quantiles:
    """A learned percentile table; each tail that ranks needs a spread between its tail and extreme percentiles."""
    values = tuple(_f(v=x, where=where) for x in json_arr(value=v, where=f"rules.json {where}"))
    _need(ok=len(values) == COMMON_PERCENTILES, where=where, rule=f"expected {COMMON_PERCENTILES} percentiles")
    _need(ok=list(values) == sorted(values), where=where, rule="percentiles must not decrease")
    top = COMMON_PERCENTILES - 1  # the p100 entry
    lo, lo_tail = top - COMMON_EXTREME_PCT, top - COMMON_TAIL_PCT
    _need(ok=not low or values[lo] < values[lo_tail], where=where, rule="the lower tail needs a spread")
    upper = values[COMMON_TAIL_PCT] < values[COMMON_EXTREME_PCT]
    _need(ok=not high or upper, where=where, rule="the upper tail needs a spread")
    return Quantiles(values=values)


def _line_sample(*, v: Json, where: str) -> LineSample:
    """The real lines of one type; the joint density needs two measures per line and a spread in both."""
    d = _obj(v=v, keys=frozenset({"length", "vertical"}), where=where)
    length = tuple(_f(v=x, where=f"{where}.length") for x in json_arr(value=d["length"], where=f"rules.json {where}"))
    vert = tuple(_f(v=x, where=f"{where}.vertical") for x in json_arr(value=d["vertical"], where=f"rules.json {where}"))
    _need(ok=len(length) == len(vert), where=where, rule="one vertical per length")
    _need(ok=all(x > 0 for x in length), where=f"{where}.length", rule="> 0 required")
    _need(ok=len(set(length)) > 1 and len(set(vert)) > 1, where=where, rule="both measures need a spread")
    return LineSample(length=length, vertical=vert)


def _commonness(*, v: Json) -> Commonness:
    d = _obj(
        v=v,
        keys=frozenset(
            {
                "lifts",
                "joint",
                "serve_radius_m",
                "run_per_lift_m",
                "lifts_per_km2",
                "purpose",
                "top_classes",
                "network",
            }
        ),
        where="commonness",
    )
    joint = _obj(v=d["joint"], keys=frozenset(t.value for t in GENERATABLE), where="commonness.joint")
    lifts = _obj(v=d["lifts"], keys=frozenset(t.value for t in GENERATABLE), where="commonness.lifts")
    measures = frozenset(m.value for m in LiftMeasure)
    out: dict[LiftType, Mapping[LiftMeasure, Quantiles]] = {}
    for t in GENERATABLE:
        table = _obj(v=lifts[t.value], keys=measures, where=f"commonness.lifts.{t.value}")
        out[t] = MappingProxyType(
            {
                m: _quantiles(
                    v=table[m.value], where=f"commonness.lifts.{t.value}.{m.value}", low=m in RANGE_MEASURES, high=True
                )
                for m in LiftMeasure
            }
        )
    radius = _f(v=d["serve_radius_m"], where="commonness.serve_radius_m")
    _need(ok=radius > 0, where="commonness.serve_radius_m", rule="> 0 required")
    run_m = _f(v=d["run_per_lift_m"], where="commonness.run_per_lift_m")
    _need(ok=run_m > 0, where="commonness.run_per_lift_m", rule="> 0 required")
    density = _f(v=d["lifts_per_km2"], where="commonness.lifts_per_km2")
    _need(ok=density > 0, where="commonness.lifts_per_km2", rule="> 0 required")
    purpose = _purpose(v=d["purpose"])
    top_classes = _f(v=d["top_classes"], where="commonness.top_classes")
    _need(ok=top_classes >= 1, where="commonness.top_classes", rule=">= 1 required")
    net = _obj(v=d["network"], keys=frozenset({"non_black_share", "black_only_share"}), where="commonness.network")
    shares = {k: _f(v=net[k], where=f"commonness.network.{k}") for k in sorted(net)}
    _need(ok=all(0 <= x <= 1 for x in shares.values()), where="commonness.network", rule="shares in [0, 1] required")
    return Commonness(
        lifts=MappingProxyType(out),
        joint=MappingProxyType(
            {t: _line_sample(v=joint[t.value], where=f"commonness.joint.{t.value}") for t in GENERATABLE}
        ),
        serve_radius_m=radius,
        run_per_lift_m=run_m,
        lifts_per_km2=density,
        purpose=purpose,
        top_classes=top_classes,
        non_black_share=shares["non_black_share"],
        black_only_share=shares["black_only_share"],
    )


def _sites(*, v: Json) -> SiteRules:
    """The station-site tables; the ranked measures need the tails they rank by, rock only gates."""
    d = _obj(v=v, keys=frozenset({"rock_grade", *(r.value for r in StationRole)}), where="sites")
    rock = _f(v=d["rock_grade"], where="sites.rock_grade")
    _need(ok=rock > 0, where="sites.rock_grade", rule="> 0 required")
    measures = frozenset(m.value for m in SiteMeasure)
    tables: dict[StationRole, Mapping[SiteMeasure, Quantiles]] = {}
    for role in StationRole:
        table = _obj(v=d[role.value], keys=measures, where=f"sites.{role.value}")
        tables[role] = MappingProxyType(
            {
                m: _quantiles(
                    v=table[m.value],
                    where=f"sites.{role.value}.{m.value}",
                    low=m in SITE_TWO_SIDED,
                    high=m in SITE_RANKED,
                )
                for m in SiteMeasure
            }
        )
    return SiteRules(rock_grade=rock, tables=MappingProxyType(tables))


def _purpose(*, v: Json) -> Mapping[str, float]:
    """The weight of every purpose profile: shares relative to the commonest, so each is in (0, 1] and one is 1."""
    d = _obj(v=v, keys=frozenset(PROFILES), where="commonness.purpose")
    out = {k: _f(v=d[k], where=f"commonness.purpose.{k}") for k in PROFILES}
    _need(ok=all(0 < x <= 1 for x in out.values()), where="commonness.purpose", rule="weights in (0, 1] required")
    _need(ok=max(out.values()) == 1, where="commonness.purpose", rule="the commonest profile weighs 1")
    return MappingProxyType(out)


def _tram(*, v: Json) -> TramRules:
    tram = _obj(v=v, keys=frozenset({"dwell_s"}), where="tram")
    out = TramRules(dwell_s=_f(v=tram["dwell_s"], where="tram.dwell_s"))
    _need(ok=out.dwell_s >= 0, where="tram.dwell_s", rule="must not be negative")
    return out


def _hubs_and_topology(*, hubs_v: Json, topo_v: Json) -> tuple[HubRules, Topology]:
    hubs = _obj(v=hubs_v, keys=frozenset(f.name for f in fields(HubRules)), where="hubs")
    topo = _obj(v=topo_v, keys=frozenset(f.name for f in fields(Topology)), where="topology")
    h = HubRules(**{k: _f(v=hubs[k], where=f"hubs.{k}") for k in hubs})
    t = Topology(**{k: _f(v=topo[k], where=f"topology.{k}") for k in topo})
    _need(ok=0 < h.merge_m <= h.link_m <= h.walk_m, where="hubs", rule="0 < merge_m <= link_m <= walk_m required")
    _need(ok=h.level_eps_m >= 0, where="hubs.level_eps_m", rule="must not be negative")
    _need(ok=h.transfer_dz_m >= h.level_eps_m, where="hubs.transfer_dz_m", rule="must not be below level_eps_m")
    _need(ok=all(getattr(t, k) >= 0 for k in topo), where="topology", rule="distances are non-negative")
    return h, t


NAMES_KEYS = frozenset(f.name for f in fields(NameRules))
DEFINITION_KEYS = frozenset({"value", "objective"})  # a defined value and the definition it states


def _name_words(*, v: Json, where: str, min_letters: int) -> tuple[str, ...]:
    """A learned word list: distinct lower-case words of at least a word's letters, in sorted order."""
    out = tuple(_s(v=x, where=where) for x in json_arr(value=v, where=f"rules.json {where}"))
    ok = all(w.isalpha() and w == w.lower() and len(w) >= min_letters for w in out)
    _need(ok=ok, where=where, rule="every entry is a lower-case word of at least a word's letters")
    _need(ok=list(out) == sorted(set(out)), where=where, rule="distinct words in sorted order")
    return out


def _word_table(*, v: Json, keys: tuple[str, ...], where: str, min_letters: int) -> Mapping[str, tuple[str, ...]]:
    """Word lists per kind or group; a word belongs to at most one of them."""
    d = _obj(v=v, keys=frozenset(keys), where=where)
    out = {k: _name_words(v=d[k], where=f"{where}.{k}", min_letters=min_letters) for k in keys}
    flat = [w for ws in out.values() for w in ws]
    _need(ok=len(flat) == len(set(flat)), where=where, rule="a word belongs to one kind only")
    return MappingProxyType(out)


def _names(*, v: Json) -> NameRules:
    d = _obj(v=v, keys=NAMES_KEYS, where="names")
    word = _obj(v=d["word_min_letters"], keys=DEFINITION_KEYS, where="names.word_min_letters")
    _s(v=word["objective"], where="names.word_min_letters.objective")
    letters = _i(v=word["value"], where="names.word_min_letters.value")
    _need(ok=letters >= 1, where="names.word_min_letters", rule="a word has at least one letter")
    out = NameRules(
        facility_words=_word_table(
            v=d["facility_words"], keys=NAME_KINDS, where="names.facility_words", min_letters=letters
        ),
        facility_suffixes=_word_table(
            v=d["facility_suffixes"], keys=NAME_GROUPS, where="names.facility_suffixes", min_letters=letters
        ),
        generics=_name_words(v=d["generics"], where="names.generics", min_letters=letters),
        common_words=_name_words(v=d["common_words"], where="names.common_words", min_letters=letters),
        reach_m=_f(v=d["reach_m"], where="names.reach_m"),
        word_min_letters=letters,
    )
    _need(ok=out.reach_m > 0, where="names.reach_m", rule="a reach is a positive distance")
    _need(ok=bool(out.generics), where="names.generics", rule="no generic names no place")
    taken = out.facility_word_set | set(out.suffixes_longest_first)
    _need(ok=not taken & set(out.generics), where="names.generics", rule="no generic is a facility word or suffix")
    return out


def _summaries_agree(*, lifts: Mapping[LiftType, LiftRules], commonness: Commonness) -> None:
    """A generatable type's typical and extreme ranges are its commonness table's p10-p90 and p1-p99, exactly.

    Its joint sample holds exactly the type's real lifts the tables count.
    """
    top = COMMON_PERCENTILES - 1
    for t, tables in commonness.lifts.items():
        n = len(commonness.joint[t].length)
        _need(ok=n == lifts[t].n, where=f"commonness.joint.{t.value}", rule="must hold the type's n real lifts")
        for m in (LiftMeasure.LENGTH, LiftMeasure.INCLINATION, LiftMeasure.VERTICAL):
            q = tables[m].values
            typical = (q[top - TYPICAL_PCT], q[TYPICAL_PCT])
            extreme = (q[top - COMMON_EXTREME_PCT], q[COMMON_EXTREME_PCT])
            where = f"lifts.{t.value}.{m.value}"
            _need(ok=tuple(getattr(lifts[t], m.value)) == typical, where=where, rule="must be its commonness p10-p90")
            _need(
                ok=tuple(getattr(lifts[t].extreme, m.value)) == extreme,
                where=f"lifts.{t.value}.extreme.{m.value}",
                rule="must be its commonness p1-p99",
            )


def load_rules(*, text: str) -> Rules:
    """Parse and validate rules.json: every key, type, mathematical domain and relationship between parameters.

    Any missing, extra or mistyped key, or a value outside its domain, is a ContractError.
    """
    d = _obj(v=load_json(text=text), keys=TOP_KEYS, where="$")
    runs = _runs(v=d["runs"])
    hubs, topology = _hubs_and_topology(hubs_v=d["hubs"], topo_v=d["topology"])
    lifts = _lifts(v=d["lifts"])
    commonness = _commonness(v=d["commonness"])
    _summaries_agree(lifts=lifts, commonness=commonness)
    return Rules(
        meta=_meta(v=d["meta"], runs=runs),
        runs=runs,
        classify300=_classify300(v=d["classify300"], runs=runs),
        aspect_weight=_aspect(v=d["aspect_weight"]),
        lifts=lifts,
        commonness=commonness,
        sites=_sites(v=d["sites"]),
        tram=_tram(v=d["tram"]),
        topology=topology,
        hubs=hubs,
        names=_names(v=d["names"]),
        calibration=_calibration(v=d["calibration"], runs=runs),
    )


def count(*, value: float) -> int:
    """A calibrated count stored as a number; it must be a non-negative integer."""
    whole = value == math.floor(value) and value >= 0
    if not whole:
        msg = f"calibrated count {value} is not a non-negative integer"
        raise ContractError(msg)
    elif whole:
        return int(value)
    else:
        assert_never(whole)


def generated_share(*, rules: Rules, lift_type: LiftType) -> float:
    """The learned share of a generatable lift type among serious lifts; the surface lift has none."""
    share = rules.lifts[lift_type].share
    if share is None:
        msg = f"lift type {lift_type} has no learned share"
        raise ContractError(msg)
    elif isinstance(share, int | float):
        return share
    else:
        assert_never(share)
