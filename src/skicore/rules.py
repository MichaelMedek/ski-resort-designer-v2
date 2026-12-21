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
from typing import Final

from skicore.constants import NAME_WORD_MIN_LETTERS
from skicore.errors import ContractError
from skicore.jsonvalue import Json, json_arr, json_int, json_keys, json_num, json_obj, json_str, load_json
from skicore.kinds import (
    CARRIER,
    COMPASS_ORDER,
    GENERATABLE,
    NAME_GROUPS,
    NAME_KINDS,
    RUN_CLASS_ORDER,
    Carrier,
    Compass,
    LiftType,
    Ordinal,
    RunClass,
)

TOP_KEYS = frozenset(
    {"meta", "runs", "classify300", "aspect_weight", "lifts", "tram", "topology", "hubs", "names", "calibration"}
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
    """Learned geometry of one run class: grade targets and caps, cross slope, terrain band, length, sinuosity."""

    target: float
    cap100: float
    cap300: float
    cross_ok: float
    cross_max: float
    terrain_band: tuple[float, float]
    min_length: float
    max_sinuosity: float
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
    top_slope_max: float
    bottom_slope_max: float
    top_elev_max: float
    overshoot_max: float  # how far the ground under the line may rise above the top station, m
    counter_max: float  # the ground's largest cumulative descent along the line from bottom to top, m
    capacity: Pct5
    occupancy: Pct3
    n: int
    share: float | None  # among serious lifts (chairlift, gondola, aerial tram); None for the surface lift
    interval: Interval | None  # exactly the interval carrier types have one


@dataclass(frozen=True)
class TramRules:
    """Aerial-tram dwell time at the stations."""

    dwell_s: float


@dataclass(frozen=True)
class Topology:
    """Learned distances between lift stations and run ends, and runs per chairlift top."""

    top_to_run_start_p75: float
    bottom_to_run_end_p75: float
    runs_from_chair_top_median: float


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
    """The learned words of real names: facility words and suffixes, toponymic generics, and the ordinal form."""

    facility_words: Mapping[str, tuple[str, ...]]  # per name kind: every lift type and the slope
    facility_suffixes: Mapping[str, tuple[str, ...]]  # per name group: the lift and the slope
    generics: tuple[str, ...]
    ordinal: Ordinal
    ordinal_first: int  # the number of the first numbered object beside a bare name
    ordinal_names: Mapping[str, int]  # how many real names differ from another only by an ordinal of each form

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
    grid_plan_m: float
    learn_resample_m: float
    learn_gradient_m: float
    router_w_cross: float
    router_w_sketch: float
    router_w_back: float
    router_w_turn: float
    grade_uphill_limit: float
    grade_uphill_base: float
    grade_uphill_slope: float
    grade_below_w: float
    grade_above_w: float
    grade_over_w: float  # the over-cap coefficient per percentage point squared
    grade_flat: float
    max_turn_deg: float
    corridor_share: float
    corridor_min_m: float
    corridor_max_m: float
    uphill_max_m: float
    escalation_factor: float
    escalation_count: float
    ext_ring_min_m: float
    ext_ring_max_m: float
    ext_nms_m: float
    ext_peaks: float
    ext_drop_min_m: float
    ext_realism_min: float
    ext_novelty_m: float
    ext_band_share: float
    ext_run_gap_m: float
    ext_station_sep_m: float
    ext_opposite_gap_m: float
    ext_parallel_gap_m: float  # learned p5 distance between real lifts side by side in the same direction
    ext_per_round: float
    ext_system_spacing_m: float
    ext_blue_bonus: float
    ext_typ_w0: float
    ext_typ_w1: float
    ext_score_runs: float
    ext_score_pylons: float


CALIBRATION_KEYS = frozenset(f.name for f in fields(Calibration))
COUNT_KEYS = frozenset({"escalation_count", "ext_peaks", "ext_per_round"})  # stored as numbers, used as counts
UNIT_SHARE_KEYS = frozenset({"ext_band_share"})
# Steps, divisors, distances and lengths: zero or less has no meaning.
POSITIVE_KEYS = frozenset(
    {
        "grid_route_m",
        "grid_plan_m",
        "learn_resample_m",
        "learn_gradient_m",
        "grade_over_w",
        "grade_above_w",
        "corridor_share",
        "corridor_min_m",
        "ext_nms_m",
        "ext_novelty_m",
        "ext_drop_min_m",
        "ext_run_gap_m",
        "ext_station_sep_m",
        "ext_system_spacing_m",
        "ext_blue_bonus",
        "ext_ring_min_m",
        "max_turn_deg",
    }
)
# Weights, tolerances and the realism threshold: zero switches a term or gate off, a negative value would reward what
# it penalises. Realism is an ideal over an actual cost, so it exceeds 1 for a line steeper than its target: no share.
NON_NEGATIVE_KEYS = frozenset(
    {
        "router_w_cross",
        "router_w_sketch",
        "router_w_back",
        "router_w_turn",
        "grade_below_w",
        "grade_uphill_base",
        "grade_uphill_slope",
        "grade_flat",
        "uphill_max_m",
        "ext_opposite_gap_m",
        "ext_parallel_gap_m",
        "ext_realism_min",
        "ext_typ_w0",
        "ext_typ_w1",
        "ext_score_runs",
        "ext_score_pylons",
    }
)
ORDERED_KEYS = (("corridor_min_m", "corridor_max_m"), ("ext_ring_min_m", "ext_ring_max_m"))
MAX_TURN_DEG: Final = 180.0
_DOMAIN_KEYS = POSITIVE_KEYS | NON_NEGATIVE_KEYS | COUNT_KEYS | UNIT_SHARE_KEYS | {k for p in ORDERED_KEYS for k in p}
_SPECIAL_KEYS = frozenset({"grade_uphill_limit", "escalation_factor"})  # their own domain checks in _calibration
if _DOMAIN_KEYS | _SPECIAL_KEYS != CALIBRATION_KEYS:
    msg = f"calibration keys without a domain: {sorted(CALIBRATION_KEYS - _DOMAIN_KEYS - _SPECIAL_KEYS)}"
    raise AssertionError(msg)


@dataclass(frozen=True)
class Meta:
    """Provenance of rules.json: the alpinfans version, build time and resort count."""

    alpinfans_version: str
    built_utc: str
    n_resorts: int


@dataclass(frozen=True)
class Rules:
    """Every learned or calibrated parameter, validated."""

    meta: Meta
    runs: Mapping[RunClass, RunRules]
    classify300: tuple[float, float, float, float]
    aspect_weight: Mapping[Compass, float]
    lifts: Mapping[LiftType, LiftRules]
    tram: TramRules
    topology: Topology
    hubs: HubRules
    names: NameRules
    calibration: Calibration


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
        terrain_band=_pair(v=r["terrain_band"], where=f"{where}.terrain_band"),
        min_length=_f(v=r["min_length"], where=f"{where}.min_length"),
        max_sinuosity=_f(v=r["max_sinuosity"], where=f"{where}.max_sinuosity"),
        n=_i(v=r["n"], where=f"{where}.n"),
    )
    # The grade term divides by the target and by cap100 - target, the cross term by cross_max - cross_ok.
    _need(ok=0 < out.target < out.cap100, where=where, rule="0 < target < cap100 required")
    _need(ok=out.cap300 > 0, where=f"{where}.cap300", rule="must be positive")
    _need(ok=0 <= out.cross_ok < out.cross_max, where=where, rule="0 <= cross_ok < cross_max required")
    _need(ok=out.terrain_band[0] >= 0, where=f"{where}.terrain_band", rule="steepness is non-negative")
    _need(ok=out.min_length > 0, where=f"{where}.min_length", rule="must be positive")
    _need(ok=out.max_sinuosity >= 1, where=f"{where}.max_sinuosity", rule="sinuosity is at least 1")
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
        raise ValueError(share)
    interval_v: Interval | None
    if interval is not None:
        interval_v = _interval(v=interval, where=f"{where}.interval")
    elif interval is None:
        interval_v = None
    else:
        raise ValueError(interval)
    typical, extreme = _ranges(r=r, where=where)
    out = LiftRules(
        length=typical.length,
        inclination=typical.inclination,
        vertical=typical.vertical,
        extreme=extreme,
        top_slope_max=_f(v=r["top_slope_max"], where=f"{where}.top_slope_max"),
        bottom_slope_max=_f(v=r["bottom_slope_max"], where=f"{where}.bottom_slope_max"),
        top_elev_max=_f(v=r["top_elev_max"], where=f"{where}.top_elev_max"),
        overshoot_max=_f(v=r["overshoot_max"], where=f"{where}.overshoot_max"),
        counter_max=_f(v=r["counter_max"], where=f"{where}.counter_max"),
        capacity=Pct5(**{k: _f(v=cap[k], where=f"{where}.capacity.{k}") for k in ("p1", "p10", "p50", "p90", "p99")}),
        occupancy=Pct3(**{k: _f(v=occ[k], where=f"{where}.occupancy.{k}") for k in ("p10", "p50", "p90")}),
        n=_i(v=r["n"], where=f"{where}.n"),
        share=share_v,
        interval=interval_v,
    )
    c, o = out.capacity, out.occupancy
    _ordered(values=(c.p1, c.p10, c.p50, c.p90, c.p99), where=f"{where}.capacity")
    _ordered(values=(o.p10, o.p50, o.p90), where=f"{where}.occupancy")
    _need(ok=out.top_slope_max > 0 and out.bottom_slope_max > 0, where=where, rule="station slope limits are positive")
    _need(ok=out.counter_max >= 0, where=f"{where}.counter_max", rule="a cumulative descent is non-negative")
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
    for k in UNIT_SHARE_KEYS:
        _need(ok=0 <= values[k] <= 1, where=f"calibration.{k}", rule="a share lies in [0, 1]")
    for lo, hi in ORDERED_KEYS:
        _need(ok=values[lo] < values[hi], where=f"calibration.{lo}", rule=f"must be below {hi}")
    _need(ok=cal.grade_uphill_limit < 0, where="calibration.grade_uphill_limit", rule="an uphill grade is negative")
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
    _need(ok=all(getattr(t, k) >= 0 for k in topo), where="topology", rule="distances and counts are non-negative")
    return h, t


NAMES_KEYS = frozenset({"facility_words", "facility_suffixes", "generics", "ordinal", "ordinal_first", "ordinal_names"})


def _name_words(*, v: Json, where: str) -> tuple[str, ...]:
    """A learned word list: distinct lower-case words of at least a word's letters, in sorted order."""
    out = tuple(_s(v=x, where=where) for x in json_arr(value=v, where=f"rules.json {where}"))
    ok = all(w.isalpha() and w == w.lower() and len(w) >= NAME_WORD_MIN_LETTERS for w in out)
    _need(ok=ok, where=where, rule="every entry is a lower-case word of at least two letters")
    _need(ok=list(out) == sorted(set(out)), where=where, rule="distinct words in sorted order")
    return out


def _word_table(*, v: Json, keys: tuple[str, ...], where: str) -> Mapping[str, tuple[str, ...]]:
    """Word lists per kind or group; a word belongs to at most one of them."""
    d = _obj(v=v, keys=frozenset(keys), where=where)
    out = {k: _name_words(v=d[k], where=f"{where}.{k}") for k in keys}
    flat = [w for ws in out.values() for w in ws]
    _need(ok=len(flat) == len(set(flat)), where=where, rule="a word belongs to one kind only")
    return MappingProxyType(out)


def _names(*, v: Json) -> NameRules:
    d = _obj(v=v, keys=NAMES_KEYS, where="names")
    counts = _obj(v=d["ordinal_names"], keys=frozenset(o.value for o in Ordinal), where="names.ordinal_names")
    form = _s(v=d["ordinal"], where="names.ordinal")
    _need(ok=form in {o.value for o in Ordinal}, where="names.ordinal", rule="an ordinal form of the table")
    out = NameRules(
        facility_words=_word_table(v=d["facility_words"], keys=NAME_KINDS, where="names.facility_words"),
        facility_suffixes=_word_table(v=d["facility_suffixes"], keys=NAME_GROUPS, where="names.facility_suffixes"),
        generics=_name_words(v=d["generics"], where="names.generics"),
        ordinal=Ordinal(form),
        ordinal_first=_i(v=d["ordinal_first"], where="names.ordinal_first"),
        ordinal_names=MappingProxyType(
            {o.value: _i(v=counts[o.value], where=f"names.ordinal_names.{o.value}") for o in Ordinal}
        ),
    )
    n = out.ordinal_names
    _need(ok=all(x >= 0 for x in n.values()), where="names.ordinal_names", rule="a count is non-negative")
    _need(ok=all(n[out.ordinal.value] >= x for x in n.values()), where="names.ordinal", rule="the more frequent form")
    _need(ok=out.ordinal_first >= 1, where="names.ordinal_first", rule="an ordinal number is at least 1")
    _need(ok=bool(out.generics), where="names.generics", rule="no generic names no place")
    taken = out.facility_word_set | set(out.suffixes_longest_first)
    _need(ok=not taken & set(out.generics), where="names.generics", rule="no generic is a facility word or suffix")
    return out


def load_rules(*, text: str) -> Rules:
    """Parse and validate rules.json: every key, type, mathematical domain and relationship between parameters.

    Any missing, extra or mistyped key, or a value outside its domain, is a ContractError.
    """
    d = _obj(v=load_json(text=text), keys=TOP_KEYS, where="$")
    runs = _runs(v=d["runs"])
    hubs, topology = _hubs_and_topology(hubs_v=d["hubs"], topo_v=d["topology"])
    return Rules(
        meta=_meta(v=d["meta"], runs=runs),
        runs=runs,
        classify300=_classify300(v=d["classify300"], runs=runs),
        aspect_weight=_aspect(v=d["aspect_weight"]),
        lifts=_lifts(v=d["lifts"]),
        tram=_tram(v=d["tram"]),
        topology=topology,
        hubs=hubs,
        names=_names(v=d["names"]),
        calibration=_calibration(v=d["calibration"], runs=runs),
    )


def count(*, value: float) -> int:
    """A calibrated count stored as a number; it must be a non-negative integer."""
    if value != math.floor(value) or value < 0:
        msg = f"calibrated count {value} is not a non-negative integer"
        raise ContractError(msg)
    return int(value)


def generated_share(*, rules: Rules, lift_type: LiftType) -> float:
    """The learned share of a generatable lift type among serious lifts; the surface lift has none."""
    share = rules.lifts[lift_type].share
    if share is None:
        msg = f"lift type {lift_type} has no learned share"
        raise ContractError(msg)
    return share
