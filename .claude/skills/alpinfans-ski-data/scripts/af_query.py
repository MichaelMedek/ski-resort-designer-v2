#!/usr/bin/env python3
"""Ski-resort lookups from alpinfans (OpenSkiMap / OpenStreetMap), the planner's only lift and run source; see --help.

Run it with the repo's .venv: the lift-type table, its exclusions and the lift types are skicore's own, never a copy.
Editing rule: never edit this file by insertion; rewrite the whole file in one go so the constants stay at the top.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from functools import cache
from typing import Any

from skicore.areas import mapped_lift_type
from skicore.constants import (
    ALPINFANS_DIFFICULTY,
    ALPINFANS_EXCLUDED_LIFT_TYPES,
    ALPINFANS_LIFT_TYPE,
    IMPORT_STATUS,
    THREE_S_FROM,
    THREE_S_LEAST_PLACES,
)
from skicore.kinds import LiftType, RunClass

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
AF = "https://explorer.alpinfans.com/"  # alpinfans explorer base (serves OpenSkiMap / OpenStreetMap)
GROOMED = tuple(ALPINFANS_DIFFICULTY)  # novice, easy, intermediate, advanced, expert, folded into the planner's classes
ROUTES = ("freeride", "extreme")  # ski routes / off-piste
DH_KEYS = frozenset({*GROOMED, *ROUTES, "other"})  # alpinfans omits a difficulty with 0 km from `dh`
EXCLUDED = "excluded"  # the planner type of a documented exclusion
LIFT_KEYS = (
    "name",
    "type",
    "status",
    "length",
    "ele_min",
    "ele_max",
    "capacity",
    "duration",
    "occupancy",
    "bubble",
    "heating",
    "sections",
)
PCTS = (1, 10, 50, 90, 99)
EPILOG = """\
Every command reads one data revision, resolved once per run, and keeps no cache. Every command fails fast: a bad id,
country, unknown lift type, unexpected field or network error prints a clear `ERROR: ...` to stderr and exits 2.
Lengths, elevations, capacity, occupancy and duration are alpinfans attributes as published (0 = unpublished = null);
nothing is draped on a DEM here."""
# areas.json row = [0 id,1 name,2 cc,3 region,4 lng,5 lat,6 kind,7 status,8 dh_km,9 nordic_km,10 lifts,11 emax,12 af,13 town]


class SkillError(Exception):
    """A clear, user-facing failure. main() prints it and exits non-zero; the tool never returns a silent null."""


def _fetch(url: str) -> bytes:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
            data: bytes = r.read()
    except urllib.error.HTTPError as e:
        raise SkillError(f"HTTP {e.code} fetching {url}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise SkillError(f"cannot reach {url}: {e}") from e
    time.sleep(0.3)  # politeness towards the explorer between requests
    return data


@cache
def _version() -> dict[str, Any]:
    """The one data revision of this run: every later read is under its `data` prefix, so answers never mix builds."""
    return json.loads(_fetch(AF + "data/version.json"))


@cache
def areas() -> list[list[Any]]:
    return json.loads(_fetch(AF + _version()["data"] + "areas.json"))


@cache
def area(aid: str) -> dict[str, Any]:
    try:
        raw = _fetch(AF + _version()["data"] + f"area/{aid}.json")
    except SkillError as e:
        raise SkillError(f'no alpinfans area with id "{aid}" ({e}); find ids with:  resort "<name>"') from e
    d: dict[str, Any] = json.loads(raw)
    unknown = set(d["dh"]) - DH_KEYS
    if unknown:
        raise SkillError(f'area "{aid}" has unknown difficulties {sorted(unknown)}; the source format changed')
    return d


def planner_type(af_type: str, occupancy: float) -> str:
    """The planner type of an alpinfans lift by the planner's own import mapping, a gondola of large cabins a 3S lift,
    `excluded` for a documented exclusion; any other type is an error."""
    if af_type in ALPINFANS_LIFT_TYPE:
        return mapped_lift_type(af_type=af_type, occupancy=occupancy).value
    elif af_type in ALPINFANS_EXCLUDED_LIFT_TYPES:
        return EXCLUDED
    elif af_type not in ALPINFANS_LIFT_TYPE and af_type not in ALPINFANS_EXCLUDED_LIFT_TYPES:
        raise SkillError(f'unknown alpinfans lift type "{af_type}": neither in the lift-type table nor an exclusion')
    else:
        msg = "unreachable: a lift type is mapped, excluded or unknown"
        raise ValueError(msg)


def _dh_km(dh: dict[str, float], key: str) -> float:
    if key in dh:
        return float(dh[key])
    elif key not in dh:
        return 0.0  # alpinfans omits a difficulty with 0 km
    else:
        msg = "unreachable: a difficulty is in dh or not"
        raise ValueError(msg)


def _km(dh: dict[str, float], keys: tuple[str, ...]) -> float:
    return round(sum(_dh_km(dh, k) for k in keys), 1)


def _pct(values: list[float], q: float) -> float:
    # linear-interpolation percentile (numpy's default), so the skill stays dependency-free
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _dist(values: list[float], digits: int) -> dict[str, float] | None:
    if not values:
        return None
    elif values:
        out = {f"p{q}": round(_pct(values, q), digits) for q in PCTS}
        out["n"] = len(values)
        return out
    else:
        msg = "unreachable: a list is empty or not"
        raise ValueError(msg)


def _operating(d: dict[str, Any]) -> list[dict[str, Any]]:
    return [lf for lf in d["lifts"] if lf["status"] in IMPORT_STATUS]


def published_number(value: object, *, positive: bool, what: str) -> float | None:
    """A published number; null is unpublished, and so is alpinfans' 0 for a capacity, occupancy, duration or length."""
    if value is None:
        return None
    elif isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise SkillError(f"{what} is {value!r}, not a finite number; the source format changed")
    elif positive and value < 0:
        raise SkillError(f"{what} is {value!r}, a negative measurement; the source format changed")
    elif positive and value == 0:
        return None
    elif not positive or value > 0:
        return float(value)
    else:
        msg = "unreachable: a number is unpublished or published"
        raise ValueError(msg)


def _minus(hi: float | None, lo: float | None) -> float | None:
    if hi is None or lo is None:
        return None
    elif hi is not None and lo is not None:
        return hi - lo
    else:
        msg = "unreachable: both values are published or not"
        raise ValueError(msg)


def _ratio(num: float | None, den: float | None, *, scale: float, digits: int) -> float | None:
    if num is None or den is None:
        return None
    elif num is not None and den is not None:
        return round(scale * num / den, digits)
    else:
        msg = "unreachable: both values are published or not"
        raise ValueError(msg)


def _tram_dwell(ptype: str, cap: float | None, occ: float | None, dur: float | None) -> float | None:
    # reversible tram: Q = 3600·n / (T + dwell)  =>  dwell = 3600·n / Q − T
    if ptype != LiftType.AERIAL_TRAM or cap is None or occ is None or dur is None:
        return None
    elif ptype == LiftType.AERIAL_TRAM and cap is not None and occ is not None and dur is not None:
        return round(3600 * occ / cap - dur, 1)
    else:
        msg = "unreachable: a lift is a tram with published attributes or not"
        raise ValueError(msg)


def _by_length(length: float | None) -> float:
    """Sort key: the longest first, an unpublished length last."""
    if length is None:
        return math.inf
    elif length is not None:
        return -length
    else:
        msg = "unreachable: a length is published or not"
        raise ValueError(msg)


def lift_row(lf: dict[str, Any]) -> dict[str, Any]:
    """One lift in planner units; derived values only from published raw fields."""
    where = f'lift "{lf["name"]}"'
    length = published_number(lf["length"], positive=True, what=f"{where} length")
    emin = published_number(lf["ele_min"], positive=False, what=f"{where} ele_min")
    emax = published_number(lf["ele_max"], positive=False, what=f"{where} ele_max")
    cap = published_number(lf["capacity"], positive=True, what=f"{where} capacity")
    occ = published_number(lf["occupancy"], positive=True, what=f"{where} occupancy")
    dur = published_number(lf["duration"], positive=True, what=f"{where} duration")
    ptype = planner_type(lf["type"], lf["occupancy"])
    vertical = _minus(emax, emin)
    return {
        "name": lf["name"],
        "af_type": lf["type"],
        "planner_type": ptype,
        "length_m": length,
        "vertical_m": vertical,
        "rise_per_length_pct": _ratio(vertical, length, scale=100, digits=1),
        "capacity_pph": cap,
        "occupancy": occ,
        "duration_s": dur,
        "speed_m_s": _ratio(length, dur, scale=1, digits=2),
        "tram_dwell_s": _tram_dwell(ptype, cap, occ, dur),
    }


def run_row(r: dict[str, Any]) -> dict[str, Any]:
    """One run in planner units; the mean grade is drop over alpinfans length."""
    where = f'run "{r["name"]}"'
    length = published_number(r["length"], positive=True, what=f"{where} length")
    drop = _minus(
        published_number(r["ele_max"], positive=False, what=f"{where} ele_max"),
        published_number(r["ele_min"], positive=False, what=f"{where} ele_min"),
    )
    return {
        "name": r["name"],
        "class": r["diff"],
        "length_m": length,
        "drop_m": drop,
        "mean_grade_pct": _ratio(drop, length, scale=100, digits=1),
    }


def _longest(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not runs:
        return None
    elif runs:
        top = max(runs, key=lambda r: r["length"])
        return {"name": top["name"], "km": round(top["length"] / 1000, 1)}
    else:
        msg = "unreachable: an area has runs or not"
        raise ValueError(msg)


def _grades(run_class: RunClass) -> tuple[str, ...]:
    """The alpinfans grades the planner folds into one class, from its own table."""
    return tuple(grade for grade, folded in ALPINFANS_DIFFICULTY.items() if folded == run_class)


def facts(aid: str) -> dict[str, Any]:
    d = area(aid)
    dh = d["dh"]
    operating = _operating(d)
    nonoperating = dict(Counter(lf["status"] for lf in d["lifts"] if lf["status"] not in IMPORT_STATUS))
    return {
        "id": aid,
        "name": d["name"],
        "nearest_town": d["loc"],
        "blue_novice_easy": _km(dh, _grades(RunClass.BLUE)),
        "red_intermediate": _km(dh, _grades(RunClass.RED)),
        "black_advanced_expert": _km(dh, _grades(RunClass.BLACK)),
        "groomed_total": _km(dh, GROOMED),
        "ski_routes_freeride": _km(dh, ROUTES),
        "nordic": round(d["nordic"], 1),
        "longest_run": _longest(d["runs"]),
        "lifts_operating": len(operating),
        "lift_types_operating": dict(Counter(lf["type"] for lf in operating)),
        "lift_types_operating_planner": dict(Counter(planner_type(lf["type"], lf["occupancy"]) for lf in operating)),
        "lifts_nonoperating": nonoperating,
        "lift_length_total_km": round(sum(lf["length"] for lf in operating) / 1000, 1),
        "elev_min": d["emin"],
        "elev_max": d["emax"],
        "vertical_drop_m": _minus(d["emax"], d["emin"]),
        "position_lng_lat": d["pt"],
        "bbox": d["bbox"],
    }


def _country_rows(cc: str, minimum: float) -> list[list[Any]]:
    """A country's operating areas with at least `minimum` groomed km, largest first."""
    rows = [r for r in areas() if r[2] == cc and r[7] == "operating"]
    return sorted((r for r in rows if r[8] >= minimum), key=lambda r: -r[8])


def _select_ids(args: argparse.Namespace) -> list[str]:
    """Explicit ids win; otherwise the top areas of one country by groomed km."""
    if args.area_ids:
        return list(args.area_ids)
    elif not args.cc:
        raise SkillError("give area ids, or --cc <ISO2> [--min N] [--top N] to select a country's largest areas")
    elif args.cc:
        rows = _country_rows(args.cc, args.min)[: args.top]
        if not rows:
            raise SkillError(f'no operating areas in "{args.cc}" with >= {args.min} km groomed; lower --min')
        return [r[0] for r in rows]
    else:
        msg = "unreachable: a selection has ids or a country or neither"
        raise ValueError(msg)


def cmd_version(args: argparse.Namespace) -> None:
    print(json.dumps(_version(), ensure_ascii=False, indent=2))


def cmd_types(args: argparse.Namespace) -> None:
    table = {t.value: sorted(k for k, v in ALPINFANS_LIFT_TYPE.items() if v == t) for t in LiftType}
    table[LiftType.THREE_S.value] = [f"{THREE_S_FROM} of at least {THREE_S_LEAST_PLACES:g} places"]
    print(json.dumps({**table, EXCLUDED: sorted(ALPINFANS_EXCLUDED_LIFT_TYPES)}, ensure_ascii=False, indent=2))


def cmd_resort(args: argparse.Namespace) -> None:
    q = args.name.lower()
    matches = [r for r in areas() if q in r[1].lower() and r[7] == "operating" and (not args.cc or r[2] == args.cc)]
    if not matches:
        raise SkillError(f'no operating area matching "{args.name}" (country filter: {args.cc}); try a shorter name')
    for r in matches:
        print(f"  {r[8]:7.1f} km  lifts={r[10]:>3}  top={r[11]}m  {r[2]}  id={r[0]}  {r[1]}")


def cmd_facts(args: argparse.Namespace) -> None:
    print(json.dumps(facts(args.area_id), ensure_ascii=False, indent=2))


def cmd_country(args: argparse.Namespace) -> None:
    in_cc = _country_rows(args.cc, -math.inf)
    if not in_cc:
        raise SkillError(f'no operating areas for country code "{args.cc}"; use an ISO2 code like AT, CH, IT, FR, DE')
    rows = _country_rows(args.cc, args.min)
    if not rows:
        raise SkillError(
            f'country "{args.cc}" has {len(in_cc)} areas, but none with >= {args.min} km groomed; lower --min'
        )
    for r in rows[: args.top]:
        print(f"  {r[8]:7.1f} km  lifts={r[10]:>3}  top={r[11]}m  id={r[0]}  {r[1]}")
    print(f"  ({len(rows)} areas in {args.cc} with >= {args.min} km groomed)")


def cmd_combine(args: argparse.Namespace) -> None:
    resolved = [facts(aid) for aid in args.area_ids]  # resolve all first: a bad id fails before any output
    total = round(sum(f["groomed_total"] for f in resolved), 1)
    print("one lift-ticket domain, summed from its alpinfans/OpenSkiMap areas:")
    for f in resolved:
        print(f"  + {f['name'][:44]:44} {f['groomed_total']:7.1f} km groomed")
    print(f"  = {total} km groomed")


def cmd_lift(args: argparse.Namespace) -> None:
    hits = [lf for lf in area(args.area_id)["lifts"] if args.name.lower() in lf["name"].lower()]
    if not hits:
        raise SkillError(
            f'no lift matching "{args.name}" in area {args.area_id}; list them with:  lifts {args.area_id}'
        )
    for lf in hits:
        print(json.dumps({**{k: lf[k] for k in LIFT_KEYS}, **lift_row(lf)}, ensure_ascii=False))


def cmd_lifts(args: argparse.Namespace) -> None:
    rows = [lift_row(lf) for lf in _operating(area(args.area_id))]
    for row in sorted(rows, key=lambda r: (r["planner_type"], _by_length(r["length_m"]))):
        print(json.dumps(row, ensure_ascii=False))
    print(f"  ({len(rows)} operating lifts; {dict(Counter(r['planner_type'] for r in rows))})")


def cmd_runs(args: argparse.Namespace) -> None:
    rows = [run_row(r) for r in area(args.area_id)["runs"]]
    for row in sorted(rows, key=lambda r: (r["class"], _by_length(r["length_m"]))):
        print(json.dumps(row, ensure_ascii=False))
    print(f"  ({len(rows)} runs; {dict(Counter(r['class'] for r in rows))})")


def cmd_liftstats(args: argparse.Namespace) -> None:
    ids = _select_ids(args)
    rows = [lift_row(lf) for aid in ids for lf in _operating(area(aid))]
    out: dict[str, Any] = {
        "areas": len(ids),
        "excluded_types": dict(Counter(r["af_type"] for r in rows if r["planner_type"] == EXCLUDED)),
    }
    for t in LiftType:
        sel = [r for r in rows if r["planner_type"] == t]
        out[t.value] = {
            key: _dist([r[key] for r in sel if r[key] is not None], digits)
            for key, digits in (
                ("length_m", 0),
                ("vertical_m", 0),
                ("rise_per_length_pct", 1),
                ("capacity_pph", 0),
                ("occupancy", 0),
                ("speed_m_s", 2),
            )
        }
    trams = [r["tram_dwell_s"] for r in rows if r["tram_dwell_s"] is not None]
    out[LiftType.AERIAL_TRAM.value]["tram_dwell_s"] = _dist(trams, 1)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_runstats(args: argparse.Namespace) -> None:
    ids = _select_ids(args)
    rows = [run_row(r) for aid in ids for r in area(aid)["runs"]]
    out: dict[str, Any] = {"areas": len(ids)}
    for c in (*GROOMED, *ROUTES):
        sel = [r for r in rows if r["class"] == c]
        out[c] = {
            key: _dist([r[key] for r in sel if r[key] is not None], digits)
            for key, digits in (("length_m", 0), ("drop_m", 0), ("mean_grade_pct", 1))
        }
    print(json.dumps(out, ensure_ascii=False, indent=2))


def _add_selection(s: argparse.ArgumentParser) -> None:
    s.add_argument("area_ids", nargs="*", help="the areas; without any, a country's areas by --cc, --min and --top")
    s.add_argument("--cc", help="ISO2 country code")
    s.add_argument("--min", type=float, default=0.0, help="least groomed km of an area (default 0)")
    s.add_argument("--top", type=int, default=20, help="the largest N areas (default 20)")


def main() -> None:
    p = argparse.ArgumentParser(
        description="alpinfans ski-resort data lookups; the planner commands use planner lift types and units.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("version", help="current alpinfans data version (data-build freshness)")
    s.set_defaults(fn=cmd_version)
    s = sub.add_parser("types", help="the planner's alpinfans lift-type table and its documented exclusions")
    s.set_defaults(fn=cmd_types)
    s = sub.add_parser("resort", help='find an area by name substring: resort "<name>" [--cc XX]')
    s.add_argument("name")
    s.add_argument("--cc", help="ISO2 country code")
    s.set_defaults(fn=cmd_resort)
    s = sub.add_parser("facts", help="one area: km by colour, longest run, vertical drop, operating lifts, elevation")
    s.add_argument("area_id")
    s.set_defaults(fn=cmd_facts)
    s = sub.add_parser("country", help="a country's areas ranked by groomed km: country <ISO2> [--min N] [--top N]")
    s.add_argument("cc")
    s.add_argument("--min", type=float, default=0.0, help="least groomed km of an area (default 0)")
    s.add_argument("--top", type=int, default=50, help="the largest N areas (default 50)")
    s.set_defaults(fn=cmd_country)
    s = sub.add_parser("combine", help="sum groomed km across the areas of one lift-ticket domain")
    s.add_argument("area_ids", nargs="+")
    s.set_defaults(fn=cmd_combine)
    s = sub.add_parser("lift", help='every alpinfans field of the matching lift(s): lift <area_id> "<lift-name>"')
    s.add_argument("area_id")
    s.add_argument("name")
    s.set_defaults(fn=cmd_lift)
    s = sub.add_parser(
        "lifts", help="every lift: planner type, length, vertical, rise, capacity, occupancy, duration, speed"
    )
    s.add_argument("area_id")
    s.set_defaults(fn=cmd_lifts)
    s = sub.add_parser("runs", help="every run: class, length, drop, mean grade")
    s.add_argument("area_id")
    s.set_defaults(fn=cmd_runs)
    s = sub.add_parser("liftstats", help="per-planner-type percentiles over many areas (+ implied tram dwell)")
    _add_selection(s)
    s.set_defaults(fn=cmd_liftstats)
    s = sub.add_parser("runstats", help="per-class percentiles of run length, drop and mean grade")
    _add_selection(s)
    s.set_defaults(fn=cmd_runstats)
    a = p.parse_args()
    try:
        a.fn(a)
    except SkillError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
        print(
            f"ERROR: unexpected data shape from the source ({e!r}); the upstream format may have changed",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
