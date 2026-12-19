#!/usr/bin/env python3
"""Ski-resort data lookups from the alpinfans explorer (OpenSkiMap / OpenStreetMap), the planner's only lift and run source.

Lookup commands:
  version                              current alpinfans data version (data-build freshness)
  resort "<name>" [--cc XX]            find an area by name substring (+ optional country)
  facts <area_id>                      one area: km by colour, longest run, vertical drop, operating lifts, elevation
  country <ISO2> [--min N] [--top N]   a country's areas ranked by groomed km
  combine <area_id> [<area_id>...]     sum groomed km across the areas of one lift-ticket domain
  lift <area_id> "<lift-name>"         every alpinfans field of the matching lift(s)

Planner commands (planner lift types, planner units):
  lifts <area_id>                      every lift: planner type, length, vertical, rise, capacity, occupancy, duration, speed
  runs <area_id>                       every run: class, length, drop, mean grade
  liftstats [ids...] [--cc XX --min N --top N]   per-planner-type percentiles over many areas (+ implied tram dwell)
  runstats  [ids...] [--cc XX --min N --top N]   per-class percentiles of run length, drop and mean grade

Every command fails fast: a bad id, country or network error prints a clear `ERROR: ...` to stderr and exits 2.
Lengths, elevations, capacity, occupancy and duration are alpinfans attributes as published (0 = unpublished = null); nothing is draped on a DEM here.
Editing rule: never edit this file by insertion; rewrite the whole file in one go so the constants stay at the top.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter

CACHE = os.path.join(tempfile.gettempdir(), "af_ski_cache")
os.makedirs(CACHE, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
AF = "https://explorer.alpinfans.com/"  # alpinfans explorer base (serves OpenSkiMap / OpenStreetMap)
GROOMED = ("novice", "easy", "intermediate", "advanced", "expert")  # green, blue, red, black, double-black
ROUTES = ("freeride", "extreme")  # ski routes / off-piste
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
# alpinfans lift type -> planner type, exactly as docs/ALGORITHM.md §8.1; anything else is reported as unmapped.
PLANNER_TYPE = {
    "drag_lift": "surface_lift",
    "t-bar": "surface_lift",
    "j-bar": "surface_lift",
    "platter": "surface_lift",
    "rope_tow": "surface_lift",
    "magic_carpet": "surface_lift",
    "chair_lift": "chairlift",
    "gondola": "gondola",
    "mixed_lift": "gondola",
    "cable_car": "aerial_tram",
    "funicular": "aerial_tram",
}
PLANNER_TYPES = ("surface_lift", "chairlift", "gondola", "aerial_tram")
PCTS = (1, 10, 50, 90, 99)
# areas.json row = [0 id,1 name,2 cc,3 region,4 lng,5 lat,6 kind,7 status,8 dh_km,9 nordic_km,10 lifts,11 emax,12 af,13 town]


class SkillError(Exception):
    """A clear, user-facing failure. main() prints it and exits non-zero; the tool never returns a silent null."""


def _get(url: str, name: str, ttl: int = 86400) -> bytes:
    p = os.path.join(CACHE, name)
    if os.path.exists(p) and os.path.getsize(p) > 0 and time.time() - os.path.getmtime(p) < ttl:
        return open(p, "rb").read()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        raise SkillError(f"HTTP {e.code} fetching {url}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise SkillError(f"cannot reach {url}: {getattr(e, 'reason', e)}") from e
    open(p, "wb").write(data)
    time.sleep(0.3)
    return data


def _version() -> dict:
    return json.loads(_get(AF + "data/version.json", "version.json", 3600))


def _ver() -> str:
    return _version()["data"]


def areas() -> list:
    return json.loads(_get(AF + _ver() + "areas.json", "areas.json"))


def area(aid: str) -> dict:
    try:
        raw = _get(AF + _ver() + f"area/{aid}.json", f"area_{aid}.json")
    except SkillError as e:
        raise SkillError(f'no alpinfans area with id "{aid}" ({e}); find ids with:  resort "<name>"') from e
    d = json.loads(raw)
    if "dh" not in d or "lifts" not in d:
        raise SkillError(f'area "{aid}" returned an unexpected shape (missing dh/lifts); the source format may have changed')
    return d


def _km(dh: dict, keys) -> float:
    return round(sum(dh.get(k, 0.0) for k in keys), 1)


def _pct(values: list[float], q: float) -> float:
    # linear-interpolation percentile (numpy's default), so the skill stays dependency-free
    s = sorted(values)
    pos = (len(s) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _dist(values: list[float], digits: int) -> dict | None:
    if not values:
        return None
    out = {f"p{q}": round(_pct(values, q), digits) for q in PCTS}
    out["n"] = len(values)
    return out


def _operating(d: dict) -> list[dict]:
    return [lf for lf in d["lifts"] if lf.get("status") == "operating"]


def _num(v, positive: bool) -> float | None:
    # alpinfans fields are external data: absent or non-numeric values are null, never guessed;
    # alpinfans writes 0 for an unpublished capacity/occupancy/duration, so those fields need positive=True
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v) if v > 0 or not positive else None


def lift_row(lf: dict) -> dict:
    """One lift in planner units; derived values only from present raw fields."""
    length = _num(lf.get("length"), positive=True)
    emin, emax = _num(lf.get("ele_min"), positive=False), _num(lf.get("ele_max"), positive=False)
    cap = _num(lf.get("capacity"), positive=True)
    occ = _num(lf.get("occupancy"), positive=True)
    dur = _num(lf.get("duration"), positive=True)
    vertical = emax - emin if emin is not None and emax is not None else None
    rise = 100 * vertical / length if vertical is not None and length else None
    speed = length / dur if length and dur else None
    # reversible tram: Q = 3600·n / (T + dwell)  =>  dwell = 3600·n / Q − T   (docs/ALGORITHM.md §8.5)
    dwell = 3600 * occ / cap - dur if lf.get("type") == "cable_car" and cap and occ and dur else None
    return {
        "name": lf.get("name"),
        "af_type": lf.get("type"),
        "planner_type": PLANNER_TYPE.get(lf.get("type"), "unmapped"),
        "length_m": length,
        "vertical_m": vertical,
        "rise_per_length_pct": round(rise, 1) if rise is not None else None,
        "capacity_pph": cap,
        "occupancy": occ,
        "duration_s": dur,
        "speed_m_s": round(speed, 2) if speed is not None else None,
        "tram_dwell_s": round(dwell, 1) if dwell is not None else None,
    }


def run_row(r: dict) -> dict:
    """One run in planner units; the mean grade is drop over alpinfans length."""
    length = _num(r.get("length"), positive=True)
    emin, emax = _num(r.get("ele_min"), positive=False), _num(r.get("ele_max"), positive=False)
    drop = emax - emin if emin is not None and emax is not None else None
    grade = 100 * drop / length if drop is not None and length else None
    return {
        "name": r.get("name"),
        "class": r.get("diff"),
        "length_m": length,
        "drop_m": drop,
        "mean_grade_pct": round(grade, 1) if grade is not None else None,
    }


def facts(aid: str) -> dict:
    d = area(aid)
    dh = d["dh"]
    lifts = d["lifts"]
    operating = _operating(d)
    nonoperating = dict(Counter(lf.get("status") for lf in lifts if lf.get("status") != "operating"))
    runs = d.get("runs", [])
    emin, emax = d.get("emin"), d.get("emax")
    longest = max(runs, key=lambda r: r.get("length", 0), default=None)
    return {
        "id": aid,
        "name": d.get("name"),
        "nearest_town": d.get("loc"),
        "green_novice": round(dh.get("novice", 0.0), 1),
        "blue_easy": round(dh.get("easy", 0.0), 1),
        "red_intermediate": round(dh.get("intermediate", 0.0), 1),
        "black_advanced_expert": round(dh.get("advanced", 0.0) + dh.get("expert", 0.0), 1),
        "blue_red_combined": _km(dh, ("easy", "intermediate")),
        "groomed_total": _km(dh, GROOMED),
        "ski_routes_freeride": _km(dh, ROUTES),
        "nordic": round(d.get("nordic", 0.0), 1),
        "longest_run": {"name": longest.get("name"), "km": round(longest.get("length", 0) / 1000, 1)}
        if longest
        else None,
        "lifts_operating": len(operating),
        "lift_types_operating": dict(Counter(lf.get("type") for lf in operating)),
        "lift_types_operating_planner": dict(Counter(PLANNER_TYPE.get(lf.get("type"), "unmapped") for lf in operating)),
        "lifts_nonoperating": nonoperating,
        "lift_length_total_km": round(sum(lf.get("length", 0) for lf in operating) / 1000, 1),
        "elev_min": emin,
        "elev_max": emax,
        "vertical_drop_m": (emax - emin) if (emin is not None and emax is not None) else None,
        "position_lng_lat": d.get("pt"),
        "bbox": d.get("bbox"),
    }


def _select_ids(args) -> list[str]:
    """Explicit ids win; otherwise the top areas of one country by groomed km."""
    if args.area_ids:
        return args.area_ids
    if not args.cc:
        raise SkillError("give area ids, or --cc <ISO2> [--min N] [--top N] to select a country's largest areas")
    rows = [r for r in areas() if r[2] == args.cc and r[7] == "operating" and isinstance(r[8], (int, float))]
    rows = sorted((r for r in rows if r[8] >= args.min), key=lambda r: -r[8])[: args.top]
    if not rows:
        raise SkillError(f'no operating areas in "{args.cc}" with >= {args.min} km groomed; lower --min')
    return [r[0] for r in rows]


def cmd_version(args):
    print(json.dumps(_version(), ensure_ascii=False, indent=2))


def cmd_resort(args):
    q = args.name.lower()
    matches = [
        r for r in areas() if q in (r[1] or "").lower() and (not args.cc or r[2] == args.cc) and r[7] == "operating"
    ]
    if not matches:
        where = f" in country {args.cc}" if args.cc else ""
        raise SkillError(f'no operating area matching "{args.name}"{where}; try a shorter name or drop --cc')
    for r in matches:
        print(f"  {r[8]:7.1f} km  lifts={r[10]:>3}  top={r[11]}m  {r[2]}  id={r[0]}  {r[1]}")


def cmd_facts(args):
    print(json.dumps(facts(args.area_id), ensure_ascii=False, indent=2))


def cmd_country(args):
    in_cc = [r for r in areas() if r[2] == args.cc and r[7] == "operating" and isinstance(r[8], (int, float))]
    if not in_cc:
        raise SkillError(f'no operating areas for country code "{args.cc}"; use an ISO2 code like AT, CH, IT, FR, DE')
    rows = sorted((r for r in in_cc if r[8] >= args.min), key=lambda r: -r[8])
    if not rows:
        raise SkillError(f'country "{args.cc}" has {len(in_cc)} areas, but none with >= {args.min} km groomed; lower --min')
    for r in rows[: args.top]:
        print(f"  {r[8]:7.1f} km  lifts={r[10]:>3}  top={r[11]}m  id={r[0]}  {r[1]}")
    print(f"  ({len(rows)} areas in {args.cc} with >= {args.min} km groomed)")


def cmd_combine(args):
    resolved = [facts(aid) for aid in args.area_ids]  # resolve all first: a bad id fails before any output
    total = round(sum(f["groomed_total"] for f in resolved), 1)
    print("one lift-ticket domain, summed from its alpinfans/OpenSkiMap areas:")
    for f in resolved:
        print(f"  + {f['name'][:44]:44} {f['groomed_total']:7.1f} km groomed")
    print(f"  = {total} km groomed")


def cmd_lift(args):
    hits = [lf for lf in area(args.area_id)["lifts"] if args.name.lower() in (lf.get("name") or "").lower()]
    if not hits:
        raise SkillError(f'no lift matching "{args.name}" in area {args.area_id}; list them with:  lifts {args.area_id}')
    for lf in hits:
        print(json.dumps({**{k: lf.get(k) for k in LIFT_KEYS}, **lift_row(lf)}, ensure_ascii=False))


def cmd_lifts(args):
    rows = [lift_row(lf) for lf in _operating(area(args.area_id))]
    for row in sorted(rows, key=lambda r: (r["planner_type"], -(r["length_m"] or 0))):
        print(json.dumps(row, ensure_ascii=False))
    print(f"  ({len(rows)} operating lifts; {dict(Counter(r['planner_type'] for r in rows))})")


def cmd_runs(args):
    rows = [run_row(r) for r in area(args.area_id).get("runs", [])]
    for row in sorted(rows, key=lambda r: (str(r["class"]), -(r["length_m"] or 0))):
        print(json.dumps(row, ensure_ascii=False))
    print(f"  ({len(rows)} runs; {dict(Counter(r['class'] for r in rows))})")


def cmd_liftstats(args):
    ids = _select_ids(args)
    rows = [lift_row(lf) for aid in ids for lf in _operating(area(aid))]
    out = {"areas": len(ids), "unmapped_types": dict(Counter(r["af_type"] for r in rows if r["planner_type"] == "unmapped"))}
    for t in PLANNER_TYPES:
        sel = [r for r in rows if r["planner_type"] == t]
        out[t] = {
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
    out["aerial_tram"]["tram_dwell_s"] = _dist(trams, 1)
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_runstats(args):
    ids = _select_ids(args)
    rows = [run_row(r) for aid in ids for r in area(aid).get("runs", [])]
    out = {"areas": len(ids)}
    for c in (*GROOMED, *ROUTES):
        sel = [r for r in rows if r["class"] == c]
        out[c] = {
            key: _dist([r[key] for r in sel if r[key] is not None], digits)
            for key, digits in (("length_m", 0), ("drop_m", 0), ("mean_grade_pct", 1))
        }
    print(json.dumps(out, ensure_ascii=False, indent=2))


def _add_selection(s) -> None:
    s.add_argument("area_ids", nargs="*")
    s.add_argument("--cc")
    s.add_argument("--min", type=float, default=0.0)
    s.add_argument("--top", type=int, default=20)


def main():
    p = argparse.ArgumentParser(description="alpinfans ski-resort data lookups")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("version")
    s.set_defaults(fn=cmd_version)
    s = sub.add_parser("resort")
    s.add_argument("name")
    s.add_argument("--cc")
    s.set_defaults(fn=cmd_resort)
    s = sub.add_parser("facts")
    s.add_argument("area_id")
    s.set_defaults(fn=cmd_facts)
    s = sub.add_parser("country")
    s.add_argument("cc")
    s.add_argument("--min", type=float, default=0.0)
    s.add_argument("--top", type=int, default=50)
    s.set_defaults(fn=cmd_country)
    s = sub.add_parser("combine")
    s.add_argument("area_ids", nargs="+")
    s.set_defaults(fn=cmd_combine)
    s = sub.add_parser("lift")
    s.add_argument("area_id")
    s.add_argument("name")
    s.set_defaults(fn=cmd_lift)
    s = sub.add_parser("lifts")
    s.add_argument("area_id")
    s.set_defaults(fn=cmd_lifts)
    s = sub.add_parser("runs")
    s.add_argument("area_id")
    s.set_defaults(fn=cmd_runs)
    s = sub.add_parser("liftstats")
    _add_selection(s)
    s.set_defaults(fn=cmd_liftstats)
    s = sub.add_parser("runstats")
    _add_selection(s)
    s.set_defaults(fn=cmd_runstats)
    a = p.parse_args()
    try:
        a.fn(a)
    except SkillError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
    except (json.JSONDecodeError, KeyError, IndexError) as e:
        print(f"ERROR: unexpected data shape from the source ({e!r}); the upstream format may have changed", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
