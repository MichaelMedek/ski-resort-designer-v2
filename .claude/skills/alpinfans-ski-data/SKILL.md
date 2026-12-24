---
name: alpinfans-ski-data
description: >-
  Factual ski-resort data from the alpinfans explorer (OpenSkiMap / OpenStreetMap), the planner's only lift and run source.
  Gives map-measured piste kilometres by difficulty, ski routes, lifts, longest run, vertical drop, elevation and map position for any resort, plus planner-oriented tables and distributions: every lift mapped to its planner type with length, vertical, rise, capacity, occupancy, duration, speed and implied aerial-tram dwell, every run with class, length, drop and mean grade, and per-type or per-class percentiles over many resorts.
  Use for questions such as a resort's km of piste, number or type of lifts, vertical drop, biggest resorts in a country, summing one lift-ticket domain, one lift's attributes, and for sanity-checking learned ranges in rules.json (lift capacity, occupancy, speed, tram dwell, run length and grade).
  Triggers include "how many km of piste", "number of lifts", "vertical drop", "biggest resorts in <country>", "lift capacity", "occupancy", "typical chairlift length", "tram dwell", "check rules.json", "alpinfans data version".
---

# alpinfans ski-resort data

Look up factual ski-resort data from the alpinfans explorer, which serves OpenSkiMap / OpenStreetMap data and is the planner's one and only lift and run source.
All commands run from the repository root as `.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py <command> ...`, since the script takes the lift-type table, its exclusions and the lift types from the installed `skicore` package.
They fail fast: a bad id, country, unknown lift type, unexpected field or network error prints a clear `ERROR: ...` to stderr and exits 2, never a confusing null.
Each run resolves the current data version once and reads every file of that one version; the script keeps no cache.

## Endpoints

Discover the current build, then read JSON; everything is CORS-open for `alpinfans.com` only and needs no auth from a script.

```
GET https://explorer.alpinfans.com/data/version.json      -> {"v":..., "skimap":"tiles/skimap-<v>.pmtiles", "data":"data/<v>/"}
GET https://explorer.alpinfans.com/data/<v>/areas.json     -> index of every resort worldwide
GET https://explorer.alpinfans.com/data/<v>/area/<id>.json -> one resort in full (statistics, lifts, runs; no coordinates)
```

Geometry (coordinates) is only in the skimap PMTiles; the planner's dataset is extracted from it by `scripts/build_data`, so use this skill for attributes and statistics, not geometry.

Each `areas.json` row is a 14-tuple:
`[0 id, 1 name, 2 country(ISO2), 3 region, 4 lng, 5 lat, 6 kind, 7 status, 8 downhill_km, 9 nordic_km, 10 lifts, 11 top_elev_m, 12 af_flag, 13 nearest_town]`

The `area/<id>.json` fields are:
- `dh` is downhill piste km by difficulty `{novice, easy, intermediate, advanced, expert, freeride, other}`, and its sum equals field 8.
- `nordic` is cross-country km.
- `runs` is `[{name, diff, length(metres), ele_min, ele_max}]`, holding grouped and de-duplicated runs.
- `lifts` is `[{name, type, status, length, ele_min, ele_max, capacity, duration, occupancy, bubble, heating, sections}]`; `type` is one of chair_lift, gondola, mixed_lift, cable_car, funicular, platter, t-bar, j-bar, drag_lift, magic_carpet, rope_tow, railway.
- `emin`, `emax`, `bbox`=[minlng,minlat,maxlng,maxlat], `pt`=[lng,lat], `loc` (nearest town), `websites`, `wikidata`.

## Data rules

The planner folds the five grades into its three classes, `novice` and `easy` blue, `intermediate` red, `advanced` and `expert` black, and `facts` reports the km per class with this fold, taken from the planner's own table.
Groomed km is the sum of `dh` over novice…expert, and it excludes `freeride`, `extreme` and `other`, which are ski routes, off-piste and unclassified.
The `dh` sums are OpenSkiMap's published, de-duplicated lengths, so trust them and do not recompute by default.
If you ever recompute from raw geometry, count LineString and MultiLineString only and exclude Polygon features, because snow parks and open fields mapped as areas contribute a meaningless perimeter that roughly doubles the total.
Count lifts operating-only: `area.lifts` includes abandoned and disused entries (each carries a `status`), so count `status == "operating"` and report the rest separately.
alpinfans writes `0` for an unpublished `capacity`, `occupancy` or `duration`; the script treats those zeros as null so they never pull a percentile down.
A lift-ticket domain may be several areas, so sum them with `combine`; identify an area by its id, since names repeat and are multilingual.
An area can exist with 0 mapped km when the real pistes are untagged in OpenStreetMap; report it as 0 and flag it, and do not swap in a different nearby area.
A single area's `bbox` can span two countries for a cross-border domain.

## Planner lift types

The script maps alpinfans types with the planner's own lift-type table, imported from `skicore`, so the two never drift; `types` prints it together with the documented exclusions (railways and children's lifts).
A lift of an excluded type gets the planner type `excluded` and is counted apart in `liftstats`; any other unknown type stops the command with an error.

## Lookup commands

```
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py version                                          # current data version (data-build freshness)
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py types                                            # the planner's lift-type table and its exclusions
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py resort "<name>" [--cc AT]                        # find an area + its id
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py facts <area_id>                                  # km by colour, longest run, vertical drop, operating lifts (also by planner lift type), elevation, position
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py country <ISO2> --min 50                          # a country's areas ranked by groomed km
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py combine <id1> <id2> ...                          # sum the areas of one lift-ticket domain
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py lift <area_id> "<lift-name>"                     # every raw field of the matching lift(s) plus its planner row
```

## Planner commands

These turn alpinfans attributes into the units the planner uses, for checking learned values in `rules.json` and for designing realistic lifts and runs.

```
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py lifts <area_id>                                  # every operating lift, one JSON row each
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py runs <area_id>                                   # every run, one JSON row each
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py liftstats <id1> <id2> ...                        # per-planner-type percentiles over the given areas
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py liftstats --cc CH --min 80 --top 8               # ... or over a country's largest areas
.venv/bin/python .claude/skills/alpinfans-ski-data/scripts/af_query.py runstats  <id1> ... | --cc AT --min 50 --top 20  # per-class percentiles of runs
```

A **lift row** has `planner_type`, `length_m`, `vertical_m` (`ele_max − ele_min`), `rise_per_length_pct` (`100 · vertical / length`), `capacity_pph`, `occupancy`, `duration_s`, `speed_m_s` (`length / duration`) and, for aerial trams, `tram_dwell_s`.
The dwell inverts the reversible-tram capacity formula `Q = 3600 · n / (T + dwell)` of the planner, giving `dwell = 3600 · occupancy / capacity − duration`, so it can be compared with the learned dwell in `rules.json`.
A **run row** has `class` (alpinfans `diff`), `length_m`, `drop_m` and `mean_grade_pct` (`100 · drop / length`).
`liftstats` and `runstats` print p1 / p10 / p50 / p90 / p99 and `n` per field, matching the percentiles stored in `rules.json`.

These are published attributes, not DEM-draped measurements: `rules.json` is learned from geometry draped on EuroDEM, so expect the same order of magnitude, not identical values.

## Not covered

Geometry, prices, opening dates, operating status, live snow or weather, and any source other than alpinfans are out of scope.
