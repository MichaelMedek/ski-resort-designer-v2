# CLAUDE.md

Guidance for AI agents working in this repo.
The rules below are **non-negotiable** review gates, not suggestions; they exist because violations recur.

## What this repo is

A static, browser-only ski-resort designer on real Alpine terrain, served from GitHub Pages with no build step and no backend.
The planner core is a pure numpy/scipy Python package that runs unchanged in CPython (learning, tests) and in Pyodide inside a module Web Worker (the app).

Sources of truth, in this order:

1. [documentation/DETAILS_UI.md](documentation/DETAILS_UI.md): what the user can do, bounded by the product rules below.
2. [documentation/ALGORITHM.md](documentation/ALGORITHM.md): every formula, constant and its provenance. It is **pure theoretical mathematics**: models, formulas, definitions, constants with provenance tags, and validation metrics and results. It NEVER mentions code, files, modules, functions, libraries, data formats, hosting, caching, workers, rendering, UI, run times or any other architecture or implementation detail; those belong in code and CLAUDE.md.
3. `rules.json`: every learned or free parameter as data. Code reads parameters from here and never hard-codes them.

Repository layout:

| Path | Owns |
|---|---|
| `src/skicore/` | Installable planner package: geo, terrain (EuroDEM), runs, lifts, graph, capacity, propose, api. numpy + scipy only. |
| `docs/` | Static app: `index.html`, CSS, ES modules, the worker, the JS EuroDEM reader, vendored runtime, `.nojekyll`. GitHub Pages serves this folder from `main` as is. |
| `documentation/` | README companions: the user guide, the algorithm theory and their images. |
| `scripts/` | Standalone laptop tools: `build_data`, `learn`, `backtest`, `hub_audit`. Never shipped, never scheduled. |
| `tests/` | pytest (package, contracts, backtest regression) and `node --test` / Playwright (web). |
| `rules.json` | Learned and theory-derived parameters, versioned; re-learning is a reviewed commit. |

## Product rules (binding)

- **NO line breaks inside a sentence in ANY markdown file.** Every sentence sits on one physical line, however long; never hard-wrap prose. This applies to README, docs, CLAUDE.md, skills and every other `.md` file.
- **NO volatile references anywhere.** Never cite section numbers, heading anchors of another file, line numbers or paths of things that move; refer to a concept by its stable name ("the reversible-tram capacity formula"). Only the layout table above and links to whole top-level docs name files; external norms keep their own paragraph numbers.
- **One valid path.** Every interaction has exactly one way to do it. No options, settings, debug panels, metrics, network statistics, held-out toggles or traces of how the app was built. The lift type is the only design choice; renaming an object is always possible (real objects start with their alpinfans names, everything else with a generated name); there is no autosave, no URL state, no GPX export and no Cancel.
- **Fail fast, radically, on our own code only.** A broken contract (HF file schema, NaN where terrain must exist, a missing field, an unknown type outside the lift-type table, a planner exception, a project-file mismatch) or an unexpected code path stops the app with a full-screen crash message (what failed plus Reload). Nothing is silently repaired, defaulted, interpolated or skipped. There are no warning toasts.
- **Real-world incompleteness is not a crash.** Valid data that is incomplete (a mapped run not connected to a lift, an unmapped station walk) is shown with the object warnings "Disconnected from the core area" and "One-way trip" and is never auto-repaired. Inputs with an obvious orientation (lift stations clicked top first, a sketch drawn bottom-up) are oriented automatically.
- **A valid user action never crashes the app.** An action the planner cannot carry out (a sketch no realistic slope can follow, a drag that leaves a slope unable to descend) is refused or applied only where it is possible; nothing is interpolated or guessed, and the reason appears in the right panel.
- **Bounded retry only for external transient failures.** The runtime and Hugging Face (HF) downloads during loading get 3 retries with linear backoff (1.5 s × attempt) and a watchdog message after 25 s without progress; after that, crash. These three values are CHOICE (architecture, not planning math, so they live here and in the constants module rather than in `documentation/ALGORITHM.md`). Own code is strict.
- **Never freeze the UI.** All planning runs in the module Web Worker, and no main-thread task during planning exceeds 200 ms. Long operations show a progress bar driven by real progress: downloaded bytes while data and terrain load, and completed stages (fields computed, candidates evaluated, rounds completed) during automatic extension. There is no Cancel.
- **Data sources are closed.** Lift and run geometry comes only from the alpinfans-derived HF dataset; terrain comes only from the existing HF file `MichaelMedek/alps_eurodem`, used exactly as published; never publish a new, tiled or re-encoded DEM. The browser reads live only from HF and OpenTopoMap tiles; the runtime is vendored. No Overpass, no external geocoder, no other DEM, no invented terrain: elevation outside the loaded window is NaN, never clamped.
- **Terrain windows.** The browser reads each window with one HTTP Range request and a dependency-free TIFF-LZW decoder; the initial window is the loaded resorts' bounding box plus 0.05°, and work beyond it loads the needed bounding box plus 0.025°. Loaded windows stay in memory for the session. The same window drives the planner and the 3D mesh.
- **Local caches are closed too.** CPython (learning, tests) reads the DEM only from `<user_data_dir>/AlpinArchitect/data/alps_dem.tif` (overridden by `SKIRESORT_DATA_ROOT`), streamed once from HF in 8 KB chunks with a 180 s timeout. The browser may keep downloaded HF files in Cache Storage, versioned by the alpinfans data version; no other local cache exists.
- **Any number of resorts.** Users load as many resorts as they like and connect them by hand or with automatic extension, which must connect every loaded resort its lasso covers.
- **Everything stays inside the lasso.** Automatic extension places every station, slope and lift line strictly inside the user's lasso.
- **One public page, no server state.** Everyone uses the same GitHub Pages site; each user saves and loads their own design files, independent of how many people use the site at once.
- **Everything lives on `main`.** GitHub Pages deploys from branch `main`, folder `/docs`; there is no other branch and no build step. A GitHub Actions workflow is allowed only where technically needed and never to bypass this publishing setup. Data is built and uploaded on the owner's laptop by `scripts/`, run by hand; nothing runs on a schedule.

## Data contracts

- **HF dataset.** `version.json` is `{alpinfans_version, built_utc, n_areas}`. `index.json` is an array of rows `[id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km]` sorted by `downhill_km` descending; it is the only search index. Each area is `areas/<id[0:2]>/<id>.geojson`, a FeatureCollection `{type, id, name, bbox, features}` of LineStrings in `[lon, lat]` with 6 decimals; a multi-part feature gets `id#k`. Lifts carry `kind:"lift", id, name, ref, type, status, capacity, duration, occupancy, bubble, heating, sections, length, ele_min, ele_max`; runs carry `kind:"run", id, name, ref, diff, use, groom, status, lit, oneway`. Any other `kind`, a missing required key or a non-finite coordinate is a crash, never a skip; lift types outside the lift-type table (for example `railway`) are the single documented exclusion and are listed.
- **Data build.** `scripts/build_data` clips every feature of the skimap PMTiles to its exact z14 tile box, stitches parts per feature id by endpoint chaining with a 3 m tolerance, skips polygon runs, and writes the layout above plus a dataset card (`license: odbl`, attribution to OpenStreetMap contributors, OpenSkiMap and alpinfans); it fails if any file breaks the schema.
- **Identity.** alpinfans feature ids are content hashes that change between builds, so a project stores its own geometry plus the source ids and re-matches real objects by geometry on load, never by id alone.
- **Project file.** `{version, resort_ids[], nodes{}, slopes{}, lifts{}, counters}` with full 3D geometry; slopes keep their sketch polyline, lifts their type and stations, real objects their `source_id`. Derived quantities (difficulty, width, capacity, cabin size, pylons, core membership) are recomputed on load. A schema mismatch on load is a crash.
- **Worker protocol.** Requests `{id, method, args}` answer `{id, result}` or `{id, error}`; progress is `{progress, pct}` with `pct = −1` meaning fatal. Typed arrays cross as `Float32Array`; everything else crosses as JSON strings.

## Core principles

1. **Fail fast, no defensive fallbacks.** For internal invariants use strict access (`d[key]`, direct attribute) and let it raise. Do NOT add `.get()`, `if x is None`, `?.`, `??` or a `try` that swallows or silently continues around the code's own data. Validation belongs at the boundary only. For data (HF files, the DEM window, worker messages, project files on load) it raises a clear error, which the UI turns into the crash screen. For a user action it refuses the action as a typed result: the state stays unchanged and the right panel names the reason; it never crashes.
2. **Single source of truth, no drift.** Never keep two pieces of state that must agree, or a hand-maintained list that must track an enum. Derive, collapse to one field, or assert the relationship at import time. Every derived quantity (difficulty, width, capacity, core membership, pylons) is recomputed from geometry after each edit, never stored as an independent fact.
3. **Fix the root cause, not the symptom.** When a class of failure appears at several sites, fix where the bad state is produced. One correct emitter beats N defensive readers.
4. **No duplicated logic.** A block used in 2+ places becomes one function. Python and JS must not both implement planning math; the JS side only reads, renders and forwards. You are responsible for every drift across the code base, including pre-existing ones.
5. **Prefer the existing pattern.** Before adding an approach, find how the repo already solves it and follow that. Reload-safe `StrEnum` compared with `==`, never a bare `Enum`; dispatch on a `.kind` StrEnum, never `isinstance` on a model class; import-time bijection asserts for mapping tables.
6. **Closed sets are enumerated.** Handle every genuine closed-set state with `if`/`elif` and raise `ValueError` in the `else`. Give each boolean guard an operative branch. Unknown alpinfans lift types outside the mapping table are the single documented exclusion.
7. **Every constant has provenance.** Each algorithmic constant is tagged ENG (engineering design value), LRN (learned), W (web source), MEAS (measured) or CHOICE (free parameter) in `documentation/ALGORITHM.md`, and lives in `rules.json` or one constants module. **No magic numbers:** final values are only learned from real data or derived from engineering practice, norms and theory; a hand-tuned CHOICE value is never final and must be replaced by a learned or derived one.
8. **Vectorise heavy code.** Grids, fields, clearance checks and graph builds use numpy/scipy (`csgraph.dijkstra`, `maximum_flow`, `connected_components`, `map_coordinates`, `cKDTree`). No per-cell Python loops in hot paths; they are slow in Pyodide.

## Style

- Python: target the Pyodide CPython version and keep 3.11-compatible syntax. Ruff at 120 columns. Annotate every parameter and return value.
- Terse, high-signal docstrings and comments that explain the *why*, not the obvious *what*. At most 2–3 lines of prose per block, with Args in Google style.
- Explicit `if/else` over nested or clever ternaries when there is real branching.
- Every project-owned function is called with complete, explicit keyword arguments; no hidden defaults on internal callables.
- JavaScript: vanilla ES modules, no bundler, no framework, no build step. Pin every library version and vendor the runtime (Pyodide core + numpy/scipy wheels, MapLibre, deck.gl) into `docs/`. Keep a strict Content-Security-Policy in `index.html`.
- Look and feel: Inter stack, ink `#15251d`, accent `#116149`, background `#f4f7f4`, borders `#d6dfd9`, translucent floating panels, pill buttons. Difficulty colours green `#2ec27e`, blue `#1f6feb`, red `#d1242f`, black `#111111`.
- Docs: state allowed behaviour affirmatively, with no line breaks inside sentences and no volatile references.

## Testing

- `pre-commit run --all-files` and the test suite stay green; run both before declaring done. Pre-commit is the single lint gate: JSON/YAML checks, whitespace and end-of-file fixers, `ruff check --fix`, `ruff format`, `mypy` and `node --check` on every JS file (`.pre-commit-config.yaml`). It can rewrite files, so inspect every change it makes.
- Test the highest stable boundary with few descriptive tests: the `skicore.api` session methods and the worker JSON protocol, not private helpers.
- When behaviour changes, update the tests that encoded the old behaviour AND add a regression test for the specific bug.
- Fail-fast paths are tested too: schema mismatch, NaN outside the window and unknown types each must raise; every refused user action (cap refusal, impossible drag) must leave the state unchanged and never raise.
- Resort connection is tested on pairs of neighbouring validation resorts: a lasso covering both must yield one strongly connected network in more than 90 % of cases.
- The backtest (`scripts/backtest`) is also a regression with thresholds from `documentation/ALGORITHM.md`; a change that worsens a threshold needs the owner's sign-off.
- Playwright e2e uses real mouse input and serves CDN, HF and tile requests from local fixtures via `page.route` ("test only what you control"), plus one separate live-network smoke test. Waits key on an action-completion counter, never on status text.
- The acceptance bar every change keeps, besides the regression thresholds: the data build gives a median stitched lift length ÷ alpinfans `length` of at least 0.99 and at most 2 % fragmented lifts; the browser TIFF-LZW decoder is bit-exact against geotiff.js on a test window; a property test shows that no hub link ever points uphill; the e2e suite covers search → load, a slope with any number of points, a lift of each type, a type change, a node drag with linked runs following, lasso extend → accept, a save/load round trip, the route planner and undo, with 0 console errors, no main-thread task over 200 ms during planning, the crash screen on an injected contract violation, no crash on fuzzed valid drags and clicks, and a progress bar that advances monotonically.
- Hygiene: `docs/` contains no validation, backtest or debug artefact, and the app shows the attribution for OpenStreetMap, OpenSkiMap and alpinfans (ODbL), OpenTopoMap (CC-BY-SA) and EuroDEM (© EuroGeographics).
- Everything runs locally; there is no CI service.

## Workspace safety

- Git mutations are blocked by `.claude/hooks/deny-git-mutations.py`. Propose commits and pushes; the owner runs them.
- Never run an HF upload (`scripts/build_data`'s `upload_folder` step) or anything else that publishes; hand the exact command to the owner.
- Use nondestructive cleanup and keep unrelated staged, unstaged and untracked changes.
- Keep README, `documentation/DETAILS_UI.md` and `documentation/ALGORITHM.md` in sync with behaviour in the same change.
- If a file changes while you work, stop and reread it in full; the change is most likely a review note (below).

## Inline review notes are BINDING

The owner reviews by injecting notes directly into code and docs, deliberately syntax-breaking, so that nothing can run until the note has been dealt with.

1. **Stop** all other work in that file the moment you find a note.
2. **Read** the whole note and its surrounding code or text completely.
3. **Analyse it deeply:** its exact wording, the code and docs it touches, and its intent. Where it conflicts with older text, plans or even this file, the note wins.
4. **Act on it fully** across the whole code base, including tests and docs.
5. **Only then remove the note**, as the very last step.

Never remove, reword, comment out or "repair the syntax" of a note that is not fully resolved. If any part is unclear, leave the note in place and ask.

## Skills

- `/check-patterns`: zero-tolerance audit of the current diff against this file and the single-path principle, including a `/code-review xhigh --fix` pass; it fixes every violation. Run it before declaring any change done.
- `alpinfans-ski-data`: query alpinfans, the only lift and run source: resort facts, per-lift and per-run tables in planner lift types, and percentiles over many resorts to sanity-check `rules.json`.
