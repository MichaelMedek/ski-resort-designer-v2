# CLAUDE.md

Guidance for AI agents working in this repo.
The rules below are **non-negotiable** review gates, not suggestions; they exist because violations recur.

## What this repo is

A static, browser-only ski-resort designer on real Alpine terrain, served from GitHub Pages with no build step and no backend.
The planner core is a pure numpy/scipy Python package that runs unchanged in CPython (learning, tests) and in Pyodide inside a module Web Worker (the app).

Sources of truth, in this order:

1. [docs/DETAILS_UI.md](docs/DETAILS_UI.md): what the user can do, bounded by the product rules below.
2. [docs/ALGORITHM.md](docs/ALGORITHM.md): every formula, constant and its provenance. It is **pure theoretical mathematics**: models, formulas, definitions, constants with provenance tags, and validation metrics and results. It NEVER mentions code, files, modules, functions, libraries, data formats, hosting, caching, workers, rendering, UI, run times or any other architecture or implementation detail; those belong in code and CLAUDE.md.
3. `rules.json`: every learned or free parameter as data. Code reads parameters from here and never hard-codes them.

Repository layout:

| Path | Owns |
|---|---|
| `src/skicore/` | Installable planner package: geo, terrain (EuroDEM), runs, lifts, graph, capacity, propose, api. numpy + scipy only. |
| `web/` | Static app: `index.html`, CSS, ES modules, the worker, the JS EuroDEM reader, vendored runtime. Deployed to Pages as is. |
| `scripts/` | Standalone laptop tools: `build_data`, `learn`, `backtest`, `hub_audit`. Never shipped, never scheduled. |
| `tests/` | pytest (package, contracts, backtest regression) and `node --test` / Playwright (web). |
| `rules.json` | Learned + CHOICE parameters, versioned; re-learning is a reviewed commit. |

## Product rules (binding)

**NO line breaks inside a sentence in ANY markdown file.** Every sentence sits on one physical line, however long; never hard-wrap prose. This applies to README, docs, CLAUDE.md, skills and every other `.md` file.
**NO volatile references anywhere.** Never cite section numbers, heading anchors of another file, line numbers or paths of things that move; refer to a concept by its stable name ("the reversible-tram capacity formula"). Only the layout table above and links to whole top-level docs name files; external norms keep their own paragraph numbers.
- **One valid path.** Every interaction has exactly one way to do it. No options, settings, debug panels, metrics, held-out toggles or traces of how the app was built. The lift type is the only user choice.
- **Fail fast, radically.** A data deviation (schema, NaN, missing field, unknown type), invalid input or an unexpected code path stops the app with a full-screen crash message (what failed plus Reload). Nothing is silently repaired, defaulted or skipped. There are no warning toasts.
- **Bounded retry only for external transient failures.** CDN and Hugging Face (HF) downloads during loading get 3 retries with linear backoff and a watchdog message after 25 s of no progress; after that, crash. Own code is strict.
- **Never freeze the UI.** All planning runs in the module Web Worker; anything over 10 s shows progress plus Cancel (terminate worker, replay the edit journal).
- **Data sources are closed.** Geometry comes only from the alpinfans-derived HF dataset; terrain comes only from HF `MichaelMedek/alps_eurodem`. No Overpass, no other DEM, no invented terrain: elevation outside the loaded window is NaN, never clamped.
- **No GitHub Actions.** Pages serves `web/` from a branch folder. Data is built and uploaded on the owner's laptop by `scripts/`.

## Core principles

1. **Fail fast, no defensive fallbacks.** For internal invariants use strict access (`d[key]`, direct attribute) and let it raise. Do NOT add `.get()`, `if x is None`, `?.`, `??` or a `try` that swallows or silently continues around the code's own data. Validation belongs at the boundary only: HF files, the DEM window, user clicks, worker messages, project files on load. There it raises a clear error, which the UI turns into the crash screen.
2. **Single source of truth, no drift.** Never keep two pieces of state that must agree, or a hand-maintained list that must track an enum. Derive, collapse to one field, or assert the relationship at import time. Every derived quantity (difficulty, width, capacity, core membership, pylons) is recomputed from geometry after each edit, never stored as an independent fact.
3. **Fix the root cause, not the symptom.** When a class of failure appears at several sites, fix where the bad state is produced. One correct emitter beats N defensive readers.
4. **No duplicated logic.** A block used in 2+ places becomes one function. Python and JS must not both implement planning math; the JS side only reads, renders and forwards. You are responsible for every drift across the code base, including pre-existing ones.
5. **Prefer the existing pattern.** Before adding an approach, find how the repo already solves it and follow that. Reload-safe `StrEnum` compared with `==`, never a bare `Enum`; dispatch on a `.kind` StrEnum, never `isinstance` on a model class; import-time bijection asserts for mapping tables.
6. **Closed sets are enumerated.** Handle every genuine closed-set state with `if`/`elif` and raise `ValueError` in the `else`. Give each boolean guard an operative branch. Unknown alpinfans lift types outside the mapping table are the single documented exclusion.
7. **Every constant has provenance.** Each algorithmic constant is tagged ENG (engineering design value), LRN (learned), W (web source), MEAS (measured) or CHOICE (free parameter) in `docs/ALGORITHM.md`, and lives in `rules.json` or one constants module. CHOICE values are tuned only against the held-out backtest and are never presented as domain facts.
8. **Vectorise heavy code.** Grids, fields, clearance checks and graph builds use numpy/scipy (`csgraph.dijkstra`, `maximum_flow`, `connected_components`, `map_coordinates`, `cKDTree`). No per-cell Python loops in hot paths; they are slow in Pyodide.

## Style

- Python: target the Pyodide CPython version and keep 3.11-compatible syntax. Ruff at 120 columns. Annotate every parameter and return value.
- Terse, high-signal docstrings and comments that explain the *why*, not the obvious *what*. At most 2–3 lines of prose per block, with Args in Google style.
- Explicit `if/else` over nested or clever ternaries when there is real branching.
- Every project-owned function is called with complete, explicit keyword arguments; no hidden defaults on internal callables.
- JavaScript: vanilla ES modules, no bundler, no framework, no build step. Pin every library version and vendor the runtime (Pyodide core + numpy/scipy wheels, MapLibre, deck.gl) into `web/`. Keep a strict Content-Security-Policy in `index.html`.
- Look and feel: Inter stack, ink `#15251d`, accent `#116149`, background `#f4f7f4`, borders `#d6dfd9`, translucent floating panels, pill buttons. Difficulty colours green `#2ec27e`, blue `#1f6feb`, red `#d1242f`, black `#111111`.
- Docs: state allowed behaviour affirmatively, with no line breaks inside sentences and no volatile references.

## Testing

- `pre-commit run --all-files` and the test suite stay green; run both before declaring done. Pre-commit is the single lint gate: JSON/YAML checks, whitespace and end-of-file fixers, `ruff check --fix`, `ruff format`, `mypy` and `node --check` on every JS file (`.pre-commit-config.yaml`). It can rewrite files, so inspect every change it makes.
- Test the highest stable boundary with few descriptive tests: the `skicore.api` session methods and the worker JSON protocol, not private helpers.
- When behaviour changes, update the tests that encoded the old behaviour AND add a regression test for the specific bug.
- Fail-fast paths are tested too: schema mismatch, NaN outside the window, cap refusal and unknown types each must raise.
- The backtest (`scripts/backtest`) is also a regression with thresholds from `docs/ALGORITHM.md`; a change that worsens a threshold needs the owner's sign-off.
- Playwright e2e uses real mouse input and serves CDN, HF and tile requests from local fixtures via `page.route` ("test only what you control"), plus one separate live-network smoke test. Waits key on an action-completion counter, never on status text.
- Everything runs locally; there is no CI service.

## Workspace safety

- Git mutations are blocked by `.claude/hooks/deny-git-mutations.py`. Propose commits and pushes; the owner runs them.
- Never run an HF upload (`scripts/build_data`'s `upload_folder` step) or anything else that publishes; hand the exact command to the owner.
- Use nondestructive cleanup and keep unrelated staged, unstaged and untracked changes.
- Keep README, `docs/DETAILS_UI.md` and `docs/ALGORITHM.md` in sync with behaviour in the same change.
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
