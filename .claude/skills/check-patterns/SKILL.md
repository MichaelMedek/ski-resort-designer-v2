---
name: check-patterns
description: Radically strict audit of the current change (or the whole repo on request) against CLAUDE.md, the product rules and the single-path principle, including a full /code-review pass, then fix every violation. Use when the user invokes /check-patterns, or asks to review, clean or check the diff against the project's rules ("check patterns", "check against claude.md", "did you follow the rules", "is this strict enough").
---

# check-patterns

Audit the change against every rule in `CLAUDE.md`, run `/code-review` on it, and fix every violation found.
This is a zero-tolerance gate: the owner must never have to hand-catch a fallback, a second path or a drift again.

## Zero-tolerance rules of this audit

- **One path for everything.** Every user interaction, data source, implementation, parameter and retry has exactly one way; a second way is a violation, however convenient.
- **No exemptions.** "Pre-existing", "harmless", "just defensive" and "only in a tool" are not reasons to leave a violation; CLAUDE.md principle 4 makes you responsible for every drift in the code base.
- **No suppressions.** Never pass a gate with `# noqa`, `# type: ignore`, `eslint-disable`, `pytest.skip`, `xfail`, a loosened threshold or a weakened assertion.
- **Review notes first.** If a changed file contains an inline review note, follow the binding review-note process in CLAUDE.md before anything else, and never remove a note that is not fully resolved.
- **Ask, never guess.** For a genuine judgment call (for example "is this input external?"), list it and ask; do not silently change it and do not silently leave it.

## Steps

1. **Load the rules.** Read `CLAUDE.md` in full, then the sections of `docs/DETAILS_UI.md` and `docs/ALGORITHM.md` that the change touches. Do not rely on memory; check the current wording.

2. **Collect the change.** Run `git status`, `git diff`, `git diff --staged` and `git diff main...HEAD`, and include untracked files. Scope to user-named files if given; audit the whole repo only when the user asks for a sweep.

3. **Mechanical pass.** Grep the changed files for every smell below; each hit is a candidate.

   **Fail fast (no fallbacks, no silent repair):**
   - Python: `.get(` on the code's own dicts, `if .* is None`, `is not None` guards, `or <default>`, `getattr(.., .., default)`, `try:` / `except` (above all bare `except`, `except Exception`, `except ...: pass`), `-> ... | None` whose callers raise anyway, `continue` that skips a bad record.
   - Silent repair: `np.nan_to_num`, `np.clip` or `min/max` clamps on input data, `fillna`, `np.where(np.isnan(...))`, clamping DEM lookups instead of NaN outside the window, rubber-band or stretch fallbacks.
   - JavaScript: `?.`, `??`, `|| <default>`, `try {` / `catch`, `console.warn`, `alert(`, toasts, any message that lets the app continue after a failure instead of the crash screen.
   - Log-then-continue or log-then-raise around the code's own invariants.

   **Single path: UI (product rules):**
   - A new button, option, setting, toggle, selector, keyboard shortcut or gesture that duplicates an existing way to do something.
   - Any difficulty selector, width input or capacity input (difficulty, width and capacity are always derived; the lift type is the only user choice).
   - Debug panels, metrics, scores, held-out or ghost layers, backtest traces, or any trace of how the app was built.
   - Rectangle or circle areas (the lasso is the only extension area).
   - A warning shown as a toast or pop-up instead of on the object, or an action offered while it is invalid instead of disabled.

   **Single path: data:**
   - Any network request other than the HF alpinfans-derived dataset, HF `MichaelMedek/alps_eurodem`, OpenTopoMap tiles and the vendored runtime: no Overpass, no other DEM, no live alpinfans or OpenSkiMap reads from the app.
   - A second cache, a second download routine, or a retry loop outside the one shared bounded-retry helper; retries anywhere except external transient downloads.

   **Single path: logic and parameters:**
   - Planning math in JavaScript; JS only reads, renders and forwards to the worker.
   - The same algorithm, mapping table (for example the alpinfans → planner lift-type map) or formula implemented twice anywhere in shipped code.
   - An algorithmic numeric literal in `src/` or `web/` that is not read from `rules.json` or the single constants module.
   - A constant without a provenance tag (ENG, LRN, W, MEAS, CHOICE) in `docs/ALGORITHM.md`.
   - A second worker method, entrypoint or code path that does what an existing one already does.

   **Drift and structure:**
   - Two fields assigned from the same condition, a stored derived quantity (difficulty, width, capacity, pylons, core membership), a hand-maintained list mirroring an enum.
   - A bare `Enum` instead of `StrEnum`, `isinstance` dispatch on model classes instead of `.kind`, a closed-set `if`/`elif` without an `else: raise ValueError`.
   - Internal callables with default arguments, or calls without complete explicit keyword arguments.
   - Python loops over grid cells, edges or samples in `src/` where numpy/scipy vectorisation applies.
   - The same multi-line block in 2+ places.

   **Docs and tests:**
   - Any line break inside a sentence in any `.md` file.
   - Any volatile reference in any file: a section number, a cross-file heading anchor, a line number or a path to something that moves, instead of the concept's stable name.
   - Anything in `docs/ALGORITHM.md` that is not theoretical mathematics: a code, file, module, function or library name, a data format, hosting, caching, worker, rendering, UI, run-time or performance statement, or any other architecture or implementation detail.
   - Non-final wording in docs: TODO, "later", "will be added", "draft", "POC", status notes.
   - README, `docs/DETAILS_UI.md` or `docs/ALGORITHM.md` out of sync with the changed behaviour.
   - A behaviour change without an updated test plus a regression test; a fail-fast path without a test asserting it raises; e2e waits keyed on status text.
   - Comment or docstring blocks over 2–3 lines of prose, or comments restating the code.

4. **Classify each candidate in context.** Be exact, not lenient:
   - A boundary check on genuinely external input (HF file, DEM window, map click, worker message, loaded project file) that **raises** a clear error is correct; the same check that **defaults, skips or repairs** is a violation.
   - Bounded retry is correct only for external transient downloads during loading, through the one shared helper.
   - Everything around the code's own invariants must be strict access that can crash.

5. **Run `/code-review`.** Invoke the Skill tool with `skill: "code-review"` and `args: "xhigh --fix"` on the same change, so correctness bugs, broken CLAUDE.md rules and cleanups are found by an independent reviewer and applied. Use the `max` level only when the owner explicitly asks for it. Treat every confirmed finding with the same zero tolerance as step 3; if `--fix` skipped a finding, fix it yourself or list it as a question.

6. **Fix every violation** in the working tree:
   - delete the fallback and use strict access;
   - collapse the second path into the existing one (and delete the duplicate UI element, request, routine or implementation);
   - move the literal into `rules.json` or the constants module and add its provenance tag;
   - port JS planning math into `skicore`;
   - fix the root emitter instead of the symptom sites;
   - extract duplicated logic into one function;
   - bring the docs and tests in line.
   Before fixing, grep for how the repo already solves the same case and follow that pattern (CLAUDE.md principle 5).

7. **Verify.** Run `pre-commit run --all-files`, `pytest` and `node --test`; if planner logic changed, also run `scripts/backtest` and compare against the thresholds in `docs/ALGORITHM.md`. Update every test that encoded the old violating behaviour and add a regression test for each bug fixed. Re-run steps 3–6 on your own fixes until the pass is clean.

8. **Report** as one table, `file:line` | rule | finding | what you changed (or the question you are asking), covering both the mechanical pass and the `/code-review` findings. End with the verbatim pass/fail result of every verification command. Never call something clean without that evidence.
