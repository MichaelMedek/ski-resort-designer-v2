// The byte progress of a download stage, every file holding the share of its bytes filled by its real decoded bytes, and the bar over an operation's stages; neither ever goes back.
import assert from "node:assert/strict";
import {
  DERIVE_STAGES,
  GROW_STAGES,
  LASSO_STAGES,
  LOAD_STAGES,
  advanced,
  stageBytes,
} from "../../../docs/js/loading.mjs";
import { test } from "node:test";

/**
 * Whether every value is at least the one before.
 * @param {readonly number[]} values - the reported percentages
 * @returns {boolean} true when they never go back
 */
const isMonotonic = (values) =>
  values.every((value, position) => position === 0 || value >= Number(values[position - 1]));

await test("a stage of several files advances by their real bytes, weighted by their sizes, and reaches 100 % once", () => {
  // Regression: every file held an equal share, so a small file filled as much of the bar as a large one.
  /** @type {number[]} */
  const seen = [];
  const bytes = stageBytes(3, (pct) => {
    seen.push(pct);
  });
  const [small, large, unknown] = [bytes.onBytes(0), bytes.onBytes(1), bytes.onBytes(2)];
  small(10, 10);
  bytes.complete(0);
  large(0, 990);
  // Nothing moves until every file has started: only then are the weights known and fixed.
  assert.deepEqual(seen, [0, 0, 0, 0]);
  // Sized files weigh their bytes; a file of unknown size weighs the mean sized file (500) and fills nothing until it is complete.
  unknown(400, 0);
  assert.equal(seen.at(-1), (100 * 10) / 1500);
  large(495, 990);
  assert.equal(seen.at(-1), (100 * 505) / 1500);
  bytes.complete(2);
  assert.equal(seen.at(-1), (100 * 1005) / 1500);
  large(990, 990);
  bytes.complete(1);
  assert.equal(seen.at(-1), 100);
  assert.ok(isMonotonic(seen), seen.join(", "));
  // The stage is full only once the last byte of the last file arrived.
  assert.equal(seen.indexOf(100), seen.length - 2);
});

await test("a lasso tool works on the loaded terrain only, so its bar lists no terrain stage", () => {
  // Regression: the lasso bars listed a terrain download that never happens, so they never filled their first step.
  assert.deepEqual(LASSO_STAGES, { connect: ["connect"], extend: ["fields", "candidates", "rounds"] });
});

await test("a compressed body never drives the bar to 100 % while it still downloads", () => {
  /** @type {number[]} */
  const seen = [];
  const bytes = stageBytes(1, (pct) => {
    seen.push(pct);
  });
  // The download reports the size of a compressed body as unknown: its Content-Length counts compressed bytes, the reader decoded ones.
  const file = bytes.onBytes(0);
  file(5000, 0);
  file(12_000, 0);
  assert.deepEqual(seen, [0, 0, 0]);
  bytes.complete(0);
  assert.deepEqual(seen, [0, 0, 0, 100]);
});

await test("a stage without files is complete at once", () => {
  /** @type {number[]} */
  const seen = [];
  stageBytes(0, (pct) => {
    seen.push(pct);
  });
  assert.deepEqual(seen, [100]);
});

await test("an edge click's bar follows the terrain download and then the planner's re-derivation, never going back", () => {
  // The terrain download, then what set_dem reports while it derives the design again: each slope classified, each lift built, the network.
  /** @type {[import("../../../docs/js/loading.mjs").Stage, number][]} */
  const reports = [
    ["terrain", 0],
    ["terrain", 40],
    ["terrain", 100],
    ["classify", 25],
    ["classify", 50],
    ["classify", 100],
    ["lifts", 50],
    ["lifts", 100],
    ["network", 100],
  ];
  assert.deepEqual(GROW_STAGES, ["terrain", ...DERIVE_STAGES]);
  assert.deepEqual(LOAD_STAGES.slice(-DERIVE_STAGES.length), DERIVE_STAGES);
  /** @type {number[]} */
  const seen = [];
  let bar = { value: 0, reached: 0 };
  for (const [stage, pct] of reports) {
    bar = advanced(GROW_STAGES, bar, stage, pct);
    seen.push(bar.value);
  }
  assert.ok(isMonotonic(seen), seen.join(", "));
  // The bar is a quarter full once the terrain has arrived, and every report of the re-derivation moves it on.
  const terrainDone = seen.indexOf(1 / GROW_STAGES.length);
  assert.equal(terrainDone, 2);
  for (let position = terrainDone + 1; position < seen.length; position += 1) {
    assert.ok(Number(seen[position]) > Number(seen[position - 1]), seen.join(", "));
  }
  assert.equal(seen.at(-1), 1);
  assert.equal(bar.reached, GROW_STAGES.length);
});
