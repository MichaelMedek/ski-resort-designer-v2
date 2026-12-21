// The byte progress of a download stage: every file holds an equal share, filled by its real decoded bytes and never going back.
import assert from "node:assert/strict";
import { stageBytes } from "../../../docs/js/loading.mjs";
import { test } from "node:test";

/**
 * Whether every value is at least the one before.
 * @param {readonly number[]} values - the reported percentages
 * @returns {boolean} true when they never go back
 */
const isMonotonic = (values) =>
  values.every((value, position) => position === 0 || value >= Number(values[position - 1]));

await test("a stage of several files advances by their real bytes, never goes back and reaches 100 % once", () => {
  /** @type {number[]} */
  const seen = [];
  const bytes = stageBytes(3, (pct) => {
    seen.push(pct);
  });
  const [small, large, unknown] = [bytes.onBytes(0), bytes.onBytes(1), bytes.onBytes(2)];
  small(10, 10);
  bytes.complete(0);
  // Each file holds a third of the stage, so a small complete file fills its third.
  assert.equal(seen.at(-1), 100 / 3);
  large(0, 990);
  // A file of unknown size fills nothing until it is complete, however many bytes arrive.
  unknown(400, 0);
  assert.equal(seen.at(-1), 100 / 3);
  bytes.complete(2);
  assert.equal(seen.at(-1), 200 / 3);
  large(495, 990);
  assert.equal(seen.at(-1), 250 / 3);
  large(990, 990);
  bytes.complete(1);
  assert.equal(seen.at(-1), 100);
  assert.ok(isMonotonic(seen), seen.join(", "));
  // The stage is full only once the last byte of the last file arrived.
  assert.equal(seen.indexOf(100), seen.length - 2);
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
