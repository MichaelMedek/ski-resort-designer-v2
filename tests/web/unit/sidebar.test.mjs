// The resort picker of the summary: each entry names its resort with the share of its length that is unconnected.
import assert from "node:assert/strict";
import { coreEntry } from "../../../docs/js/ui/sidebar.mjs";
import { test } from "node:test";

/**
 * The lengths of some slopes and lifts.
 * @param {number} slopes - summed slope length, m
 * @param {number} lifts - summed lift length, m
 * @returns {{total_slope_length: number, total_lift_length: number}} the lengths
 */
const lengths = (slopes, lifts) => ({ total_slope_length: slopes, total_lift_length: lifts });

await test("a picker entry shows the resort's name with its unconnected share of slope and lift length", () => {
  // Regression: the picker showed bare names, and the unconnected figures only for the resort already shown.
  assert.equal(
    coreEntry({ name: "Ischgl", figures: lengths(6000, 2000), loose: lengths(1500, 500) }),
    "Ischgl · 20 % unconnected",
  );
  assert.equal(
    coreEntry({ name: "Scuol", figures: lengths(3000, 1000), loose: lengths(0, 0) }),
    "Scuol · 0 % unconnected",
  );
});
