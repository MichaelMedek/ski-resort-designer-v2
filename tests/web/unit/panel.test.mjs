// The slope panel's segment details: one row per segment between consecutive chain nodes, collapsed until clicked.
import assert from "node:assert/strict";
import { itemAt } from "../../../docs/js/strict.mjs";
import { segmentDetails } from "../../../docs/js/ui/panel.mjs";
import { segmentRows } from "../../../docs/js/state.mjs";
import { test } from "node:test";

/**
 * A stand-in element that records its tag, attributes and children, for building the expander without a browser.
 */
class FakeElement {
  /**
   * A fresh element of a tag, closed and without attributes or children.
   * @param {string} tag - the tag
   */
  constructor(tag) {
    this.tag = tag;
    /** @type {Map<string, string>} */
    this.attributes = new Map();
    /** @type {(FakeElement | string)[]} */
    this.children = [];
    this.open = false;
  }

  /**
   * Record an attribute.
   * @param {string} key - the attribute
   * @param {string} value - its value
   */
  setAttribute(key, value) {
    this.attributes.set(key, value);
  }

  /**
   * Record children in order.
   * @param {...(FakeElement | string)} children - the children
   */
  append(...children) {
    this.children.push(...children);
  }
}

const segment = {
  length: 420,
  drop: 95,
  mean_grade: 22.6,
  steep100: 31,
  class: "intermediate",
  push: null,
  earthwork: { height: 4.8, length: 120 },
};
const flat = {
  ...segment,
  length: 300,
  drop: 6,
  mean_grade: 2,
  steep100: 2.5,
  class: "easy",
  push: 12,
  earthwork: null,
};

await test("each segment row shows its figures, the colour its own terrain gives and its own warnings", () => {
  const rows = segmentRows({ segments: [segment, flat] });
  assert.equal(rows.length, 2);
  assert.equal(itemAt(rows, 0).text, "1. 🔴 420 m · drop 95 m · 22.6 % · steepest 100 m 31.0 %");
  assert.deepEqual(itemAt(rows, 0).warnings, ["🚜 Heavy earthwork: up to 4.8 m vertical side cut over 120 m"]);
  assert.deepEqual(itemAt(rows, 1).warnings, ["Needs pushing: 12 m"]);
});

/**
 * The expander built for the two segments, with the page's document stood in by fake elements.
 * @returns {FakeElement} the expander
 */
const builtDetails = () =>
  /** @type {FakeElement} */ (
    /** @type {unknown} */ (
      segmentDetails(
        /** @type {import("../../../docs/js/protocol.mjs").Slope} */ (
          /** @type {unknown} */ ({ segments: [segment, flat] })
        ),
      )
    )
  );

await test("the segment details start collapsed, one list item per segment", () => {
  const saved = /** @type {Document} */ (Reflect.get(globalThis, "document"));
  globalThis.document = /** @type {Document} */ (
    /** @type {unknown} */ ({ createElement: (/** @type {string} */ tag) => new FakeElement(tag) })
  );
  /** @type {FakeElement} */
  let details;
  try {
    details = builtDetails();
  } finally {
    globalThis.document = saved;
  }
  assert.equal(details.tag, "details");
  assert.equal(details.open, false);
  assert.equal(details.attributes.has("open"), false);
  const children = /** @type {FakeElement[]} */ (details.children);
  assert.equal(itemAt(itemAt(children, 0).children, 0), "📋 Segment details (2)");
  assert.equal(itemAt(children, 1).children.length, 2);
});
