// The resort summary: its figure lines, one warning line per kind of unconnected object, and the picker entry of each resort with the share of its length that is unconnected.
import { coreEntry, summary } from "../../../docs/js/ui/sidebar.mjs";
import assert from "node:assert/strict";
import { defined, itemAt } from "../../../docs/js/strict.mjs";
import { test } from "node:test";

/**
 * @typedef {import("../../../docs/js/protocol.mjs").Figures} Figures
 * @typedef {import("../../../docs/js/protocol.mjs").LooseList} LooseList
 * @typedef {import("../../../docs/js/protocol.mjs").State} State
 */

/**
 * A stand-in element that records its tag, text, data and children, for building the summary without a browser.
 */
class FakeElement {
  /**
   * A fresh element of a tag, closed, without text, data or children.
   * @param {string} tag - the tag
   */
  constructor(tag) {
    this.tag = tag;
    this.textContent = "";
    this.className = "";
    this.type = "";
    this.open = false;
    this.disabled = false;
    this.title = "";
    /** @type {Record<string, string>} */
    this.dataset = {};
    this.classList = { toggle: () => true };
    /** @type {FakeElement[]} */
    this.children = [];
    this.listeners = 0;
  }

  /**
   * Record children in order.
   * @param {...FakeElement} children - the children
   */
  append(...children) {
    this.children.push(...children);
  }

  /**
   * Count a handler without calling it: the summary is only read here.
   */
  addEventListener() {
    this.listeners += 1;
  }

  /**
   * Drop an attribute: the title, the only one the summary removes.
   * @param {string} name - the attribute
   */
  removeAttribute(name) {
    Reflect.set(this, name, "");
  }
}

/**
 * The lengths of some slopes and lifts.
 * @param {number} slopes - summed slope length, m
 * @param {number} lifts - summed lift length, m
 * @returns {{total_slope_length: number, total_lift_length: number}} the lengths
 */
const lengths = (slopes, lifts) => ({ total_slope_length: slopes, total_lift_length: lifts });

/**
 * The figures of some slopes and lifts, every lift a chairlift and every slope red.
 * @param {{slopes: number, lifts: number}} counts - how many slopes and lifts
 * @param {{slopes: number, lifts: number}} metres - their summed lengths, m
 * @returns {Figures} the figures
 */
const figuresOf = (counts, metres) => ({
  n_slopes: counts.slopes,
  n_lifts: counts.lifts,
  z_min: 1352,
  z_max: 2850,
  km_by_class: { blue: 0, red: metres.slopes / 1000, black: 0 },
  lifts_by_type: { surface_lift: 0, chairlift: counts.lifts, gondola: 0, three_s: 0, aerial_tram: 0 },
  ...lengths(metres.slopes, metres.lifts),
});

/**
 * A list of unconnected slopes, each 1 km long.
 * @param {number} count - how many slopes
 * @returns {LooseList} the list
 */
const looseSlopes = (count) => ({
  ...figuresOf({ slopes: count, lifts: 0 }, { slopes: 1000 * count, lifts: 0 }),
  objects: Array.from({ length: count }, (_, k) => ({
    kind: "slope",
    id: `s${String(k)}`,
    name: `Run ${String(k)}`,
    lift_type: null,
  })),
});

/**
 * The text of one line of the summary: a figure line's own, a list's its title's.
 * @param {FakeElement} child - the line
 * @returns {string} its text
 */
const lineText = (child) => {
  if (child.tag === "p") {
    return child.textContent;
  } else if (child.tag === "details") {
    return itemAt(child.children, 0).textContent;
  } else {
    throw new Error(`unreachable: a summary line is a paragraph or a list, not ${child.tag}`);
  }
};

/**
 * The summary of one resort, with the page's document stood in by fake elements.
 * @param {{disconnected: number, deadEnds: number, canSelect: boolean, hovers: boolean}} loose - how many disconnected slopes and dead-end slopes lie nearest the resort, whether a name selects its object now, and whether the pointer hovers, as a mouse does, or not, as a finger
 * @returns {FakeElement} the summary
 */
const builtSummary = ({ disconnected, deadEnds, canSelect, hovers }) => {
  const figures = figuresOf({ slopes: 192, lifts: 42 }, { slopes: 145_700, lifts: 58_000 });
  const lists = { disconnected: looseSlopes(disconnected), dead_ends: looseSlopes(deadEnds) };
  const core = {
    id: "core",
    name: "Ischgl",
    figures,
    loose: { ...figuresOf({ slopes: disconnected + deadEnds, lifts: 0 }, { slopes: 0, lifts: 0 }), ...lists },
  };
  const state = /** @type {State} */ (/** @type {unknown} */ ({ summary: { whole: figures, cores: [core] } }));
  const picking = {
    busy: false,
    core: null,
    choose: () => true,
    open: new Set(),
    opened: () => true,
    closed: () => true,
    selectedId: null,
    canSelect,
    select: () => true,
    frame: () => /** @type {HTMLElement} */ (/** @type {unknown} */ (new FakeElement("button"))),
  };
  const saved = /** @type {Document} */ (Reflect.get(globalThis, "document"));
  const savedMedia = /** @type {typeof matchMedia} */ (Reflect.get(globalThis, "matchMedia"));
  /**
   * The page's media query, stood in: every query matches exactly while the pointer hovers.
   * @returns {{matches: boolean}} the answer
   */
  const media = () => ({ matches: hovers });
  globalThis.matchMedia = /** @type {typeof matchMedia} */ (/** @type {unknown} */ (media));
  globalThis.document = /** @type {Document} */ (
    /** @type {unknown} */ ({ createElement: (/** @type {string} */ tag) => new FakeElement(tag) })
  );
  try {
    return /** @type {FakeElement} */ (/** @type {unknown} */ (summary(state, picking)));
  } finally {
    globalThis.document = saved;
    globalThis.matchMedia = savedMedia;
  }
};

/**
 * The lines the summary of one resort shows: each line's text, a list by its title.
 * @param {{disconnected: number, deadEnds: number}} loose - how many disconnected slopes and dead-end slopes lie nearest the resort
 * @returns {string[]} the lines, the picker left out
 */
const shownLines = ({ disconnected, deadEnds }) =>
  builtSummary({ disconnected, deadEnds, canSelect: true, hovers: true })
    .children.filter((child) => child.className !== "core-head")
    .map((child) => lineText(child));

/**
 * The name buttons of the summary's loose lists, each list's title left out.
 * @param {FakeElement} div - the summary
 * @returns {FakeElement[]} the buttons, list by list
 */
const looseNames = (div) =>
  div.children
    .filter((child) => child.className === "loose")
    .flatMap((list) => itemAt(list.children, 1).children.map((item) => itemAt(item.children, 0)));

// The counts with their lengths, the head of the figures fold, always shown.
const FIGURES = ["⛷️ 192 slopes (145.7 km) · 42 lifts (58.0 km)"];
// The lines the figures fold opens.
const FOLDED = ["🏔️ Elevation 1,352 m – 2,850 m", "🔵 0.0 km 🔴 145.7 km ⚫ 0.0 km", "💺 42 Chairlift"];

await test("the summary shows its counts with their lengths, then one warning line per kind of unconnected object it holds", () => {
  // Owner: the drop and rise lines went, and each warning count merged into the title of the list it opens.
  // Owner: the counts always show as the head of a fold, folded at the start, that opens the elevation, difficulty and lift type lines.
  const fold = defined(
    builtSummary({ disconnected: 0, deadEnds: 0, canSelect: true, hovers: true }).children.find(
      (child) => child.className === "figures",
    ),
    "the figures fold",
  );
  assert.equal(fold.open, false);
  assert.deepEqual(
    fold.children.map((line) => line.textContent),
    [...FIGURES, ...FOLDED],
  );
  assert.deepEqual(shownLines({ disconnected: 3, deadEnds: 8 }), [
    ...FIGURES,
    "⚠️ Disconnected: 3 slopes, 3.0 km · 0 lifts, 0.0 km",
    "⚠️ Dead ends: 8 slopes, 8.0 km · 0 lifts, 0.0 km",
  ]);
  assert.deepEqual(shownLines({ disconnected: 0, deadEnds: 8 }), [
    ...FIGURES,
    "⚠️ Dead ends: 8 slopes, 8.0 km · 0 lifts, 0.0 km",
  ]);
  assert.deepEqual(shownLines({ disconnected: 3, deadEnds: 0 }), [
    ...FIGURES,
    "⚠️ Disconnected: 3 slopes, 3.0 km · 0 lifts, 0.0 km",
  ]);
  assert.deepEqual(shownLines({ disconnected: 0, deadEnds: 0 }), FIGURES);
});

await test("every name of a loose object says what it does, and is greyed with the reason inside a tool", () => {
  // Regression: the menu's render gave every button of the sidebar its hint and found none for a loose object's name, which crashed the app with the first resort that holds one.
  const offered = looseNames(builtSummary({ disconnected: 1, deadEnds: 2, canSelect: true, hovers: true }));
  assert.deepEqual(
    offered.map((name) => [name.title, name.disabled]),
    Array.from({ length: 3 }, () => ["Select this object on the map", false]),
  );
  const greyed = looseNames(builtSummary({ disconnected: 1, deadEnds: 0, canSelect: false, hovers: true }));
  assert.deepEqual(
    greyed.map((name) => [name.title, name.disabled]),
    [["Leave the tool first", true]],
  );
  // Owner: a touch screen, which cannot hover, never pops a hint up.
  const touched = looseNames(builtSummary({ disconnected: 1, deadEnds: 0, canSelect: false, hovers: false }));
  assert.deepEqual(
    touched.map((name) => [name.title, name.disabled]),
    [["", true]],
  );
});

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
