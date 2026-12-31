// A control is offered exactly while it can act: one rule greys every button of the menu and the panel while an action is in flight or its own action cannot act, and offers it again the moment it can.
import {
  REASON,
  TOOL_NEEDS,
  areNeighbours,
  assertHintWords,
  canEnterTool,
  easiestCap,
  greyedBecause,
  isBrowsable,
  isEmptyApp,
  isEmptyDesign,
  isOffered,
  isUndoable,
  routeCount,
  titleOf,
  toolNeed,
  undoNeed,
} from "../../../docs/js/state.mjs";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

/**
 * @typedef {import("../../../docs/js/protocol.mjs").State} State
 */

// A slope of three chain nodes on loaded terrain.
const DESIGN = {
  dem_window: { rects: [] },
  nodes: [{ id: "n1" }, { id: "n2" }, { id: "n3" }],
  slopes: [
    {
      id: "s1",
      chain: [
        ["n1", 0],
        ["n2", 2],
        ["n3", 4],
      ],
    },
  ],
  lifts: [],
};

/**
 * A planner state with only what the controls read.
 * @param {object} parts - its parts
 * @returns {State} the state
 */
const stateOf = (parts) => /** @type {State} */ (/** @type {unknown} */ (parts));

const EMPTY = stateOf({ resort_ids: [], dem_window: null, undo_depth: 0, nodes: [], slopes: [], lifts: [] });
const ONE = stateOf({ ...DESIGN, resort_ids: ["a"], undo_depth: 1 });
const TWO = stateOf({ ...DESIGN, resort_ids: ["a", "b"], undo_depth: 2 });

await test("no control is offered while an action is in flight, and one is offered exactly while its own action can act", () => {
  assert.deepEqual(
    [isOffered(true, true), isOffered(true, false), isOffered(false, false), isOffered(false, true)],
    [false, false, false, true],
  );
});

await test("Undo is greyed with nothing to undo and while a build is pending, and comes back once the queue is built", () => {
  assert.equal(isUndoable(EMPTY, []), false);
  assert.equal(isUndoable(ONE, [{ kind: "edit" }]), false);
  assert.equal(isUndoable(ONE, []), true);
});

await test("the tools need terrain, two nodes, a slope or lift, or two resorts, and Save and Clear something to keep or clear", () => {
  for (const mode of /** @type {const} */ (["slope", "lift", "nodes", "route", "ski", "connect", "extend"])) {
    assert.notEqual(TOOL_NEEDS[mode](EMPTY), null, mode);
    assert.equal(TOOL_NEEDS[mode](TWO), null, mode);
  }
  // Connect is greyed with one resort loaded and offered with two.
  assert.equal(TOOL_NEEDS.connect(ONE), REASON.oneResort);
  assert.deepEqual([isEmptyDesign(EMPTY), isEmptyApp(EMPTY)], [true, true]);
  assert.deepEqual([isEmptyDesign(ONE), isEmptyApp(ONE)], [false, false]);
  // An emptied design on loaded terrain keeps nothing to save but still has terrain to clear.
  const emptied = { ...EMPTY, dem_window: ONE.dem_window };
  assert.deepEqual([isEmptyDesign(emptied), isEmptyApp(emptied)], [true, false]);
});

await test("◀ ▶ are greyed with one proposal or route open, a cap without a route is greyed, a new plan opens at the easiest cap that holds a route, and Cut needs two neighbours", () => {
  assert.deepEqual([isBrowsable(0), isBrowsable(1), isBrowsable(2)], [false, false, true]);
  const route = { criteria: ["fewest_lifts", "shortest_slope"] };
  const routes = /** @type {import("../../../docs/js/protocol.mjs").Routes} */ (
    /** @type {unknown} */ ({
      blue: { fewest_lifts: null, shortest_slope: null },
      black: { fewest_lifts: route, shortest_slope: route },
    })
  );
  // One route that wins both criteria is one route to show, so the criteria are not browsed.
  assert.deepEqual([routeCount(routes, "blue"), routeCount(routes, "black")], [0, 1]);
  // Regression (owner): a plan opened at the cap the last one was left at, 🔵, and showed no route where only 🔴 and ⚫ held one.
  const harder = /** @type {import("../../../docs/js/protocol.mjs").Routes} */ (
    /** @type {unknown} */ ({
      blue: { fewest_lifts: null, shortest_slope: null },
      red: { fewest_lifts: route, shortest_slope: route },
      black: { fewest_lifts: route, shortest_slope: route },
    })
  );
  assert.equal(easiestCap(harder), "red");
  assert.equal(areNeighbours(ONE, new Set(["n1", "n2"])), true);
  assert.equal(areNeighbours(ONE, new Set(["n1", "n3"])), false);
  assert.equal(areNeighbours(ONE, new Set(["n2"])), false);
});

await test("the tools that read the built design are greyed while a build is pending", () => {
  const pending = [{ kind: /** @type {const} */ ("edit") }];
  assert.deepEqual(
    [canEnterTool(TWO, [], "route"), canEnterTool(TWO, pending, "route"), canEnterTool(TWO, pending, "ski")],
    [true, false, false],
  );
  assert.equal(canEnterTool(TWO, pending, "slope"), true);
});

await test("a greyed control names why by the rule that greys it, an offered one what it does, each in at most ten words", () => {
  const pending = [{ kind: /** @type {const} */ ("edit") }];
  assert.deepEqual(
    [undoNeed(EMPTY, []), undoNeed(ONE, pending), undoNeed(ONE, [])],
    ["Nothing to undo", "Waiting for the planner", null],
  );
  assert.deepEqual(
    [toolNeed(EMPTY, [], "slope"), toolNeed(ONE, [], "connect"), toolNeed(TWO, pending, "ski")],
    ["Load a resort first", "Load a second resort to connect", "Waiting for the planner"],
  );
  // An action in flight greys every control, whatever its own need.
  assert.deepEqual(
    [greyedBecause(true, null), greyedBecause(false, "Nothing to undo"), greyedBecause(false, null)],
    ["Waiting for the planner", "Nothing to undo", null],
  );
  assert.deepEqual(
    [titleOf("Undo the last change", null), titleOf("Undo the last change", "Nothing to undo")],
    ["Undo the last change", "Nothing to undo"],
  );
  assert.throws(() => {
    assertHintWords({ long: "one two three four five six seven eight nine ten eleven" }, "hints");
  }, /hints of more than 10 words: long/u);
});

await test("while the app boots, the search and every menu button but the fold are greyed, so no input meets a planner not yet started", () => {
  // Regression (owner): the page showed every tool offered while the runtime and the planner were still loading.
  const page = readFileSync(new URL("../../../docs/index.html", import.meta.url), "utf8");
  const controls = Array.from(page.matchAll(/<(?:button|input)\b[^>]*>/gu), ([tag]) => tag).filter((tag) =>
    /data-mode=|data-lift=|id="(?:undo|save|load|clear)"/u.test(tag),
  );
  assert.equal(controls.length, 15);
  assert.ok(
    controls.every((tag) => /\sdisabled[\s>]/u.test(tag)),
    "every menu button starts greyed",
  );
  assert.match(page, /id="search"\s+type="search"\s+disabled/u, "the search starts greyed");
  assert.doesNotMatch(page, /id="fold"[^>]*disabled/u, "the fold stays offered");
  // Each names why while greyed, by the reason the one rule gives every greyed control.
  assert.equal(REASON.starting, "The app is starting");
});
