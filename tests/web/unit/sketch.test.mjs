// The lift, slope and route tools: between clicks a straight line follows the mouse from the last point, drawn only, with no planner request.
import assert from "node:assert/strict";
import { liftMode } from "../../../docs/js/modes/lift.mjs";
import { routeMode } from "../../../docs/js/modes/route.mjs";
import { slopeMode } from "../../../docs/js/modes/slope.mjs";
import { test } from "node:test";

/**
 * @typedef {import("../../../docs/js/main.mjs").App} App
 * @typedef {import("../../../docs/js/protocol.mjs").LonLat} LonLat
 * @typedef {import("../../../docs/vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} MapMouseEvent
 */

/**
 * A stand-in app with a sketch that records every previewed line and counts every action and request.
 * @param {LonLat[]} sketch - the clicked points
 * @returns {{app: App, previews: LonLat[][], calls: string[]}} the app, the previewed lines and the actions and requests it got
 */
const fakeApp = (sketch) => {
  /** @type {LonLat[][]} */
  const previews = [];
  /** @type {string[]} */
  const calls = [];
  const app = {
    sketch,
    view: {
      previewSketch: (/** @type {LonLat[]} */ points) => {
        previews.push(points);
      },
    },
    act: () => {
      calls.push("act");
    },
    request: (/** @type {string} */ method) => {
      calls.push(method);
    },
  };
  return { app: /** @type {App} */ (/** @type {unknown} */ (app)), previews, calls };
};

/**
 * A mouse move to a geographic point.
 * @param {LonLat} at - [lon, lat]
 * @returns {MapMouseEvent} the event
 */
const moveTo = ([lng, lat]) =>
  /** @type {MapMouseEvent} */ (/** @type {unknown} */ ({ lngLat: { lng, lat }, point: { x: 200, y: 150 } }));

/** @type {LonLat} */
const FIRST = [10.25, 46.95];
/** @type {LonLat} */
const SECOND = [10.3, 46.93];
/** @type {LonLat} */
const POINTER = [10.28, 46.9];

await test("before the first click no line follows the mouse in either tool", () => {
  for (const mode of [liftMode, slopeMode]) {
    const { app, previews, calls } = fakeApp([]);
    const move = mode.mousemove;
    assert.ok(move !== undefined);
    move(app, moveTo(POINTER));
    assert.deepEqual(previews, []);
    assert.deepEqual(calls, []);
  }
});

await test("after the first station a straight line follows the mouse from it, and nothing is planned", () => {
  const { app, previews, calls } = fakeApp([FIRST]);
  const move = liftMode.mousemove;
  assert.ok(move !== undefined);
  move(app, moveTo(SECOND));
  move(app, moveTo(POINTER));
  assert.deepEqual(previews, [
    [FIRST, SECOND],
    [FIRST, POINTER],
  ]);
  assert.deepEqual(app.sketch, [FIRST]);
  assert.deepEqual(calls, []);
});

await test("a slope sketch's line is carried straight on from its last point to the mouse, and nothing is planned", () => {
  const { app, previews, calls } = fakeApp([FIRST, SECOND]);
  const move = slopeMode.mousemove;
  assert.ok(move !== undefined);
  move(app, moveTo(POINTER));
  assert.deepEqual(previews, [[FIRST, SECOND, POINTER]]);
  assert.deepEqual(app.sketch, [FIRST, SECOND]);
  assert.deepEqual(calls, []);
});

/**
 * A stand-in app of the route planner with its chosen ends among two nodes, recording every previewed line and counting every action and request.
 * @param {string[]} routeEnds - the chosen start and end
 * @returns {{app: App, previews: LonLat[][], calls: string[]}} the app, the previewed lines and the actions and requests it got
 */
const routeApp = (routeEnds) => {
  const { app, previews, calls } = fakeApp([]);
  const nodes = [
    { id: "n1", lon: FIRST[0], lat: FIRST[1] },
    { id: "n2", lon: SECOND[0], lat: SECOND[1] },
  ];
  return { app: Object.assign(app, { routeEnds, state: { nodes } }), previews, calls };
};

await test("the route planner's line follows the mouse from the start only while the end is still to be clicked", () => {
  const move = routeMode.mousemove;
  assert.ok(move !== undefined);
  for (const ends of [[], ["n1", "n2"]]) {
    const { app, previews, calls } = routeApp(ends);
    move(app, moveTo(POINTER));
    assert.deepEqual(previews, []);
    assert.deepEqual(calls, []);
  }
  const { app, previews, calls } = routeApp(["n1"]);
  move(app, moveTo(SECOND));
  move(app, moveTo(POINTER));
  assert.deepEqual(previews, [
    [FIRST, SECOND],
    [FIRST, POINTER],
  ]);
  assert.deepEqual(app.routeEnds, ["n1"]);
  assert.deepEqual(calls, []);
});
