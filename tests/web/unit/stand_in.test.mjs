// Building a lift or a slope never waits: the completing click draws the clicked line as a proposal at once, and the planner's reply replaces it.
import { STAND_IN_ID, standInCables, standInSegments } from "../../../docs/js/state.mjs";
import assert from "node:assert/strict";
import { liftMode } from "../../../docs/js/modes/lift.mjs";
import { slopeMode } from "../../../docs/js/modes/slope.mjs";
import { test } from "node:test";

/**
 * @typedef {import("../../../docs/js/protocol.mjs").LonLat} LonLat
 */

const TOP = /** @type {LonLat} */ ([10.3, 46.9]);
const BOTTOM = /** @type {LonLat} */ ([10.31, 46.91]);
const HEIGHT_M = 2000;

/**
 * A mouse event at a point.
 * @param {LonLat} point - the point
 * @returns {import("../../../docs/vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} the event
 */
const clickAt = ([lng, lat]) =>
  /** @type {import("../../../docs/vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} */ (
    /** @type {unknown} */ ({ lngLat: { lng, lat }, point: { x: lng * HEIGHT_M, y: lat * HEIGHT_M } })
  );

/**
 * An app whose action records what each of its renders shows and whose planner answers only when the test resolves it.
 * @param {LonLat[]} sketch - the held sketch or first station
 * @returns {{app: import("../../../docs/js/main.mjs").App, rendered: unknown[], answer: () => void, done: Promise<void>[]}} the app and its controls
 */
const fakeApp = (sketch) => {
  /** @type {unknown[]} */
  const rendered = [];
  /** @type {Promise<void>[]} */
  const done = [];
  /** @type {{resolve: () => void}} */
  const reply = { resolve: () => assert.fail("no request was sent") };
  const app = /** @type {import("../../../docs/js/main.mjs").App} */ (
    /** @type {unknown} */ ({
      sketch,
      standIn: null,
      liftType: "gondola",
      view: { map: { project: ([lon, lat]) => ({ x: lon * HEIGHT_M, y: lat * HEIGHT_M }) } },
      act: async (/** @type {() => Promise<void>} */ work) => {
        // The action's first render, before its work, is what the completing click shows.
        rendered.push(app.standIn);
        const running = work();
        done.push(running);
        await running;
      },
      request: async () =>
        new Promise((resolve) => {
          reply.resolve = () => {
            resolve({ state: {} });
          };
        }),
    })
  );
  return { app, rendered, answer: () => reply.resolve(), done };
};

test("the second station's click draws the lift as its straight line at once, and the planner's state replaces it", async () => {
  const { app, rendered, answer, done } = fakeApp([TOP]);
  liftMode.click?.(app, clickAt(BOTTOM));
  assert.deepEqual(rendered, [{ kind: "lift", line: [TOP, BOTTOM] }]);
  assert.deepEqual(app.standIn, { kind: "lift", line: [TOP, BOTTOM] });
  answer();
  await Promise.all(done);
  assert.equal(app.standIn, null);
});

test("the double-click that finishes a sketch draws the slope as its sketched polyline at once, and the planner's state replaces it", async () => {
  const { app, rendered, answer, done } = fakeApp([TOP]);
  slopeMode.dblclick?.(app, clickAt(BOTTOM));
  assert.deepEqual(rendered, [{ kind: "slope", line: [TOP, BOTTOM] }]);
  answer();
  await Promise.all(done);
  assert.equal(app.standIn, null);
});

test("a stand-in is drawn by the proposal layers: a slope's segments as the current proposal's, a lift's cable on the map's terrain", () => {
  const slope = { kind: /** @type {const} */ ("slope"), line: [TOP, BOTTOM] };
  const lift = { kind: /** @type {const} */ ("lift"), line: /** @type {[LonLat, LonLat]} */ ([TOP, BOTTOM]) };
  const [segment] = standInSegments(slope, "#15251d");
  assert.deepEqual(segment?.properties, { id: STAND_IN_ID, fid: `${STAND_IN_ID}/0`, colour: "#15251d", k: 0, current: true });
  assert.deepEqual(segment?.geometry.coordinates, [TOP, BOTTOM]);
  assert.deepEqual(standInSegments(lift, "#15251d"), []);
  assert.deepEqual(
    standInCables(lift, () => HEIGHT_M),
    [[[...TOP, HEIGHT_M], [...BOTTOM, HEIGHT_M]]],
  );
  // A station where the map holds no terrain draws no cable; the planner refuses that lift.
  assert.deepEqual(
    standInCables(lift, ([lon]) => (lon === TOP[0] ? HEIGHT_M : null)),
    [],
  );
  assert.deepEqual(standInCables(slope, () => HEIGHT_M), []);
  assert.deepEqual(standInCables(null, () => HEIGHT_M), []);
});
