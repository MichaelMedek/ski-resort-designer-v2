// The lasso tools: the double-click that closes a lasso sends its one request, whether the planner answers or refuses it.
import { connectMode, extendMode } from "../../../docs/js/modes/extend.mjs";
import assert from "node:assert/strict";
import { test } from "node:test";

/**
 * @typedef {import("../../../docs/js/main.mjs").App} App
 */

/**
 * A stand-in app whose lasso request answers as given and counts every request it gets.
 * @param {object | null} reply - the planner's reply, null for a refusal
 * @returns {{app: App, requests: string[]}} the app and the methods it was asked for
 */
const fakeApp = (reply) => {
  /** @type {string[]} */
  const requests = [];
  const app = {
    sketch: [
      [10.25, 46.95],
      [10.3, 46.95],
    ],
    proposal: 2,
    view: { map: { project: () => ({ x: 0, y: 0 }) } },
    act: async (/** @type {() => Promise<void> | undefined} */ work) => {
      await work();
    },
    lassoTool: async (/** @type {string} */ method) => {
      requests.push(method);
      // The planner answers asynchronously, as the worker does.
      await Promise.resolve();
      return reply;
    },
  };
  return { app: /** @type {App} */ (/** @type {unknown} */ (app)), requests };
};

/**
 * The double-click that closes the lasso, far from the last vertex on screen.
 * @returns {import("../../../docs/vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} the event
 */
const closingClick = () =>
  /** @type {import("../../../docs/vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} */ (
    /** @type {unknown} */ ({ lngLat: { lng: 10.28, lat: 47 }, point: { x: 100, y: 100 } })
  );

await test("a refused lasso sends its request once and keeps the shown proposal", async () => {
  // Regression: the refusal branch asked the planner a second time, so a refused Connect or Extend ran twice.
  const { app, requests } = fakeApp(null);
  const dblclick = connectMode.dblclick;
  assert.ok(dblclick !== undefined);
  dblclick(app, closingClick());
  await new Promise(setImmediate);
  assert.deepEqual(requests, ["connect"]);
  assert.equal(app.proposal, 2);
  assert.deepEqual(app.sketch, []);
});

await test("an answered lasso sends its request once and opens its first proposal", async () => {
  const { app, requests } = fakeApp({ state: {} });
  const dblclick = extendMode.dblclick;
  assert.ok(dblclick !== undefined);
  dblclick(app, closingClick());
  await new Promise(setImmediate);
  assert.deepEqual(requests, ["extend"]);
  assert.equal(app.proposal, 0);
});
