// Building a lift or a slope never waits: the completing click draws the clicked line as a proposal at once, and the planner's reply replaces it.
import { STAND_IN_ID, proposalLines } from "../../../docs/js/state.mjs";
import assert from "node:assert/strict";
import { itemAt } from "../../../docs/js/strict.mjs";
import { liftMode } from "../../../docs/js/modes/lift.mjs";
import { slopeMode } from "../../../docs/js/modes/slope.mjs";
import { test } from "node:test";

/**
 * @typedef {import("../../../docs/js/main.mjs").App} App
 * @typedef {import("../../../docs/js/protocol.mjs").LonLat} LonLat
 * @typedef {import("../../../docs/vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} MapMouseEvent
 */

/** @type {LonLat} */
const TOP = [10.3, 46.9];
/** @type {LonLat} */
const BOTTOM = [10.31, 46.91];
const HEIGHT_M = 2000;
// A ridge between the stations, a gondola station's height over the terrain and the ink a slope stand-in is drawn in.
const RIDGE_M = 400;
const STATION_M = 6;
const INK_HEX = "#15251d";
// The screen pixels of a degree in the stand-in map's projection.
const PX_PER_DEGREE = 10_000;

/**
 * A click at a geographic point.
 * @param {LonLat} at - [lon, lat]
 * @returns {MapMouseEvent} the event
 */
const clickAt = ([lng, lat]) =>
  /** @type {MapMouseEvent} */ (
    /** @type {unknown} */ ({ lngLat: { lng, lat }, point: { x: lng * PX_PER_DEGREE, y: lat * PX_PER_DEGREE } })
  );

/**
 * A stand-in app whose action records the stand-in its first render shows and whose planner answers only once the test lets it.
 * @param {LonLat[]} sketch - the clicked points or the first station
 * @returns {{app: App, rendered: unknown[], answer: () => void, done: Promise<void>[]}} the app, the stand-in each action's first render showed, the planner's answer and the running actions
 */
const fakeApp = (sketch) => {
  /** @type {unknown[]} */
  const rendered = [];
  /** @type {Promise<void>[]} */
  const done = [];
  /** @type {{answer: () => void}} */
  const reply = {
    answer: () => {
      assert.fail("no request was sent");
    },
  };
  const app = {
    sketch,
    standIn: null,
    liftType: "gondola",
    view: {
      map: {
        project: (/** @type {LonLat} */ [lon, lat]) => ({ x: lon * PX_PER_DEGREE, y: lat * PX_PER_DEGREE }),
      },
    },
    act: async (/** @type {() => Promise<void>} */ work) => {
      // The action renders before its work starts, so this is what the completing click shows.
      rendered.push(app.standIn);
      const running = work();
      done.push(running);
      await running;
    },
    request: async () =>
      /** @type {Promise<{state: object}>} */ (
        new Promise((resolve) => {
          reply.answer = () => {
            resolve({ state: {} });
          };
        })
      ),
  };
  return {
    app: /** @type {App} */ (/** @type {unknown} */ (app)),
    rendered,
    answer: () => {
      reply.answer();
    },
    done,
  };
};

await test("the second station's click draws the lift as its straight line at once, and the planner's state replaces it", async () => {
  const { app, rendered, answer, done } = fakeApp([TOP]);
  const click = liftMode.click;
  assert.ok(click !== undefined);
  click(app, clickAt(BOTTOM));
  assert.deepEqual(rendered, [{ kind: "lift", type: "gondola", line: [TOP, BOTTOM] }]);
  assert.deepEqual(app.standIn, { kind: "lift", type: "gondola", line: [TOP, BOTTOM] });
  answer();
  await Promise.all(done);
  assert.equal(app.standIn, null);
});

await test("the double-click that finishes a sketch draws the slope as its sketched polyline at once, and the planner's state replaces it", async () => {
  const { app, rendered, answer, done } = fakeApp([TOP]);
  const dblclick = slopeMode.dblclick;
  assert.ok(dblclick !== undefined);
  dblclick(app, clickAt(BOTTOM));
  assert.deepEqual(rendered, [{ kind: "slope", line: [TOP, BOTTOM] }]);
  answer();
  await Promise.all(done);
  assert.equal(app.standIn, null);
});

/**
 * A state with one open proposal of one slope and one lift, and each type's station height.
 * @returns {import("../../../docs/js/protocol.mjs").State} the state
 */
const proposed = () =>
  /** @type {import("../../../docs/js/protocol.mjs").State} */ (
    /** @type {unknown} */ ({
      proposals: [
        {
          slopes: [
            {
              id: "p1-s0",
              class: "red",
              coords: [
                [...TOP, 0],
                [...BOTTOM, 0],
              ],
              width: [30, 30],
            },
          ],
          lifts: [
            {
              cable: [
                [...BOTTOM, 1],
                [...TOP, 2],
              ],
            },
          ],
        },
      ],
      station_heights: { gondola: STATION_M },
    })
  );

/**
 * A mountain between the stations, so a straight line between them would run through it.
 * @param {LonLat} point - [lon, lat]
 * @returns {number} the terrain height there, m
 */
const mountain = ([lon]) => HEIGHT_M + RIDGE_M * Math.sin((Math.PI * (lon - TOP[0])) / (BOTTOM[0] - TOP[0]));

await test("a slope's stand-in is drawn by the proposal layers' own code, after the open proposals' slopes, as the current one", () => {
  const { slopes, cables } = proposalLines({
    state: proposed(),
    currentProposal: 0,
    standIn: { kind: "slope", line: [TOP, BOTTOM] },
    colour: INK_HEX,
    heightAt: mountain,
  });
  assert.deepEqual(
    slopes.map((segment) => segment.properties.id),
    ["p1-s0", STAND_IN_ID],
  );
  const standIn = itemAt(slopes, -1);
  assert.deepEqual(standIn.properties, {
    id: STAND_IN_ID,
    fid: `${STAND_IN_ID}/0`,
    colour: INK_HEX,
    k: 0,
    current: true,
  });
  assert.deepEqual(standIn.geometry.coordinates, [TOP, BOTTOM]);
  assert.deepEqual(cables, [
    {
      cable: [
        [...BOTTOM, 1],
        [...TOP, 2],
      ],
      k: 0,
    },
  ]);
});

await test("a lift's stand-in runs at its station height over the terrain under it, never through the ground, as a proposal's lift", () => {
  const state = proposed();
  const { cables } = proposalLines({
    state,
    currentProposal: 0,
    standIn: { kind: "lift", type: "gondola", line: [TOP, BOTTOM] },
    colour: INK_HEX,
    heightAt: mountain,
  });
  const standIn = itemAt(cables, -1);
  assert.equal(standIn.k, null);
  assert.ok(standIn.cable.length > 2);
  assert.deepEqual(itemAt(standIn.cable, 0).slice(0, 2), TOP);
  assert.deepEqual(itemAt(standIn.cable, -1).slice(0, 2), BOTTOM);
  for (const point of standIn.cable) {
    assert.equal(itemAt(point, 2), mountain([itemAt(point, 0), itemAt(point, 1)]) + STATION_M);
  }
  // A point where the map holds no terrain draws no stand-in; the planner refuses that lift.
  const nowhere = proposalLines({
    state,
    currentProposal: 0,
    standIn: { kind: "lift", type: "gondola", line: [TOP, BOTTOM] },
    colour: INK_HEX,
    heightAt: () => null,
  });
  assert.deepEqual(nowhere.cables, [
    {
      cable: [
        [...BOTTOM, 1],
        [...TOP, 2],
      ],
      k: 0,
    },
  ]);
});
