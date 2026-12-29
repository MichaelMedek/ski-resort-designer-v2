// Building never waits: the completing click hands its stand-in to a background build at once, the proposal layers draw every build in the queue, and the planner's reply replaces each.
import { STAND_IN_ID, offeredProposals, proposalLines } from "../../../docs/js/state.mjs";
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
 * A stand-in app whose actions run their work at once, record whether it finished without waiting, and whose builds record what they were handed.
 * @param {LonLat[]} sketch - the clicked points or the first station
 * @returns {{app: App, builds: unknown[], waited: boolean[]}} the app, each build's stand-in, method and arguments, and whether each action waited on anything
 */
const fakeApp = (sketch) => {
  /** @type {unknown[]} */
  const builds = [];
  /** @type {boolean[]} */
  const waited = [];
  const app = {
    sketch,
    liftType: "gondola",
    view: {
      map: {
        project: (/** @type {LonLat} */ [lon, lat]) => ({ x: lon * PX_PER_DEGREE, y: lat * PX_PER_DEGREE }),
      },
    },
    act: async (/** @type {() => Promise<void> | undefined} */ work) => {
      waited.push(work() !== undefined);
      await Promise.resolve();
    },
    build: (/** @type {unknown[]} */ ...handed) => {
      builds.push(handed);
    },
  };
  return { app: /** @type {App} */ (/** @type {unknown} */ (app)), builds, waited };
};

await test("the second station's click builds the lift in the background from its straight line, so the next lift is placed at once", () => {
  const { app, builds, waited } = fakeApp([TOP]);
  const click = liftMode.click;
  assert.ok(click !== undefined);
  click(app, clickAt(BOTTOM));
  click(app, clickAt(TOP));
  click(app, clickAt(BOTTOM));
  assert.deepEqual(builds, [
    [{ kind: "lift", type: "gondola", line: [TOP, BOTTOM] }, "place_lift", { a: TOP, b: BOTTOM, type: "gondola" }],
    [{ kind: "lift", type: "gondola", line: [TOP, BOTTOM] }, "place_lift", { a: TOP, b: BOTTOM, type: "gondola" }],
  ]);
  // No action waits on the planner: each completes as soon as its stand-in is handed over.
  assert.deepEqual(waited, [false, false, false]);
});

await test("the double-click that finishes a sketch builds the slope in the background from its sketched polyline", () => {
  const { app, builds, waited } = fakeApp([TOP]);
  const dblclick = slopeMode.dblclick;
  assert.ok(dblclick !== undefined);
  dblclick(app, clickAt(BOTTOM));
  assert.deepEqual(builds, [[{ kind: "slope", line: [TOP, BOTTOM] }, "route_slope", { sketch: [TOP, BOTTOM] }]]);
  assert.deepEqual(app.sketch, []);
  assert.deepEqual(waited, [false]);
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
    building: [{ kind: "slope", line: [TOP, BOTTOM] }],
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
    building: [{ kind: "lift", type: "gondola", line: [TOP, BOTTOM] }],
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
    building: [{ kind: "lift", type: "gondola", line: [TOP, BOTTOM] }],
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

await test("an accept in the planner's queue takes its proposals out of the offered ones and draws them as its stand-in, the current one", () => {
  const open = itemAt(proposed().proposals, 0);
  const first = { ...open, id: "p1", depends_on: [] };
  const second = { ...open, id: "p2", depends_on: ["p1"] };
  const state = { ...proposed(), proposals: [first, second, { ...open, id: "p3", depends_on: [] }] };
  const building = [{ kind: /** @type {const} */ ("accept"), ids: ["p2", ...second.depends_on] }];
  assert.deepEqual(
    offeredProposals(state, building).map((proposal) => proposal.id),
    ["p3"],
  );
  const { slopes, cables } = proposalLines({
    state,
    currentProposal: 0,
    building,
    colour: INK_HEX,
    heightAt: mountain,
  });
  // The offered proposal first, at index 0, then the accepted ones as the stand-in, all drawn as the current proposal.
  assert.deepEqual(
    cables.map((cable) => cable.k),
    [0, null, null],
  );
  assert.ok(slopes.every((segment) => segment.properties.current === true));
});
