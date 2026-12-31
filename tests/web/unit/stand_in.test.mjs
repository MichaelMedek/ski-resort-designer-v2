// Building never waits: the completing click, the release of a dragged node and every other edit hand their stand-in to a background build at once, the proposal layers draw every build in the queue, the map shows what the builds hold as they leave it, and the planner's reply replaces each.
import {
  STAND_IN_ID,
  deletedObjects,
  offeredProposals,
  proposalLines,
  queuedType,
  shownDesign,
  standingLifts,
} from "../../../docs/js/state.mjs";
import assert from "node:assert/strict";
import { itemAt } from "../../../docs/js/strict.mjs";
import { keepState } from "../../../docs/js/modes/common.mjs";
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
// The stand-in map shows a node to a pointer within this, px, and a click lands this far beside one.
const HIT_PX = 6;
const BESIDE_PX = 2;
// A node the stand-in map shows, away from both stations.
const NODE = Object.freeze({ id: "n1", lon: 10.305, lat: 46.905 });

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
 * A stand-in app whose actions run their work at once, record whether it finished without waiting, and whose builds record what they were handed; its map shows the given nodes to a pointer within HIT_PX.
 * @param {LonLat[]} sketch - the clicked points or the first station
 * @param {{id: string, lon: number, lat: number}[]} nodes - the nodes the map shows
 * @returns {{app: App, builds: unknown[], waited: boolean[]}} the app, each build's stand-in, method and arguments, and whether each action waited on anything
 */
const fakeApp = (sketch, nodes) => {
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
      hit: (/** @type {{x: number, y: number}} */ { x, y }) =>
        nodes
          .filter((node) => Math.hypot(node.lon * PX_PER_DEGREE - x, node.lat * PX_PER_DEGREE - y) <= HIT_PX)
          .map((node) => ({
            properties: { id: node.id },
            geometry: { type: "Point", coordinates: [node.lon, node.lat] },
          })),
    },
    state: { nodes },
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
  const { app, builds, waited } = fakeApp([TOP], []);
  const click = liftMode.click;
  assert.ok(click !== undefined);
  click(app, clickAt(BOTTOM));
  click(app, clickAt(TOP));
  click(app, clickAt(BOTTOM));
  assert.deepEqual(builds, [
    [
      { kind: "lift", type: "gondola", line: [TOP, BOTTOM] },
      "place_lift",
      { a: TOP, b: BOTTOM, type: "gondola" },
      keepState,
    ],
    [
      { kind: "lift", type: "gondola", line: [TOP, BOTTOM] },
      "place_lift",
      { a: TOP, b: BOTTOM, type: "gondola" },
      keepState,
    ],
  ]);
  // No action waits on the planner: each completes as soon as its stand-in is handed over.
  assert.deepEqual(waited, [false, false, false]);
});

await test("the double-click that finishes a sketch builds the slope in the background from its sketched polyline", () => {
  const { app, builds, waited } = fakeApp([TOP], []);
  const dblclick = slopeMode.dblclick;
  assert.ok(dblclick !== undefined);
  dblclick(app, clickAt(BOTTOM));
  assert.deepEqual(builds, [
    [{ kind: "slope", line: [TOP, BOTTOM] }, "route_slope", { sketch: [TOP, BOTTOM] }, keepState],
  ]);
  assert.deepEqual(app.sketch, []);
  assert.deepEqual(waited, [false]);
});

await test("a lift's station or a slope's point clicked beside a node the map shows is placed exactly on that node", () => {
  /** @type {LonLat} */
  const beside = [NODE.lon + BESIDE_PX / PX_PER_DEGREE, NODE.lat];
  /** @type {LonLat} */
  const onNode = [NODE.lon, NODE.lat];
  const lift = fakeApp([], [NODE]);
  const click = liftMode.click;
  assert.ok(click !== undefined);
  click(lift.app, clickAt(beside));
  assert.deepEqual(lift.app.sketch, [onNode]);
  click(lift.app, clickAt(BOTTOM));
  assert.deepEqual(lift.builds, [
    [
      { kind: "lift", type: "gondola", line: [onNode, BOTTOM] },
      "place_lift",
      { a: onNode, b: BOTTOM, type: "gondola" },
      keepState,
    ],
  ]);
  const slope = fakeApp([TOP], [NODE]);
  const dblclick = slopeMode.dblclick;
  assert.ok(dblclick !== undefined);
  dblclick(slope.app, clickAt(beside));
  assert.deepEqual(slope.builds, [
    [{ kind: "slope", line: [TOP, onNode] }, "route_slope", { sketch: [TOP, onNode] }, keepState],
  ]);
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
      nodes: [],
      slopes: [],
      lifts: [],
      hub_links: [],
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

// A slope of three chain nodes, its middle one also a lift's bottom station, and a walk from that station.
/** @type {LonLat} */
const MIDDLE = [10.305, 46.905];
/** @type {LonLat} */
const LIFT_TOP = [10.32, 46.9];
/** @type {LonLat} */
const DROPPED = [10.306, 46.903];

/**
 * A node of the test design at a point.
 * @param {string} id - its id
 * @param {LonLat} point - [lon, lat]
 * @returns {{id: string, lon: number, lat: number, z: number}} the node
 */
const designNode = (id, [lon, lat]) => ({ id, lon, lat, z: HEIGHT_M });

/**
 * A design whose slope s1 runs from n1 through n2 to n3 with a vertex between each pair, and whose gondola l1 rides from n2 to n4, with a walk from n2 to n3.
 * @returns {import("../../../docs/js/protocol.mjs").State} the state
 */
const design = () =>
  /** @type {import("../../../docs/js/protocol.mjs").State} */ (
    /** @type {unknown} */ ({
      ...proposed(),
      nodes: [designNode("n1", TOP), designNode("n2", MIDDLE), designNode("n3", BOTTOM), designNode("n4", LIFT_TOP)],
      slopes: [
        {
          id: "s1",
          class: "red",
          coords: [
            [...TOP, 0],
            [10.302, 46.902, 0],
            [...MIDDLE, 0],
            [10.308, 46.908, 0],
            [...BOTTOM, 0],
          ],
          width: [30, 30, 30, 30, 30],
          chain: [
            ["n1", 0],
            ["n2", 2],
            ["n3", 4],
          ],
        },
      ],
      lifts: [{ id: "l1", type: "gondola", bottom: "n2", top: "n4", cable: [], pylons: [] }],
      hub_links: [{ a: "n2", b: "n3", a_lonlat: MIDDLE, b_lonlat: BOTTOM, both_ways: true }],
    })
  );

await test("a moved node stands where it was dropped, and its slopes and lifts stand in for themselves until the planner has moved it", () => {
  const state = design();
  const building = [{ kind: /** @type {const} */ ("move"), node: "n2", to: DROPPED }];
  const shown = shownDesign(state, building);
  // The node shows where it was dropped; the slope and the lift at it, and the walk from it, leave the design as drawn.
  assert.deepEqual(
    shown.nodes.map((node) => [node.id, node.lon, node.lat]),
    [
      ["n1", ...TOP],
      ["n2", ...DROPPED],
      ["n3", ...BOTTOM],
      ["n4", ...LIFT_TOP],
    ],
  );
  assert.deepEqual([shown.slopes, shown.lifts, shown.hub_links], [[], [], []]);
  const { slopes, cables } = proposalLines({
    state,
    currentProposal: 0,
    building,
    colour: INK_HEX,
    heightAt: mountain,
  });
  // The offered proposal, then the slope's stand-in: straight from each neighbour of the moved node to its new place.
  const standIn = slopes.filter((segment) => segment.properties.id === STAND_IN_ID);
  assert.deepEqual(
    standIn.map((segment) => segment.geometry.coordinates),
    [
      [TOP, DROPPED],
      [DROPPED, BOTTOM],
    ],
  );
  assert.ok(standIn.every((segment) => segment.properties.current === true));
  // The lift's stand-in runs from the dropped station to its top at its station height over the terrain under it.
  const lift = itemAt(cables, -1);
  assert.equal(lift.k, null);
  assert.deepEqual(itemAt(lift.cable, 0), [...DROPPED, mountain(DROPPED) + STATION_M]);
  assert.deepEqual(itemAt(lift.cable, -1), [...LIFT_TOP, mountain(LIFT_TOP) + STATION_M]);
});

await test("a node moved twice stands where its last move takes it, and a slope stretch with no moved end keeps its line", () => {
  const state = design();
  const building = [
    { kind: /** @type {const} */ ("move"), node: "n3", to: MIDDLE },
    { kind: /** @type {const} */ ("move"), node: "n3", to: DROPPED },
  ];
  assert.deepEqual(
    shownDesign(state, building).nodes.map((node) => [node.lon, node.lat]),
    [TOP, MIDDLE, DROPPED, LIFT_TOP],
  );
  // The lift has no station at the moved node, so it shows as it is.
  assert.deepEqual(
    shownDesign(state, building).lifts.map((lift) => lift.id),
    ["l1"],
  );
  const { slopes } = proposalLines({ state, currentProposal: 0, building, colour: INK_HEX, heightAt: mountain });
  assert.deepEqual(
    slopes.filter((segment) => segment.properties.id === STAND_IN_ID).map((segment) => segment.geometry.coordinates),
    [
      [TOP, [10.302, 46.902]],
      [[10.302, 46.902], MIDDLE],
      [MIDDLE, DROPPED],
    ],
  );
});

await test("a lift retyped and moved stands in once, at its queued type's station height between its stations where the queue takes them", () => {
  const state = { ...design(), station_heights: { gondola: STATION_M, chairlift: 2 * STATION_M } };
  const lift = itemAt(state.lifts, 0);
  const building = [
    { kind: /** @type {const} */ ("retype"), lift: "l1", type: /** @type {const} */ ("chairlift") },
    { kind: /** @type {const} */ ("move"), node: "n2", to: DROPPED },
  ];
  assert.equal(queuedType(lift, building), "chairlift");
  const { cables } = proposalLines({ state, currentProposal: 0, building, colour: INK_HEX, heightAt: mountain });
  const standIns = cables.filter((cable) => cable.k === null);
  assert.equal(standIns.length, 1);
  assert.deepEqual(itemAt(itemAt(standIns, 0).cable, 0), [...DROPPED, mountain(DROPPED) + 2 * STATION_M]);
});

await test("a delete in the queue takes its object off the map at once, draws nothing for it, and no selection keeps it", () => {
  const state = design();
  const building = [
    { kind: /** @type {const} */ ("move"), node: "n2", to: DROPPED },
    { kind: /** @type {const} */ ("delete"), id: "l1" },
  ];
  assert.deepEqual([...deletedObjects(state, building)], ["l1"]);
  assert.deepEqual(shownDesign(state, building).lifts, []);
  // The lift's top station, which nothing else uses, leaves with it; the slope's nodes stay.
  assert.deepEqual(
    shownDesign(state, building).nodes.map((node) => node.id),
    ["n1", "n2", "n3"],
  );
  // A lift the queue only rebuilds still stands, so a hub keeps its station dots while it rebuilds.
  assert.deepEqual(
    standingLifts(state, [{ kind: /** @type {const} */ ("move"), node: "n2", to: DROPPED }]).map((lift) => lift.id),
    ["l1"],
  );
  assert.deepEqual(standingLifts(state, building), []);
  // The moved slope still stands in, the deleted lift does not.
  const { cables } = proposalLines({ state, currentProposal: 0, building, colour: INK_HEX, heightAt: mountain });
  assert.deepEqual(
    cables.map((cable) => cable.k),
    [0],
  );
});

await test("a discard in the queue takes its proposals out of the offered ones at once and draws nothing for them, as an edit does", () => {
  const open = itemAt(proposed().proposals, 0);
  const state = {
    ...design(),
    proposals: [
      { ...open, id: "p1", depends_on: [] },
      { ...open, id: "p2", depends_on: ["p1"] },
      { ...open, id: "p3", depends_on: [] },
    ],
  };
  const building = [
    { kind: /** @type {const} */ ("discard"), ids: ["p1", "p2"] },
    { kind: /** @type {const} */ ("edit") },
  ];
  assert.deepEqual(
    offeredProposals(state, building).map((proposal) => proposal.id),
    ["p3"],
  );
  const { cables } = proposalLines({ state, currentProposal: 0, building, colour: INK_HEX, heightAt: mountain });
  assert.deepEqual(
    cables.map((cable) => cable.k),
    [0],
  );
  assert.deepEqual(shownDesign(state, building).slopes, state.slopes);
});
