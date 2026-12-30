// Building never waits: lifts placed, types changed, nodes dragged, edits applied, objects deleted and proposals accepted or discarded as fast as they are clicked each stand in at once, and the planner builds them one after another in the background (needs the cached DEM file). Each test holds the planner's requests in the page until its input is done, so the builds stand queued together whatever the planner's speed.
import { FIXTURE_HF, HAS_DEM } from "./routes.mjs";
import {
  GRUENTEN,
  ZUGSPITZE,
  act,
  appState,
  clickAt,
  doneCount,
  enterMode,
  expectHealthy,
  holdPlanner,
  holdablePlanner,
  lasso,
  openApp,
  project,
  releaseHeld,
  searchAndLoad,
  viewport,
  waitDone,
  waitSettled,
} from "./helpers.mjs";
import {
  METRES_PER_DEGREE,
  areNeighbours,
  chainStretches,
  distanceBetween,
  metresBetween,
  metresPerLonAt,
} from "../../../docs/js/state.mjs";
import { expect, test } from "@playwright/test";
import { LIFT_NAME } from "../../../docs/js/planner.mjs";
import { defined, itemAt, present } from "../../../docs/js/strict.mjs";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {typeof globalThis & HarnessGlobals & { mostBuilding: number }} WatchedGlobals
 */

const ACTION_MS = 240_000;
// A dragged node's drops lie this far apart along its slope's last stretch, each farther than twice the merge distance from every other node and slope line, so neither snaps onto anything.
const DROP_STEP_M = 80;
const DROP_CLEAR_M = 100;
// How far a dropped node may stand from the point it was dropped on, a few pixels of the draped terrain.
const DROP_TOLERANCE_M = 15;
// The vertices back from a slope's end its last stretch is measured over.
const LAST_STRETCH_VERTICES = 3;
// The part of the screen the menu and the panel leave free, px from each edge.
const FREE_PX = { left: 470, right: 490, top: 100, bottom: 100 };
// How near the planner puts a node inserted at a click, as another node editor test reads it, in degrees.
const INSERT_TOLERANCE_DEG = 0.0002;

test.beforeEach(() => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
});

/**
 * Record, every frame, the most builds the planner's queue has held at once.
 * @param {Page} page - the app page
 */
async function watchBuilding(page) {
  await page.evaluate(() => {
    const harness = /** @type {WatchedGlobals} */ (globalThis);
    harness.mostBuilding = 0;
    const poll = () => {
      harness.mostBuilding = Math.max(harness.mostBuilding, harness.harnessApp.building.length);
      requestAnimationFrame(poll);
    };
    requestAnimationFrame(poll);
  });
}

/**
 * The most builds the planner's queue has held at once since the watch began.
 * @param {Page} page - the app page
 * @returns {Promise<number>} the count
 */
const mostBuilding = async (page) => page.evaluate(() => /** @type {WatchedGlobals} */ (globalThis).mostBuilding);

/**
 * The screen points of the top and bottom of the longest mapped run, between which every lift type is feasible.
 * @param {Page} page - the app page
 * @returns {Promise<{top: ScreenPoint, bottom: ScreenPoint}>} the points
 */
const runEnds = async (page) => {
  const { coords } = itemAt(
    (await appState(page)).slopes.toSorted((a, b) => b.stats.length - a.stats.length),
    0,
  );
  const [firstLon, firstLat] = itemAt(coords, 0);
  const [lastLon, lastLat] = itemAt(coords, -1);
  return { top: await project(page, lastLon, lastLat), bottom: await project(page, firstLon, firstLat) };
};

/**
 * The lifts of the state that are not among the given ids.
 * @param {Page} page - the app page
 * @param {Set<string>} before - the ids before
 * @returns {Promise<PlannerLift[]>} the new lifts
 */
const liftsAfter = async (page, before) => (await appState(page)).lifts.filter((lift) => !before.has(lift.id));

/**
 * The longest mapped run, whose ends the lift placements use.
 * @param {PlannerState} state - the planner state
 * @returns {PlannerSlope} the run
 */
const longestRun = (state) =>
  itemAt(
    state.slopes.toSorted((a, b) => b.stats.length - a.stats.length),
    0,
  );

/**
 * The screen point of a geographic one.
 * @param {Page} page - the app page
 * @param {readonly number[]} point - [lon, lat, …]
 * @returns {Promise<ScreenPoint>} the screen point
 */
const screenOf = async (page, point) => project(page, itemAt(point, 0), itemAt(point, 1));

/**
 * Whether a screen point lies on the part of the map the menu and the panel leave free.
 * @param {Page} page - the app page
 * @param {ScreenPoint} point - the point
 * @returns {boolean} true on the free map
 */
const isFree = (page, point) => {
  const { width, height } = viewport(page);
  return (
    point.x > FREE_PX.left &&
    point.x < width - FREE_PX.right &&
    point.y > FREE_PX.top &&
    point.y < height - FREE_PX.bottom
  );
};

/**
 * A node of the state by its id.
 * @param {PlannerState} state - the planner state
 * @param {string} id - the node
 * @returns {PlannerNode} the node
 */
const nodeOf = (state, id) =>
  defined(
    state.nodes.find((node) => node.id === id),
    `the node ${id}`,
  );

/**
 * Drag with the real mouse from one screen point to another, as the node editor moves a node.
 * @param {Page} page - the app page
 * @param {ScreenPoint} from - where the press is
 * @param {ScreenPoint} to - where the release is
 */
async function dragFromTo(page, from, to) {
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move((from.x + to.x) / 2, (from.y + to.y) / 2, { steps: 4 });
  await page.mouse.move(to.x, to.y, { steps: 4 });
  await page.mouse.up();
}

/**
 * A free end of a slope: its node, no station and the end of nothing else, and the slope's line from that end on.
 * @typedef {{slope: PlannerSlope, node: string, line: PlannerCoord[]}} FreeEnd
 */

/**
 * The free ends of the state's slopes.
 * @param {PlannerState} state - the planner state
 * @returns {FreeEnd[]} the ends
 */
const freeEnds = (state) =>
  state.slopes
    .flatMap((slope) => [
      { slope, node: itemAt(slope.chain, 0)[0], line: slope.coords },
      { slope, node: itemAt(slope.chain, -1)[0], line: slope.coords.toReversed() },
    ])
    .filter(({ node }) => {
      const end = nodeOf(state, node);
      return !end.is_station && end.degree === 1;
    });

/**
 * The two drops beyond a slope's free end along its last stretch, the second as far beyond the first as the first beyond the end, so the slope can follow each.
 * @param {FreeEnd} end - the end
 * @returns {[number, number][]} the drops, [lon, lat]
 */
const dropsBeyond = ({ line }) => {
  const tip = itemAt(line, 0);
  const back = itemAt(line, Math.min(line.length - 1, LAST_STRETCH_VERTICES));
  const [east, north] = metresBetween(back, tip);
  const length = Math.hypot(east, north);
  return [1, 2].map((step) => [
    itemAt(tip, 0) + (step * DROP_STEP_M * east) / length / metresPerLonAt(itemAt(tip, 1)),
    itemAt(tip, 1) + (step * DROP_STEP_M * north) / length / METRES_PER_DEGREE,
  ]);
};

/**
 * Whether a drop of a slope's free end lies clear of every other node and every other slope's line.
 * @param {PlannerState} state - the planner state
 * @param {FreeEnd} end - the dropped end
 * @param {readonly number[]} drop - the drop, [lon, lat]
 * @returns {boolean} true where nothing lies within the clearance
 */
const isClear = (state, { slope, node }, drop) =>
  state.nodes.every((other) => other.id === node || distanceBetween([other.lon, other.lat], drop) > DROP_CLEAR_M) &&
  state.slopes.every(
    (other) => other.id === slope.id || other.coords.every((vertex) => distanceBetween(vertex, drop) > DROP_CLEAR_M),
  );

/**
 * A free end of a slope not among `besides`, with two drops beyond it that lie clear of everything else and, like the end, on the free part of the map.
 * @param {Page} page - the app page
 * @param {ReadonlySet<string>} besides - the slopes whose ends are not dragged
 * @returns {Promise<{node: string, drops: [number, number][], screen: ScreenPoint[]}>} the end's node, its drops and the screen points of the end and the drops
 */
const freeDrag = async (page, besides) => {
  const state = await appState(page);
  const placed = await Promise.all(
    freeEnds(state)
      .filter((end) => !besides.has(end.slope.id))
      .filter((end) => dropsBeyond(end).every((drop) => isClear(state, end, drop)))
      .map(async (end) => {
        const drops = dropsBeyond(end);
        const screen = await Promise.all([itemAt(end.line, 0), ...drops].map(async (point) => screenOf(page, point)));
        return { node: end.node, drops, screen };
      }),
  );
  return defined(
    placed.find(({ screen }) => screen.every((point) => isFree(page, point))),
    "a free slope end with free drops beyond it",
  );
};

test("two lifts placed back to back are both built with their pylons, the second placed while the first is still being built", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const { top, bottom } = await runEnds(page);
  const before = new Set((await appState(page)).lifts.map((lift) => lift.id));
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.gondola }).click());
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  // Four clicks without any wait: no click is lost and none waits for the lift before it.
  for (const point of [top, bottom, top, bottom]) {
    await clickAt(page, point);
  }
  await releaseHeld(page, done + 3);
  await waitSettled(page, done + 3, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveCount(0);
  const added = await liftsAfter(page, before);
  expect(added.map((lift) => lift.type)).toEqual(["gondola", "gondola"]);
  for (const lift of added) {
    expect(lift.pylons.length).toBeGreaterThan(0);
  }
  expect(await mostBuilding(page)).toBe(2);
  await expectHealthy(page, errors);
});

test("a lift's type change stands in at once, and a lift placed right after it is built too, both with their pylons", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors, dialogs } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const { top, bottom } = await runEnds(page);
  const before = new Set((await appState(page)).lifts.map((lift) => lift.id));
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.gondola }).click());
  await act(page, async () => clickAt(page, top));
  await act(page, async () => clickAt(page, bottom));
  const lift = itemAt(await liftsAfter(page, before), 0);
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.gondola }).click());
  const [nearLon, nearLat] = itemAt(lift.cable, Math.max(1, Math.round(lift.cable.length * 0.1)));
  await act(page, async () => clickAt(page, await project(page, nearLon, nearLat)));
  const { name } = defined(
    (await appState(page)).lifts.find((candidate) => candidate.id === lift.id),
    `the placed lift ${lift.id}`,
  );
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  // The confirmed type change, closing the lift's panel, the gondola tool and a new lift's two stations, without any wait.
  await page.getByRole("button", { name: LIFT_NAME.chairlift }).click();
  await page.getByRole("button", { name: "✖️ Close" }).click();
  await page.getByRole("button", { name: LIFT_NAME.gondola }).click();
  await clickAt(page, top);
  await clickAt(page, bottom);
  await releaseHeld(page, done + 4);
  await waitSettled(page, done + 4, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveCount(0);
  const state = await appState(page);
  const retyped = defined(
    state.lifts.find((candidate) => candidate.id === lift.id),
    `the retyped lift ${lift.id}`,
  );
  expect(retyped.type).toBe("chairlift");
  const added = await liftsAfter(page, new Set([...before, lift.id]));
  expect(added.map((candidate) => candidate.type)).toEqual(["gondola"]);
  for (const built of [...added, retyped]) {
    expect(built.pylons.length).toBeGreaterThan(0);
  }
  expect(await mostBuilding(page)).toBe(2);
  // Only the built lift's type change asked first; placing a lift with a type button never asks.
  expect(dialogs.asked).toEqual([
    `Change the lift type of ${name} from ${LIFT_NAME.gondola} to ${LIFT_NAME.chairlift}?`,
  ]);
  await expectHealthy(page, errors);
});

test("three Extend proposals accepted as fast as clicks go are all accepted, each while the one before is still being built", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  // The open terrain around the Zugspitze offers extensions.
  await searchAndLoad(page, ZUGSPITZE);
  await enterMode(page, "🪄 Extend");
  await lasso(page);
  const proposed = await appState(page);
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  for (let accepted = 0; accepted < 3; accepted += 1) {
    await page.getByRole("button", { name: "✅ Accept", exact: true }).click();
  }
  await releaseHeld(page, done + 2);
  await waitSettled(page, done + 2, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveCount(0);
  const after = await appState(page);
  // Each accept is one undo step, so three steps prove three accepts.
  expect(after.undo_depth).toBe(proposed.undo_depth + 3);
  expect(after.lifts.length).toBeGreaterThan(proposed.lifts.length);
  expect(await mostBuilding(page)).toBe(3);
  await expectHealthy(page, errors);
});

test("two node drags back to back are both built, the second dragging the first one's stand-in while the planner still moves it", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🔗 Node editor");
  const before = await appState(page);
  const { node, drops, screen } = await freeDrag(page, new Set());
  const [start, first, second] = screen;
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  await dragFromTo(page, defined(start, "the end"), defined(first, "the first drop"));
  // The press of the next drag follows the release's action, so it lands on the node where its stand-in stands.
  await waitDone(page, done + 1);
  await dragFromTo(page, defined(first, "the first drop"), defined(second, "the second drop"));
  await releaseHeld(page, done + 1);
  await waitSettled(page, done + 1, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveCount(0);
  const after = await appState(page);
  // Each move is one undo step, so two steps prove two moves.
  expect(after.undo_depth).toBe(before.undo_depth + 2);
  const moved = nodeOf(after, node);
  expect(distanceBetween([moved.lon, moved.lat], itemAt(drops, 1))).toBeLessThan(DROP_TOLERANCE_M);
  expect(await mostBuilding(page)).toBe(2);
  await expectHealthy(page, errors);
});

test("a node drag stands in at once, and a lift placed right after it is built too, with its pylons", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const before = await appState(page);
  const { top, bottom } = await runEnds(page);
  await enterMode(page, "🔗 Node editor");
  const { node, drops, screen } = await freeDrag(page, new Set([longestRun(before).id]));
  const [start, first] = screen;
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  await dragFromTo(page, defined(start, "the end"), defined(first, "the first drop"));
  await waitDone(page, done + 1);
  // The gondola tool and the new lift's two stations, without any wait.
  await page.getByRole("button", { name: LIFT_NAME.gondola }).click();
  await clickAt(page, top);
  await clickAt(page, bottom);
  await releaseHeld(page, done + 3);
  await waitSettled(page, done + 3, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveCount(0);
  const after = await appState(page);
  expect(after.undo_depth).toBe(before.undo_depth + 2);
  const moved = nodeOf(after, node);
  expect(distanceBetween([moved.lon, moved.lat], itemAt(drops, 0))).toBeLessThan(DROP_TOLERANCE_M);
  const added = await liftsAfter(page, new Set(before.lifts.map((lift) => lift.id)));
  expect(added.map((lift) => lift.type)).toEqual(["gondola"]);
  expect(itemAt(added, 0).pylons.length).toBeGreaterThan(0);
  expect(await mostBuilding(page)).toBe(2);
  await expectHealthy(page, errors);
});

/**
 * Whether a node is a station of exactly one lift's end and no other lift's, so a press on it picks that lift's station.
 * @param {PlannerState} state - the planner state
 * @param {string} node - the node
 * @returns {boolean} true for a station of one lift alone
 */
const isSoleStation = (state, node) =>
  state.lifts.filter((lift) => lift.bottom === node || lift.top === node).length === 1;

/**
 * The vertex in the middle of a slope's longest stretch between two chain nodes, and that stretch's length.
 * @param {PlannerSlope} slope - the slope
 * @returns {{at: PlannerCoord, length: number}} the vertex and the stretch's length, m
 */
const middleOf = (slope) => {
  const stretches = chainStretches(slope).map(({ first, last }) => ({
    first,
    last,
    length: distanceBetween(itemAt(slope.coords, first), itemAt(slope.coords, last)),
  }));
  const { first, last, length } = itemAt(
    stretches.toSorted((a, b) => b.length - a.length),
    0,
  );
  return { at: itemAt(slope.coords, Math.round((first + last) / 2)), length };
};

/**
 * The node editor's inputs of one queue, all on the free part of the map: a node inserted in the middle of a slope's long stretch, a lift's top station dropped onto its bottom one, which the planner refuses, the top two nodes of another slope to cut apart, and the free end of a third slope of several segments to delete.
 * @param {Page} page - the app page
 * @param {PlannerState} state - the planner state
 * @returns {Promise<{insertAt: PlannerCoord, lift: PlannerLift, cut: [string, string], deleted: string, screens: Map<string, ScreenPoint>}>} the inputs, and every node's screen point
 */
const nodeEdits = async (page, state) => {
  const screens = new Map(
    await Promise.all(
      state.nodes.map(
        async (node) => /** @type {[string, ScreenPoint]} */ ([node.id, await project(page, node.lon, node.lat)]),
      ),
    ),
  );
  const shows = (/** @type {string} */ node) => isFree(page, defined(screens.get(node), `the node ${node}`));
  const lift = defined(
    state.lifts.find((candidate) =>
      [candidate.bottom, candidate.top].every((node) => isSoleStation(state, node) && shows(node)),
    ),
    "a lift whose stations are no other lift's, on the free map",
  );
  const deleted = defined(
    freeEnds(state).find((end) => end.slope.chain.length > 2 && shows(end.node)),
    "a slope of several segments with a free end on the free map",
  );
  const end = deleted.node;
  const cut = defined(
    state.slopes.find(
      (slope) =>
        slope.id !== deleted.slope.id && slope.chain.slice(0, 2).every(([node]) => node !== end && shows(node)),
    ),
    "another slope whose top two nodes lie on the free map",
  );
  const top = cut.chain.slice(0, 2).map(([node]) => node);
  const inserted = await Promise.all(
    state.slopes
      .filter((slope) => slope.id !== deleted.slope.id && slope.id !== cut.id)
      .map((slope) => middleOf(slope))
      .filter(({ length }) => length > 2 * DROP_CLEAR_M)
      .map(async ({ at }) => ({ at, screen: await screenOf(page, at) })),
  );
  const insert = defined(
    inserted.find(({ screen }) => isFree(page, screen)),
    "a third slope with a long stretch on the free map",
  );
  return { insertAt: insert.at, lift, cut: [itemAt(top, 0), itemAt(top, 1)], deleted: end, screens };
};

test("node editor edits queue back to back: an insert, a refused drag, a cut and a node deletion each follow at once, built or refused in turn", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🔗 Node editor");
  const before = await appState(page);
  const { insertAt, lift, cut, deleted, screens } = await nodeEdits(page, before);
  const at = (/** @type {string} */ node) => defined(screens.get(node), `the node ${node}`);
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  await clickAt(page, await screenOf(page, insertAt));
  // Each drag's press follows the action before it, so it lands on the node the map shows.
  await waitDone(page, done + 1);
  await dragFromTo(page, at(lift.top), at(lift.bottom));
  await waitDone(page, done + 2);
  // The cut and the deletion each take their nodes out of the selection at once, so the next nodes are selected for the next edit.
  await clickAt(page, at(cut[0]));
  await clickAt(page, at(cut[1]));
  await page.getByRole("button", { name: "✂️ Cut" }).click();
  await clickAt(page, at(deleted));
  await page.getByRole("button", { name: "🗑️ Delete node(s)" }).click();
  await releaseHeld(page, done + 6);
  await waitSettled(page, done + 6, ACTION_MS);
  // The refused drag names its reason once its turn came, and the edits after it are built.
  await expect(page.locator(".refusal")).toHaveText(
    "Both clicks hit the same station; a lift needs two different stations.",
  );
  const after = await appState(page);
  expect(after.undo_depth).toBe(before.undo_depth + 3);
  expect(
    after.nodes.some(
      (node) =>
        Math.hypot(node.lon - itemAt(insertAt, 0), node.lat - itemAt(insertAt, 1)) < INSERT_TOLERANCE_DEG &&
        before.nodes.every((old) => old.id !== node.id),
    ),
  ).toBe(true);
  expect(nodeOf(after, lift.bottom)).toEqual(nodeOf(before, lift.bottom));
  expect(nodeOf(after, lift.top)).toEqual(nodeOf(before, lift.top));
  expect(
    areNeighbours(
      /** @type {import("../../../docs/js/protocol.mjs").State} */ (/** @type {unknown} */ (after)),
      new Set(cut),
    ),
  ).toBe(false);
  expect(after.nodes.some((node) => node.id === deleted)).toBe(false);
  expect(await mostBuilding(page)).toBe(4);
  await expectHealthy(page, errors);
});

test("an edit applied and a lift deleted each stand in at once, and a lift placed right after them is built too", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const before = await appState(page);
  const { top, bottom } = await runEnds(page);
  const run = longestRun(before);
  await act(page, async () =>
    clickAt(page, await screenOf(page, itemAt(run.coords, Math.floor(run.coords.length / 2)))),
  );
  const slope = await page.evaluate(
    () => /** @type {typeof globalThis & HarnessGlobals} */ (globalThis).harnessApp.selectedId,
  );
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await page.locator(".edit-name").fill("Queued Run");
  // A lift near its bottom station, where the cable is close to the ground, on the free map.
  const cables = await Promise.all(
    before.lifts.map(async (candidate) => ({
      lift: candidate,
      point: await screenOf(page, itemAt(candidate.cable, Math.max(1, Math.round(candidate.cable.length * 0.1)))),
    })),
  );
  const { lift, point } = defined(
    cables.find((cable) => isFree(page, cable.point)),
    "a lift on the free map",
  );
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  await page.getByRole("button", { name: "✔️ Apply" }).click();
  await clickAt(page, point);
  // The click selects the lift once the apply's result is drawn, so its Delete is the lift's, never the slope's.
  await page.waitForFunction(
    (id) => /** @type {typeof globalThis & HarnessGlobals} */ (globalThis).harnessApp.selectedId === id,
    lift.id,
  );
  await page.getByRole("button", { name: "🗑️ Delete" }).click();
  await page.getByRole("button", { name: LIFT_NAME.gondola }).click();
  await clickAt(page, top);
  await clickAt(page, bottom);
  await releaseHeld(page, done + 5);
  await waitSettled(page, done + 5, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveCount(0);
  const after = await appState(page);
  expect(after.undo_depth).toBe(before.undo_depth + 3);
  expect(
    defined(
      after.slopes.find((candidate) => candidate.id === slope),
      `the slope ${String(slope)}`,
    ).name,
  ).toBe("Queued Run");
  expect(after.lifts.some((candidate) => candidate.id === lift.id)).toBe(false);
  const added = await liftsAfter(page, new Set(before.lifts.map((candidate) => candidate.id)));
  expect(added.map((candidate) => candidate.type)).toEqual(["gondola"]);
  expect(itemAt(added, 0).pylons.length).toBeGreaterThan(0);
  expect(await mostBuilding(page)).toBe(3);
  await expectHealthy(page, errors);
});

test("a proposal discarded and the next accepted as fast as clicks go: the discarded ones leave at once, and the accept is built", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  // The open terrain around the Zugspitze offers extensions.
  await searchAndLoad(page, ZUGSPITZE);
  await enterMode(page, "🪄 Extend");
  await lasso(page);
  const proposed = await appState(page);
  const shown = await page.evaluate(
    () => /** @type {typeof globalThis & HarnessGlobals} */ (globalThis).harnessApp.proposal,
  );
  // The first proposal no other builds on, shown with ▶, is the one discarded, alone; the one after it is then shown and accepted.
  const discarded = proposed.proposals.findIndex((proposal) =>
    proposed.proposals.every((other) => !other.depends_on.includes(proposal.id)),
  );
  expect(discarded).toBeGreaterThanOrEqual(0);
  expect(discarded).toBeLessThan(proposed.proposals.length - 1);
  const steps = (discarded - shown + proposed.proposals.length) % proposed.proposals.length;
  for (let step = 0; step < steps; step += 1) {
    await act(page, async () => page.getByRole("button", { name: "▶" }).click());
  }
  const gone = itemAt(proposed.proposals, discarded).id;
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  await page.getByRole("button", { name: "🗑️ Discard", exact: true }).click();
  await page.getByRole("button", { name: "✅ Accept", exact: true }).click();
  await releaseHeld(page, done + 1);
  await waitSettled(page, done + 1, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveCount(0);
  const after = await appState(page);
  // The accept is one undo step, and the discard none.
  expect(after.undo_depth).toBe(proposed.undo_depth + 1);
  expect(after.lifts.length).toBeGreaterThan(proposed.lifts.length);
  expect(after.proposals.map((proposal) => proposal.id)).not.toContain(gone);
  expect(await mostBuilding(page)).toBe(2);
  await expectHealthy(page, errors);
});

test("↩️ Undo, 💾 Save, 🗑️ Clear and 🤝 Connect are greyed exactly while they cannot act, every control that reads the built design while a build is held, and a press of Undo then changes nothing", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  const undo = page.getByRole("button", { name: "↩️ Undo" });
  const save = page.getByRole("button", { name: "💾 Save" });
  const clear = page.getByRole("button", { name: "🗑️ Clear" });
  const connect = page.getByRole("button", { name: "🤝 Connect", exact: true });
  // The empty app offers only the search and 📂 Load: every tool needs terrain, a design or two resorts, and there is nothing to undo, save or clear.
  await expect(undo).toBeDisabled();
  await expect(save).toBeDisabled();
  await expect(clear).toBeDisabled();
  for (const tool of await page.locator("#sidebar [data-mode], #sidebar [data-lift]").all()) {
    await expect(tool).toBeDisabled();
  }
  await expect(page.locator("#search")).toBeEnabled();
  await expect(page.getByRole("button", { name: "📂 Load" })).toBeEnabled();
  await searchAndLoad(page, GRUENTEN);
  await expect(save).toBeEnabled();
  await expect(clear).toBeEnabled();
  // A first load into the empty design is no undo step, and one resort loaded has nothing to connect it to.
  await expect(undo).toBeDisabled();
  await expect(connect).toBeDisabled();
  const before = await appState(page);
  const { top, bottom } = await runEnds(page);
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.gondola }).click());
  const done = await doneCount(page);
  await holdPlanner(page);
  await clickAt(page, top);
  await clickAt(page, bottom);
  await waitDone(page, done + 2);
  await expect(undo).toBeDisabled();
  // Every control that reads the built design is greyed while the build is held, so no input ever waits for the planner.
  const readers = [
    page.locator("#search"),
    page.getByRole("button", { name: "📂 Load" }),
    save,
    clear,
    page.getByRole("button", { name: "🧭 Route planner", exact: true }),
    page.getByRole("button", { name: "🏂 Ski", exact: true }),
  ];
  for (const reader of readers) {
    await expect(reader).toBeDisabled();
  }
  // A real press on the greyed Undo never queues and counts no action.
  const greyed = present(await undo.boundingBox(), "the greyed Undo");
  await clickAt(page, { x: greyed.x + greyed.width / 2, y: greyed.y + greyed.height / 2 });
  await releaseHeld(page, done + 1);
  await waitSettled(page, done + 1, ACTION_MS);
  await expect(undo).toBeEnabled();
  for (const reader of readers) {
    await expect(reader).toBeEnabled();
  }
  expect(await doneCount(page)).toBe(done + 2);
  const built = await appState(page);
  expect(built.undo_depth).toBe(before.undo_depth + 1);
  expect(built.lifts).toHaveLength(before.lifts.length + 1);
  // Offered again, Undo undoes the lift at once.
  await act(page, async () => undo.click());
  const undone = await appState(page);
  expect(undone.undo_depth).toBe(before.undo_depth);
  expect(undone.lifts.map((lift) => lift.id)).toEqual(before.lifts.map((lift) => lift.id));
  // A second resort offers Connect.
  await searchAndLoad(page, "Kranzegg");
  await expect(connect).toBeEnabled();
  await expectHealthy(page, errors);
});

test("leaving Extend right after a held accept enters the next tool at once with the proposals off the map, and the planner drops them once the queue drains", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  // The open terrain around the Zugspitze offers extensions.
  await searchAndLoad(page, ZUGSPITZE);
  await enterMode(page, "🪄 Extend");
  await lasso(page);
  const proposed = await appState(page);
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  await page.getByRole("button", { name: "✅ Accept", exact: true }).click();
  await page.getByRole("button", { name: "🔗 Node editor", exact: true }).click();
  // Both actions complete while the planner still holds every request, so leaving the tool waited for nothing.
  await waitDone(page, done + 2);
  expect(
    await page.evaluate(() => /** @type {typeof globalThis & HarnessGlobals} */ (globalThis).harnessApp.mode),
  ).toBe("nodes");
  await expect(page.locator("#panel-body")).toContainText("🔗 Node editor");
  await expect(page.getByRole("button", { name: "✅ Accept", exact: true })).toHaveCount(0);
  await releaseHeld(page, done + 1);
  await waitSettled(page, done + 1, ACTION_MS);
  const after = await appState(page);
  expect(after.proposals).toEqual([]);
  expect(after.undo_depth).toBe(proposed.undo_depth + 1);
  expect(after.lifts.length).toBeGreaterThan(proposed.lifts.length);
  expect(await mostBuilding(page)).toBe(2);
  await expectHealthy(page, errors);
});

/**
 * The nodes the map draws within a few pixels of a screen point.
 * @param {Page} page - the app page
 * @param {ScreenPoint} point - the point
 * @returns {Promise<unknown[]>} their ids
 */
const drawnNodesAt = async (page, point) =>
  page.evaluate(({ x, y }) => {
    const features =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.queryRenderedFeatures(
        [
          [x - 6, y - 6],
          [x + 6, y + 6],
        ],
        { layers: ["nodes"] },
      );
    return features.map((feature) => /** @type {unknown} */ (feature.properties["id"]));
  }, point);

test("a dragged node stays where the drag holds it while a queued build lands, and its drop is built after it", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🔗 Node editor");
  const before = await appState(page);
  const { insertAt } = await nodeEdits(page, before);
  const { node, drops, screen } = await freeDrag(page, new Set());
  const [start, first] = screen;
  const from = defined(start, "the end");
  const to = defined(first, "the first drop");
  const done = await doneCount(page);
  await holdPlanner(page);
  // An insert queued before the drag lands while the mouse still holds the node.
  await clickAt(page, await screenOf(page, insertAt));
  await waitDone(page, done + 1);
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move((from.x + to.x) / 2, (from.y + to.y) / 2, { steps: 4 });
  await page.mouse.move(to.x, to.y, { steps: 4 });
  await releaseHeld(page, done);
  await page.waitForFunction(
    () => /** @type {typeof globalThis & HarnessGlobals} */ (globalThis).harnessApp.building.length === 0,
  );
  await page.waitForFunction(
    () => /** @type {typeof globalThis & HarnessGlobals} */ (globalThis).harnessApp.drawing === 0,
  );
  // The insert's state redrew the nodes, and the dragged node still stands under the mouse.
  expect(await drawnNodesAt(page, to)).toContain(node);
  expect(await drawnNodesAt(page, from)).not.toContain(node);
  await page.mouse.up();
  await waitSettled(page, done + 1, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveCount(0);
  const after = await appState(page);
  expect(after.undo_depth).toBe(before.undo_depth + 2);
  const moved = nodeOf(after, node);
  expect(distanceBetween([moved.lon, moved.lat], itemAt(drops, 0))).toBeLessThan(DROP_TOLERANCE_M);
  await expectHealthy(page, errors);
});
