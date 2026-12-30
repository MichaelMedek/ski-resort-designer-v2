// Building never waits: lifts placed, types changed and proposals accepted as fast as they are clicked each stand in at once, and the planner builds them one after another in the background (needs the cached DEM file). Each test holds the planner's requests in the page until its clicks are done, so the builds stand queued together whatever the planner's speed.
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
  waitSettled,
} from "./helpers.mjs";
import { expect, test } from "@playwright/test";
import { LIFT_NAME } from "../../../docs/js/planner.mjs";
import { defined, itemAt } from "../../../docs/js/strict.mjs";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {typeof globalThis & HarnessGlobals & { mostBuilding: number }} WatchedGlobals
 */

const ACTION_MS = 240_000;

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
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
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
  await watchBuilding(page);
  const done = await doneCount(page);
  await holdPlanner(page);
  // The type change, closing the lift's panel, the gondola tool and a new lift's two stations, without any wait.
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
