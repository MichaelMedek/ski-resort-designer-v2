// Placing a lift, sketching a slope and choosing a route with the real mouse: between clicks a straight line follows the mouse from the last point, drawn only, until the click lands or the tool is left (needs the cached DEM file).
import { FIXTURE_HF, HAS_DEM } from "./routes.mjs";
import {
  GRUENTEN,
  act,
  appState,
  clickAt,
  doneCount,
  enterMode,
  expectHealthy,
  openApp,
  project,
  searchAndLoad,
  viewAndSettle,
  viewport,
} from "./helpers.mjs";
import { expect, test } from "@playwright/test";
import { LIFT_NAME } from "../../../docs/js/planner.mjs";
import { itemAt } from "../../../docs/js/strict.mjs";

/**
 * @typedef {import("@playwright/test").Page} Page
 */

// Shares of the way from the last clicked point to the mouse: one on the line that follows the mouse, one beyond the mouse, where the line has ended.
const ON_LINE = 0.75;
const BEYOND_POINTER = 1.25;
// Shares of the viewport where the mouse goes, clear of the menu on the left and the panel on the right.
const RIGHT = 0.65;
const UP = 0.25;
// Screen pixels around a point within which the drawn line counts as passing through it, about its half width.
const HIT_PX = 2;

test.beforeEach(() => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
});

/**
 * The screen point a share of the way from one point to another.
 * @param {ScreenPoint} from - the start
 * @param {ScreenPoint} to - the end
 * @param {number} share - the share of the way, beyond the end above 1
 * @returns {ScreenPoint} the point
 */
const along = (from, to, share) => ({ x: from.x + share * (to.x - from.x), y: from.y + share * (to.y - from.y) });

/**
 * Whether the map draws the sketch's line through each screen point.
 * @param {Page} page - the app page
 * @param {ScreenPoint[]} points - the screen points
 * @returns {Promise<boolean[]>} per point, whether the line passes there
 */
const sketchLineAt = async (page, points) =>
  page.evaluate(
    ({ shown, reach }) =>
      shown.map(
        ({ x, y }) =>
          /** @type {typeof globalThis & HarnessGlobals} */
          (globalThis).harnessApp.view.map.queryRenderedFeatures(
            [
              [x - reach, y - reach],
              [x + reach, y + reach],
            ],
            { layers: ["sketch"] },
          ).length > 0,
      ),
    { shown: points, reach: HIT_PX },
  );

test("a straight line follows the mouse from a lift's first station and a slope sketch's last point, without planning, until the click lands or the tool is left", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const run = itemAt(
    (await appState(page)).slopes.toSorted((a, b) => b.stats.length - a.stats.length),
    0,
  );
  const [lon, lat] = itemAt(run.coords, -1);
  await viewAndSettle(page, { center: [lon, lat], zoom: 15, pitch: 0, bearing: 0 });
  const { width, height } = viewport(page);
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.chairlift }).click());
  const station = await project(page, lon, lat);
  await act(page, async () => clickAt(page, station));
  const done = await doneCount(page);
  const right = { x: RIGHT * width, y: station.y };
  const up = { x: station.x, y: UP * height };
  await page.mouse.move(right.x, right.y);
  await expect
    .poll(async () => sketchLineAt(page, [along(station, right, ON_LINE), along(station, right, BEYOND_POINTER)]))
    .toEqual([true, false]);
  // The line follows the mouse: it leaves where the mouse was and ends where it is.
  await page.mouse.move(up.x, up.y);
  await expect
    .poll(async () =>
      sketchLineAt(page, [
        along(station, up, ON_LINE),
        along(station, up, BEYOND_POINTER),
        along(station, right, ON_LINE),
      ]),
    )
    .toEqual([true, false, false]);
  // Moving the mouse is no action: nothing is asked of the planner.
  expect(await doneCount(page)).toBe(done);
  // The line disappears once the second station's click lands.
  await act(page, async () => clickAt(page, up));
  expect(await sketchLineAt(page, [along(station, up, ON_LINE)])).toEqual([false]);
  // A slope sketch's line is carried on from its last point to the mouse, and leaving the tool by its button again clears it.
  await enterMode(page, "⛷️ Slope");
  const first = along(station, up, ON_LINE);
  const last = along(station, right, ON_LINE);
  await act(page, async () => clickAt(page, first));
  await act(page, async () => clickAt(page, last));
  const pointer = { x: station.x, y: station.y + (station.y - up.y) / 2 };
  await page.mouse.move(pointer.x, pointer.y);
  await expect
    .poll(async () =>
      sketchLineAt(page, [
        along(first, last, 1 / 2),
        along(last, pointer, ON_LINE),
        along(last, pointer, BEYOND_POINTER),
      ]),
    )
    .toEqual([true, true, false]);
  await enterMode(page, "⛷️ Slope");
  expect(await sketchLineAt(page, [along(first, last, 1 / 2), along(last, pointer, ON_LINE)])).toEqual([false, false]);
  await expectHealthy(page, errors);
});

test("the route planner draws a straight line from its start to the mouse, without planning, until the end is clicked", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const state = await appState(page);
  const lift = itemAt(state.lifts, 0);
  const top = itemAt(
    state.nodes.filter((node) => node.id === lift.top),
    0,
  );
  const bottom = itemAt(
    state.nodes.filter((node) => node.id === lift.bottom),
    0,
  );
  await viewAndSettle(page, { center: [top.lon, top.lat], zoom: 16, pitch: 0, bearing: 0 });
  await enterMode(page, "🧭 Route planner");
  const { width } = viewport(page);
  const start = await project(page, top.lon, top.lat);
  const right = { x: RIGHT * width, y: start.y };
  // Before the start is chosen no line follows the mouse.
  await page.mouse.move(right.x, right.y);
  expect(await sketchLineAt(page, [along(start, right, ON_LINE)])).toEqual([false]);
  await act(page, async () => clickAt(page, start));
  const done = await doneCount(page);
  await page.mouse.move(right.x, right.y + 1);
  await expect
    .poll(async () => sketchLineAt(page, [along(start, right, ON_LINE), along(start, right, BEYOND_POINTER)]))
    .toEqual([true, false]);
  // Moving the mouse is no action: nothing is asked of the planner.
  expect(await doneCount(page)).toBe(done);
  // The line disappears once the click on the end lands, and the routes are planned.
  await act(page, async () => clickAt(page, await project(page, bottom.lon, bottom.lat)));
  expect(await sketchLineAt(page, [along(start, right, ON_LINE)])).toEqual([false]);
  await expect(page.locator(".refusal")).toHaveCount(0);
  expect(await page.locator("#panel-body .browse").count()).toBeGreaterThan(0);
  await expectHealthy(page, errors);
});
