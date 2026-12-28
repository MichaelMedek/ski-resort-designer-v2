// After a resort load the camera frames the resort's lifts and slopes in the part of the screen the floating panels leave free, on a desktop and on a phone (needs the cached DEM file).
import { GRUENTEN, appState, expectHealthy, openApp, searchAndLoad } from "./helpers.mjs";
import { expect, test } from "@playwright/test";
import { FIXTURE_HF } from "./routes.mjs";
import { present } from "../../../docs/js/strict.mjs";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {{left: number, top: number, right: number, bottom: number}} Rect
 */

// The framed objects span at least two fifths of the free part's width or height, the share an overhead fit keeps once the flight tilts the camera.
const FILL_SHARE = 0.4;

/**
 * The screen box of every vertex of the design's slopes and lifts, as the map projects it.
 * @param {Page} page - the app page
 * @returns {Promise<Rect>} their screen box
 */
const objectsOnScreen = async (page) => {
  const state = await appState(page);
  const points = [...state.slopes.flatMap((slope) => slope.coords), ...state.lifts.flatMap((lift) => lift.cable)];
  return page.evaluate((lonLats) => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    const projected = lonLats.map(([lon, lat]) => map.project([lon, lat]));
    const xs = projected.map((point) => point.x);
    const ys = projected.map((point) => point.y);
    return { left: Math.min(...xs), top: Math.min(...ys), right: Math.max(...xs), bottom: Math.max(...ys) };
  }, points);
};

/**
 * Load Grünten, keep a screenshot, and check that its lifts and slopes lie wholly on the screen, none under the menu, and span most of the width or height of the part the menu, beside or above the map, leaves free.
 * @param {Page} page - the app page
 * @param {{name: string, menuSide: "left" | "top"}} layout - the screenshot's name and the side of the map the menu covers
 * @returns {Promise<string[]>} the console errors of the page
 */
const expectFramed = async (page, { name, menuSide }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await page.screenshot({ path: `test-results/camera-fit-${name}.png` });
  const screen = present(page.viewportSize(), "the viewport");
  const menu = present(await page.locator("#sidebar").boundingBox(), "the menu");
  const menuEnd = { left: menu.x + menu.width, top: menu.y + menu.height }[menuSide];
  const free = {
    width: screen.width - { left: menuEnd, top: 0 }[menuSide],
    height: screen.height - { left: 0, top: menuEnd }[menuSide],
  };
  const box = await objectsOnScreen(page);
  expect(box.left).toBeGreaterThanOrEqual(0);
  expect(box.top).toBeGreaterThanOrEqual(0);
  expect(box.right).toBeLessThanOrEqual(screen.width);
  expect(box.bottom).toBeLessThanOrEqual(screen.height);
  expect({ left: box.left, top: box.top }[menuSide]).toBeGreaterThanOrEqual(menuEnd);
  expect(Math.max((box.right - box.left) / free.width, (box.bottom - box.top) / free.height)).toBeGreaterThanOrEqual(
    FILL_SHARE,
  );
  return errors;
};

// Regression: the flight after a load padded the map by fixed amounts wider than a phone, so MapLibre refused it and the camera stayed over the whole Alps.
test("a loaded resort fills the part of a desktop screen beside the menu", async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 1000 });
  const errors = await expectFramed(page, { name: "desktop", menuSide: "left" });
  await expectHealthy(page, errors);
});

test.describe("on a phone", () => {
  test.use({ hasTouch: true, viewport: { width: 390, height: 844 } });

  test("a loaded resort fills the part of the screen below the menu", async ({ page }) => {
    const errors = await expectFramed(page, { name: "phone", menuSide: "top" });
    await expectHealthy(page, errors);
  });
});
