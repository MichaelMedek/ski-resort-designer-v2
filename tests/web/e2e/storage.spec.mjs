/*
The design the browser keeps, with real input against routed fixtures (needs the cached DEM file): a reload restores it exactly by the design-file load path, downloading only its own resort and terrain once each; 🗑️ Clear empties the app for good; a kept design that cannot load never locks the app; and loading a design file over a design asks first.
*/
import { FIXTURE_HF, HAS_DEM } from "./routes.mjs";
import {
  GRUENTEN,
  act,
  appState,
  booted,
  clickAt,
  expectHealthy,
  openApp,
  project,
  searchAndLoad,
} from "./helpers.mjs";
import { expect, test } from "@playwright/test";
import { DESIGN_KEY } from "../../../docs/js/store.mjs";
import { itemAt } from "../../../docs/js/strict.mjs";
import { readFileSync } from "node:fs";

/**
 * @typedef {import("@playwright/test").Page} Page
 */

const GRUENTEN_ID = "7b2a59ce0b8fe5294ef35d77fe24f11f7f09c797";
const KRANZEGG = "Kranzegg";
const DEM_FILE = "/alps_dem.tif";
const AREA_FILE_URL = /\/areas\/[\da-f]{2}\/[\da-f]{40}\.geojson$/u;

test.beforeEach(() => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
});

/**
 * The design file the browser keeps, null while it keeps none.
 * @param {Page} page - the app page
 * @returns {Promise<string | null>} the kept design file
 */
const keptDesign = async (page) => page.evaluate((key) => localStorage.getItem(key), DESIGN_KEY);

/**
 * Download the design with 💾 Save, as an action, and read the file.
 * @param {Page} page - the app page
 * @param {string} file - where to keep the file
 * @returns {Promise<string>} the design file
 */
async function savedText(page, file) {
  const downloads = page.waitForEvent("download");
  await act(page, async () => page.getByRole("button", { name: "💾 Save" }).click());
  await (await downloads).saveAs(file);
  return readFileSync(file, "utf8");
}

/**
 * Rename the longest slope with ✏️ Edit, so the design holds an edit of the user's.
 * @param {Page} page - the app page
 * @param {string} name - the new name
 */
async function renameLongestSlope(page, name) {
  const slope = itemAt(
    (await appState(page)).slopes.toSorted((a, b) => b.stats.length - a.stats.length),
    0,
  );
  const [lon, lat] = itemAt(slope.coords, Math.floor(slope.coords.length / 2));
  await act(page, async () => clickAt(page, await project(page, lon, lat)));
  await expect(page.locator("#panel")).toContainText("⛷️ Slope");
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await page.locator(".edit-name").fill(name);
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  expect((await appState(page)).slopes.map((edited) => edited.name)).toContain(name);
}

/**
 * Run an action that starts the page anew and wait until the new page has booted.
 * @param {Page} page - the app page
 * @param {() => Promise<unknown>} action - the action, such as a click on Reload
 */
async function startedAnew(page, action) {
  await Promise.all([page.waitForEvent("load"), action()]);
  await booted(page);
}

/**
 * Check that the app is at its start: nothing loaded, no design kept, and the welcome card shown.
 * @param {Page} page - the app page
 */
async function expectEmpty(page) {
  await expect(page.locator("#crash")).toBeHidden();
  const state = await appState(page);
  expect(state.resort_ids).toEqual([]);
  expect(state.nodes).toEqual([]);
  expect(state.dem_window).toBeNull();
  expect(await keptDesign(page)).toBeNull();
  await expect(page.locator("#welcome")).toBeVisible();
}

/**
 * Load a second resort, then load a design file over the design: declining keeps the design and its copy, accepting loads the file.
 * @param {Page} page - the app page
 * @param {{dialogs: {declineNext: boolean}, file: string, both: string}} load - the dialogs, the file to load and where to save the design of both resorts
 */
async function loadFileOver(page, { dialogs, file, both }) {
  // Loading a design file over the kept design asks first: declining keeps the current design and its copy.
  await searchAndLoad(page, KRANZEGG);
  const kept = await savedText(page, both);
  expect(await keptDesign(page)).toBe(kept);
  dialogs.declineNext = true;
  const [declined] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "📂 Load" }).click(),
  ]);
  await declined.setFiles(file);
  await expect.poll(() => dialogs.declineNext).toBe(false);
  expect(await keptDesign(page)).toBe(kept);
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "📂 Load" }).click(),
  ]);
  await act(page, async () => chooser.setFiles(file));
}

/**
 * Keep a design whose resort the search index no longer lists: every start stops with the crash screen, Reload too, until 🗑️ Start empty clears it.
 * @param {Page} page - the app page
 * @param {{hf: {urls: string[]}, saved: string}} kept - the routed downloads and a design file that loads
 */
async function expectStoppedUntilStartEmpty(page, { hf, saved }) {
  // A design kept while its resort was in the search index, which a later data release no longer lists, stops every start.
  /** @type {unknown} */
  const parsed = JSON.parse(saved);
  const design = /** @type {{resort_ids: string[]}} */ (parsed);
  design.resort_ids.push("0".repeat(GRUENTEN_ID.length));
  await page.evaluate(
    ([key, text]) => {
      localStorage.setItem(key, text);
    },
    /** @type {[string, string]} */ ([DESIGN_KEY, JSON.stringify(design)]),
  );
  const stopped = hf.urls.length;
  await startedAnew(page, async () => page.reload());
  await expect(page.locator("#crash")).toBeVisible();
  await expect(page.locator("#crash")).toContainText("contract");
  // Reload starts with the kept design again, so it stops again, until 🗑️ Start empty clears it.
  await startedAnew(page, async () => page.getByRole("button", { name: "Reload" }).click());
  await expect(page.locator("#crash")).toBeVisible();
  await startedAnew(page, async () => page.getByRole("button", { name: "🗑️ Start empty" }).click());
  await expectEmpty(page);
  // Each stopped start checked the design before it downloaded anything for it.
  expect(hf.urls.slice(stopped).filter((url) => AREA_FILE_URL.test(url) || url.endsWith(DEM_FILE))).toEqual([]);
}

test("the kept design: a reload restores it exactly, loading a file over it asks first, 🗑️ Clear asks first and empties the app for good, and one that cannot load stops every start until 🗑️ Start empty clears it", async ({
  page,
}, info) => {
  const { errors, dialogs, hf } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await renameLongestSlope(page, "Kept Run");
  const file = info.outputPath("before.json");
  const saved = await savedText(page, file);
  // The browser keeps exactly the Save file, written behind every change.
  expect(await keptDesign(page)).toBe(saved);
  const urls = hf.urls.length;
  const ranges = hf.ranges.length;
  await startedAnew(page, async () => page.reload());
  await expect(page.locator("#crash")).toBeHidden();
  expect((await appState(page)).slopes.map((slope) => slope.name)).toContain("Kept Run");
  expect(await savedText(page, info.outputPath("after.json"))).toBe(saved);
  // The start downloads the design's one resort and its terrain once each, besides the boot's own files.
  const fresh = hf.urls.slice(urls);
  expect(fresh.filter((url) => AREA_FILE_URL.test(url)).map((url) => url.endsWith(`/${GRUENTEN_ID}.geojson`))).toEqual([
    true,
  ]);
  const files = fresh.filter((url) => !url.endsWith(DEM_FILE));
  expect(new Set(files).size).toBe(files.length);
  const terrain = hf.ranges.slice(ranges);
  expect(terrain.length).toBeGreaterThan(0);
  expect(new Set(terrain).size).toBe(terrain.length);

  await loadFileOver(page, { dialogs, file, both: info.outputPath("both.json") });
  expect(await savedText(page, info.outputPath("loaded.json"))).toBe(saved);
  expect(await keptDesign(page)).toBe(saved);

  // 🗑️ Clear asks first: declining keeps the design and its copy, accepting empties the app, and a reload stays empty.
  const before = await appState(page);
  dialogs.declineNext = true;
  await page.getByRole("button", { name: "🗑️ Clear" }).click();
  await expect.poll(() => dialogs.declineNext).toBe(false);
  expect(await appState(page)).toEqual(before);
  expect(await keptDesign(page)).toBe(saved);
  const cleared = hf.urls.length;
  await startedAnew(page, async () => page.getByRole("button", { name: "🗑️ Clear" }).click());
  await expectEmpty(page);
  await startedAnew(page, async () => page.reload());
  await expectEmpty(page);
  // An empty start downloads no resort and no terrain.
  expect(hf.urls.slice(cleared).filter((url) => AREA_FILE_URL.test(url) || url.endsWith(DEM_FILE))).toEqual([]);
  await expectHealthy(page, errors);

  await expectStoppedUntilStartEmpty(page, { hf, saved });
});
