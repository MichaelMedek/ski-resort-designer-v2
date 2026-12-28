// The landscape: the map draws none of its own, 🏂 Ski downloads the landscape under the loaded terrain on every entry, stands its conifers on the mapped forest beyond every lift's lane, lays its forest floor on the snow and the planner's lakes as flat sheets of water in its scene only, and a broken cell stops the app.
import {
  GRUENTEN,
  act,
  appState,
  clickAt,
  enterMode,
  expectHealthy,
  loadRow,
  localRow,
  openApp,
  project,
  searchAndLoad,
  waitCameraRest,
  waitLandscapes,
} from "./helpers.mjs";
import { expect, test } from "@playwright/test";
import { FIXTURE_HF, HAS_DEM, LOCAL_HF } from "./routes.mjs";
import { METRES_PER_DEGREE, RAD_PER_DEG } from "../../../docs/js/state.mjs";
import { laneOf, skiLift } from "../../../docs/js/ski.mjs";
import { itemAt } from "../../../docs/js/strict.mjs";
import { lookup } from "../../../docs/js/planner.mjs";
import { readFileSync } from "node:fs";

/**
 * @typedef {import("@playwright/test").Page} Page
 */

// The one landscape cell under the Grünten's terrain, and the index of the cells.
const GRUENTEN_CELL = "landscape/41_190.json";
const INDEX = "landscape.json";
// Long enough for the simulator's layers to join the deck one a frame once its landscape is laid out.
const JOIN_MS = 4000;
// The height of the Silvrettabahn's mid station above Ischgl, m.
const MID_STATION_M = 1670;

/**
 * The ids of the map's style layers bottom up, and of its sources.
 * @param {Page} page - the app page
 * @returns {Promise<{layers: string[], sources: string[]}>} the ids
 */
const styleIds = async (page) =>
  page.evaluate(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    const style = map.getStyle();
    return { layers: style.layers.map((layer) => layer.id), sources: Object.keys(style.sources) };
  });

/**
 * The number of items each of the overlay's deck layers draws now, by layer id.
 * @param {Page} page - the app page
 * @returns {Promise<Record<string, number>>} the items of each layer
 */
const deckItems = async (page) =>
  page.evaluate(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    // The deck overlay is one of the map's controls and keeps the layers it last drew in its props.
    const { _controls: controls } =
      /** @type {{_controls: {_props?: {layers: {id: string, props: {data: {length: number}}}[]}}[]}} */
      (/** @type {unknown} */ (map));
    const layers = controls
      .flatMap((control) => [control._props].filter((props) => props !== undefined))
      .flatMap((props) => props.layers);
    return Object.fromEntries(layers.map((layer) => [layer.id, layer.props.data.length]));
  });

/**
 * The corners of the triangles of the ski scene's lake sheets, none where it draws no lake.
 * @param {Page} page - the app page
 * @returns {Promise<number>} the corners
 */
const lakeCorners = async (page) =>
  page.evaluate(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    const { _controls: controls } =
      /** @type {{_controls: {_props?: {layers: {id: string, props: {mesh: {positions: {value: Float32Array}}}}[]}}[]}} */
      (/** @type {unknown} */ (map));
    return controls
      .flatMap((control) => [control._props].filter((props) => props !== undefined))
      .flatMap((props) => props.layers)
      .filter((layer) => layer.id === "ski-lakes")
      .reduce((sum, layer) => sum + layer.props.mesh.positions.value.length / 3, 0);
  });

/**
 * The places of the trees the ski scene's tree layer draws now, lon and lat, and every lift's lane as the scene clears it, from the state's lifts on the ropes of the planner's ski signs.
 * @param {Page} page - the app page
 * @returns {Promise<{trees: [number, number][], lanes: import("../../../docs/js/landscape.mjs").Lane[]}>} the trees and the lanes
 */
const treesAndLanes = async (page) => {
  const { trees, lifts, ropes } = await page.evaluate(async () => {
    const { harnessApp } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis);
    const { _controls: controls } =
      /** @type {{_controls: {_props?: {layers: {id: string, props: {data: {length: number, attributes: {getPosition: {value: Float64Array}}}}}[]}}[]}} */
      (/** @type {unknown} */ (harnessApp.view.map));
    const at = controls
      .flatMap((control) => [control._props].filter((props) => props !== undefined))
      .flatMap((props) => props.layers)
      .filter((layer) => layer.id === "ski-trees")
      .flatMap((layer) => [...layer.props.data.attributes.getPosition.value].slice(0, 3 * layer.props.data.length));
    const planner = /** @type {{request: (method: string, args: object, buf: null) => Promise<unknown>}} */ (
      /** @type {unknown} */ (harnessApp)
    );
    const signs = /** @type {import("../../../docs/js/protocol.mjs").SkiSigns} */ (
      await planner.request("ski_signs", { water: [] }, null)
    );
    return {
      trees: Array.from(
        { length: at.length / 3 },
        (_unused, k) => /** @type {[number, number]} */ ([Number(at[3 * k]), Number(at[3 * k + 1])]),
      ),
      lifts: /** @type {import("../../../docs/js/protocol.mjs").Lift[]} */ (
        /** @type {unknown} */ (harnessApp.state.lifts)
      ),
      ropes: signs.ropes,
    };
  });
  return { trees, lanes: lifts.map((lift) => laneOf(skiLift(lift, lookup(ropes, lift.id, "lift rope")))) };
};

/**
 * Whether a place lies in a lane, or within some share of its half width across its line, between its stations.
 * @param {import("../../../docs/js/landscape.mjs").Lane} lane - the lane
 * @param {[number, number]} place - lon and lat
 * @param {number} widen - the share of its half width, 1 for the lane itself
 * @returns {boolean} true inside
 */
const isInLane = (lane, [lon, lat], widen) => {
  const [[lon0, lat0], [lon1, lat1]] = [itemAt(lane.line, 0), itemAt(lane.line, -1)];
  const metresPerLon = METRES_PER_DEGREE * Math.cos(lat0 * RAD_PER_DEG);
  const [east, north] = [(lon - lon0) * metresPerLon, (lat - lat0) * METRES_PER_DEGREE];
  const [lineEast, lineNorth] = [(lon1 - lon0) * metresPerLon, (lat1 - lat0) * METRES_PER_DEGREE];
  const length = Math.hypot(lineEast, lineNorth);
  const share = (east * lineEast + north * lineNorth) / length ** 2;
  return share > 0 && share < 1 && Math.abs(east * lineNorth - north * lineEast) / length < widen * lane.half;
};

/**
 * Expect no tree the scene draws in any lift's lane, and return how many stand within twice a lane's half width of its line.
 * @param {Page} page - the app page
 * @returns {Promise<number>} the trees beside a lane
 */
const expectLanesClear = async (page) => {
  const { trees, lanes } = await treesAndLanes(page);
  expect(lanes.length).toBeGreaterThan(0);
  for (const [k, lane] of lanes.entries()) {
    expect(
      trees.filter((place) => isInLane(lane, place, 1)),
      `lane ${String(k)}`,
    ).toEqual([]);
  }
  return trees.filter((place) => lanes.some((lane) => isInLane(lane, place, 2))).length;
};

/**
 * The Hugging Face requests of a dataset file.
 * @param {string[]} urls - every Hugging Face request
 * @param {string} path - the file's path in the dataset
 * @returns {string[]} its requests
 */
const requestsOf = (urls, path) => urls.filter((url) => url.endsWith(`/${path}`));

/**
 * The landscape layers and sources the map holds.
 * @param {Page} page - the app page
 * @returns {Promise<string[]>} their ids
 */
const landscapeIds = async (page) => {
  const { layers, sources } = await styleIds(page);
  return [...layers, ...sources].filter((id) => id.includes("landscape"));
};

/**
 * Enter 🏂 Ski and start the guest at the design's first node.
 * @param {Page} page - the app page
 */
const skiAtFirstNode = async (page) => {
  await enterMode(page, "🏂 Ski");
  const node = itemAt((await appState(page)).nodes, 0);
  await act(page, async () => clickAt(page, await project(page, node.lon, node.lat)));
  await waitCameraRest(page);
};

test("the map draws no landscape; 🏂 Ski downloads it on every entry, stands its trees beyond every lift's lane, lays its forest floor on the snow and its lakes as flat sheets, and leaving removes all of it", async ({
  page,
}) => {
  const { errors, hf } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  // A load downloads no landscape, and the map draws none of its own over its topographic tiles.
  expect(hf.urls.filter((url) => url.includes("/landscape"))).toEqual([]);
  expect(await landscapeIds(page)).toEqual([]);
  for (const entry of [1, 2]) {
    await skiAtFirstNode(page);
    // Conifers stand on the mapped forest around the guest once the terrain worker has downloaded the landscape; the scene counts each entry's landscape once it is laid out.
    await waitLandscapes(page, entry);
    // The laid-out layers join the deck on the simulator's next frames.
    await expect.poll(async () => (await deckItems(page))["ski-trees"], { timeout: JOIN_MS }).toBeGreaterThan(0);
    // The planner shapes the water of the cells into lakes, which the scene draws as one mesh of flat sheets.
    expect((await deckItems(page))["ski-lakes"]).toBe(1);
    expect(await lakeCorners(page)).toBeGreaterThan(0);
    // The scene draws no building and no road, only its trees and its lakes.
    expect(Object.keys(await deckItems(page)).filter((id) => /building|roof|road/u.test(id))).toEqual([]);
    // No tree stands in a lift's lane.
    await expectLanesClear(page);
    // The forest floor lies on the loose snow, under the pistes.
    const { layers } = await styleIds(page);
    expect(layers.indexOf("ski-landscape")).toBeGreaterThan(layers.indexOf("ski-snow"));
    expect(layers.indexOf("ski-landscape")).toBeLessThan(layers.indexOf("ski-piste-feather"));
    // Every entry downloads the index of the cells and the cell under the terrain anew; the browser keeps no copy.
    expect(requestsOf(hf.urls, GRUENTEN_CELL)).toHaveLength(entry);
    expect(requestsOf(hf.urls, INDEX)).toHaveLength(entry);
    await act(page, async () => page.getByRole("button", { name: "🏂 Ski", exact: true }).click());
    await waitCameraRest(page);
    expect(await landscapeIds(page)).toEqual([]);
    expect(Object.keys(await deckItems(page)).filter((id) => id.startsWith("ski-"))).toEqual([]);
  }
  await expectHealthy(page, errors);
});

test("a broken landscape cell stops the app with the crash screen once 🏂 Ski downloads it", async ({ page }) => {
  /** @type {unknown} */
  const parsed = JSON.parse(readFileSync(`${FIXTURE_HF}${GRUENTEN_CELL}`, "utf8"));
  // A cell holds its name, its bounds and its masks only: any other key, such as roads, breaks the contract.
  const cell = { .../** @type {Record<string, unknown>} */ (parsed), roads: [] };
  await openApp(page, { overrides: { [GRUENTEN_CELL]: JSON.stringify(cell) }, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await expect(page.locator("#crash")).toBeHidden();
  await enterMode(page, "🏂 Ski");
  const node = itemAt((await appState(page)).nodes, 0);
  await clickAt(page, await project(page, node.lon, node.lat));
  await expect(page.locator("#crash")).toBeVisible();
  await expect(page.locator("#crash")).toContainText("contract");
});

// Regression (Ischgl, QA): 300 trees stood in the carrier lanes of 11 of 42 lifts, 159 crowns above the rope by up to 12.9 m, as near the Silvrettabahn's mid station at about 1670 m.
test("no tree stands in a lift's lane at the Silvrettabahn's mid station in the forest above Ischgl", async ({
  page,
}) => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
  test.setTimeout(600_000);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: LOCAL_HF });
  await loadRow(page, localRow("Ischgl/Samnaun – Silvretta Arena"));
  const state = await appState(page);
  const stations = state.lifts
    .flatMap((lift) => [lift.bottom, lift.top].filter(() => lift.name.startsWith("Silvrettabahn")))
    .map((id) =>
      itemAt(
        state.nodes.filter((node) => node.id === id),
        0,
      ),
    );
  const mid = itemAt(
    stations.toSorted((first, second) => Math.abs(first.z - MID_STATION_M) - Math.abs(second.z - MID_STATION_M)),
    0,
  );
  await enterMode(page, "🏂 Ski");
  await act(page, async () => clickAt(page, await project(page, mid.lon, mid.lat)));
  await waitCameraRest(page);
  await waitLandscapes(page, 1);
  await expect.poll(async () => (await deckItems(page))["ski-trees"], { timeout: JOIN_MS }).toBeGreaterThan(0);
  // The forest there reaches up to the lanes, which clear it.
  expect(await expectLanesClear(page)).toBeGreaterThan(0);
  await expectHealthy(page, errors);
});
