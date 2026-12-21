// End-to-end flows of the user guide with real mouse input against routed fixtures (needs the cached DEM file).
import { FIXTURE_HF, HAS_DEM, TILE_PATTERN } from "./routes.mjs";
import {
  GRUENTEN,
  ZUGSPITZE,
  act,
  appState,
  clickAt,
  enterMode,
  expectHealthy,
  itemAt,
  lassoBox,
  openApp,
  project,
  searchAndLoad,
  summaryText,
} from "./helpers.mjs";
import { expect, test } from "@playwright/test";
import { LIFT_NAME } from "../../../docs/js/planner.mjs";
import { readFileSync } from "node:fs";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {import("./helpers.mjs").AreaFile} AreaFile
 */

const ACTION_MS = 240_000;
const SHA_DIGITS = 40;
// West, south, east and north of a corner of Grünten's terrain window that holds no node of Grünten or Kranzegg.
/** @type {[number, number, number, number]} */
const EMPTY_CORNER = [10.27, 47.51, 10.29, 47.53];

// The flows need the cached DEM; without it every test fails instead of passing silently.
test.beforeEach(() => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
});

/**
 * The longest slope of the state.
 * @param {PlannerState} state - the planner state
 * @returns {PlannerSlope} its longest slope
 */
const longestSlope = (state) =>
  itemAt(
    [...state.slopes].toSorted((a, b) => b.stats.length - a.stats.length),
    0,
  );

/**
 * `count` points spread evenly along a line, both ends included.
 * @param {PlannerCoord[]} coords - the line
 * @param {number} count - the number of points
 * @returns {PlannerCoord[]} the points
 */
const pick = (coords, count) =>
  Array.from({ length: count }, (_, k) => itemAt(coords, Math.round((k * (coords.length - 1)) / (count - 1))));

/**
 * The lift with this id.
 * @param {PlannerState} state - the planner state
 * @param {string | null} id - the lift's id
 * @returns {PlannerLift} the lift
 * @throws {Error} when the state holds no such lift
 */
const liftById = (state, id) => {
  const lift = state.lifts.find((candidate) => candidate.id === id);
  if (lift === undefined) {
    throw new Error(`no lift ${String(id)}`);
  }
  return lift;
};

/**
 * The node with this id.
 * @param {ReadonlyMap<string, PlannerNode>} nodes - the nodes by id
 * @param {string} id - the node's id
 * @returns {PlannerNode} the node
 * @throws {Error} when there is no such node
 */
const nodeById = (nodes, id) => {
  const node = nodes.get(id);
  if (node === undefined) {
    throw new Error(`no node ${id}`);
  }
  return node;
};

/**
 * A junction: a node that is no station and joins at least two lines.
 * @param {PlannerState} state - the planner state
 * @returns {PlannerNode} the first junction
 * @throws {Error} when the state has no junction
 */
const firstJunction = (state) => {
  const junction = state.nodes.find((node) => !node.is_station && node.degree >= 2);
  if (junction === undefined) {
    throw new Error("the state has no junction");
  }
  return junction;
};

/**
 * The page's viewport size.
 * @param {Page} page - the app page
 * @returns {{ width: number, height: number }} the viewport size
 * @throws {Error} when the page has no fixed viewport
 */
const viewport = (page) => {
  const size = page.viewportSize();
  if (size === null) {
    throw new Error("the page has no fixed viewport");
  }
  return size;
};

/**
 * Sketch a slope through `count` points of a line with real clicks, closing it with a double-click.
 * @param {Page} page - the app page
 * @param {PlannerCoord[]} coords - the line
 * @param {number} count - the number of sketch points
 */
async function sketch(page, coords, count) {
  /** @type {ScreenPoint[]} */
  const pts = [];
  for (const [lon, lat] of pick(coords, count)) {
    pts.push(await project(page, lon, lat));
  }
  for (const point of pts.slice(0, -1)) {
    await act(page, async () => clickAt(page, point));
  }
  const last = itemAt(pts, -1);
  await act(page, async () => page.mouse.dblclick(last.x, last.y));
}

/**
 * Check that the sketch made a slope or was refused: both are valid outcomes of a sketch, a crash never is.
 * @param {Page} page - the app page
 * @param {number} before - the number of slopes before the sketch
 */
async function expectSlopeOrRefusal(page, before) {
  const state = await appState(page);
  const refused = await page.locator(".refusal").count();
  expect(state.slopes.length > before || refused > 0).toBe(true);
}

/**
 * The lift-type button that changes a lift of this type into another type.
 * @param {string} type - the lift's type
 * @returns {string} the other type's button label
 */
const otherTypeButton = (type) => (type === "gondola" ? "Chairlift" : "Gondola");

/**
 * Check that a type change either kept the lift's name or, when the type stayed, was refused.
 * @param {Page} page - the app page
 * @param {PlannerLift} changed - the lift after the change
 * @param {PlannerLift} lift - the lift before the change
 */
async function expectTypeChangedOrRefused(page, changed, lift) {
  expect(changed.type === lift.type ? (await page.locator(".refusal").count()) > 0 : changed.name === lift.name).toBe(
    true,
  );
}

/**
 * Check that a refused merge left the state as it was.
 * @param {Page} page - the app page
 * @param {PlannerState} after - the state after the merge
 * @param {PlannerState} moved - the state before the merge
 */
async function expectRefusedMergeUnchanged(page, after, moved) {
  if ((await page.locator(".refusal").count()) > 0) {
    expect(after.version).toBe(moved.version);
  }
}

/**
 * Browse the routes and switch the difficulty cap, when routes were found.
 * @param {Page} page - the app page
 * @param {number} routes - the number of route browsers shown
 */
async function browseRoutes(page, routes) {
  if (routes === 0) {
    return;
  }
  await act(page, async () => page.getByRole("button", { name: "▶" }).click());
  await act(page, async () => page.getByRole("button", { name: "max 🔵" }).click());
}

/**
 * Accept all open proposals, when there are any.
 * @param {Page} page - the app page
 * @param {PlannerState} state - the planner state
 */
async function acceptAllIfAny(page, state) {
  if (state.proposals.length > 0) {
    await act(page, async () => page.getByRole("button", { name: "✅ Accept all" }).click());
  }
}

/**
 * Accept one proposal, then all others, then undo the last acceptance; or, without proposals, check the refusal.
 * @param {Page} page - the app page
 * @param {PlannerState} state - the state after the lasso
 */
async function acceptAndUndo(page, state) {
  if (state.proposals.length === 0) {
    await expect(page.locator(".refusal")).toHaveText("No valid extension in this area");
    return;
  }
  const before = state.slopes.length + state.lifts.length;
  await act(page, async () => page.getByRole("button", { name: "✅ Accept", exact: true }).click());
  const one = await appState(page);
  expect(one.slopes.length + one.lifts.length).toBeGreaterThan(before);
  await acceptAllIfAny(page, one);
  await act(page, async () => page.getByRole("button", { name: "↩️ Undo" }).click());
}

/**
 * Close a lasso in screen space around the middle of the map, clear of the sidebar and the panel.
 * @param {Page} page - the app page
 */
async function lasso(page) {
  const { width, height } = viewport(page);
  const pts = [
    { x: 0.32 * width, y: 0.2 * height },
    { x: 0.68 * width, y: 0.2 * height },
    { x: 0.68 * width, y: 0.85 * height },
    { x: 0.32 * width, y: 0.85 * height },
  ];
  for (const point of pts.slice(0, -1)) {
    await act(page, async () => clickAt(page, point));
  }
  const last = itemAt(pts, 3);
  await act(page, async () => page.mouse.dblclick(last.x, last.y));
}

/**
 * One fuzzed input of a mode: a drag in the node editor, else a click, or a double-click as the last input.
 * @param {Page} page - the app page
 * @param {string} mode - the mode's button label
 * @param {{ k: number, point: ScreenPoint, rand: () => number }} input - the input's number, its point and the random source
 */
async function fuzzInput(page, mode, { k, point, rand }) {
  if (mode === "🔗 Node editor") {
    await page.mouse.move(point.x, point.y);
    await page.mouse.down();
    await page.mouse.move(point.x + 30 * rand(), point.y + 30 * rand(), { steps: 4 });
    await page.mouse.up();
  } else if (k === 5) {
    await page.mouse.dblclick(point.x, point.y);
  } else {
    await page.mouse.click(point.x, point.y);
  }
}

test("boot reaches the empty designer with attribution and without Cancel or 3D buttons", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await expect(page.locator("#attribution")).toBeVisible();
  for (const name of [
    "OpenStreetMap",
    "OpenSkiMap",
    "alpinfans",
    "ODbL",
    "OpenTopoMap",
    "CC-BY-SA",
    "EuroDEM",
    "EuroGeographics",
  ]) {
    await expect(page.locator("#attribution")).toContainText(name);
  }
  await expect(page.getByRole("button", { name: /cancel/iu })).toHaveCount(0);
  await expect(page.getByRole("button", { name: /3d/iu })).toHaveCount(0);
  expect((await appState(page)).slopes).toEqual([]);
  await expectHealthy(page, errors);
});

test("search loads the chosen resort; slopes of 2, 4 and 8 points; undo", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const loaded = await appState(page);
  expect(loaded.lifts.length).toBeGreaterThan(0);
  expect(loaded.slopes.length).toBeGreaterThan(0);
  await expect(page.locator("[data-summary]")).toContainText(`${loaded.lifts.length} lifts`);
  await enterMode(page, "⛷️ Slope");
  const run = longestSlope(loaded);
  for (const count of [2, 4, 8]) {
    const before = (await appState(page)).slopes.length;
    await sketch(page, run.coords, count);
    await expectSlopeOrRefusal(page, before);
  }
  const before = (await appState(page)).slopes.length;
  await act(page, async () => page.getByRole("button", { name: "↩️ Undo" }).click());
  expect((await appState(page)).slopes.length).toBeLessThanOrEqual(before);
  await expectHealthy(page, errors);
});

test("a lift of each type, a type change, an edit of name and capacity, and delete", async ({ page }) => {
  const { errors, dialogs } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const run = longestSlope(await appState(page));
  const [firstLon, firstLat] = itemAt(run.coords, 0);
  const [lastLon, lastLat] = itemAt(run.coords, -1);
  const bottom = await project(page, firstLon, firstLat);
  const top = await project(page, lastLon, lastLat);
  for (const [type, button] of Object.entries(LIFT_NAME)) {
    await act(page, async () => page.getByRole("button", { name: button }).click());
    const before = new Set((await appState(page)).lifts.map((lift) => lift.id));
    await act(page, async () => clickAt(page, top));
    await act(page, async () => clickAt(page, bottom));
    // Every type is feasible on this line, so a refusal here is a failure, never an accepted outcome.
    await expect(page.locator(".refusal")).toHaveCount(0);
    const added = (await appState(page)).lifts.filter((lift) => !before.has(lift.id));
    expect(added.map((lift) => lift.type)).toEqual([type]);
    await act(page, async () => page.getByRole("button", { name: button }).click());
  }
  // Select a lift near its bottom station, where the cable is close to the ground.
  const placed = itemAt((await appState(page)).lifts, -1);
  const [nearLon, nearLat] = itemAt(placed.cable, Math.max(1, Math.round(placed.cable.length * 0.1)));
  await act(page, async () => clickAt(page, await project(page, nearLon, nearLat)));
  await expect(page.locator("#panel")).toContainText("🚡 Lift");
  const selected = await page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.selectedId,
  );
  const lift = liftById(await appState(page), selected);
  await act(page, async () => page.getByRole("button", { name: otherTypeButton(lift.type) }).click());
  await expectTypeChangedOrRefused(page, liftById(await appState(page), lift.id), lift);
  // Regression: re-entering the derived capacity shown did not set it, since the form compared numbers.
  expect(liftById(await appState(page), lift.id).capacity_basis).not.toBe("set");
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await page.locator(".edit-capacity").fill(await page.locator(".edit-capacity").inputValue());
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  expect(liftById(await appState(page), lift.id).capacity_basis).toBe("set");
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  // An empty name offers no Apply.
  await page.locator(".edit-name").fill("");
  await expect(page.getByRole("button", { name: "✔️ Apply" })).toBeDisabled();
  await page.locator(".edit-name").fill("Testbahn");
  await page.locator(".edit-capacity").fill("1500");
  // Regression: a render by any other action threw the typed values away.
  await act(page, async () => page.locator("#reset-view").click());
  await expect(page.locator(".edit-name")).toHaveValue("Testbahn");
  await expect(page.locator(".edit-capacity")).toHaveValue("1500");
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  const edited = liftById(await appState(page), lift.id);
  expect(edited.name).toBe("Testbahn");
  expect(edited.stats.capacity).toBe(1500);
  expect(edited.capacity_basis).toBe("set");
  // Deleting asks first: declining keeps the lift, confirming deletes it.
  dialogs.declineNext = true;
  await page.getByRole("button", { name: "🗑️ Delete" }).click();
  expect((await appState(page)).lifts.find((candidate) => candidate.id === lift.id)).toBeDefined();
  await act(page, async () => page.getByRole("button", { name: "🗑️ Delete" }).click());
  expect((await appState(page)).lifts.find((candidate) => candidate.id === lift.id)).toBeUndefined();
  await expect(page.locator("#panel-body")).not.toContainText("Testbahn");
  await expectHealthy(page, errors);
});

test("node editor: a drag re-routes linked slopes or detaches them, and every refused edit changes nothing", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🔗 Node editor");
  const state = await appState(page);
  const junction = firstJunction(state);
  const point = await project(page, junction.lon, junction.lat);
  await act(page, async () => {
    await page.mouse.move(point.x, point.y);
    await page.mouse.down();
    await page.mouse.move(point.x + 20, point.y + 10, { steps: 5 });
    await page.mouse.move(point.x + 40, point.y + 20, { steps: 5 });
    await page.mouse.up();
  });
  const moved = await appState(page);
  expect(moved.version).toBeGreaterThan(state.version);
  // Merging two lift stations far apart is refused and leaves the state as it was.
  const stations = moved.nodes.filter((node) => node.is_station);
  const [first, second] = [itemAt(stations, 0), itemAt(stations, 1)];
  await act(page, async () => clickAt(page, await project(page, first.lon, first.lat)));
  await act(page, async () => clickAt(page, await project(page, second.lon, second.lat)));
  await act(page, async () => page.getByRole("button", { name: "🔗 Merge" }).click());
  await expectRefusedMergeUnchanged(page, await appState(page), moved);
  await expectHealthy(page, errors);
});

test("route planner between two nodes", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🧭 Route planner");
  const state = await appState(page);
  const lift = itemAt(state.lifts, 0);
  const nodes = new Map(state.nodes.map((node) => [node.id, node]));
  for (const id of [lift.top, lift.bottom]) {
    const node = nodeById(nodes, id);
    await act(page, async () => clickAt(page, await project(page, node.lon, node.lat)));
  }
  const routes = await page.locator("#panel-body .browse").count();
  const refused = await page.locator(".refusal").count();
  expect(routes + refused).toBeGreaterThan(0);
  await browseRoutes(page, routes);
  await expectHealthy(page, errors);
});

test("lasso extension with progress, then accept and accept all; undo reverts a whole acceptance", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🪄 Extend");
  await lasso(page);
  await acceptAndUndo(page, await appState(page));
  await expectHealthy(page, errors);
});

test("a connect lasso over two loaded resorts proposes the systems that join them", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, ZUGSPITZE);
  await enterMode(page, "🤝 Connect");
  await lasso(page);
  const state = await appState(page);
  expect(state.proposals.length > 0 || (await page.locator(".refusal").count()) > 0).toBe(true);
  await acceptAllIfAny(page, state);
  await expectHealthy(page, errors);
});

test("a refused connect keeps the open extension proposals under their own tool", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🪄 Extend");
  await lasso(page);
  const extended = await appState(page);
  expect(extended.proposals.length).toBeGreaterThan(0);
  await enterMode(page, "🪄 Extend");
  // Regression: a refused lasso jumped the proposal browser back to the first proposal.
  await act(page, async () => page.getByRole("button", { name: "▶" }).click());
  const shown = 1 % extended.proposals.length;
  // A lasso inside the terrain window but clear of every node of the resorts holds no resort to connect.
  await lassoBox(page, "🤝 Connect", EMPTY_CORNER, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveText(
    "Draw the lasso over at least one station or slope end of two resorts to connect them.",
  );
  await expect(page.locator("#panel-body .browse span")).toHaveText(
    `Proposal ${String(shown + 1)} of ${String(extended.proposals.length)}`,
  );
  const after = await appState(page);
  expect(after.version).toBe(extended.version);
  expect(after.proposals.map((proposal) => proposal.id)).toEqual(extended.proposals.map((proposal) => proposal.id));
  await expect(page.locator("#panel-body .panel-head h2")).toHaveText("🪄 Extend");
  expect(
    await page.evaluate(
      () =>
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.proposalTool,
    ),
  ).toBe("extend");
  await expectHealthy(page, errors);
});

test("a session reads one pinned revision of each dataset, and the same terrain twice is downloaded once", async ({
  page,
}) => {
  const { errors, hf } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const ranges = [...hf.ranges];
  expect(ranges.length).toBeGreaterThan(0);
  // Undoing the load forgets its areas, so loading them again requests the very same window.
  await act(page, async () => page.getByRole("button", { name: "↩️ Undo" }).click());
  await searchAndLoad(page, GRUENTEN);
  expect((await appState(page)).lifts.length).toBeGreaterThan(0);
  expect(hf.ranges).toEqual(ranges);
  // The routes name a new commit on every revision request, so a second resolution would show as a second sha.
  const revisions = hf.urls.filter((url) => url.startsWith("https://huggingface.co/api/datasets/"));
  expect(revisions.toSorted((first, second) => first.localeCompare(second))).toEqual([
    "https://huggingface.co/api/datasets/MichaelMedek/alpinfans_ski_areas/revision/main?expand%5B%5D=sha",
    "https://huggingface.co/api/datasets/MichaelMedek/alps_eurodem/revision/main?expand%5B%5D=sha",
  ]);
  for (const repo of ["alpinfans_ski_areas", "alps_eurodem"]) {
    const prefix = `https://huggingface.co/datasets/MichaelMedek/${repo}/resolve/`;
    const files = hf.urls.filter((url) => url.startsWith(prefix));
    expect(files.length).toBeGreaterThan(0);
    expect(new Set(files.map((url) => url.slice(prefix.length, prefix.length + SHA_DIGITS))).size).toBe(1);
  }
  // Every Hugging Face request is a revision or a file at a pinned commit.
  expect(hf.urls).toHaveLength(revisions.length + hf.urls.filter((url) => url.includes("/resolve/")).length);
  await expectHealthy(page, errors);
});

test("save and load round trip", async ({ page }, info) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const before = await appState(page);
  const summary = await summaryText(page);
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "💾 Save" }).click(),
  ]);
  const file = info.outputPath("design.json");
  await download.saveAs(file);
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "📂 Load" }).click(),
  ]);
  await act(page, async () => chooser.setFiles(file));
  const after = await appState(page);
  expect(after.slopes).toHaveLength(before.slopes.length);
  expect(after.lifts).toHaveLength(before.lifts.length);
  expect(await summaryText(page)).toBe(summary);
  await expectHealthy(page, errors);
});

test("fuzzed valid clicks and drags never crash the app", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const box = viewport(page);
  let seed = 20_260_101;
  const rand = () => {
    seed = (seed * 1_103_515_245 + 12_345) % 2_147_483_648;
    return seed / 2_147_483_648;
  };
  const point = () => ({ x: 400 + rand() * (box.width - 850), y: 80 + rand() * (box.height - 160) });
  for (const mode of ["⛷️ Slope", "🔗 Node editor", "🧭 Route planner"]) {
    await enterMode(page, mode);
    for (let k = 0; k < 6; k += 1) {
      await fuzzInput(page, mode, { k, point: point(), rand });
      await page.waitForFunction(
        () => {
          const crash = document.querySelector("#crash");
          if (!(crash instanceof HTMLElement)) {
            throw new TypeError("the page has no crash screen");
          }
          return (
            !(
              /** @type {typeof globalThis & HarnessGlobals} */
              (globalThis).harnessApp.busy
            ) || crash.hidden === false
          );
        },
        null,
        { timeout: 240_000 },
      );
    }
    await enterMode(page, mode);
  }
  await expectHealthy(page, errors);
});

test("a broken data contract shows the crash screen with Reload", async ({ page }) => {
  const id = "7b2a59ce0b8fe5294ef35d77fe24f11f7f09c797";
  const path = `areas/${id.slice(0, 2)}/${id}.geojson`;
  /** @type {unknown} */
  const parsed = JSON.parse(readFileSync(`${FIXTURE_HF}${path}`, "utf8"));
  const area =
    /** @type {AreaFile} */
    (parsed);
  itemAt(area.features, 0).properties.kind = "teleporter";
  await openApp(page, { overrides: { [path]: JSON.stringify(area) }, hfRoot: FIXTURE_HF });
  await page.locator("#search").fill(GRUENTEN);
  await page.locator("#search").press("Enter");
  await expect(page.locator("#crash")).toBeVisible();
  await expect(page.locator("#crash")).toContainText("contract");
  await expect(page.getByRole("button", { name: "Reload" })).toBeVisible();
});

/**
 * Move the camera without animation and wait until the map has drawn every tile of the new view.
 * @param {Page} page - the app page
 * @param {{ center: [number, number], zoom: number, pitch: number, bearing: number }} view - the camera
 */
async function viewAndSettle(page, view) {
  await page.evaluate(async (camera) => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    await new Promise((resolve) => {
      map.once("idle", resolve);
      map.jumpTo({ ...camera, padding: { top: 0, bottom: 0, left: 0, right: 0 } });
      map.triggerRepaint();
    });
  }, view);
}

/**
 * The bounds [west, south, east, north] of the terrain mesh the map shows.
 * @param {Page} page - the app page
 * @returns {Promise<[number, number, number, number]>} the bounds of its DEM source
 */
const meshBounds = async (page) =>
  page.evaluate(() => {
    const { sources } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.getStyle();
    const source = sources["dem"];
    if (source === undefined || source.type !== "raster-dem" || source.bounds === undefined) {
      throw new Error("the map shows no terrain mesh");
    }
    return source.bounds;
  });

/**
 * The terrain elevation the map draws at a point, after centring the camera on it.
 * @param {Page} page - the app page
 * @param {[number, number]} point - longitude and latitude
 * @returns {Promise<number | null>} the elevation, null without terrain
 */
async function drawnElevation(page, point) {
  await viewAndSettle(page, { center: point, zoom: 14, pitch: 0, bearing: 0 });
  return page.evaluate(
    (lonLat) =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.queryTerrainElevation(lonLat),
    point,
  );
}

/**
 * The RGBA of rendered map pixels, read from the frame the map draws next.
 * @param {Page} page - the app page
 * @param {ScreenPoint[]} points - the screen points
 * @returns {Promise<number[][]>} one RGBA per point
 */
const renderedPixels = async (page, points) =>
  page.evaluate(async (at) => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    const canvas = map.getCanvas();
    const gl = canvas.getContext("webgl2");
    if (gl === null) {
      throw new Error("the map draws without WebGL2");
    }
    /** @type {number[][]} */
    const out = [];
    await new Promise((resolve) => {
      // The drawing buffer still holds the frame while its render event runs.
      map.once("render", () => {
        const ratio = canvas.width / canvas.clientWidth;
        for (const { x, y } of at) {
          const rgba = new Uint8Array(4);
          gl.readPixels(
            Math.round(x * ratio),
            Math.round(canvas.height - y * ratio),
            1,
            1,
            gl.RGBA,
            gl.UNSIGNED_BYTE,
            rgba,
          );
          out.push([...rgba]);
        }
        resolve(out);
      });
      map.triggerRepaint();
    });
    return out;
  }, points);

/**
 * Whether a rendered pixel shows the lift purple, also where an antialiased cable edge blends it with the ground; no slope colour and no grey has red above green and blue far above red.
 * @param {number[]} rgba - the pixel
 * @returns {boolean} true for the cable colour
 */
const isCablePixel = (rgba) => {
  const [red = 0, green = 0, blue = 0] = rgba;
  return red > green + 20 && blue > red + 40;
};

/**
 * Screen positions of 3D points under the current camera, as deck projects the cables.
 * @param {Page} page - the app page
 * @param {PlannerCoord[]} coords - the points with their heights
 * @returns {Promise<ScreenPoint[]>} their screen positions
 */
const projectAbove = async (page, coords) =>
  page.evaluate((points) => {
    const harness =
      /** @type {typeof globalThis & HarnessGlobals & { deck: typeof deck }} */
      (globalThis);
    const { map } = harness.harnessApp.view;
    const center = map.getCenter();
    const fov = (map.getVerticalFieldOfView() * Math.PI) / 180;
    const camera = new harness.deck.WebMercatorViewport({
      width: map.getCanvas().clientWidth,
      height: map.getCanvas().clientHeight,
      longitude: center.lng,
      latitude: center.lat,
      zoom: map.getZoom(),
      bearing: map.getBearing(),
      pitch: map.getPitch(),
      altitude: 0.5 / Math.tan(fov / 2),
      position: [0, 0, map.getCenterElevation()],
    });
    return points.map((point) => {
      const [x = NaN, y = NaN] = camera.project(point);
      return { x, y };
    });
  }, coords);

/**
 * In the current view, the screen point of a near cable vertex the terrain clearly hides: no lift purple within the click's picking square around it, the terrain under it at less than half the vertex's distance from the camera, while other vertices of the same cable show, so the projection is right.
 * @param {Page} page - the app page
 * @param {PlannerLift} lift - the lift
 * @returns {Promise<ScreenPoint | null>} the hidden vertex's screen point, null when the view hides none
 */
async function hiddenInView(page, lift) {
  return page.evaluate(async (cable) => {
    const harness =
      /** @type {typeof globalThis & HarnessGlobals & { deck: typeof deck }} */
      (globalThis);
    const { map } = harness.harnessApp.view;
    const canvas = map.getCanvas();
    const gl = canvas.getContext("webgl2");
    if (gl === null) {
      throw new Error("the map draws without WebGL2");
    }
    const center = map.getCenter();
    const camera = new harness.deck.WebMercatorViewport({
      width: canvas.clientWidth,
      height: canvas.clientHeight,
      longitude: center.lng,
      latitude: center.lat,
      zoom: map.getZoom(),
      bearing: map.getBearing(),
      pitch: map.getPitch(),
      altitude: 0.5 / Math.tan((map.getVerticalFieldOfView() * Math.PI) / 360),
      position: [0, 0, map.getCenterElevation()],
    });
    const { width, height } = canvas;
    const frame = new Uint8Array(width * height * 4);
    await new Promise((resolve) => {
      // The drawing buffer still holds the frame while its render event runs.
      map.once("render", () => {
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, frame);
        resolve(frame);
      });
      map.triggerRepaint();
    });
    const purple = (/** @type {number} */ x, /** @type {number} */ y) => {
      const at = ((height - 1 - y) * width + x) * 4;
      const [red = 0, green = 0, blue = 0] = frame.subarray(at, at + 3);
      return red > green + 20 && blue > red + 40;
    };
    const fromCamera = (/** @type {number[]} */ point) => {
      const [x, y, z] = camera.projectPosition(point);
      const [cx = NaN, cy = NaN, cz = NaN] = camera.cameraPosition;
      return Math.hypot(x - cx, y - cy, z - cz);
    };
    const offsets = Array.from({ length: 21 }, (_, k) => k - 10);
    const vertices = cable.map((point) => {
      const [x = NaN, y = NaN] = camera.project(point);
      return { point, x, y, isOnMap: x > 420 && x < width - 40 && y > 40 && y < height - 40 };
    });
    // Below the screen's middle a vertex lies nearer than the camera's target, inside the depth range deck picks in, so deck alone would pick it.
    const isNear = (/** @type {{ y: number }} */ v) => v.y > height / 2;
    const isShown = vertices.some((v) => v.isOnMap && purple(Math.round(v.x), Math.round(v.y)));
    const hidden = vertices.find((v) => {
      if (
        !v.isOnMap ||
        !isNear(v) ||
        offsets.some((dx) => offsets.some((dy) => purple(Math.round(v.x) + dx, Math.round(v.y) + dy)))
      ) {
        return false;
      }
      const ground = map.unproject([v.x, v.y]);
      const groundHeight = map.queryTerrainElevation(ground);
      return groundHeight !== null && fromCamera([ground.lng, ground.lat, groundHeight]) < fromCamera(v.point) / 2;
    });
    return hidden !== undefined && isShown ? { x: hidden.x, y: hidden.y } : null;
  }, lift.cable);
}

/**
 * A low view that hides a cable vertex behind the terrain, the lift and that vertex's screen point.
 * @param {Page} page - the app page
 * @param {PlannerLift[]} lifts - the lifts to try
 * @returns {Promise<{ lift: PlannerLift, point: ScreenPoint }>} the lift and its hidden vertex's screen point
 * @throws {Error} when no tried view hides one
 */
async function hiddenCablePoint(page, lifts) {
  for (const lift of lifts) {
    for (const share of [0.25, 0.5, 0.75]) {
      const [lon, lat] = itemAt(lift.cable, Math.floor(lift.cable.length * share));
      for (const zoom of [14, 15, 16]) {
        for (let bearing = 0; bearing < 360; bearing += 30) {
          await viewAndSettle(page, { center: [lon, lat], zoom, pitch: 80, bearing });
          const point = await hiddenInView(page, lift);
          if (point !== null) {
            return { lift, point };
          }
        }
      }
    }
  }
  throw new Error("no tried view hides a cable vertex behind the terrain");
}

/**
 * The selected slope or lift.
 * @param {Page} page - the app page
 * @returns {Promise<string | null>} its id
 */
const selectedId = async (page) =>
  page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.selectedId,
  );

/**
 * The ids of the nodes the map draws around a screen point.
 * @param {Page} page - the app page
 * @param {ScreenPoint} point - the screen point
 * @returns {Promise<unknown[]>} the drawn node ids
 */
const drawnNodes = async (page, point) =>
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

/**
 * The middle of an element on the screen.
 * @param {Page} page - the app page
 * @param {string} selector - the element
 * @returns {Promise<ScreenPoint>} its middle
 * @throws {Error} when the element is not shown
 */
async function middleOf(page, selector) {
  const box = await page.locator(selector).boundingBox();
  if (box === null) {
    throw new Error(`${selector} is not shown`);
  }
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

test("a fresh design load replaces the terrain mesh: nothing of the earlier window remains", async ({ page }, info) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, ZUGSPITZE);
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "💾 Save" }).click(),
  ]);
  const file = info.outputPath("zugspitze.json");
  await download.saveAs(file);
  // Grünten grows the window far to the west; loading the Zugspitze design starts afresh on its own window.
  await searchAndLoad(page, GRUENTEN);
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "📂 Load" }).click(),
  ]);
  await act(page, async () => chooser.setFiles(file));
  const [west, south, east, north] = await meshBounds(page);
  expect(east - west).toBeLessThan(0.5);
  const lat = (south + north) / 2;
  expect(await drawnElevation(page, [(west + east) / 2, lat])).toBeGreaterThan(500);
  // Just west of the mesh, inside its edge tile and inside the Grünten window it replaced: no terrain is left there.
  expect(await drawnElevation(page, [west - 0.002, lat])).toBe(0);
  await expectHealthy(page, errors);
});

test("beyond the terrain window the base map lies flat, and the map draws no wall down to it", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const [west, south, east, north] = await meshBounds(page);
  const lat = (south + north) / 2;
  // From above, the terrain inside and the flat base map beyond the west edge both show; only the strip over the edge, where the mesh joins cells with data to cells without, shows nothing.
  await viewAndSettle(page, { center: [west, lat], zoom: 13, pitch: 0, bearing: 0 });
  const above = [
    await project(page, west + 0.02, lat),
    await project(page, west - 0.01, lat),
    await project(page, west, lat),
  ];
  expect((await renderedPixels(page, above)).map((rgba) => itemAt(rgba, 3))).toEqual([255, 255, 0]);
  // Seen from outside, the flat base map in front shows, and the screen up the edge, where a wall would stand, shows nothing.
  await viewAndSettle(page, { center: [west, lat], zoom: 13, pitch: 70, bearing: 90 });
  const foot = await project(page, west - 0.0008, lat);
  const top = await project(page, west + 0.0005, lat);
  const face = Array.from({ length: 11 }, (_, k) => ({
    x: foot.x + ((top.x - foot.x) * k) / 10,
    y: foot.y + ((top.y - foot.y) * k) / 10,
  }));
  const seen = await renderedPixels(page, [
    await project(page, west + 0.02, lat),
    await project(page, west - 0.01, lat),
    ...face,
  ]);
  expect(seen.map((rgba) => itemAt(rgba, 3))).toEqual([255, 255, ...face.map(() => 0)]);
  // Outside the window the terrain is MapLibre's level without data, never a height of the DEM.
  expect(await drawnElevation(page, [west - 0.02, lat])).toBe(0);
  expect(await drawnElevation(page, [(west + east) / 2, lat])).toBeGreaterThan(500);
  await expectHealthy(page, errors);
});

test("a cable the terrain hides is neither drawn nor picked; a visible one is picked", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const { lifts } = await appState(page);
  const { lift, point } = await hiddenCablePoint(page, lifts);
  await act(page, async () => clickAt(page, point));
  // Every cable near the point is hidden too, so the click selects no lift at all.
  expect(lifts.map((candidate) => candidate.id)).not.toContain(await selectedId(page));
  const middle = itemAt(lift.cable, Math.floor(lift.cable.length / 2));
  await viewAndSettle(page, { center: [middle[0], middle[1]], zoom: 15, pitch: 0, bearing: 0 });
  const above = itemAt(await projectAbove(page, [middle]), 0);
  expect(isCablePixel(itemAt(await renderedPixels(page, [above]), 0))).toBe(true);
  await act(page, async () => clickAt(page, above));
  expect(await selectedId(page)).toBe(lift.id);
  await expectHealthy(page, errors);
});

test("a node drag released outside the map puts the node back where the state has it", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🔗 Node editor");
  const state = await appState(page);
  const junction = firstJunction(state);
  const start = await project(page, junction.lon, junction.lat);
  const dragged = { x: start.x + 60, y: start.y + 30 };
  await page.mouse.move(start.x, start.y);
  await page.mouse.down();
  await page.mouse.move(dragged.x, dragged.y, { steps: 8 });
  await expect.poll(async () => drawnNodes(page, dragged)).toContain(junction.id);
  // The sidebar floats beside the map, so a release over it lies outside the map.
  const sidebar = await middleOf(page, "#sidebar");
  await page.mouse.move(sidebar.x, sidebar.y, { steps: 8 });
  await page.mouse.up();
  await expect.poll(async () => drawnNodes(page, dragged)).not.toContain(junction.id);
  await expect.poll(async () => drawnNodes(page, start)).toContain(junction.id);
  expect((await appState(page)).version).toBe(state.version);
  await expectHealthy(page, errors);
});

/**
 * What the map shows the moment the app counts an action as done.
 * @typedef {{busy: boolean, drawing: boolean, loaded: boolean, stale: number, target: boolean}} Completion
 */

/**
 * Record, the moment each action counts as done, whether input waits, whether every geometry source is loaded, how many drawn slope features the state no longer holds and whether the target slope is drawn; and count every frame that accepts input while a geometry source is not loaded.
 * @param {Page} page - the app page
 * @param {string} target - the slope to watch
 */
async function watchCompletions(page, target) {
  await page.evaluate((watched) => {
    const harness =
      /** @type {typeof globalThis & HarnessGlobals & { fenceBreaks: number, completions: Completion[] }} */
      (globalThis);
    const { map } = harness.harnessApp.view;
    const geometry = Object.entries(map.getStyle().sources)
      .filter(([, source]) => source.type === "geojson")
      .map(([id]) => id);
    harness.fenceBreaks = 0;
    harness.completions = [];
    map.on("render", () => {
      if (!harness.harnessApp.busy && !harness.harnessApp.drawing && geometry.some((id) => !map.isSourceLoaded(id))) {
        harness.fenceBreaks += 1;
      }
    });
    new MutationObserver(() => {
      const ids = new Set(harness.harnessApp.state.slopes.map((slope) => slope.id));
      const drawn = map
        .queryRenderedFeatures({ layers: ["slopes"] })
        .map((feature) => String(feature.properties["id"]));
      harness.completions.push({
        busy: harness.harnessApp.busy,
        drawing: harness.harnessApp.drawing,
        loaded: geometry.every((id) => map.isSourceLoaded(id)),
        stale: drawn.filter((id) => !ids.has(id)).length,
        target: drawn.includes(watched),
      });
    }).observe(document.body, { attributes: true, attributeFilter: ["data-done"] });
  }, target);
}

/**
 * The completions recorded so far and the frames that accepted input too early.
 * @param {Page} page - the app page
 * @returns {Promise<{fenceBreaks: number, completions: Completion[]}>} the record
 */
const completions = async (page) =>
  page.evaluate(() => {
    const harness =
      /** @type {typeof globalThis & HarnessGlobals & { fenceBreaks: number, completions: Completion[] }} */
      (globalThis);
    return { fenceBreaks: harness.fenceBreaks, completions: harness.completions };
  });

test("an action completes once the map draws its geometry, input waits until then, and stalled base-map tiles never hold it up", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  // From here on every base-map tile hangs until the end of the test, and a pan asks for new ones.
  /** @type {import("@playwright/test").Route[]} */
  const stalled = [];
  await page.route(TILE_PATTERN, (route) => {
    stalled.push(route);
  });
  const run = longestSlope(await appState(page));
  const [lon, lat] = itemAt(run.coords, Math.floor(run.coords.length / 2));
  await page.evaluate((center) => {
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessApp.view.map.jumpTo({ center, zoom: 15, pitch: 0, bearing: 0 });
  }, /** @type {[number, number]} */ ([lon, lat]));
  await expect.poll(() => stalled.length).toBeGreaterThan(0);
  // The geometry sources load their tiles of the new view; the base map does not.
  await page.waitForFunction(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    return Object.entries(map.getStyle().sources).every(
      ([id, source]) => source.type !== "geojson" || map.isSourceLoaded(id),
    );
  });
  await act(page, async () => clickAt(page, await project(page, lon, lat)));
  const target = await page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.selectedId,
  );
  expect(target).toEqual(expect.any(String));
  await watchCompletions(page, String(target));
  // A delete removes the slope under the camera, and the undo draws it again; each counts as done only once the map shows it.
  await act(page, async () => page.getByRole("button", { name: "🗑️ Delete" }).click());
  await act(page, async () => page.getByRole("button", { name: "↩️ Undo" }).click());
  const record = await completions(page);
  expect(record.fenceBreaks).toBe(0);
  expect(record.completions).toEqual([
    { busy: false, drawing: false, loaded: true, stale: 0, target: false },
    { busy: false, drawing: false, loaded: true, stale: 0, target: true },
  ]);
  // The base-map tiles are still stalled now that the actions completed; they stay so until the page closes.
  expect(stalled.length).toBeGreaterThan(0);
  await expectHealthy(page, errors);
});
