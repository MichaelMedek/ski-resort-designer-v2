/*
The user guide's screenshots, taken from the running app on the local data build (HF files from data/hf/, DEM ranges from the cached alps_dem.tif, live OpenTopoMap tiles).
Usage: node screenshots.mjs
*/
import { LOCAL_HF, TILE_PATTERN, installRoutes } from "./e2e/routes.mjs";
import { mkdirSync, readFileSync } from "node:fs";
import { chromium } from "@playwright/test";
import process from "node:process";
import { setTimeout as sleep } from "node:timers/promises";
import { spawn } from "node:child_process";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {import("maplibre-gl").JumpToOptions} JumpToOptions
 * @typedef {{ name: string }} Named
 */

const PORT = "8125";
const OUT = new URL("../../documentation/images/", import.meta.url);
const VIEW_WIDTH = 1200;
const VIEW_HEIGHT = 750;
const VIEW = { width: VIEW_WIDTH, height: VIEW_HEIGHT };
const HERO = "Serfaus";
const HERO_ID = "e587928ea763f20b3232a5069c5d2438d09b6908";
const AREA_SHARD_LENGTH = 2;
const POLL_MS = 200;
const BOOT_MS = 300_000;
const SETTLE_MS = 1_800_000;
// The last raster tiles fade in.
const FADE_MS = 1500;
const LOADING_SHOT_FRACTION = 0.3;
// The free map area between the sidebar and the right panel.
const SIDEBAR_PX = 380;
const PANEL_PX = 420;
const MARGIN_Y_PX = 60;
const HALF = 2;
const MIN_SLOPE_M = 700;
const BEARING = -25;
const OVERVIEW_LON = 10.6;
const OVERVIEW_LAT = 47.04;
const OVERVIEW_ZOOM = 12.4;
const OVERVIEW_PITCH = 62;
const DETAIL_ZOOM = 14;
const DETAIL_PITCH = 55;
const SKETCH_ZOOM = 13.8;
const LIFT_ZOOM = 13.4;
const CLOSE_PITCH = 58;
const PROPOSALS_PITCH = 55;
const PROPOSALS_PADDING_Y = 80;
const PROPOSALS_PADDING_LEFT = 400;
const PROPOSALS_PADDING_RIGHT = 440;
// Selection tries points along a line from its middle outwards, in tenths of its length.
const TENTHS = 10;
const MIDDLE_TENTH = 5;
const SELECT_RINGS = 3;
// A sketch of four points along a slope, from 5 % to 95 % of its length.
const PERCENT = 100;
const SKETCH_FIRST_PERCENT = 5;
const SKETCH_STEP_PERCENT = 30;
const SKETCH_POINTS = 4;
// The extension lasso, as fractions of the view.
const LASSO_A_X = 0.4;
const LASSO_A_Y = 0.3;
const LASSO_B_X = 0.6;
const LASSO_B_Y = 0.28;
const LASSO_C_X = 0.62;
const LASSO_C_Y = 0.62;
const LASSO_D_X = 0.42;
const LASSO_D_Y = 0.66;
/** @type {JumpToOptions} */
const OVERVIEW = { center: [OVERVIEW_LON, OVERVIEW_LAT], zoom: OVERVIEW_ZOOM, pitch: OVERVIEW_PITCH, bearing: BEARING };
mkdirSync(OUT, { recursive: true });

/**
 * One element of a list, which must exist.
 * @template T
 * @param {readonly T[]} items - the list
 * @param {number} index - the element's index
 * @returns {T} the element
 * @throws {Error} when the index lies outside the list
 */
const itemAt = (items, index) => {
  const item = items[index];
  if (item === undefined) {
    throw new Error(`no element ${String(index)} among ${String(items.length)}`);
  }
  return item;
};

/**
 * A value that must exist.
 * @template T
 * @param {T | undefined} value - the value
 * @param {string} missing - what is wrong when it does not exist
 * @returns {T} the value
 * @throws {Error} when the value does not exist
 */
const defined = (value, missing) => {
  if (value === undefined) {
    throw new Error(missing);
  }
  return value;
};

/**
 * The last element of a list, which must exist.
 * @template T
 * @param {readonly T[]} items - the list
 * @returns {T} the element
 */
const lastOf = (items) => itemAt(items, items.length - 1);

/**
 * The point at a fraction of a line's vertices.
 * @param {PlannerCoord[]} line - the line
 * @param {number} fraction - from 0 (first vertex) to 1 (last vertex)
 * @returns {PlannerCoord} the nearest vertex
 */
const alongLine = (line, fraction) => itemAt(line, Math.round(fraction * (line.length - 1)));

/**
 * Run one asynchronous step per item, each after the previous one has finished.
 * @template T
 * @param {readonly T[]} items - the items in order
 * @param {(item: T) => Promise<void>} step - the step for one item
 * @returns {Promise<void>} resolves after the last step
 */
const inTurn = async (items, step) => {
  const [first, ...rest] = items;
  if (first === undefined) {
    return;
  }
  await step(first);
  await inTurn(rest, step);
};

const serverScript = new URL("server.mjs", import.meta.url);
const server = spawn(process.execPath, [serverScript.pathname, PORT], { stdio: "ignore" });

/**
 * Whether the server answers its index page.
 * @returns {Promise<boolean>} true once the page loads, false while the connection is refused
 */
const isServerUp = async () => {
  try {
    const response = await fetch(`http://localhost:${PORT}/index.html`);
    return response.ok;
  } catch {
    return false;
  }
};

/**
 * Resolve once the server answers, polling at a fixed interval.
 * @returns {Promise<void>} resolves when the server is up
 */
const waitForServer = async () => {
  if (await isServerUp()) {
    return;
  }
  await sleep(POLL_MS);
  await waitForServer();
};

await waitForServer();
const browser = await chromium.launch({ channel: "chrome", headless: true });

/**
 * A fresh page with the dataset routed from the local data build and the live base map.
 * @param {Record<string, string>} overrides - dataset paths answered with replacement bytes
 * @returns {Promise<Page>} the page
 */
const open = async (overrides) => {
  const context = await browser.newContext({ viewport: VIEW, deviceScaleFactor: 1 });
  await installRoutes(context, { hfRoot: LOCAL_HF, overrides });
  await context.unroute(TILE_PATTERN);
  const page = await context.newPage();
  page.on("pageerror", (error) => {
    process.stderr.write(`pageerror ${error.message}\n`);
  });
  return page;
};

/**
 * Whether the page shows the crash screen.
 * @param {Page} page - the app page
 * @returns {Promise<boolean>} true when the app has crashed
 */
const crashed = async (page) =>
  page.evaluate(() => {
    const crash = document.querySelector("#crash");
    if (!(crash instanceof HTMLElement)) {
      throw new TypeError("the page has no crash screen");
    }
    return crash.hidden === false;
  });

/**
 * Fail the run with the crash message if the app has crashed.
 * @param {Page} page - the app page
 * @throws {Error} when the crash screen shows
 */
const failOnCrash = async (page) => {
  if (await crashed(page)) {
    throw new Error(await page.locator("#crash").innerText());
  }
};

/**
 * Wait until the map has drawn the latest data; GeoJSON updates render asynchronously.
 * @param {Page} page - the app page
 */
const settle = async (page) => {
  await page.waitForFunction(
    () => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      }
      const app =
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp;
      return crash.hidden === false || (!app.busy && app.view.map.loaded() && !app.view.map.isMoving());
    },
    null,
    { timeout: SETTLE_MS },
  );
  await sleep(FADE_MS);
  await failOnCrash(page);
};

/**
 * Take one picture once the map has settled.
 * @param {Page} page - the app page
 * @param {string} name - file name of the picture
 */
const shot = async (page, name) => {
  await settle(page);
  await page.screenshot({ path: new URL(name, OUT).pathname });
};

/**
 * The action-completion counter on the page body.
 * @param {Page} page - the app page
 * @returns {Promise<number>} the number of completed actions
 */
const doneCount = async (page) => page.evaluate(() => Number(document.body.dataset["done"]));

/**
 * Run one user action and wait until the app counts it as completed and no request is in flight.
 * @param {Page} page - the app page
 * @param {() => Promise<unknown>} action - the user action
 */
const act = async (page, action) => {
  const before = await doneCount(page);
  await action();
  await page.waitForFunction(
    (count) => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      }
      const app =
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp;
      return crash.hidden === false || (Number(document.body.dataset["done"]) > count && !app.busy);
    },
    before,
    { timeout: SETTLE_MS },
  );
  await failOnCrash(page);
};

/**
 * Screen position of a ground point of the terrain-draped map.
 * @param {Page} page - the app page
 * @param {PlannerCoord} coord - the ground point
 * @returns {Promise<ScreenPoint>} its position on the screen
 */
const project = async (page, [lon, lat]) =>
  page.evaluate(
    (lonLat) =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.project(lonLat),
    /** @type {[number, number]} */ ([lon, lat]),
  );

/**
 * The planner state the app holds.
 * @param {Page} page - the app page
 * @returns {Promise<PlannerState>} the state
 */
const state = async (page) =>
  page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.state,
  );

/**
 * Click a ground point with the real mouse as one user action.
 * @param {Page} page - the app page
 * @param {PlannerCoord} coord - the ground point
 */
const click = async (page, coord) => {
  const point = await project(page, coord);
  await act(page, async () => page.mouse.click(point.x, point.y));
};

/**
 * Press one button by its exact label as one user action.
 * @param {Page} page - the app page
 * @param {string} name - the button label
 */
const button = async (page, name) => act(page, async () => page.getByRole("button", { name, exact: true }).click());

const SELECT_FRACTIONS = [
  MIDDLE_TENTH,
  ...Array.from({ length: SELECT_RINGS }, (_, ring) => [MIDDLE_TENTH - ring - 1, MIDDLE_TENTH + ring + 1]).flat(),
].map((tenth) => tenth / TENTHS);

/**
 * Try the given points along a line in turn until the panel shows the object's heading and name.
 * @param {Page} page - the app page
 * @param {Named} obj - the object to select
 * @param {string} heading - the panel heading of its kind
 * @param {PlannerCoord[]} line - the object's line
 * @param {number[]} fractions - the points still to try, as fractions of the line
 * @returns {Promise<boolean>} true once the object is selected, false when no point selects it
 */
const trySelect = async (page, obj, heading, line, fractions) => {
  const [fraction, ...rest] = fractions;
  if (fraction === undefined) {
    return false;
  }
  await click(page, alongLine(line, fraction));
  const text = await page.locator("#panel").innerText();
  return text.includes(heading) && text.includes(obj.name) ? true : trySelect(page, obj, heading, line, rest);
};

/**
 * Select an object with a real click and prove it: try points along its line, away from both ends where other objects meet it, until the right panel shows this object's heading and name; a wrong pick fails the run.
 * @param {Page} page - the app page
 * @param {Named} obj - the object to select
 * @param {string} heading - the panel heading of its kind
 * @param {PlannerCoord[]} line - the object's line
 * @throws {Error} when no point along the line selects the object
 */
const select = async (page, obj, heading, line) => {
  if (!(await trySelect(page, obj, heading, line, SELECT_FRACTIONS))) {
    throw new Error(`no click along ${obj.name} selects it`);
  }
};

/**
 * Whether a screen point lies in the free map area.
 * @param {ScreenPoint} point - the screen point
 * @returns {boolean} true when it lies between the side panels and clear of the edges
 */
const isOnScreen = (point) =>
  point.x > SIDEBAR_PX &&
  point.x < VIEW.width - PANEL_PX &&
  point.y > MARGIN_Y_PX &&
  point.y < VIEW.height - MARGIN_Y_PX;

/**
 * The middle vertex of a line.
 * @param {PlannerCoord[]} coords - the line
 * @returns {PlannerCoord} its middle vertex
 */
const mid = (coords) => itemAt(coords, Math.floor(coords.length / HALF));

const page = await open({});
await page.goto(`http://localhost:${PORT}/`);
await page.waitForFunction((fraction) => {
  const bar = document.querySelector("#loading progress");
  if (!(bar instanceof HTMLProgressElement)) {
    throw new TypeError("the page has no loading bar");
  }
  return bar.value > fraction;
}, LOADING_SHOT_FRACTION);
await page.screenshot({ path: new URL("01-loading.png", OUT).pathname });
await page.waitForFunction((count) => Number(document.body.dataset["done"]) >= count, 1, { timeout: BOOT_MS });
await page.evaluate(async (specifier) => {
  /** @type {Promise<unknown>} */
  const loading = import(specifier);
  const main =
    /** @type {{ app: HarnessApp }} */
    (await loading);
  /** @type {typeof globalThis & HarnessGlobals} */
  (globalThis).harnessApp = main.app;
}, "./js/main.mjs");

await page.locator("#search").fill(HERO);
await page.screenshot({ path: new URL("03-search.png", OUT).pathname });
await act(page, async () => page.locator("#search").press("Enter"));
await settle(page);

/**
 * Move the camera at once.
 * @param {JumpToOptions} options - the camera position
 */
const camera = async (options) =>
  page.evaluate((jump) => {
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessApp.view.map.jumpTo(jump);
  }, options);
// A closer camera than the resort overview, as a user would look at the slopes.
await camera(OVERVIEW);
await settle(page);
await shot(page, "00-hero.png");

// The long real slopes nearest the middle of the free map area, the first one opened in the panel.
let current = await state(page);
const centreX = (SIDEBAR_PX + VIEW.width - PANEL_PX) / HALF;
const centreY = VIEW.height / HALF;
const candidates = await Promise.all(
  current.slopes
    .filter((slope) => slope.stats.length > MIN_SLOPE_M)
    .map(async (slope) => ({
      slope,
      middle: await project(page, mid(slope.coords)),
      ends: [await project(page, itemAt(slope.coords, 0)), await project(page, lastOf(slope.coords))],
    })),
);
const visible = candidates
  .filter(({ middle, ends }) => isOnScreen(middle) && ends.every((end) => isOnScreen(end)))
  .map(({ slope, middle }) => ({ slope, distance: Math.hypot(middle.x - centreX, middle.y - centreY) }))
  .toSorted((first, second) => first.distance - second.distance)
  .map(({ slope }) => slope);
const first = itemAt(visible, 0);
await select(page, first, "⛷️ Slope", first.coords);
await settle(page);
await shot(page, "02-interface.png");

/**
 * Move the camera close to the middle of a line.
 * @param {PlannerCoord[]} coords - the line
 * @param {number} zoom - the map zoom
 * @param {number} pitch - the camera pitch in degrees
 */
const closeTo = async (coords, zoom, pitch) => {
  const [lon, lat] = mid(coords);
  await camera({ center: [lon, lat], zoom, pitch, bearing: BEARING });
};
// The same slope's panel seen from closer, so the profile and the slope on the map can be compared.
await closeTo(first.coords, DETAIL_ZOOM, DETAIL_PITCH);
await settle(page);
await shot(page, "06-slope-details.png");
await button(page, "✖️ Close");
await page.locator("#sidebar .modes").screenshot({ path: new URL("07-lift-types.png", OUT).pathname });

// A sketch along the second slope in view, then the finished slope.
const second = itemAt(visible, 1);
await closeTo(second.coords, SKETCH_ZOOM, CLOSE_PITCH);
await settle(page);
await button(page, "⛷️ Slope");
const sketch = Array.from({ length: SKETCH_POINTS }, (_, index) =>
  alongLine(second.coords, (SKETCH_FIRST_PERCENT + SKETCH_STEP_PERCENT * index) / PERCENT),
);
await inTurn(sketch.slice(0, -1), async (coord) => click(page, coord));
await shot(page, "04-slope-sketch.png");
const last = await project(page, lastOf(sketch));
const before = new Set(current.slopes.map((slope) => slope.id));
await act(page, async () => page.mouse.dblclick(last.x, last.y));
await button(page, "⛷️ Slope");
await settle(page);
// The finished slope, selected so its discovered difficulty and statistics show in the panel.
const sketched = await state(page);
const made = defined(
  sketched.slopes.find((slope) => !before.has(slope.id)),
  "the sketch produced no slope",
);
await select(page, made, "⛷️ Slope", made.coords);
await settle(page);
await shot(page, "05-slope-finished.png");
await button(page, "✖️ Close");

// A chairlift from the bottom to the top of the third slope in view.
const third = itemAt(visible, 2);
await closeTo(third.coords, LIFT_ZOOM, CLOSE_PITCH);
await settle(page);
await act(page, async () => page.getByRole("button", { name: "Chairlift" }).click());
await click(page, lastOf(third.coords));
await shot(page, "08-lift-place.png");
await click(page, itemAt(third.coords, 0));
await act(page, async () => page.getByRole("button", { name: "Chairlift" }).click());
await settle(page);

await camera(OVERVIEW);
await settle(page);
// A real lift's details, selected near its bottom station where the cable is close to the ground.
current = await state(page);
const lift = itemAt(
  current.lifts
    .filter((candidate) => candidate.source_id !== null)
    .toSorted((one, other) => other.stats.length - one.stats.length),
  0,
);
await select(page, lift, "Lift", lift.cable);
await settle(page);
await shot(page, "09-lift-details.png");
await button(page, "✖️ Close");

// Node editor with two neighbouring stations selected.
await button(page, "🔗 Node editor");
current = await state(page);
const nodes = new Map(current.nodes.map((node) => [node.id, node]));

/**
 * The ground point of one node of the current state.
 * @param {string} id - the node id
 * @returns {PlannerCoord} its longitude and latitude
 * @throws {Error} when the state holds no such node
 */
const nodePoint = (id) => {
  const node = nodes.get(id);
  if (node === undefined) {
    throw new Error(`no node ${id}`);
  }
  return [node.lon, node.lat];
};
await click(page, nodePoint(lift.top));
await settle(page);
await shot(page, "12-node-editor.png");
await button(page, "🔗 Node editor");

// Route planner from the top of the longest lift to the bottom of another one.
await button(page, "🧭 Route planner");
const other = defined(
  current.lifts.find(
    (candidate) => candidate.id !== lift.id && candidate.source_id !== null && candidate.bottom !== lift.bottom,
  ),
  "the resort has no second real lift",
);
await click(page, nodePoint(lift.top));
await click(page, nodePoint(other.bottom));
await settle(page);
await shot(page, "13-route-planner.png");
await button(page, "🧭 Route planner");

// Extension lasso in the middle of the resort overview, then its proposals seen from closer.
await button(page, "📷 Reset view");
await settle(page);
await button(page, "🪄 Extend");
const lasso = [
  { across: LASSO_A_X, down: LASSO_A_Y },
  { across: LASSO_B_X, down: LASSO_B_Y },
  { across: LASSO_C_X, down: LASSO_C_Y },
  { across: LASSO_D_X, down: LASSO_D_Y },
].map(({ across, down }) => ({ across: across * VIEW.width, down: down * VIEW.height }));
await inTurn(lasso.slice(0, -1), async ({ across, down }) => act(page, async () => page.mouse.click(across, down)));
const closing = lastOf(lasso);
await page.mouse.move(closing.across, closing.down);
await shot(page, "10-extend-lasso.png");
await act(page, async () => page.mouse.dblclick(closing.across, closing.down));
await settle(page);
await page.evaluate(
  (options) => {
    const app =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp;
    const points = app.state.proposals.flatMap((proposal) => [
      ...proposal.slopes.flatMap((slope) => slope.coords),
      ...proposal.lifts.flatMap((proposed) => proposed.cable),
    ]);
    const lons = points.map((point) => point[0]);
    const lats = points.map((point) => point[1]);
    app.view.map.fitBounds(
      [
        [Math.min(...lons), Math.min(...lats)],
        [Math.max(...lons), Math.max(...lats)],
      ],
      options,
    );
  },
  {
    padding: {
      top: PROPOSALS_PADDING_Y,
      bottom: PROPOSALS_PADDING_Y,
      left: PROPOSALS_PADDING_LEFT,
      right: PROPOSALS_PADDING_RIGHT,
    },
    pitch: PROPOSALS_PITCH,
    duration: 0,
  },
);
await settle(page);
await shot(page, "11-extend-proposals.png");
await page.context().close();

// The crash screen on a broken data contract: an area file with an unknown feature kind.
const path = `areas/${HERO_ID.slice(0, AREA_SHARD_LENGTH)}/${HERO_ID}.geojson`;
/** @type {unknown} */
const parsed = JSON.parse(readFileSync(`${LOCAL_HF}${path}`, "utf8"));
const broken =
  /** @type {{ features: { properties: { kind: string } }[] }} */
  (parsed);
itemAt(broken.features, 0).properties.kind = "teleporter";
const crashPage = await open({ [path]: JSON.stringify(broken) });
await crashPage.goto(`http://localhost:${PORT}/`);
await crashPage.waitForFunction((count) => Number(document.body.dataset["done"]) >= count, 1, { timeout: BOOT_MS });
await crashPage.locator("#search").fill(HERO);
await crashPage.locator("#search").press("Enter");
await crashPage.waitForFunction(
  () => {
    const crash = document.querySelector("#crash");
    if (!(crash instanceof HTMLElement)) {
      throw new TypeError("the page has no crash screen");
    }
    return crash.hidden === false;
  },
  null,
  { timeout: BOOT_MS },
);
await crashPage.screenshot({ path: new URL("14-crash.png", OUT).pathname });

await browser.close();
server.kill();
process.stdout.write("screenshots written to documentation/images/\n");
