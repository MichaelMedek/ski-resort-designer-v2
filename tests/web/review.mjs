/*
Visual review of the lasso tools on the local data build: for each review case the real app, driven by real mouse input, loads the resorts, closes the case's lasso with 🤝 Connect or 🪄 Extend, accepts every proposal and saves the design with 💾 Save.
The dataset is answered from data/hf/ and DEM ranges from the cached alps_dem.tif, the base map is the live OpenTopoMap, as in the local preview.
Per case it writes data/work/review/<case>.json (the design file, loadable with 📂 Load), data/work/review/<case>/*.png (the proposals, a 3D overview and one close-up per new lift with its panel open) and data/work/review/<case>.md (every new lift and slope).
Usage: node review.mjs [case ...] (all cases without arguments)
*/
import { LOCAL_HF, TILE_PATTERN, installRoutes } from "./e2e/routes.mjs";
import { localArea, localRow } from "./e2e/helpers.mjs";
import { mkdirSync, writeFileSync } from "node:fs";
import { chromium } from "@playwright/test";
import connectCases from "../../scripts/connect_cases.json" with { type: "json" };
import { fileURLToPath } from "node:url";
import path from "node:path";
import process from "node:process";
import { setTimeout as sleep } from "node:timers/promises";
import { spawn } from "node:child_process";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {import("maplibre-gl").FitBoundsOptions} FitBoundsOptions
 * @typedef {[number, number]} LonLat
 * @typedef {[string, string]} CaseEnd a resort and the name of one of its lifts
 * @typedef {{ ends: [CaseEnd, CaseEnd], pad_deg: number }} ConnectCase one must-join pair
 * @typedef {{ budget_ms: number, cases: ConnectCase[] }} ConnectCases the shared must-join pairs
 * @typedef {{ name: string, title: string, tool: "🤝 Connect" | "🪄 Extend", resorts: string[], lasso: (state: ReviewState) => LonLat[] }} ReviewCase one review case: the lasso is derived from the loaded state
 * @typedef {{ id: string, lon: number, lat: number, z: number }} ReviewNode a node
 * @typedef {{ top_z: number, bottom_z: number, length: number, drop: number, mean_grade: number }} ReviewSlopeStats slope statistics
 * @typedef {{ id: string, name: string, class: string, coords: PlannerCoord[], stats: ReviewSlopeStats }} ReviewSlope a slope
 * @typedef {{ bottom_z: number, top_z: number, length: number, inclined_length: number, rise: number, inclination: number, n_pylons: number, capacity: number, cabin: number | null }} ReviewLiftStats lift statistics
 * @typedef {{ id: string, name: string, type: string, source_id: string | null, top: string, bottom: string, cable: PlannerCoord[], stats: ReviewLiftStats, warnings: { field: string, band: string }[] }} ReviewLift a lift
 * @typedef {{ nodes: ReviewNode[], slopes: ReviewSlope[], lifts: ReviewLift[], proposals: { id: string }[] }} ReviewState the parts of the planner state the review reads
 * @typedef {{ lift: ReviewLift, own: ReviewSlope[], shot: string }} LiftShot a new lift, its own slope chain from its top down to its bottom and its close-up
 * @typedef {{ mode: string | null }} ModeHandle the app's current mode
 */

const PORT = "8126";
const ROOT = new URL("../../", import.meta.url);
const OUT = fileURLToPath(new URL("data/work/review/", ROOT));
const VIEW = { width: 1600, height: 1000 };
const POLL_MS = 200;
const BOOT_MS = 600_000;
// The planner may take long on the current tree; every wait keys on the action-completion counter.
const ACTION_MS = 3_600_000;
// The last raster tiles fade in.
const FADE_MS = 2000;
const LASSO_PADDING = { top: 90, bottom: 90, left: 460, right: 480 };
const OVERVIEW_PADDING = { top: 60, bottom: 60, left: 420, right: 60 };
const CLOSE_PADDING = { top: 120, bottom: 120, left: 440, right: 470 };
const OVERVIEW_PITCH = 60;
const OVERVIEW_BEARING = -20;
const CLOSE_PITCH = 55;
const QUARTER_TURN = 90;
const DEG = Math.PI / 180;
// A slope end is a node when it lies within this many metres of it.
const NODE_SNAP_M = 15;
const M_PER_DEG_LAT = 111_320;
// Selection tries points along a line from its middle outwards, in tenths of its length.
const SELECT_FRACTIONS = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8];
const LIFT_HEADING = "🚡 Lift";
const AREA_ROW_NAME = 1;
const AREA_ROW_CC = 2;

/**
 * A value that must exist.
 * @template T
 * @param {T | undefined | null} value - the value
 * @param {string} missing - what is wrong when it does not exist
 * @returns {T} the value
 * @throws {Error} when the value does not exist
 */
const defined = (value, missing) => {
  if (value === undefined || value === null) {
    throw new Error(missing);
  }
  return value;
};

/**
 * Ground distance in metres between two points.
 * @param {LonLat} a - first point
 * @param {LonLat} b - second point
 * @returns {number} the distance
 */
const metres = ([lonA, latA], [lonB, latB]) =>
  Math.hypot((lonB - lonA) * Math.cos(latA * DEG), latB - latA) * M_PER_DEG_LAT;

/**
 * The compass bearing from one point to another in degrees.
 * @param {LonLat} a - from
 * @param {LonLat} b - to
 * @returns {number} the bearing, clockwise from north
 */
const azimuth = ([lonA, latA], [lonB, latB]) => Math.atan2((lonB - lonA) * Math.cos(latA * DEG), latB - latA) / DEG;

/**
 * The bounding box of points.
 * @param {readonly LonLat[]} points - the points
 * @returns {[LonLat, LonLat]} south-west and north-east corners
 */
const boundsOf = (points) => {
  const lons = points.map((point) => point[0]);
  const lats = points.map((point) => point[1]);
  return [
    [Math.min(...lons), Math.min(...lats)],
    [Math.max(...lons), Math.max(...lats)],
  ];
};

/**
 * Longitude and latitude of a planner coordinate.
 * @param {PlannerCoord} coord - the coordinate
 * @returns {LonLat} its ground point
 */
const lonLat = ([lon, lat]) => [lon, lat];

/**
 * The top station of a resort's named real lift.
 * @param {ReviewState} state - the planner state
 * @param {CaseEnd} end - the resort and the lift's name
 * @returns {LonLat} its top station
 */
const topOf = (state, [resort, name]) => {
  const feature = defined(
    localArea(localRow(resort)).features.find(
      (candidate) => candidate.properties.kind === "lift" && candidate.properties.name === name,
    ),
    `${resort} has no lift ${name}`,
  );
  const lift = defined(
    state.lifts.find((candidate) => candidate.source_id === feature.properties.id),
    `the state holds no lift ${name}`,
  );
  const top = defined(
    state.nodes.find((node) => node.id === lift.top),
    `no top station of ${name}`,
  );
  return [top.lon, top.lat];
};

/**
 * The connect review case of one must-join pair: the lasso is the box around the named top station of each resort.
 * @param {ConnectCase} pair - the pair
 * @returns {ReviewCase} its review case
 */
const connectCase = ({ ends, pad_deg: pad }) => {
  const [[resortA, liftA], [resortB, liftB]] = ends;
  return {
    name: `connect-${liftA}-${liftB}`.toLowerCase().replaceAll(/[^\da-z]+/gu, "-"),
    title: `🤝 Connect ${liftA} (${resortA}) to ${liftB} (${resortB})`,
    tool: "🤝 Connect",
    resorts: [resortA, resortB],
    lasso: (state) => {
      const tops = ends.map((end) => topOf(state, end));
      const [[west, south], [east, north]] = boundsOf(tops);
      return [
        [west - pad, south - pad],
        [east + pad, south - pad],
        [east + pad, north + pad],
        [west - pad, north + pad],
      ];
    },
  };
};

/*
The whole Fimbatal (Val Fenga) south of Ischgl, checked against the cached DEM: the valley floor runs from the Gampenbahn's bottom station at the Gampenalp (1907 m) south past the Heidelberger Hütte (DEM 2260 m at 46.910 N, 10.262 E, its published 2264 m) to the head of the valley below the Fuorcla Tasna, the saddle at 46.866 N, 10.243 E (DEM about 2750 m).
The lasso follows the ridges on both sides (west to the Fluchthorn ridge, east to the Piz Val Gronda ridge with the Piz Val Grondabahn inside) and closes just south of the Fuorcla Tasna.
*/
/** @type {LonLat[]} */
const FIMBATAL = [
  [10.268, 46.963],
  [10.3, 46.963],
  [10.3, 46.945],
  [10.296, 46.922],
  [10.288, 46.905],
  [10.29, 46.89],
  [10.276, 46.879],
  [10.258, 46.868],
  [10.246, 46.861],
  [10.235, 46.864],
  [10.233, 46.88],
  [10.231, 46.9],
  [10.238, 46.92],
  [10.243, 46.94],
  [10.25, 46.956],
];

const { cases: PAIRS } =
  /** @type {ConnectCases} */
  (/** @type {unknown} */ (connectCases));
/** @type {ReviewCase[]} */
const CASES = [
  ...PAIRS.map((pair) => connectCase(pair)),
  {
    name: "extend-fimbatal",
    title: "🪄 Extend over the Fimbatal from the Gampenbahn to the Heidelberger Hütte and the Fuorcla Tasna",
    tool: "🪄 Extend",
    resorts: ["Ischgl/Samnaun – Silvretta Arena"],
    lasso: () => FIMBATAL,
  },
];
/**
 * The cases named on the command line, every case without names.
 * @param {readonly string[]} names - the case names
 * @returns {ReviewCase[]} the cases to run
 * @throws {Error} when a name is no case
 */
const chosenCases = (names) => {
  const unknown = names.filter((name) => CASES.every((one) => one.name !== name));
  if (unknown.length > 0) {
    throw new Error(`unknown cases ${unknown.join(", ")}; the cases are ${CASES.map((one) => one.name).join(", ")}`);
  }
  return names.length === 0 ? CASES : CASES.filter((one) => names.includes(one.name));
};
const RUN = chosenCases(process.argv.slice(2));

const server = spawn(process.execPath, [fileURLToPath(new URL("server.mjs", import.meta.url)), PORT], {
  stdio: "ignore",
});

/**
 * Whether the server answers its index page.
 * @returns {Promise<boolean>} true once the page loads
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
 * Resolve once the server answers.
 * @returns {Promise<void>} resolves when the server is up
 */
const waitForServer = async () => {
  if (await isServerUp()) {
    return;
  }
  await sleep(POLL_MS);
  await waitForServer();
};

/**
 * The crash message, or null while the app runs.
 * @param {Page} page - the app page
 * @returns {Promise<string | null>} the crash screen's text
 */
const crashText = async (page) => {
  const crash = page.locator("#crash");
  return (await crash.isHidden()) ? null : crash.innerText();
};

/**
 * Fail the case with the crash message if the app has crashed.
 * @param {Page} page - the app page
 * @throws {Error} when the crash screen shows
 */
const failOnCrash = async (page) => {
  const text = await crashText(page);
  if (text !== null) {
    throw new Error(`the app crashed: ${text}`);
  }
};

/**
 * Run one user action and wait until the app counts it as completed, no request is in flight and the map has drawn the result.
 * @param {Page} page - the app page
 * @param {() => Promise<unknown>} action - the user action
 */
const act = async (page, action) => {
  const before = await page.evaluate(() => Number(document.body.dataset["done"]));
  await action();
  await page.waitForFunction(
    (count) => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      }
      const { harnessApp } =
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis);
      return (
        crash.hidden === false ||
        (Number(document.body.dataset["done"]) > count && !harnessApp.busy && !harnessApp.drawing)
      );
    },
    before,
    { timeout: ACTION_MS, polling: POLL_MS },
  );
  await failOnCrash(page);
};

/**
 * Wait until the map rests with every tile drawn, then let the last tiles fade in.
 * @param {Page} page - the app page
 */
const settle = async (page) => {
  await page.waitForFunction(
    () => {
      const { harnessApp } =
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis);
      return !harnessApp.busy && !harnessApp.drawing && harnessApp.view.map.loaded() && !harnessApp.view.map.isMoving();
    },
    null,
    { timeout: ACTION_MS, polling: POLL_MS },
  );
  await sleep(FADE_MS);
  await failOnCrash(page);
};

/**
 * Move the camera at once to fit points.
 * @param {Page} page - the app page
 * @param {readonly LonLat[]} points - the points to frame
 * @param {FitBoundsOptions} options - padding, pitch and bearing
 */
const frame = async (page, points, options) => {
  await page.evaluate(
    ([corners, fit]) => {
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.fitBounds(corners, { ...fit, duration: 0 });
    },
    /** @type {[[LonLat, LonLat], FitBoundsOptions]} */ ([boundsOf(points), options]),
  );
  await settle(page);
};

/**
 * Screen position of a ground point.
 * @param {Page} page - the app page
 * @param {LonLat} point - the ground point
 * @returns {Promise<ScreenPoint>} its position on the screen
 */
const project = async (page, point) =>
  page.evaluate((ground) => {
    const screen =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.project(ground);
    return { x: screen.x, y: screen.y };
  }, point);

/**
 * The planner state the app holds.
 * @param {Page} page - the app page
 * @returns {Promise<ReviewState>} the state
 */
const reviewState = async (page) => {
  const state = await page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.state,
  );
  return /** @type {ReviewState} */ (/** @type {unknown} */ (state));
};

/**
 * Press a button by its exact label as one user action.
 * @param {Page} page - the app page
 * @param {string} name - the label
 */
const press = async (page, name) => act(page, async () => page.getByRole("button", { name, exact: true }).click());

/**
 * A fresh page with the dataset routed from the local data build and the live base map; confirmation dialogs are answered yes.
 * @param {import("@playwright/test").Browser} browser - the browser
 * @param {string[]} errors - collects the page's console errors
 * @returns {Promise<Page>} the page
 */
const newPage = async (browser, errors) => {
  const context = await browser.newContext({ viewport: VIEW, deviceScaleFactor: 1, acceptDownloads: true });
  await installRoutes(context, { hfRoot: LOCAL_HF, overrides: {} });
  await context.unroute(TILE_PATTERN);
  const page = await context.newPage();
  page.on("console", (message) => {
    if (message.type() === "error") {
      errors.push(message.text());
    }
  });
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("dialog", async (dialog) => dialog.accept());
  return page;
};

/**
 * Open the app and wait until it has booted; the app's read-only handle is kept on the page's global object.
 * @param {Page} page - a fresh page
 */
const boot = async (page) => {
  await page.goto(`http://localhost:${PORT}/`);
  await page.waitForFunction(
    () => {
      const crash = document.querySelector("#crash");
      return Number(document.body.dataset["done"]) >= 1 || (crash instanceof HTMLElement && crash.hidden === false);
    },
    null,
    { timeout: BOOT_MS, polling: POLL_MS },
  );
  await failOnCrash(page);
  await page.evaluate(async (specifier) => {
    /** @type {Promise<unknown>} */
    const loading = import(specifier);
    const main =
      /** @type {{ app: HarnessApp }} */
      (await loading);
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessApp = main.app;
  }, "./js/main.mjs");
};

/**
 * Search a resort and load it by clicking its match.
 * @param {Page} page - the app page
 * @param {string} resort - the resort's exact name
 */
const loadResort = async (page, resort) => {
  const row = localRow(resort);
  await page.locator("#search").fill(row[AREA_ROW_NAME]);
  const label = `${row[AREA_ROW_NAME]} (${row[AREA_ROW_CC]}) ·`;
  const items = page.locator("#matches li");
  await items.first().waitFor();
  const index = (await items.allInnerTexts()).findIndex((text) => text.startsWith(label));
  if (index === -1) {
    throw new Error(`the search lists no ${label}`);
  }
  await act(page, async () => items.nth(index).click());
  await settle(page);
};

/**
 * Close a lasso along ground points with real clicks and a closing double-click.
 * @param {Page} page - the app page
 * @param {string} tool - the lasso tool's label
 * @param {readonly LonLat[]} lasso - the lasso's vertices
 * @returns {Promise<number>} the seconds from the closing double-click to the answer
 */
const closeLasso = async (page, tool, lasso) => {
  await frame(page, lasso, { padding: LASSO_PADDING, pitch: 0, bearing: 0 });
  await press(page, tool);
  const corners = await Promise.all(lasso.map(async (point) => project(page, point)));
  for (const corner of corners.slice(0, -1)) {
    await act(page, async () => page.mouse.click(corner.x, corner.y));
  }
  const last = defined(corners.at(-1), "the lasso has no vertex");
  const t0 = Date.now();
  await act(page, async () => page.mouse.dblclick(last.x, last.y));
  return (Date.now() - t0) / 1000;
};

/**
 * The node a slope end lies on.
 * @param {readonly ReviewNode[]} nodes - the nodes
 * @param {PlannerCoord} coord - the slope end
 * @returns {string | null} the node id, null when no node lies within the snap distance
 */
const nodeAt = (nodes, coord) => {
  const near = nodes
    .map((node) => ({ id: node.id, d: metres([node.lon, node.lat], lonLat(coord)) }))
    .filter(({ d }) => d < NODE_SNAP_M)
    .toSorted((first, second) => first.d - second.d);
  return near.length > 0 ? defined(near[0], "no near node").id : null;
};

/**
 * The fewest slopes leading from a lift's top down to its bottom (its own slope), by breadth-first search over every slope.
 * @param {ReviewState} state - the planner state
 * @param {ReviewLift} lift - the lift
 * @returns {ReviewSlope[]} the chain, empty when no slope chain leads down to the bottom
 */
const ownSlope = (state, lift) => {
  const edges = state.slopes.map((slope) => ({
    slope,
    from: nodeAt(state.nodes, defined(slope.coords[0], "an empty slope")),
    to: nodeAt(state.nodes, defined(slope.coords.at(-1), "an empty slope")),
  }));
  /** @type {Map<string, ReviewSlope[]>} */
  const reached = new Map([[lift.top, []]]);
  let frontier = [lift.top];
  while (frontier.length > 0 && !reached.has(lift.bottom)) {
    /** @type {string[]} */
    const next = [];
    for (const node of frontier) {
      const chain = defined(reached.get(node), "an unreached node");
      for (const { slope, from, to } of edges) {
        if (from !== node || to === null || reached.has(to)) {
          continue;
        }
        reached.set(to, [...chain, slope]);
        next.push(to);
      }
    }
    frontier = next;
  }
  if (!reached.has(lift.bottom)) {
    return [];
  }
  return defined(reached.get(lift.bottom), "an unreached bottom station");
};

/**
 * Try points along a lift's cable in turn until the panel shows this lift.
 * @param {Page} page - the app page
 * @param {ReviewLift} lift - the lift
 * @returns {Promise<boolean>} true once the lift is selected
 */
const selectLift = async (page, lift) => {
  for (const fraction of SELECT_FRACTIONS) {
    const coord = defined(lift.cable[Math.round(fraction * (lift.cable.length - 1))], "an empty cable");
    const point = await project(page, lonLat(coord));
    await act(page, async () => page.mouse.click(point.x, point.y));
    const text = await page.locator("#panel").innerText();
    if (text.includes(LIFT_HEADING) && text.includes(lift.name)) {
      return true;
    }
  }
  return false;
};

/**
 * A metre value for the summary.
 * @param {number} value - metres
 * @returns {string} rounded, with unit
 */
const m = (value) => `${String(Math.round(value))} m`;

/**
 * One markdown line of text: line breaks become spaces.
 * @param {string} text - the text
 * @returns {string} the text on one line
 */
const oneLine = (text) => text.replaceAll("\n", " ");

/**
 * The names of a lift's own slope chain.
 * @param {readonly ReviewSlope[]} own - the chain
 * @returns {string} the names in order, or a bold none
 */
const chainText = (own) => (own.length > 0 ? own.map((slope) => slope.name).join(" → ") : "**none**");

/**
 * A lift's warnings as words.
 * @param {ReviewLift} lift - the lift
 * @returns {string} every warning's field and band
 */
const warningText = (lift) => lift.warnings.map(({ field, band }) => [field, band].join(" ")).join(", ");

/**
 * The summary table row of a new lift.
 * @param {LiftShot} shot - the lift and its close-up
 * @returns {string} the row
 */
const liftRow = ({ lift, own, shot }) => {
  const { stats } = lift;
  const cells = [
    lift.name,
    lift.type,
    `${m(stats.bottom_z)} / ${m(stats.top_z)}`,
    m(stats.length),
    m(stats.rise),
    `${stats.inclination.toFixed(0)} %`,
    String(stats.n_pylons),
    `${String(Math.round(stats.capacity))} p/h`,
    chainText(own),
    warningText(lift),
    `[png](${shot})`,
  ];
  return `| ${cells.join(" | ")} |`;
};

/**
 * The summary table row of a new slope.
 * @param {ReviewSlope} slope - the slope
 * @returns {string} the row
 */
const slopeRow = ({ name, class: runClass, stats }) => {
  const cells = [
    name,
    runClass,
    `${m(stats.top_z)} / ${m(stats.bottom_z)}`,
    m(stats.length),
    m(stats.drop),
    `${stats.mean_grade.toFixed(0)} %`,
  ];
  return `| ${cells.join(" | ")} |`;
};

/**
 * The markdown summary of one case.
 * @param {ReviewCase} review - the case
 * @param {{ seconds: number, refusal: string | null, proposals: number, shots: LiftShot[], slopes: ReviewSlope[], errors: string[] }} result - what happened
 * @returns {string} the summary
 */
const summary = (review, { seconds, refusal, proposals, shots, slopes, errors }) => {
  const lines = [
    `# ${review.title}`,
    "",
    `Resorts: ${review.resorts.join(", ")}. Lasso: ${review.tool}, answered after ${seconds.toFixed(1)} s with ${String(proposals)} proposals, all accepted.`,
    "",
    `Design file: [${review.name}.json](${review.name}.json) (open the app and press 📂 Load).`,
    "",
  ];
  if (refusal !== null) {
    lines.push(`**Refused:** ${oneLine(refusal)}`, "");
  }
  lines.push(
    "Proposals before accepting:",
    "",
    `![proposals](${review.name}/proposals.png)`,
    "",
    "The design after accepting every proposal:",
    "",
    `![overview](${review.name}/overview.png)`,
    "",
    `## ${String(shots.length)} new lifts`,
    "",
    "| Lift | Type | Bottom / top | Length | Rise | Inclination | Pylons | Capacity | Own slope | Warnings | Close-up |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
    ...shots.map((shot) => liftRow(shot)),
    "",
    `## ${String(slopes.length)} new slopes`,
    "",
    "| Slope | Class | Top / bottom | Length | Drop | Mean grade |",
    "|---|---|---|---|---|---|",
    ...slopes.map((slope) => slopeRow(slope)),
    "",
    "## Close-ups",
    "",
    ...shots.flatMap(({ lift, shot }) => [`### ${lift.name}`, "", `![${lift.name}](${shot})`, ""]),
  );
  if (errors.length > 0) {
    lines.push("## Console errors", "", ...errors.map((error) => `- ${oneLine(error)}`), "");
  }
  return lines.join("\n");
};

/**
 * Take a picture of the page.
 * @param {Page} page - the app page
 * @param {string} file - path below the output folder
 */
const shoot = async (page, file) => {
  await settle(page);
  await page.screenshot({ path: path.join(OUT, file) });
};

/**
 * Close-ups of every new lift, each with its panel open and its own slope framed.
 * @param {Page} page - the app page
 * @param {ReviewCase} review - the case
 * @param {ReviewState} state - the state after accepting
 * @param {ReviewLift[]} lifts - the new lifts
 * @returns {Promise<LiftShot[]>} the lifts with their close-ups
 */
const liftShots = async (page, review, state, lifts) => {
  /** @type {LiftShot[]} */
  const shots = [];
  for (const [index, lift] of lifts.entries()) {
    const own = ownSlope(state, lift);
    const points = [...lift.cable, ...own.flatMap((slope) => slope.coords)].map((coord) => lonLat(coord));
    // A top-down view selects the lift reliably; the camera then turns to look across it, so its length and rise both show.
    await frame(page, points, { padding: CLOSE_PADDING, pitch: 0, bearing: 0 });
    if (!(await selectLift(page, lift))) {
      throw new Error(`no click along ${lift.name} selects it`);
    }
    const bottom = lonLat(defined(lift.cable[0], "an empty cable"));
    const top = lonLat(defined(lift.cable.at(-1), "an empty cable"));
    await frame(page, points, {
      padding: CLOSE_PADDING,
      pitch: CLOSE_PITCH,
      bearing: azimuth(bottom, top) - QUARTER_TURN,
    });
    const shot = `${review.name}/lift-${String(index + 1).padStart(2, "0")}.png`;
    await shoot(page, shot);
    await press(page, "✖️ Close");
    shots.push({ lift, own, shot });
  }
  return shots;
};

/**
 * Every point of the open proposals.
 * @param {Page} page - the app page
 * @returns {Promise<LonLat[]>} their slope and cable points
 */
const proposalPoints = async (page) => {
  const coords = await page.evaluate(() =>
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessApp.state.proposals.flatMap((proposal) => [
      ...proposal.slopes.flatMap((slope) => slope.coords),
      ...proposal.lifts.flatMap((lift) => lift.cable),
    ]),
  );
  return coords.map((coord) => lonLat(coord));
};

/**
 * Leave the lasso tool if accepting left it on, so clicks select objects again.
 * @param {Page} page - the app page
 * @param {string} tool - the lasso tool's label
 */
const leaveTool = async (page, tool) => {
  const mode = await page.evaluate(
    () =>
      /** @type {ModeHandle} */
      (/** @type {unknown} */ (/** @type {typeof globalThis & HarnessGlobals} */ (globalThis).harnessApp)).mode,
  );
  if (mode !== null) {
    await press(page, tool);
  }
};

/**
 * The steps of one review case on a booted app.
 * @param {Page} page - the app page
 * @param {ReviewCase} review - the case
 * @param {string[]} errors - the page's console errors
 * @returns {Promise<string>} one line on what happened
 */
const reviewCase = async (page, review, errors) => {
  for (const resort of review.resorts) {
    await loadResort(page, resort);
  }
  const before = await reviewState(page);
  const lasso = review.lasso(before);
  const seconds = await closeLasso(page, review.tool, lasso);
  const refusals = page.locator("#panel .refusal");
  const refusal = (await refusals.count()) > 0 ? await refusals.first().innerText() : null;
  const { proposals } = await reviewState(page);
  const view = { padding: OVERVIEW_PADDING, pitch: OVERVIEW_PITCH, bearing: OVERVIEW_BEARING };
  await frame(page, [...lasso, ...(await proposalPoints(page))], view);
  await shoot(page, `${review.name}/proposals.png`);
  if (proposals.length > 0) {
    await press(page, "✅ Accept all");
  }
  await leaveTool(page, review.tool);
  const after = await reviewState(page);
  const oldLifts = new Set(before.lifts.map((lift) => lift.id));
  const oldSlopes = new Set(before.slopes.map((slope) => slope.id));
  const lifts = after.lifts.filter((lift) => !oldLifts.has(lift.id));
  const slopes = after.slopes.filter((slope) => !oldSlopes.has(slope.id));

  const [download] = await Promise.all([page.waitForEvent("download"), press(page, "💾 Save")]);
  await download.saveAs(path.join(OUT, `${review.name}.json`));

  const added = [...lifts.flatMap((lift) => lift.cable), ...slopes.flatMap((slope) => slope.coords)];
  await frame(page, [...lasso, ...added.map((coord) => lonLat(coord))], view);
  await shoot(page, `${review.name}/overview.png`);
  const shots = await liftShots(page, review, after, lifts);
  writeFileSync(
    path.join(OUT, `${review.name}.md`),
    summary(review, { seconds, refusal, proposals: proposals.length, shots, slopes, errors }),
  );
  const types = lifts.map((lift) => lift.type).join(", ");
  const refused = refusal === null ? "" : `, refused: ${oneLine(refusal)}`;
  return `${review.name}: ${seconds.toFixed(1)} s, ${String(proposals.length)} proposals, ${String(lifts.length)} lifts (${types}), ${String(slopes.length)} slopes${refused}`;
};

/**
 * The message of a thrown value.
 * @param {unknown} error - the thrown value
 * @returns {string} its message
 */
const messageOf = (error) => (Error.isError(error) ? error.message : String(error));

/**
 * Run one review case and write its design file, pictures and summary; a failing case leaves its last picture and the reason.
 * @param {import("@playwright/test").Browser} browser - the browser
 * @param {ReviewCase} review - the case
 * @returns {Promise<string>} one line on what happened
 */
const runCase = async (browser, review) => {
  mkdirSync(path.join(OUT, review.name), { recursive: true });
  /** @type {string[]} */
  const errors = [];
  const page = await newPage(browser, errors);
  try {
    await boot(page);
    return await reviewCase(page, review, errors);
  } catch (error) {
    await page.screenshot({ path: path.join(OUT, review.name, "failure.png") });
    const failure = [
      `# ${review.title}`,
      "",
      `**Failed:** ${oneLine(messageOf(error))}`,
      "",
      `![failure](${review.name}/failure.png)`,
      "",
      ...errors.map((line) => `- ${oneLine(line)}`),
      "",
    ];
    writeFileSync(path.join(OUT, `${review.name}.md`), failure.join("\n"));
    return `${review.name}: FAILED ${oneLine(messageOf(error))}`;
  } finally {
    await page.context().close();
  }
};

await waitForServer();
const browser = await chromium.launch({ channel: "chrome", headless: true });
for (const review of RUN) {
  process.stdout.write(`${await runCase(browser, review)}\n`);
}
await browser.close();
server.kill();
process.stdout.write(`review written to ${OUT}\n`);
