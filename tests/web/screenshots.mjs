/*
The images of the README and the user guide, taken from the running app with real mouse and keyboard input on the local data build (HF files from data/hf/, DEM ranges from the cached alps_dem.tif, live OpenTopoMap tiles).
They tell one story in the same resorts: the guide's interface in Ischgl and its building steps in the empty Fimbatal beside it, the guest's views of 🏂 Ski at the Seebenalp in Flumserberg, the two extensions (the Fimbatal from Ischgl to the Fuorcla Tasna, skied once accepted, and Flumserberg onto the Spitzmeilen plateau), the three must-join connections and the Zugspitze to Ehrwald, which rock walls part, then the crash screen.
For each extension and connection it prints the resorts, the lifts and slopes built and the seconds from the lasso's closing double-click to the proposals: the facts the captions state.
Usage: node screenshots.mjs (from tests/web)
*/
import { LOCAL_HF, TILE_PATTERN, installRoutes } from "./e2e/routes.mjs";
import {
  acceptEach,
  act,
  actWithin,
  appState,
  clickAt,
  loadRow,
  loadTerrainOver,
  localRow,
  project,
  sceneCount,
  waitCameraRest,
  waitScenes,
} from "./e2e/helpers.mjs";
import { mkdirSync, readFileSync } from "node:fs";
import { chromium } from "@playwright/test";
import connectCases from "../../scripts/connect_cases.json" with { type: "json" };
import process from "node:process";
import { setTimeout as sleep } from "node:timers/promises";
import { itemAt, present } from "../../docs/js/strict.mjs";
import { distanceBetween } from "../../docs/js/state.mjs";
import { withServer } from "./lifecycle.mjs";
import { terrainEdges } from "../../docs/js/eurodem.mjs";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {import("@playwright/test").Browser} Browser
 * @typedef {import("maplibre-gl").JumpToOptions} JumpToOptions
 * @typedef {[number, number]} LonLat
 * @typedef {{ top: number, bottom: number, left: number, right: number }} Padding
 * @typedef {{ padding: Padding, pitch: number, bearing: number, zoomIn: number }} View the padding, pitch and bearing of a framed view, and how far it zooms in beyond the fit from straight above
 * @typedef {[string, string]} CaseEnd a resort and the name of one of its real lifts
 * @typedef {{ ends: [CaseEnd, CaseEnd], pad_deg: number }} ConnectCase one must-join pair
 * @typedef {{ budget_ms: number, cases: ConnectCase[] }} ConnectCases the shared must-join pairs
 * @typedef {(page: Page) => Promise<void>} Step one extra step of a showcase case
 * @typedef {object} Showcase one extension or connection of the showcase
 * @property {string} name - the stem of its two images
 * @property {"🤝 Connect" | "🪄 Extend"} tool - the lasso tool
 * @property {string[]} resorts - the resorts it loads, in order
 * @property {(state: PlannerState) => LonLat[]} lasso - the lasso's vertices, from the loaded state
 * @property {number} bearing - the compass bearing of its two views
 * @property {number} zoomIn - how far its two views zoom in beyond the fit from straight above
 * @property {Step} beforeTerrain - the step after the resorts load, before the terrain over the lasso loads
 * @property {Step} beforeClose - the step with the lasso drawn up to its last vertex, before the closing double-click
 * @property {Step} afterAccept - the step after every proposal is accepted and both images are taken
 */
/**
 * @typedef {{ turnPx: number, raisePx: number, wheelPx: number }} SkiLook how a guest's view is set by real input: a sideways drag that turns it round the guest, left for a negative one, a downward drag that raises it to look down onto the guest, up for a negative one, and a wheel that moves it farther away, nearer for a negative one, each in pixels
 */

const PORT = "8128";
const OUT = new URL("images/", new URL("../../documentation/", import.meta.url));
const VIEW = { width: 1600, height: 1000 };
const ISCHGL = "Ischgl/Samnaun – Silvretta Arena";
const SCUOL = "Scuol Motta Naluns";
const ISCHGL_SEARCH = "Ischgl";
const POLL_MS = 200;
const BOOT_MS = 600_000;
// A lasso may take long while other work loads the machine; every wait keys on the action-completion counter.
const LASSO_MS = 3_600_000;
// The last raster tiles fade in.
const FADE_MS = 2000;
// The JPEG quality of the map views: the panels' text stays sharp, the terrain shows no blocks.
const JPEG_QUALITY = 70;
const LOADING_SHOT_FRACTION = 0.3;
const MS_PER_S = 1000;
// The free map area between the sidebar and the right panel.
const SIDEBAR_PX = 380;
const PANEL_PX = 420;
const MARGIN_Y_PX = 60;
const HALF = 2;
const MIN_SLOPE_M = 700;
const GUIDE_BEARING = -25;
/** @type {JumpToOptions} */
const ISCHGL_OVERVIEW = { center: [10.325, 46.972], zoom: 12.7, pitch: 60, bearing: GUIDE_BEARING };
const CLOSE_PITCH = 55;
// A close view frames its object in the free map area beside the open right panel.
const CLOSE_PADDING = { top: 220, bottom: 160, left: 520, right: 560 };
// Selection tries points along a line from its middle outwards, in tenths of its length.
const SELECT_FRACTIONS = [0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8];
/*
The guide builds in the empty Fimbatal south of Ischgl's slopes, where nothing else stands, so what it builds is all there is to see.
A sketch of four points down the open east flank below the Pass dals Gips, west to the Heidelberger Hütte on the valley floor, and the chairlift back up beside it; their views look east-south-east up the flank, which faces them, far from Ischgl's lifts.
*/
const FIMBATAL_BEARING = 100;
/** @type {LonLat[]} */
const SKETCH = [
  [10.279, 46.906],
  [10.275, 46.9075],
  [10.27, 46.9088],
  [10.2645, 46.91],
];
// A sketch along the nearly level floor of the Fimbatal north of the Heidelberger Hütte: the run a skier has to push along.
// Seen from the north up the valley to the hut, so the Piz Val Grondabahn on the east flank stays behind the camera.
const PUSH_SKETCH = {
  points: /** @type {LonLat[]} */ ([
    [10.26, 46.918],
    [10.2585, 46.924],
    [10.257, 46.93],
  ]),
  bearing: -160,
};
const PUSH_WARNING = "Needs pushing";
// A sketch across the steep west flank of the Fimbatal below the Bidnerscharte: a sidehill a piste cuts deep into.
// The view looks west at the flank, which faces it.
const EARTHWORK_SKETCH = {
  points: /** @type {LonLat[]} */ ([
    [10.247, 46.938],
    [10.253, 46.944],
  ]),
  bearing: -80,
};
const EARTHWORK_WARNING = "Heavy earthwork";
const SLOPE_HEADING = "⛷️ Slope";
const SELECT_PADDING = { top: 200, bottom: 200, left: 560, right: 580 };
const LASSO_PADDING = { top: 90, bottom: 90, left: 460, right: 480 };
const PROPOSALS_PADDING = { top: 70, bottom: 50, left: 420, right: 440 };
const OVERVIEW_PADDING = { top: 60, bottom: 50, left: 400, right: 60 };
const SHOWCASE_PITCH = 50;
// A tilted view shows the near half of a fit from straight above larger and the far half smaller, so it can zoom in.
const SHOWCASE_ZOOM_IN = 0.5;
const EDGE_ZOOM = 12.6;
const EDGE_PITCH = 45;
// The edge view centres this far north of the edge, so the lit edge lies in the lower half of the picture.
const EDGE_VIEW_OFFSET_DEG = 0.012;
const ROUTE_PADDING = { top: 120, bottom: 120, left: 460, right: 480 };
const ROUTE_PITCH = 45;
const AREA_SHARD_LENGTH = 2;
/*
The Seebenalp in Flumserberg, where the Seeben chairlift comes down to two lakes in the forest.
The guest's views start on the Seebenpiste right beside the chairlift's line, facing down to the lakes, and at the chairlift's bottom station.
*/
const FLUMS = "Flumserberg";
const SEEBEN = "Seeben";
/** @type {LonLat} */
const SEEBENPISTE = [9.25348, 47.07733];
// A view's start node lies this near its ground point, m.
const START_NEAR_M = 10;
// A start clicks its node seen from straight above at this zoom.
const START_ZOOM = 15;
// A drag on the map moves in this many steps, so the app reads it as one gesture.
const DRAG_STEPS = 20;
/*
The guest's views, set by real drags at a third of a degree per pixel and by the wheel; within one entry each view starts from the one before.
The start looks down the Seebenpiste a little to the left, so the chairlift's line runs down beside the lakes; the flight turns round from over the lakes to look back over the Seebenalp from far behind.
At the bottom station the view turns round to the guest's face, the hood and its chairs behind it; the ride keeps looking back at the guest, down the line to the station and the lakes.
The design in the Fimbatal is seen from behind and above the guest at the top of its new lift, down its slopes.
*/
const SKI_LOOK = Object.freeze({
  hero: { turnPx: -40, raisePx: 10, wheelPx: 50 },
  flying: { turnPx: 600, raisePx: 70, wheelPx: 400 },
  boarding: { turnPx: -600, raisePx: 40, wheelPx: 350 },
  riding: { turnPx: 60, raisePx: 40, wheelPx: 300 },
  design: { turnPx: 100, raisePx: 40, wheelPx: 700 },
});
// A flight climbs, looking up by this drag, px, for this long, ms; the space bar's two presses that start it lie this far apart, ms.
const CLIMB_PX = -60;
const CLIMB_MS = 5000;
const FLAP_MS = 80;
// A ride is pictured this long after its chair has left the station, ms.
const RIDE_MS = 45_000;
// The middle of the free map area, where a drag on the guest's view starts.
const MAP_MIDDLE = { x: (SIDEBAR_PX + VIEW.width - PANEL_PX) / HALF, y: VIEW.height / HALF };
mkdirSync(OUT, { recursive: true });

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
  } else if (value !== undefined) {
    return value;
  } else {
    throw new Error("unreachable: a value exists or not");
  }
};

/**
 * The point at a fraction of a line's vertices.
 * @param {readonly PlannerCoord[]} line - the line
 * @param {number} fraction - from 0 (first vertex) to 1 (last vertex)
 * @returns {LonLat} the nearest vertex's ground point
 */
const alongLine = (line, fraction) => {
  const [lon, lat] = itemAt(line, Math.round(fraction * (line.length - 1)));
  return [lon, lat];
};

/**
 * The bounding box of points.
 * @param {readonly LonLat[]} points - the points, at least one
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
 * The ground points of planner coordinates.
 * @param {readonly PlannerCoord[]} coords - the coordinates
 * @returns {LonLat[]} their longitudes and latitudes
 */
const groundOf = (coords) => coords.map(([lon, lat]) => [lon, lat]);

/**
 * Screen position of a ground point.
 * @param {Page} page - the app page
 * @param {LonLat} point - the ground point
 * @returns {Promise<ScreenPoint>} its position on the screen
 */
const screenOf = async (page, [lon, lat]) => project(page, lon, lat);

/**
 * The crash screen's text, or null while the app runs.
 * @param {Page} page - the app page
 * @returns {Promise<string | null>} the crash message
 */
const crashText = async (page) => {
  const crash = page.locator("#crash");
  const isHidden = await crash.isHidden();
  if (isHidden) {
    return null;
  } else if (!isHidden) {
    return crash.innerText();
  } else {
    throw new Error("unreachable: the crash screen shows or not");
  }
};

/**
 * Fail the run with the crash message if the app has crashed.
 * @param {Page} page - the app page
 * @throws {Error} when the crash screen shows
 */
const failOnCrash = async (page) => {
  const text = await crashText(page);
  if (text !== null) {
    throw new Error(`the app crashed: ${text}`);
  } else if (text === null) {
    // The app runs.
  } else {
    throw new Error("unreachable: a crash text exists or not");
  }
};

/**
 * Wait until the map rests with every tile drawn, no request is in flight and no build is left in the planner's queue, then let the last tiles fade in.
 * @param {Page} page - the app page
 */
const settle = async (page) => {
  await page.waitForFunction(
    () => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      } else if (crash instanceof HTMLElement) {
        const { harnessApp } =
          /** @type {typeof globalThis & HarnessGlobals} */
          (globalThis);
        const { map } = harnessApp.view;
        const isSkiing = harnessApp.mode === "ski";
        // The 🏂 Ski scene sets its own sources anew every frame, so the map never counts as loaded there: its tiles do.
        let isDrawn = map.loaded();
        if (isSkiing) {
          isDrawn = map.areTilesLoaded();
        } else if (!isSkiing) {
          // The design map: every source loaded.
        } else {
          throw new Error("unreachable: the app skis or not");
        }
        return (
          crash.hidden === false ||
          (!harnessApp.busy &&
            harnessApp.drawing === 0 &&
            harnessApp.building.length === 0 &&
            isDrawn &&
            !map.isMoving())
        );
      } else {
        throw new Error("unreachable: the crash screen is an element or not");
      }
    },
    null,
    { timeout: LASSO_MS, polling: POLL_MS },
  );
  await sleep(FADE_MS);
  await failOnCrash(page);
};

/**
 * Take one picture of the whole page once the map has settled, as a JPEG: a map view compresses to a fraction of its PNG and stays crisp, while the pictures that are mostly interface text stay PNG.
 * @param {Page} page - the app page
 * @param {string} name - file name of the picture, ending in .jpg
 */
const shot = async (page, name) => {
  await settle(page);
  await page.screenshot({ path: new URL(name, OUT).pathname, type: "jpeg", quality: JPEG_QUALITY });
  process.stdout.write(`  ${name}\n`);
};

/**
 * Press one button by its exact label as one user action.
 * @param {Page} page - the app page
 * @param {string} name - the button label
 */
const press = async (page, name) => act(page, async () => page.getByRole("button", { name, exact: true }).click());

/**
 * Click a ground point with the real mouse as one user action.
 * @param {Page} page - the app page
 * @param {LonLat} point - the ground point
 */
const clickGround = async (page, point) => {
  const screen = await screenOf(page, point);
  await act(page, async () => clickAt(page, screen));
};

/**
 * Move the camera at once.
 * @param {Page} page - the app page
 * @param {JumpToOptions} options - the camera position
 */
const camera = async (page, options) => {
  await page.evaluate((jump) => {
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessApp.view.map.jumpTo(jump);
  }, options);
  await waitCameraRest(page);
};

/**
 * Move the camera at once to fit points: the zoom that fits them seen from straight above, kept when the camera tilts, so a pitched view stays centred on them.
 * @param {Page} page - the app page
 * @param {readonly LonLat[]} points - the points to frame
 * @param {View} view - padding, pitch, bearing and the zoom beyond the fit
 */
const frame = async (page, points, view) => {
  await page.evaluate(
    ([corners, { padding, pitch, bearing, zoomIn }]) => {
      const { map } =
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.view;
      const fit = map.cameraForBounds(corners, { padding, bearing });
      if (fit === undefined || fit.center === undefined || fit.zoom === undefined) {
        throw new Error("the points cannot be framed");
      } else if (fit.center !== undefined && fit.zoom !== undefined) {
        map.jumpTo({ center: fit.center, zoom: fit.zoom + zoomIn, bearing, pitch });
      } else {
        throw new Error("unreachable: a camera fits or not");
      }
    },
    /** @type {[[LonLat, LonLat], View]} */ ([boundsOf(points), view]),
  );
  await settle(page);
};

/**
 * Look at points from straight above, where nothing in front hides the ground a click aims at.
 * @param {Page} page - the app page
 * @param {readonly LonLat[]} points - the points the clicks aim at
 */
const topDown = async (page, points) =>
  frame(page, points, { padding: SELECT_PADDING, pitch: 0, bearing: 0, zoomIn: 0 });

/**
 * A fresh page with the dataset routed from the local data build and the live base map; confirmation dialogs are answered yes.
 * @param {Browser} browser - the browser
 * @param {Record<string, string>} overrides - dataset paths answered with replacement bytes
 * @returns {Promise<Page>} the page
 */
const open = async (browser, overrides) => {
  const context = await browser.newContext({ viewport: VIEW, deviceScaleFactor: 1 });
  await installRoutes(context, { hfRoot: LOCAL_HF, overrides });
  await context.unroute(TILE_PATTERN);
  const page = await context.newPage();
  page.on("pageerror", (error) => {
    process.stderr.write(`pageerror ${error.message}\n`);
  });
  page.on("dialog", async (dialog) => dialog.accept());
  await page.goto(`http://localhost:${PORT}/`);
  return page;
};

/**
 * Wait until the app has booted and keep its read-only handle on the page's global object.
 * @param {Page} page - a page that opened the app
 */
const booted = async (page) => {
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
 * Load resorts one after the other by clicking their search matches.
 * @param {Page} page - the booted app page
 * @param {readonly string[]} resorts - the resorts' exact names
 */
const loadResorts = async (page, resorts) => {
  for (const resort of resorts) {
    await loadRow(page, localRow(resort));
    await settle(page);
  }
};

/**
 * The selected object's id.
 * @param {Page} page - the app page
 * @returns {Promise<string | null>} the id, null while nothing is selected
 */
const selectedId = async (page) =>
  page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.selectedId,
  );

/**
 * Select an object with a real click and prove it, seen from straight above where nothing in front hides it: try points along its line from the middle outwards, away from both ends where other objects meet it, until the app selects it; then move the camera to the picture's view.
 * @param {Page} page - the app page
 * @param {{ id: string, name: string }} obj - the object
 * @param {readonly PlannerCoord[]} line - the object's line
 * @param {() => Promise<void>} look - moves the camera to the picture's view
 * @throws {Error} when no point along the line selects the object
 */
const select = async (page, obj, line, look) => {
  await topDown(page, groundOf(line));
  for (const fraction of SELECT_FRACTIONS) {
    await clickGround(page, alongLine(line, fraction));
    const id = await selectedId(page);
    if (id === obj.id) {
      await look();
      return;
    } else if (id !== obj.id) {
      // Another object or none: the next point.
    } else {
      throw new Error("unreachable: the panel shows the object or not");
    }
  }
  throw new Error(`no click along ${obj.name} selects it`);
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
 * The long slopes whose middle and ends lie in the free map area, nearest its middle first.
 * @param {Page} page - the app page
 * @returns {Promise<PlannerSlope[]>} the slopes
 */
const visibleSlopes = async (page) => {
  const { slopes } = await appState(page);
  const centre = MAP_MIDDLE;
  const candidates = await Promise.all(
    slopes
      .filter((slope) => slope.stats.length > MIN_SLOPE_M)
      .map(async (slope) => ({
        slope,
        points: await Promise.all(
          [0, 0.5, 1].map(async (fraction) => screenOf(page, alongLine(slope.coords, fraction))),
        ),
      })),
  );
  return candidates
    .filter(({ points }) => points.every((point) => isOnScreen(point)))
    .map(({ slope, points }) => ({
      slope,
      distance: Math.hypot(itemAt(points, 1).x - centre.x, itemAt(points, 1).y - centre.y),
    }))
    .toSorted((first, second) => first.distance - second.distance)
    .map(({ slope }) => slope);
};

/**
 * A close, tilted view of points in the free map area beside the open right panel.
 * @param {Page} page - the app page
 * @param {readonly LonLat[]} points - the points to frame
 * @param {number} bearing - the compass bearing the camera looks along
 * @returns {() => Promise<void>} moves the camera there
 */
const closeLook = (page, points, bearing) => async () =>
  frame(page, points, { padding: CLOSE_PADDING, pitch: CLOSE_PITCH, bearing, zoomIn: 0 });

/**
 * Sketch a slope with real clicks and a closing double-click, taking a picture before the double-click, and return the new slope.
 * @param {Page} page - the app page
 * @param {readonly LonLat[]} sketch - the sketch's points, at least two
 * @param {{ name: string, look: () => Promise<void> } | null} picture - the file name and view of the picture of the unfinished sketch, null for none
 * @returns {Promise<PlannerSlope>} the slope the sketch produced
 * @throws {Error} when the sketch produced no slope
 */
const sketchSlope = async (page, sketch, picture) => {
  const before = new Set((await appState(page)).slopes.map((slope) => slope.id));
  await topDown(page, sketch);
  await press(page, SLOPE_HEADING);
  for (const point of sketch.slice(0, -1)) {
    await clickGround(page, point);
  }
  if (picture !== null) {
    await picture.look();
    // The mouse heads for the last point, the straight line from the last point clicked running after it.
    const towards = await screenOf(page, itemAt(sketch, -1));
    await page.mouse.move(towards.x, towards.y, { steps: DRAG_STEPS });
    await shot(page, picture.name);
    await topDown(page, sketch);
  } else if (picture === null) {
    // No picture of this sketch.
  } else {
    throw new Error("unreachable: a picture is named or not");
  }
  const last = await screenOf(page, itemAt(sketch, -1));
  await act(page, async () => page.mouse.dblclick(last.x, last.y));
  await press(page, SLOPE_HEADING);
  const made = (await appState(page)).slopes.find((slope) => !before.has(slope.id));
  return defined(made, `the sketch produced no slope: ${await page.locator("#panel").innerText()}`);
};

/**
 * Sketch a slope whose panel carries a warning, and picture it selected.
 * @param {Page} page - the app page
 * @param {{ points: LonLat[], bearing: number }} sketch - the sketch's points and the bearing of its picture
 * @param {{ warning: string, picture: string }} expected - the warning its panel names and the picture's file name
 * @throws {Error} when the panel does not name the warning
 */
const warningSketch = async (page, { points, bearing }, { warning, picture }) => {
  const made = await sketchSlope(page, points, null);
  await select(page, made, made.coords, closeLook(page, groundOf(made.coords), bearing));
  const text = await page.locator("#panel").innerText();
  if (!text.includes(warning)) {
    throw new Error(`the sketch ${JSON.stringify(points)} has no warning ${warning}: ${text}`);
  } else if (text.includes(warning)) {
    await shot(page, picture);
    await press(page, "✖️ Close");
  } else {
    throw new Error("unreachable: the panel names the warning or not");
  }
};

/**
 * Sketch a slope down the Fimbatal's east flank and show the finished slope.
 * @param {Page} page - the app page
 * @returns {Promise<PlannerSlope>} the sketched slope
 */
const slopeSteps = async (page) => {
  const made = await sketchSlope(page, SKETCH, {
    name: "slope-sketch.jpg",
    look: closeLook(page, SKETCH, FIMBATAL_BEARING),
  });
  await select(page, made, made.coords, closeLook(page, groundOf(made.coords), FIMBATAL_BEARING));
  await shot(page, "slope-finished.jpg");
  await press(page, "✖️ Close");
  return made;
};

/**
 * The sketches whose slopes carry a warning, each picture showing one.
 * @param {Page} page - the app page
 */
const warningSteps = async (page) => {
  await warningSketch(page, PUSH_SKETCH, { warning: PUSH_WARNING, picture: "slope-needs-pushing.jpg" });
  await warningSketch(page, EARTHWORK_SKETCH, { warning: EARTHWORK_WARNING, picture: "slope-earthwork.jpg" });
};

/**
 * Build a chairlift from the bottom to the top of the sketched slope, show its details, then select its top in the node editor.
 * @param {Page} page - the app page
 * @param {PlannerSlope} along - the sketched slope the lift serves
 */
const liftSteps = async (page, along) => {
  const look = closeLook(page, groundOf(along.coords), FIMBATAL_BEARING);
  const before = new Set((await appState(page)).lifts.map((lift) => lift.id));
  /** @type {LonLat[]} */
  const stations = [alongLine(along.coords, 1), alongLine(along.coords, 0)];
  await topDown(page, stations);
  await act(page, async () => page.getByRole("button", { name: "Chairlift" }).click());
  await clickGround(page, itemAt(stations, 0));
  await look();
  // The mouse heads for the top station, the straight line of the lift to be running after it.
  const towards = await screenOf(page, itemAt(stations, 1));
  await page.mouse.move(towards.x, towards.y, { steps: DRAG_STEPS });
  await shot(page, "lift-place.jpg");
  await topDown(page, stations);
  await clickGround(page, itemAt(stations, 1));
  await act(page, async () => page.getByRole("button", { name: "Chairlift" }).click());
  const state = await appState(page);
  const lift = defined(
    state.lifts.find((candidate) => !before.has(candidate.id)),
    `the two stations built no lift: ${await page.locator("#panel").innerText()}`,
  );
  await select(page, lift, lift.cable, look);
  await shot(page, "lift-details.jpg");
  await press(page, "✖️ Close");
  await press(page, "🔗 Node");
  const top = defined(
    state.nodes.find((node) => node.id === lift.top),
    `no top station of ${lift.name}`,
  );
  await topDown(page, groundOf(lift.cable));
  await clickGround(page, [top.lon, top.lat]);
  await look();
  await shot(page, "node-editor.jpg");
  await press(page, "🔗 Node");
};

/**
 * The guide's steps: loading, search, the interface and a real slope's details in Ischgl, then the warning sketches, slope and lift building, their details and the node editor in the empty Fimbatal beside it.
 * @param {Browser} browser - the browser
 */
const guide = async (browser) => {
  process.stdout.write("guide: Ischgl and the Fimbatal\n");
  const page = await open(browser, {});
  await page.waitForFunction((fraction) => {
    const bar = document.querySelector("#loading progress");
    if (!(bar instanceof HTMLProgressElement)) {
      throw new TypeError("the page has no loading bar");
    } else if (bar instanceof HTMLProgressElement) {
      return bar.value > fraction;
    } else {
      throw new Error("unreachable: the loading bar is an element or not");
    }
  }, LOADING_SHOT_FRACTION);
  await page.screenshot({ path: new URL("loading.png", OUT).pathname });
  await booted(page);
  await page.locator("#search").fill(ISCHGL_SEARCH);
  await page.locator("#matches li").first().waitFor();
  await page.locator("#sidebar").screenshot({ path: new URL("search.png", OUT).pathname });
  await loadResorts(page, [ISCHGL]);
  /**
   * The overview of Ischgl's slopes.
   */
  const overview = async () => {
    await camera(page, ISCHGL_OVERVIEW);
    await settle(page);
  };
  await overview();
  const [first] = await visibleSlopes(page);
  const slope = defined(first, "no long slope in view");
  await select(page, slope, slope.coords, overview);
  await shot(page, "interface.jpg");
  await closeLook(page, groundOf(slope.coords), GUIDE_BEARING)();
  await shot(page, "slope-details.jpg");
  await press(page, "✖️ Close");
  await page.locator("#sidebar .modes").screenshot({ path: new URL("lift-types.png", OUT).pathname });
  // The warning sketches come first, so neither their pictures nor those of the slope and lift show the other build.
  await warningSteps(page);
  await liftSteps(page, await slopeSteps(page));
  await page.context().close();
};

/**
 * The node of the design nearest a ground point, which must lie within START_NEAR_M of it.
 * @param {PlannerState} state - the planner state
 * @param {LonLat} point - the ground point
 * @returns {PlannerNode} the node
 * @throws {Error} when no node lies that near
 */
const nodeAt = (state, point) => {
  const away = (/** @type {PlannerNode} */ node) => distanceBetween([node.lon, node.lat], point);
  const nearest = itemAt(
    state.nodes.toSorted((first, second) => away(first) - away(second)),
    0,
  );
  if (away(nearest) > START_NEAR_M) {
    throw new Error(`no node within ${String(START_NEAR_M)} m of ${JSON.stringify(point)}`);
  } else if (away(nearest) <= START_NEAR_M) {
    return nearest;
  } else {
    throw new Error("unreachable: a node lies near the point or not");
  }
};

/**
 * Start 🏂 Ski at a node with a real click, seen from straight above, and wait until its scene has loaded behind its loading screen.
 * @param {Page} page - the app page, in 🏂 Ski's node prompt
 * @param {PlannerNode} node - the start node
 */
const skiFrom = async (page, node) => {
  await camera(page, { center: [node.lon, node.lat], zoom: START_ZOOM, pitch: 0, bearing: 0 });
  await settle(page);
  const scenes = await sceneCount(page);
  await clickGround(page, [node.lon, node.lat]);
  await waitScenes(page, scenes + 1);
  await failOnCrash(page);
  await waitCameraRest(page);
};

/**
 * Drag the mouse across the middle of the map, which turns or raises the guest's view.
 * @param {Page} page - the app page in the 3D view
 * @param {ScreenPoint} by - the drag, px
 */
const dragBy = async (page, by) => {
  const from = { x: MAP_MIDDLE.x - by.x / HALF, y: MAP_MIDDLE.y - by.y / HALF };
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(from.x + by.x, from.y + by.y, { steps: DRAG_STEPS });
  await page.mouse.up();
};

/**
 * Set the guest's view by real input: turn it, raise it and move it away.
 * @param {Page} page - the app page in the 3D view
 * @param {SkiLook} look - the drags and the wheel
 */
const lookAround = async (page, { turnPx, raisePx, wheelPx }) => {
  await dragBy(page, { x: turnPx, y: 0 });
  await dragBy(page, { x: 0, y: raisePx });
  await page.mouse.move(MAP_MIDDLE.x, MAP_MIDDLE.y);
  await page.mouse.wheel(0, wheelPx);
};

/**
 * Step the simulation speed one stop by its key, − or +, and wait until the speed slider shows the speed.
 * @param {Page} page - the app page in the 3D view
 * @param {{ key: "Minus" | "Equal", label: string }} step - the key and the speed it sets
 */
const speedStep = async (page, { key, label }) => {
  await page.keyboard.press(key);
  await page.locator(".ski-speed-value").filter({ hasText: label }).waitFor();
};

// Every entry runs at ×1: − pauses the guest and every lift, and + lets them go on again.
const PAUSE = /** @type {const} */ ({ key: "Minus", label: "×0" });
const GO_ON = /** @type {const} */ ({ key: "Equal", label: "×1" });

/**
 * Fold the menu and the 🏂 Ski card to their heads by their triangles, or open them again, so the scene fills the picture.
 * @param {Page} page - the app page in the 3D view
 */
const foldPanels = async (page) => {
  await page.locator("#fold").click();
  await page.locator(".ski-fold").click();
};

/**
 * Lift the guest into a flight by the space bar pressed twice, climb looking up while forward is held, and wait until it flies.
 * @param {Page} page - the app page in the 3D view
 */
const flyUp = async (page) => {
  await page.keyboard.press("Space");
  await sleep(FLAP_MS);
  await page.keyboard.press("Space");
  await page.waitForFunction(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.skier.phase().kind === "flying",
  );
  await dragBy(page, { x: 0, y: CLIMB_PX });
  await page.keyboard.down("KeyW");
  await sleep(CLIMB_MS);
  await page.keyboard.up("KeyW");
};

/**
 * Board a lift near the guest by its numbered button and wait until its chair has carried the guest some way along its line.
 * @param {Page} page - the app page in the 3D view, the guest near the lift's bottom station
 * @param {string} lift - the lift's name
 */
const rideUp = async (page, lift) => {
  await page.locator("#ski-boards button", { hasText: lift }).first().click();
  await page.locator(".ski-countdown").filter({ hasText: "Arrives in" }).waitFor({ timeout: LASSO_MS });
  await sleep(RIDE_MS);
};

/**
 * The guest's views at the Seebenalp in Flumserberg: skiing down to the lakes, flying over them, at the chairlift's bottom station with its button to board, and riding it.
 * @param {Browser} browser - the browser
 */
const skiViews = async (browser) => {
  process.stdout.write(`ski: ${FLUMS}\n`);
  const page = await open(browser, {});
  await booted(page);
  await loadResorts(page, [FLUMS]);
  const state = await appState(page);
  await press(page, "🏂 Ski Mode");
  await skiFrom(page, nodeAt(state, SEEBENPISTE));
  await speedStep(page, PAUSE);
  await lookAround(page, SKI_LOOK.hero);
  await foldPanels(page);
  await shot(page, "ski-hero.jpg");
  await flyUp(page);
  await lookAround(page, SKI_LOOK.flying);
  await shot(page, "ski-flying.jpg");
  await foldPanels(page);
  await press(page, "🏂 Ski Mode");
  await press(page, "🏂 Ski Mode");
  const bottom = defined(
    state.lifts.find((lift) => lift.source_id !== null && lift.name === SEEBEN),
    `no real lift ${SEEBEN}`,
  ).bottom;
  await skiFrom(
    page,
    defined(
      state.nodes.find((node) => node.id === bottom),
      `no bottom station of ${SEEBEN}`,
    ),
  );
  await speedStep(page, PAUSE);
  await lookAround(page, SKI_LOOK.boarding);
  await shot(page, "ski-boarding.jpg");
  await speedStep(page, GO_ON);
  await rideUp(page, SEEBEN);
  await speedStep(page, PAUSE);
  await lookAround(page, SKI_LOOK.riding);
  await shot(page, "ski-chairlift.jpg");
  await page.context().close();
};

/**
 * Close a lasso along ground points with real clicks and a closing double-click, seen from straight above.
 * @param {Page} page - the app page
 * @param {Showcase} showcase - the case
 * @param {readonly LonLat[]} lasso - the lasso's vertices
 * @returns {Promise<number>} the seconds from the closing double-click to the answer
 */
const closeLasso = async (page, showcase, lasso) => {
  await frame(page, lasso, { padding: LASSO_PADDING, pitch: 0, bearing: 0, zoomIn: 0 });
  await press(page, showcase.tool);
  const corners = await Promise.all(lasso.map(async (point) => screenOf(page, point)));
  for (const corner of corners.slice(0, -1)) {
    await act(page, async () => clickAt(page, corner));
  }
  const last = itemAt(corners, -1);
  await page.mouse.move(last.x, last.y);
  await showcase.beforeClose(page);
  const start = Date.now();
  await actWithin(page, async () => page.mouse.dblclick(last.x, last.y), LASSO_MS);
  return (Date.now() - start) / MS_PER_S;
};

/**
 * Every point of the open proposals.
 * @param {Page} page - the app page
 * @returns {Promise<LonLat[]>} their slope and cable points
 */
const proposalPoints = async (page) => {
  const { proposals } = await appState(page);
  return groundOf(
    proposals.flatMap((proposal) => [
      ...proposal.slopes.flatMap((slope) => slope.coords),
      ...proposal.lifts.flatMap((lift) => lift.cable),
    ]),
  );
};

/**
 * Leave the lasso tool if accepting left it on, so clicks select objects again.
 * @param {Page} page - the app page
 * @param {string} tool - the lasso tool's label
 */
const leaveTool = async (page, tool) => {
  const mode = await page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.mode,
  );
  if (mode !== null) {
    await press(page, tool);
  } else if (mode === null) {
    // Accepting left the tool already.
  } else {
    throw new Error("unreachable: a mode is on or not");
  }
};

/**
 * The count of each lift type, as words.
 * @param {readonly PlannerLift[]} lifts - the lifts
 * @returns {string} for example "3 gondola, 1 chairlift"
 */
const typeCounts = (lifts) => {
  const counts = Map.groupBy(lifts, (lift) => lift.type);
  return [...counts].map(([type, members]) => `${String(members.length)} ${type}`).join(", ");
};

/**
 * One extension or connection: load its resorts, close its lasso, picture its proposals, accept each of them in turn and picture the result.
 * @param {Browser} browser - the browser
 * @param {Showcase} showcase - the case
 */
const runShowcase = async (browser, showcase) => {
  process.stdout.write(`${showcase.name}: ${showcase.resorts.join(" + ")}\n`);
  const page = await open(browser, {});
  await booted(page);
  await loadResorts(page, showcase.resorts);
  await showcase.beforeTerrain(page);
  const before = await appState(page);
  const lasso = showcase.lasso(before);
  const [[west, south], [east, north]] = boundsOf(lasso);
  await loadTerrainOver(page, [west, south, east, north]);
  const seconds = await closeLasso(page, showcase, lasso);
  const { proposals } = await appState(page);
  if (proposals.length === 0) {
    throw new Error(`the lasso proposed nothing: ${await page.locator("#panel").innerText()}`);
  } else if (proposals.length > 0) {
    const view = {
      padding: PROPOSALS_PADDING,
      pitch: SHOWCASE_PITCH,
      bearing: showcase.bearing,
      zoomIn: showcase.zoomIn,
    };
    await frame(page, await proposalPoints(page), view);
    await shot(page, `${showcase.name}-proposals.jpg`);
  } else {
    throw new Error("unreachable: a lasso proposes something or nothing");
  }
  await acceptEach(page);
  await leaveTool(page, showcase.tool);
  const after = await appState(page);
  const oldLifts = new Set(before.lifts.map((lift) => lift.id));
  const oldSlopes = new Set(before.slopes.map((slope) => slope.id));
  const lifts = after.lifts.filter((lift) => !oldLifts.has(lift.id));
  const slopes = after.slopes.filter((slope) => !oldSlopes.has(slope.id));
  const added = groundOf([...lifts.flatMap((lift) => lift.cable), ...slopes.flatMap((slope) => slope.coords)]);
  await frame(page, added, {
    padding: OVERVIEW_PADDING,
    pitch: SHOWCASE_PITCH,
    bearing: showcase.bearing,
    zoomIn: showcase.zoomIn,
  });
  await shot(page, `${showcase.name}.jpg`);
  process.stdout.write(
    `  ${seconds.toFixed(1)} s, ${String(proposals.length)} proposals (${String(proposals.filter((proposal) => proposal.ridden_down).length)} ridden down), ${String(lifts.length)} lifts (${typeCounts(lifts)}), ${String(slopes.length)} slopes\n`,
  );
  await showcase.afterAccept(page);
  await page.context().close();
};

/**
 * No extra step.
 */
const noStep = async () => {};

/**
 * The top station of the one real lift of this name.
 * @param {PlannerState} state - the planner state
 * @param {string} name - the lift's name
 * @returns {PlannerNode} its top station
 * @throws {Error} when the state holds no single real lift of that name
 */
const topStation = (state, name) => {
  const named = state.lifts.filter((lift) => lift.source_id !== null && lift.name === name);
  if (named.length !== 1) {
    throw new Error(`${String(named.length)} real lifts named ${name}`);
  } else if (named.length === 1) {
    const { top } = itemAt(named, 0);
    return defined(
      state.nodes.find((node) => node.id === top),
      `no top station of ${name}`,
    );
  } else {
    throw new Error("unreachable: one real lift of a name or not");
  }
};

const { cases: PAIRS } =
  /** @type {ConnectCases} */
  (/** @type {unknown} */ (connectCases));

/**
 * The must-join pair of two resorts.
 * @param {string} resortA - the first resort
 * @param {string} resortB - the second resort
 * @returns {ConnectCase} the pair
 */
const pairOf = (resortA, resortB) =>
  defined(
    PAIRS.find(({ ends }) => ends[0][0] === resortA && ends[1][0] === resortB),
    `no must-join pair ${resortA} and ${resortB}`,
  );

/**
 * The lasso of a must-join pair: the box around the named top station of each resort.
 * @param {ConnectCase} pair - the pair
 * @returns {(state: PlannerState) => LonLat[]} the lasso from the loaded state
 */
const pairLasso =
  ({ ends, pad_deg: pad }) =>
  (state) => {
    const tops = ends.map(([, lift]) => topStation(state, lift));
    const [[west, south], [east, north]] = boundsOf(tops.map((node) => [node.lon, node.lat]));
    return [
      [west - pad, south - pad],
      [east + pad, south - pad],
      [east + pad, north + pad],
      [west - pad, north + pad],
    ];
  };

/**
 * Hover the mouse over the south edge of the loaded terrain, seen from beyond it looking north, so the lit edge lies in front of the terrain.
 * @param {Page} page - the app page with a resort loaded
 * @throws {Error} when the loaded terrain has no south edge
 */
const edgeStep = async (page) => {
  const { dem_window: terrain } = await appState(page);
  const { rects } = present(terrain, "the loaded terrain");
  const edge = defined(
    terrainEdges(rects).find((candidate) => candidate.side === "south"),
    "the loaded terrain has no south edge",
  );
  const [[lon0, lat0], [lon1, lat1]] = edge.line;
  /** @type {LonLat} */
  const middle = [(lon0 + lon1) / HALF, (lat0 + lat1) / HALF];
  await camera(page, {
    center: [middle[0], middle[1] + EDGE_VIEW_OFFSET_DEG],
    zoom: EDGE_ZOOM,
    pitch: EDGE_PITCH,
    bearing: 0,
  });
  await settle(page);
  const point = await screenOf(page, middle);
  await page.mouse.move(point.x, point.y, { steps: 2 });
  const cursor = await page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.getCanvas().style.cursor,
  );
  if (cursor !== "pointer") {
    throw new Error(`the mouse on the south edge does not light it up: the cursor is ${cursor}`);
  } else if (cursor === "pointer") {
    await shot(page, "terrain-edge.jpg");
  } else {
    throw new Error("unreachable: the edge lights up or not");
  }
};

/**
 * Open the resort summary's picker with the two loaded resorts listed.
 * @param {Page} page - the app page with Ischgl and Scuol loaded
 */
const summaryStep = async (page) => {
  await page.locator("[data-core-picker] > summary").click();
  await settle(page);
  await page.locator("#sidebar").screenshot({ path: new URL("summary.png", OUT).pathname });
  process.stdout.write("  summary.png\n");
  await page.locator("[data-core-picker] > summary").click();
};

/**
 * A route from Ischgl's Piz Val Grondabahn to Scuol's Champatsch I over the joined resorts, seen along the route.
 * @param {Page} page - the app page with Ischgl and Scuol joined
 * @throws {Error} when the planner finds no route
 */
const routeStep = async (page) => {
  const state = await appState(page);
  const [[, liftA], [, liftB]] = pairOf(ISCHGL, SCUOL).ends;
  const from = topStation(state, liftA);
  const to = topStation(state, liftB);
  /** @type {LonLat[]} */
  const ends = [
    [from.lon, from.lat],
    [to.lon, to.lat],
  ];
  await frame(page, ends, { padding: ROUTE_PADDING, pitch: 0, bearing: 0, zoomIn: 0 });
  await press(page, "🧭 Route planner");
  for (const end of ends) {
    await clickGround(page, end);
  }
  const routes = await page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.routes,
  );
  const found = Object.values(present(routes, "the route planner's routes"))
    .flatMap((byCriterion) => Object.values(byCriterion))
    .filter((route) => route !== null);
  if (found.length === 0) {
    throw new Error(`no route from ${liftA} to ${liftB}: ${await page.locator("#panel").innerText()}`);
  } else if (found.length > 0) {
    const points = groundOf(found.flatMap((route) => route.coords));
    await frame(page, points, {
      padding: PROPOSALS_PADDING,
      pitch: ROUTE_PITCH,
      bearing: GUIDE_BEARING,
      zoomIn: SHOWCASE_ZOOM_IN,
    });
    await shot(page, "route-planner.jpg");
  } else {
    throw new Error("unreachable: routes found or none");
  }
};

/*
The whole Fimbatal (Val Fenga) south of Ischgl: from the Gampenbahn's bottom station at the Gampenalp south past the Heidelberger Hütte to the head of the valley below the Fuorcla Tasna.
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

/*
The high plateau of the Flumserberge south and south-west of the ski area's tops: the lasso holds the Leist and Maschgenkamm tops in the north, runs south along the east flank past the Spitzmeilenhütte, closes about 1 km south of the Spitzmeilen and returns north along the west side of the Magerrain and the Erdisgulmen.
*/
/** @type {LonLat[]} */
const FLUMSERBERG = [
  [9.262, 47.074],
  [9.262, 47.058],
  [9.266, 47.036],
  [9.258, 47.02],
  [9.24, 47.014],
  [9.222, 47.016],
  [9.208, 47.026],
  [9.205, 47.04],
  [9.207, 47.052],
  [9.215, 47.064],
  [9.228, 47.074],
];

/*
The Zugspitze and Ehrwald: a box over both, from the Ehrwalder Alm across the rock walls of the Zugspitze to the Zugspitzplatt and north to the Eibsee.
*/
/** @type {LonLat[]} */
const ZUGSPITZE_EHRWALD = [
  [10.915, 47.39],
  [11.012, 47.39],
  [11.012, 47.462],
  [10.915, 47.462],
];

/**
 * The lasso of an extension, a fixed polygon.
 * @param {LonLat[]} polygon - its vertices
 * @returns {() => LonLat[]} the lasso, whatever the loaded state
 */
const fixedLasso = (polygon) => () => polygon;

/**
 * Picture the Fimbatal lasso drawn up to its last vertex.
 * @param {Page} page - the app page
 */
const lassoStep = async (page) => shot(page, "extend-lasso.jpg");

/**
 * Ski the accepted extension from the top of its highest new lift, looking down its slopes, then leave 🏂 Ski.
 * @param {Page} page - the app page with every proposal accepted
 */
const skiDesignStep = async (page) => {
  const state = await appState(page);
  const tops = state.lifts
    .filter((lift) => lift.source_id === null)
    .map((lift) =>
      defined(
        state.nodes.find((node) => node.id === lift.top),
        `no top station of ${lift.name}`,
      ),
    );
  await press(page, "🏂 Ski Mode");
  await skiFrom(
    page,
    itemAt(
      tops.toSorted((first, second) => second.z - first.z),
      0,
    ),
  );
  await speedStep(page, PAUSE);
  await lookAround(page, SKI_LOOK.design);
  await foldPanels(page);
  await shot(page, "ski-fimbatal.jpg");
  await foldPanels(page);
  await press(page, "🏂 Ski Mode");
};

/** @type {Showcase[]} */
const SHOWCASE = [
  {
    name: "extend-fimbatal",
    tool: "🪄 Extend",
    resorts: [ISCHGL],
    lasso: fixedLasso(FIMBATAL),
    bearing: -20,
    zoomIn: SHOWCASE_ZOOM_IN,
    beforeTerrain: edgeStep,
    beforeClose: lassoStep,
    afterAccept: skiDesignStep,
  },
  {
    name: "extend-flumserberg",
    tool: "🪄 Extend",
    resorts: [FLUMS],
    lasso: fixedLasso(FLUMSERBERG),
    bearing: -20,
    zoomIn: SHOWCASE_ZOOM_IN,
    beforeTerrain: noStep,
    beforeClose: noStep,
    afterAccept: noStep,
  },
  {
    name: "connect-ischgl-scuol",
    tool: "🤝 Connect",
    resorts: [ISCHGL, SCUOL],
    lasso: pairLasso(pairOf(ISCHGL, SCUOL)),
    bearing: 70,
    zoomIn: SHOWCASE_ZOOM_IN,
    beforeTerrain: summaryStep,
    beforeClose: noStep,
    afterAccept: routeStep,
  },
  {
    name: "connect-arlberg-kappl",
    tool: "🤝 Connect",
    resorts: ["Ski Arlberg", "Kappl"],
    lasso: pairLasso(pairOf("Ski Arlberg", "Kappl")),
    bearing: 0,
    zoomIn: SHOWCASE_ZOOM_IN,
    beforeTerrain: noStep,
    beforeClose: noStep,
    afterAccept: noStep,
  },
  {
    name: "connect-see-serfaus",
    tool: "🤝 Connect",
    resorts: ["See", "Serfaus Fiss Ladis"],
    lasso: pairLasso(pairOf("See", "Serfaus Fiss Ladis")),
    bearing: -20,
    zoomIn: SHOWCASE_ZOOM_IN,
    beforeTerrain: noStep,
    beforeClose: noStep,
    afterAccept: noStep,
  },
  {
    name: "connect-zugspitze-ehrwald",
    tool: "🤝 Connect",
    resorts: ["Gletscher-Skigebiet Zugspitze, Ski resort Zugspitze", "Skigebiet Ehrwalder Wettersteinbahnen"],
    lasso: fixedLasso(ZUGSPITZE_EHRWALD),
    // Looking north-north-east across the Ehrwald basin: Ehrwald in front, the line up the rock face to the crest and on
    // down into the Zugspitzplatt behind. The join climbs some 1500 m away from the view, which lifts its far end up the
    // picture as much as the tilt shrinks it, so this view zooms in no further than the fit.
    bearing: 20,
    zoomIn: 0,
    beforeTerrain: noStep,
    beforeClose: noStep,
    afterAccept: noStep,
  },
];

/**
 * The crash screen on a broken data contract: Ischgl's area file with an unknown feature kind.
 * @param {Browser} browser - the browser
 */
const crashScreen = async (browser) => {
  process.stdout.write("crash screen\n");
  const [id] = localRow(ISCHGL);
  const file = `areas/${id.slice(0, AREA_SHARD_LENGTH)}/${id}.geojson`;
  /** @type {unknown} */
  const parsed = JSON.parse(readFileSync(`${LOCAL_HF}/${file}`, "utf8"));
  const broken =
    /** @type {{ features: { properties: { kind: string } }[] }} */
    (parsed);
  itemAt(broken.features, 0).properties.kind = "teleporter";
  const page = await open(browser, { [file]: JSON.stringify(broken) });
  await booted(page);
  await page.locator("#search").fill(ISCHGL_SEARCH);
  await page.locator("#matches li").first().waitFor();
  await page.locator("#search").press("Enter");
  await page.locator("#crash").waitFor({ state: "visible", timeout: BOOT_MS });
  await page.screenshot({ path: new URL("crash.png", OUT).pathname });
  process.stdout.write("  crash.png\n");
  await page.context().close();
};

await withServer(PORT, "ignore", async () => {
  // The browser closes when the work ends, also when it fails, and the server stops after it.
  await using browser = await chromium.launch({ channel: "chrome", headless: true });
  await guide(browser);
  await skiViews(browser);
  for (const showcase of SHOWCASE) {
    await runShowcase(browser, showcase);
  }
  await crashScreen(browser);
});
process.stdout.write("images written to documentation/images/\n");
