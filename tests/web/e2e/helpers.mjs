/*
Shared harness of the end-to-end specs: routed network, collected console errors, long tasks and progress values, and waits keyed on the action-completion counter on <body>.
*/
import { LOCAL_HF, installRoutes } from "./routes.mjs";
import { expect } from "@playwright/test";
import path from "node:path";
import { readFileSync } from "node:fs";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {[string, string, string, number, number, [number, number, number, number], number, number]} IndexRow one row of index.json: id, name, country, lon, lat, box, lifts, downhill km
 * @typedef {{ properties: { kind: string, id: string, name: string } }} AreaFeature one feature of an area file
 * @typedef {{ features: AreaFeature[] }} AreaFile one area file
 * @typedef {{ declineNext: boolean }} Dialogs whether the next confirmation dialog is declined instead of accepted
 */

export const GRUENTEN = "Grünten";
export const ZUGSPITZE = "Zugspitze";
const LONG_TASK_MS = 200;
const ACTION_MS = 240_000;
const AREA_SHARD_LENGTH = 2;
const LASSO_PADDING = { top: 90, bottom: 90, left: 460, right: 480 };

/**
 * Record in the page, before any app code runs, the main-thread long tasks and every progress-bar value.
 * @throws {TypeError} when a progress panel holds no progress bar
 */
function instrument() {
  const harness =
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis);
  harness.harnessLongTasks = [];
  harness.harnessProgress = { loading: [], work: [] };
  new PerformanceObserver((list) => {
    for (const entry of list.getEntries()) {
      harness.harnessLongTasks.push({ start: entry.startTime, duration: entry.duration });
    }
  }).observe({ type: "longtask", buffered: true });
  /** @type {("loading" | "work")[]} */
  const panels = ["loading", "work"];
  const poll = () => {
    for (const id of panels) {
      const panel = document.querySelector(`#${id}`);
      const seq = harness.harnessProgress[id];
      if (panel instanceof HTMLElement && panel.hidden === false) {
        const bar = panel.querySelector("progress");
        if (bar === null) {
          throw new TypeError(`#${id} holds no progress bar`);
        }
        if (seq.length === 0 || seq.at(-1) !== bar.value) {
          seq.push(bar.value);
        }
      } else if (panel instanceof HTMLElement && seq.length > 0 && seq.at(-1) !== "end") {
        seq.push("end");
      }
    }
    requestAnimationFrame(poll);
  };
  requestAnimationFrame(poll);
}

/**
 * The action-completion counter on <body>.
 * @param {Page} page - the app page
 * @returns {Promise<number>} the number of completed actions
 */
export const doneCount = async (page) => page.evaluate(() => Number(document.body.dataset["done"]));

/**
 * Wait until the app has completed `count` actions or crashed.
 * @param {Page} page - the app page
 * @param {number} count - the number of completed actions to wait for
 */
export async function waitDone(page, count) {
  await page.waitForFunction(
    (wanted) => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      }
      return Number(document.body.dataset["done"]) >= wanted || crash.hidden === false;
    },
    count,
    { timeout: ACTION_MS },
  );
}

/**
 * Open the app on routed fixtures and wait until it has booted.
 * @param {Page} page - a fresh page
 * @param {{ overrides: Readonly<Record<string, string>>, hfRoot: string }} sources - replacement dataset files and the local dataset folder
 * @returns {Promise<{ errors: string[], dialogs: Dialogs, hf: import("./routes.mjs").HfLog }>} the console errors collected from here on, the dialog switch and the log of Hugging Face requests
 */
export async function openApp(page, { overrides, hfRoot }) {
  /** @type {string[]} */
  const errors = [];
  page.on("console", (message) => {
    if (message.type() === "error") {
      errors.push(message.text());
    }
  });
  page.on("pageerror", (error) => errors.push(error.message));
  // Confirmation dialogs are answered yes, unless a test asks to decline the next one.
  /** @type {Dialogs} */
  const dialogs = { declineNext: false };
  page.on("dialog", async (dialog) => {
    if (dialogs.declineNext) {
      dialogs.declineNext = false;
      await dialog.dismiss();
      return;
    }
    await dialog.accept();
  });
  page.on("worker", (worker) =>
    worker.on("console", (message) => {
      if (message.type() === "error") {
        errors.push(`worker: ${message.text()}`);
      }
    }),
  );
  const hf = await installRoutes(page.context(), { hfRoot, overrides });
  await page.addInitScript(instrument);
  await page.goto("./");
  await waitDone(page, 1);
  await expect(page.locator("#crash")).toBeHidden();
  // Booting parses the map libraries; the 200 ms budget holds from here on, while the planner works. Wait predicates must be synchronous, so the app's read-only handle is kept on the page's global object for them.
  await page.evaluate(async (specifier) => {
    const harness =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis);
    harness.harnessLongTasks = [];
    /** @type {Promise<unknown>} */
    const loading = import(specifier);
    const main =
      /** @type {{ app: HarnessApp }} */
      (await loading);
    harness.harnessApp = main.app;
  }, "./js/main.mjs");
  return { errors, dialogs, hf };
}

/**
 * Run one user action and wait until the app counts it as completed, no request is in flight and the map has drawn the result, for at most `ms`; input the app held meanwhile starts its action before the count, so that action is waited for too.
 * @param {Page} page - the app page
 * @param {() => Promise<unknown>} action - the user action
 * @param {number} ms - the longest wait
 */
export async function actWithin(page, action, ms) {
  const before = await doneCount(page);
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
    { timeout: ms },
  );
  await expect(page.locator("#crash")).toBeHidden();
}

/**
 * Run one user action and wait until the app counts it as completed, no request is in flight and the map has drawn the result (a double-click completes its two clicks before the request it sends).
 * @param {Page} page - the app page
 * @param {() => Promise<unknown>} action - the user action
 */
export async function act(page, action) {
  await actWithin(page, action, ACTION_MS);
}

/**
 * The planner state the app holds.
 * @param {Page} page - the app page
 * @returns {Promise<PlannerState>} the state
 */
export const appState = async (page) =>
  page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.state,
  );

/**
 * Screen position of a ground point of the terrain-draped map.
 * @param {Page} page - the app page
 * @param {number} lon - longitude of the point
 * @param {number} lat - latitude of the point
 * @returns {Promise<ScreenPoint>} its position on the screen
 */
export const project = async (page, lon, lat) =>
  page.evaluate(([x, y]) => {
    const point =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.project([x, y]);
    return { x: point.x, y: point.y };
  }, /** @type {[number, number]} */ ([lon, lat]));

/**
 * Wait until the camera rests, so screen positions are stable.
 * @param {Page} page - the app page
 */
async function waitCameraRest(page) {
  await page.waitForFunction(
    () =>
      !(
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.view.map.isMoving()
      ),
  );
}

/**
 * Search a resort, load it with Enter, and wait until the camera flight, part of the view, rests.
 * @param {Page} page - the app page
 * @param {string} text - the search text
 */
export async function searchAndLoad(page, text) {
  await page.locator("#search").fill(text);
  await act(page, async () => page.locator("#search").press("Enter"));
  await waitCameraRest(page);
}

/**
 * Click a screen point with the real mouse.
 * @param {Page} page - the app page
 * @param {ScreenPoint} point - the point
 */
export async function clickAt(page, point) {
  await page.mouse.click(point.x, point.y);
}

/**
 * Check that each run of progress values starts at 0 or above and never decreases.
 * @param {ProgressValue[]} seq - the recorded values of one progress bar
 */
function expectMonotonic(seq) {
  let last = -1;
  for (const value of seq) {
    if (value === "end") {
      last = -1;
    } else if (value === 0 && last === -1) {
      last = 0;
    } else {
      expect(value).toBeGreaterThanOrEqual(last);
      last = value;
    }
  }
}

/**
 * Check the run's health: no crash, no console error, no long main-thread task, and monotonic progress bars.
 * @param {Page} page - the app page
 * @param {string[]} errors - the console errors collected by openApp
 */
export async function expectHealthy(page, errors) {
  await expect(page.locator("#crash")).toBeHidden();
  expect(errors).toEqual([]);
  const long = await page.evaluate(
    (ms) =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessLongTasks.filter((task) => task.duration > ms),
    LONG_TASK_MS,
  );
  expect(long).toEqual([]);
  const progress = await page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessProgress,
  );
  for (const seq of Object.values(progress)) {
    expectMonotonic(seq);
  }
}

/**
 * Toggle a mode with its sidebar button.
 * @param {Page} page - the app page
 * @param {string} label - the button's exact label
 */
export async function enterMode(page, label) {
  await act(page, async () => page.getByRole("button", { name: label, exact: true }).click());
}

/**
 * The search index of the local data build.
 * @returns {IndexRow[]} its rows
 */
const localIndex = () => {
  /** @type {unknown} */
  const rows = JSON.parse(readFileSync(path.join(LOCAL_HF, "index.json"), "utf8"));
  return /** @type {IndexRow[]} */ (rows);
};

/**
 * A resort of the local data build by its exact name: the largest one of that name with a lift or a downhill kilometre.
 * @param {string} name - the resort name
 * @returns {IndexRow} its index row
 * @throws {Error} when the local data build has no such resort
 */
export const localRow = (name) => {
  const [row] = localIndex()
    .filter((candidate) => candidate[1] === name && (candidate[6] > 0 || candidate[7] > 0))
    .toSorted((first, second) => second[7] - first[7]);
  if (row === undefined) {
    throw new Error(`no resort ${name} in the local data build`);
  }
  return row;
};

/**
 * The area file of a resort of the local data build.
 * @param {IndexRow} row - the resort's index row
 * @returns {AreaFile} its area file
 */
export const localArea = (row) => {
  /** @type {unknown} */
  const area = JSON.parse(
    readFileSync(path.join(LOCAL_HF, "areas", row[0].slice(0, AREA_SHARD_LENGTH), `${row[0]}.geojson`), "utf8"),
  );
  return /** @type {AreaFile} */ (area);
};

/**
 * Load one search result by clicking it, and wait until the camera rests.
 * @param {Page} page - the app page
 * @param {IndexRow} row - the resort's index row
 */
export async function loadRow(page, row) {
  await page.locator("#search").fill(row[1]);
  const match = page.locator("#matches li", { hasText: `${row[1]} (${row[2]})` }).first();
  await act(page, async () => match.click());
  await waitCameraRest(page);
}

/**
 * One element of a list, which must exist.
 * @template T
 * @param {readonly T[]} items - the list
 * @param {number} index - the element's index, negative from the end
 * @returns {T} the element
 * @throws {Error} when the index lies outside the list
 */
export function itemAt(items, index) {
  const item = items.at(index);
  if (item === undefined) {
    throw new Error(`no item ${String(index)} in a list of ${String(items.length)}`);
  }
  return item;
}

/**
 * Frame a box beside the side panels and close a lasso of the tool `label` along its corners with real clicks.
 * Resolves when the extension has finished, after at most `ms`, with the milliseconds from the closing double-click to its end.
 * @param {Page} page - the app page
 * @param {string} label - the lasso tool's button label
 * @param {[number, number, number, number]} box - west, south, east, north
 * @param {number} ms - the longest wait for the extension
 * @returns {Promise<number>} the milliseconds the extension took
 */
export async function lassoBox(page, label, [west, south, east, north], ms) {
  /** @type {[[number, number], [number, number]]} */
  const bounds = [
    [west, south],
    [east, north],
  ];
  await page.evaluate(([corners, padding]) => {
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessApp.view.map.fitBounds(corners, { padding, duration: 0, pitch: 0, bearing: 0 });
  }, /** @type {[typeof bounds, typeof LASSO_PADDING]} */ ([bounds, LASSO_PADDING]));
  await waitCameraRest(page);
  await enterMode(page, label);
  /** @type {ScreenPoint[]} */
  const corners = [];
  /** @type {[number, number][]} */
  const lonLats = [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
  ];
  for (const [lon, lat] of lonLats) {
    corners.push(await project(page, lon, lat));
  }
  for (const corner of corners.slice(0, -1)) {
    await act(page, async () => clickAt(page, corner));
  }
  const last = itemAt(corners, -1);
  const t0 = Date.now();
  await actWithin(page, async () => page.mouse.dblclick(last.x, last.y), ms);
  return Date.now() - t0;
}

/**
 * Plan a route from node `from` to node `to` and from `to` back to `from` with the route planner; each must exist.
 * @param {Page} page - the app page
 * @param {PlannerNode} from - the first end
 * @param {PlannerNode} to - the other end
 * @returns {Promise<PlannerRoutes[]>} the two route sets, one per direction, keyed like the planner's answer
 * @throws {Error} when the planner holds no routes after a successful plan
 */
export async function routesBothWays(page, from, to) {
  await enterMode(page, "🧭 Route planner");
  /** @type {PlannerRoutes[]} */
  const out = [];
  /** @type {[PlannerNode, PlannerNode][]} */
  const directions = [
    [from, to],
    [to, from],
  ];
  for (const [start, end] of directions) {
    await act(page, async () => clickAt(page, await project(page, start.lon, start.lat)));
    await act(page, async () => clickAt(page, await project(page, end.lon, end.lat)));
    await expect(page.locator(".refusal")).toHaveCount(0);
    expect(await page.locator("#panel-body .browse").count()).toBeGreaterThan(0);
    const routes = await page.evaluate(
      () =>
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.routes,
    );
    if (routes === null) {
      throw new Error("the route planner shows routes but holds none");
    }
    out.push(routes);
  }
  return out;
}

/**
 * The resort summary's text.
 * @param {Page} page - the app page
 * @returns {Promise<string>} the summary as shown
 */
export const summaryText = async (page) => page.locator("[data-summary]").innerText();
