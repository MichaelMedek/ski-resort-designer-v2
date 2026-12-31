/*
Shared harness of the end-to-end specs: routed network, collected console errors, long tasks and progress values, and waits keyed on the action-completion counter on <body>.
*/
import { LOCAL_HF, installRoutes } from "./routes.mjs";
import { cellRange, grownMosaic, rectOfRange, sameRect, terrainEdges } from "../../../docs/js/eurodem.mjs";
import { expect } from "@playwright/test";
import { itemAt } from "../../../docs/js/strict.mjs";
import path from "node:path";
import { readFileSync } from "node:fs";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {[string, string, string, number, number, [number, number, number, number], number, number]} IndexRow one row of index.json: id, name, country, lon, lat, box, lifts, downhill km
 * @typedef {{ properties: { kind: string, id: string, name: string } }} AreaFeature one feature of an area file
 * @typedef {{ features: AreaFeature[] }} AreaFile one area file
 * @typedef {{ declineNext: boolean, asked: string[] }} Dialogs whether the next confirmation dialog is declined instead of accepted, and every question asked so far
 */

export const GRUENTEN = "Grünten";
export const ZUGSPITZE = "Zugspitze";
const LONG_TASK_MS = 200;
// Where along an edge a click may aim, as fractions of its line, and the degrees of a half turn.
const CLICK_FRACTIONS = [0.5, 0.3, 0.7, 0.15, 0.85];
const HALF_TURN_DEG = 180;
const ACTION_MS = 240_000;
const AREA_SHARD_LENGTH = 2;
const LASSO_PADDING = { top: 90, bottom: 90, left: 460, right: 480 };
// Zooming out by the overshoot of the farthest point brings it inside the frame within a few steps, as a lower camera height only shrinks the terrain's displacement.
const FRAME_STEPS = 4;

/**
 * Record in the page, before any app code runs, the main-thread long tasks, the time each confirmation dialog waits for its answer, and every progress-bar value.
 * @throws {TypeError} when a progress panel holds no progress bar
 */
function instrument() {
  const harness =
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis);
  harness.harnessLongTasks = [];
  harness.harnessDialogs = [];
  // A modal confirmation blocks the main thread until it is answered: that wait is the user's, not the app's work, so it is recorded to be taken out of the task that holds it.
  const ask = confirm.bind(globalThis);
  globalThis.confirm = (message) => {
    const start = performance.now();
    const answer = ask(message);
    harness.harnessDialogs.push({ start, duration: performance.now() - start });
    return answer;
  };
  harness.harnessProgress = { loading: [], work: [] };
  new PerformanceObserver((list) => {
    for (const entry of list.getEntries()) {
      harness.harnessLongTasks.push({ start: entry.startTime, duration: entry.duration });
    }
  }).observe({ type: "longtask", buffered: true });
  /** @type {("loading" | "work")[]} */
  const panels = ["loading", "work"];
  // The operation each panel's bar showed when it was last recorded, none before the first.
  const operations = { loading: "", work: "" };
  /**
   * End the recorded operation of a panel's bar, once; it stays in this function, which the page runs on its own.
   * @param {"loading" | "work"} id - the panel's id
   */
  const endRun = (id) => {
    const seq = harness.harnessProgress[id];
    if (seq.length > 0 && seq.at(-1) !== "end") {
      seq.push("end");
    } else if (seq.length === 0 || seq.at(-1) === "end") {
      // Nothing recorded, or its end already.
    } else {
      throw new Error("unreachable: the bar's last operation is ended or not");
    }
  };
  /**
   * Record the value of a shown panel's progress bar when it changed, after the end of the operation before where the panel shows another one, which may follow it within one frame.
   * @param {HTMLElement} panel - the shown panel
   * @param {"loading" | "work"} id - the panel's id
   * @throws {TypeError} when the panel holds no progress bar
   */
  const recordBar = (panel, id) => {
    const seq = harness.harnessProgress[id];
    const operation = String(panel.dataset["operation"]);
    const isNewOperation = operation !== operations[id];
    if (isNewOperation) {
      endRun(id);
      operations[id] = operation;
    } else if (!isNewOperation) {
      // The same operation goes on.
    } else {
      throw new Error("unreachable: the panel shows the same operation or another");
    }
    const bar = panel.querySelector("progress");
    if (bar === null) {
      throw new TypeError(`#${id} holds no progress bar`);
    } else if (bar !== null) {
      if (seq.length === 0 || seq.at(-1) !== bar.value) {
        seq.push(bar.value);
      } else if (seq.length > 0 && seq.at(-1) === bar.value) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    } else {
      throw new Error("unreachable: the panel holds a progress bar or not");
    }
  };
  /**
   * Record the value of one progress bar while its panel shows, and its end once the panel hides.
   * @param {"loading" | "work"} id - the panel
   * @throws {TypeError} when a shown panel holds no progress bar
   */
  const record = (id) => {
    const panel = document.querySelector(`#${id}`);
    const isParsed = panel instanceof HTMLElement;
    const isUnparsed = !isParsed;
    const isHiddenPanel = isParsed && panel.hidden !== false;
    if (isUnparsed) {
      // Before the page parsed its panels nothing shows.
    } else if (panel.hidden === false) {
      recordBar(panel, id);
    } else if (isHiddenPanel) {
      endRun(id);
    } else {
      throw new Error("unreachable: a parsed panel is shown or hidden");
    }
  };
  const poll = () => {
    for (const id of panels) {
      record(id);
    }
    requestAnimationFrame(poll);
  };
  requestAnimationFrame(poll);
}

/**
 * Install in the page, before any app code runs, a planner worker whose requests a test can hold back and send on later in the order they were made: `harnessHold(only)` holds every request of the method `only`, or every request where `only` is null, and `harnessRelease()` sends the held ones on and holds none from then on. Only the planner's requests wait; the terrain worker's pass.
 */
export function holdablePlanner() {
  const harness =
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis);
  /** @type {(() => void)[]} */
  const held = [];
  /** @type {{ holding: boolean, only: string | null }} */
  const hold = { holding: false, only: null };
  harness.harnessHold = (only) => {
    hold.holding = true;
    hold.only = only;
  };
  harness.harnessRelease = () => {
    hold.holding = false;
    for (const send of held.splice(0)) {
      send();
    }
  };
  /**
   * Whether a request waits while the hold lasts: any request, or one of the held method.
   * @param {unknown} message - the request
   * @returns {boolean} whether it waits
   */
  const waits = (message) =>
    hold.holding &&
    (hold.only === null ||
      (typeof message === "object" && message !== null && "method" in message && message.method === hold.only));
  /**
   * A worker that holds back the planner's requests while a hold lasts.
   */
  class HoldingWorker extends Worker {
    /**
     * A worker of the page; the planner is the one of the module worker.mjs.
     * @param {string | URL} url - its script
     * @param {WorkerOptions} [options] - its options
     */
    constructor(url, options) {
      super(url, options);
      this.isPlanner = String(url).endsWith("/worker.mjs");
    }

    /**
     * Post a message to the worker, or hold it back while a hold lasts.
     * @override
     * @param {unknown} message - the message
     * @param {Transferable[] | StructuredSerializeOptions} [transfer] - what it transfers
     */
    postMessage(message, transfer) {
      const isHeld = this.isPlanner && waits(message);
      if (isHeld) {
        held.push(() => {
          this.pass(message, transfer);
        });
      } else if (!isHeld) {
        this.pass(message, transfer);
      } else {
        throw new Error("unreachable: a message is held or not");
      }
    }

    /**
     * Post a message on as the worker itself does.
     * @param {unknown} message - the message
     * @param {Transferable[] | StructuredSerializeOptions} [transfer] - what it transfers
     */
    pass(message, transfer) {
      if (Array.isArray(transfer)) {
        super.postMessage(message, { transfer });
      } else if (!Array.isArray(transfer)) {
        super.postMessage(message, transfer);
      } else {
        throw new Error("unreachable: a message transfers a list or takes options");
      }
    }
  }
  globalThis.Worker = HoldingWorker;
}

/**
 * Hold every planner request from now on, so each build the next actions queue stays queued until `releaseHeld` sends it on, whatever the planner's speed; the page needs `holdablePlanner` installed.
 * @param {Page} page - the app page
 */
export async function holdPlanner(page) {
  await page.evaluate(() => {
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessHold(null);
  });
}

/**
 * Wait until the app has completed more than `count` actions, the builds they queued still held, then send the held planner requests on.
 * @param {Page} page - the app page
 * @param {number} count - the actions completed before, as `waitSettled` takes it
 */
export async function releaseHeld(page, count) {
  await waitDone(page, count + 1);
  await page.evaluate(() => {
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessRelease();
  });
}

/**
 * The action-completion counter on <body>.
 * @param {Page} page - the app page
 * @returns {Promise<number>} the number of completed actions
 */
export const doneCount = async (page) => page.evaluate(() => Number(document.body.dataset["done"]));

/**
 * Wait until the app has completed `count` actions or crashed, whatever builds they queued.
 * @param {Page} page - the app page
 * @param {number} count - the number of completed actions to wait for
 */
export async function waitDone(page, count) {
  await page.waitForFunction(
    (wanted) => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      } else if (crash instanceof HTMLElement) {
        return Number(document.body.dataset["done"]) >= wanted || crash.hidden === false;
      } else {
        throw new Error("unreachable: the page has a crash screen or not");
      }
    },
    count,
    { timeout: ACTION_MS },
  );
}

/**
 * Wait until the ski scene has laid out the landscape of `count` entries, its first trees round the guest, or the app has crashed: the landscape counter on <body>.
 * @param {Page} page - the app page
 * @param {number} count - the number of landscapes to wait for
 */
export async function waitLandscapes(page, count) {
  await page.waitForFunction(
    (wanted) => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      } else if (crash instanceof HTMLElement) {
        return Number(document.body.dataset["landscapes"]) >= wanted || crash.hidden === false;
      } else {
        throw new Error("unreachable: the page has a crash screen or not");
      }
    },
    count,
    { timeout: ACTION_MS },
  );
}

/**
 * The number of ski scenes loaded behind their loading screen, the scene counter on <body>, none before the first.
 * @param {Page} page - the app page
 * @returns {Promise<number>} the number of scenes loaded
 */
export const sceneCount = async (page) =>
  page.evaluate(() => {
    const shown = document.body.dataset["scenes"];
    if (shown === undefined) {
      return 0;
    } else if (typeof shown === "string") {
      return Number(shown);
    } else {
      throw new Error("unreachable: the scene counter is shown or not");
    }
  });

/**
 * Wait until the ski scene has loaded `count` scenes behind its loading screen, or the app has crashed: the scene counter on <body>.
 * @param {Page} page - the app page
 * @param {number} count - the number of scenes to wait for
 */
export async function waitScenes(page, count) {
  await page.waitForFunction(
    (wanted) => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      } else if (crash instanceof HTMLElement) {
        return Number(document.body.dataset["scenes"]) >= wanted || crash.hidden === false;
      } else {
        throw new Error("unreachable: the page has a crash screen or not");
      }
    },
    count,
    { timeout: ACTION_MS },
  );
}

/**
 * Wait until the planner has named the objects of `count` accepts or loads, or the app has crashed: the naming counter on <body>.
 * @param {Page} page - the app page
 * @param {number} count - the number of namings to wait for
 */
export async function waitNamed(page, count) {
  await page.waitForFunction(
    (wanted) => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      } else if (crash instanceof HTMLElement) {
        return Number(document.body.dataset["named"]) >= wanted || crash.hidden === false;
      } else {
        throw new Error("unreachable: the page has a crash screen or not");
      }
    },
    count,
    { timeout: ACTION_MS },
  );
}

// The placeholder an accepted object holds until it is named: "New <adjectives> <noun> <type>", one adjective or, once a design holds every such combination, more.
export const PLACEHOLDER = /^New (?:[a-z]+ )+[a-z]+ (?:Lift|Run)$/v;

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
    } else if (message.type() !== "error") {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
  });
  page.on("pageerror", (error) => errors.push(error.message));
  // Confirmation dialogs are answered yes, unless a test asks to decline the next one.
  /** @type {Dialogs} */
  const dialogs = { declineNext: false, asked: [] };
  page.on("dialog", async (dialog) => {
    dialogs.asked.push(dialog.message());
    if (dialogs.declineNext) {
      dialogs.declineNext = false;
      await dialog.dismiss();
    } else if (!dialogs.declineNext) {
      await dialog.accept();
    } else {
      throw new Error("unreachable: a dialog is declined or not");
    }
  });
  page.on("worker", (worker) =>
    worker.on("console", (message) => {
      if (message.type() === "error") {
        errors.push(`worker: ${message.text()}`);
      } else if (message.type() !== "error") {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    }),
  );
  const hf = await installRoutes(page.context(), { hfRoot, overrides });
  await page.addInitScript(instrument);
  await page.goto("./");
  await booted(page);
  await expect(page.locator("#crash")).toBeHidden();
  return { errors, dialogs, hf };
}

/**
 * Wait until a page that started anew has booted, its kept design restored, or has crashed, and hand the tests the app's read-only handle.
 * @param {Page} page - the app page, which started anew
 */
export async function booted(page) {
  await waitDone(page, 1);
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
}

/**
 * Run one user action and wait until the app counts it as completed, no request is in flight, every build it queued is built and the map has drawn the result, for at most `ms`; input the app held meanwhile starts its action before the count, so that action is waited for too.
 * @param {Page} page - the app page
 * @param {() => Promise<unknown>} action - the user action
 * @param {number} ms - the longest wait
 */
export async function actWithin(page, action, ms) {
  const before = await doneCount(page);
  await action();
  await waitSettled(page, before, ms);
}

/**
 * Wait until the app has completed more than `count` actions, no request is in flight, no build is left in the planner's queue and the map has drawn the result, or the app crashed, for at most `ms`.
 * @param {Page} page - the app page
 * @param {number} count - the completed actions to exceed
 * @param {number} ms - the longest wait
 */
export async function waitSettled(page, count, ms) {
  await page.waitForFunction(
    (exceeded) => {
      const crash = document.querySelector("#crash");
      if (!(crash instanceof HTMLElement)) {
        throw new TypeError("the page has no crash screen");
      } else if (crash instanceof HTMLElement) {
        const { harnessApp } =
          /** @type {typeof globalThis & HarnessGlobals} */
          (globalThis);
        return (
          crash.hidden === false ||
          (Number(document.body.dataset["done"]) > exceeded &&
            !harnessApp.busy &&
            harnessApp.drawing === 0 &&
            harnessApp.building.length === 0)
        );
      } else {
        throw new Error("unreachable: the page has a crash screen or not");
      }
    },
    count,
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
 * How many confirmation dialogs the page has shown so far.
 * @param {Page} page - the app page
 * @returns {Promise<number>} the count
 */
export const dialogCount = async (page) =>
  page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessDialogs.length,
  );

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
 * Accept the shown proposal until none is open, one at a time as the panel offers them: there is no accept of all.
 * @param {Page} page - the app page
 */
export async function acceptEach(page) {
  while ((await appState(page)).proposals.length > 0) {
    await act(page, async () => page.getByRole("button", { name: "✅ Accept", exact: true }).click());
  }
}

/**
 * Leave the open lasso tool by ✖️ Close in its card and check that its card went and every proposal still open went with it, unasked.
 * Regression (owner): ✖️ Close in a lasso tool's card with proposals open left them open and did nothing.
 * @param {Page} page - the app page
 */
export async function closeLassoTool(page) {
  await act(page, async () => page.getByRole("button", { name: "✖️ Close" }).click());
  expect((await appState(page)).proposals).toEqual([]);
  await expect(page.locator("#panel-body .panel-head")).toHaveCount(0);
  expect(await dialogCount(page)).toBe(0);
}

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
export async function waitCameraRest(page) {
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
  await openMenu(page);
  await page.locator("#search").fill(text);
  await act(page, async () => page.locator("#search").press("Enter"));
  await waitCameraRest(page);
}

/**
 * The page's viewport size.
 * @param {Page} page - the app page
 * @returns {{ width: number, height: number }} the viewport size
 * @throws {Error} when the page has no fixed viewport
 */
export const viewport = (page) => {
  const size = page.viewportSize();
  if (size === null) {
    throw new Error("the page has no fixed viewport");
  } else if (size !== null) {
    return size;
  } else {
    throw new Error("unreachable: the page has a fixed viewport or not");
  }
};

/**
 * The screen box of ground points as the map projects them now.
 * @param {Page} page - the app page
 * @param {readonly PlannerCoord[]} points - the points
 * @returns {Promise<{left: number, top: number, right: number, bottom: number}>} their screen box, px
 */
export const screenBox = async (page, points) =>
  page.evaluate((lonLats) => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    const projected = lonLats.map(([lon, lat]) => map.project([lon, lat]));
    const xs = projected.map((point) => point.x);
    const ys = projected.map((point) => point.y);
    return { left: Math.min(...xs), top: Math.min(...ys), right: Math.max(...xs), bottom: Math.max(...ys) };
  }, points);

/**
 * Whether a screen box lies wholly on the screen.
 * @param {Page} page - the app page
 * @param {{left: number, top: number, right: number, bottom: number}} box - the box, px
 * @returns {boolean} true where it lies wholly on the screen
 */
export const isOnScreen = (page, box) => {
  const screen = viewport(page);
  return box.left >= 0 && box.top >= 0 && box.right <= screen.width && box.bottom <= screen.height;
};

/**
 * Close a lasso in screen space around the middle of the map, clear of the sidebar and the panel.
 * @param {Page} page - the app page
 */
export async function lasso(page) {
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
 * Move the camera without animation and wait until the map has drawn every tile of the new view.
 * @param {Page} page - the app page
 * @param {{ center: [number, number], zoom: number, pitch: number, bearing: number }} view - the camera
 */
export async function viewAndSettle(page, view) {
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
    } else if (typeof value === "number") {
      expect(value).toBeGreaterThanOrEqual(last);
      last = value;
    } else {
      throw new Error("unreachable: a progress value is a number or the end");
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
  const long = await page.evaluate((ms) => {
    const { harnessLongTasks: tasks, harnessDialogs: dialogs } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis);
    /**
     * The time of a task spent waiting for the answer to a confirmation dialog.
     * @param {LongTask} task - the task
     * @returns {number} the milliseconds of every dialog wait inside it
     */
    const waited = (task) =>
      dialogs
        .map((dialog) =>
          Math.max(
            0,
            Math.min(task.start + task.duration, dialog.start + dialog.duration) - Math.max(task.start, dialog.start),
          ),
        )
        .reduce((sum, wait) => sum + wait, 0);
    return tasks.filter((task) => task.duration - waited(task) > ms);
  }, LONG_TASK_MS);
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
  await openMenu(page);
  await act(page, async () => page.getByRole("button", { name: label, exact: true }).click());
}

/**
 * Open the menu where it is folded, as a user does before using its controls: entering 🏂 Ski Mode folds it.
 * @param {Page} page - the app page
 */
export async function openMenu(page) {
  const fold = page.locator("#fold");
  const isFolded = (await fold.getAttribute("aria-expanded")) === String(false);
  if (isFolded) {
    await fold.click();
  } else if (!isFolded) {
    // The menu is open already.
  } else {
    throw new Error("unreachable: the menu is folded or not");
  }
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
    .filter((candidate) => candidate[1] === name)
    .toSorted((first, second) => second[7] - first[7]);
  if (row === undefined) {
    throw new Error(`no resort ${name} in the local data build`);
  } else if (row !== undefined) {
    return row;
  } else {
    throw new Error("unreachable: the local build holds the resort or not");
  }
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
  // The match must be this resort's whole line: "See (AT)" is also part of "Zell am See (AT)", which lists first.
  const line = `${row[1]} (${row[2]}) · ${String(row[7])} km`;
  const match = page.locator("#matches").getByText(line, { exact: true });
  await act(page, async () => match.click());
  await waitCameraRest(page);
}

/**
 * The screen positions of points on the terrain, with the camera zoomed out about its centre until a click on every one lands on the map canvas. Framing a box frames it at sea level, while the map draws each point at its terrain height, which at close zoom pushes a high corner outside the frame, onto the attribution or a panel; each step zooms out by the farthest point's overshoot of the lasso frame, which lies inside the free map area.
 * @param {Page} page - the app page
 * @param {readonly [number, number][]} lonLats - the points
 * @returns {Promise<ScreenPoint[]>} their screen positions, every one on the map canvas
 * @throws {Error} when zooming out does not bring every point onto the map canvas
 */
async function framedCorners(page, lonLats) {
  const size = viewport(page);
  const frame = {
    left: LASSO_PADDING.left,
    right: size.width - LASSO_PADDING.right,
    top: LASSO_PADDING.top,
    bottom: size.height - LASSO_PADDING.bottom,
  };
  const centre = { x: (frame.left + frame.right) / 2, y: (frame.top + frame.bottom) / 2 };
  for (let step = 0; step < FRAME_STEPS; step += 1) {
    /** @type {ScreenPoint[]} */
    const points = [];
    for (const [lon, lat] of lonLats) {
      points.push(await project(page, lon, lat));
    }
    // How far beyond the frame the farthest point lies, as a ratio of its offset from the frame centre to the frame's half size.
    const ratio = Math.max(
      ...points.map((point) =>
        Math.max(
          Math.abs(point.x - centre.x) / ((frame.right - frame.left) / 2),
          Math.abs(point.y - centre.y) / ((frame.bottom - frame.top) / 2),
        ),
      ),
    );
    // Done once each point lands on the map canvas itself, clear of the sidebar, the panel and the attribution.
    const onMap = await page.evaluate((screen) => {
      const canvas =
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.view.map.getCanvas();
      return screen.every((point) => document.elementFromPoint(point.x, point.y) === canvas);
    }, points);
    if (onMap) {
      return points;
    } else if (ratio <= 1) {
      throw new Error(`a point inside the lasso frame lies off the map canvas: ${JSON.stringify(points)}`);
    } else if (ratio > 1) {
      await page.evaluate((zoomOut) => {
        const { map } =
          /** @type {typeof globalThis & HarnessGlobals} */
          (globalThis).harnessApp.view;
        map.jumpTo({ zoom: map.getZoom() - zoomOut });
      }, Math.log2(ratio));
      await waitCameraRest(page);
    } else {
      throw new Error("unreachable: the points lie beyond the frame or not");
    }
  }
  throw new Error(`${String(FRAME_STEPS)} zoom steps did not frame ${JSON.stringify(lonLats)}`);
}

// The pixels by which each corner of a framed lasso lies beyond its box, so the lasso holds the whole box.
const LASSO_OUT_PX = 3;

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
  /** @type {[number, number][]} */
  const lonLats = [
    [west, south],
    [east, south],
    [east, north],
    [west, north],
  ];
  const framed = await framedCorners(page, lonLats);
  // Regression: the app reads each click off the terrain drawn under it, a pixel's ground either way, so the lasso it got
  // lay up to 15 m inside the box, and a must-join pair's join along the box's edge fell outside; each corner now lies a
  // few pixels beyond the box, away from its centre, so the lasso holds the whole box.
  const centre = {
    x: framed.reduce((sum, point) => sum + point.x, 0) / framed.length,
    y: framed.reduce((sum, point) => sum + point.y, 0) / framed.length,
  };
  const corners = framed.map((point) => ({
    x: point.x + Math.sign(point.x - centre.x) * LASSO_OUT_PX,
    y: point.y + Math.sign(point.y - centre.y) * LASSO_OUT_PX,
  }));
  await enterMode(page, label);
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
    } else if (routes !== null) {
      out.push(routes);
    } else {
      throw new Error("unreachable: the route planner holds routes or not");
    }
  }
  return out;
}

/**
 * The resort summary's text.
 * @param {Page} page - the app page
 * @returns {Promise<string>} the summary as shown
 */
export const summaryText = async (page) => page.locator("[data-summary]").innerText();

/**
 * The cells of the given cell range a mosaic holds.
 * @param {readonly PlannerRect[]} rects - the disjoint rectangles of the mosaic
 * @param {PlannerRect} range - the cell range as a rectangle
 * @returns {number} the cells of the range the mosaic holds
 */
const heldCells = (rects, range) =>
  rects.reduce(
    (sum, rect) =>
      sum +
      Math.max(0, Math.min(rect.row0 + rect.rows, range.row0 + range.rows) - Math.max(rect.row0, range.row0)) *
        Math.max(0, Math.min(rect.col0 + rect.cols, range.col0 + range.cols) - Math.max(rect.col0, range.col0)),
    0,
  );

/**
 * The point of an edge line a click aims at: of a few evenly spread points along it, the one farthest from every other edge, so the click hits this edge and no edge beside it.
 * @param {import("../../../docs/js/eurodem.mjs").TerrainEdge} edge - the edge to click
 * @param {readonly import("../../../docs/js/eurodem.mjs").TerrainEdge[]} edges - every edge of the loaded terrain
 * @returns {[number, number]} the point, lon and lat
 */
const clickPoint = (edge, edges) => {
  const [[lon0, lat0], [lon1, lat1]] = edge.line;
  const others = edges.filter((other) => other !== edge);
  /**
   * The plane distance in degrees of latitude from a point to the nearest other edge line.
   * @param {[number, number]} point - the point
   * @returns {number} the distance, Infinity without another edge
   */
  const clearance = ([lon, lat]) =>
    Math.min(
      Infinity,
      ...others.map((other) => {
        const [[a0, b0], [a1, b1]] = other.line;
        const kx = Math.cos((lat * Math.PI) / HALF_TURN_DEG);
        const [dx, dy] = [(a1 - a0) * kx, b1 - b0];
        const t = Math.max(0, Math.min(1, ((lon - a0) * kx * dx + (lat - b0) * dy) / (dx * dx + dy * dy)));
        return Math.hypot((lon - a0) * kx - t * dx, lat - b0 - t * dy);
      }),
    );
  /** @type {[number, number][]} */
  const points = CLICK_FRACTIONS.map((f) => [lon0 + f * (lon1 - lon0), lat0 + f * (lat1 - lat0)]);
  return points.reduce(
    (best, point) => {
      const isClearer = clearance(point) > clearance(best);
      if (isClearer) {
        return point;
      } else if (!isClearer) {
        return best;
      } else {
        throw new Error("unreachable: a point is clearer or not");
      }
    },
    itemAt(points, 0),
  );
};

/**
 * Grow the loaded terrain once by a click on the edge that adds the most cells of the range.
 * @param {Page} page - the app page
 * @param {readonly PlannerRect[]} loaded - the loaded terrain's rectangles
 * @param {PlannerRect} range - the box's cell range as a rectangle
 * @param {number} held - the cells of the range the loaded terrain holds
 * @param {[number, number, number, number]} box - west, south, east and north of the box
 * @throws {Error} when no edge grows the terrain over the box, or the click does not grow it as predicted
 */
async function growTowards(page, loaded, range, held, box) {
  const edges = terrainEdges(loaded);
  const ranked = edges
    .map((edge) => {
      const grown = grownMosaic(loaded, edge.rect, edge.side);
      return { edge, grown, gain: heldCells(grown, range) - held };
    })
    .toSorted((first, second) => second.gain - first.gain);
  const best = ranked[0];
  if (best === undefined || best.gain === 0) {
    throw new Error(`no edge of the loaded terrain grows it over ${JSON.stringify(box)}`);
  } else if (best !== undefined && best.gain !== 0) {
    const centre = clickPoint(best.edge, edges);
    // Top down over the click point, once the map has drawn the edge there, so the click hits it.
    await page.evaluate(async (point) => {
      const { map } =
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.view;
      await new Promise((resolve) => {
        map.once("idle", resolve);
        map.jumpTo({
          center: point,
          zoom: 12,
          pitch: 0,
          bearing: 0,
          padding: { top: 0, bottom: 0, left: 0, right: 0 },
        });
        map.triggerRepaint();
      });
    }, centre);
    await waitCameraRest(page);
    const point = await project(page, centre[0], centre[1]);
    await page.mouse.move(point.x, point.y, { steps: 2 });
    await act(page, async () => clickAt(page, point));
    const { dem_window: grownTerrain } = await appState(page);
    if (grownTerrain === null) {
      throw new Error("a click on an edge dropped the terrain");
    } else if (grownTerrain !== null) {
      const { rects } = grownTerrain;
      const same =
        rects.length === best.grown.length && best.grown.every((rect) => rects.some((other) => sameRect(rect, other)));
      if (!same) {
        throw new Error(
          `a click on the ${best.edge.side} edge did not grow the terrain as predicted: ${JSON.stringify(rects)} instead of ${JSON.stringify(best.grown)}`,
        );
      } else if (same) {
        // The click grew the terrain as predicted: the next round sees whether it covers the box.
      } else {
        throw new Error("unreachable: the terrain grew as predicted or not");
      }
    } else {
      throw new Error("unreachable: the click kept the terrain or dropped it");
    }
  } else {
    throw new Error("unreachable: an edge grows the terrain or none does");
  }
}

/**
 * Load terrain over a box the way a user does, by clicking with the real mouse edges of the loaded terrain until the mosaic holds every cell the box samples. Each click is chosen from the mosaic alone: the edge whose next range adds the most cells of the box, so every click adds some and the loop ends; a click that leaves the mosaic other than the mosaic predicts fails at once.
 * @param {Page} page - the app page
 * @param {[number, number, number, number]} box - west, south, east and north of the box
 * @throws {Error} when no terrain is loaded, no edge grows the terrain over the box, or a click does not grow the terrain as predicted
 */
export async function loadTerrainOver(page, box) {
  const [west, south, east, north] = box;
  const range = rectOfRange(cellRange({ west, south, east, north }));
  for (;;) {
    const { dem_window: terrain } = await appState(page);
    if (terrain === null) {
      throw new Error("no terrain is loaded to grow");
    } else if (terrain !== null) {
      const held = heldCells(terrain.rects, range);
      if (held === range.rows * range.cols) {
        return;
      } else if (held !== range.rows * range.cols) {
        await growTowards(page, terrain.rects, range, held, box);
      } else {
        throw new Error("unreachable: the terrain covers the box or not");
      }
    } else {
      throw new Error("unreachable: terrain is loaded or not");
    }
  }
}
