// The ski simulator: everything it draws shows only in 🏂 Ski mode, the keys turn, push and brake the skier, the mouse looks and zooms, a lift boards only by choice, and leaving shows the map where the skier was last.
import { FIXTURE_HF, HAS_DEM, LOCAL_HF } from "./routes.mjs";
import {
  GRUENTEN,
  PLACEHOLDER,
  ZUGSPITZE,
  act,
  appState,
  clickAt,
  doneCount,
  enterMode,
  expectHealthy,
  holdablePlanner,
  lasso,
  loadRow,
  localRow,
  openApp,
  project,
  sceneCount,
  searchAndLoad,
  viewAndSettle,
  waitCameraRest,
  waitNamed,
  waitScenes,
} from "./helpers.mjs";
import { expect, test } from "@playwright/test";
import { itemAt, present } from "../../../docs/js/strict.mjs";
import { LIFT_NAME } from "../../../docs/js/planner.mjs";
import { boardAt, carrierAt, carrierPlaces, countdownOf, pointAt, turn } from "../../../docs/js/ski.mjs";
import { distanceBetween, metresBetween } from "../../../docs/js/state.mjs";
import { HALL_M, TRAM_WAIT_BEHIND_M, hallRoofAt } from "../../../docs/js/meshes.mjs";
import { SPEEDS, countdownLine } from "../../../docs/js/skier.mjs";
import { SKI_STAGES, STAGE_LABEL } from "../../../docs/js/loading.mjs";

/**
 * @typedef {import("@playwright/test").Page} Page
 */

// Long enough for the camera to fly to the skier and every simulator layer to join.
const SKIING_MS = 4000;
// After leaving, the map's centre lies this near the skier's last place, m.
const LEFT_NEAR_M = 1;
// A key is held this long, ms.
const HOLD_MS = 1000;
// One press of forward pushes a slower skier straight to a surface lift's line speed, the planner's push speed, m/s, read this near it, and the view is read this soon after a press, ms.
const PUSH_M_S = 3;
const PUSH_NEAR_M_S = 0.5;
const PUSH_READ_MS = 100;
// A frame of the simulator never takes longer, ms, and the frames are timed over this long, ms.
const FRAME_MS = 200;
const TIMED_MS = 5000;
// A 2 km chairlift on the Zugspitzplatt, top station first, and a capacity typed far above the greatest a chairlift may have, persons per hour.
const PLATT_TOP = /** @type {const} */ ([10.986307, 47.434108]);
const PLATT_BOTTOM = /** @type {const} */ ([10.991, 47.45209]);
const HUGE_CAPACITY = 100_000;
// Belt points are compared this near the guest and this far from every other slope's line, m, a quarter of the width either side of the line; metres per degree; the mesh is polled this often, ms; where the natural terrain differs by more than this across, the graded belt differs by less than this share of it.
const BELT_NEAR_M = 400;
const BELT_ALONE_M = 80;
const BELT_M_PER_DEG = 111_320;
const BELT_POLL_MS = 200;
const BELT_RAW_M = 2;
const BELT_LEVEL_SHARE = 0.2;

/**
 * The ids of the deck layers the overlay draws now and of the effects it draws them with: the simulator's sun while it runs, none otherwise.
 * @param {Page} page - the app page
 * @returns {Promise<{layers: string[], effects: string[]}>} the ids
 */
const overlayIds = async (page) =>
  page.evaluate(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    // The deck overlay is one of the map's controls and keeps the layers and effects it last drew in its props.
    const { _controls: controls } =
      /** @type {{_controls: {_props?: {layers: {id: string}[], effects?: {id: string}[]}}[]}} */
      (/** @type {unknown} */ (map));
    const drawn = controls.map((control) => control._props).filter((props) => props !== undefined);
    return {
      layers: drawn.flatMap((props) => props.layers.map((layer) => layer.id)),
      effects: drawn
        .flatMap((props) => [props.effects].filter((effects) => effects !== undefined).flat())
        .map((effect) => effect.id),
    };
  });

/**
 * The ids of the simulator's deck layers the overlay draws now.
 * @param {Page} page - the app page
 * @returns {Promise<string[]>} the ids starting with "ski-"
 */
const skiLayerIds = async (page) => (await overlayIds(page)).layers.filter((id) => id.startsWith("ski-"));

/**
 * The camera view now: centre, zoom, bearing and pitch.
 * @param {Page} page - the app page
 * @returns {Promise<number[]>} the view
 */
const cameraView = async (page) =>
  page.evaluate(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    const center = map.getCenter();
    return [center.lng, center.lat, map.getZoom(), map.getBearing(), map.getPitch()];
  });

/**
 * How high the camera stands above the terrain under it.
 * @param {Page} page - the app page
 * @returns {Promise<number>} m
 */
const cameraClearance = async (page) =>
  page.evaluate(() => {
    const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
    const eye = harnessApp.skier.riding().eye;
    if (eye === null) {
      throw new Error("the camera has a point");
    } else if (Array.isArray(eye)) {
      const [lng, lat, z] = eye;
      const ground = harnessApp.view.map.queryTerrainElevation({ lng, lat });
      if (ground === null) {
        throw new Error("the terrain under the camera is loaded");
      } else if (typeof ground === "number") {
        return z - ground;
      } else {
        throw new Error("unreachable: the terrain under the camera is loaded or not");
      }
    } else {
      throw new Error("unreachable: the camera has a point or not");
    }
  });

/**
 * Wait in the page for a while, so what it does has happened.
 * @param {Page} page - the app page
 * @param {number} ms - how long
 */
const pause = async (page, ms) => {
  await page.evaluate(async (wait) => {
    await new Promise((resolve) => {
      setTimeout(resolve, wait);
    });
  }, ms);
};

/**
 * Drag the mouse on the map from one point to another.
 * @param {Page} page - the app page
 * @param {{x: number, y: number}} from - where the drag starts, px
 * @param {{x: number, y: number}} to - where it ends, px
 */
const dragMouse = async (page, from, to) => {
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 20 });
  await page.mouse.up();
  await pause(page, HOLD_MS);
};

/**
 * The first lift of the state and its bottom station.
 * @param {Page} page - the app page
 * @returns {Promise<{name: string, lon: number, lat: number}>} its name and its bottom's position
 */
const liftBottom = async (page) => {
  const state = await appState(page);
  const lift = itemAt(state.lifts, 0);
  const bottom = state.nodes.find((node) => node.id === lift.bottom);
  if (bottom === undefined) {
    throw new Error("a lift has its bottom node");
  } else if (typeof bottom === "object") {
    return { name: lift.name, lon: bottom.lon, lat: bottom.lat };
  } else {
    throw new Error("unreachable: a lift has its bottom node or not");
  }
};

/**
 * The skier now: where it is, its heading and its speed.
 * @param {Page} page - the app page
 * @returns {Promise<{at: [number, number, number], heading: number, velocity: number}>} the skier
 */
const skierNow = async (page) =>
  page.evaluate(() =>
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessApp.skier.skier(),
  );

/**
 * Start the skier at the first lift's bottom station and wait until its scene has loaded behind the loading screen.
 * @param {Page} page - the app page
 * @returns {Promise<{name: string, lon: number, lat: number}>} the lift's name and its bottom's position
 */
const startAtLiftBottom = async (page) => {
  await enterMode(page, "🏂 Ski");
  const bottom = await liftBottom(page);
  const scenes = await sceneCount(page);
  await act(page, async () => clickAt(page, await project(page, bottom.lon, bottom.lat)));
  await waitScenes(page, scenes + 1);
  await waitCameraRest(page);
  return bottom;
};

/**
 * Hold a key down for a while.
 * @param {Page} page - the app page
 * @param {string} key - the key
 */
const holdKey = async (page, key) => {
  await page.keyboard.down(key);
  await pause(page, HOLD_MS);
  await page.keyboard.up(key);
};

// The speed slider's stops as its label shows them; Chromium's range thumb is about this wide, px.
const SPEED_LABELS = SPEEDS.map((speed) => `×${String(speed)}`);
const THUMB_PX = 16;

/**
 * Set the speed slider to a speed by a mouse click on its stop, and wait until its label shows it.
 * @param {Page} page - the app page
 * @param {string} label - the speed's label
 */
const speedTo = async (page, label) => {
  const stop = SPEED_LABELS.indexOf(label);
  expect(stop).toBeGreaterThanOrEqual(0);
  const box = present(await page.locator(".ski-speed input").boundingBox(), "the speed slider");
  // The thumb's middle runs from half a thumb in at the first stop to half a thumb in from the end at the last.
  const x = box.x + THUMB_PX / 2 + (stop / (SPEED_LABELS.length - 1)) * (box.width - THUMB_PX);
  await page.mouse.click(x, box.y + box.height / 2);
  await expect(page.locator(".ski-speed-value")).toHaveText(label);
};

/**
 * The ids of the map's own style layers and sources the simulator added, which it removes again on leaving.
 * @param {Page} page - the app page
 * @returns {Promise<string[]>} the layer and source ids starting with "ski-"
 */
const sceneStyleIds = async (page) =>
  page.evaluate(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    const style = map.getStyle();
    return [...style.layers.map((layer) => layer.id), ...Object.keys(style.sources)].filter((id) =>
      id.startsWith("ski-"),
    );
  });

/**
 * The sky the map draws: none outside the simulator, whose soft sky and haze leaving takes away again.
 * @param {Page} page - the app page
 * @returns {Promise<unknown>} the sky, undefined for none
 */
const mapSky = async (page) =>
  page.evaluate(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    return map.getSky();
  });

/**
 * Ski from a lift's bottom until the guest rides it, then leave the mode by an action, and check that nothing of the simulator is left: no card riding or skiing, no deck layer, no style layer or source, no controls.
 * @param {Page} page - the app page
 * @param {() => Promise<void>} leave - the action that leaves the mode
 */
const rideAndLeave = async (page, leave) => {
  const bottom = await startAtLiftBottom(page);
  await page.locator("#ski-boards button", { hasText: bottom.name }).first().click();
  await expect(page.locator("#panel-body")).toContainText("Riding");
  // The start lays the scene's style layers before its action counts as done.
  expect(await sceneStyleIds(page)).toContain("ski-piste");
  await act(page, leave);
  await waitCameraRest(page);
  // Leaving clears the card at once: it never keeps showing the ride the guest left.
  await expect(page.locator("#panel-body")).not.toContainText("Ski as a guest");
  await expect(page.locator("#panel-body")).not.toContainText("Riding");
  expect(await skiLayerIds(page)).toEqual([]);
  expect((await overlayIds(page)).effects).toEqual([]);
  expect(await sceneStyleIds(page)).toEqual([]);
  // Regression: leaving set an empty sky, which MapLibre ignores, so the simulator's haze stayed over the design.
  expect(await mapSky(page)).toBeUndefined();
  await expect(page.locator("#ski-controls")).toBeHidden();
};

test("the ski simulator draws only in its mode, and leaving it shows the map where the skier was last", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  expect(await skiLayerIds(page)).toEqual([]);
  expect((await overlayIds(page)).effects).toEqual([]);
  await startAtLiftBottom(page);
  // The simulator's layers join one per frame after the start.
  await expect
    .poll(async () => skiLayerIds(page), { timeout: SKIING_MS })
    .toEqual(expect.arrayContaining(["ski-poles", "ski-plates", "ski-skier", "ski-skis", "ski-cast-skier"]));
  // One sun lights the scene while it runs, and leaving gives the design view back deck's own light.
  expect((await overlayIds(page)).effects).toEqual(["lighting-effect"]);
  await expect(page.locator("#ski-controls")).toBeVisible();
  await holdKey(page, "KeyW");
  const last = await skierNow(page);
  await enterMode(page, "🏂 Ski");
  await waitCameraRest(page);
  expect(await skiLayerIds(page)).toEqual([]);
  expect((await overlayIds(page)).effects).toEqual([]);
  await expect(page.locator("#ski-controls")).toBeHidden();
  const view = await cameraView(page);
  expect(distanceBetween(view, last.at)).toBeLessThan(LEFT_NEAR_M);
  await expectHealthy(page, errors);
});

/**
 * Every place of the guest, one per frame, while the loading screen shows, until it is gone.
 * @param {Page} page - the app page
 * @returns {Promise<number[][]>} the guest's places, lon, lat and height
 */
const placesWhileLoading = async (page) =>
  page.evaluate(async () => {
    const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
    const card = document.querySelector("#loading");
    if (!(card instanceof HTMLElement)) {
      throw new TypeError("the page has a loading card");
    } else if (card instanceof HTMLElement) {
      /** @type {number[][]} */
      const places = [];
      await new Promise((resolve) => {
        const poll = () => {
          const isGone = card.hidden === true;
          if (isGone) {
            resolve(places);
          } else if (!isGone) {
            places.push([...harnessApp.skier.skier().at]);
            requestAnimationFrame(poll);
          } else {
            throw new Error("unreachable: the loading card shows or not");
          }
        };
        poll();
      });
      return places;
    } else {
      throw new Error("unreachable: the page has a loading card or not");
    }
  });

test("a loading screen covers the start of the scene, the guest stands still behind it with forward held, and moves once it is gone", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🏂 Ski");
  const bottom = await liftBottom(page);
  const scenes = await sceneCount(page);
  await act(page, async () => clickAt(page, await project(page, bottom.lon, bottom.lat)));
  await expect(page.locator("#loading")).toBeVisible();
  await page.keyboard.down("KeyW");
  const places = await placesWhileLoading(page);
  await page.keyboard.up("KeyW");
  expect(places.length).toBeGreaterThan(0);
  for (const place of places) {
    expect(place).toEqual(itemAt(places, 0));
  }
  await waitScenes(page, scenes + 1);
  await expect(page.locator("#loading")).toBeHidden();
  await waitCameraRest(page);
  const before = await skierNow(page);
  await holdKey(page, "KeyW");
  const after = await skierNow(page);
  expect(distanceBetween(before.at, after.at)).toBeGreaterThan(0);
  await expectHealthy(page, errors);
});

/**
 * The loading card as every frame shows it from now on, while it shows an operation after the one it showed last, until it hides again: its bar's value and each step's label and state, done, active or still to come (empty).
 * @param {Page} page - the app page
 * @returns {Promise<{value: number, labels: string[], states: string[]}[]>} one entry per frame the card showed
 */
const cardFrames = async (page) =>
  page.evaluate(async () => {
    const card = document.querySelector("#loading");
    const bar = document.querySelector("#loading progress");
    if (!(card instanceof HTMLElement) || !(bar instanceof HTMLProgressElement)) {
      throw new TypeError("the page has a loading card with its bar");
    } else if (card instanceof HTMLElement && bar instanceof HTMLProgressElement) {
      const before = card.dataset["operation"];
      /** @type {{value: number, labels: string[], states: string[]}[]} */
      const frames = [];
      await new Promise((resolve) => {
        const poll = () => {
          const isOther = card.dataset["operation"] !== before;
          const isHidden = card.hidden === true;
          const steps = [...card.querySelectorAll(":scope [data-steps] li")];
          if (isOther && isHidden) {
            resolve(frames);
          } else if (isOther && !isHidden) {
            frames.push({
              value: bar.value,
              labels: steps.map((step) => step.textContent),
              states: steps.map((step) => step.className),
            });
            requestAnimationFrame(poll);
          } else if (!isOther) {
            requestAnimationFrame(poll);
          } else {
            throw new Error("unreachable: the card shows another operation or not, shown or hidden");
          }
        };
        poll();
      });
      return frames;
    } else {
      throw new Error("unreachable: the page has a loading card with its bar or not");
    }
  });

/**
 * A step's state on the card while another step is active: done before it, active itself, and still to come after it.
 * @param {number} step - the step's position
 * @param {number} active - the active step's position
 * @returns {string} its state
 */
const stepState = (step, active) => {
  if (step < active) {
    return "done";
  } else if (step === active) {
    return "active";
  } else if (step > active) {
    return "";
  } else {
    throw new Error("unreachable: a step comes before, at or after the active one");
  }
};

// A bar value whose steps' count times it lies this near a whole number stands on a boundary between two steps.
const STEP_BOUNDARY_TOL = 1e-9;

test("the loading screen's steps tick one by one in the order the scene loads, each but the last seen before the card closes, and the bar moves within them", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🏂 Ski");
  const bottom = await liftBottom(page);
  const scenes = await sceneCount(page);
  // The card is recorded from before the click, so the download of the landscape, its first step, is seen too.
  const recording = cardFrames(page);
  await act(page, async () => clickAt(page, await project(page, bottom.lon, bottom.lat)));
  const frames = await recording;
  await waitScenes(page, scenes + 1);
  const labels = SKI_STAGES.map((stage) => STAGE_LABEL[stage]);
  const actives = frames.map(({ states }) => states.indexOf("active"));
  expect(frames.length).toBeGreaterThan(0);
  for (const [position, frame] of frames.entries()) {
    expect(frame.labels).toEqual(labels);
    expect(frame.states).toEqual(labels.map((_, step) => stepState(step, itemAt(actives, position))));
  }
  // Regression: the scene's parts ticked only in a fixed order that was not the order they finish in, so the slowest, the graded terrain, held the card on an early step and the steps after it ticked all at once as the card closed.
  expect(actives).toEqual(actives.toSorted((first, second) => first - second));
  for (const step of labels.slice(0, -1).keys()) {
    expect(frames.some(({ states }) => itemAt(states, step) !== "")).toBe(true);
  }
  // The bar moves within the steps by their real progress, not only from one step to the next.
  expect(
    frames.some(({ value }) => Math.abs(value * labels.length - Math.round(value * labels.length)) > STEP_BOUNDARY_TOL),
  ).toBe(true);
  await expectHealthy(page, errors);
});

test("left and right only turn the skier, forward pushes it on, backward brakes it to a stop, and it never turns on its own", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await startAtLiftBottom(page);
  // Braked to a stand on the slope, a turn moves the skier nowhere.
  await page.keyboard.down("KeyS");
  await pause(page, HOLD_MS);
  const start = await skierNow(page);
  expect(start.velocity).toBe(0);
  await holdKey(page, "KeyD");
  const right = await skierNow(page);
  expect(right.heading).toBeGreaterThan(start.heading);
  await holdKey(page, "ArrowLeft");
  const left = await skierNow(page);
  expect(left.heading).toBeLessThan(right.heading);
  expect(left.at).toEqual(start.at);
  await page.keyboard.up("KeyS");
  // One press from rest pushes the skier straight to a surface lift's line speed.
  await page.keyboard.press("KeyW");
  await pause(page, PUSH_READ_MS);
  const pushed = await skierNow(page);
  expect(Math.abs(pushed.velocity - PUSH_M_S)).toBeLessThan(PUSH_NEAR_M_S);
  expect(pushed.heading).toBe(left.heading);
  await holdKey(page, "ArrowDown");
  // Regression: read after its release, the stop raced gravity on the slope, which sets the skier off again at once.
  await page.keyboard.down("KeyS");
  await pause(page, HOLD_MS);
  expect((await skierNow(page)).velocity).toBe(0);
  await page.keyboard.up("KeyS");
  await pause(page, HOLD_MS);
  expect((await skierNow(page)).heading).toBe(left.heading);
  await expectHealthy(page, errors);
});

test("a mouse drag swings the view round the skier sideways and up and down without turning it, and the wheel zooms the view", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await startAtLiftBottom(page);
  const before = await skierNow(page);
  const view = await cameraView(page);
  const clearance = await cameraClearance(page);
  const box = present(await page.locator("#map canvas").first().boundingBox(), "the map's canvas");
  const middle = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
  const below = { x: middle.x, y: middle.y + box.height / 4 };
  const above = { x: middle.x, y: middle.y - box.height / 4 };
  await dragMouse(page, middle, { x: middle.x + box.width / 4, y: middle.y });
  const turned = await cameraView(page);
  expect(Math.abs(itemAt(turned, 3) - itemAt(view, 3))).toBeGreaterThan(45);
  // Dragging down raises the camera to look down onto the skier, dragging up lowers it to look up from the snow.
  await dragMouse(page, middle, below);
  expect(itemAt(await cameraView(page), 4)).toBeLessThan(itemAt(turned, 4));
  expect(await cameraClearance(page)).toBeGreaterThan(clearance);
  await dragMouse(page, below, above);
  expect(itemAt(await cameraView(page), 4)).toBeGreaterThan(itemAt(turned, 4));
  expect(await cameraClearance(page)).toBeGreaterThan(0);
  expect(await cameraClearance(page)).toBeLessThan(clearance);
  expect((await skierNow(page)).heading).toBe(before.heading);
  await page.mouse.wheel(0, 600);
  await pause(page, HOLD_MS);
  expect(itemAt(await cameraView(page), 2)).toBeLessThan(itemAt(view, 2));
  await expectHealthy(page, errors);
});

test("a lift boards only by choice: by its button or by its number key", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const bottom = await startAtLiftBottom(page);
  const panel = page.locator("#panel-body");
  await pause(page, HOLD_MS);
  await expect(panel).not.toContainText("Riding");
  const buttons = page.locator("#ski-boards button");
  await expect(buttons.first()).toContainText("1");
  const index = (await buttons.allTextContents()).findIndex((text) => text.includes(bottom.name));
  expect(index).toBeGreaterThanOrEqual(0);
  await page.keyboard.press(`Digit${String(index + 1)}`);
  await expect(panel).toContainText(`Riding ${bottom.name} up`);
  await expect(buttons).toHaveCount(0);
  await enterMode(page, "🏂 Ski");
  await waitCameraRest(page);
  await startAtLiftBottom(page);
  await buttons.nth(index).click();
  await expect(panel).toContainText(`Riding ${bottom.name} up`);
  await expectHealthy(page, errors);
});

test("leaving the ski simulator while riding clears its card and every layer it drew, by Close and by its button", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await rideAndLeave(page, async () => page.getByRole("button", { name: "✖️ Close" }).click());
  await rideAndLeave(page, async () => page.getByRole("button", { name: "🏂 Ski", exact: true }).click());
  await expectHealthy(page, errors);
});

test("a search while skiing leaves the ski simulator first and loads the resort it finds", async ({ page }) => {
  // Regression: a search while skiing loaded new terrain under the running scene and crashed with "Source dem already exists".
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const before = (await appState(page)).resort_ids;
  await startAtLiftBottom(page);
  await expect(page.locator("#panel-body")).toContainText("Ski as a guest");
  await searchAndLoad(page, ZUGSPITZE);
  await expect(page.locator("#panel-body")).not.toContainText("Ski as a guest");
  await expect(page.locator("#ski-controls")).toBeHidden();
  expect(await skiLayerIds(page)).toEqual([]);
  expect(await sceneStyleIds(page)).toEqual([]);
  const after = (await appState(page)).resort_ids;
  expect(after).toEqual(expect.arrayContaining(before));
  expect(after).toHaveLength(before.length + 1);
  await expectHealthy(page, errors);
});

/**
 * An element an array search found.
 * @template T
 * @param {T | undefined} value - the element, undefined where none was found
 * @param {string} what - what it is, for the error message
 * @returns {T} the element
 */
const found = (value, what) => {
  if (value === undefined) {
    throw new Error(`${what} is missing`);
  } else if (value !== undefined) {
    return value;
  } else {
    throw new Error("unreachable: an element was found or not");
  }
};

/**
 * The lift of the state with an id.
 * @param {PlannerState} state - the state
 * @param {string} id - the lift id
 * @returns {PlannerLift} the lift
 */
const liftOf = (state, id) =>
  found(
    state.lifts.find((lift) => lift.id === id),
    `the lift ${id}`,
  );

// A start at a node views the node from this zoom first.
const START_ZOOM = 15;

/**
 * Start the skier at a node, with the node in view, and wait until its scene has loaded behind the loading screen.
 * @param {Page} page - the app page
 * @param {PlannerNode} node - the node
 */
const startAtNode = async (page, node) => {
  await viewAndSettle(page, { center: [node.lon, node.lat], zoom: START_ZOOM, pitch: 0, bearing: 0 });
  await enterMode(page, "🏂 Ski");
  const scenes = await sceneCount(page);
  await act(page, async () => clickAt(page, await project(page, node.lon, node.lat)));
  await waitScenes(page, scenes + 1);
  await waitCameraRest(page);
};

/**
 * @typedef {ReturnType<HarnessApp["skier"]["riding"]>} RideNow
 * @typedef {import("../../../docs/js/ski.mjs").Ride} Ride
 */

/**
 * The guest's ride now, as the simulator reads it.
 * @param {Page} page - the app page
 * @returns {Promise<RideNow>} the clock, the ride and the guest
 */
const rideNow = async (page) =>
  page.evaluate(() =>
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessApp.skier.riding(),
  );

/**
 * The boarding buttons near the guest that offer a lift in one direction.
 * @param {Page} page - the app page
 * @param {string} name - the lift's name
 * @param {string} arrow - its direction, ↑ or ↓
 * @returns {import("@playwright/test").Locator} the buttons
 */
const boardButtons = (page, name, arrow) =>
  page.locator("#ski-boards button", { hasText: name }).filter({ hasText: arrow });

/**
 * How many boarding buttons near the guest offer a lift in one direction once the scene has settled: highlighted, as what the design allows, and plain, as the ride down of a lift it rides up only.
 * @param {Page} page - the app page
 * @param {string} name - the lift's name
 * @param {string} arrow - its direction, ↑ or ↓
 * @returns {Promise<{highlighted: number, plain: number}>} the buttons
 */
const offered = async (page, name, arrow) => {
  await pause(page, HOLD_MS);
  const isHighlighted = await boardButtons(page, name, arrow).evaluateAll((buttons) =>
    buttons.map((button) => button.classList.contains("primary")),
  );
  return { highlighted: isHighlighted.filter(Boolean).length, plain: isHighlighted.filter((is) => !is).length };
};

/**
 * Set a lift to ride down or not with its rides-down switch in ✏️ Edit, the map outside every mode.
 * @param {Page} page - the app page
 * @param {PlannerLift} lift - the lift
 * @param {boolean} down - whether it rides down
 */
const setRidesDown = async (page, lift, down) => {
  const [lon, lat] = itemAt(lift.cable, Math.max(1, Math.round(lift.cable.length * 0.1)));
  await act(page, async () => clickAt(page, await project(page, lon, lat)));
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await page.locator(".edit-rides-down").setChecked(down);
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  expect(liftOf(await appState(page), lift.id).rides_down).toBe(down);
  await act(page, async () => page.getByRole("button", { name: "✖️ Close" }).click());
};

test("a lift boards going down at its top, highlighted exactly while ✏️ Edit sets it to ride down and plain otherwise, a guest rides it down either way, and it always boards going up at its bottom", async ({
  page,
}) => {
  // Regression (owner): a chairlift set to ride down offered no boarding down at its top in 🏂 Ski; owner: a guest may ride any lift down, what the design allows listed first and highlighted.
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const run = itemAt(
    [...(await appState(page)).slopes].toSorted((a, b) => b.stats.length - a.stats.length),
    0,
  );
  const [topLon, topLat] = itemAt(run.coords, 0);
  const [endLon, endLat] = itemAt(run.coords, -1);
  const before = new Set((await appState(page)).lifts.map((lift) => lift.id));
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.chairlift }).click());
  await act(page, async () => clickAt(page, await project(page, topLon, topLat)));
  await act(page, async () => clickAt(page, await project(page, endLon, endLat)));
  await expect(page.locator(".refusal")).toHaveCount(0);
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.chairlift }).click());
  const state = await appState(page);
  const chair = found(
    state.lifts.find((lift) => !before.has(lift.id)),
    "the placed chairlift",
  );
  const nodes = new Map(state.nodes.map((node) => [node.id, node]));
  const top = found(nodes.get(chair.top), "its top");
  const bottom = found(nodes.get(chair.bottom), "its bottom");
  // Placed, it rides up only until ✏️ Edit sets it to ride down.
  expect(chair.rides_down).toBe(false);
  for (const down of [true, false]) {
    await setRidesDown(page, chair, down);
    await startAtNode(page, top);
    expect(await offered(page, chair.name, "↓")).toEqual({ highlighted: Number(down), plain: Number(!down) });
    await enterMode(page, "🏂 Ski");
    await waitCameraRest(page);
    await startAtNode(page, bottom);
    expect((await offered(page, chair.name, "↑")).highlighted).toBeGreaterThan(0);
    await enterMode(page, "🏂 Ski");
    await waitCameraRest(page);
  }
  // Riding up only, it carries a guest down all the same: the guest waits for its chair, counts down, rides and steps off at the bottom.
  await startAtNode(page, top);
  await boardButtons(page, chair.name, "↓").click();
  await expect(page.locator("#panel-body")).toContainText(`Riding ${chair.name} down`);
  await expect(page.locator("#panel-body")).toContainText("⏳");
  for (const stop of ["×2", "×5", "×10"]) {
    await page.keyboard.press("Equal");
    await expect(page.locator(".ski-speed-value")).toHaveText(stop);
  }
  // The wait keys on the simulator's ride, never on the panel's text.
  await expect.poll(async () => (await rideNow(page)).ride).toBeNull();
  const { at } = await skierNow(page);
  expect(distanceBetween(at, [bottom.lon, bottom.lat, bottom.z])).toBeLessThan(
    distanceBetween(at, [top.lon, top.lat, top.z]),
  );
  await expectHealthy(page, errors);
});

// The Ischgl aerial tram the shuttle boarding is tested on, from the local data build; the simulator runs at its fastest while the guest waits and rides, the ride is read this often, ms, and a guest in its cabin or waiting behind it stands this near the cabin's floor or its waiting place in plan, m.
const ISCHGL = "Ischgl/Samnaun – Silvretta Arena";
const TRAM = "Piz Val Grondabahn";
const FASTEST = "×10";
const RIDE_POLL_MS = 100;
const IN_CABIN_M = 0.5;

/**
 * Board the tram by the number key of its button, up or down, and read the ride every poll until the guest steps off.
 * @param {Page} page - the app page
 * @param {{arrow: string, shot: string}} how - the button's arrow, and the path prefix of the screenshots taken while waiting, docked and riding
 * @returns {Promise<{ride: Ride, boarded: number, samples: RideNow[], off: RideNow}>} the ride, the clock it boarded at, every reading on it, and the first off it
 */
const rideTram = async (page, { arrow, shot }) => {
  await expect(page.locator("#ski-boards button", { hasText: TRAM }).first()).toBeVisible();
  const texts = await page.locator("#ski-boards button").allTextContents();
  const index = texts.findIndex((text) => text.includes(TRAM) && text.includes(arrow));
  expect(index).toBeGreaterThanOrEqual(0);
  await page.keyboard.press(`Digit${String(index + 1)}`);
  const first = await rideNow(page);
  const ride = present(first.ride, "the ride");
  const dwell = present(ride.lift.dwell, "the tram's dwell");
  /** @type {RideNow[]} */
  const samples = [first];
  const shots = new Set();
  const take = async (/** @type {string} */ name) => {
    const isNew = !shots.has(name);
    if (isNew) {
      shots.add(name);
      await page.screenshot({ path: `${shot}-${name}.png` });
    } else if (!isNew) {
      // Taken already.
    } else {
      throw new Error("unreachable: a screenshot is new or not");
    }
  };
  await take("waiting");
  await expect
    .poll(
      async () => {
        const now = await rideNow(page);
        samples.push(now);
        const docked = now.clock >= ride.departs - dwell && now.clock < ride.departs;
        const isRiding = now.clock > ride.departs + 2 * dwell && now.ride !== null;
        if (docked) {
          await take("docked");
        } else if (isRiding) {
          await take("riding");
        } else if (!docked && !isRiding) {
          // Nothing new to show.
        } else {
          throw new Error("unreachable: the cabin is docked, riding or neither");
        }
        return now.ride === null;
      },
      { intervals: [RIDE_POLL_MS], timeout: 600_000 },
    )
    .toBe(true);
  return {
    ride,
    boarded: first.clock,
    samples: samples.filter((now) => now.ride !== null),
    off: itemAt(samples, -1),
  };
};

/**
 * Check a tram ride: the guest rode the next cabin to dock at its station, on whichever track it docked, waiting on the hall's snow behind that cabin's berth until it came and riding in it to the other station; no cabin left its station before it.
 * @param {{ride: Ride, boarded: number, samples: RideNow[], off: RideNow}} trip - the ride as read
 */
const expectNextCabin = ({ ride, boarded, samples, off }) => {
  const { lift } = ride;
  const dwell = present(lift.dwell, "the tram's dwell");
  const length = itemAt(lift.along, -1);
  const station = Number(ride.down) * length;
  const up = off.clock - ride.departs;
  // A cabin leaves each station every dwell and ride, so the guest never waits longer.
  expect(ride.departs - boarded).toBeLessThanOrEqual(dwell + up);
  for (const now of samples) {
    const where = present(now.guest, "the guest");
    const cabins = carrierPlaces(lift, now.clock);
    const own = found(
      cabins.find((place) => place.strand === ride.strand),
      "the guest's cabin",
    );
    const hasDocked = now.clock >= ride.departs - dwell;
    if (hasDocked) {
      // The guest is in its cabin, docked or on the line.
      expect(distanceBetween(where.at, carrierAt(lift, own).at)).toBeLessThan(IN_CABIN_M);
    } else if (!hasDocked) {
      // The guest waits on the hall's snow just behind where its cabin docks, and no cabin stands at the station meanwhile.
      const dock = distanceBetween(where.at, carrierAt(lift, { s: station, strand: ride.strand }).at);
      expect(Math.abs(dock - TRAM_WAIT_BEHIND_M)).toBeLessThan(IN_CABIN_M);
      expect(cabins.some((place) => Math.abs(place.s - station) < IN_CABIN_M)).toBe(false);
    } else {
      throw new Error("unreachable: the guest's cabin has docked or not");
    }
  }
  // The guest steps off where the planner puts it at the other station, where the next boarding finds the tram's buttons.
  expect(off.ride).toBeNull();
};

/**
 * Check that a tram's rope leaves both its halls under their roofs, which rise towards the exit: at the eaves over each hall's open front the rope runs below the roof's underside over the hall's snow, and every lattice tower stands beyond the eaves, so neither pierces a roof.
 * @param {import("../../../docs/js/ski.mjs").SkiLift} lift - the tram
 */
const expectUnderRoofs = (lift) => {
  const eaves = lift.plan.front + HALL_M.overhang;
  const length = itemAt(lift.along, -1);
  const roof = hallRoofAt(lift.plan)(eaves);
  const ropeAt = (/** @type {number} */ s) => itemAt(pointAt(lift.cable, lift.along, s).at, 2);
  expect(ropeAt(eaves)).toBeLessThan(itemAt(lift.ground, 0) + roof);
  expect(ropeAt(length - eaves)).toBeLessThan(itemAt(lift.ground, -1) + roof);
  for (const s of lift.pylon_along) {
    expect(s).toBeGreaterThan(eaves);
    expect(s).toBeLessThan(length - eaves);
  }
};

// Regression: a guest boarding a tram waited only for the cabin of one track, so it stood in an empty berth while the other cabin docked and left without it.
test("a guest boarding an aerial tram at its bottom or its top rides the next cabin docking there, on whichever track", async ({
  page,
}, info) => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
  test.setTimeout(900_000);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: LOCAL_HF });
  await loadRow(page, localRow(ISCHGL));
  const state = await appState(page);
  const tram = found(
    state.lifts.find((lift) => lift.name === TRAM),
    "the Piz Val Grondabahn",
  );
  expect(tram.type).toBe("aerial_tram");
  // Owner rule: a blue or red way leads from its top back to its bottom, so it rides up only until ✏️ Edit sets it to
  // ride down; only then does its top offer it going down.
  expect(tram.rides_down).toBe(false);
  const [midLon, midLat] = itemAt(tram.cable, Math.floor(tram.cable.length / 2));
  await viewAndSettle(page, { center: [midLon, midLat], zoom: 14, pitch: 0, bearing: 0 });
  await setRidesDown(page, tram, true);
  const bottom = found(
    state.nodes.find((node) => node.id === tram.bottom),
    "the tram's bottom",
  );
  // The edit framed the tram's line; the start is clicked with its bottom in view.
  await viewAndSettle(page, { center: [bottom.lon, bottom.lat], zoom: 14, pitch: 0, bearing: 0 });
  await enterMode(page, "🏂 Ski");
  await act(page, async () => clickAt(page, await project(page, bottom.lon, bottom.lat)));
  await waitCameraRest(page);
  await speedTo(page, FASTEST);
  // The guest brakes throughout, so it stays at each station it steps off at. Up from the bottom whenever it comes, then at once down in the cabin it came in, which stands there still.
  await page.keyboard.down("KeyS");
  const upward = await rideTram(page, {
    arrow: "↑",
    shot: info.outputPath("tram-bottom"),
  });
  expectNextCabin(upward);
  expectUnderRoofs(upward.ride.lift);
  const downward = await rideTram(page, {
    arrow: "↓",
    shot: info.outputPath("tram-top"),
  });
  expectNextCabin(downward);
  expect(downward.ride.strand).toBe(upward.ride.strand);
  expect(downward.ride.departs - downward.boarded).toBeLessThanOrEqual(present(downward.ride.lift.dwell, "the dwell"));
  // Once that cabin has left the bottom again, the next one docks on the other track, and the guest rides that one.
  await expect
    .poll(async () => (await rideNow(page)).clock, {
      intervals: [RIDE_POLL_MS],
      timeout: 120_000,
    })
    .toBeGreaterThan(downward.off.clock + present(downward.ride.lift.dwell, "the dwell"));
  const other = await rideTram(page, {
    arrow: "↑",
    shot: info.outputPath("tram-other"),
  });
  await page.keyboard.up("KeyS");
  expectNextCabin(other);
  expect(other.ride.strand).toBe(-upward.ride.strand);
  await expectHealthy(page, errors);
});

// The Zugspitze fixture's chairlift and aerial tram the countdowns are read on; a chair is boarded once the next one leaves at least this share of their gap later, so the guest waits several whole seconds, and the ride is shown once its carrier has been under way this long, s.
const COUNTDOWN_CHAIR = "Sonnenkar";
const COUNTDOWN_TRAM = "Zugspitz-Gletscherbahn";
const JUST_LEFT = 0.75;
const UNDER_WAY_S = 1;
// A drawn frame is read shrunk to this many pixels a side; the colour values of a frame that shows the scene spread by more than this, out of 255: a correct frame spreads by some 13 at the least, the dim inside of a tram's bottom hall, while a view a roof fills or one of bare snow below a lost cabin spreads by 1 to 5.
const FRAME_PX = 32;
const SCENE_SPREAD = 8;

/**
 * A reading at one frame the map draws: the simulated clock, when the ride's carrier departs and the panel's countdown text, both none while the guest skis, how high the camera stands above the shown ground, m, and how far the frame's colour values spread, their standard deviation out of 255.
 * @typedef {{clock: number, departs: number | null, text: string | null, clearance: number, spread: number}} CountdownNow
 */

/**
 * The panel's ride countdown, the simulated clock it shows it at and the view, read at once as the map draws its next frame, while that frame's pixels are still there to read.
 * @param {Page} page - the app page
 * @returns {Promise<CountdownNow>} the reading
 */
const countdownNow = async (page) =>
  page.evaluate(
    async (px) =>
      /** @type {Promise<CountdownNow>} */ (
        new Promise((resolve) => {
          const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
          const { map } = harnessApp.view;
          // How far the colour values of the frame, shrunk to a few pixels, spread.
          const spreadOf = () => {
            const small = Object.assign(document.createElement("canvas"), { width: px, height: px });
            const context = small.getContext("2d");
            if (context === null) {
              throw new Error("a canvas has its 2D context");
            } else if (typeof context === "object") {
              context.drawImage(map.getCanvas(), 0, 0, px, px);
              const { data } = context.getImageData(0, 0, px, px);
              // Every pixel's red, green and blue, without its alpha.
              const light = [...data].filter((_value, k) => k % 4 !== 3);
              const mean = light.reduce((sum, value) => sum + value / light.length, 0);
              return Math.sqrt(light.reduce((sum, value) => sum + (value - mean) ** 2 / light.length, 0));
            } else {
              throw new Error("unreachable: a canvas has its 2D context or not");
            }
          };
          // How high the camera stands above the ground the map draws under it.
          const clearanceOf = (/** @type {[number, number, number] | null} */ eye) => {
            if (eye === null) {
              throw new Error("the camera has a point");
            } else if (Array.isArray(eye)) {
              const [lng, lat, z] = eye;
              return z - Number(map.queryTerrainElevation({ lng, lat }));
            } else {
              throw new Error("unreachable: the camera has a point or not");
            }
          };
          map.once("render", () => {
            const { clock, ride, eye } = harnessApp.skier.riding();
            const line = document.querySelector("#panel-body .ski-countdown");
            const view = { clearance: clearanceOf(eye), spread: spreadOf() };
            if (ride === null) {
              resolve({ clock, departs: null, text: null, ...view });
            } else if (line === null) {
              resolve({ clock, departs: ride.departs, text: null, ...view });
            } else if (typeof line === "object") {
              resolve({ clock, departs: ride.departs, text: line.textContent, ...view });
            } else {
              throw new Error("unreachable: the guest rides or not, and the panel shows a countdown or not");
            }
          });
          map.triggerRepaint();
        })
      ),
    FRAME_PX,
  );

/**
 * Check that every frame of a ride shows the scene from above the shown ground: the camera stands over the snow, and the frame is no cleared view and none a station's roof fills, whose colours hardly spread.
 * @param {{ride: Ride, readings: CountdownNow[]}} trip - the ride and the readings on it
 */
const expectSceneInView = ({ ride, readings }) => {
  expect(readings.length).toBeGreaterThan(0);
  for (const now of readings) {
    const when = `${(now.clock - ride.departs).toFixed(1)} s from the departure`;
    expect(now.clearance, when).toBeGreaterThan(0);
    expect(now.spread, when).toBeGreaterThan(SCENE_SPREAD);
  }
};

/**
 * The node of the state with an id.
 * @param {PlannerState} state - the state
 * @param {string} id - the node id
 * @returns {PlannerNode} the node
 */
const nodeOf = (state, id) =>
  found(
    state.nodes.find((node) => node.id === id),
    `the node ${id}`,
  );

/**
 * Board a lift by its button, and read the panel's countdown every poll until the guest has stepped off or a reading meets a condition; the page is shot once just after boarding and once the carrier is under way.
 * @param {Page} page - the app page
 * @param {{name: string, arrow: string, until: (ride: Ride, now: CountdownNow) => boolean, shot: string}} how - the lift's name, the button's arrow, when to stop reading, and the path prefix of the screenshots
 * @returns {Promise<{ride: Ride, boarded: number, readings: CountdownNow[]}>} the ride, the clock it boarded at and every reading on it
 */
const rideCounting = async (page, { name, arrow, until, shot }) => {
  await page.locator("#ski-boards button", { hasText: name }).filter({ hasText: arrow }).first().click();
  const first = await rideNow(page);
  const ride = present(first.ride, "the ride");
  await page.screenshot({ path: `${shot}-waiting.png` });
  /** @type {CountdownNow[]} */
  const readings = [];
  const shots = new Set();
  await expect
    .poll(
      async () => {
        const now = await countdownNow(page);
        readings.push(now);
        const isUnderWay = now.departs !== null && now.clock > now.departs + UNDER_WAY_S && !shots.has("riding");
        if (isUnderWay) {
          shots.add("riding");
          await page.screenshot({ path: `${shot}-riding.png` });
        } else if (!isUnderWay) {
          // Shot already, or still waiting.
        } else {
          throw new Error("unreachable: the carrier is under way or not");
        }
        return now.departs === null || until(ride, now);
      },
      { intervals: [RIDE_POLL_MS], timeout: 300_000 },
    )
    .toBe(true);
  return { ride, boarded: first.clock, readings: readings.filter((now) => now.departs === ride.departs) };
};

/**
 * Whether numbers never rise from one to the next.
 * @param {number[]} values - the numbers in order
 * @returns {boolean} true where none is greater than the one before it
 */
const neverRises = (values) => values.slice(1).every((value, k) => value <= itemAt(values, k));

/**
 * A ride read to its end.
 * @returns {boolean} false: no reading ends it early
 */
const toTheEnd = () => false;

/**
 * Check what the panel showed on a ride: at every reading the countdown of the ride at that reading's clock, first to the departure and then to the arrival, each in whole seconds that never rise.
 * @param {Ride} ride - the ride
 * @param {CountdownNow[]} readings - the readings on it
 * @returns {{departure: number[], arrival: number[]}} the whole seconds shown to each, in order
 */
const expectCountdowns = (ride, readings) => {
  for (const now of readings) {
    expect(now.text).toBe(countdownLine(ride, now.clock));
  }
  const counted = readings.map((now) => countdownOf(ride, now.clock));
  const shown = (/** @type {"departure" | "arrival"} */ to) =>
    counted.filter((countdown) => countdown.to === to).map((countdown) => Math.round(countdown.seconds));
  const [departure, arrival] = [shown("departure"), shown("arrival")];
  expect(neverRises(departure)).toBe(true);
  expect(neverRises(arrival)).toBe(true);
  expect(counted.findIndex((countdown) => countdown.to === "arrival")).toBe(departure.length);
  return { departure, arrival };
};

/**
 * Wait until the next chair leaves a chairlift's bottom at least a while later, just after one has left.
 * @param {Page} page - the app page
 * @param {import("../../../docs/js/ski.mjs").SkiLift} lift - the chairlift
 * @param {number} wait - the least wait, s
 */
const waitJustAfterAChair = async (page, lift, wait) => {
  await expect
    .poll(
      async () => {
        const { clock } = await rideNow(page);
        return boardAt(lift, { down: false, clock }).departs - clock;
      },
      { intervals: [RIDE_POLL_MS / 10], timeout: 60_000 },
    )
    .toBeGreaterThan(wait);
};

/**
 * Ride a chairlift up from its bottom, boarding by its button just after a chair has left, braking throughout so the guest stays at the station, and check the countdowns at real time: to the departure over several whole seconds, then to the arrival.
 * @param {Page} page - the app page
 * @param {{state: PlannerState, chair: PlannerLift, shot: string}} where - the state, the chairlift and the screenshots' path prefix
 */
const expectChairCountdowns = async (page, { state, chair, shot }) => {
  // A first boarding tells the chairlift's carriers; the guest leaves at once and starts at its bottom again.
  await startAtNode(page, nodeOf(state, chair.bottom));
  await page.locator("#ski-boards button", { hasText: chair.name }).first().click();
  const { lift } = present((await rideNow(page)).ride, "the first chair ride");
  await enterMode(page, "🏂 Ski");
  await startAtNode(page, nodeOf(state, chair.bottom));
  await page.keyboard.down("KeyS");
  const wait = JUST_LEFT * present(lift.headway, "the chairlift's headway");
  expect(wait).toBeGreaterThan(2);
  await waitJustAfterAChair(page, lift, wait);
  const seated = await rideCounting(page, {
    name: chair.name,
    arrow: "↑",
    until: (ride, now) => now.clock > ride.departs + 2 * UNDER_WAY_S,
    shot,
  });
  await page.keyboard.up("KeyS");
  const shown = expectCountdowns(seated.ride, seated.readings);
  expect(new Set(shown.departure).size).toBeGreaterThan(1);
  expect(new Set(shown.arrival).size).toBeGreaterThan(1);
  await enterMode(page, "🏂 Ski");
};

test("while a guest waits for a chairlift or an aerial tram and rides it, the panel counts down in whole seconds to its departure and then to its arrival, and riding the tram both ways shows the scene from above the snow", async ({
  page,
}, info) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, ZUGSPITZE);
  const state = await appState(page);
  const chair = found(
    state.lifts.find((lift) => lift.name === COUNTDOWN_CHAIR),
    "the chairlift",
  );
  const tram = found(
    state.lifts.find((lift) => lift.name === COUNTDOWN_TRAM),
    "the aerial tram",
  );
  expect([chair.type, tram.type]).toEqual(["chairlift", "aerial_tram"]);
  await expectChairCountdowns(page, { state, chair, shot: info.outputPath("countdown-chair") });
  // Up the tram whenever its cabin comes, then at once down in the cabin it came in, which stands at the top for its dwell, braking throughout at the fastest speed.
  await startAtNode(page, nodeOf(state, tram.bottom));
  await speedTo(page, FASTEST);
  await page.keyboard.down("KeyS");
  const upward = await rideCounting(page, {
    name: tram.name,
    arrow: "↑",
    until: toTheEnd,
    shot: info.outputPath("countdown-tram-up"),
  });
  const downward = await rideCounting(page, {
    name: tram.name,
    arrow: "↓",
    until: toTheEnd,
    shot: info.outputPath("countdown-tram-down"),
  });
  await page.keyboard.up("KeyS");
  // Regression: a camera following the cabin out of the top hall stood over the hall's roof, which filled the whole view.
  expectSceneInView(upward);
  expectSceneInView(downward);
  expect(new Set(expectCountdowns(upward.ride, upward.readings).arrival).size).toBeGreaterThan(1);
  const shown = expectCountdowns(downward.ride, downward.readings);
  expect(downward.ride.departs - downward.boarded).toBeLessThanOrEqual(
    present(downward.ride.lift.dwell, "the tram's dwell"),
  );
  expect(new Set(shown.departure).size).toBeGreaterThan(1);
  expect(new Set(shown.arrival).size).toBeGreaterThan(1);
  await expectHealthy(page, errors);
});

// The speed slider's paused stop and its real time; a drag across a quarter of the map turns the view of a riding guest by more than this, degrees; a signpost's foot stands this near the snow drawn under it, m.
const PAUSED = "×0";
const REAL_TIME = "×1";
const RIDE_TURN_DEG = 30;
const ON_SNOW_M = 0.01;

/**
 * Where an on-screen control of the simulator is on the page.
 * @param {Page} page - the app page
 * @param {string} name - its class after "ski-"
 * @returns {Promise<{x: number, y: number, width: number, height: number}>} its box, px
 */
const controlBox = async (page, name) =>
  present(await page.locator(`#ski-controls .ski-${name}`).boundingBox(), `the ${name} control`);

test("the arrows sit like a keyboard's, the speed slider's stops are the simulation speeds, the keys steer while it has the focus, and ×0 pauses the guest and every carrier while the view still turns", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const bottom = await startAtLiftBottom(page);
  // Forward on top, centred over left, backward and right in one row.
  const [forward, left, brake, right] = [
    await controlBox(page, "forward"),
    await controlBox(page, "left"),
    await controlBox(page, "brake"),
    await controlBox(page, "right"),
  ];
  expect(forward.y + forward.height).toBeLessThanOrEqual(brake.y);
  expect(left.y).toBe(brake.y);
  expect(right.y).toBe(brake.y);
  expect(left.x + left.width).toBeLessThanOrEqual(brake.x);
  expect(brake.x + brake.width).toBeLessThanOrEqual(right.x);
  expect(Math.abs(forward.x + forward.width / 2 - (brake.x + brake.width / 2))).toBeLessThan(1);
  // One stop per simulation speed and nothing between them, at real time on a start.
  const slider = page.locator(".ski-speed input");
  await expect(slider).toHaveAttribute("min", "0");
  await expect(slider).toHaveAttribute("max", String(SPEED_LABELS.length - 1));
  await expect(slider).toHaveAttribute("step", "1");
  await expect(page.locator(".ski-speed-value")).toHaveText(REAL_TIME);
  // With the focus on the slider, the keys still steer the guest and never move the slider.
  await speedTo(page, REAL_TIME);
  const before = await skierNow(page);
  await holdKey(page, "KeyD");
  const turned = await skierNow(page);
  expect(turned.heading).toBeGreaterThan(before.heading);
  await holdKey(page, "ArrowLeft");
  expect((await skierNow(page)).heading).toBeLessThan(turned.heading);
  await expect(page.locator(".ski-speed-value")).toHaveText(REAL_TIME);
  await page.keyboard.down("KeyS");
  await speedTo(page, PAUSED);
  await page.keyboard.up("KeyS");
  // Paused, the controls neither move nor turn the guest.
  const standing = await skierNow(page);
  await page.keyboard.press("KeyW");
  await holdKey(page, "KeyW");
  await holdKey(page, "KeyD");
  expect(await skierNow(page)).toEqual(standing);
  // A guest boarding while paused waits, and every carrier with it, while the view turns round it.
  await page.locator("#ski-boards button", { hasText: bottom.name }).first().click();
  await expect(page.locator("#panel-body")).toContainText(`Riding ${bottom.name} up`);
  const boarded = await rideNow(page);
  const view = await cameraView(page);
  const box = present(await page.locator("#map canvas").first().boundingBox(), "the map's canvas");
  const middle = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
  await dragMouse(page, middle, { x: middle.x + box.width / 4, y: middle.y });
  expect(Math.abs(itemAt(await cameraView(page), 3) - itemAt(view, 3))).toBeGreaterThan(RIDE_TURN_DEG);
  const held = await rideNow(page);
  expect(held.clock).toBe(boarded.clock);
  expect(present(held.guest, "the guest").at.slice(0, 2)).toEqual(present(boarded.guest, "the guest").at.slice(0, 2));
  await speedTo(page, REAL_TIME);
  await expect.poll(async () => (await rideNow(page)).clock).toBeGreaterThan(boarded.clock);
  await expectHealthy(page, errors);
});

/**
 * The signposts the simulator draws now: each foot's height, as its layer holds it, and the height of the terrain drawn there.
 * @param {Page} page - the app page
 * @returns {Promise<{foot: number, ground: number | null}[]>} the heights, m, null where no terrain is drawn
 */
const signpostFeet = async (page) =>
  page.evaluate(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    // The deck overlay is one of the map's controls and keeps the layers it last drew in its props.
    const { _controls: controls } =
      /** @type {{_controls: {_props?: {layers: {id: string, props: {data: unknown}}[]}}[]}} */
      (/** @type {unknown} */ (map));
    return controls
      .map((control) => control._props)
      .filter((props) => props !== undefined)
      .flatMap((props) => props.layers.filter((layer) => layer.id.startsWith("ski-sign-")))
      .map((layer) => {
        const [{ foot }] = /** @type {[{foot: [number, number, number]}]} */ (layer.props.data);
        const [lng, lat, z] = foot;
        return { foot: z, ground: map.queryTerrainElevation({ lng, lat }) };
      });
  });

// A slope leaves a node where one of its points but its last lies this near the node, m.
const LEAVES_M = 1;

/**
 * The nodes of a state where slopes part, which two or more slopes leave, where the planner stands a junction's signpost.
 * @param {PlannerState} state - the state
 * @returns {PlannerState["nodes"]} the nodes
 */
const forkNodes = (state) =>
  state.nodes.filter(
    (node) =>
      state.slopes.filter((slope) =>
        slope.coords.slice(0, -1).some((point) => distanceBetween([node.lon, node.lat, node.z], point) < LEAVES_M),
      ).length > 1,
  );

// The simulated clock runs at real time within this share either way, frames capped at their longest included.
const REAL_TIME_NEAR = 0.5;

/**
 * How fast the simulated clock runs against the real one over a while.
 * @param {Page} page - the app page
 * @returns {Promise<number>} simulated seconds per real second
 */
const clockRate = async (page) =>
  page.evaluate(async (ms) => {
    const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
    const [clock, real] = [harnessApp.skier.riding().clock, performance.now()];
    await new Promise((resolve) => {
      setTimeout(resolve, ms);
    });
    return (harnessApp.skier.riding().clock - clock) / ((performance.now() - real) / 1000);
  }, HOLD_MS);

// Regression: a guest entering the simulator again kept the speed its last visit was left at, so at ×10 it fell down the mountain before the camera had even reached it.
test("every entry into the ski simulator runs at real time, whatever speed the last one was left at", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await startAtLiftBottom(page);
  await speedTo(page, FASTEST);
  expect(await clockRate(page)).toBeGreaterThan(1 + REAL_TIME_NEAR);
  await enterMode(page, "🏂 Ski");
  await waitCameraRest(page);
  await startAtLiftBottom(page);
  await expect(page.locator(".ski-speed-value")).toHaveText(REAL_TIME);
  expect(Math.abs((await clockRate(page)) - 1)).toBeLessThan(REAL_TIME_NEAR);
  await expectHealthy(page, errors);
});

test("every entry shows the arrows and the speed slider with no switch to hide them, and − and + step the speed one stop", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await startAtLiftBottom(page);
  // Regression (owner): a switch hid the on-screen controls; they always show, on every device.
  await expect(page.locator(".ski-pad")).toBeVisible();
  await expect(page.locator(".ski-speed")).toBeVisible();
  const switches = page.locator("#panel").getByRole("switch");
  await expect(switches).toHaveCount(1);
  await expect(switches).toHaveAccessibleName("Fly");
  // − and + step the speed one stop, held at the pause and at the fastest.
  const label = page.locator(".ski-speed-value");
  for (const [key, shown] of /** @type {const} */ ([
    ["Equal", "×2"],
    ["Minus", REAL_TIME],
    ["Minus", PAUSED],
    ["Minus", PAUSED],
    ["Equal", REAL_TIME],
  ])) {
    await page.keyboard.press(key);
    await expect(label).toHaveText(shown);
  }
  await page.keyboard.type("+");
  await expect(label).toHaveText("×2");
  for (const stop of [...SPEED_LABELS.slice(SPEED_LABELS.indexOf("×2") + 1), FASTEST]) {
    await page.keyboard.press("Equal");
    await expect(label).toHaveText(stop);
  }
  expect(await clockRate(page)).toBeGreaterThan(1 + REAL_TIME_NEAR);
  await expectHealthy(page, errors);
});

/**
 * How wide a card's head is, and how wide its own content: its title's text, its buttons and the gaps between them. The two match where the card is as narrow as its head, and the head is wider where the card stretches beyond it.
 * @param {Page} page - the app page
 * @param {string} selector - the card's head
 * @returns {Promise<{head: number, content: number}>} the widths, px
 */
const headWidths = async (page, selector) =>
  page.evaluate((head) => {
    const row = document.querySelector(head);
    if (!(row instanceof HTMLElement) || !(row.firstElementChild instanceof HTMLElement)) {
      throw new TypeError("the card's head with its title is on the page");
    } else if (row instanceof HTMLElement && row.firstElementChild instanceof HTMLElement) {
      const buttons = [...row.children].slice(1);
      const text = document.createRange();
      text.selectNodeContents(row.firstElementChild);
      const gap = Number(getComputedStyle(row).columnGap.replace("px", ""));
      return {
        head: row.getBoundingClientRect().width,
        content:
          text.getBoundingClientRect().width +
          buttons.reduce((sum, button) => sum + button.getBoundingClientRect().width + gap, 0),
      };
    } else {
      throw new Error("unreachable: the card's head with its title is on the page or not");
    }
  }, selector);

// A folded card is as wide as its head's content within this, px.
const HEAD_FIT_PX = 1;

test("a triangle folds the ski card to its head in the 3D view only, never on the node-pick preview, as narrow as its head as the folded menu is, and the scene shows no credits while the map shows their full line", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const [credits, fold, status] = [
    page.locator("#attribution"),
    page.locator(".ski-fold"),
    page.locator("#panel-body .info").first(),
  ];
  await expect(credits).toBeVisible();
  await expect(credits).toContainText("OpenStreetMap contributors");
  await enterMode(page, "🏂 Ski");
  await expect(page.locator("#panel-body")).toContainText("Click a node");
  await expect(fold).toHaveCount(0);
  await enterMode(page, "🏂 Ski");
  await startAtLiftBottom(page);
  // Regression (owner): the scene showed an ⓘ of the credits; it shows no map, so it shows none.
  await expect(credits).toBeHidden();
  // The triangle folds the card to its head and unfolds it again.
  const open = present(await page.locator("#panel").boundingBox(), "the open card");
  await expect(fold).toHaveText("▴");
  await fold.click();
  await expect(fold).toHaveText("▾");
  await expect(fold).toHaveAttribute("aria-expanded", "false");
  await expect(status).toBeHidden();
  const folded = present(await page.locator("#panel").boundingBox(), "the folded card");
  expect(folded.width).toBeLessThan(open.width);
  expect(folded.height).toBeLessThan(open.height);
  const card = await headWidths(page, "#panel-body .panel-head");
  expect(Math.abs(card.head - card.content)).toBeLessThan(HEAD_FIT_PX);
  await fold.click();
  await expect(status).toBeVisible();
  // The menu folds by the same triangle to the same fit.
  await page.locator("#fold").click();
  const menu = await headWidths(page, "#sidebar .sidebar-head");
  expect(Math.abs(menu.head - menu.content)).toBeLessThan(HEAD_FIT_PX);
  await page.locator("#fold").click();
  // Folded on leaving, the next entry starts unfolded, and the map shows the full credits again.
  await fold.click();
  await enterMode(page, "🏂 Ski");
  await expect(credits).toBeVisible();
  await waitCameraRest(page);
  await startAtLiftBottom(page);
  await expect(fold).toHaveText("▴");
  await expectHealthy(page, errors);
});

// Regression: a signpost stood on the terrain first drawn under it, coarser and not yet graded, so the final terrain buried its boards.
test("every signpost near the guest stands on the snow drawn under it", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const fork = found(forkNodes(await appState(page)).at(0), "a node where slopes part");
  await enterMode(page, "🏂 Ski");
  await act(page, async () => clickAt(page, await project(page, fork.lon, fork.lat)));
  await waitCameraRest(page);
  await page.keyboard.down("KeyS");
  await pause(page, SKIING_MS);
  await expect.poll(async () => (await signpostFeet(page)).length, { timeout: SKIING_MS }).toBeGreaterThan(0);
  await expect
    .poll(
      async () =>
        (await signpostFeet(page)).filter(
          ({ foot, ground }) => ground === null || Math.abs(foot - ground) >= ON_SNOW_M,
        ),
      { timeout: SKIING_MS },
    )
    .toEqual([]);
  await page.keyboard.up("KeyS");
  await expectHealthy(page, errors);
});

// The guest's skis stand just clear of the snow, by less than this, m.
const SKIS_CLEAR_M = 0.1;

/**
 * How high the guest stands over the terrain drawn under it, null where none is drawn yet.
 * @param {Page} page - the app page
 * @returns {Promise<number | null>} m
 */
const guestOverSnow = async (page) =>
  page.evaluate(() => {
    const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
    const { guest } = harnessApp.skier.riding();
    if (guest === null) {
      throw new Error("the guest skis");
    } else if (typeof guest === "object") {
      const [lng, lat, z] = guest.at;
      const ground = harnessApp.view.map.queryTerrainElevation({ lng, lat });
      if (ground === null) {
        return null;
      } else if (typeof ground === "number") {
        return z - ground;
      } else {
        throw new Error("unreachable: the terrain under the guest is drawn or not");
      }
    } else {
      throw new Error("unreachable: the guest skis or not");
    }
  });

test("a guest paused at its start stands on the snow as drawn once deeper terrain is drawn, and a start again binds no deleted framebuffer", async ({
  page,
}) => {
  // Regression: the guest kept the height of the snow drawn at its start, so the graded tiles drawn while it was paused sank it to the waist in a station's platform; and a start again bound a framebuffer the new terrain mesh had deleted.
  /** @type {string[]} */
  const deleted = [];
  page.on("console", (message) => {
    const isDeleted = message.text().includes("deleted object");
    if (isDeleted) {
      deleted.push(message.text());
    } else if (!isDeleted) {
      // Every other message is the health check's.
    } else {
      throw new Error("unreachable: a message names a deleted object or not");
    }
  });
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await startAtLiftBottom(page);
  await speedTo(page, PAUSED);
  await expect
    .poll(
      async () => {
        const over = await guestOverSnow(page);
        return over !== null && over >= 0 && over < SKIS_CLEAR_M;
      },
      { timeout: SKIING_MS },
    )
    .toBe(true);
  await enterMode(page, "🏂 Ski");
  await waitCameraRest(page);
  await startAtLiftBottom(page);
  await pause(page, HOLD_MS);
  expect(deleted).toEqual([]);
  await expectHealthy(page, errors);
});

// Regression: the background naming after an accept arrived as a state of the same version, so the simulator kept its signs and panel on the placeholder names.
test("a guest riding a lift accepted moments ago reads the names the planner gives it after the accept, without starting again", async ({
  page,
}) => {
  await page.addInitScript(holdablePlanner);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  // The planner's naming waits in the page until the test sends it on, so a state with placeholders stays shown.
  await page.evaluate(() => {
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessHold("name_objects");
  });
  await searchAndLoad(page, ZUGSPITZE);
  await enterMode(page, "🪄 Extend");
  await lasso(page);
  await act(page, async () => page.getByRole("button", { name: "✅ Accept", exact: true }).click());
  const accepted = await appState(page);
  const lift = found(
    accepted.lifts.find((candidate) => PLACEHOLDER.test(candidate.name)),
    "an accepted lift with its placeholder",
  );
  await enterMode(page, "🏂 Ski");
  const bottom = found(
    accepted.nodes.find((node) => node.id === lift.bottom),
    "the accepted lift's bottom",
  );
  await act(page, async () => clickAt(page, await project(page, bottom.lon, bottom.lat)));
  await page.locator("#ski-boards button", { hasText: lift.name }).first().click();
  const panel = page.locator("#panel-body");
  await expect(panel).toContainText(`Riding ${lift.name}`);
  const started = await doneCount(page);
  await page.evaluate(() => {
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessRelease();
  });
  await waitNamed(page, 1);
  const named = liftOf(await appState(page), lift.id);
  expect(named.name).not.toMatch(PLACEHOLDER);
  await expect(panel).toContainText(`Riding ${named.name}`);
  await expect(panel).not.toContainText(lift.name);
  // The run went on: no start counted since the guest boarded.
  expect(await doneCount(page)).toBe(started);
  await expectHealthy(page, errors);
});

// Regression: the browser built every carrier of every lift on every frame, so a set capacity of 100,000 persons per hour, thousands of chairs on one line, could stall the page; the edit now holds a capacity to the greatest of the lift's type, the most chairs a line carries.
test("a 2 km chairlift at the greatest capacity of its type rides with every frame under 200 ms", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, ZUGSPITZE);
  await viewAndSettle(page, {
    center: [(PLATT_TOP[0] + PLATT_BOTTOM[0]) / 2, (PLATT_TOP[1] + PLATT_BOTTOM[1]) / 2],
    zoom: 13.5,
    pitch: 0,
    bearing: 0,
  });
  const before = new Set((await appState(page)).lifts.map((lift) => lift.id));
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.chairlift }).click());
  await act(page, async () => clickAt(page, await project(page, ...PLATT_TOP)));
  await act(page, async () => clickAt(page, await project(page, ...PLATT_BOTTOM)));
  await expect(page.locator(".refusal")).toHaveCount(0);
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.chairlift }).click());
  const placed = found(
    (await appState(page)).lifts.find((lift) => !before.has(lift.id)),
    "the placed chairlift",
  );
  expect(placed.stats.length).toBeGreaterThan(1900);
  const [nearLon, nearLat] = itemAt(placed.cable, Math.max(1, Math.round(placed.cable.length * 0.1)));
  await act(page, async () => clickAt(page, await project(page, nearLon, nearLat)));
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await page.locator(".edit-capacity").fill(String(HUGE_CAPACITY));
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  const huge = liftOf(await appState(page), placed.id);
  expect(huge.stats.capacity).toBe(present(placed.capacity_range, "the chairlift's capacity range").greatest);
  await enterMode(page, "🏂 Ski");
  const bottom = found(
    (await appState(page)).nodes.find((node) => node.id === huge.bottom),
    "the chairlift's bottom",
  );
  await act(page, async () => clickAt(page, await project(page, bottom.lon, bottom.lat)));
  await page.locator("#ski-boards button", { hasText: huge.name }).first().click();
  await expect(page.locator("#panel-body")).toContainText(`Riding ${huge.name}`);
  const frames = await page.evaluate(
    async (ms) =>
      /** @type {Promise<number[]>} */ (
        new Promise((resolve) => {
          const end = performance.now() + ms;
          let last = performance.now();
          /** @type {number[]} */
          const gaps = [];
          /**
           * Keep the time between two frames until the timing ends.
           * @param {number} now - the frame time
           */
          const step = (now) => {
            gaps.push(now - last);
            last = now;
            if (now < end) {
              requestAnimationFrame(step);
            } else if (now >= end) {
              resolve(gaps.toSorted((first, second) => first - second));
            } else {
              throw new Error("unreachable: the timing ended or not");
            }
          };
          requestAnimationFrame(step);
        })
      ),
    TIMED_MS,
  );
  const longest = itemAt(frames, -1);
  console.log(
    `${String(frames.length)} frames riding the chairlift at its greatest capacity: median ${itemAt(frames, Math.floor(frames.length / 2)).toFixed(1)} ms, longest ${longest.toFixed(1)} ms`,
  );
  expect(longest).toBeLessThan(FRAME_MS);
  await expectHealthy(page, errors);
});

/**
 * Two points across a slope at each of its vertices near a place and far from every other slope, a quarter of the piste's width either side of its line, inside its level belt.
 * @param {Page} page - the app page
 * @param {[number, number, number]} near - the place
 * @returns {Promise<[number, number][][]>} per vertex its left and right point
 */
const beltPairsNear = async (page, near) => {
  const state = await appState(page);
  return state.slopes.flatMap((slope) =>
    slope.coords.flatMap((point, k) => {
      const before = itemAt(slope.coords, Math.max(k - 1, 0));
      const after = itemAt(slope.coords, Math.min(k + 1, slope.coords.length - 1));
      const east = Math.cos((point[1] * Math.PI) / 180);
      const [dx, dy] = [(after[0] - before[0]) * east, after[1] - before[1]];
      const across = Math.hypot(dx, dy);
      const quarter = itemAt(slope.width, k) / 4 / BELT_M_PER_DEG;
      const others = state.slopes.filter((other) => other.id !== slope.id).flatMap((other) => other.coords);
      const isAlone = others.every((other) => distanceBetween(other, point) > BELT_ALONE_M);
      const isNear = distanceBetween(point, near) < BELT_NEAR_M && k > 0 && k < slope.coords.length - 1 && isAlone;
      const pair = [-1, 1].map(
        (side) =>
          /** @type {[number, number]} */ ([
            point[0] - (side * dy * quarter) / across / east,
            point[1] + (side * dx * quarter) / across,
          ]),
      );
      return [pair].filter(() => isNear);
    }),
  );
};

/**
 * How far the two points of a pair differ in height, m.
 * @param {(number | null)[]} pair - the heights
 * @returns {number} the difference
 */
const across = ([left, right]) => Math.abs(Number(left) - Number(right));

/**
 * The height of the drawn terrain mesh at points, null where it holds no tile.
 * @param {Page} page - the app page
 * @param {[number, number][][]} pairs - the points
 * @returns {Promise<(number | null)[][]>} the heights
 */
const meshAt = async (page, pairs) =>
  page.evaluate(
    async ({ points, pollMs }) => {
      const { map } =
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.view;
      await new Promise((resolve) => {
        const poll = () => {
          if (map.areTilesLoaded()) {
            resolve(true);
          } else if (!map.areTilesLoaded()) {
            setTimeout(poll, pollMs);
          } else {
            throw new Error("unreachable: the tiles are loaded or not");
          }
        };
        poll();
      });
      return points.map((pair) => pair.map((point) => map.queryTerrainElevation(point)));
    },
    { points: pairs, pollMs: BELT_POLL_MS },
  );

test("in the simulator every slope lies level across its belt on graded terrain, and leaving it shows the natural terrain again", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await startAtLiftBottom(page);
  await page.keyboard.down("KeyS");
  await pause(page, SKIING_MS);
  const pairs = await beltPairsNear(page, (await skierNow(page)).at);
  const graded = await meshAt(page, pairs);
  await page.keyboard.up("KeyS");
  await enterMode(page, "🏂 Ski");
  await waitCameraRest(page);
  const natural = await meshAt(page, pairs);
  // The mesh is the planner's own terrain again, from its own tiles.
  expect(
    await page.evaluate(() => {
      const { map } =
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.view;
      const { tiles } = /** @type {{tiles: string[]}} */ (/** @type {unknown} */ (map.getSource("dem")));
      return tiles.join(" ");
    }),
  ).toMatch(/eurodem:\/\/v/u);
  const sidehill = natural.map((pair, k) => ({
    natural: across(pair),
    graded: across(itemAt(graded, k)),
  }));
  const steep = sidehill.filter((pair) => pair.natural > BELT_RAW_M);
  expect(steep.length).toBeGreaterThan(0);
  for (const pair of steep) {
    expect(pair.graded).toBeLessThan(BELT_LEVEL_SHARE * pair.natural);
  }
  await expectHealthy(page, errors);
});

// The skier pushes off and tucks at this simulation speed, is read and steered this often, ms, while forward is held this long, ms; it steers at the slope's line this far ahead, m, and keeps its heading within this many degrees of it, holding a turn key at most this long, ms; km/h in one m/s.
const TUCK_SPEED = "×5";
const TUCK_POLL_MS = 100;
const TUCK_HOLD_MS = 20_000;
const TUCK_AHEAD_M = 60;
const TUCK_AIM_DEG = 3;
const TURN_MS = 5000;
// A guest starting at a station stands on its level platform: it aims and pushes off, one stroke per press of forward this often, ms, at most this many strokes, until it runs this far below where it started, m.
const PUSH_STROKE_MS = 250;
const PUSH_STROKES = 60;
const PUSH_DROP_M = 3;
// A slope tucked down is at least this long, m.
const TUCK_LENGTH_M = 1000;
const KMH_PER_M_S = 3.6;
// A tuck runs faster than the mean speed of skiers on alpine slopes, km/h.
const CRUISE_KMH = 44.5;
// The keys that turn the skier left and right.
const TURN_KEYS = new Map([
  [-1, "KeyA"],
  [1, "KeyD"],
]);

/**
 * A slope's drop from its start to its end, m.
 * @param {PlannerSlope} slope - the slope
 * @returns {number} the drop
 */
const drop = (slope) => itemAt(itemAt(slope.coords, 0), 2) - itemAt(itemAt(slope.coords, -1), 2);

/**
 * A slope's mean grade from its start to its end, a share.
 * @param {PlannerSlope} slope - the slope
 * @returns {number} the grade
 */
const steepness = (slope) => drop(slope) / slope.stats.length;

/**
 * Whether a slope's line leads downhill from its start: its first point the aim's distance away lies at least the push-off's drop below the start, so a skier pushed off there runs down the slope and never has to skate up a rise first.
 * @param {PlannerSlope} slope - the slope
 * @returns {boolean} true where it leads down
 */
const leadsDown = (slope) => {
  const start = itemAt(slope.coords, 0);
  const ahead = found(
    slope.coords.find((point) => distanceBetween(start, point) >= TUCK_AHEAD_M),
    "a long slope's point ahead of its start",
  );
  return itemAt(start, 2) - itemAt(ahead, 2) >= PUSH_DROP_M;
};

/**
 * The steepest slope of a class on average among those long enough to tuck to the top speed that lead downhill from their start, and the node it starts at; the skier steers onto it from there.
 * @param {PlannerState} state - the planner state
 * @param {string} grade - the slope class
 * @returns {{slope: PlannerSlope, start: PlannerNode}} the slope and its start node
 */
const tuckSlopeOf = (state, grade) => {
  const starts = state.slopes
    .filter((slope) => slope.class === grade && slope.stats.length >= TUCK_LENGTH_M && leadsDown(slope))
    .toSorted((a, b) => steepness(b) - steepness(a))
    .flatMap((slope) =>
      state.nodes
        .filter((node) => distanceBetween([node.lon, node.lat], itemAt(slope.coords, 0)) < 1)
        .map((start) => ({ slope, start })),
    );
  return found(starts.at(0), `a long ${grade} slope's start`);
};

/**
 * The bearing from the skier to its slope's line a little ahead of the line's vertex closest to it.
 * @param {{at: [number, number, number]}} skier - the skier now
 * @param {PlannerCoord[]} coords - the slope's line
 * @returns {number} degrees
 */
const aimOf = (skier, coords) => {
  const near = coords.map((point) => distanceBetween(skier.at, point));
  const closest = near.indexOf(Math.min(...near));
  const ahead = [
    ...coords.slice(closest).filter((point) => distanceBetween(skier.at, point) >= TUCK_AHEAD_M),
    itemAt(coords, -1),
  ];
  const [east, north] = metresBetween(skier.at, itemAt(ahead, 0));
  return (Math.atan2(east, north) * 180) / Math.PI;
};

/**
 * Turn the skier towards its slope's line ahead, as a guest steers: hold the key of the shorter turn, read the skier as often as the page answers, and let go once its heading lies within the aim or has turned past it, so a standing skier, which turns fastest, never swings round past its line.
 * @param {Page} page - the app page
 * @param {PlannerCoord[]} coords - the slope's line
 */
const steerOnto = async (page, coords) => {
  const skier = await skierNow(page);
  const bearing = aimOf(skier, coords);
  const off = turn(skier.heading, bearing);
  const isAimed = Math.abs(off) <= TUCK_AIM_DEG;
  if (isAimed) {
    // On aim already.
  } else if (!isAimed) {
    const side = Math.sign(off);
    const key = found(TURN_KEYS.get(side), "the turn's key");
    await page.keyboard.down(key);
    await expect
      .poll(async () => side * turn((await skierNow(page)).heading, bearing), { intervals: [0], timeout: TURN_MS })
      .toBeLessThanOrEqual(TUCK_AIM_DEG);
    await page.keyboard.up(key);
  } else {
    throw new Error("unreachable: the skier is on aim or not");
  }
};

/**
 * Push the skier off the level platform of the station it starts at, as a guest does: aim along its slope and press forward, one skating stroke per press, until it runs downhill below where it started.
 * @param {Page} page - the app page
 * @param {PlannerCoord[]} coords - the slope's line
 */
const pushOff = async (page, coords) => {
  const from = (await skierNow(page)).at[2];
  const below = async () => from - (await skierNow(page)).at[2];
  for (let stroke = 0; stroke < PUSH_STROKES && (await below()) < PUSH_DROP_M; stroke += 1) {
    await steerOnto(page, coords);
    await page.keyboard.press("KeyW");
    await pause(page, PUSH_STROKE_MS);
  }
  expect(await below()).toBeGreaterThanOrEqual(PUSH_DROP_M);
};

// The owner's rule: a tucked skier tops out at about 120 km/h on a typical red or black slope and about 80 km/h on a typical blue one.
for (const grade of ["blue", "red", "black"]) {
  test(`holding forward down an Ischgl ${grade} slope, the skier tucks to its top speed, faster than skiers' mean speed, and logs it`, async ({
    page,
  }, info) => {
    expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
    test.setTimeout(300_000);
    const { errors } = await openApp(page, { overrides: {}, hfRoot: LOCAL_HF });
    await loadRow(page, localRow(ISCHGL));
    const state = await appState(page);
    const { slope, start } = tuckSlopeOf(state, grade);
    await enterMode(page, "🏂 Ski");
    await act(page, async () => clickAt(page, await project(page, start.lon, start.lat)));
    await waitCameraRest(page);
    // The skier pushes off once the map has drawn every tile in view, so the snow under it lies at its own height, never at a coarser tile's.
    await page.waitForFunction(() =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.areTilesLoaded(),
    );
    await speedTo(page, TUCK_SPEED);
    await pushOff(page, slope.coords);
    await page.keyboard.down("KeyW");
    /** @type {{at: [number, number, number], heading: number, velocity: number}[]} */
    const samples = [];
    const until = Date.now() + TUCK_HOLD_MS;
    while (Date.now() < until) {
      samples.push(await skierNow(page));
      await steerOnto(page, slope.coords);
      await pause(page, TUCK_POLL_MS);
    }
    await page.keyboard.up("KeyW");
    const top = Math.max(...samples.map((now) => now.velocity));
    const fastest = samples.findIndex((now) => now.velocity === top);
    const [from, to] = [itemAt(samples, Math.max(fastest - 20, 0)), itemAt(samples, fastest)];
    const percent = (100 * (from.at[2] - to.at[2])) / distanceBetween(from.at, to.at);
    console.log(
      `${grade} ${slope.name}: top ${(top * KMH_PER_M_S).toFixed(1)} km/h on a ${percent.toFixed(1)} % grade`,
    );
    expect(top * KMH_PER_M_S).toBeGreaterThan(CRUISE_KMH);
    await page.screenshot({ path: info.outputPath(`tuck-${grade}.png`) });
    await expectHealthy(page, errors);
  });
}

// A phone held upright and held sideways, its screen in CSS pixels, which shows the page at the scale its viewport sets.
const PHONE = Object.freeze({ viewport: { width: 412, height: 839 }, isMobile: true, hasTouch: true });
const PHONE_SIDEWAYS = Object.freeze({ viewport: { width: 915, height: 340 }, isMobile: true, hasTouch: true });
// A finger holds a control this long, past a long press, ms, and lets go for this long before the next check, ms; holding an arrow turns the skier by more than this, degrees.
const LONG_PRESS_MS = 1500;
const TAP_GAP_MS = 100;
const HELD_TURN_DEG = 20;
// Two entries start the camera this near the same distance from the guest, m, and a wheel turned this far zooms the view out to its farthest, px.
const SAME_ZOOM_M = 0.5;
const WHEEL_OUT_PX = 3000;
// A flight starts this far above the guest, m, at least, and a second of forward flies it at least this far, m.
const LIFTED_M = 25;
const FLOWN_M = 15;
// While a lift-off rises, which within the camera's own easing time, this many ms, lifts the camera off the snow by more than this, m, the camera stays this near the guest in every frame, m: its chase distance at the middle zoom and some.
const LIFT_OFF_MS = 1500;
const CAMERA_RISEN_M = 10;
const EYE_NEAR_M = 20;

/**
 * @typedef {{x: number, y: number, id: number}} TouchPoint
 * @typedef {import("@playwright/test").CDPSession} Cdp
 */

/**
 * Send one touch event of the fingers on the screen, as a real touch screen does.
 * @param {Cdp} cdp - the page's DevTools session
 * @param {{type: "touchStart" | "touchMove" | "touchEnd", touchPoints: TouchPoint[]}} event - the event and the fingers on the screen
 */
const touch = async (cdp, event) => {
  await cdp.send("Input.dispatchTouchEvent", event);
};

/**
 * The middle of a control on the page.
 * @param {Page} page - the app page
 * @param {string} selector - the control
 * @returns {Promise<{x: number, y: number}>} its middle, px
 */
const middleOf = async (page, selector) => {
  const box = present(await page.locator(selector).boundingBox(), selector);
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
};

// The two fingers of a pinch stand this far either side of its middle in turn, px: spreading apart zooms in, closing zooms out.
const SPREADING = Object.freeze([40, 60, 90, 120, 160]);
const CLOSING = Object.freeze(SPREADING.toReversed());

/**
 * Two fingers spreading apart or closing around a point, as a pinch does.
 * @param {Cdp} cdp - the page's DevTools session
 * @param {{at: {x: number, y: number}, spreads: readonly number[]}} fingers - the pinch's middle, px, and how far either finger stands from it in turn, px
 */
const pinch = async (cdp, { at: { x, y }, spreads }) => {
  const pair = (/** @type {number} */ spread) => [
    { x: x - spread, y, id: 1 },
    { x: x + spread, y, id: 2 },
  ];
  await touch(cdp, { type: "touchStart", touchPoints: pair(itemAt(spreads, 0)) });
  for (const spread of spreads.slice(1)) {
    await touch(cdp, { type: "touchMove", touchPoints: pair(spread) });
  }
  await touch(cdp, { type: "touchEnd", touchPoints: [] });
};

/**
 * How the page itself shows: its scale on the screen and how far it reaches past the screen's width and height, px.
 * @param {Page} page - the app page
 * @returns {Promise<{scale: number, wider: number, taller: number}>} the page's scale and overflow
 */
const pageShown = async (page) =>
  page.evaluate(() => {
    const root = document.documentElement;
    if (visualViewport === null) {
      throw new Error("the page has a visual viewport");
    } else if (typeof visualViewport === "object") {
      return {
        scale: visualViewport.scale,
        wider: root.scrollWidth - root.clientWidth,
        taller: root.scrollHeight - root.clientHeight,
      };
    } else {
      throw new Error("unreachable: the page has a visual viewport or not");
    }
  });

/**
 * How far the camera stands from the guest now.
 * @param {Page} page - the app page
 * @returns {Promise<number>} m
 */
const eyeGap = async (page) => {
  const { eye, guest } = await page.evaluate(() =>
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis).harnessApp.skier.riding(),
  );
  const [from, to] = [present(eye, "the camera's point"), present(guest, "the guest").at];
  return Math.hypot(distanceBetween(from, to), from[2] - to[2]);
};

/**
 * How the simulator scales the standing guest's figure now, across, along and up, without the mirror of a turn to the left.
 * @param {Page} page - the app page
 * @returns {Promise<number[]>} the sizes, 1 at the true size
 */
const figureSize = async (page) =>
  page.evaluate(() => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    const { _controls: controls } =
      /** @type {{_controls: {_props?: {layers: {id: string, props: {getScale: number[]}}[]}}[]}} */
      (/** @type {unknown} */ (map));
    const figure = controls
      .map((control) => control._props)
      .filter((props) => props !== undefined)
      .flatMap((props) => props.layers)
      .find((layer) => layer.id === "ski-skier");
    if (figure === undefined) {
      throw new Error("the simulator draws the guest's figure");
    } else if (typeof figure === "object") {
      return figure.props.getScale.map((size) => Math.abs(size));
    } else {
      throw new Error("unreachable: the simulator draws the guest's figure or not");
    }
  });

/**
 * Where the guest stands on the screen now, and the middle of the part of the view the camera frames it in.
 * @param {Page} page - the app page
 * @returns {Promise<{guest: {x: number, y: number}, middle: {x: number, y: number}}>} the points, px
 */
const guestInView = async (page) =>
  page.evaluate(() => {
    const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
    const { map } = harnessApp.view;
    const [lng, lat] = harnessApp.skier.skier().at;
    const feet = map.project({ lng, lat });
    const padding = /** @type {{top: number, bottom: number, left: number, right: number}} */ (map.getPadding());
    const box = map.getContainer().getBoundingClientRect();
    return {
      guest: { x: feet.x, y: feet.y },
      middle: {
        x: (padding.left + box.width - padding.right) / 2,
        y: (padding.top + box.height - padding.bottom) / 2,
      },
    };
  });

/**
 * What the guest does now.
 * @param {Page} page - the app page
 * @returns {Promise<string>} the phase's kind
 */
const phaseNow = async (page) =>
  page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.skier.phase().kind,
  );

/**
 * How many of a deck layer's items the simulator draws now: the standing guest's figure in "ski-skier", and the skis on its feet in "ski-skis", none while it holds them upright beside it.
 * @param {Page} page - the app page
 * @param {string} id - the layer
 * @returns {Promise<number>} the count
 */
const drawnOf = async (page, id) =>
  page.evaluate((layerId) => {
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    const { _controls: controls } =
      /** @type {{_controls: {_props?: {layers: {id: string, props: {data: unknown[]}}[]}}[]}} */
      (/** @type {unknown} */ (map));
    return controls
      .map((control) => control._props)
      .filter((props) => props !== undefined)
      .flatMap((props) => props.layers)
      .filter((layer) => layer.id === layerId)
      .reduce((sum, layer) => sum + layer.props.data.length, 0);
  }, id);

/**
 * The camera's point and the guest in every frame for a while.
 * @param {Page} page - the app page
 * @param {number} ms - how long
 * @returns {Promise<{eye: [number, number, number] | null, guest: import("../../../docs/js/ski.mjs").Along | null}[]>} the frames
 */
const eyeAndGuest = async (page, ms) =>
  page.evaluate(async (wait) => {
    const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
    /** @type {{eye: [number, number, number] | null, guest: import("../../../docs/js/ski.mjs").Along | null}[]} */
    const frames = [];
    const end = performance.now() + wait;
    await new Promise((resolve) => {
      const record = () => {
        const { eye, guest } = harnessApp.skier.riding();
        frames.push({ eye, guest });
        const isOver = performance.now() >= end;
        if (isOver) {
          resolve(frames);
        } else if (!isOver) {
          requestAnimationFrame(record);
        } else {
          throw new Error("unreachable: the time is over or not");
        }
      };
      record();
    });
    return frames;
  }, ms);

/**
 * How high the guest stands above the terrain under it.
 * @param {Page} page - the app page
 * @returns {Promise<number>} m
 */
const aboveSnow = async (page) =>
  page.evaluate(() => {
    const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
    const [lng, lat, z] = harnessApp.skier.skier().at;
    const ground = harnessApp.view.map.queryTerrainElevation({ lng, lat });
    if (ground === null) {
      throw new Error("the terrain under the guest is loaded");
    } else if (typeof ground === "number") {
      return z - ground;
    } else {
      throw new Error("unreachable: the terrain under the guest is loaded or not");
    }
  });

/**
 * Start the skier on a phone at the first lift's bottom station, the station in the middle of the map, by a tap, and wait until its scene has loaded.
 * @param {Page} page - the app page
 * @returns {Promise<{name: string, lon: number, lat: number}>} the lift's name and its bottom's position
 */
const startOnPhone = async (page) => {
  const bottom = await liftBottom(page);
  await viewAndSettle(page, { center: [bottom.lon, bottom.lat], zoom: START_ZOOM, pitch: 0, bearing: 0 });
  await enterMode(page, "🏂 Ski");
  const scenes = await sceneCount(page);
  const station = await project(page, bottom.lon, bottom.lat);
  await act(page, async () => page.touchscreen.tap(station.x, station.y));
  await waitScenes(page, scenes + 1);
  await waitCameraRest(page);
  return bottom;
};

/**
 * Whether two boxes on the page overlap.
 * @param {{x: number, y: number, width: number, height: number}} a - one box
 * @param {{x: number, y: number, width: number, height: number}} b - the other
 * @returns {boolean} true where they overlap
 */
const overlaps = (a, b) => a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

/**
 * Expect the guest's feet and the middle of the part of the view the camera frames it in to lie on the screen clear of every panel and every on-screen control.
 * @param {Page} page - the app page
 */
const expectGuestClear = async (page) => {
  const { guest, middle } = await guestInView(page);
  const screen = present(page.viewportSize(), "the screen");
  for (const point of [guest, middle]) {
    expect(point.x).toBeGreaterThan(0);
    expect(point.x).toBeLessThan(screen.width);
    expect(point.y).toBeGreaterThan(0);
    expect(point.y).toBeLessThan(screen.height);
    for (const cover of ["#panel", "#sidebar", ".ski-pad", ".ski-speed"]) {
      const box = present(await page.locator(cover).boundingBox(), cover);
      expect(overlaps(box, { ...point, width: 1, height: 1 }), `${cover} covers the guest or its view's middle`).toBe(
        false,
      );
    }
  }
};

/**
 * Record whether every menu the page is asked to open is refused, from now on.
 * @param {Page} page - the app page
 */
const recordMenus = async (page) => {
  await page.evaluate(() => {
    /** @type {boolean[]} */
    const menus = [];
    Object.assign(globalThis, { harnessMenus: menus });
    addEventListener("contextmenu", (event) => {
      menus.push(event.defaultPrevented);
    });
  });
};

/**
 * Hold a finger on a control past a long press, the touch screen's own gesture that selects the text under the finger and opens the browser's menu where a page lets it.
 * @param {Page} page - the app page
 * @param {{cdp: Cdp, selector: string}} hold - the page's DevTools session and the control
 */
const longPress = async (page, { cdp, selector }) => {
  await cdp.send("Input.synthesizeTapGesture", {
    ...(await middleOf(page, selector)),
    duration: LONG_PRESS_MS,
    tapCount: 1,
    gestureSourceType: "touch",
  });
  await pause(page, TAP_GAP_MS);
};

/**
 * Expect a long press to have selected no text and every menu it asked for to have been refused.
 * @param {Page} page - the app page
 */
const expectNothingSelected = async (page) => {
  const held = await page.evaluate(() => ({
    selected: String(getSelection()),
    menus: /** @type {typeof globalThis & {harnessMenus: boolean[]}} */ (globalThis).harnessMenus,
  }));
  expect(held.selected).toBe("");
  expect(held.menus.length).toBeGreaterThan(0);
  expect(held.menus.every(Boolean)).toBe(true);
};

test.describe("on a phone held upright", () => {
  test.use(PHONE);

  test("every control fits the screen clear of the panels, the ski card stands under the menu clear of the guest and its view's middle, open or folded as narrow as its head, and a finger holding an arrow turns the skier without selecting text or opening a menu", async ({
    page,
  }) => {
    const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
    await searchAndLoad(page, GRUENTEN);
    await startOnPhone(page);
    await expect(page.locator(".ski-pad")).toBeVisible();
    // Regression: the credits and the controls reached past an upright phone's screen, which shrank the page to show them.
    expect(await pageShown(page)).toEqual({ scale: 1, wider: 0, taller: 0 });
    // Regression: the card sat over the controls; no panel covers them, and the open menu and the card share the room left.
    for (const panel of ["#panel", "#sidebar"]) {
      const panelBox = present(await page.locator(panel).boundingBox(), panel);
      for (const control of [".ski-pad", ".ski-speed", "#ski-boards"]) {
        const box = present(await page.locator(control).boundingBox(), control);
        expect(overlaps(panelBox, box), `${panel} covers ${control}`).toBe(false);
      }
    }
    // Regression (owner): the card, even folded, hid the guest below the view's middle; it stands at the top under the menu, open or folded, with the menu open or folded.
    const card = page.locator("#panel");
    const open = present(await card.boundingBox(), "the open card");
    for (const triangle of [".ski-fold", "#fold", ".ski-fold", "#fold"]) {
      const [menuBox, cardBox] = [
        present(await page.locator("#sidebar").boundingBox(), "the menu"),
        present(await card.boundingBox(), "the card"),
      ];
      expect(cardBox.y).toBeGreaterThanOrEqual(menuBox.y + menuBox.height);
      await expectGuestClear(page);
      await page.locator(triangle).tap();
    }
    // Regression (owner): folded, the card filled the width of an upright phone; it is as narrow as its head, as the folded menu is.
    await page.locator(".ski-fold").tap();
    const widths = await headWidths(page, "#panel-body .panel-head");
    expect(Math.abs(widths.head - widths.content)).toBeLessThan(HEAD_FIT_PX);
    expect(present(await card.boundingBox(), "the folded card").width).toBeLessThan(open.width);
    await expectGuestClear(page);
    // Regression: holding an arrow selected its glyph and opened the browser's copy and search menu.
    await recordMenus(page);
    const before = await skierNow(page);
    const cdp = await page.context().newCDPSession(page);
    await longPress(page, { cdp, selector: ".ski-left" });
    expect((await skierNow(page)).heading).toBeLessThan(before.heading - HELD_TURN_DEG);
    await expectNothingSelected(page);
    await expectHealthy(page, errors);
  });

  test("two fingers spreading apart zoom the view in towards the skier, never the page, and every entry starts at the middle zoom", async ({
    page,
  }) => {
    const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
    await searchAndLoad(page, GRUENTEN);
    await startOnPhone(page);
    const entered = await eyeGap(page);
    const cdp = await page.context().newCDPSession(page);
    // The fingers land on the open view between the card under the menu and the arrows below.
    const [card, arrows] = [
      present(await page.locator("#panel").boundingBox(), "the card"),
      present(await page.locator(".ski-pad").boundingBox(), "the arrows"),
    ];
    const screen = present(page.viewportSize(), "the screen");
    await pinch(cdp, { at: { x: screen.width / 2, y: (card.y + card.height + arrows.y) / 2 }, spreads: SPREADING });
    await pause(page, HOLD_MS);
    expect(await eyeGap(page)).toBeLessThan(entered);
    // Regression: a pinch zoomed the whole page instead of the view, on the map and on a panel alike.
    await pinch(cdp, { at: await middleOf(page, "#panel"), spreads: SPREADING });
    await pause(page, HOLD_MS);
    expect(await pageShown(page)).toEqual({ scale: 1, wider: 0, taller: 0 });
    await enterMode(page, "🏂 Ski");
    await startOnPhone(page);
    expect(Math.abs((await eyeGap(page)) - entered)).toBeLessThan(SAME_ZOOM_M);
    await expectHealthy(page, errors);
  });

  test("the Fly switch at the bottom of the ski card lifts the guest into a flight and lets it fall back to the snow, shows whether it flies, is flipped by a double press of the space bar even while it has the focus, and folds away with the card", async ({
    page,
  }) => {
    const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
    await searchAndLoad(page, GRUENTEN);
    await startOnPhone(page);
    // Regression (owner): a fly button over the view flew the guest; the Fly switch in the card does, by the double press's own toggle.
    const fly = page.getByRole("switch", { name: "Fly" });
    await expect(fly).not.toBeChecked();
    await fly.tap();
    await expect.poll(async () => phaseNow(page)).toBe("flying");
    await expect(fly).toBeChecked();
    await expect(page.locator("#panel-body")).toContainText("Flying");
    // The switch keeps the focus, and a double press of the space bar still ends the flight, once, and turns it off.
    await page.keyboard.press("Space");
    await page.keyboard.press("Space");
    await expect.poll(async () => phaseNow(page)).toBe("skiing");
    await pause(page, HOLD_MS);
    expect(await phaseNow(page)).toBe("skiing");
    await expect(fly).not.toBeChecked();
    await fly.tap();
    await expect.poll(async () => phaseNow(page)).toBe("flying");
    await fly.tap();
    await expect.poll(async () => phaseNow(page)).toBe("skiing");
    await expect(fly).not.toBeChecked();
    // Folded, the card shows no switch over the view.
    await page.locator(".ski-fold").tap();
    await expect(fly).toBeHidden();
    await expectHealthy(page, errors);
  });
});

test.describe("on a phone held sideways", () => {
  test.use(PHONE_SIDEWAYS);

  test("zooming out moves the camera away from the guest, which keeps its true size at every zoom, as upright, clear of every panel and control", async ({
    page,
  }) => {
    const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
    await searchAndLoad(page, GRUENTEN);
    await startOnPhone(page);
    expect(await figureSize(page)).toEqual([1, 1, 1]);
    await expectGuestClear(page);
    // Regression (owner): held sideways, zooming out made the guest bigger, as it was drawn at least a fixed number of pixels tall on a screen less tall.
    const entered = await eyeGap(page);
    const cdp = await page.context().newCDPSession(page);
    // The fingers land on the open view below the menu and the card and above the speed slider.
    const [menu, card, speed] = [
      present(await page.locator("#sidebar").boundingBox(), "the menu"),
      present(await page.locator("#panel").boundingBox(), "the card"),
      present(await page.locator(".ski-speed").boundingBox(), "the speed slider"),
    ];
    const screen = present(page.viewportSize(), "the screen");
    const free = {
      x: screen.width / 2,
      y: (Math.max(menu.y + menu.height, card.y + card.height) + speed.y) / 2,
    };
    await pinch(cdp, { at: free, spreads: CLOSING });
    await pause(page, HOLD_MS);
    const closed = await eyeGap(page);
    expect(closed).toBeGreaterThan(entered);
    expect(await figureSize(page)).toEqual([1, 1, 1]);
    await page.mouse.move(free.x, free.y);
    await page.mouse.wheel(0, WHEEL_OUT_PX);
    await pause(page, HOLD_MS);
    expect(await eyeGap(page)).toBeGreaterThan(closed);
    expect(await figureSize(page)).toEqual([1, 1, 1]);
    await expectGuestClear(page);
    await expectHealthy(page, errors);
  });
});

test("a double press of the space bar lifts the guest into a flight, holding its skis as in a gondola in its usual view, and turns the Fly switch on, the keys fly it over the snow, and another drops it to the snow at the speed of a fall and turns the switch off", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await startAtLiftBottom(page);
  expect(await drawnOf(page, "ski-skier")).toBe(1);
  expect(await drawnOf(page, "ski-skis")).toBe(1);
  await page.keyboard.press("Space");
  await page.keyboard.press("Space");
  // Regression: the guest jumped up to its flight while the camera eased after it, so for a second the view showed the snow without the guest; it rises smoothly, its camera following it in every frame.
  const frames = await eyeAndGuest(page, LIFT_OFF_MS);
  expect(await phaseNow(page)).toBe("flying");
  const gaps = frames.flatMap(({ eye, guest }) =>
    [eye]
      .filter((point) => point !== null)
      .flatMap((point) =>
        [guest]
          .filter((where) => where !== null)
          .map((where) => Math.hypot(distanceBetween(point, where.at), point[2] - where.at[2])),
      ),
  );
  expect(gaps.length).toBeGreaterThan(0);
  expect(Math.max(...gaps)).toBeLessThan(EYE_NEAR_M);
  expect(await cameraClearance(page)).toBeGreaterThan(CAMERA_RISEN_M);
  await expect(page.locator("#panel-body")).toContainText("Flying");
  const fly = page.getByRole("switch", { name: "Fly" });
  await expect(fly).toBeChecked();
  await expect(fly).toBeEnabled();
  // Regression: a flight hid the guest; it stays in its third-person view, its skis held upright beside it.
  expect(await drawnOf(page, "ski-skier")).toBe(1);
  expect(await drawnOf(page, "ski-skis")).toBe(0);
  await expect.poll(async () => aboveSnow(page)).toBeGreaterThan(LIFTED_M);
  // Forward flies the guest on along its heading, never below the snow.
  const lifted = await skierNow(page);
  await holdKey(page, "KeyW");
  const flown = await skierNow(page);
  expect(distanceBetween(lifted.at, flown.at)).toBeGreaterThan(FLOWN_M);
  expect(await aboveSnow(page)).toBeGreaterThanOrEqual(0);
  // The same double press ends the flight: the guest stands below the camera and falls to the snow, where it skis on.
  await page.keyboard.press("Space");
  await page.keyboard.press("Space");
  await expect.poll(async () => phaseNow(page)).toBe("falling");
  // Falling, a flight can start again, so the switch stays offered.
  await expect(fly).not.toBeChecked();
  await expect(fly).toBeEnabled();
  expect(await drawnOf(page, "ski-skier")).toBe(1);
  await expect.poll(async () => phaseNow(page)).toBe("skiing");
  await expect.poll(async () => drawnOf(page, "ski-skis")).toBe(1);
  const landed = await skierNow(page);
  expect(distanceBetween(landed.at, flown.at)).toBeLessThan(1);
  await expectHealthy(page, errors);
});

// Sölden's ski tunnel between the Rettenbach and Tiefenbach glaciers, which the guest passes through as it boards a lift; after passing it stands this near the tunnel's length from where it started, m, and, set off at rest a moment ago, glides on down the run slower than this, m/s.
const SOELDEN = "Sölden";
const TUNNEL_OFFER = "Tunnel to the other portal";
const PASSED_NEAR_M = 80;
const JUST_OFF_M_S = 2;

test("a guest at a tunnel's portal passes through by its button or number key, as a lift is boarded, to the other portal", async ({
  page,
}) => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
  test.setTimeout(900_000);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: LOCAL_HF });
  await loadRow(page, localRow(SOELDEN));
  const state = await appState(page);
  const slope = found(
    state.slopes.find((candidate) => candidate.stats.tunnel !== null),
    "Sölden's slope through its ski tunnel",
  );
  expect(slope.class).toBe("blue");
  expect(slope.earthwork).toBeNull();
  const [lon, lat] = itemAt(slope.coords, 0);
  await enterMode(page, "🏂 Ski");
  await act(page, async () => clickAt(page, await project(page, lon, lat)));
  await waitCameraRest(page);
  const buttons = page.locator("#ski-boards button");
  await expect(buttons.filter({ hasText: TUNNEL_OFFER })).toHaveCount(1);
  const before = await skierNow(page);
  const index = (await buttons.allTextContents()).findIndex((text) => text.includes(TUNNEL_OFFER));
  await page.keyboard.press(`Digit${String(index + 1)}`);
  await expect(buttons.filter({ hasText: TUNNEL_OFFER })).toHaveCount(1);
  const after = await skierNow(page);
  const passed = distanceBetween(before.at, after.at);
  expect(Math.abs(passed - present(slope.stats.tunnel, "the tunnel's length"))).toBeLessThan(PASSED_NEAR_M);
  expect(after.velocity).toBeLessThan(JUST_OFF_M_S);
  // Regression: the guest came out facing along the tunnel's axis and skied straight on off the run where it turns at the portal; it arrives on the run's own snow past the portal, facing down the run, and skis on along it.
  const panel = page.locator("#panel-body");
  await expect(panel).toContainText(`Skiing ${slope.name}`);
  await pause(page, HOLD_MS);
  await expect(panel).toContainText(`Skiing ${slope.name}`);
  await expect(panel).not.toContainText("Off-piste");
  await expectHealthy(page, errors);
});
