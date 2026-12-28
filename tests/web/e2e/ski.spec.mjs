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
  lasso,
  loadRow,
  localRow,
  openApp,
  project,
  searchAndLoad,
  viewAndSettle,
  waitCameraRest,
  waitNamed,
} from "./helpers.mjs";
import { expect, test } from "@playwright/test";
import { itemAt, present } from "../../../docs/js/strict.mjs";
import { LIFT_NAME } from "../../../docs/js/planner.mjs";
import { carrierAt, carrierPlaces, distanceBetween, metresBetween, pointAt, turn } from "../../../docs/js/ski.mjs";
import { HALL_M, hallRoofAt, tramWaitM } from "../../../docs/js/meshes.mjs";
import { SPEEDS } from "../../../docs/js/skier.mjs";

/**
 * @typedef {import("@playwright/test").Page} Page
 */

// Long enough for the camera to fly to the skier and every simulator layer to join.
const SKIING_MS = 4000;
// After leaving, the map's centre lies this near the skier's last place, m.
const LEFT_NEAR_M = 1;
// A key is held this long, ms.
const HOLD_MS = 1000;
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
 * Start the skier at the first lift's bottom station.
 * @param {Page} page - the app page
 * @returns {Promise<{name: string, lon: number, lat: number}>} the lift's name and its bottom's position
 */
const startAtLiftBottom = async (page) => {
  await enterMode(page, "🏂 Ski");
  const bottom = await liftBottom(page);
  await act(page, async () => clickAt(page, await project(page, bottom.lon, bottom.lat)));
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
  await holdKey(page, "KeyW");
  const pushed = await skierNow(page);
  expect(pushed.velocity).toBeGreaterThan(0);
  expect(pushed.heading).toBe(left.heading);
  await holdKey(page, "ArrowDown");
  await holdKey(page, "KeyS");
  expect((await skierNow(page)).velocity).toBe(0);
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

// The Ischgl aerial tram the shuttle boarding is tested on, from the local data build; the simulator runs at its fastest while the guest waits and rides, the ride is read this often, ms, and a guest in its cabin or waiting behind it stands this near the cabin's floor or its waiting place in plan, m.
const ISCHGL = "Ischgl/Samnaun – Silvretta Arena";
const TRAM = "Piz Val Grondabahn";
const FASTEST = "×10";
const RIDE_POLL_MS = 100;
const IN_CABIN_M = 0.5;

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
      expect(Math.abs(dock - tramWaitM(lift.seats))).toBeLessThan(IN_CABIN_M);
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
  const bottom = found(
    state.nodes.find((node) => node.id === tram.bottom),
    "the tram's bottom",
  );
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

// The speed slider's paused stop and its real time; a drag across a quarter of the map turns the ride view, from out beside the rope, by more than this, degrees; a signpost's foot stands this near the snow drawn under it, m.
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

/**
 * Hold the planner's naming requests back in the page until the test sends them on, so a state with placeholders stays shown.
 */
function holdNaming() {
  const harness =
    /** @type {typeof globalThis & HarnessGlobals} */
    (globalThis);
  /** @type {(() => void)[]} */
  const held = [];
  harness.harnessReleaseNaming = () => {
    for (const send of held.splice(0)) {
      send();
    }
  };
  /**
   * A worker that holds back every message asking for names.
   */
  class HoldingWorker extends Worker {
    /**
     * Post a message to the worker, or hold it back when it asks for names.
     * @override
     * @param {unknown} message - the message
     * @param {Transferable[] | StructuredSerializeOptions} [transfer] - what it transfers
     */
    postMessage(message, transfer) {
      const isNaming =
        typeof message === "object" && message !== null && "method" in message && message.method === "name_objects";
      if (isNaming) {
        held.push(() => {
          this.pass(message, transfer);
        });
      } else if (!isNaming) {
        this.pass(message, transfer);
      } else {
        throw new Error("unreachable: a message asks for names or not");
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

// Regression: the background naming after an accept arrived as a state of the same version, so the simulator kept its signs and panel on the placeholder names.
test("a guest riding a lift accepted moments ago reads the names the planner gives it after the accept, without starting again", async ({
  page,
}) => {
  await page.addInitScript(holdNaming);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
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
    (globalThis).harnessReleaseNaming();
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
    `${String(frames.length)} frames riding the 100,000 pph chairlift: median ${itemAt(frames, Math.floor(frames.length / 2)).toFixed(1)} ms, longest ${longest.toFixed(1)} ms`,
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

test.describe("on a touch screen", () => {
  test.use({ hasTouch: true });

  test("two fingers spreading apart zoom the view in towards the skier", async ({ page }) => {
    const { errors } = await openApp(page, {
      overrides: {},
      hfRoot: FIXTURE_HF,
    });
    await searchAndLoad(page, GRUENTEN);
    await startAtLiftBottom(page);
    const before = itemAt(await cameraView(page), 2);
    const box = present(await page.locator("#map canvas").first().boundingBox(), "the map's canvas");
    const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
    const cdp = await page.context().newCDPSession(page);
    /**
     * Two fingers either side of the middle of the map, this far from it.
     * @param {number} spread - px
     * @returns {{x: number, y: number, id: number}[]} the touch points
     */
    const fingers = (spread) => [
      { x: x - spread, y, id: 1 },
      { x: x + spread, y, id: 2 },
    ];
    await cdp.send("Input.dispatchTouchEvent", {
      type: "touchStart",
      touchPoints: fingers(40),
    });
    for (const spread of [60, 90, 120, 160]) {
      await cdp.send("Input.dispatchTouchEvent", {
        type: "touchMove",
        touchPoints: fingers(spread),
      });
    }
    await cdp.send("Input.dispatchTouchEvent", {
      type: "touchEnd",
      touchPoints: [],
    });
    await pause(page, HOLD_MS);
    expect(itemAt(await cameraView(page), 2)).toBeGreaterThan(before);
    await expectHealthy(page, errors);
  });
});
