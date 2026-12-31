// End-to-end flows of the user guide with real mouse input against routed fixtures (needs the cached DEM file).
import { FIXTURE_HF, HAS_DEM, TILE_PATTERN } from "./routes.mjs";
import {
  GRUENTEN,
  PLACEHOLDER,
  ZUGSPITZE,
  act,
  appState,
  clickAt,
  closeLassoTool,
  dialogCount,
  doneCount,
  enterMode,
  expectHealthy,
  holdPlanner,
  holdablePlanner,
  isOnScreen,
  lasso,
  lassoBox,
  openApp,
  project,
  releaseHeld,
  screenBox,
  searchAndLoad,
  waitCameraRest,
  waitNamed,
  waitSettled,
  summaryText,
  viewAndSettle,
  viewport,
} from "./helpers.mjs";
import { defined, itemAt, present } from "../../../docs/js/strict.mjs";
import { DESIGN_KEY } from "../../../docs/js/store.mjs";
import { expect, test } from "@playwright/test";
import {
  CLASS_CHOICES,
  COLOUR_EMOJI,
  LIFT_EMOJI,
  LIFT_NAME,
  ROUTE_FLOAT_M,
  ROUTE_MIN_PX,
  ROUTE_WIDTH_M,
  lookup,
} from "../../../docs/js/planner.mjs";
import { SIDES, grownMosaic, mosaicBounds, sampledBox, terrainEdges } from "../../../docs/js/eurodem.mjs";
import { isBrowsable, routeCount } from "../../../docs/js/state.mjs";
import { readFileSync, writeFileSync } from "node:fs";
import { ROUTE_CAPS, shownRoute } from "../../../docs/js/ui/panel.mjs";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {import("./helpers.mjs").AreaFile} AreaFile
 * @typedef {import("./helpers.mjs").Dialogs} Dialogs
 */

const ACTION_MS = 240_000;
// Screen pixels below the edge of the terrain seen obliquely that the filtering of the drape blends, and the step of the column below them where a wall would hang.
const EDGE_BLEND_PX = 3;
const WALL_STEP_PX = 4;
const SHA_DIGITS = 40;
// West, south, east and north of the south-west corner of the Zugspitze's loaded terrain, inside it and over 1 km from every line of the Zugspitze.
/** @type {[number, number, number, number]} */
const EMPTY_CORNER = [10.9, 47.355, 10.92, 47.375];

// The flows need the cached DEM; without it every test fails instead of passing silently.
test.beforeEach(() => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
});

/**
 * The capacity the browser keeps for a lift in its design, the Save file's: null where none is published or set.
 * @param {Page} page - the app page
 * @param {string} id - the lift
 * @returns {Promise<number | null>} its kept capacity, persons per hour
 */
const keptCapacity = async (page, id) => {
  const text = await page.evaluate((key) => localStorage.getItem(key), DESIGN_KEY);
  /** @type {unknown} */
  const parsed = JSON.parse(present(text, "the kept design"));
  const design = /** @type {{lifts: Record<string, {capacity: number | null} | undefined>}} */ (parsed);
  return defined(design.lifts[id], `the kept design holds no lift ${id}`).capacity;
};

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
 * Order strings by their UTF-16 code units, as the default sort does.
 * @param {string} left - one string
 * @param {string} right - the other
 * @returns {number} negative, zero or positive
 */
const byCodeUnits = (left, right) => Number(left > right) - Number(left < right);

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
 * The slope with this id.
 * @param {PlannerState} state - the planner state
 * @param {string | null} id - the slope's id
 * @returns {PlannerSlope} the slope
 * @throws {Error} when the state holds no such slope
 */
const slopeById = (state, id) => {
  const slope = state.slopes.find((candidate) => candidate.id === id);
  if (slope === undefined) {
    throw new Error(`no slope ${String(id)}`);
  } else if (slope !== undefined) {
    return slope;
  } else {
    throw new Error("unreachable: the slope exists or not");
  }
};

/**
 * Select a slope at the middle of its line and check that its details, under the heading that names its difficulty, repeat it in no row, and set another difficulty through its edit; the slope keeps exactly the chosen one, then the panel closes.
 * @param {Page} page - the app page
 * @param {PlannerSlope} slope - the slope
 */
async function editDifficulty(page, slope) {
  const [lon, lat] = itemAt(slope.coords, Math.floor(slope.coords.length / 2));
  await act(page, async () => clickAt(page, await project(page, lon, lat)));
  await expect(page.locator("#panel")).toContainText("⛷️ Slope");
  // Regression (owner): the details repeated the difficulty the heading names in a Difficulty row; they hold none.
  await expect(page.locator("#panel-body table.stats")).toContainText("Steepest section");
  await expect(page.locator("#panel-body table.stats")).not.toContainText(/Difficulty|as mapped|from the terrain/u);
  const selected = slopeById(await appState(page), await selectedId(page));
  const choice = CLASS_CHOICES.find(([value]) => value !== selected.class);
  if (choice === undefined) {
    throw new Error("the difficulty table has a single class");
  } else if (choice !== undefined) {
    await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
    await page.locator(".edit-difficulty").selectOption(choice[0]);
    await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
    const edited = slopeById(await appState(page), selected.id);
    expect(edited.class).toBe(choice[0]);
    expect(edited.name).toBe(selected.name);
    await expect(page.locator("#panel")).toContainText(choice[1]);
    await act(page, async () => page.getByRole("button", { name: "✖️ Close" }).click());
  } else {
    throw new Error("unreachable: the difficulty table has another class or not");
  }
}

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
  } else if (lift !== undefined) {
    return lift;
  } else {
    throw new Error("unreachable: the lift exists or not");
  }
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
  } else if (node !== undefined) {
    return node;
  } else {
    throw new Error("unreachable: the node exists or not");
  }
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
  } else if (junction !== undefined) {
    return junction;
  } else {
    throw new Error("unreachable: the state has a junction or not");
  }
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
 * Check that a sketch along a mapped run made exactly one slope: a run skiers ride is feasible, so a refusal here is a failure, never an accepted outcome.
 * @param {Page} page - the app page
 * @param {number} before - the number of slopes before the sketch
 */
async function expectSlope(page, before) {
  await expect(page.locator(".refusal")).toHaveCount(0);
  expect((await appState(page)).slopes).toHaveLength(before + 1);
}

/**
 * The type, and its button, a lift of this type changes into.
 * @param {string} type - the lift's type
 * @returns {{type: string, button: string}} the other type and its button label
 */
const otherType = (type) => {
  const isGondola = type === "gondola";
  const isOther = !isGondola;
  if (isGondola) {
    return { type: "chairlift", button: "Chairlift" };
  } else if (isOther) {
    return { type: "gondola", button: "Gondola" };
  } else {
    throw new Error("unreachable: a type is the gondola or not");
  }
};

/**
 * Check that a type change between two types the stations were placed with gave the new type and kept the lift's name: both types are feasible there, so a refusal is a failure.
 * @param {Page} page - the app page
 * @param {PlannerLift} changed - the lift after the change
 * @param {PlannerLift} lift - the lift before the change
 * @param {string} type - the new type
 */
async function expectTypeChanged(page, changed, lift, type) {
  await expect(page.locator(".refusal")).toHaveCount(0);
  expect(changed.type).toBe(type);
  expect(changed.name).toBe(lift.name);
}

/**
 * The question a lift-type button asks before it changes a built lift's type.
 * @param {PlannerLift} lift - the lift
 * @param {string} button - the label of the new type's button, its type's name
 * @returns {string} the question
 */
const typeQuestion = (lift, button) =>
  `Change the lift type of ${lift.name} from ${lookup(LIFT_NAME, lift.type, "lift type")} to ${button}?`;

/**
 * Change the selected lift into the other type with its lift-type button, which asks first and changes it once confirmed.
 * @param {Page} page - the app page
 * @param {PlannerLift} lift - the selected lift
 * @param {Dialogs} dialogs - the page's confirmation dialogs
 * @returns {Promise<PlannerLift>} the lift before the change
 */
async function changeType(page, lift, dialogs) {
  const other = otherType(lift.type);
  await act(page, async () => page.getByRole("button", { name: other.button }).click());
  expect(dialogs.asked.at(-1)).toBe(typeQuestion(lift, other.button));
  await expectTypeChanged(page, liftById(await appState(page), lift.id), lift, other.type);
  return lift;
}

/**
 * Check the confirmation of a type change: the selected lift's own type button asks nothing and opens its tool, as with no lift selected, which a second press leaves; another type's button asks first, and declining changes nothing.
 * @param {Page} page - the app page
 * @param {{selected: string | null, near: [number, number], dialogs: Dialogs}} asking - the selected lift, a point of its line that selects it again, and the page's confirmation dialogs
 * @returns {Promise<PlannerLift>} the lift selected again, unchanged
 */
async function expectTypeAsked(page, { selected, near, dialogs }) {
  const asked = dialogs.asked.length;
  const ownType = page.getByRole("button", {
    name: lookup(LIFT_NAME, liftById(await appState(page), selected).type, "lift type"),
  });
  await act(page, async () => ownType.click());
  await act(page, async () => ownType.click());
  expect(dialogs.asked).toHaveLength(asked);
  await act(page, async () => clickAt(page, await project(page, ...near)));
  const unchanged = await appState(page);
  const own = liftById(
    unchanged,
    await page.evaluate(
      () =>
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.selectedId,
    ),
  );
  dialogs.declineNext = true;
  await page.getByRole("button", { name: otherType(own.type).button }).click();
  await expect.poll(() => dialogs.declineNext).toBe(false);
  expect(dialogs.asked).toHaveLength(asked + 1);
  expect(await appState(page)).toEqual(unchanged);
  return own;
}

/**
 * Check a lift's capacity edit after its capacity was set to 1500 persons per hour and its name to Testbahn: the details show the plain capacity its carriers deliver, how far apart they run in whole metres and the line speed, the field takes no capacity above the greatest of its type, and a type change to an aerial tram beneath the open edit leaves no capacity field, as a tram's capacity follows from its length.
 * @param {Page} page - the app page
 * @param {PlannerLift} edited - the selected lift with its set capacity
 */
async function expectCapacityEdit(page, edited) {
  // Regression: the edit showed a set capacity the details did not; the details show the capacity the carriers deliver.
  // Regression: the details named where the capacity came from ("typical for its type"); they show plain values only.
  await expect(page.locator("#panel-body")).toContainText("1500 p/h");
  await expect(page.locator("#panel-body")).not.toContainText(/typical|estimated|published or set|set by you/u);
  const spacing = present(edited.stats.carrier_spacing, "the carrier spacing");
  await expect(page.locator("#panel-body")).toContainText(
    `${String(edited.stats.persons)} persons each, ${String(spacing)} m apart`,
  );
  await expect(page.locator("#panel-body")).toContainText(`${String(edited.stats.line_speed)} m/s`);
  const { greatest } = present(edited.capacity_range, "the capacity range");
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await page.locator(".edit-capacity").fill(String(greatest * 10));
  await expect(page.locator(".edit-capacity")).toHaveValue(String(greatest));
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  expect(liftById(await appState(page), edited.id).stats.capacity).toBe(greatest);
  // Regression: an open edit kept the values it opened with; it shows the lift as it is now, also after a type change beneath it.
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await expect(page.locator(".edit-capacity")).toHaveCount(1);
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.aerial_tram }).click());
  const tram = liftById(await appState(page), edited.id);
  expect(tram.type).toBe("aerial_tram");
  expect(tram.capacity_range).toBeNull();
  await expect(page.locator(".edit-name")).toHaveValue("Testbahn");
  await expect(page.locator(".edit-capacity")).toHaveCount(0);
  await expect(page.locator("#panel-body")).toContainText(`two cabins of ${String(tram.stats.persons)} persons`);
}

/**
 * Everything a refused action leaves as it was: the whole planner state (design, proposals, undo depth, version), the mode and the selection.
 * @param {Page} page - the app page
 * @returns {Promise<{ state: PlannerState, mode: string | null, selectedId: string | null, selectedNodes: string[] }>} the snapshot
 */
const stableSnapshot = async (page) =>
  page.evaluate(() => {
    const { harnessApp } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis);
    return {
      state: harnessApp.state,
      mode: harnessApp.mode,
      selectedId: harnessApp.selectedId,
      selectedNodes: [...harnessApp.selectedNodes],
    };
  });

/**
 * The deck layer of the planned route as the map draws it: how many routes it holds, the colour and line style of the first, how far its line floats above the route's own coordinates, and the criteria the route wins.
 * @param {Page} page - the app page
 */
const routeLayer = async (page) =>
  page.evaluate(() => {
    /**
     * @typedef {{coords: number[][], criteria: import("../../../docs/js/protocol.mjs").Criterion[]}} DrawnRoute
     * @typedef {{data: DrawnRoute[], getColor: (r: DrawnRoute) => number[], getPath: (r: DrawnRoute) => number[][], getWidth: number, widthUnits: string, widthMinPixels: number, capRounded: boolean}} RouteProps
     */
    const { map } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view;
    // The deck overlay is one of the map's controls and keeps the layers it last drew in its props.
    const { _controls: controls } =
      /** @type {{_controls: {_props?: {layers: {id: string, props: RouteProps}[]}}[]}} */
      (/** @type {unknown} */ (map));
    const found = controls
      .map((control) => control._props)
      .filter((props) => props !== undefined)
      .flatMap((props) => props.layers)
      .find((candidate) => candidate.id === "route");
    if (found === undefined) {
      throw new Error("the map draws no route layer");
    } else if (found !== undefined) {
      const { props } = found;
      const [route] = props.data;
      if (route === undefined) {
        throw new Error("the route layer draws no route");
      } else if (route !== undefined) {
        const [first] = route.coords;
        const [lifted] = props.getPath(route);
        if (first === undefined || lifted === undefined) {
          throw new Error("the drawn route has no point");
        } else if (first !== undefined && lifted !== undefined) {
          return {
            count: props.data.length,
            colour: props.getColor(route),
            width: props.getWidth,
            units: props.widthUnits,
            minPx: props.widthMinPixels,
            capRounded: props.capRounded,
            float: Number(lifted[2]) - Number(first[2]),
            criteria: route.criteria,
          };
        } else {
          throw new Error("unreachable: the drawn route has a point or not");
        }
      } else {
        throw new Error("unreachable: the route layer draws a route or not");
      }
    } else {
      throw new Error("unreachable: the map draws the route layer or not");
    }
  });

/**
 * The route the panel shows, null while its cap holds none.
 * @param {Page} page - the app page
 * @returns {Promise<import("../../../docs/js/protocol.mjs").Route | null>} the route
 */
const shownRouteOf = async (page) => {
  const shown = await page.evaluate(() => {
    const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
    return { routes: harnessApp.routes, routeCap: harnessApp.routeCap, routeCriterion: harnessApp.routeCriterion };
  });
  const planned = /** @type {import("../../../docs/js/protocol.mjs").Routes} */ (
    /** @type {unknown} */ (present(shown.routes, "the planned routes"))
  );
  return shownRoute(/** @type {import("../../../docs/js/main.mjs").App} */ (/** @type {unknown} */ (shown)), planned);
};

/**
 * Plan the route down a blue slope from a junction, whose blue run differs from the one the harder caps take, and check the browse and cap buttons by the one rule of every control: ▶ offered while the shown cap holds more than one route, a cap's button while the cap holds a route; the enabled 🔵 then shows the other route.
 * @param {Page} page - the app page
 */
async function browseRoutes(page) {
  const state = await appState(page);
  // The one blue slope whose top is another slope's bottom, a junction from which the harder caps ski on another way.
  const blue = defined(
    state.slopes.find(
      (slope) =>
        slope.class === "blue" &&
        state.slopes.some((other) => itemAt(other.chain, -1)[0] === itemAt(slope.chain, 0)[0]),
    ),
    "a blue slope starting at another slope's bottom",
  );
  for (const [node] of [itemAt(blue.chain, 0), itemAt(blue.chain, -1)]) {
    const { lon, lat } = defined(
      state.nodes.find((candidate) => candidate.id === node),
      `the node ${node}`,
    );
    await act(page, async () => clickAt(page, await project(page, lon, lat)));
  }
  const { routes, routeCap } = await page.evaluate(() => {
    const { harnessApp } = /** @type {typeof globalThis & HarnessGlobals} */ (globalThis);
    return { routes: harnessApp.routes, routeCap: harnessApp.routeCap };
  });
  const planned = /** @type {import("../../../docs/js/protocol.mjs").Routes} */ (
    /** @type {unknown} */ (present(routes, "the planned routes"))
  );
  await expect(page.getByRole("button", { name: "▶" })).toBeEnabled({
    enabled: isBrowsable(routeCount(planned, routeCap)),
  });
  for (const cap of ROUTE_CAPS) {
    await expect(page.getByRole("button", { name: `max ${lookup(COLOUR_EMOJI, cap, "colour")}` })).toBeEnabled({
      enabled: routeCount(planned, cap) > 0,
    });
  }
  const before = await shownRouteOf(page);
  await act(page, async () => page.getByRole("button", { name: "max 🔵" }).click());
  const after = await shownRouteOf(page);
  expect(after).not.toBeNull();
  expect(after).not.toEqual(before);
}

/**
 * The ids of a state's slopes and lifts, sorted.
 * @param {PlannerState} state - the planner state
 * @returns {string[]} the ids
 */
const objectIds = (state) =>
  [...state.slopes.map((slope) => slope.id), ...state.lifts.map((lift) => lift.id)].toSorted((first, second) =>
    first.localeCompare(second),
  );

/**
 * The ids of a state's open proposals, in their order.
 * @param {PlannerState} state - the planner state
 * @returns {string[]} the ids
 */
const proposalIds = (state) => state.proposals.map((proposal) => proposal.id);

/**
 * Turn the camera down onto a corner of the terrain clear of every line, which leaves the shown proposal off the screen, then press 🎯 Centre in the head of the proposal card, beside its ✖️ Close as on a slope's or lift's card: the camera flies to the proposal, every point of its slopes and lifts on the screen and their middle in the part of the map between the menu and the card.
 * Regression (owner): a proposal lost among many could not be found again; its 🎯 Centre frames it by the very code that frames a slope or lift.
 * @param {Page} page - the app page
 */
async function expectProposalCentred(page) {
  const state = await appState(page);
  const shown = itemAt(
    state.proposals,
    await page.evaluate(() => /** @type {typeof globalThis & HarnessGlobals} */ (globalThis).harnessApp.proposal),
  );
  const points = [...shown.slopes.flatMap((slope) => slope.coords), ...shown.lifts.flatMap((lift) => lift.cable)];
  await viewAndSettle(page, { center: [EMPTY_CORNER[0], EMPTY_CORNER[1]], zoom: 17, pitch: 0, bearing: 0 });
  expect(isOnScreen(page, await screenBox(page, points))).toBe(false);
  const head = page.locator("#panel-body .panel-head");
  await expect(head.getByRole("button")).toHaveText(["🎯 Centre", "✖️ Close"]);
  await act(page, async () => head.getByRole("button", { name: "🎯 Centre" }).click());
  await waitCameraRest(page);
  const framed = await screenBox(page, points);
  const menu = present(await page.locator("#sidebar").boundingBox(), "the menu");
  const card = present(await page.locator("#panel").boundingBox(), "the card");
  expect(isOnScreen(page, framed)).toBe(true);
  const middle = (framed.left + framed.right) / 2;
  expect(middle).toBeGreaterThan(menu.x + menu.width);
  expect(middle).toBeLessThan(card.x);
}

/**
 * Accept the last proposal first and undo it, discard the last by 🗑️ Discard, then accept the shown one and leave the tool by ✖️ Close: the lasso is over open terrain an extension fills, so it must propose several.
 * Regressions (owner): ✅ Accept was disabled on a proposal built on another until that one was accepted, ✖️ Close in a lasso tool's card left its proposals open and did nothing, and discarding proposals asked first.
 * @param {Page} page - the app page
 * @param {PlannerState} state - the state after the lasso
 */
async function acceptAnyFirstThenClose(page, state) {
  await expect(page.locator(".refusal")).toHaveCount(0);
  expect(state.proposals.length).toBeGreaterThan(1);
  // ◀ on the first proposal shows the last one; the proposals it builds on are accepted with it.
  await act(page, async () => page.getByRole("button", { name: "◀" }).click());
  const last = itemAt(state.proposals, -1);
  await act(page, async () => page.getByRole("button", { name: "✅ Accept", exact: true }).click());
  // The accept answers with placeholders at once; the planner names the new objects right after, in the background.
  await waitNamed(page, 1);
  const one = await appState(page);
  expect(objectIds(one).length).toBeGreaterThan(objectIds(state).length);
  for (const id of [last.id, ...last.depends_on]) {
    expect(proposalIds(one)).not.toContain(id);
  }
  const names = [...one.slopes, ...one.lifts].map((object) => object.name);
  expect(names.filter((name) => PLACEHOLDER.test(name))).toEqual([]);
  // Undo reverts the whole acceptance, the proposals it built on included, and brings back the proposals open before it.
  await act(page, async () => page.getByRole("button", { name: "↩️ Undo" }).click());
  const undone = await appState(page);
  expect(objectIds(undone)).toEqual(objectIds(state));
  expect(proposalIds(undone)).toEqual(proposalIds(state));
  // 🗑️ Discard drops the proposal shown, the last, on which none builds, unasked, and changes no object; ◀ on the first shows the last.
  const shown = await page.evaluate(
    () => /** @type {typeof globalThis & HarnessGlobals} */ (globalThis).harnessApp.proposal,
  );
  for (let step = 0; step < (shown + 1) % state.proposals.length; step += 1) {
    await act(page, async () => page.getByRole("button", { name: "◀" }).click());
  }
  await act(page, async () => page.getByRole("button", { name: "🗑️ Discard", exact: true }).click());
  const discarded = await appState(page);
  expect(proposalIds(discarded)).toEqual(proposalIds(state).filter((id) => id !== last.id));
  expect(objectIds(discarded)).toEqual(objectIds(state));
  expect(await dialogCount(page)).toBe(0);
  await act(page, async () => page.getByRole("button", { name: "✅ Accept", exact: true }).click());
  expect(objectIds(await appState(page)).length).toBeGreaterThan(objectIds(state).length);
  // ✖️ Close leaves the tool and discards every proposal still open, unasked; no undo brings one back.
  await closeLassoTool(page);
  await act(page, async () => page.getByRole("button", { name: "↩️ Undo" }).click());
  const closed = await appState(page);
  expect(objectIds(closed)).toEqual(objectIds(state));
  expect(closed.proposals).toEqual([]);
  expect(await dialogCount(page)).toBe(0);
}

/**
 * One fuzzed input of a mode: a drag in the node editor, else a click, or a double-click as the last input.
 * @param {Page} page - the app page
 * @param {string} mode - the mode's button label
 * @param {{ k: number, point: ScreenPoint, rand: () => number }} input - the input's number, its point and the random source
 */
async function fuzzInput(page, mode, { k, point, rand }) {
  const isDrag = mode === "🔗 Node editor";
  const isLast = !isDrag && k === 5;
  const isClick = !isDrag && !isLast;
  if (isDrag) {
    await page.mouse.move(point.x, point.y);
    await page.mouse.down();
    await page.mouse.move(point.x + 30 * rand(), point.y + 30 * rand(), { steps: 4 });
    await page.mouse.up();
  } else if (isLast) {
    await page.mouse.dblclick(point.x, point.y);
  } else if (isClick) {
    await page.mouse.click(point.x, point.y);
  } else {
    throw new Error("unreachable: a fuzzed input is a drag, the last double-click or a click");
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
  // Regression: the mask that hides everything outside the loaded terrain hid the loaded terrain too.
  await expectTerrainShown(page);
  const loaded = await appState(page);
  expect(loaded.lifts.length).toBeGreaterThan(0);
  expect(loaded.slopes.length).toBeGreaterThan(0);
  await expect(page.locator("[data-summary]")).toContainText(`${loaded.lifts.length} lifts`);
  await enterMode(page, "⛷️ Slope");
  const run = longestSlope(loaded);
  for (const count of [2, 4, 8]) {
    const before = (await appState(page)).slopes.length;
    await sketch(page, run.coords, count);
    await expectSlope(page, before);
  }
  const before = (await appState(page)).slopes.length;
  await act(page, async () => page.getByRole("button", { name: "↩️ Undo" }).click());
  expect((await appState(page)).slopes).toHaveLength(before - 1);
  await expectHealthy(page, errors);
});

test("a lift of each type, a type change, an edit of difficulty, name and capacity, and delete", async ({ page }) => {
  const { errors, dialogs } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const run = longestSlope(await appState(page));
  await editDifficulty(page, run);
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
  // The lifts of every type share this line, so the click selects one of them; its panel shows its own type's emoji.
  const selected = await page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.selectedId,
  );
  // Regression (owner): every lift showed the gondola's 🚡; a lift's panel shows its own type's emoji.
  await expect(page.locator("#panel")).toContainText(
    `${lookup(LIFT_EMOJI, liftById(await appState(page), selected).type, "lift type")} Lift`,
  );
  const lift = await changeType(
    page,
    await expectTypeAsked(page, { selected, near: [nearLon, nearLat], dialogs }),
    dialogs,
  );
  // Regression: re-entering the derived capacity shown did not set it, since the form compared numbers.
  expect(await keptCapacity(page, lift.id)).toBeNull();
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  const shownCapacity = await page.locator(".edit-capacity").inputValue();
  await page.locator(".edit-capacity").fill(shownCapacity);
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  expect(await keptCapacity(page, lift.id)).toBe(Number(shownCapacity));
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  // An empty name offers no Apply.
  await page.locator(".edit-name").fill("");
  await expect(page.getByRole("button", { name: "✔️ Apply" })).toBeDisabled();
  await page.locator(".edit-name").fill("Testbahn");
  await page.locator(".edit-capacity").fill("1500");
  // Regression: a render by any other action threw the typed values away.
  await act(page, async () =>
    Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "💾 Save" }).click()]),
  );
  await expect(page.locator(".edit-name")).toHaveValue("Testbahn");
  await expect(page.locator(".edit-capacity")).toHaveValue("1500");
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  const edited = liftById(await appState(page), lift.id);
  expect(edited.name).toBe("Testbahn");
  expect(edited.stats.capacity).toBe(1500);
  expect(await keptCapacity(page, lift.id)).toBe(1500);
  await expectCapacityEdit(page, edited);
  // Deleting asks first: declining keeps the lift, confirming deletes it.
  dialogs.declineNext = true;
  await page.getByRole("button", { name: "🗑️ Delete" }).click();
  expect((await appState(page)).lifts.find((candidate) => candidate.id === lift.id)).toBeDefined();
  await act(page, async () => page.getByRole("button", { name: "🗑️ Delete" }).click());
  expect((await appState(page)).lifts.find((candidate) => candidate.id === lift.id)).toBeUndefined();
  await expect(page.locator("#panel-body")).not.toContainText("Testbahn");
  await expectHealthy(page, errors);
});

test("node editor: a drag re-routes linked slopes or detaches them, and 🔗 Merge is offered for any two selected nodes", async ({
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
  // Owner rule: 🔗 Merge is offered for any two or more nodes, a lift's two stations too, whose lift it then deletes; selecting them changes neither the design nor the selection.
  const lift = itemAt(moved.lifts, 0);
  const nodes = new Map(moved.nodes.map((node) => [node.id, node]));
  for (const id of [lift.bottom, lift.top]) {
    const node = nodeById(nodes, id);
    await act(page, async () => clickAt(page, await project(page, node.lon, node.lat)));
  }
  const selected = await stableSnapshot(page);
  expect(selected.selectedNodes.toSorted(byCodeUnits)).toEqual([lift.bottom, lift.top].toSorted(byCodeUnits));
  await expect(page.getByRole("button", { name: "🔗 Merge" })).toBeEnabled();
  await expect(page.getByRole("button", { name: "🗑️ Delete node(s)" })).toBeEnabled();
  expect(await stableSnapshot(page)).toEqual(selected);
  await expectHealthy(page, errors);
});

/**
 * A node at the bottom end of a slope that no other slope or lift ends at.
 * @param {PlannerState} state - the planner state
 * @returns {PlannerState["nodes"][number]} the node
 * @throws {Error} when the state has none
 */
const freeBottom = (state) => {
  const isBottom = (/** @type {PlannerState["nodes"][number]} */ node) =>
    state.slopes.some((slope) => {
      const [lon, lat] = itemAt(slope.coords, -1);
      return lon === node.lon && lat === node.lat;
    });
  const free = state.nodes.find((node) => !node.is_station && node.degree === 1 && isBottom(node));
  if (free === undefined) {
    throw new Error("the state has no free slope bottom");
  } else if (free !== undefined) {
    return free;
  } else {
    throw new Error("unreachable: the state has a free slope bottom or not");
  }
};

test("a node dropped beside another slope's line snaps onto it, which a new node splits there", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🔗 Node editor");
  const state = await appState(page);
  // A slope's free bottom end, dragged a short way down onto another slope's interior, so its slope can follow.
  const free = freeBottom(state);
  const gap = (/** @type {number[]} */ point) => Math.hypot(itemAt(point, 0) - free.lon, itemAt(point, 1) - free.lat);
  const candidates = state.slopes
    .filter((slope) => slope.coords.every(([lon, lat]) => lon !== free.lon || lat !== free.lat))
    .flatMap((slope) => slope.coords.slice(2, -2))
    .filter((point) => itemAt(point, 2) < free.z - 5)
    .toSorted((first, second) => gap(first) - gap(second));
  const [midLon, midLat] = itemAt(candidates, 0);
  const start = await project(page, free.lon, free.lat);
  const drop = await project(page, midLon, midLat);
  await act(page, async () => {
    await page.mouse.move(start.x, start.y);
    await page.mouse.down();
    await page.mouse.move((start.x + drop.x) / 2, (start.y + drop.y) / 2, { steps: 6 });
    await page.mouse.move(drop.x + 1, drop.y, { steps: 6 });
    await page.mouse.up();
  });
  await expect(page.locator(".refusal")).toHaveCount(0);
  const after = await appState(page);
  // A node now lies on the other slope's line where the drop landed, and none is left where the dragged one was.
  expect(after.nodes.some((node) => Math.hypot(node.lon - midLon, node.lat - midLat) < 0.0002)).toBe(true);
  expect(after.nodes.some((node) => node.lon === free.lon && node.lat === free.lat)).toBe(false);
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
  // A skier rides the lift up and skis back down, so a route from its top to its bottom exists.
  await expect(page.locator(".refusal")).toHaveCount(0);
  const routes = await page.locator("#panel-body .browse").count();
  expect(routes).toBeGreaterThan(0);
  // The shown route is one wide translucent line in the colour of the first criterion it wins, floating above what it traces.
  const layer = await routeLayer(page);
  expect(layer.count).toBe(1);
  const criterionColour = { fewest_lifts: [0, 200, 210, 150], shortest_slope: [240, 200, 20, 150] };
  expect(layer.colour).toStrictEqual(criterionColour[itemAt(layer.criteria, 0)]);
  expect([layer.width, layer.units, layer.minPx, layer.capRounded]).toStrictEqual([
    ROUTE_WIDTH_M,
    "meters",
    ROUTE_MIN_PX,
    true,
  ]);
  expect(layer.float).toBeCloseTo(ROUTE_FLOAT_M, 6);
  await expect(page.locator("#panel-body .best-for")).toContainText("Best for:");
  await browseRoutes(page);
  await expectHealthy(page, errors);
});

/**
 * Every step of every route the route planner shows, of every difficulty cap and criterion.
 * @param {Page} page - the app page
 * @returns {Promise<PlannerRouteStep[]>} the steps
 */
const routeSteps = async (page) =>
  page.evaluate(() => {
    const { routes } =
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp;
    if (routes === null) {
      return [];
    } else if (routes !== null) {
      return Object.values(routes)
        .flatMap((byCriterion) => Object.values(byCriterion))
        .filter((route) => route !== null)
        .flatMap((route) => route.steps);
    } else {
      throw new Error("unreachable: the planner shows routes or none");
    }
  });

/**
 * Plan the routes from one node to another with the route planner's two clicks.
 * @param {Page} page - the app page
 * @param {PlannerNode} start - the start node
 * @param {PlannerNode} end - the end node
 */
async function planRoute(page, start, end) {
  await enterMode(page, "🧭 Route planner");
  await act(page, async () => clickAt(page, await project(page, start.lon, start.lat)));
  await act(page, async () => clickAt(page, await project(page, end.lon, end.lat)));
}

test("✏️ Edit sets a T-bar to ride down, and the route planner rides a lift down only where it rides down", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const run = longestSlope(await appState(page));
  const [topLon, topLat] = itemAt(run.coords, 0);
  const [endLon, endLat] = itemAt(run.coords, -1);
  const top = await project(page, topLon, topLat);
  const end = await project(page, endLon, endLat);
  // A T-bar from the run's top down to a place beside the run's end that no slope reaches.
  const beside = { x: end.x + 160, y: end.y };
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.surface_lift }).click());
  const before = new Set((await appState(page)).lifts.map((lift) => lift.id));
  await act(page, async () => clickAt(page, top));
  await act(page, async () => clickAt(page, beside));
  await expect(page.locator(".refusal")).toHaveCount(0);
  const placed = itemAt(
    (await appState(page)).lifts.filter((lift) => !before.has(lift.id)),
    0,
  );
  // Owner rule: every lift rides up only until ✏️ Edit sets it to ride down, a surface lift too.
  expect([placed.type, placed.rides_down]).toEqual(["surface_lift", false]);
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.surface_lift }).click());
  const nodes = new Map((await appState(page)).nodes.map((node) => [node.id, node]));
  await planRoute(page, nodeById(nodes, placed.top), nodeById(nodes, placed.bottom));
  expect((await routeSteps(page)).filter((step) => step.kind === "lift_down")).toEqual([]);
  await act(page, async () => page.getByRole("button", { name: "🧭 Route planner" }).click());
  const [nearLon, nearLat] = itemAt(placed.cable, Math.max(1, Math.round(placed.cable.length * 0.1)));
  await act(page, async () => clickAt(page, await project(page, nearLon, nearLat)));
  expect(await selectedId(page)).toBe(placed.id);
  // Its details show which way it rides, read from its riding down.
  await expect(page.locator("#panel-body")).toContainText("⬆️ Up only");
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await expect(page.locator(".edit-rides-down")).toBeEnabled();
  await expect(page.locator(".edit-rides-down")).not.toBeChecked();
  await page.locator(".edit-rides-down").check();
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  expect(liftById(await appState(page), placed.id).rides_down).toBe(true);
  await expect(page.locator("#panel-body")).toContainText("⬆️⬇️ Up and down");
  await act(page, async () => page.getByRole("button", { name: "✖️ Close" }).click());
  await planRoute(page, nodeById(nodes, placed.top), nodeById(nodes, placed.bottom));
  const steps = await routeSteps(page);
  const down = steps.filter((step) => step.kind === "lift_down");
  expect(down.length).toBeGreaterThan(0);
  expect(down.every((step) => step.id === placed.id)).toBe(true);
  await expectHealthy(page, errors);
});

test("lasso extension with progress: 🎯 Centre frames the shown proposal, any proposal is accepted first, undo reverts a whole acceptance, 🗑️ Discard drops one and ✖️ Close the rest, both unasked", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  // Grünten alone, with its one low practice lift, offers no valid extension; the open terrain around the Zugspitze does.
  await searchAndLoad(page, ZUGSPITZE);
  await enterMode(page, "🪄 Extend");
  await lasso(page);
  await expectProposalCentred(page);
  await acceptAnyFirstThenClose(page, await appState(page));
  await expectHealthy(page, errors);
});

test("another tool's button discards the open proposals unasked, and a refused connect leaves its card without any", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  // Grünten alone offers no valid extension; the open terrain around the Zugspitze does.
  await searchAndLoad(page, ZUGSPITZE);
  await enterMode(page, "🪄 Extend");
  await lasso(page);
  // A second resort offers 🤝 Connect, which one resort alone greys out; loading it leaves the open proposals open.
  await searchAndLoad(page, "Ehrwald");
  const extended = await appState(page);
  expect(extended.proposals.length).toBeGreaterThan(0);
  // 🤝 Connect leaves 🪄 Extend, whose proposals live only while it is open. A lasso inside the loaded terrain but clear of every node of the resorts holds no resort to connect.
  await lassoBox(page, "🤝 Connect", EMPTY_CORNER, ACTION_MS);
  await expect(page.locator(".refusal")).toHaveText(
    "Draw the lasso over at least one station or slope end of two resorts to connect them.",
  );
  const after = await appState(page);
  expect(after.proposals).toEqual([]);
  expect(objectIds(after)).toEqual(objectIds(extended));
  await expect(page.locator("#panel-body .panel-head h2")).toHaveText("🤝 Connect");
  await expect(page.locator("#panel-body .browse")).toHaveCount(0);
  expect(await dialogCount(page)).toBe(0);
  await expectHealthy(page, errors);
});

test("a session reads one pinned revision of each dataset, downloads the same terrain once, and stores nothing in Cache Storage", async ({
  page,
}) => {
  const { errors, hf } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const ranges = [...hf.ranges];
  expect(ranges.length).toBeGreaterThan(0);
  // A first load into the empty design is no undo step, so ↩️ Undo is greyed, and loading the resort again requests nothing new.
  await expect(page.getByRole("button", { name: "↩️ Undo" })).toBeDisabled();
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
  // The terrain is held in memory for the session only: the app keeps nothing in Cache Storage.
  expect(await page.evaluate(async () => caches.keys())).toEqual([]);
  await expectHealthy(page, errors);
});

test("save and load round trip; loading over a design asks first", async ({ page }, info) => {
  const { errors, dialogs } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const before = await appState(page);
  const summary = await summaryText(page);
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "💾 Save" }).click(),
  ]);
  const file = info.outputPath("design.json");
  await download.saveAs(file);
  // Regression: a loaded design replaced the current one and its undo steps without asking. Declining keeps everything.
  dialogs.declineNext = true;
  const [declined] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "📂 Load" }).click(),
  ]);
  await declined.setFiles(file);
  await expect.poll(() => dialogs.declineNext).toBe(false);
  expect(await appState(page)).toEqual(before);
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "📂 Load" }).click(),
  ]);
  await act(page, async () => chooser.setFiles(file));
  const after = await appState(page);
  await waitCameraRest(page);
  await expectTerrainShown(page);
  expect(after.slopes).toHaveLength(before.slopes.length);
  expect(after.lifts).toHaveLength(before.lifts.length);
  expect(await summaryText(page)).toBe(summary);
  await expectHealthy(page, errors);
});

/**
 * Save the loaded design, alter its file and load the altered file.
 * @param {Page} page - the app page
 * @param {string} file - where to keep the file
 * @param {(project: {resort_ids: string[], nodes: Record<string, {lon: number, lat: number}>}) => void} alter - changes the parsed design file
 */
async function loadAltered(page, file, alter) {
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "💾 Save" }).click(),
  ]);
  await download.saveAs(file);
  /** @type {unknown} */
  const parsed = JSON.parse(readFileSync(file, "utf8"));
  const design = /** @type {{resort_ids: string[], nodes: Record<string, {lon: number, lat: number}>}} */ (parsed);
  alter(design);
  writeFileSync(file, JSON.stringify(design));
  const [chooser] = await Promise.all([
    page.waitForEvent("filechooser"),
    page.getByRole("button", { name: "📂 Load" }).click(),
  ]);
  await chooser.setFiles(file);
}

test("a design file naming a resort outside the search index stops the app before it downloads anything for it", async ({
  page,
}, info) => {
  const { hf } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const traversal = "../../../../../datasets/attacker/evilds/resolve/main/x";
  await loadAltered(page, info.outputPath("foreign.json"), (design) => {
    design.resort_ids.push(traversal);
  });
  await expect(page.locator("#crash")).toBeVisible();
  await expect(page.locator("#crash")).toContainText("contract");
  expect(hf.urls.filter((url) => url.includes("attacker"))).toEqual([]);
});

test("a design file with a node outside the terrain coverage stops the app before any terrain download", async ({
  page,
}, info) => {
  const { hf } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const ranges = hf.ranges.length;
  await loadAltered(page, info.outputPath("outside.json"), (design) => {
    itemAt(Object.values(design.nodes), 0).lon = 1e300;
  });
  await expect(page.locator("#crash")).toBeVisible();
  await expect(page.locator("#crash")).toContainText("contract");
  expect(hf.ranges).toHaveLength(ranges);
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
          } else if (crash instanceof HTMLElement) {
            return (
              !(
                /** @type {typeof globalThis & HarnessGlobals} */
                (globalThis).harnessApp.busy
              ) || crash.hidden === false
            );
          } else {
            throw new Error("unreachable: the page has a crash screen or not");
          }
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
    } else if (source !== undefined && source.type === "raster-dem" && source.bounds !== undefined) {
      return source.bounds;
    } else {
      throw new Error("unreachable: the map shows a terrain mesh or not");
    }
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
    } else if (gl !== null) {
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
    } else {
      throw new Error("unreachable: the map draws with WebGL2 or not");
    }
  }, points);

/**
 * Check that the map shows the loaded terrain where the camera flew to: the middle of the free map area renders the terrain, not the empty background.
 * @param {Page} page - the app page
 */
async function expectTerrainShown(page) {
  const { width, height } = viewport(page);
  const points = [0.4, 0.5, 0.6].flatMap((share) => [
    { x: width * share, y: height * 0.45 },
    { x: width * share, y: height * 0.55 },
  ]);
  const pixels = await renderedPixels(page, points);
  expect(pixels.filter((rgba) => itemAt(rgba, 3) === 255).length).toBeGreaterThanOrEqual(points.length - 1);
}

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
 * Select a lift with a click on the middle of its cable where the map draws it, above the ground.
 * @param {Page} page - the app page
 * @param {PlannerLift} lift - the lift
 */
async function selectLift(page, lift) {
  const point = itemAt(await projectAbove(page, [itemAt(lift.cable, Math.floor(lift.cable.length / 2))]), 0);
  await act(page, async () => clickAt(page, point));
  expect(await selectedId(page)).toBe(lift.id);
}

/**
 * Turn the selected lift's rides-down switch on or off in its edit and apply it.
 * @param {Page} page - the app page
 * @param {boolean} isChecked - whether the lift is to ride down
 */
async function setRidesDown(page, isChecked) {
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await page.getByRole("switch", { name: "Rides down" }).setChecked(isChecked);
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
}

test("the rides-down switch: a chairlift set to ride down rides down until a type change, and a surface lift's is set and cleared too", async ({
  page,
}) => {
  const { errors, dialogs } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, ZUGSPITZE);
  const lifts = (await appState(page)).lifts;
  const chair = itemAt(
    lifts.filter((lift) => lift.type === "chairlift"),
    0,
  );
  expect(chair.rides_down).toBe(false);
  await selectLift(page, chair);
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await expect(page.getByRole("switch", { name: "Rides down" })).not.toBeChecked();
  await expect(page.getByRole("switch", { name: "Rides down" })).toBeEnabled();
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  // Applying an untouched box sets nothing: the lift still rides as it did.
  expect(liftById(await appState(page), chair.id).rides_down).toBe(false);
  await setRidesDown(page, true);
  expect(liftById(await appState(page), chair.id).rides_down).toBe(true);
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await expect(page.getByRole("switch", { name: "Rides down" })).toBeChecked();
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  expect(liftById(await appState(page), chair.id).rides_down).toBe(true);
  // Any lift of any type may ride down, a surface lift too.
  const surface = itemAt(
    lifts.filter((lift) => lift.type === "surface_lift"),
    0,
  );
  // The open panel covers part of the map, so it is closed before the next lift is clicked.
  await act(page, async () => page.getByRole("button", { name: "✖️ Close" }).click());
  await selectLift(page, surface);
  for (const down of [!surface.rides_down, surface.rides_down]) {
    await setRidesDown(page, down);
    expect(liftById(await appState(page), surface.id).rides_down).toBe(down);
  }
  // Owner rule: a type change sets the lift to ride up only, whatever its new type.
  await act(page, async () => page.getByRole("button", { name: "✖️ Close" }).click());
  await selectLift(page, chair);
  await changeType(page, liftById(await appState(page), chair.id), dialogs);
  expect(liftById(await appState(page), chair.id).rides_down).toBe(false);
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.chairlift }).click());
  expect(liftById(await appState(page), chair.id).rides_down).toBe(false);
  await expectHealthy(page, errors);
});

test("a chairlift's seats and a surface lift's persons per bar are set with Edit from their carrier sizes, space their carriers, and a type change to a gondola drops them", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, ZUGSPITZE);
  const chair = itemAt(
    (await appState(page)).lifts.filter((lift) => lift.type === "chairlift"),
    0,
  );
  expect(chair.person_sizes).toEqual([2, 4, 6, 8]);
  await selectLift(page, chair);
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  const seats = page.getByRole("combobox", { name: "Seats per chair" });
  await expect(seats).toHaveValue(String(chair.stats.persons));
  const wanted = present(
    [8, 4].find((size) => size !== chair.stats.persons),
    "other seats",
  );
  await seats.selectOption(String(wanted));
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  const seated = liftById(await appState(page), chair.id);
  expect(seated.stats.persons).toBe(wanted);
  expect([seated.stats.carrier_spacing, seated.stats.capacity]).not.toEqual([
    chair.stats.carrier_spacing,
    chair.stats.capacity,
  ]);
  await expect(page.locator("#panel-body")).toContainText(`${String(wanted)} persons each, `);
  // A surface lift's persons per bar, 1 on a J-bar and 2 on a T-bar, are set by the very edit.
  const drag = itemAt(
    (await appState(page)).lifts.filter((lift) => lift.type === "surface_lift"),
    0,
  );
  expect(drag.person_sizes).toEqual([1, 2]);
  // The open panel covers part of the map, so it is closed before the next lift is clicked.
  await act(page, async () => page.getByRole("button", { name: "✖️ Close" }).click());
  await selectLift(page, drag);
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  const bars = page.getByRole("combobox", { name: "Persons per bar" });
  await expect(bars).toHaveValue(String(drag.stats.persons));
  const hung = present(
    drag.person_sizes.find((size) => size !== drag.stats.persons),
    "other persons per bar",
  );
  await bars.selectOption(String(hung));
  await act(page, async () => page.getByRole("button", { name: "✔️ Apply" }).click());
  const rehung = liftById(await appState(page), drag.id);
  expect(rehung.stats.persons).toBe(hung);
  expect(rehung.stats.carrier_spacing).not.toBe(drag.stats.carrier_spacing);
  await expect(page.locator("#panel-body")).toContainText(`${String(hung)} person`);
  // A gondola carries its type's cabins and has no seats to set.
  await act(page, async () => page.getByRole("button", { name: "✖️ Close" }).click());
  await selectLift(page, chair);
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.gondola }).click());
  const gondola = liftById(await appState(page), chair.id);
  expect(gondola.person_sizes).toEqual([]);
  await act(page, async () => page.getByRole("button", { name: "✏️ Edit" }).click());
  await expect(page.locator(".edit-persons")).toHaveCount(0);
  await expectHealthy(page, errors);
});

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
    } else if (gl !== null) {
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
        const isRuledOut =
          !v.isOnMap ||
          !isNear(v) ||
          offsets.some((dx) => offsets.some((dy) => purple(Math.round(v.x) + dx, Math.round(v.y) + dy)));
        if (isRuledOut) {
          return false;
        } else if (!isRuledOut) {
          const ground = map.unproject([v.x, v.y]);
          const groundHeight = map.queryTerrainElevation(ground);
          return groundHeight !== null && fromCamera([ground.lng, ground.lat, groundHeight]) < fromCamera(v.point) / 2;
        } else {
          throw new Error("unreachable: a vertex is ruled out or not");
        }
      });
      if (hidden === undefined || !isShown) {
        return null;
      } else if (isShown) {
        return { x: hidden.x, y: hidden.y };
      } else {
        throw new Error("unreachable: a shown cable hides a vertex or not");
      }
    } else {
      throw new Error("unreachable: the map draws with WebGL2 or not");
    }
  }, lift.cable);
}

/**
 * The screen point of a cable vertex the terrain hides in a low view at one centre and zoom, turning the bearing in steps.
 * @param {Page} page - the app page
 * @param {PlannerLift} lift - the lift
 * @param {[number, number]} center - the view's centre, lon and lat
 * @param {number} zoom - the view's zoom
 * @returns {Promise<ScreenPoint | null>} the hidden vertex's screen point, null when no bearing hides one
 */
async function hiddenAtBearings(page, lift, center, zoom) {
  for (let bearing = 0; bearing < 360; bearing += 30) {
    await viewAndSettle(page, { center, zoom, pitch: 80, bearing });
    const point = await hiddenInView(page, lift);
    if (point !== null) {
      return point;
    } else if (point === null) {
      // This view hides no vertex: the next bearing is tried.
    } else {
      throw new Error("unreachable: a view hides a vertex or not");
    }
  }
  return null;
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
        const point = await hiddenAtBearings(page, lift, [lon, lat], zoom);
        if (point !== null) {
          return { lift, point };
        } else if (point === null) {
          // No bearing at this zoom hides a vertex: the next zoom is tried.
        } else {
          throw new Error("unreachable: a zoom hides a vertex or not");
        }
      }
    }
  }
  throw new Error("no tried view hides a cable vertex behind the terrain");
}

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
  } else if (box !== null) {
    return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
  } else {
    throw new Error("unreachable: the element is shown or not");
  }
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
  // Just west of the mesh, inside its edge tile and inside the Grünten window it replaced, nothing of that window is left: the mesh runs on level from the edge instead of following its relief.
  const beyond = present(await drawnElevation(page, [west - 0.002, lat]), "the drawn elevation");
  expect(beyond).toBeCloseTo(present(await drawnElevation(page, [west - 0.004, lat]), "the drawn elevation"), 0);
  await expectHealthy(page, errors);
});

/**
 * Screen points below the west edge of the terrain window seen from the west, where a wall down to 0 m or a tile skirt would hang in front of the edge: along nine stretches of the edge around a latitude, each a column from a few pixels below the edge, clear of the pixels on it that the filtering of the drape blends, down to where a wall of a few hundred metres would end.
 * @param {Page} page - the app page
 * @param {number} west - the west edge of the window
 * @param {{lat: number, spacing: number}} stretch - the latitude in the middle of the stretches and the latitude between stretches
 * @returns {Promise<ScreenPoint[]>} the points
 */
async function edgeFace(page, west, { lat, spacing }) {
  /** @type {ScreenPoint[]} */
  const points = [];
  for (let k = -4; k <= 4; k += 1) {
    const edge = await project(page, west, lat + spacing * k);
    for (let step = 1; step <= 10; step += 1) {
      points.push({ x: edge.x, y: edge.y + EDGE_BLEND_PX + step * WALL_STEP_PX });
    }
  }
  return points;
}

test("outside the loaded terrain the map shows nothing: no base map, no flat map and no wall", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  const [west, south, east, north] = await meshBounds(page);
  const lat = (south + north) / 2;
  // From above, the terrain shows right up to the west edge, and nothing shows beyond it, even a few pixels out; the pixel on the edge itself blends both.
  await viewAndSettle(page, { center: [west, lat], zoom: 13, pitch: 0, bearing: 0 });
  const above = [
    await project(page, west + 0.02, lat),
    await project(page, west + 0.0005, lat),
    await project(page, west - 0.01, lat),
    await project(page, west - 0.0005, lat),
  ];
  expect((await renderedPixels(page, above)).map((rgba) => itemAt(rgba, 3))).toEqual([255, 255, 0, 0]);
  // Seen from far out, the small window spans only a few coarse DEM texels: its terrain still shows, and nothing beyond it.
  await viewAndSettle(page, { center: [(west + east) / 2, lat], zoom: 9, pitch: 0, bearing: 0 });
  const far = [await project(page, (west + east) / 2, lat), await project(page, west - 0.05, lat)];
  expect((await renderedPixels(page, far)).map((rgba) => itemAt(rgba, 3))).toEqual([255, 0]);
  // Seen obliquely from outside, from angles like the review screenshots and from far out, nothing shows in front of the edge, and nowhere along the edge does the screen below it, where a wall or a tile skirt would hang, show anything.
  for (const camera of [
    { zoom: 13, pitch: 70, bearing: 90, front: 0.0008 },
    { zoom: 11.5, pitch: 60, bearing: 60, front: 0.002 },
    { zoom: 9.5, pitch: 60, bearing: 90, front: 0.02 },
  ]) {
    await viewAndSettle(page, { center: [west, lat], zoom: camera.zoom, pitch: camera.pitch, bearing: camera.bearing });
    const face = await edgeFace(page, west, { lat, spacing: (0.005 * 2 ** 13) / 2 ** camera.zoom });
    const seen = await renderedPixels(page, [await project(page, west - camera.front, lat), ...face]);
    await page.screenshot({ path: `test-results/edge-zoom-${String(camera.zoom)}.png` });
    expect(seen.map((rgba) => itemAt(rgba, 3))).toEqual([0, ...face.map(() => 0)]);
  }
  // Beyond the edge the mesh runs on level from the edge, never a height of the DEM there and never a wall down to 0 m.
  const beyond = present(await drawnElevation(page, [west - 0.002, lat]), "the drawn elevation");
  expect(beyond).toBeGreaterThan(500);
  expect(beyond).toBeCloseTo(present(await drawnElevation(page, [west - 0.004, lat]), "the drawn elevation"), 0);
  expect(await drawnElevation(page, [(west + east) / 2, lat])).toBeGreaterThan(500);
  await expectHealthy(page, errors);
});

test("a cable the terrain hides is neither drawn nor picked; a visible one is picked", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  // A search loads only the chosen resort, and Grünten alone has one low practice lift on gentle ground; the cable cars of the Zugspitze span ridges that hide their cables from low views.
  await searchAndLoad(page, ZUGSPITZE);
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
 * @typedef {{busy: boolean, drawing: number, loaded: boolean, stale: number, target: boolean}} Completion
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
      if (
        !harness.harnessApp.busy &&
        harness.harnessApp.drawing === 0 &&
        geometry.some((id) => !map.isSourceLoaded(id))
      ) {
        harness.fenceBreaks += 1;
      } else if (!(
        !harness.harnessApp.busy &&
        harness.harnessApp.drawing === 0 &&
        geometry.some((id) => !map.isSourceLoaded(id))
      )) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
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
  await page.addInitScript(holdablePlanner);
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
  // A delete takes the slope under the camera off the map at once, and the undo hands itself to the planner's queue as every edit does; each counts as done once the map shows what it handed over, its request held until then so the planner's answer never races the completion, and the undo draws the slope again once the planner has undone.
  for (const name of ["🗑️ Delete", "↩️ Undo"]) {
    const done = await doneCount(page);
    await holdPlanner(page);
    await page.getByRole("button", { name }).click();
    await releaseHeld(page, done);
    await waitSettled(page, done, ACTION_MS);
  }
  const record = await completions(page);
  expect(record.fenceBreaks).toBe(0);
  expect(record.completions).toEqual([
    { busy: false, drawing: 0, loaded: true, stale: 0, target: false },
    { busy: false, drawing: 0, loaded: true, stale: 0, target: false },
  ]);
  const redrawn = await page.evaluate(
    (id) =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map
        .queryRenderedFeatures({ layers: ["slopes"] })
        .some((feature) => String(feature.properties["id"]) === id),
    String(target),
  );
  expect(redrawn).toBe(true);
  // The base-map tiles are still stalled now that the actions completed; they stay so until the page closes.
  expect(stalled.length).toBeGreaterThan(0);
  await expectHealthy(page, errors);
});

/**
 * The rectangles of the planner's terrain mosaic.
 * @param {Page} page - the app page
 * @returns {Promise<PlannerRect[]>} the rectangles
 */
const plannerRects = async (page) => {
  const { dem_window: terrain } = await appState(page);
  if (terrain === null) {
    throw new Error("the planner holds no terrain");
  } else if (terrain !== null) {
    return terrain.rects;
  } else {
    throw new Error("unreachable: the planner holds terrain or not");
  }
};

/**
 * The first edge of the loaded terrain on one side.
 * @param {PlannerRect[]} rects - the rectangles of the mosaic
 * @param {import("../../../docs/js/eurodem.mjs").Side} side - the side
 * @returns {import("../../../docs/js/eurodem.mjs").TerrainEdge} the edge
 * @throws {Error} when the terrain has no edge on that side
 */
const edgeOf = (rects, side) => {
  const edge = terrainEdges(rects).find((candidate) => candidate.side === side);
  if (edge === undefined) {
    throw new Error(`the loaded terrain has no ${side} edge`);
  } else if (edge !== undefined) {
    return edge;
  } else {
    throw new Error("unreachable: the loaded terrain has that edge or not");
  }
};

/**
 * The cursor the map shows.
 * @param {Page} page - the app page
 * @returns {Promise<string>} the cursor
 */
const mapCursor = async (page) =>
  page.evaluate(
    () =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.getCanvas().style.cursor,
  );

test("a click on each edge of the loaded terrain loads the next range beyond it in one request, and planner, mesh and edges agree", async ({
  page,
}) => {
  const { errors, hf } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  for (const side of SIDES) {
    const before = await appState(page);
    const rects = await plannerRects(page);
    const edge = edgeOf(rects, side);
    const [[lon0, lat0], [lon1, lat1]] = edge.line;
    /** @type {[number, number]} */
    const middle = [(lon0 + lon1) / 2, (lat0 + lat1) / 2];
    await viewAndSettle(page, { center: middle, zoom: 12, pitch: 0, bearing: 0 });
    const point = await project(page, ...middle);
    // Inside the terrain, away from every edge, the cursor is the map's own; on the edge it shows the click.
    const inside = sampledBox(mosaicBounds([edge.rect]));
    const centre = await project(page, (inside.west + inside.east) / 2, (inside.south + inside.north) / 2);
    await page.mouse.move(centre.x, centre.y);
    await expect.poll(async () => mapCursor(page)).toBe("grab");
    await page.mouse.move(point.x, point.y, { steps: 4 });
    await expect.poll(async () => mapCursor(page)).toBe("pointer");
    const ranges = hf.ranges.length;
    await act(page, async () => clickAt(page, point));
    const grown = grownMosaic(rects, edge.rect, side);
    expect(await plannerRects(page)).toEqual(grown);
    // The next natural range is one HTTP Range request over its strips.
    expect(hf.ranges).toHaveLength(ranges + 1);
    const box = sampledBox(mosaicBounds(grown));
    expect(await meshBounds(page)).toEqual([box.west, box.south, box.east, box.north]);
    const after = await appState(page);
    expect(after.slopes.map((slope) => slope.id)).toEqual(before.slopes.map((slope) => slope.id));
    expect(after.lifts.map((lift) => lift.id)).toEqual(before.lifts.map((lift) => lift.id));
  }
  await expectHealthy(page, errors);
});

/**
 * Select the first junction with one input, and check it is the one selected node.
 * @param {Page} page - the app page
 * @param {(point: ScreenPoint) => Promise<void>} input - one click or tap at a screen point
 */
const selectJunction = async (page, input) => {
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🔗 Node editor");
  const junction = firstJunction(await appState(page));
  const point = await project(page, junction.lon, junction.lat);
  await act(page, async () => input(point));
  expect((await stableSnapshot(page)).selectedNodes).toEqual([junction.id]);
};

test("node editor: a click selects a node; Close leaves the tool; the menu folds", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await selectJunction(page, async (point) => clickAt(page, point));
  await act(page, async () => page.locator("#panel-body").getByRole("button", { name: "✖️ Close" }).click());
  expect((await stableSnapshot(page)).mode).toBeNull();
  await page.locator("#fold").click();
  await expect(page.locator("#search")).toBeHidden();
  await page.locator("#fold").click();
  await expect(page.locator("#search")).toBeVisible();
  await expectHealthy(page, errors);
});

// The accent of the look and feel and the white of an unselected junction, as RGB.
const ACCENT_RGB = Object.freeze([0x11, 0x61, 0x49]);
const WHITE_RGB = Object.freeze([0xff, 0xff, 0xff]);
// Antialiased edges and the draped terrain blend a few levels into a drawn colour.
const COLOUR_TOLERANCE = 12;
// Screen pixels from a node's centre beyond an unselected node's circle and its stroke, within a selected one's.
const SELECTED_RIM_PX = 8;
// Screen pixels around a click within which its sketch point is drawn.
const SKETCH_HIT_PX = 12;

/**
 * Whether a rendered pixel shows a colour, within the blending of antialiased edges.
 * @param {number[]} rgba - the pixel
 * @param {readonly number[]} rgb - the colour
 * @returns {boolean} true where every channel lies within the tolerance
 */
const showsColour = (rgba, rgb) => rgb.every((channel, k) => Math.abs(itemAt(rgba, k) - channel) <= COLOUR_TOLERANCE);

test("the welcome card shows on the empty designer and hides once a resort is loaded", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  const welcome = page.locator("#welcome");
  await expect(welcome).toBeVisible();
  await expect(welcome).toContainText("choose a match (click it or press Enter)");
  await searchAndLoad(page, GRUENTEN);
  await expect(welcome).toBeHidden();
  await expectHealthy(page, errors);
});

test("a tool is left by its own button again and by another tool's button", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🔗 Node editor");
  expect((await stableSnapshot(page)).mode).toBe("nodes");
  await enterMode(page, "🔗 Node editor");
  expect((await stableSnapshot(page)).mode).toBeNull();
  await expect(page.locator("#panel")).toBeHidden();
  await enterMode(page, "🔗 Node editor");
  await enterMode(page, "🧭 Route planner");
  expect((await stableSnapshot(page)).mode).toBe("route");
  await expect(page.getByRole("button", { name: "🧭 Route planner", exact: true })).toHaveClass(/\bactive\b/u);
  await expect(page.getByRole("button", { name: "🔗 Node editor", exact: true })).not.toHaveClass(/\bactive\b/u);
  await expectHealthy(page, errors);
});

test("a selected node is drawn larger and filled in the accent colour, and a lift's first station shows as a point", async ({
  page,
}) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await enterMode(page, "🔗 Node editor");
  const state = await appState(page);
  const junction = firstJunction(state);
  await viewAndSettle(page, { center: [junction.lon, junction.lat], zoom: 15, pitch: 0, bearing: 0 });
  const point = await project(page, junction.lon, junction.lat);
  // Beyond an unselected node's white circle, within a selected one's.
  const rim = { x: point.x + SELECTED_RIM_PX, y: point.y };
  const before = await renderedPixels(page, [point, rim]);
  expect(showsColour(itemAt(before, 0), WHITE_RGB)).toBe(true);
  expect(showsColour(itemAt(before, 1), ACCENT_RGB)).toBe(false);
  await act(page, async () => clickAt(page, point));
  expect((await stableSnapshot(page)).selectedNodes).toEqual([junction.id]);
  const drawn = await page.evaluate(
    ({ x, y }) =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map
        .queryRenderedFeatures(
          [
            [x - 2, y - 2],
            [x + 2, y + 2],
          ],
          { layers: ["nodes"] },
        )
        .map((feature) => /** @type {unknown[]} */ ([feature.properties["id"], feature.properties["selected"]])),
    point,
  );
  expect(drawn).toContainEqual([junction.id, true]);
  const after = await renderedPixels(page, [point, rim]);
  expect(showsColour(itemAt(after, 0), ACCENT_RGB)).toBe(true);
  expect(showsColour(itemAt(after, 1), ACCENT_RGB)).toBe(true);
  // The first station of a lift shows as a point of the sketch before the second click.
  await enterMode(page, "🔗 Node editor");
  await act(page, async () => page.getByRole("button", { name: LIFT_NAME.chairlift }).click());
  const run = longestSlope(state);
  const [lon, lat] = itemAt(run.coords, -1);
  await viewAndSettle(page, { center: [lon, lat], zoom: 15, pitch: 0, bearing: 0 });
  const station = await project(page, lon, lat);
  await act(page, async () => clickAt(page, station));
  const points = await page.evaluate(
    ({ x, y, reach }) =>
      /** @type {typeof globalThis & HarnessGlobals} */
      (globalThis).harnessApp.view.map.queryRenderedFeatures(
        [
          [x - reach, y - reach],
          [x + reach, y + reach],
        ],
        { layers: ["sketch-points"] },
      ).length,
    { ...station, reach: SKETCH_HIT_PX },
  );
  expect(points).toBe(1);
  await expectHealthy(page, errors);
});

test.describe("on a touch screen", () => {
  test.use({ hasTouch: true });

  test("a tap selects a node", async ({ page }) => {
    const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
    await selectJunction(page, async (point) => page.touchscreen.tap(point.x, point.y));
    await expectHealthy(page, errors);
  });
});

test.describe("on a phone", () => {
  test.use({ hasTouch: true, viewport: { width: 390, height: 844 } });

  test("the tool card sits below the menu, and the folded menu leaves the map free", async ({ page }) => {
    const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
    await searchAndLoad(page, GRUENTEN);
    await enterMode(page, "🔗 Node editor");
    const menu = present(await page.locator("#sidebar").boundingBox(), "the menu");
    const card = present(await page.locator("#panel").boundingBox(), "the tool card");
    // The card lies wholly below the menu, so neither covers the other.
    expect(card.y).toBeGreaterThanOrEqual(menu.y + menu.height);
    await page.screenshot({ path: "test-results/phone-node-editor.png" });
    await page.locator("#fold").tap();
    const folded = present(await page.locator("#sidebar").boundingBox(), "the folded menu");
    expect(folded.height).toBeLessThan(80);
    await page.screenshot({ path: "test-results/phone-folded.png" });
    await expectHealthy(page, errors);
  });
});
