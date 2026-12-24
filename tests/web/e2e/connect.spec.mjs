/*
A lasso holding nodes of two resorts joins them by slopes: the three neighbouring pairs the owner named (shared with the Python test, which proves a skier crosses the join both ways without riding a lift down), on the local data build and the cached DEM, with real mouse input. The Zugspitze and Ehrwald, which rock walls part, join only by lifts skiers ride down, with no slope.
The lasso is the box around a named top station of each resort; the extension finishes within the budget from the closing double-click (loading the resorts is not timed), and the route planner finds a route from one top station to the other and back, each way at least one without riding a lift down.
*/
import { HAS_DEM, LOCAL_HF } from "./routes.mjs";
import {
  act,
  appState,
  expectHealthy,
  lassoBox,
  loadRow,
  localArea,
  localRow,
  openApp,
  routesBothWays,
} from "./helpers.mjs";
import { itemAt } from "../../../docs/js/strict.mjs";
import { expect, test } from "@playwright/test";
import connectCases from "../../../scripts/connect_cases.json" with { type: "json" };

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {[string, string]} CaseEnd a resort and the name of one of its lifts, whose top station the lasso holds
 * @typedef {{ ends: [CaseEnd, CaseEnd], pad_deg: number }} ConnectCase one pair of resorts to join
 * @typedef {{ budget_ms: number, cases: ConnectCase[] }} ConnectCases the shared cases and the extension's time budget
 */

const { budget_ms: BUDGET_MS, cases: CASES } =
  /** @type {ConnectCases} */
  (/** @type {unknown} */ (connectCases));
// The test may take this many connect budgets before it times out, so a slow run fails on its measured time.
const TIMEOUT_BUDGETS = 60;

/**
 * Load a resort of the local data build that holds the named lift; the name, not the source id, which changes with
 * every data build, names the lift.
 * @param {Page} page - the app page
 * @param {CaseEnd} end - the resort and the lift's name
 * @returns {Promise<string>} the lift's name
 * @throws {Error} when the resort has no lift of that name
 */
async function loadEnd(page, [resort, lift]) {
  const row = localRow(resort);
  const named = localArea(row).features.some(
    (candidate) => candidate.properties.kind === "lift" && candidate.properties.name === lift,
  );
  if (!named) {
    throw new Error(`${resort} has no lift ${lift}`);
  } else if (named) {
    await loadRow(page, row);
    return lift;
  } else {
    throw new Error("unreachable: the resort has the lift or not");
  }
}

/**
 * The top station of the one real lift of this name.
 * @param {PlannerState} state - the planner state
 * @param {string} name - the lift's name
 * @returns {PlannerNode} its top station
 * @throws {Error} when the state holds no single lift of that name, or no such station
 */
function topStation(state, name) {
  const named = state.lifts.filter((candidate) => candidate.source_id !== null && candidate.name === name);
  const lift = named[0];
  if (lift === undefined || named.length !== 1) {
    throw new Error(`${String(named.length)} real lifts named ${name}`);
  } else if (lift !== undefined && named.length === 1) {
    const top = state.nodes.find((node) => node.id === lift.top);
    if (top === undefined) {
      throw new Error(`no top station ${lift.top}`);
    } else if (top !== undefined) {
      return top;
    } else {
      throw new Error("unreachable: the top station exists or not");
    }
  } else {
    throw new Error("unreachable: the state holds one lift of that name or not");
  }
}

/**
 * Every route the planner found in one direction, over all difficulty caps and criteria.
 * @param {PlannerRoutes} routes - the planner's answer for one direction
 * @returns {PlannerRoute[]} the routes found
 */
const foundRoutes = (routes) =>
  Object.values(routes)
    .flatMap((byCriterion) => Object.values(byCriterion))
    .filter((route) => route !== null);

/**
 * Whether a route never rides a lift down.
 * @param {PlannerRoute} route - one route
 * @returns {boolean} true when no step is a downhill lift ride
 */
const ridesNoLiftDown = (route) => route.steps.every((step) => step.kind !== "lift_down");

for (const { ends, pad_deg: PAD_DEG } of CASES) {
  const [endA, endB] = ends;
  const [resortA, liftA] = endA;
  const [resortB, liftB] = endB;

  test(`a lasso from ${liftA} (${resortA}) to ${liftB} (${resortB}) joins them by slopes within the budget`, async ({
    page,
  }) => {
    // The must-join pairs never pass silently: without the cached DEM the case fails.
    expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
    test.setTimeout(900_000);
    const { errors } = await openApp(page, { overrides: {}, hfRoot: LOCAL_HF });
    const names = [await loadEnd(page, endA), await loadEnd(page, endB)];
    const before = await appState(page);
    const tops = names.map((name) => topStation(before, name));
    const [topA, topB] = [itemAt(tops, 0), itemAt(tops, 1)];
    /** @type {[number, number, number, number]} */
    const box = [
      Math.min(topA.lon, topB.lon) - PAD_DEG,
      Math.min(topA.lat, topB.lat) - PAD_DEG,
      Math.max(topA.lon, topB.lon) + PAD_DEG,
      Math.max(topA.lat, topB.lat) + PAD_DEG,
    ];
    const elapsed = await lassoBox(page, "🤝 Connect", box, TIMEOUT_BUDGETS * BUDGET_MS);
    expect((await appState(page)).proposals.length).toBeGreaterThan(0);
    await act(page, async () => page.getByRole("button", { name: "✅ Accept all" }).click());

    const directions = await routesBothWays(page, topA, topB);
    for (const routes of directions) {
      const found = foundRoutes(routes);
      expect(found.length).toBeGreaterThan(0);
      expect(found.some((route) => ridesNoLiftDown(route))).toBe(true);
    }
    // The connect time against the hard limit, reported with the result.
    test.info().annotations.push({ type: "connect ms", description: String(elapsed) });
    expect(elapsed).toBeLessThanOrEqual(BUDGET_MS);
    await expectHealthy(page, errors);
  });
}

// The Zugspitze and Ehrwald: the Zugspitzplatt lies in a bowl that rock walls close inside the lasso, so nothing comes
// down from it to Ehrwald by slope (owner rule). A box over both, west, south, east and north.
const ZUGSPITZE = "Gletscher-Skigebiet Zugspitze, Ski resort Zugspitze";
const EHRWALD = "Skigebiet Ehrwalder Wettersteinbahnen";
/** @type {[number, number, number, number]} */
const ZUGSPITZE_EHRWALD = [10.915, 47.39, 11.012, 47.462];

test("a lasso from the Zugspitze to Ehrwald finds no slope and joins them by lifts skiers ride down within the budget", async ({
  page,
}) => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
  test.setTimeout(900_000);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: LOCAL_HF });
  await loadRow(page, localRow(ZUGSPITZE));
  await loadRow(page, localRow(EHRWALD));
  const elapsed = await lassoBox(page, "🤝 Connect", ZUGSPITZE_EHRWALD, TIMEOUT_BUDGETS * BUDGET_MS);
  const { proposals } = await appState(page);
  expect(proposals.length).toBeGreaterThan(0);
  // Hard: a single proposed slope, of a join by slopes and uphill lifts, fails at once.
  expect(proposals.flatMap((proposal) => proposal.slopes)).toEqual([]);
  expect(proposals.every((proposal) => proposal.ridden_down)).toBe(true);
  test.info().annotations.push({ type: "connect ms", description: String(elapsed) });
  expect(elapsed).toBeLessThanOrEqual(BUDGET_MS);
  await expectHealthy(page, errors);
});
