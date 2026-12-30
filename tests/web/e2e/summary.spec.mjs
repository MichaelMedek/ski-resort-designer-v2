/*
The resort summary's picker with real mouse input: two loaded resorts are two connected resorts, each with its own figures, and every slope and lift counts toward exactly one of them.
*/
import { FIXTURE_HF, HAS_DEM, LOCAL_HF } from "./routes.mjs";
import {
  GRUENTEN,
  ZUGSPITZE,
  act,
  appState,
  expectHealthy,
  isOnScreen,
  loadRow,
  localRow,
  openApp,
  screenBox,
  searchAndLoad,
  summaryText,
  viewAndSettle,
  waitCameraRest,
} from "./helpers.mjs";
import { defined, itemAt, present } from "../../../docs/js/strict.mjs";
import { coreEntry } from "../../../docs/js/ui/sidebar.mjs";
import { expect, test } from "@playwright/test";

/**
 * @typedef {import("@playwright/test").Page} Page
 * @typedef {{ slopes: number, lifts: number }} Counts
 */

// Three resorts of the local data build, far enough apart to stay three connected resorts.
const THREE_RESORTS = ["Ischgl/Samnaun – Silvretta Arena", "Pizol", "Flumserberg"];
// The summary lists them by lift length, the longest first.
const LARGEST_FIRST = ["Ischgl/Samnaun – Silvretta Arena", "Flumserberg", "Pizol"];

/**
 * One whole number the summary text shows, the named group n of the pattern.
 * @param {string} text - the summary text
 * @param {RegExp} pattern - the pattern whose group n is the number
 * @returns {number} the number, 0 where the optional line is absent
 */
const countIn = (text, pattern) => {
  const match = pattern.exec(text);
  if (match === null) {
    return 0;
  } else if (match !== null) {
    const { groups } = match;
    if (groups === undefined) {
      throw new Error(`${String(pattern)} names no group n`);
    } else if (groups !== undefined) {
      return Number(groups["n"]);
    } else {
      throw new Error("unreachable: the pattern names its group or not");
    }
  } else {
    throw new Error("unreachable: the summary shows the line or not");
  }
};

/**
 * The slopes and lifts the shown core holds itself, and those of its unconnected objects, as the summary shows them.
 * @param {Page} page - the app page
 * @returns {Promise<{ own: Counts, loose: Counts, text: string }>} the shown counts and the whole text
 */
async function shownCounts(page) {
  const text = await summaryText(page);
  return {
    own: {
      slopes: countIn(text, /^⛷️ (?<n>\d+) slopes \([\d.]+ km\) · \d+ lifts \([\d.]+ km\)$/mu),
      lifts: countIn(text, /^⛷️ \d+ slopes \([\d.]+ km\) · (?<n>\d+) lifts \([\d.]+ km\)$/mu),
    },
    loose: {
      slopes:
        countIn(text, /^⚠️ Disconnected: (?<n>\d+) slopes/mu) + countIn(text, /^⚠️ Dead ends: (?<n>\d+) slopes/mu),
      lifts:
        countIn(text, /^⚠️ Disconnected: .* · (?<n>\d+) lifts/mu) +
        countIn(text, /^⚠️ Dead ends: .* · (?<n>\d+) lifts/mu),
    },
    text,
  };
}

/**
 * Choose a core in the summary's picker: open it, then click the core's entry.
 * @param {Page} page - the app page
 * @param {string} id - the core's id
 */
async function pickCore(page, id) {
  await page.locator("[data-core-picker] > summary").click();
  await page.locator(`[data-core="${id}"]`).click();
  await expect(page.locator(`[data-core="${id}"]`)).toBeHidden();
}

/**
 * The summary of a loaded design, which always has one.
 * @param {PlannerState} state - the planner state
 * @returns {PlannerSummary} its summary
 * @throws {Error} when the state holds none
 */
function loadedSummary(state) {
  if (state.summary === null) {
    throw new Error("a loaded design has a summary");
  } else if (state.summary !== null) {
    return state.summary;
  } else {
    throw new Error("unreachable: a loaded design has a summary or not");
  }
}

// Regression (owner): with many resorts loaded the right one was hard to find, and which part was 1 and which 2.
test("🎯 Centre beside the picker frames every slope and lift of the resort the summary shows", async ({ page }) => {
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await searchAndLoad(page, ZUGSPITZE);
  const state = await appState(page);
  const { cores } = loadedSummary(state);
  const other = itemAt(cores, 0);
  const shown = itemAt(cores, 1);
  await pickCore(page, shown.id);
  const points = [
    ...state.slopes.filter((slope) => shown.slopes.includes(slope.id)).flatMap((slope) => slope.coords),
    ...state.lifts.filter((lift) => shown.lifts.includes(lift.id)).flatMap((lift) => lift.cable),
  ];
  expect(points.length).toBeGreaterThan(0);
  // The camera looks down on the other resort, which leaves the shown one off the screen.
  const away = itemAt(
    defined(
      state.slopes.find((slope) => other.slopes.includes(slope.id)),
      "a slope of the other resort",
    ).coords,
    0,
  );
  await viewAndSettle(page, { center: [away[0], away[1]], zoom: 15, pitch: 0, bearing: 0 });
  expect(isOnScreen(page, await screenBox(page, points))).toBe(false);
  const head = page.locator("#summary .core-head");
  await expect(head.getByRole("button")).toHaveText(["🎯 Centre"]);
  await act(page, async () => head.getByRole("button", { name: "🎯 Centre" }).click());
  await waitCameraRest(page);
  const framed = await screenBox(page, points);
  const menu = present(await page.locator("#sidebar").boundingBox(), "the menu");
  expect(isOnScreen(page, framed)).toBe(true);
  expect((framed.left + framed.right) / 2).toBeGreaterThan(menu.x + menu.width);
  await expectHealthy(page, errors);
});

test("the summary shows each connected resort the picker chooses, and their figures add up to the whole", async ({
  page,
}, info) => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, GRUENTEN);
  await searchAndLoad(page, ZUGSPITZE);
  const state = await appState(page);
  const summary = loadedSummary(state);
  expect(summary.cores.length).toBeGreaterThanOrEqual(2);
  const firstName = itemAt(summary.cores, 0).name;
  // The largest core shows until another is chosen.
  await expect(page.locator("[data-core-picker] > summary")).toHaveText(`🏔️ ${firstName}`);
  /** @type {string[]} */
  const texts = [];
  const total = { slopes: 0, lifts: 0 };
  for (const core of summary.cores) {
    await pickCore(page, core.id);
    await expect(page.locator("[data-core-picker] > summary")).toHaveText(`🏔️ ${core.name}`);
    // The disconnected objects and the dead ends are two lists, each shown only while it holds an object, as one ⚠️ line that is its title, collapsed until clicked.
    const lists = [core.loose.disconnected, core.loose.dead_ends].filter((list) => list.objects.length > 0);
    await expect(page.locator("details[data-loose]")).toHaveCount(lists.length);
    await expect(page.locator("details[data-loose][open]")).toHaveCount(0);
    const shown = await shownCounts(page);
    expect(shown.own).toEqual({ slopes: core.figures.n_slopes, lifts: core.figures.n_lifts });
    expect(shown.loose).toEqual({ slopes: core.loose.n_slopes, lifts: core.loose.n_lifts });
    total.slopes += shown.own.slopes + shown.loose.slopes;
    total.lifts += shown.own.lifts + shown.loose.lifts;
    texts.push(shown.text);
  }
  expect(new Set(texts).size).toBe(texts.length);
  expect(total).toEqual({ slopes: state.slopes.length, lifts: state.lifts.length });
  expect(total).toEqual({ slopes: summary.whole.n_slopes, lifts: summary.whole.n_lifts });
  // Regression: the picker showed bare names; each entry shows its resort's unconnected share.
  await page.locator("[data-core-picker] > summary").click();
  for (const core of summary.cores) {
    await expect(page.locator(`[data-core="${core.id}"]`)).toHaveText(coreEntry(core));
  }
  await page.locator("[data-core-picker] > summary").click();
  // Regression: the chosen resort survived a loaded design that holds a resort of the same id; a load shows the largest.
  expect(summary.cores.length).toBeGreaterThan(1);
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
  await expect(page.locator("[data-core-picker] > summary")).toHaveText(`🏔️ ${firstName}`);
  await expectHealthy(page, errors);
});

test("a chosen resort an undo removes is forgotten, so loading it again shows the largest one", async ({ page }) => {
  // Regression: the sidebar kept the vanished choice, and the reloaded resort came back as the shown one.
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, ZUGSPITZE);
  const first = loadedSummary(await appState(page)).cores.map((core) => core.id);
  await searchAndLoad(page, GRUENTEN);
  const both = loadedSummary(await appState(page)).cores;
  // The Zugspitze brings its own resorts, among them a tram no mapped run reaches; the Grünten adds exactly one.
  const added = both.filter((core) => !first.includes(core.id));
  expect(added).toHaveLength(1);
  const [largest, other] = [itemAt(both, 0), itemAt(added, 0)];
  expect(largest.id).not.toBe(other.id);
  await pickCore(page, other.id);
  await expect(page.locator("[data-core-picker] > summary")).toHaveText(`🏔️ ${other.name}`);
  await act(page, async () => page.getByRole("button", { name: "↩️ Undo" }).click());
  const left = loadedSummary(await appState(page)).cores.map((core) => core.id);
  expect(left).toEqual(first);
  // Loading it again brings the same resorts, largest first, under fresh ids, as no undone id is handed out again; the forgotten choice gives way to the largest.
  await searchAndLoad(page, GRUENTEN);
  const again = loadedSummary(await appState(page)).cores.map((core) => core.name);
  expect(again).toEqual(both.map((core) => core.name));
  await expect(page.locator("[data-core-picker] > summary")).toHaveText(`🏔️ ${largest.name}`);
  await expectHealthy(page, errors);
});

test("Ischgl, Pizol and Flumserberg are three connected resorts of their own names", async ({ page }, info) => {
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
  test.setTimeout(900_000);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: LOCAL_HF });
  for (const name of THREE_RESORTS) {
    await loadRow(page, localRow(name));
  }
  const state = await appState(page);
  const summary = loadedSummary(state);
  expect(summary.cores.map((core) => core.name)).toEqual(LARGEST_FIRST);
  // Regression: Pizol brought the Vättnerberg cable car, which alpinfans assigns to no ski area.
  expect(state.lifts.map((lift) => lift.name)).not.toContain("Seilbahn Vättnerberg");
  for (const [position, core] of summary.cores.entries()) {
    await pickCore(page, core.id);
    await expect(page.locator("[data-core-picker] > summary")).toHaveText(`🏔️ ${core.name}`);
    await page.locator("#sidebar").screenshot({ path: info.outputPath(`summary-${String(position + 1)}.png`) });
  }
  // The open picker lists every connected resort, the shown one marked.
  await page.locator("[data-core-picker] > summary").click();
  await expect(page.locator("[data-core]")).toHaveCount(LARGEST_FIRST.length);
  await page.locator("#sidebar").screenshot({ path: info.outputPath("summary-picker.png") });
  await expectHealthy(page, errors);
});

test("a name in an unconnected list selects its object as a click on the map does, and the list stays open", async ({
  page,
}) => {
  // Regression: the unconnected lists showed empty for none, and their names were plain text.
  expect(HAS_DEM, "needs the cached alps_dem.tif").toBe(true);
  const { errors } = await openApp(page, { overrides: {}, hfRoot: FIXTURE_HF });
  await searchAndLoad(page, ZUGSPITZE);
  await searchAndLoad(page, GRUENTEN);
  const summary = loadedSummary(await appState(page));
  const listed = summary.cores.flatMap((core) =>
    [
      { key: "disconnected", list: core.loose.disconnected },
      { key: "dead_ends", list: core.loose.dead_ends },
    ]
      .filter(({ list }) => list.objects.length > 0)
      .map(({ key, list }) => ({ core: core.id, key, object: itemAt(list.objects, 0) })),
  );
  expect(listed.length, "a fixture resort with an unconnected slope or lift").toBeGreaterThan(0);
  const { core, key, object } = itemAt(listed, 0);
  await pickCore(page, core);
  await page.locator(`details[data-loose="${key}"] > summary`).click();
  await act(page, async () => page.locator(`[data-object="${object.id}"]`).click());
  expect(
    await page.evaluate(
      () =>
        /** @type {typeof globalThis & HarnessGlobals} */
        (globalThis).harnessApp.selectedId,
    ),
  ).toBe(object.id);
  await expect(page.locator("#panel")).toContainText(object.name);
  await expect(page.locator(`details[data-loose="${key}"][open]`)).toHaveCount(1);
  await expect(page.locator(`[data-object="${object.id}"]`)).toHaveClass(/active/u);
  await expectHealthy(page, errors);
});
