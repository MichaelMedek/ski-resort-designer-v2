// View-model helpers: sentences, resort choice, search and renderer geometry.
import {
  areasToFetch,
  canAccept,
  colourOf,
  directionLine,
  extremaOf,
  hubLinkFeatures,
  kmByColour,
  liftDirection,
  liftLine,
  liftWarningSentence,
  nodeById,
  noteSentence,
  fmtM,
  fmtCut,
  objectWarnings,
  pxPerMetreZ0,
  REFUSALS,
  refusalSentence,
  routeBestFor,
  routeLegText,
  routeLines,
  routeRgba,
  searchIndex,
  slopeRibbon,
  slopeSegments,
  slopeWarnings,
  stationDotFeatures,
  union,
} from "../../../docs/js/state.mjs";
import { BOOT_STAGES, GROW_STAGES, LASSO_STAGES, LOAD_STAGES, STAGE_LABEL } from "../../../docs/js/loading.mjs";
import { itemAt } from "../../../docs/js/strict.mjs";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

/**
 * @typedef {import("../../../docs/js/state.mjs").IndexRow} IndexRow
 * @typedef {import("../../../docs/js/protocol.mjs").LonLat} LonLat
 */

const hf = new URL("../fixtures/hf/", import.meta.url);
const KINDS = readFileSync(new URL("../../../src/skicore/kinds.py", import.meta.url), "utf8");
// A member line of a StrEnum: four spaces, the name, and the quoted value.
const ENUM_MEMBER = /^ {4}[A-Z_]+ = "(?<value>[^"]+)"$/u;
const INDENT = " ".repeat(4);

/**
 * The values of one StrEnum of the planner's closed sets, read from its source.
 * @param {string} name - the enum's class name
 * @returns {string[]} its values, in order
 * @throws {Error} when the source defines no such enum
 */
const pythonEnum = (name) => {
  const lines = KINDS.split("\n");
  const start = lines.indexOf(`class ${name}(StrEnum):`);
  if (start === -1) {
    throw new Error(`kinds.py defines no StrEnum ${name}`);
  } else if (start !== -1) {
    const body = lines.slice(start + 1);
    const end = body.findIndex((line) => line !== "" && !line.startsWith(INDENT));
    let members = body;
    if (end !== -1) {
      members = body.slice(0, end);
    } else if (end === -1) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    /** @type {string[]} */
    const values = [];
    for (const line of members) {
      const match = ENUM_MEMBER.exec(line);
      if (match !== null && match.groups !== undefined) {
        values.push(String(match.groups["value"]));
      } else if (match === null || match.groups === undefined) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    }
    return values;
  } else {
    throw new Error("unreachable: kinds.py defines the StrEnum or not");
  }
};

test("a lift's details and the resort summary show whether it rides up only or up and down, read from its riding down", () => {
  assert.equal(liftDirection({ rides_down: false }), "⬆️ Up only");
  assert.equal(liftDirection({ rides_down: true }), "⬆️⬇️ Up and down");
  assert.equal(directionLine({ n_lifts: 20, lifts_down: 2 }), "⬆️ 18 up only · ⬆️⬇️ 2 up and down");
  assert.equal(directionLine({ n_lifts: 0, lifts_down: 0 }), "⬆️ 0 up only · ⬆️⬇️ 0 up and down");
});

/**
 * Parse one JSON fixture file; its shape is cast where it is read.
 * @param {URL} url - the file
 * @returns {unknown} the parsed value
 */
const readJson = (url) => JSON.parse(readFileSync(url, "utf8"));

const index =
  /**
   * @type {IndexRow[]}
   */
  (readJson(new URL("index.json", hf)));

const GRUENTEN = "7b2a59ce0b8fe5294ef35d77fe24f11f7f09c797";
const KRANZEGG = "25ee088e6dc7293a78ff6d3cbeef6526c5495df3";

/**
 * Order strings by their UTF-16 code units, as the default sort does.
 * @param {string} left - one string
 * @param {string} right - the other
 * @returns {number} negative, zero or positive
 */
const byCodeUnits = (left, right) => {
  if (left < right) {
    return -1;
  } else if (left >= right) {
    return Number(left > right);
  } else {
    throw new Error("unreachable: two strings are ordered");
  }
};

await test("every refusal reason has its sentence, and the extension refusal reads exactly as the guide says", () => {
  const details = {
    no_feasible_class: { best: 30.42, cap: 20, class: "blue" },
    sketch_too_short: {},
    sketch_too_large: {},
    sketch_loop: {},
    lift_too_short: { length: 120, minimum: 150 },
    same_station: {},
    no_pylon_solution: { deficit: 4 },
    outside_terrain: {},
    merge_span_too_large: { span: 812, limit: 500 },
    merge_closes_loop: {},
    merge_lift_stations: {},
    merge_no_descent: {},
    node_not_deletable: { why: "lift station" },
    not_adjacent: {},
    no_route: { why: "separate" },
    same_node: {},
    no_valid_extension: {},
    proposal_depends: {},
    nothing_to_undo: {},
    invalid_capacity: { capacity: 2050, least: 500, greatest: 2000, step: 100 },
    tram_capacity: { capacity: 1200 },
    line_profile: {},
    nothing_to_connect: {},
    no_lift_fits: {},
    lasso_too_large: {},
    too_steep: { steep: 47.3, cap: 43.5 },
    design_changed: {},
    drop_not_followed: {},
  };
  // Every reason of the planner's enum, and no other, has a sentence and a case here.
  const reasons = pythonEnum("RefusalReason").toSorted(byCodeUnits);
  assert.deepEqual(Object.keys(REFUSALS).toSorted(byCodeUnits), reasons);
  assert.deepEqual(Object.keys(details).toSorted(byCodeUnits), reasons);
  for (const [reason, detail] of Object.entries(details)) {
    assert.ok(refusalSentence({ reason, detail }).length > 0);
  }
  assert.equal(refusalSentence({ reason: "no_valid_extension", detail: {} }), "No valid extension in this area");
  // A refused capacity names the range its lift's type allows.
  assert.match(
    refusalSentence({ reason: "invalid_capacity", detail: details.invalid_capacity }),
    / in steps of 100 persons per hour from 500 to 2000, /u,
  );
  assert.match(
    refusalSentence({ reason: "no_feasible_class", detail: details.no_feasible_class }),
    /the least steep 300 m section found is 30\.4 %, cap 20\.0 %\.$/u,
  );
  for (const why of ["lift station", "shared junction", "sole segment"]) {
    assert.match(refusalSentence({ reason: "node_not_deletable", detail: { why } }), /delete the/u);
  }
  assert.match(refusalSentence({ reason: "no_route", detail: { why: "separate" } }), /^No route /u);
  assert.match(refusalSentence({ reason: "no_route", detail: { why: "direction" } }), /^No route /u);
  assert.throws(() => refusalSentence({ reason: "no_route", detail: { why: "unknown" } }));
  assert.throws(() => refusalSentence({ reason: "something_else", detail: {} }));
  assert.throws(() => refusalSentence({ reason: "node_not_deletable", detail: { why: "unknown" } }));
});

await test("every label is a stage of an operation, every progress stage of the planner among them, and booting is the app's own", () => {
  const planner = pythonEnum("Stage");
  /** @type {readonly string[]} */
  const operations = [BOOT_STAGES, LOAD_STAGES, GROW_STAGES, LASSO_STAGES.connect, LASSO_STAGES.extend].flat();
  /** @type {readonly string[]} */
  const boot = BOOT_STAGES;
  assert.deepEqual(Object.keys(STAGE_LABEL).toSorted(byCodeUnits), [...new Set(operations)].toSorted(byCodeUnits));
  assert.ok(planner.every((stage) => operations.includes(stage)));
  assert.ok(planner.every((stage) => !boot.includes(stage)));
});

await test("lift notes and warnings compare with real lifts of the type", () => {
  assert.equal(
    noteSentence({ field: "length", band: "high" }, "chairlift"),
    "Longer than 90 % of real chairlifts: fine, just large.",
  );
  assert.match(liftWarningSentence({ field: "vertical", band: "low" }, "gondola"), /99 % of real gondolas/u);
  assert.match(liftWarningSentence({ field: "pylons", band: "none" }, "aerial_tram"), /without pylons/u);
  assert.throws(() => noteSentence({ field: "speed", band: "high" }, "chairlift"));
  assert.throws(() => liftWarningSentence({ field: "pylons", band: "other" }, "chairlift"));
  // The pylon fallbacks are gone: every lift gets a strict layout, so their bands are broken contracts now.
  assert.throws(() => liftWarningSentence({ field: "pylons", band: "doubled_span" }, "chairlift"));
  assert.throws(() => liftWarningSentence({ field: "pylons", band: "reduced_clearance" }, "chairlift"));
  // A proposal lift carries the same {field, band} entries; any other shape is a broken contract.
  /** @type {unknown} */
  const extraKey = { field: "length", band: "high", value: 3 };
  assert.throws(() => noteSentence(/** @type {{field: string, band: string}} */ (extraKey), "chairlift"), TypeError);
  /** @type {unknown} */
  const numericBand = { field: "length", band: 1 };
  assert.throws(
    () => liftWarningSentence(/** @type {{field: string, band: string}} */ (numericBand), "chairlift"),
    TypeError,
  );
});

await test("connectivity warnings stay silent while no core exists, and name a disconnected object and a dead end apart", () => {
  assert.deepEqual(objectWarnings({ reach: null }), []);
  assert.deepEqual(objectWarnings({ reach: "core" }), []);
  // Regression: a dead end a skier reaches from the core was also called disconnected from it.
  assert.deepEqual(objectWarnings({ reach: "dead_end" }), ["One-way trip"]);
  assert.deepEqual(objectWarnings({ reach: "disconnected" }), ["Disconnected from the core area"]);
});

await test("a slope that needs pushing says how much, after its connectivity warnings", () => {
  assert.deepEqual(slopeWarnings({ reach: "core", push: null, earthwork: null }), []);
  assert.deepEqual(slopeWarnings({ reach: "disconnected", push: 12.4, earthwork: null }), [
    "Disconnected from the core area",
    `Needs pushing: ${fmtM(12.4)}`,
  ]);
});

await test("a slope with heavy earthwork says how deep a side cut it needs and over how long, after its push", () => {
  const cut = { height: 4.83, length: 1234 };
  assert.deepEqual(slopeWarnings({ reach: "core", push: 9, earthwork: cut }), [
    `Needs pushing: ${fmtM(9)}`,
    fmtCut(cut),
  ]);
  assert.equal(fmtCut(cut), "🚜 Heavy earthwork: up to 4.8 m vertical side cut over 1,234 m");
});

await test("each of the three run classes has its own colour; any other class is a broken contract", () => {
  assert.equal(colourOf("blue"), "blue");
  assert.equal(colourOf("red"), "red");
  assert.equal(colourOf("black"), "black");
  assert.deepEqual(kmByColour({ blue: 2, red: 0, black: 0.75 }), {
    blue: 2,
    red: 0,
    black: 0.75,
  });
  // Regression: the classes were named easy, intermediate and advanced; only blue, red and black exist.
  assert.throws(() => colourOf("easy"));
  assert.throws(() => colourOf("intermediate"));
  assert.throws(() => colourOf("advanced"));
  assert.throws(() => colourOf("novice"));
  assert.throws(() => colourOf("expert"));
  assert.throws(() => colourOf("freeride"));
});

await test("search folds case and accents", () => {
  assert.deepEqual(
    searchIndex(index, "grunten", 8).map((row) => row[0]),
    [GRUENTEN],
  );
  assert.deepEqual(searchIndex(index, "  ", 8), []);
});

await test("choosing a resort fetches exactly that resort, never an overlapping neighbour, and nothing already loaded", () => {
  // Regression: Ischgl brought Galtür along because their bounding boxes overlap by a few hundred metres.
  const chosen = index.find((row) => row[0] === GRUENTEN);
  if (chosen === undefined) {
    throw new Error("the fixture index lacks Grünten");
  } else if (chosen !== undefined) {
    assert.deepEqual(areasToFetch(chosen, new Set()), [GRUENTEN]);
    assert.deepEqual(areasToFetch(chosen, new Set([KRANZEGG])), [GRUENTEN]);
    assert.deepEqual(areasToFetch(chosen, new Set([GRUENTEN])), []);
  } else {
    throw new Error("unreachable: the fixture index holds Grünten or not");
  }
});

await test("a proposal can be accepted once nothing it depends on is pending", () => {
  const first = { id: "p1", depends_on: [] };
  const second = { id: "p2", depends_on: ["p1"] };
  const proposals = [first, second];
  assert.ok(canAccept(first, proposals));
  assert.ok(!canAccept(second, proposals));
  assert.ok(canAccept(second, [second]));
});

await test("slopes become one feature per segment carrying that segment's real width in zoom-0 pixels", () => {
  /** @type {Parameters<typeof slopeSegments>[0][number]} */
  const slope = {
    id: "s1",
    class: "red",
    coords: [
      [10, 47, 2000],
      [10.001, 47, 1990],
      [10.002, 47, 1980],
    ],
    width: [20, 30, 40],
  };
  const { features } = slopeSegments([slope], {});
  assert.equal(features.length, 2);
  assert.equal(itemAt(features, 0).properties.colour, "#d1242f");
  const { k: zoomZeroWidth } = itemAt(features, 1).properties;
  assert.ok(Math.abs(zoomZeroWidth / pxPerMetreZ0(47) - 35) < 1e-9);
  // On the 512-px world of zoom 0, one equatorial metre at zoom 22 spans 512 * 2^22 / 40075016.686 px.
  assert.ok(Math.abs(pxPerMetreZ0(0) * 2 ** 22 - 53.59) < 0.01);
});

await test("walk connections are drawn from their own end coordinates", () => {
  const { features } = hubLinkFeatures({
    hub_links: [{ a: "n1", b: "v3:s12", a_lonlat: [10, 47], b_lonlat: [10.1, 47], both_ways: false }],
  });
  assert.deepEqual(itemAt(features, 0).geometry.coordinates, [
    [10, 47],
    [10.1, 47],
  ]);
  assert.equal(itemAt(features, 0).properties.both, false);
});

await test("a slope is one ribbon, the polygon between its left and its right edge, in its colour", () => {
  const ribbon = slopeRibbon({ id: "s1", class: "blue" }, [
    [
      [10, 47.0001, 2000],
      [10.001, 47.0001, 1990],
    ],
    [
      [10, 46.9999, 2000],
      [10.001, 46.9999, 1990],
    ],
  ]);
  assert.deepEqual(ribbon.properties, { id: "s1", colour: "#1f6feb" });
  assert.deepEqual(ribbon.geometry.coordinates, [
    [
      [10, 47.0001],
      [10.001, 47.0001],
      [10.001, 46.9999],
      [10, 46.9999],
      [10, 47.0001],
    ],
  ]);
});

// Metres per degree of latitude, and of longitude at 47 N.
const M_PER_LAT = 40_075_016.686 / 360;
const M_PER_LON = M_PER_LAT * Math.cos((47 * Math.PI) / 180);

/**
 * A node of a test state.
 * @param {string} id - its id
 * @param {number} lon - its longitude
 * @param {number} lat - its latitude
 */
const planNode = (id, lon, lat) => ({ id, lon, lat, z: 1000, degree: 1, is_station: true });

/**
 * A lift of a test state, with only what the map's lift lines and station dots read.
 * @param {string} id - its id
 * @param {[string, string]} ends - its bottom and top node
 * @param {[number, number][]} stations - its bottom and top station, lon and lat
 */
const dotLift = (id, [bottom, top], stations) => ({
  id,
  bottom,
  top,
  cable: stations.map(([lon, lat], k) => /** @type {[number, number, number]} */ ([lon, lat, 1000 + 100 * k])),
});

// A node three lifts share: one whose station stands on it, running east; one whose station the planner moved 30 m forward into its line, running north; and one whose station it moved 10 m aside, east, its line running north.
const HUB_STATE = /** @type {import("../../../docs/js/protocol.mjs").State} */ (
  /** @type {unknown} */ ({
    nodes: [
      planNode("n1", 10, 47),
      planNode("n2", 10.01, 47),
      planNode("n3", 10, 47.01),
      planNode("n4", 10.0002, 47.01),
    ],
    lifts: [
      dotLift(
        "east",
        ["n1", "n2"],
        [
          [10, 47],
          [10.01, 47],
        ],
      ),
      dotLift(
        "forward",
        ["n1", "n3"],
        [
          [10, 47 + 30 / M_PER_LAT],
          [10, 47.01],
        ],
      ),
      dotLift(
        "aside",
        ["n1", "n4"],
        [
          [10 + 10 / M_PER_LON, 47],
          [10 + 10 / M_PER_LON, 47.01],
        ],
      ),
    ],
  })
);

await test("a lift's line on the map runs on from a station the planner moved to its node, level at the rope's height, and starts at a station on its node", () => {
  const nodes = nodeById(HUB_STATE);
  const [east, forward] = HUB_STATE.lifts;
  assert.ok(east !== undefined && forward !== undefined);
  assert.deepEqual(liftLine(east, nodes), east.cable);
  assert.deepEqual(liftLine(forward, nodes), [[10, 47, 1000], ...forward.cable]);
});

await test("a shared node shows one dot per station at its rim where its lift's line leaves it, at every zoom", () => {
  const dots = stationDotFeatures(HUB_STATE, 9).features;
  assert.equal(dots.length, 3, "the three stations of the shared node, none at the lifts' other ends");
  for (const dot of dots) {
    assert.deepEqual(dot.geometry.coordinates, [10, 47], "every dot stands at its node and is pushed out to the rim");
  }
  const [east, forward, aside] = dots.map((dot) => dot.properties);
  assert.ok(east !== undefined && forward !== undefined && aside !== undefined);
  for (const zoom of [10, 14, 18, 22]) {
    assert.ok(Math.abs(Number(east[`rim${String(zoom)}`]) - 90) < 1e-6, "east along its line from its node");
    assert.ok(Math.abs(Number(forward[`rim${String(zoom)}`])) < 1e-6, "north along its line through its moved station");
  }
  // Zoomed out the rim lies some 470 m out, where the line north of the station 10 m east crosses it; zoomed in it lies a few centimetres out, on the way from the node to the station.
  assert.ok(Math.abs(Number(aside["rim10"]) - (Math.asin(10 / 469) * 180) / Math.PI) < 0.1);
  assert.ok(Math.abs(Number(aside["rim22"]) - 90) < 1e-6);
});

/**
 * A slope of a test state, with only what a route leg reads.
 * @param {string} id - its id
 * @param {string} name - its name
 * @param {string} runClass - its class
 */
const legSlope = (id, name, runClass) => ({ id, name, class: runClass });

/**
 * A route of a test, with only the criteria it wins.
 * @param {import("../../../docs/js/protocol.mjs").Criterion[]} criteria - the criteria
 * @returns {import("../../../docs/js/protocol.mjs").Route} the route
 */
const wonRoute = (criteria) =>
  /** @type {import("../../../docs/js/protocol.mjs").Route} */ (/** @type {unknown} */ ({ criteria }));

await test("a route leg reads as a lift by its type's icon and name, or as its first three slopes and walks", () => {
  const state = /** @type {import("../../../docs/js/protocol.mjs").State} */ (
    /** @type {unknown} */ ({
      slopes: [
        legSlope("s1", "Talabfahrt", "blue"),
        legSlope("s2", "Talabfahrt", "red"),
        legSlope("s3", "Velillscharte", "black"),
        legSlope("s4", "Höllenkar", "black"),
      ],
      lifts: [{ id: "l1", name: "Silvrettabahn", type: "gondola" }],
    })
  );
  assert.equal(routeLegText({ kind: "lift", id: "l1" }, state), "🚡 Silvrettabahn");
  assert.equal(routeLegText({ kind: "lift_down", id: "l1" }, state), "🚡 Silvrettabahn (down)");
  // Two adjacent slopes of one name stay two parts, each after its own difficulty's dot; a walk is never named.
  assert.equal(
    routeLegText(
      {
        kind: "ski",
        parts: [
          { kind: "slope", id: "s1" },
          { kind: "slope", id: "s2" },
          { kind: "walk", id: "" },
        ],
      },
      state,
    ),
    "⛷️ 🔵 Talabfahrt · 🔴 Talabfahrt",
  );
  // A leg of more slopes than it names ends in an ellipsis.
  assert.equal(
    routeLegText(
      {
        kind: "ski",
        parts: [
          { kind: "slope", id: "s1" },
          { kind: "slope", id: "s2" },
          { kind: "slope", id: "s3" },
          { kind: "slope", id: "s4" },
        ],
      },
      state,
    ),
    "⛷️ 🔵 Talabfahrt · 🔴 Talabfahrt · ⚫ Velillscharte …",
  );
  // Regression: a leg of walks alone read "⛷️ 🚶 Walk"; walks are internal, so such a leg is not listed at all.
  assert.deepEqual(
    routeLines(
      [
        { kind: "lift", id: "l1" },
        { kind: "ski", parts: [{ kind: "walk", id: "" }] },
        {
          kind: "ski",
          parts: [
            { kind: "walk", id: "" },
            { kind: "slope", id: "s1" },
          ],
        },
      ],
      state,
    ),
    ["🚡 Silvrettabahn", "⛷️ 🔵 Talabfahrt"],
  );
  // A leg naming an object the state does not hold is a broken contract.
  assert.throws(() => routeLegText({ kind: "lift", id: "gone" }, state));
});

await test("a route's colour and best-for sentence follow the first criterion it wins and its cap", () => {
  // A route that wins both criteria is drawn in the colour of the fewest lifts.
  assert.deepEqual(routeRgba(wonRoute(["fewest_lifts", "shortest_slope"])), [0, 200, 210, 150]);
  assert.deepEqual(routeRgba(wonRoute(["shortest_slope"])), [240, 200, 20, 150]);
  assert.equal(
    routeBestFor(wonRoute(["fewest_lifts", "shortest_slope"]), "red"),
    "Best for: fewest lifts, shortest slope · max red",
  );
  assert.equal(routeBestFor(wonRoute(["shortest_slope"]), "black"), "Best for: shortest slope · max black");
});

await test("extrema and box unions stream over any number of values and refuse an empty input", () => {
  // Regression: Math.min(...values) passed whole coordinate arrays as argument lists, which the engine caps.
  const many = Array.from({ length: 1_000_000 }, (_value, position) => (-1) ** position * position);
  assert.deepEqual(extremaOf(many), { min: -999_999, max: 999_998 });
  assert.deepEqual(extremaOf([3]), { min: 3, max: 3 });
  assert.throws(() => extremaOf([]), /no values/u);
  const boxes = Array.from({ length: 300_000 }, (_value, position) => ({
    west: position,
    south: -position,
    east: position + 1,
    north: 1 - position,
  }));
  assert.deepEqual(union(boxes), { west: 0, south: -299_999, east: 300_000, north: 1 });
  assert.throws(() => union([]), /no values/u);
});
