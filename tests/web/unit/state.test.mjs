// View-model helpers: sentences, resort choice, search and renderer geometry.
import {
  areasToFetch,
  canAccept,
  cellsTouching,
  clipCells,
  colourOf,
  dropCovered,
  segmentMeetsBox,
  featuresBox,
  hubLinkFeatures,
  kmByColour,
  liftWarningSentence,
  noteSentence,
  objectWarnings,
  pxPerMetreZ0,
  REFUSALS,
  refusalSentence,
  searchIndex,
  slopeSegments,
} from "../../../docs/js/state.mjs";
import { CLIENT_STAGES, STAGE_LABEL } from "../../../docs/js/loading.mjs";
import { itemAt } from "../../../docs/js/strict.mjs";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

/**
 * @typedef {import("../../../docs/js/state.mjs").Area} Area
 * @typedef {import("../../../docs/js/state.mjs").AreaFeature} AreaFeature
 * @typedef {import("../../../docs/js/state.mjs").CellRow} CellRow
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
  }
  const body = lines.slice(start + 1);
  const end = body.findIndex((line) => line !== "" && !line.startsWith(INDENT));
  return (end === -1 ? body : body.slice(0, end)).flatMap((line) => {
    const match = ENUM_MEMBER.exec(line);
    return match === null || match.groups === undefined ? [] : String(match.groups["value"]);
  });
};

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

/**
 * One area file of the fixture dataset.
 * @param {string} id - the area id
 * @returns {Area} the area
 */
const area = (id) =>
  /**
   * @type {Area}
   */
  (readJson(new URL(`areas/${id.slice(0, 2)}/${id}.geojson`, hf)));
const GRUENTEN = "7b2a59ce0b8fe5294ef35d77fe24f11f7f09c797";
const KRANZEGG = "25ee088e6dc7293a78ff6d3cbeef6526c5495df3";

/**
 * Order strings by their UTF-16 code units, as the default sort does.
 * @param {string} left - one string
 * @param {string} right - the other
 * @returns {number} negative, zero or positive
 */
const byCodeUnits = (left, right) => (left < right ? -1 : Number(left > right));

/**
 * The ids of the areas, in order.
 * @param {readonly { id: string }[]} areas - the areas
 * @returns {string[]} their ids
 */
const idsOf = (areas) => areas.map((item) => item.id);

/**
 * A run feature on the given line.
 * @param {string} id - the run id
 * @param {LonLat[]} coords - the line
 * @returns {AreaFeature} the feature
 */
const line = (id, coords) => ({
  type: "Feature",
  properties: { kind: "run", id },
  geometry: { type: "LineString", coordinates: coords },
});

await test("every refusal reason has its sentence, and the extension refusal reads exactly as the guide says", () => {
  const details = {
    no_feasible_class: { best: 30.42, cap: 20, class: "easy" },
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
    insert_too_close: { distance: 12, limit: 30 },
    no_route: {},
    same_node: {},
    no_valid_extension: {},
    proposal_depends: {},
    nothing_to_undo: {},
    invalid_capacity: {},
    line_profile: {},
    nothing_to_connect: {},
    no_connection: {},
    lasso_too_large: {},
    too_steep: { steep: 47.3, cap: 43.5 },
  };
  // Every reason of the planner's enum, and no other, has a sentence and a case here.
  const reasons = pythonEnum("RefusalReason").toSorted(byCodeUnits);
  assert.deepEqual(Object.keys(REFUSALS).toSorted(byCodeUnits), reasons);
  assert.deepEqual(Object.keys(details).toSorted(byCodeUnits), reasons);
  for (const [reason, detail] of Object.entries(details)) {
    assert.ok(refusalSentence({ reason, detail }).length > 0);
  }
  assert.equal(refusalSentence({ reason: "no_valid_extension", detail: {} }), "No valid extension in this area");
  assert.match(
    refusalSentence({ reason: "no_feasible_class", detail: details.no_feasible_class }),
    /the least steep 300 m section found is 30\.4 %, cap 20\.0 %\.$/u,
  );
  for (const why of ["lift station", "shared junction", "sole segment"]) {
    assert.match(refusalSentence({ reason: "node_not_deletable", detail: { why } }), /delete the/u);
  }
  assert.throws(() => refusalSentence({ reason: "something_else", detail: {} }));
  assert.throws(() => refusalSentence({ reason: "node_not_deletable", detail: { why: "unknown" } }));
});

await test("every progress stage of the planner has its label, and every other label is a stage of the app itself", () => {
  const planner = pythonEnum("Stage");
  assert.deepEqual(
    Object.keys(STAGE_LABEL).toSorted(byCodeUnits),
    [...planner, ...CLIENT_STAGES].toSorted(byCodeUnits),
  );
  assert.deepEqual(
    planner.filter((stage) => CLIENT_STAGES.some((own) => own === stage)),
    [],
  );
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
  // A proposal lift carries the same {field, band} entries; any other shape is a broken contract.
  assert.match(liftWarningSentence({ field: "pylons", band: "doubled_span" }, "chairlift"), /doubled spans/u);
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

await test("connectivity warnings stay silent while no core exists", () => {
  assert.deepEqual(objectWarnings({ in_core: null, one_way: null }), []);
  assert.deepEqual(objectWarnings({ in_core: false, one_way: true }), [
    "Disconnected from the core area",
    "One-way trip",
  ]);
});

await test("advanced and expert runs are both black; an unknown class is a broken contract", () => {
  assert.equal(colourOf("advanced"), "black");
  assert.equal(colourOf("expert"), "black");
  assert.deepEqual(kmByColour({ novice: 1, easy: 2, advanced: 0.5, expert: 0.25 }), {
    green: 1,
    blue: 2,
    red: 0,
    black: 0.75,
  });
  assert.throws(() => colourOf("freeride"));
});

await test("search folds case and accents and lists only areas inside the terrain coverage", () => {
  assert.deepEqual(
    searchIndex(index, "grunten", 8).map((row) => row[0]),
    [GRUENTEN],
  );
  assert.deepEqual(searchIndex(index, "  ", 8), []);
  /** @type {IndexRow[]} */
  const outside = [["x", "Grünten Nord", "DE", 18, 50, [18, 50, 18.1, 50.1], 1, 1]];
  assert.deepEqual(searchIndex(outside, "Grünten", 8), []);
});

await test("choosing a resort fetches exactly that resort, never an overlapping neighbour, and nothing already loaded", () => {
  // Regression: Ischgl brought Galtür along because their bounding boxes overlap by a few hundred metres.
  const chosen = index.find((row) => row[0] === GRUENTEN);
  if (chosen === undefined) {
    throw new Error("the fixture index lacks Grünten");
  }
  assert.deepEqual(areasToFetch(chosen, new Set()), [GRUENTEN]);
  assert.deepEqual(areasToFetch(chosen, new Set([KRANZEGG])), [GRUENTEN]);
  assert.deepEqual(areasToFetch(chosen, new Set([GRUENTEN])), []);
});

await test("an umbrella or duplicate area whose features all come with other areas is dropped", () => {
  const gruenten = area(GRUENTEN);
  const kranzegg = area(KRANZEGG);
  const umbrella = {
    ...gruenten,
    id: "umbrella",
    features: [
      ...gruenten.features,
      ...kranzegg.features.map((feature) => ({
        ...feature,
        properties: { ...feature.properties, id: `${feature.properties.id}#1` },
      })),
    ],
  };
  assert.deepEqual(idsOf(dropCovered([umbrella, gruenten, kranzegg], [])), [gruenten.id, kranzegg.id]);
  assert.deepEqual(idsOf(dropCovered([gruenten], [gruenten])), []);
  assert.deepEqual(idsOf(dropCovered([gruenten, kranzegg], [])), [gruenten.id, kranzegg.id]);
});

await test("an area whose distinct features only share ids with another area's features is kept", () => {
  // Regression: alpinfans ids are not unique, so matching by base id alone dropped areas with features of their own.
  const gruenten = area(GRUENTEN);
  /** @type {Area} */
  const twin = {
    ...gruenten,
    id: "twin",
    features: gruenten.features.map((feature) => ({
      ...feature,
      geometry: {
        type: "LineString",
        coordinates: [
          [0, 0],
          [1, 1],
        ],
      },
    })),
  };
  assert.deepEqual(idsOf(dropCovered([gruenten, twin], [])), [gruenten.id, "twin"]);
});

await test("a chosen area with no mapped lines is still loaded, never silently skipped", () => {
  // Regression: an empty feature set counted as covered, so choosing such a resort loaded nothing.
  const empty = { ...area(GRUENTEN), id: "empty", features: [] };
  assert.deepEqual(idsOf(dropCovered([empty], [area(KRANZEGG)])), ["empty"]);
});

await test("the search lists no area without a lift or a downhill kilometre", () => {
  // Regression: an empty alpinfans entry ("Silvretta Arena Ischgl/Samnaun", 0 lifts, 0 km) showed as a second Ischgl.
  /** @type {IndexRow[]} */
  const rows = [
    ["a", "Ischgl/Samnaun", "AT", 10.3, 46.9, [10.28, 46.92, 10.4, 47.01], 46, 156.8],
    ["b", "Silvretta Arena Ischgl/Samnaun", "AT", 10.3, 46.9, [10.3, 46.94, 10.36, 46.99], 0, 0],
  ];
  assert.deepEqual(
    searchIndex(rows, "ischgl", 8).map((row) => row[0]),
    ["a"],
  );
});

await test("unassigned cells are fetched when they touch the resorts", () => {
  /** @type {CellRow[]} */
  const cells = [
    ["1_1", [10, 47, 10.25, 47.25]],
    ["1_2", [11, 47, 11.25, 47.25]],
  ];
  const box = { west: 10.2, south: 47.1, east: 10.3, north: 47.2 };
  assert.deepEqual(cellsTouching(cells, [box]), ["1_1"]);
});

await test("an unassigned cell brings only the features that reach into the resort, and the window fits them", () => {
  // Regression: a quarter-degree cell was imported whole and the window grew to its full extent.
  const cell = {
    type: "FeatureCollection",
    id: "cell:x",
    features: [
      line("near", [
        [10.21, 47.1],
        [10.3, 47.12],
      ]),
      line("far", [
        [10.9, 47.2],
        [10.95, 47.21],
      ]),
    ],
  };
  const resort = { west: 10.1, south: 47.05, east: 10.25, north: 47.15 };
  const [clipped] = clipCells([cell], [resort], 0.05);
  if (clipped === undefined) {
    throw new Error("clipping dropped the cell");
  }
  assert.deepEqual(
    clipped.features.map((feature) => feature.properties.id),
    ["near"],
  );
  assert.deepEqual(featuresBox([clipped]), { west: 10.21, south: 47.1, east: 10.3, north: 47.12 });
  assert.equal(featuresBox([{ features: [] }]), null);
});

await test("two distant resorts bring only the cells each resort's own box touches", () => {
  // Regression: cells were picked from the union box of all resorts, which also swept in every cell between them.
  /** @type {CellRow[]} */
  const cells = [
    ["a", [10, 47, 10.25, 47.25]],
    ["between", [10.5, 47, 10.75, 47.25]],
    ["b", [11, 47, 11.25, 47.25]],
  ];
  const west = { west: 10.1, south: 47.1, east: 10.2, north: 47.2 };
  const east = { west: 11.1, south: 47.1, east: 11.2, north: 47.2 };
  assert.deepEqual(cellsTouching(cells, [west, east]), ["a", "b"]);
});

await test("a line crossing the resort with every vertex outside it still comes with the resort", () => {
  // Regression: features were kept by their vertices only, so a long segment straight across the box was dropped.
  const resort = { west: 10.1, south: 47.1, east: 10.2, north: 47.2 };
  const cell = {
    type: "FeatureCollection",
    id: "cell:x",
    features: [
      line("across", [
        [10, 47.15],
        [10.3, 47.15],
      ]),
      line("diagonal-miss", [
        [10.24, 47.1],
        [10.3, 47.16],
      ]),
      line("diagonal-cut", [
        [10.05, 47.12],
        [10.15, 47.25],
      ]),
    ],
  };
  const [clipped] = clipCells([cell], [resort], 0);
  if (clipped === undefined) {
    throw new Error("clipping dropped the cell");
  }
  assert.deepEqual(
    clipped.features.map((feature) => feature.properties.id),
    ["across", "diagonal-cut"],
  );
  assert.ok(segmentMeetsBox([10.15, 47], [10.15, 47.3], resort));
  assert.ok(!segmentMeetsBox([10.21, 47], [10.21, 47.3], resort));
  assert.ok(segmentMeetsBox([10.2, 47.3], [10.2, 47.25], { ...resort, north: 47.25 }));
});

await test("a cell that only shares an edge or a corner with the resort is fetched too", () => {
  /** @type {CellRow[]} */
  const cells = [
    ["edge", [10.25, 47, 10.5, 47.25]],
    ["corner", [10.25, 47.25, 10.5, 47.5]],
    ["apart", [10.5, 47, 10.75, 47.25]],
  ];
  const box = { west: 10.1, south: 47.1, east: 10.25, north: 47.25 };
  assert.deepEqual(cellsTouching(cells, [box]), ["edge", "corner"]);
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
    class: "intermediate",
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
