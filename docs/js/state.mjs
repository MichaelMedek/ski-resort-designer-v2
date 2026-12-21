/*
Pure view-model helpers: everything the UI derives from the worker's state for display, and nothing that plans.
No DOM access, so node --test covers them directly.
*/
import { CLASS_COLOUR, COLOUR_HEX, LIFT_NAME, LIFT_PLURAL, LIFT_TYPES, lookup } from "./planner.mjs";
import { COVERAGE } from "./eurodem.mjs";
import { ContractError } from "./hf.mjs";
import { itemAt } from "./strict.mjs";

/**
 * A row of the search index: [id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km].
 * @typedef {[string, string, string, number, number, [number, number, number, number], number, number]} IndexRow
 */
/**
 * A row of the unassigned-cell list: [cell, [w, s, e, n]].
 * @typedef {[string, [number, number, number, number]]} CellRow
 */
/**
 * The geometry of an area feature: a line, or a lift drawn as several parts.
 * @typedef {{type: "LineString", coordinates: LonLat[]} | {type: "MultiLineString", coordinates: LonLat[][]}} AreaGeometry
 */
/**
 * A lift or run of an area file.
 * @typedef {{type: "Feature", properties: {kind: string, id: string}, geometry: AreaGeometry}} AreaFeature
 */
/**
 * An area or unassigned-cell file.
 * @typedef {{type: "FeatureCollection", id: string, name: string, bbox: [number, number, number, number], features: AreaFeature[]}} Area
 */
/**
 * @typedef {import("./protocol.mjs").Box} Box
 * @typedef {import("./protocol.mjs").LonLat} LonLat
 * @typedef {import("./planner.mjs").Colour} Colour
 * @typedef {import("./planner.mjs").LiftType} LiftType
 * @typedef {import("./protocol.mjs").LiftNote} LiftNote
 */

/**
 * A GeoJSON line.
 * @typedef {{type: "LineString", coordinates: number[][]}} LineGeometry
 */
/**
 * A GeoJSON point.
 * @typedef {{type: "Point", coordinates: number[]}} PointGeometry
 */
/**
 * A GeoJSON feature with the given properties and geometry.
 * @template P, G
 * @typedef {{type: "Feature", properties: P, geometry: G}} Feature
 */
/**
 * A GeoJSON feature collection.
 * @template F
 * @typedef {{type: "FeatureCollection", features: F[]}} Collection
 */
/**
 * The properties of a slope segment: its object id, colour, zoom-0 width `k` and, for proposals, whether it is current.
 * @typedef {{id: string, colour: string, k: number, current?: boolean}} SegmentProperties
 */
/**
 * The properties of a node: its id, whether it is a station and whether it is selected.
 * @typedef {{id: string, station: boolean, selected?: boolean}} NodeProperties
 */
/**
 * The slope segments of the map.
 * @typedef {Collection<Feature<SegmentProperties, LineGeometry>>} SegmentCollection
 */
/**
 * The nodes of the map.
 * @typedef {Collection<Feature<NodeProperties, PointGeometry>>} NodeCollection
 */

// The zoom levels of the width stops: every second level from 10 to 22.
const FIRST_STOP = 10;
const LAST_STOP = 22;
const STOP_STEP = 2;
const WIDTH_STOPS = Array.from(
  { length: (LAST_STOP - FIRST_STOP) / STOP_STEP + 1 },
  (_unused, index) => FIRST_STOP + STOP_STEP * index,
);
const MIN_LINE_PX = 1.5;
// Each zoom level doubles the pixels per metre.
const ZOOM_BASE = 2;

// WGS84 equator, the scale of MapLibre's web-mercator world.
const EARTH_CIRCUMFERENCE_M = 40_075_016.686;
// MapLibre's world width in pixels at zoom 0.
const WORLD_PX = 512;
const DEGREES_PER_HALF_TURN = 180;
// Index row fields.
const ROW_NAME = 1;
const ROW_BBOX = 5;
const ROW_LIFTS = 6;
const ROW_KM = 7;

/**
 * The difficulty colour of a run class.
 * @param {string} runClass - the run class
 * @returns {Colour} its colour
 * @throws {Error} for an unknown run class
 */
export const colourOf = (runClass) => lookup(CLASS_COLOUR, runClass, "run class");

/**
 * The display name of a lift type.
 * @param {string} type - the lift type
 * @returns {string} its name
 * @throws {Error} for an unknown lift type
 */
export const liftTypeName = (type) => lookup(LIFT_NAME, type, "lift type");

// --- numbers --------------------------------------------------------------------------------------------------------

const METRES_PER_KM = 1000;
const SECONDS_PER_MINUTE = 60;

/**
 * Metres, rounded to whole metres with thousands separators.
 * @param {number} metres - the distance or height
 * @returns {string} e.g. "1,234 m"
 */
export const fmtM = (metres) => `${Math.round(metres).toLocaleString("en-GB")} m`;

/**
 * Kilometres with one decimal.
 * @param {number} metres - the distance in metres
 * @returns {string} e.g. "1.2 km"
 */
export const fmtKm = (metres) => `${(metres / METRES_PER_KM).toFixed(1)} km`;

/**
 * Percent with one decimal.
 * @param {number} percent - the value in percent
 * @returns {string} e.g. "12.3 %"
 */
export const fmtPct = (percent) => `${percent.toFixed(1)} %`;

/**
 * A ride time as minutes and seconds.
 * @param {number} seconds - the duration in seconds
 * @returns {string} e.g. "4:05 min"
 */
export const fmtDuration = (seconds) => {
  const whole = Math.round(seconds);
  const minutes = Math.floor(whole / SECONDS_PER_MINUTE);
  return `${String(minutes)}:${String(whole % SECONDS_PER_MINUTE).padStart(2, "0")} min`;
};

// --- refusals, notes and warnings -------------------------------------------------------------------------------

const NODE_NOT_DELETABLE = Object.freeze({
  "lift station": "A lift station cannot be deleted this way: delete the lift itself.",
  "shared junction": "A junction shared with another path cannot be deleted this way: delete the path itself.",
  "sole segment": "This is the only segment of its path: delete the path itself.",
});

const NO_ROUTE = Object.freeze({
  separate: "No route connects these two nodes: they lie in networks no slope, lift or walk joins.",
  direction: "No route leads there: the end is reached only the other way, for example uphill where no lift goes.",
});

/**
 * A number of a refusal's detail.
 * @param {import("./protocol.mjs").Refusal["detail"]} detail - the detail
 * @param {string} key - the field
 * @returns {number} its value
 * @throws {Error} when the field is not a number
 */
const numberOf = (detail, key) => {
  const value = detail[key];
  if (typeof value !== "number") {
    throw new TypeError(`refusal detail ${key} is not a number`);
  }
  return value;
};

/**
 * The sentence of each refusal reason of the planner; a unit test checks the keys against the planner's enum both ways.
 * @type {Readonly<Record<string, (detail: import("./protocol.mjs").Refusal["detail"]) => string>>}
 */
export const REFUSALS = Object.freeze({
  // The certificate is present once some difficulty got a route at all; a sketch without any corridor has none.
  no_feasible_class: (detail) =>
    "best" in detail
      ? `No realistic slope can follow this sketch: the least steep 300 m section found is ${numberOf(detail, "best").toFixed(1)} %, cap ${numberOf(detail, "cap").toFixed(1)} %.`
      : "No realistic slope can follow this sketch: the terrain along it offers no descending line.",
  sketch_too_short: () => "A slope needs at least two distinct sketch points.",
  sketch_too_large: () => "This sketch is too long to route in the browser; draw a shorter one.",
  sketch_loop: () => "Both ends of this sketch snap to the same node; a slope must end elsewhere than it starts.",
  nothing_to_connect: () => "Draw the lasso over at least one station or slope end of two resorts to connect them.",
  lasso_too_large: () => "The lasso is too large to plan in the browser; draw a smaller one.",
  no_connection: () => "No chain of lifts with their own slopes joins these resorts inside the lasso; draw it wider.",
  line_profile: () =>
    "Real lifts climb all the way: the ground under this line rises above the top station or dips too far on the way up.",
  lift_too_short: (detail) =>
    `This lift is ${fmtM(numberOf(detail, "length"))} long; its type needs at least ${fmtM(numberOf(detail, "minimum"))}.`,
  same_station: () => "Both clicks hit the same station; a lift needs two different stations.",
  no_pylon_solution: () => "No pylon layout exists for this lift line, so the lift is not built.",
  outside_terrain: () => "This point lies outside the terrain data, so it has no elevation.",
  merge_span_too_large: (detail) =>
    `These nodes are ${fmtM(numberOf(detail, "span"))} apart; only nodes within ${fmtM(numberOf(detail, "limit"))} can be merged.`,
  merge_lift_stations: () => "A lift's two stations cannot become one node.",
  merge_no_descent: () => "A slope at these nodes cannot descend to the merged node, so they are not merged.",
  merge_closes_loop: () =>
    "These nodes belong to one path with other nodes between them; merging them would turn the path into a loop.",
  node_not_deletable: (detail) => lookup(NODE_NOT_DELETABLE, String(detail["why"]), "node_not_deletable reason"),
  not_adjacent: () => "Cut needs two neighbouring nodes joined by one segment.",
  insert_too_close: (detail) =>
    `Too close to an existing node: ${fmtM(numberOf(detail, "distance"))}, at least ${fmtM(numberOf(detail, "limit"))} needed.`,
  no_route: (detail) => lookup(NO_ROUTE, String(detail["why"]), "no_route reason"),
  same_node: () => "The start and the end of a route are the same node.",
  too_steep: (detail) =>
    `This slope would be ${numberOf(detail, "steep").toFixed(1)} % steep over 300 m, beyond the expert limit of ${numberOf(detail, "cap").toFixed(1)} %; that is no safe piste, so it is not built.`,
  no_valid_extension: () => "No valid extension in this area",
  proposal_depends: () => "This proposal builds on another one; accept that one first.",
  nothing_to_undo: () => "Nothing to undo.",
  invalid_capacity: () => "A capacity is a positive number of persons per hour.",
});

/**
 * The sentence the right panel shows for a refused action.
 * @param {import("./protocol.mjs").Refusal} refused - the refusal
 * @returns {string} the sentence
 * @throws {Error} for an unknown reason
 */
export const refusalSentence = (refused) => lookup(REFUSALS, refused.reason, "refusal reason")(refused.detail);

// Typical band (p10-p90) and extreme band (p1-p99) comparisons with real lifts of the same type.
const COMPARE = Object.freeze({
  length: { high: "longer than", low: "shorter than", bigHigh: "large", bigLow: "small" },
  inclination: { high: "steeper than", low: "flatter than", bigHigh: "steep", bigLow: "gentle" },
  vertical: { high: "more vertical rise than", low: "less vertical rise than", bigHigh: "big", bigLow: "small" },
});

/**
 * The comparison words and the size word of a lift note.
 * @param {string} field - the compared quantity
 * @param {string} band - high or low
 * @returns {[string, string]} the comparison and the size
 * @throws {Error} for an unknown field or band
 */
const compareWords = (field, band) => {
  const words = lookup(COMPARE, field, "lift comparison field");
  if (band === "high") {
    return [words.high, words.bigHigh];
  }
  if (band === "low") {
    return [words.low, words.bigLow];
  }
  throw new Error(`unknown lift comparison band ${band}`);
};

/**
 * A text with its first letter in upper case.
 * @param {string} text - the text
 * @returns {string} the capitalised text
 */
const capitalise = (text) => text.slice(0, 1).toUpperCase() + text.slice(1);

/**
 * A lift note or warning exactly as the planner writes it, {field, band} with two strings; any other shape is a broken contract.
 * @param {LiftNote} entry - the entry
 * @returns {LiftNote} the entry
 * @throws {TypeError} when the entry holds other keys or a value that is no string
 */
const checkedNote = (entry) => {
  if (Object.keys(entry).length !== 2 || typeof entry.field !== "string" || typeof entry.band !== "string") {
    throw new TypeError(`a lift note or warning is not {field, band}: ${JSON.stringify(entry)}`);
  }
  return entry;
};

/**
 * The sentence of a typical-band note.
 * @param {LiftNote} note - the note
 * @param {LiftType} type - the lift's type
 * @returns {string} the sentence
 */
export const noteSentence = (note, type) => {
  const [words, size] = compareWords(checkedNote(note).field, note.band);
  return `${capitalise(words)} 90 % of real ${LIFT_PLURAL[type]}: fine, just ${size}.`;
};

const PYLON_WARNINGS = Object.freeze({
  reduced_clearance: "No pylon layout meets the type's full clearance: built with reduced clearance.",
  doubled_span: "No pylon layout meets the type's spacing: built with doubled spans.",
  none: "No pylon layout exists for this real lift: drawn between its stations without pylons.",
});

/**
 * The sentence of an extreme-band warning or a pylon fallback.
 * @param {LiftNote} warning - the warning
 * @param {LiftType} type - the lift's type
 * @returns {string} the sentence
 */
export const liftWarningSentence = (warning, type) => {
  if (checkedNote(warning).field === "pylons") {
    return lookup(PYLON_WARNINGS, warning.band, "pylon warning");
  }
  const [words] = compareWords(warning.field, warning.band);
  return `${capitalise(words)} 99 % of real ${LIFT_PLURAL[type]}.`;
};

/**
 * Where a lift's capacity comes from, as its panel names it: a set one, published for a real lift or set by you with ✏️ Edit (a real lift's published and edited capacity look alike in the state), one estimated from its carriers, or the typical one of its type.
 * @type {Readonly<Record<string, (lift: Readonly<{source_id: string | null}>) => string>>}
 */
const CAPACITY_BASIS = Object.freeze({
  set: (lift) => {
    if (lift.source_id === null) {
      return "set by you";
    } else if (typeof lift.source_id === "string") {
      return "published or set";
    } else {
      throw new Error("unreachable: a source id is a string or null");
    }
  },
  carriers: () => "estimated from its carriers",
  type: () => "typical for its type",
});

/**
 * The basis of a lift's capacity as its panel names it.
 * @param {Readonly<{source_id: string | null, capacity_basis: string}>} lift - the lift
 * @returns {string} the words
 * @throws {Error} for a basis outside the planner's set
 */
export const capacityBasis = (lift) => lookup(CAPACITY_BASIS, lift.capacity_basis, "capacity basis")(lift);

/**
 * The connectivity warnings of a slope or lift, exactly as the object panel lists them.
 * @param {Readonly<{in_core: boolean | null, one_way: boolean | null}>} object - the slope or lift
 * @returns {string[]} the warnings
 */
export const objectWarnings = (object) => {
  const out = [];
  if (object.in_core === false) {
    out.push("Disconnected from the core area");
  }
  if (object.one_way === true) {
    out.push("One-way trip");
  }
  return out;
};

// --- lookups ---------------------------------------------------------------------------------------------------

/**
 * The slope or lift with the given id, or null when the state holds none.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {string} id - the object id
 * @returns {{kind: "slope", obj: import("./protocol.mjs").Slope} | {kind: "lift", obj: import("./protocol.mjs").Lift} | null} the object and its kind
 */
export const findObject = (state, id) => {
  const slope = state.slopes.find((candidate) => candidate.id === id);
  if (slope !== undefined) {
    return { kind: "slope", obj: slope };
  }
  const lift = state.lifts.find((candidate) => candidate.id === id);
  return lift === undefined ? null : { kind: "lift", obj: lift };
};

/**
 * The nodes by id.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {Map<string, import("./protocol.mjs").PlanNode>} each node under its id
 */
export const nodeById = (state) => new Map(state.nodes.map((node) => [node.id, node]));

/**
 * Whether a proposal can be accepted: nothing it builds on is still pending.
 * @param {Readonly<{depends_on: readonly string[]}>} proposal - the proposal
 * @param {readonly Readonly<{id: string}>[]} proposals - the pending proposals
 * @returns {boolean} true when it can be accepted
 */
export const canAccept = (proposal, proposals) => {
  const pending = new Set(proposals.map((other) => other.id));
  return proposal.depends_on.every((id) => !pending.has(id));
};

/**
 * Kilometres per difficulty colour, for the resort summary.
 * @param {Readonly<Record<string, number>>} kmByClass - kilometres per run class
 * @returns {Record<Colour, number>} kilometres per colour
 * @throws {Error} for an unknown run class
 */
export const kmByColour = (kmByClass) => {
  /** @type {Record<Colour, number>} */
  const out = { green: 0, blue: 0, red: 0, black: 0 };
  for (const [runClass, km] of Object.entries(kmByClass)) {
    out[colourOf(runClass)] += km;
  }
  return out;
};

/**
 * Lifts per type in the fixed display order, types without lifts left out.
 * @param {Readonly<Record<string, number>>} byType - number of lifts per type
 * @returns {[LiftType, number][]} the summary rows
 * @throws {Error} for an unknown lift type
 */
export const liftsByType = (byType) => {
  for (const type of Object.keys(byType)) {
    liftTypeName(type);
  }
  /** @type {[LiftType, number][]} */
  const rows = LIFT_TYPES.map((type) => [type, lookup(byType, type, "lift type")]);
  return rows.filter(([, count]) => count > 0);
};

// --- geometry for the renderer --------------------------------------------------------------------------------

/**
 * Pixels per metre at zoom 0 and the given latitude.
 * @param {number} lat - latitude in degrees
 * @returns {number} the scale
 */
export const pxPerMetreZ0 = (lat) =>
  WORLD_PX / (EARTH_CIRCUMFERENCE_M * Math.cos((lat * Math.PI) / DEGREES_PER_HALF_TURN));

/**
 * One feature per segment, so each segment carries its own real width.
 * @param {readonly Pick<import("./protocol.mjs").Slope, "id" | "class" | "coords" | "width">[]} slopes - the slopes
 * @param {Readonly<{current?: boolean}>} extra - properties every segment carries as well
 * @returns {SegmentCollection} the segments
 */
export const slopeSegments = (slopes, extra) => {
  /** @type {SegmentCollection["features"]} */
  const features = [];
  for (const slope of slopes) {
    const colour = COLOUR_HEX[colourOf(slope.class)];
    for (const [index, start] of slope.coords.slice(0, -1).entries()) {
      const end = itemAt(slope.coords, index + 1);
      const width = (itemAt(slope.width, index) + itemAt(slope.width, index + 1)) / 2;
      features.push({
        type: "Feature",
        properties: { id: slope.id, colour, k: width * pxPerMetreZ0((start[1] + end[1]) / 2), ...extra },
        geometry: { type: "LineString", coordinates: [start.slice(0, 2), end.slice(0, 2)] },
      });
    }
  }
  return { type: "FeatureCollection", features };
};

/**
 * Walk connections; an end may be an attachment point inside a run, so links carry their own end coordinates.
 * @param {Readonly<{hub_links: readonly import("./protocol.mjs").HubLink[]}>} state - the planner state
 * @returns {Collection<Feature<{both: boolean}, LineGeometry>>} the walk lines
 */
export const hubLinkFeatures = (state) => ({
  type: "FeatureCollection",
  features: state.hub_links.map((link) => ({
    type: "Feature",
    properties: { both: link.both_ways },
    geometry: { type: "LineString", coordinates: [link.a_lonlat, link.b_lonlat] },
  })),
});

/**
 * A MapLibre expression.
 * @typedef {import("../vendor/maplibre-gl/maplibre-gl.mjs").ExpressionSpecification} Expression
 */

/**
 * The line-width expression for features carrying `k` = width in pixels at zoom 0, plus a fixed halo in pixels.
 * @param {number} halo - the halo in pixels
 * @returns {Expression} the expression
 */
export const ribbonWidth = (halo) => {
  /**
   * The width stop of one zoom level.
   * @param {number} zoom - the zoom level
   * @returns {[number, Expression]} the zoom and the width there
   */
  const stop = (zoom) => [zoom, ["+", halo, ["max", MIN_LINE_PX, ["*", ["get", "k"], ZOOM_BASE ** zoom]]]];
  return ["interpolate", ["exponential", ZOOM_BASE], ["zoom"], ...WIDTH_STOPS.flatMap((zoom) => stop(zoom))];
};

/**
 * The nodes as points.
 * @param {readonly import("./protocol.mjs").PlanNode[]} nodes - the nodes
 * @returns {NodeCollection} the points
 */
export const nodeFeatures = (nodes) => ({
  type: "FeatureCollection",
  features: nodes.map((node) => ({
    type: "Feature",
    properties: { id: node.id, station: node.is_station },
    geometry: { type: "Point", coordinates: [node.lon, node.lat] },
  })),
});

/**
 * A polyline as one line feature, or none while it has fewer than two points.
 * @param {import("./protocol.mjs").LonLat[]} points - the polyline
 * @returns {Collection<Feature<object, LineGeometry>>} the line
 */
export const lineFeature = (points) => ({
  type: "FeatureCollection",
  features:
    points.length > 1
      ? [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: points } }]
      : [],
});

/**
 * Points as point features.
 * @param {import("./protocol.mjs").LonLat[]} points - the points
 * @returns {Collection<Feature<object, PointGeometry>>} the points
 */
export const pointFeatures = (points) => ({
  type: "FeatureCollection",
  features: points.map((point) => ({
    type: "Feature",
    properties: {},
    geometry: { type: "Point", coordinates: point },
  })),
});

// --- bounding boxes, search and resort choice -----------------------------------------------------------------

/**
 * A box from a [west, south, east, north] array.
 * @param {readonly [number, number, number, number]} bbox - the array form
 * @returns {import("./protocol.mjs").Box} the box
 */
export const bboxOf = ([west, south, east, north]) => ({ west, south, east, north });

/**
 * Whether two boxes overlap with a positive area.
 * @param {import("./protocol.mjs").Box} first - one box
 * @param {import("./protocol.mjs").Box} second - the other box
 * @returns {boolean} true when they overlap
 */
export const intersects = (first, second) =>
  first.west < second.east && first.east > second.west && first.south < second.north && first.north > second.south;

/**
 * Whether two boxes share at least one point, edges included.
 * @param {import("./protocol.mjs").Box} first - one box
 * @param {import("./protocol.mjs").Box} second - the other box
 * @returns {boolean} true when they touch or overlap
 */
export const touches = (first, second) =>
  first.west <= second.east && first.east >= second.west && first.south <= second.north && first.north >= second.south;

/**
 * Whether one box lies inside another, edges included.
 * @param {import("./protocol.mjs").Box} outer - the containing box
 * @param {import("./protocol.mjs").Box} inner - the contained box
 * @returns {boolean} true when inner lies inside outer
 */
export const contains = (outer, inner) =>
  outer.west <= inner.west && outer.east >= inner.east && outer.south <= inner.south && outer.north >= inner.north;

/**
 * A box grown by a margin on every side.
 * @param {import("./protocol.mjs").Box} box - the box
 * @param {number} margin - the margin in degrees
 * @returns {import("./protocol.mjs").Box} the padded box
 */
export const pad = (box, margin) => ({
  west: box.west - margin,
  south: box.south - margin,
  east: box.east + margin,
  north: box.north + margin,
});

/**
 * The least and greatest of the values in one streaming pass: a spread argument list would tie a valid input's size to the engine's argument limit.
 * @param {Iterable<number>} values - the values, at least one
 * @returns {{min: number, max: number}} their extrema
 * @throws {Error} when there is no value
 */
export const extremaOf = (values) => {
  const extrema = { min: Infinity, max: -Infinity, count: 0 };
  for (const value of values) {
    extrema.min = Math.min(extrema.min, value);
    extrema.max = Math.max(extrema.max, value);
    extrema.count += 1;
  }
  if (extrema.count === 0) {
    throw new Error("the extrema of no values are undefined");
  }
  return { min: extrema.min, max: extrema.max };
};

/**
 * The smallest box holding every given box, at least one; each box spans west to east and south to north.
 * @param {readonly import("./protocol.mjs").Box[]} boxes - the boxes
 * @returns {import("./protocol.mjs").Box} their union
 * @throws {Error} when there is no box
 */
export const union = (boxes) => {
  const lon = extremaOf(boxes.flatMap((box) => [box.west, box.east]));
  const lat = extremaOf(boxes.flatMap((box) => [box.south, box.north]));
  return { west: lon.min, south: lat.min, east: lon.max, north: lat.max };
};

/**
 * A name folded for matching: decomposed, without diacritics, lower case.
 * @param {string} text - the name
 * @returns {string} the folded name
 */
const fold = (text) =>
  text
    .normalize("NFD")
    .replaceAll(/\p{Diacritic}/gu, "")
    .toLowerCase();

/**
 * Index rows whose name contains the text (case- and accent-insensitive) and whose bbox lies inside the terrain.
 * Areas with neither a lift nor a downhill kilometre (nordic-only or empty alpinfans entries) give nothing to design with, so the search lists only areas with lifts or downhill slopes.
 * @param {readonly IndexRow[]} index - the search index
 * @param {string} text - the search text
 * @param {number} limit - the maximum number of matches
 * @returns {IndexRow[]} the matches
 */
export const searchIndex = (index, text, limit) => {
  const needle = fold(text.trim());
  return needle === ""
    ? []
    : index
        .filter(
          (row) =>
            (row[ROW_LIFTS] > 0 || row[ROW_KM] > 0) &&
            fold(row[ROW_NAME]).includes(needle) &&
            contains(COVERAGE, bboxOf(row[ROW_BBOX])),
        )
        .slice(0, limit);
};

/**
 * The areas a search loads: exactly the chosen resort, unless it is loaded already; other resorts are searched for.
 * @param {IndexRow} chosen - the chosen resort
 * @param {ReadonlySet<string>} loadedIds - the loaded area ids
 * @returns {string[]} the area ids to fetch
 */
export const areasToFetch = (chosen, loadedIds) => (loadedIds.has(chosen[0]) ? [] : [chosen[0]]);

/**
 * A feature's lines: one for a line, one per part for a lift drawn as several parts.
 * @param {AreaFeature} feature - the feature
 * @returns {LonLat[][]} its lines
 */
const linesOf = (feature) =>
  feature.geometry.type === "MultiLineString" ? feature.geometry.coordinates : [feature.geometry.coordinates];

/**
 * A feature's vertices, whether it is a line or a lift drawn as several parts.
 * @param {AreaFeature} feature - the feature
 * @returns {LonLat[]} its vertices
 */
const verticesOf = (feature) => linesOf(feature).flat();

/**
 * Whether a segment meets a box, edges included: the segment clipped to the box's slabs (Liang-Barsky) keeps a point.
 * @param {LonLat} start - one end
 * @param {LonLat} end - the other end
 * @param {Box} box - the box
 * @returns {boolean} true when some point of the segment lies in the box
 */
export const segmentMeetsBox = ([lon0, lat0], [lon1, lat1], box) => {
  const range = { enter: 0, leave: 1 };
  /**
   * Narrow the parameter range to one slab low <= p0 + t (p1 - p0) <= high.
   * @param {number} p0 - the coordinate at the start
   * @param {number} p1 - the coordinate at the end
   * @param {number} low - the slab's lower edge
   * @param {number} high - the slab's upper edge
   * @returns {boolean} true while some parameter remains
   */
  const clip = (p0, p1, low, high) => {
    const delta = p1 - p0;
    if (delta === 0) {
      return p0 >= low && p0 <= high;
    }
    const [first, second] = [(low - p0) / delta, (high - p0) / delta];
    range.enter = Math.max(range.enter, Math.min(first, second));
    range.leave = Math.min(range.leave, Math.max(first, second));
    return range.enter <= range.leave;
  };
  return clip(lon0, lon1, box.west, box.east) && clip(lat0, lat1, box.south, box.north);
};

/**
 * Whether a line meets a box, edges included: a single point counts as a degenerate segment.
 * @param {readonly LonLat[]} line - the line
 * @param {Box} box - the box
 * @returns {boolean} true when some point of the line lies in the box
 */
const lineMeetsBox = (line, box) =>
  line.length === 1
    ? segmentMeetsBox(itemAt(line, 0), itemAt(line, 0), box)
    : line.slice(1).some((end, index) => segmentMeetsBox(itemAt(line, index), end, box));

/**
 * The features of unassigned cells that reach into a loaded resort's box plus the margin.
 * A cell is a quarter degree wide, and only what lies at the resorts belongs to the load; a line counts when any of its segments crosses a box, even with every vertex outside it.
 * @template {Readonly<{features: AreaFeature[]}>} C
 * @param {readonly C[]} cells - the cells
 * @param {readonly Box[]} boxes - the resorts' boxes
 * @param {number} margin - the margin in degrees
 * @returns {C[]} the cells with only their near features
 */
export const clipCells = (cells, boxes, margin) => {
  const padded = boxes.map((box) => pad(box, margin));
  /**
   * Whether a feature reaches into one of the padded boxes.
   * @param {AreaFeature} feature - the feature
   * @returns {boolean} true when it is near a resort
   */
  const isNear = (feature) => linesOf(feature).some((line) => padded.some((box) => lineMeetsBox(line, box)));
  return cells.map((cell) => ({
    ...cell,
    features: cell.features.filter((feature) => isNear(feature)),
  }));
};

/**
 * The bounding box of every feature of the given collections, or null when they hold none.
 * @param {readonly Readonly<{features: readonly AreaFeature[]}>[]} collections - the collections
 * @returns {Box | null} their box
 */
export const featuresBox = (collections) => {
  const points = collections.flatMap((collection) => collection.features.flatMap((feature) => verticesOf(feature)));
  if (points.length === 0) {
    return null;
  }
  const lon = extremaOf(points.map((point) => point[0]));
  const lat = extremaOf(points.map((point) => point[1]));
  return { west: lon.min, south: lat.min, east: lon.max, north: lat.max };
};

/**
 * Unassigned cells whose bbox touches one of the resorts' own bboxes, a shared edge or corner included.
 * A cell loaded before is read again: only its features near the new resorts come with them, and the planner never imports a feature twice.
 * @param {readonly CellRow[]} unassigned - the cell list
 * @param {readonly Box[]} boxes - the resorts' boxes
 * @returns {string[]} the cell keys
 */
export const cellsTouching = (unassigned, boxes) =>
  unassigned.filter(([, cellBox]) => boxes.some((box) => touches(box, bboxOf(cellBox)))).map(([key]) => key);

/**
 * What the app needs of a design file before the planner reads it: its resort ids and the position of every node, to fetch its areas and terrain.
 * @typedef {object} DesignSummary
 * @property {string[]} resort_ids - the resorts it was designed on
 * @property {LonLat[]} nodes - the position of every node
 */

/**
 * Whether a parsed value is a JSON object.
 * @param {unknown} value - the parsed value
 * @returns {value is Readonly<Record<string, unknown>>} true for an object
 */
const isJsonObject = (value) => typeof value === "object" && value !== null && !Array.isArray(value);

/**
 * The position of one node of a design file.
 * @param {unknown} node - the parsed node
 * @param {string} id - its id
 * @returns {LonLat} its longitude and latitude
 * @throws {ContractError} when the node has no finite lon and lat
 */
const nodePosition = (node, id) => {
  const isPlaced =
    isJsonObject(node) &&
    typeof node["lon"] === "number" &&
    typeof node["lat"] === "number" &&
    Number.isFinite(node["lon"]) &&
    Number.isFinite(node["lat"]);
  const isUnplaced = !isPlaced;
  if (isPlaced) {
    return [Number(node["lon"]), Number(node["lat"])];
  } else if (isUnplaced) {
    throw new ContractError(`the design file's node ${id} has no finite lon and lat`);
  } else {
    throw new Error("unreachable: a node is placed or not");
  }
};

/**
 * The resort ids and node positions of a design file, read off the main thread; the planner checks the whole file again when it loads it.
 * @param {string} text - the design file
 * @returns {DesignSummary} its summary
 * @throws {ContractError} when the file is no JSON object with a resort_ids list of strings and a nodes object of placed nodes
 */
export const designSummary = (text) => {
  /**
   * @type {unknown}
   */
  const project = JSON.parse(text);
  const hasShape =
    isJsonObject(project) &&
    Array.isArray(project["resort_ids"]) &&
    project["resort_ids"].every((id) => typeof id === "string") &&
    isJsonObject(project["nodes"]);
  const lacksShape = !hasShape;
  if (hasShape) {
    return {
      resort_ids: /** @type {string[]} */ (project["resort_ids"]),
      nodes: Object.entries(/** @type {Readonly<Record<string, unknown>>} */ (project["nodes"])).map(([id, node]) =>
        nodePosition(node, id),
      ),
    };
  } else if (lacksShape) {
    throw new ContractError("the design file is no object with a resort_ids list of strings and a nodes object");
  } else {
    throw new Error("unreachable: a design file has its shape or not");
  }
};

/**
 * The legs of a route for the skier: consecutive steps on one object (a slope ridden across several of its sections, adjacent walks) are one leg. Steps are the same object only when their kind and id agree, never by display name: names are not unique, and a lift ridden down is another leg than its ride up.
 * @param {readonly import("./protocol.mjs").RouteStep[]} steps - the steps of the route
 * @returns {import("./protocol.mjs").RouteStep[]} the first step of each leg
 */
export const routeLegs = (steps) =>
  steps.filter((step, index) => {
    const isFirst = index === 0;
    const hasPrevious = !isFirst;
    if (isFirst) {
      return true;
    } else if (hasPrevious) {
      const previous = itemAt(steps, index - 1);
      return previous.kind !== step.kind || previous.id !== step.id;
    } else {
      throw new Error("unreachable: a step is the first or has a previous one");
    }
  });
