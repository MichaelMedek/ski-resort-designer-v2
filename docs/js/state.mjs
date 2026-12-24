/*
Pure view-model helpers: everything the UI derives from the worker's state for display, and nothing that plans.
No DOM access, so node --test covers them directly.
*/
import {
  COLOUR_EMOJI,
  COLOUR_HEX,
  LIFT_EMOJI,
  LIFT_NAME,
  LIFT_PLURAL,
  LIFT_TYPES,
  ROUTE_CRITERIA,
  ROUTE_PREVIEW,
  ROUTE_ALPHA,
  ROUTE_HEX,
  isColour,
  lookup,
} from "./planner.mjs";
import { itemAt, unreachable } from "./strict.mjs";

/**
 * A row of the search index: [id, name, cc, lng, lat, [w, s, e, n], nLifts, downhill_km].
 * @typedef {[string, string, string, number, number, [number, number, number, number], number, number]} IndexRow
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
 * A named terrain point of an area's place layer: name, kind, lon, lat and EuroDEM elevation.
 * @typedef {[string, string, number, number, number]} AreaPlace
 */
/**
 * An area file: its lift and run features and its place layer.
 * @typedef {{type: "FeatureCollection", id: string, name: string, bbox: [number, number, number, number], features: AreaFeature[], places: AreaPlace[]}} Area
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
 * @typedef {{id: string, fid: string, colour: string, k: number, current?: boolean}} SegmentProperties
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

/**
 * The difficulty colour of a run class the worker named: the class itself, as the run classes are the colours.
 * @param {string} runClass - the run class
 * @returns {Colour} its colour
 */
export const colourOf = (runClass) => {
  if (isColour(runClass)) {
    return runClass;
  } else if (!isColour(runClass)) {
    throw new Error(`unknown run class ${runClass}`);
  } else {
    throw new Error("unreachable: a run class is a colour or not");
  }
};

/**
 * The display name of a lift type.
 * @param {string} type - the lift type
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
 * The heavy-earthwork warning: the deepest vertical side cut to the decimetre and the length that needs it.
 * @param {import("./protocol.mjs").SideCut} cut - the side cut
 * @returns {string} e.g. "🚜 Heavy earthwork: up to 4.8 m vertical side cut over 120 m"
 */
export const fmtCut = (cut) =>
  `🚜 Heavy earthwork: up to ${cut.height.toFixed(1)} m vertical side cut over ${fmtM(cut.length)}`;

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
  neither:
    "No route leads between these two nodes either way: they share a network, but nothing in it leads from one to the other.",
});

/**
 * A number of a refusal's detail.
 * @param {import("./protocol.mjs").Refusal["detail"]} detail - the detail
 * @param {string} key - the field
 */
const numberOf = (detail, key) => {
  const value = detail[key];
  if (typeof value !== "number") {
    throw new TypeError(`refusal detail ${key} is not a number`);
  } else if (typeof value === "number") {
    return value;
  } else {
    throw new Error("unreachable: a refusal detail is a number or not");
  }
};

/**
 * The sentence of each refusal reason of the planner; a unit test checks the keys against the planner's enum both ways.
 * @type {Readonly<Record<string, (detail: import("./protocol.mjs").Refusal["detail"]) => string>>}
 */
export const REFUSALS = Object.freeze({
  // The certificate is present once some difficulty got a route at all; a sketch without any corridor has none.
  no_feasible_class: (detail) => {
    const hasCertificate = "best" in detail;
    const hasNoCertificate = !hasCertificate;
    if (hasCertificate) {
      return `No realistic slope can follow this sketch: the least steep 300 m section found is ${numberOf(detail, "best").toFixed(1)} %, cap ${numberOf(detail, "cap").toFixed(1)} %.`;
    } else if (hasNoCertificate) {
      return "No realistic slope can follow this sketch: the terrain along it offers no descending line.";
    } else {
      throw new Error("unreachable: a refusal carries the certificate or not");
    }
  },
  sketch_too_short: () => "A slope needs at least two distinct sketch points.",
  sketch_too_large: () => "This sketch is too long to route in the browser; draw a shorter one.",
  sketch_loop: () => "Both ends of this sketch snap to the same node; a slope must end elsewhere than it starts.",
  nothing_to_connect: () => "Draw the lasso over at least one station or slope end of two resorts to connect them.",
  lasso_too_large: () => "The lasso is too large to plan in the browser; draw a smaller one.",
  no_lift_fits: () =>
    "Not even a gondola or aerial tram that skiers also ride down fits between these resorts inside the lasso; draw it wider.",
  line_profile: () =>
    "Real lifts climb all the way: the ground under this line rises above the top station or dips too far on the way up.",
  lift_too_short: (detail) =>
    `This lift is ${fmtM(numberOf(detail, "length"))} long; its type needs at least ${fmtM(numberOf(detail, "minimum"))}.`,
  same_station: () => "Both clicks hit the same station; a lift needs two different stations.",
  no_pylon_solution: () => "No pylon layout exists for this lift line, so the lift is not built.",
  outside_terrain: () =>
    "This lies outside the loaded terrain, so it has no elevation; click an edge of the terrain to load the range beyond it.",
  merge_span_too_large: (detail) =>
    `These nodes are ${fmtM(numberOf(detail, "span"))} apart; only nodes within ${fmtM(numberOf(detail, "limit"))} can be merged.`,
  merge_lift_stations: () => "A lift's two stations cannot become one node.",
  merge_no_descent: () => "A slope at these nodes cannot descend to the merged node, so they are not merged.",
  merge_closes_loop: () =>
    "These nodes belong to one path with other nodes between them; merging them would turn the path into a loop.",
  node_not_deletable: (detail) => lookup(NODE_NOT_DELETABLE, String(detail["why"]), "node_not_deletable reason"),
  not_adjacent: () => "Cut needs two neighbouring nodes joined by one segment.",
  no_route: (detail) => lookup(NO_ROUTE, String(detail["why"]), "no_route reason"),
  same_node: () => "The start and the end of a route are the same node.",
  too_steep: (detail) =>
    `This slope would be ${numberOf(detail, "steep").toFixed(1)} % steep over 300 m, beyond the black limit of ${numberOf(detail, "cap").toFixed(1)} %; that is no safe piste, so it is not built.`,
  no_valid_extension: () => "No valid extension in this area",
  proposal_depends: () => "This proposal builds on another one; accept that one first.",
  nothing_to_undo: () => "Nothing to undo.",
  invalid_capacity: () => "The name is saved; a capacity is a whole positive number of persons per hour.",
  design_changed: () => "The design changed while you were asked, so the edit was not applied; repeat it.",
  drop_not_followed: () => "No slope at this node can follow it to where it was dropped, so it is not connected there.",
});

/**
 * The sentence the right panel shows for a refused action.
 * @param {import("./protocol.mjs").Refusal} refused - the refusal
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
 */
const compareWords = (field, band) => {
  const words = lookup(COMPARE, field, "lift comparison field");
  if (band === "high") {
    return [words.high, words.bigHigh];
  } else if (band === "low") {
    return [words.low, words.bigLow];
  } else if (band !== "high" && band !== "low") {
    throw new Error(`unknown lift comparison band ${band}`);
  } else {
    throw new Error("unreachable: a lift comparison band is high, low or unknown");
  }
};

/**
 * A text with its first letter in upper case.
 * @param {string} text - the text
 */
const capitalise = (text) => text.slice(0, 1).toUpperCase() + text.slice(1);

/**
 * A lift note or warning exactly as the planner writes it, {field, band} with two strings; any other shape is a broken contract.
 * @param {LiftNote} entry - the entry
 * @returns {LiftNote} the entry
 */
const checkedNote = (entry) => {
  if (Object.keys(entry).length !== 2 || typeof entry.field !== "string" || typeof entry.band !== "string") {
    throw new TypeError(`a lift note or warning is not {field, band}: ${JSON.stringify(entry)}`);
  } else if (Object.keys(entry).length === 2 && typeof entry.field === "string" && typeof entry.band === "string") {
    return entry;
  } else {
    throw new Error("unreachable: a lift note is {field, band} or not");
  }
};

/**
 * The sentence of a typical-band note.
 * @param {LiftNote} note - the note
 * @param {LiftType} type - the lift's type
 */
export const noteSentence = (note, type) => {
  const [words, size] = compareWords(checkedNote(note).field, note.band);
  return `${capitalise(words)} 90 % of real ${LIFT_PLURAL[type]}: fine, just ${size}.`;
};

// Every lift gets a strict pylon layout; only a real lift shorter than three minimum pylon spacings may keep its straight cable.
const PYLON_WARNINGS = Object.freeze({
  none: "No pylon layout exists for this real lift: drawn between its stations without pylons.",
});

/**
 * The sentence of an extreme-band warning or a pylon fallback.
 * @param {LiftNote} warning - the warning
 * @param {LiftType} type - the lift's type
 */
export const liftWarningSentence = (warning, type) => {
  const isPylons = checkedNote(warning).field === "pylons";
  if (isPylons) {
    return lookup(PYLON_WARNINGS, warning.band, "pylon warning");
  } else if (!isPylons) {
    const [words] = compareWords(warning.field, warning.band);
    return `${capitalise(words)} 99 % of real ${LIFT_PLURAL[type]}.`;
  } else {
    throw new Error("unreachable: a warning is about pylons or not");
  }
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
 */
export const capacityBasis = (lift) => lookup(CAPACITY_BASIS, lift.capacity_basis, "capacity basis")(lift);

/**
 * The connectivity warning of a slope or lift, exactly as the object panel lists it: a disconnected object is disconnected from the core area, and a dead end a one-way trip.
 * @param {Readonly<{reach: import("./protocol.mjs").Reach | null}>} object - the slope or lift
 * @returns {string[]} the warnings
 */
export const objectWarnings = (object) => {
  switch (object.reach) {
    case "disconnected": {
      return ["Disconnected from the core area"];
    }
    case "dead_end": {
      return ["One-way trip"];
    }
    case "core":
    case null: {
      return [];
    }
    default: {
      throw unreachable(object.reach);
    }
  }
};

/**
 * The warnings of a stretch of a slope, the whole slope or one segment: the push it needs and the vertical side cut its heavy earthwork needs.
 * @param {Readonly<{push: number | null, earthwork: import("./protocol.mjs").SideCut | null}>} stretch - the stretch
 * @returns {string[]} the warnings
 */
const stretchWarnings = (stretch) => {
  const out = [];
  if (stretch.push !== null) {
    out.push(`Needs pushing: ${fmtM(stretch.push)}`);
  } else if (stretch.push === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  if (stretch.earthwork !== null) {
    out.push(fmtCut(stretch.earthwork));
  } else if (stretch.earthwork === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  return out;
};

/**
 * The warnings of a slope, exactly as its panel lists them: the connectivity warnings, the push it needs and the vertical side cut its heavy earthwork needs.
 * @param {Readonly<{reach: import("./protocol.mjs").Reach | null, push: number | null, earthwork: import("./protocol.mjs").SideCut | null}>} slope - the slope
 * @returns {string[]} the warnings
 */
export const slopeWarnings = (slope) => [...objectWarnings(slope), ...stretchWarnings(slope)];

/**
 * The rows of a slope's segment details, one per segment top first: its figures with the colour its own terrain gives, and its warnings.
 * @param {Readonly<{segments: readonly import("./protocol.mjs").SlopeSegment[]}>} slope - the slope
 * @returns {{text: string, warnings: string[]}[]} the rows
 */
export const segmentRows = (slope) =>
  slope.segments.map((segment, position) => ({
    text: `${String(position + 1)}. ${COLOUR_EMOJI[colourOf(segment.class)]} ${fmtM(segment.length)} · drop ${fmtM(segment.drop)} · ${fmtPct(segment.mean_grade)} · steepest 100 m ${fmtPct(segment.steep100)}`,
    warnings: stretchWarnings(segment),
  }));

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
  } else if (slope === undefined) {
    const lift = state.lifts.find((candidate) => candidate.id === id);
    if (lift === undefined) {
      return null;
    } else if (lift !== undefined) {
      return { kind: "lift", obj: lift };
    } else {
      throw new Error("unreachable: a lift has the id or none");
    }
  } else {
    throw new Error("unreachable: a slope has the id or none");
  }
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
 */
export const kmByColour = (kmByClass) => {
  /** @type {Record<Colour, number>} */
  const out = { blue: 0, red: 0, black: 0 };
  for (const [runClass, km] of Object.entries(kmByClass)) {
    out[colourOf(runClass)] += km;
  }
  return out;
};

/**
 * Lifts per type in the fixed display order, types without lifts left out.
 * @param {Readonly<Record<string, number>>} byType - number of lifts per type
 * @returns {[LiftType, number][]} the summary rows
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
        properties: {
          id: slope.id,
          fid: `${slope.id}/${String(index)}`,
          colour,
          k: width * pxPerMetreZ0((start[1] + end[1]) / 2),
          ...extra,
        },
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
export const lineFeature = (points) => {
  const isLine = points.length > 1;
  const isPoint = !isLine;
  if (isLine) {
    return {
      type: "FeatureCollection",
      features: [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: points } }],
    };
  } else if (isPoint) {
    return { type: "FeatureCollection", features: [] };
  } else {
    throw new Error("unreachable: a polyline has several points or fewer");
  }
};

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
  } else if (extrema.count > 0) {
    return { min: extrema.min, max: extrema.max };
  } else {
    throw new Error("unreachable: a count is zero or positive");
  }
};

/**
 * The smallest box holding every given box, at least one; each box spans west to east and south to north.
 * @param {readonly import("./protocol.mjs").Box[]} boxes - the boxes
 * @returns {import("./protocol.mjs").Box} their union
 */
export const union = (boxes) => {
  const lon = extremaOf(boxes.flatMap((box) => [box.west, box.east]));
  const lat = extremaOf(boxes.flatMap((box) => [box.south, box.north]));
  return { west: lon.min, south: lat.min, east: lon.max, north: lat.max };
};

/**
 * A name folded for matching: decomposed, without diacritics, lower case.
 * @param {string} text - the name
 */
const fold = (text) =>
  text
    .normalize("NFD")
    .replaceAll(/\p{Diacritic}/gu, "")
    .toLowerCase();

/**
 * Index rows whose name contains the text (case- and accent-insensitive); every row is a designable area inside the terrain.
 * @param {readonly IndexRow[]} index - the search index
 * @param {string} text - the search text
 * @param {number} limit - the maximum number of matches
 * @returns {IndexRow[]} the matches
 */
export const searchIndex = (index, text, limit) => {
  const needle = fold(text.trim());
  if (needle === "") {
    return [];
  } else if (needle !== "") {
    return index.filter((row) => fold(row[ROW_NAME]).includes(needle)).slice(0, limit);
  } else {
    throw new Error("unreachable: a search text is empty or not");
  }
};

/**
 * The areas a search loads: exactly the chosen resort, unless it is loaded already; other resorts are searched for.
 * @param {IndexRow} chosen - the chosen resort
 * @param {ReadonlySet<string>} loadedIds - the loaded area ids
 * @returns {string[]} the area ids to fetch
 */
export const areasToFetch = (chosen, loadedIds) => [chosen[0]].filter((id) => !loadedIds.has(id));

/**
 * The box of each line of the given lines.
 * @param {readonly (readonly LonLat[])[]} lines - the lines, each of at least one point
 * @returns {Box[]} one box per line
 */
export const lineBoxes = (lines) => lines.map((line) => union(line.map(([lon, lat]) => bboxOf([lon, lat, lon, lat]))));

/**
 * A colour's red, green and blue channels.
 * @typedef {[number, number, number]} Rgb
 */
// Where the red, green and blue channels sit in a #rrggbb colour.
const RED_AT = 1;
const GREEN_AT = 3;
const BLUE_AT = 5;
const HEX = 16;

/**
 * The channels of a #rrggbb colour.
 * @param {string} hex - the colour
 * @returns {Rgb} its red, green and blue
 */
export const rgbOf = (hex) => {
  /**
   * One channel.
   * @param {number} at - where it starts in the string
   */
  const channel = (at) => Number.parseInt(hex.slice(at, at + 2), HEX);
  return [channel(RED_AT), channel(GREEN_AT), channel(BLUE_AT)];
};

/**
 * The overlay colour of a route: that of the first criterion it wins, so a colour always means the same criterion.
 * @param {import("./protocol.mjs").Route} route - the route
 * @returns {[number, number, number, number]} its red, green, blue and alpha
 */
export const routeRgba = (route) => [...rgbOf(ROUTE_HEX[itemAt(route.criteria, 0)]), ROUTE_ALPHA];

/**
 * What a route is best for, under the difficulty cap it was planned with: every criterion it wins and the cap's colour.
 * @param {import("./protocol.mjs").Route} route - the route
 * @param {string} cap - the run class of its cap
 * @returns {string} the sentence
 */
export const routeBestFor = (route, cap) => {
  const labels = Object.fromEntries(ROUTE_CRITERIA);
  const won = route.criteria.map((criterion) => lookup(labels, criterion, "route criterion").toLowerCase());
  return `Best for: ${won.join(", ")} · max ${colourOf(cap)}`;
};

/**
 * The object of a route leg, which the state holds: a route names only objects of the state it was planned on.
 * @template T
 * @param {readonly (T & {id: string})[]} objects - the slopes or the lifts of the state
 * @param {string} id - the object id
 * @returns {T} the object
 */
const legObject = (objects, id) => {
  const found = objects.find((object) => object.id === id);
  if (found === undefined) {
    throw new Error(`a route leg names ${id}, which the state does not hold`);
  } else if (found !== undefined) {
    return found;
  } else {
    throw new Error("unreachable: the state holds the object or not");
  }
};

/**
 * The text of one part of a ski leg: a slope after its difficulty's dot, or a walk.
 * @param {import("./protocol.mjs").RoutePart} part - the part
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {string} its text
 */
const partText = (part, state) => {
  if (part.kind === "slope") {
    const slope = legObject(state.slopes, part.id);
    return `${COLOUR_EMOJI[colourOf(slope.class)]} ${slope.name}`;
  } else if (part.kind === "walk") {
    return "🚶 Walk";
  } else {
    throw unreachable(part.kind);
  }
};

/**
 * The text of a ski leg: its first slopes and walks, then "…" when it has more.
 * @param {import("./protocol.mjs").RoutePart[]} parts - its parts, at least one
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {string} its text
 */
const skiLegText = (parts, state) => {
  const named = `⛷️ ${parts
    .slice(0, ROUTE_PREVIEW)
    .map((part) => partText(part, state))
    .join(" · ")}`;
  const hasMore = parts.length > ROUTE_PREVIEW;
  const isWhole = !hasMore;
  if (hasMore) {
    return `${named} …`;
  } else if (isWhole) {
    return named;
  } else {
    throw new Error("unreachable: a ski leg has more parts than it names or not");
  }
};

/**
 * The text of a lift ride: the lift's type icon and name, marked when it is ridden downhill.
 * @param {"lift" | "lift_down"} kind - up or down
 * @param {import("./protocol.mjs").Lift} lift - the lift
 * @returns {string} its text
 */
const rideText = (kind, lift) => {
  const named = `${LIFT_EMOJI[lift.type]} ${lift.name}`;
  if (kind === "lift") {
    return named;
  } else if (kind === "lift_down") {
    return `${named} (down)`;
  } else {
    throw unreachable(kind);
  }
};

/**
 * The line of a route leg in the route planner: a lift ride its type's icon and name, marked when ridden downhill; the slopes and walks between two rides their first names, each slope after its difficulty's dot.
 * @param {import("./protocol.mjs").RouteLeg} leg - the leg
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {string} its text
 */
export const routeLegText = (leg, state) => {
  if (leg.kind === "ski") {
    return skiLegText(leg.parts, state);
  } else if (leg.kind === "lift" || leg.kind === "lift_down") {
    return rideText(leg.kind, legObject(state.lifts, leg.id));
  } else {
    throw unreachable(leg.kind);
  }
};
