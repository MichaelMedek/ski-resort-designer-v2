/*
Pure view-model helpers: everything the UI derives from the worker's state for display, and nothing that plans.
No DOM access, so node --test covers them directly.
*/
import {
  COLOURS,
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
import { defined, itemAt, unreachable } from "./strict.mjs";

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
 * The properties of a node: its id, whether it is a station, whether several lifts' stations share it and whether it is selected.
 * @typedef {{id: string, station: boolean, hub: boolean, selected?: boolean}} NodeProperties
 */
/**
 * The slope segments of the map.
 * @typedef {Collection<Feature<SegmentProperties, LineGeometry>>} SegmentCollection
 */
/**
 * The nodes of the map.
 * @typedef {Collection<Feature<NodeProperties, PointGeometry>>} NodeCollection
 */

// The zoom levels of the stops of what the map draws by zoom, a ribbon's width and a station dot's place on its node's rim: every second level from 10 to 22.
const FIRST_STOP = 10;
const LAST_STOP = 22;
const STOP_STEP = 2;
const ZOOM_STOPS = Array.from(
  { length: (LAST_STOP - FIRST_STOP) / STOP_STEP + 1 },
  (_unused, index) => FIRST_STOP + STOP_STEP * index,
);
const MIN_LINE_PX = 1.5;
// Each zoom level doubles the pixels per metre.
const ZOOM_BASE = 2;

// WGS84 equator, the scale of MapLibre's web-mercator world.
export const EARTH_CIRCUMFERENCE_M = 40_075_016.686;
// MapLibre's world width in pixels at zoom 0.
const WORLD_PX = 512;
// Half a turn in degrees, and the radians of a degree.
export const DEGREES_PER_HALF_TURN = 180;
export const RAD_PER_DEG = Math.PI / DEGREES_PER_HALF_TURN;
// The metres of a degree of latitude on MapLibre's sphere, the one scale every map distance is measured in.
export const METRES_PER_DEGREE = EARTH_CIRCUMFERENCE_M / (2 * DEGREES_PER_HALF_TURN);

/**
 * The metres of a degree of longitude at a latitude, on the plane there.
 * @param {number} lat - the latitude, degrees
 * @returns {number} metres
 */
export const metresPerLonAt = (lat) => METRES_PER_DEGREE * Math.cos(lat * RAD_PER_DEG);

/**
 * The east and north metres from one point to another, in the plane at the first.
 * @param {readonly number[]} from - [lon, lat, …]
 * @param {readonly number[]} to - [lon, lat, …]
 * @returns {[number, number]} east and north metres
 */
export const metresBetween = (from, to) => [
  (itemAt(to, 0) - itemAt(from, 0)) * metresPerLonAt(itemAt(from, 1)),
  (itemAt(to, 1) - itemAt(from, 1)) * METRES_PER_DEGREE,
];

/**
 * The horizontal distance between two points.
 * @param {readonly number[]} from - [lon, lat, …]
 * @param {readonly number[]} to - [lon, lat, …]
 * @returns {number} metres
 */
export const distanceBetween = (from, to) => Math.hypot(...metresBetween(from, to));

// Milliseconds in a second.
export const MS_PER_S = 1000;
// Three coordinates per point of a line or a mesh.
export const XYZ = 3;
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

export const METRES_PER_KM = 1000;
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
    "Not even a gondola or aerial tram fits between stations of these resorts inside the lasso; draw it wider.",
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
  not_adjacent: () => "Cut needs two neighbouring nodes joined by one segment.",
  no_route: (detail) => lookup(NO_ROUTE, String(detail["why"]), "no_route reason"),
  same_node: () => "The start and the end of a route are the same node.",
  too_steep: (detail) =>
    `This slope would be ${numberOf(detail, "steep").toFixed(1)} % steep over 300 m, beyond the black limit of ${numberOf(detail, "cap").toFixed(1)} %; that is no safe piste, so it is not built.`,
  no_valid_extension: () => "No valid extension in this area",
  nothing_to_undo: () => "Nothing to undo.",
  invalid_capacity: (detail) =>
    `The name is saved; this lift's capacity is set in steps of ${String(numberOf(detail, "step"))} persons per hour from ${String(numberOf(detail, "least"))} to ${String(numberOf(detail, "greatest"))}, the design range of its type.`,
  tram_capacity: () =>
    "The name is saved; an aerial tram's capacity follows from its length, so it has no capacity to set.",
  drop_not_followed: () => "No slope at this node can follow it to where it was dropped, so it is not connected there.",
  proposal_closed: () => "An accept before this one closed the proposal, as it attached where that accept built.",
  gone: () => "An edit before this one took away what this one changes, so it changes nothing.",
});

/**
 * The sentence the right panel shows for a refused action.
 * @param {import("./protocol.mjs").Refusal} refused - the refusal
 */
export const refusalSentence = (refused) => lookup(REFUSALS, refused.reason, "refusal reason")(refused.detail);

// Typical band (p10-p90) and extreme band (p1-p99) comparisons with real lifts of the same type.
const COMPARE = Object.freeze({
  length: {
    high: "longer than",
    low: "shorter than",
    bigHigh: "large",
    bigLow: "small",
  },
  inclination: {
    high: "steeper than",
    low: "flatter than",
    bigHigh: "steep",
    bigLow: "gentle",
  },
  vertical: {
    high: "more vertical rise than",
    low: "less vertical rise than",
    bigHigh: "big",
    bigLow: "small",
  },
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
 * Which way riders ride a lift, as its details name it, read straight from its riding down.
 * @param {Readonly<{rides_down: boolean}>} lift - the lift
 * @returns {string} "⬆️ Up only" or "⬆️⬇️ Up and down"
 */
export const liftDirection = (lift) => {
  const down = lift.rides_down;
  if (down) {
    return "⬆️⬇️ Up and down";
  } else if (!down) {
    return "⬆️ Up only";
  } else {
    throw unreachable(down);
  }
};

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
 * The lines of some slopes and lifts as the map draws them, the slopes' lines first: what a 🎯 Centre frames.
 * @param {readonly {coords: import("./protocol.mjs").LonLatZ[]}[]} slopes - the slopes
 * @param {readonly {cable: import("./protocol.mjs").LonLatZ[]}[]} lifts - the lifts
 * @returns {import("./protocol.mjs").LonLatZ[][]} their lines
 */
export const linesOf = (slopes, lifts) => [...slopes.map((slope) => slope.coords), ...lifts.map((lift) => lift.cable)];

/**
 * The lines of the design's slopes and lifts of some ids, as the map draws them: what a 🎯 Centre of the design frames.
 * @param {import("./protocol.mjs").State} state - the state
 * @param {ReadonlySet<string>} ids - the slope and lift ids
 * @returns {import("./protocol.mjs").LonLatZ[][]} their lines
 */
export const centreLines = (state, ids) =>
  linesOf(
    state.slopes.filter((slope) => ids.has(slope.id)),
    state.lifts.filter((lift) => ids.has(lift.id)),
  );

/**
 * The nodes by id.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {Map<string, import("./protocol.mjs").PlanNode>} each node under its id
 */
export const nodeById = (state) => new Map(state.nodes.map((node) => [node.id, node]));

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
export const pxPerMetreZ0 = (lat) => WORLD_PX / (EARTH_CIRCUMFERENCE_M * Math.cos(lat * RAD_PER_DEG));

/**
 * How far a value has come from one bound towards another: 0 up to the first, 1 from the second on.
 * @param {number} value - the value
 * @param {number} from - the first bound
 * @param {number} to - the second bound
 * @returns {number} the share, 0 to 1
 */
export const ramp = (value, from, to) => Math.min(Math.max((value - from) / (to - from), 0), 1);

/**
 * The linear mix of two values: the first at share 0, the second at share 1.
 * @param {number} from - the value at share 0
 * @param {number} to - the value at share 1
 * @param {number} share - the share of the way from the first to the second
 * @returns {number} the mix
 */
export const lerp = (from, to, share) => from * (1 - share) + to * share;

/**
 * The bilinear blend of the four corners round a point of a grid: mixed across by the point's share across, then along by its share along, so a grid sampled this way has no step between its nodes.
 * @param {(across: number, along: number) => number} corner - the value at the corner 0 or 1 steps across and along from the first
 * @param {number} across - the point's share of the way across, from 0 to 1
 * @param {number} along - its share of the way along, from 0 to 1
 * @returns {number} the blend
 */
export const bilinear = (corner, across, along) =>
  lerp(lerp(corner(0, 0), corner(1, 0), across), lerp(corner(0, 1), corner(1, 1), across), along);

/**
 * A share eased so it leaves 0 and reaches 1 level: half a cosine wave, so a grid blended by it has no crease at its nodes.
 * @param {number} share - the share, from 0 to 1
 * @returns {number} the eased share, from 0 to 1
 */
export const eased = (share) => (1 - Math.cos(Math.PI * share)) / 2;

/**
 * The share along a segment, from its start by its run, of the point of its line nearest the origin; a segment of no length has its start nearest.
 * @param {{x0: number, y0: number, dx: number, dy: number}} segment - its start and its run, in one plane's units
 * @returns {number} the share, unbounded
 */
export const nearestShare = ({ x0, y0, dx, dy }) => -(x0 * dx + y0 * dy) / Math.max(dx * dx + dy * dy, Number.EPSILON);

/**
 * How far the origin lies from a segment, from the segment's point nearest it.
 * @param {{x0: number, y0: number, dx: number, dy: number}} segment - its start and its run, in one plane's units
 * @returns {number} the distance, in the same units
 */
export const segmentGap = (segment) => {
  const t = ramp(nearestShare(segment), 0, 1);
  return Math.hypot(segment.x0 + t * segment.dx, segment.y0 + t * segment.dy);
};

/**
 * One feature per segment of one line in one colour, each carrying its segment's real width.
 * @param {Readonly<{id: string, coords: ReadonlyArray<ReadonlyArray<number>>, width: ReadonlyArray<number>}>} line - the slope or stand-in line, each point lon and lat first
 * @param {string} colour - its colour
 * @param {Readonly<{current?: boolean}>} extra - properties every segment carries as well
 * @returns {SegmentCollection["features"]} the segments
 */
const segmentsOf = (line, colour, extra) =>
  line.coords.slice(0, -1).map((start, index) => {
    const end = itemAt(line.coords, index + 1);
    const width = (itemAt(line.width, index) + itemAt(line.width, index + 1)) / 2;
    return {
      type: /** @type {const} */ ("Feature"),
      properties: {
        id: line.id,
        fid: `${line.id}/${String(index)}`,
        colour,
        k: width * pxPerMetreZ0((itemAt(start, 1) + itemAt(end, 1)) / 2),
        ...extra,
      },
      geometry: {
        type: /** @type {const} */ ("LineString"),
        coordinates: [start.slice(0, 2), end.slice(0, 2)],
      },
    };
  });

/**
 * One feature per segment, so each segment carries its own real width.
 * @param {readonly Pick<import("./protocol.mjs").Slope, "id" | "class" | "coords" | "width">[]} slopes - the slopes
 * @param {Readonly<{current?: boolean}>} extra - properties every segment carries as well
 * @returns {SegmentCollection} the segments
 */
export const slopeSegments = (slopes, extra) => ({
  type: "FeatureCollection",
  features: slopes.flatMap((slope) => segmentsOf(slope, COLOUR_HEX[colourOf(slope.class)], extra)),
});

/**
 * A build still in the planner's queue, drawn from its click until the planner's state with it, or its refusal, arrives: a placed lift's straight line between its two clicked stations, a sketched slope's polyline, a lift retyped to its new type, a node moved to where it was dropped, a slope or lift deleted, the proposals an accept takes, the shown one with every one it builds on, or a discard drops, or an edit whose outcome only the planner knows (of an object's properties, a node merge, deletion, cut or insert, or an undo), which the design shows as it stands until the planner has built it.
 * @typedef {{kind: "lift", type: LiftType, line: [LonLat, LonLat]} | {kind: "slope", line: LonLat[]} | {kind: "retype", lift: string, type: LiftType} | {kind: "move", node: string, to: LonLat} | {kind: "delete", id: string} | {kind: "accept", ids: readonly string[]} | {kind: "discard", ids: readonly string[]} | {kind: "edit"}} StandIn
 */
/**
 * A node move still in the planner's queue.
 * @typedef {Extract<StandIn, {kind: "move"}>} Move
 */
/**
 * What the builds still in the planner's queue hold until they are built: the proposals an accept takes or a discard drops, the slopes and lifts their stand-ins draw instead of them, and the slopes and lifts a delete takes away.
 * @typedef {{proposals: ReadonlySet<string>, rebuilt: ReadonlySet<string>, gone: ReadonlySet<string>}} Held
 */

// The id the stand-in's features carry; no object of the planner has it.
export const STAND_IN_ID = "stand-in";
// CHOICE drawing: the spacing of the points a lift's stand-in samples the terrain under its line at, about a terrain cell.
const STAND_IN_STEP_M = 25;

/**
 * A proposal's lift line as the proposal layer draws it, with its proposal's index, null for the stand-in of a lift being built, drawn as the current proposal's.
 * @typedef {{cable: import("./protocol.mjs").LonLatZ[], k: number | null}} ProposalCable
 */

/**
 * A lift's stand-in line: its straight plan line sampled about every STAND_IN_STEP_M at its station height over the terrain under it; none where the map holds no terrain under a point.
 * @param {object} lift - the lift being built
 * @param {[LonLat, LonLat]} lift.line - its two stations
 * @param {number} lift.height - its type's station height over the terrain, m, as the planner gives it
 * @param {(point: LonLat) => number | null} lift.heightAt - the map's terrain height under a point
 * @returns {ProposalCable[]} its line, none or one
 */
const standInCable = ({ line, height, heightAt }) => {
  const [first, second] = line;
  const metres = distanceBetween(first, second);
  const count = Math.max(1, Math.ceil(metres / STAND_IN_STEP_M));
  /** @type {LonLat[]} */
  const points = Array.from({ length: count + 1 }, (_unused, step) => [
    first[0] + (step / count) * (second[0] - first[0]),
    first[1] + (step / count) * (second[1] - first[1]),
  ]);
  const ground = points.map((point) => heightAt(point));
  const known = ground.filter((z) => typeof z === "number");
  const isKnown = known.length === points.length;
  if (isKnown) {
    return [
      {
        cable: points.map(([lon, lat], index) => [lon, lat, itemAt(known, index) + height]),
        k: null,
      },
    ];
  } else if (!isKnown) {
    return [];
  } else {
    throw new Error("unreachable: the map holds terrain under every point or not");
  }
};

/**
 * The slopes and lifts at a node: every slope whose chain holds it and every lift with a station there.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {string} node - the node
 * @returns {string[]} their ids
 */
const objectsAt = (state, node) => [
  ...state.slopes.filter((slope) => slope.chain.some(([id]) => id === node)).map((slope) => slope.id),
  ...state.lifts.filter((lift) => lift.bottom === node || lift.top === node).map((lift) => lift.id),
];

/**
 * What one build holds until it is built: the proposals an accept takes or a discard drops, the lift a type change rebuilds, every slope and lift at a moved node, and the slope or lift a delete takes away; a placed lift, a sketched slope and an edit hold nothing.
 * @param {StandIn} standIn - the build
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {{proposals: ReadonlyArray<string>, rebuilt: ReadonlyArray<string>, gone: ReadonlyArray<string>}} the proposal, rebuilt and deleted ids
 */
const heldBy = (standIn, state) => {
  switch (standIn.kind) {
    case "accept":
    case "discard": {
      return { proposals: standIn.ids, rebuilt: [], gone: [] };
    }
    case "retype": {
      return { proposals: [], rebuilt: [standIn.lift], gone: [] };
    }
    case "move": {
      return { proposals: [], rebuilt: objectsAt(state, standIn.node), gone: [] };
    }
    case "delete": {
      return { proposals: [], rebuilt: [], gone: [standIn.id] };
    }
    case "lift":
    case "slope":
    case "edit": {
      return { proposals: [], rebuilt: [], gone: [] };
    }
    default: {
      throw unreachable(standIn);
    }
  }
};

/**
 * What every build still in the planner's queue holds.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {Held} the held proposals and objects
 */
const heldAll = (state, building) => {
  const each = building.map((standIn) => heldBy(standIn, state));
  return {
    proposals: new Set(each.flatMap((held) => held.proposals)),
    rebuilt: new Set(each.flatMap((held) => held.rebuilt)),
    gone: new Set(each.flatMap((held) => held.gone)),
  };
};

/**
 * The slopes and lifts a delete in the planner's queue takes away, which no selection keeps.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {ReadonlySet<string>} their ids
 */
export const deletedObjects = (state, building) => heldAll(state, building).gone;

/**
 * Whether a build is a node move.
 * @param {StandIn} standIn - the build
 * @returns {standIn is Move} true for a move
 */
const isMove = (standIn) => standIn.kind === "move";

/**
 * Where the node moves in the planner's queue take their nodes, the last move of a node winning.
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {Map<string, LonLat>} each moved node's new place
 */
const movedNodes = (building) =>
  new Map(building.filter((standIn) => isMove(standIn)).map((move) => [move.node, move.to]));

/**
 * A node where the moves in the planner's queue take it: a moved one where it was dropped, every other where it is.
 * @param {import("./protocol.mjs").PlanNode} node - the node
 * @param {ReadonlyMap<string, LonLat>} moved - each moved node's new place
 * @returns {import("./protocol.mjs").PlanNode} the node as shown
 */
const placedNode = (node, moved) => {
  const to = moved.get(node.id);
  if (to === undefined) {
    return node;
  } else if (to !== undefined) {
    return { ...node, lon: to[0], lat: to[1] };
  } else {
    throw new Error("unreachable: a node is moved or not");
  }
};

/**
 * The type a lift has once every type change of it in the planner's queue is built: the last one's, else its own.
 * @param {import("./protocol.mjs").Lift} lift - the lift
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {LiftType} its type
 */
export const queuedType = (lift, building) => {
  const last = building.findLast((standIn) => standIn.kind === "retype" && standIn.lift === lift.id);
  if (last === undefined) {
    return lift.type;
  } else if (last.kind === "retype") {
    return last.type;
  } else {
    throw new Error(`unreachable: the last type change of ${lift.id} is a ${last.kind}`);
  }
};

/**
 * The lifts that stand while builds wait in the planner's queue: every lift but those a delete takes away, a rebuilt one too, so a node several lifts share keeps its hub and its station dots while they rebuild.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {import("./protocol.mjs").Lift[]} the lifts
 */
export const standingLifts = (state, building) => {
  const { gone } = heldAll(state, building);
  return state.lifts.filter((lift) => !gone.has(lift.id));
};

/**
 * The design as the map shows it while builds wait in the planner's queue: every node a slope or lift that stands still uses, a moved one where it was dropped, and every slope, lift and walk but those a build holds, whose stand-ins draw them instead, and the walks at a moved or departed node, which the planner builds anew.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {import("./protocol.mjs").State} the shown design
 */
export const shownDesign = (state, building) => {
  const held = heldAll(state, building);
  const moved = movedNodes(building);
  const slopes = state.slopes.filter((slope) => !held.gone.has(slope.id));
  const lifts = standingLifts(state, building);
  const used = new Set(slopes.flatMap((slope) => slope.chain.map(([node]) => node)));
  for (const lift of lifts) {
    used.add(lift.bottom);
    used.add(lift.top);
  }
  return {
    ...state,
    nodes: state.nodes.filter((node) => used.has(node.id)).map((node) => placedNode(node, moved)),
    slopes: slopes.filter((slope) => !held.rebuilt.has(slope.id)),
    lifts: lifts.filter((lift) => !held.rebuilt.has(lift.id)),
    hub_links: state.hub_links.filter(
      (link) => !moved.has(link.a) && !moved.has(link.b) && used.has(link.a) && used.has(link.b),
    ),
  };
};

/**
 * The proposals still offered: the state's open ones except those an accept or a discard in the planner's queue takes, in the state's order; the panel browses them and the index of the current proposal points into them.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {import("./protocol.mjs").Proposal[]} the offered proposals
 */
export const offeredProposals = (state, building) => {
  const taken = heldAll(state, building).proposals;
  return state.proposals.filter((proposal) => !taken.has(proposal.id));
};

/**
 * The slope segments and lift lines of one new build's stand-in, all drawn as the current proposal's: a placed lift's, a sketched slope's and an accept's; every other build stands in by the objects it holds.
 * @param {StandIn} standIn - the build
 * @param {object} drawn - what it is drawn on
 * @param {import("./protocol.mjs").State} drawn.state - the planner state with the open proposals and every type's station height
 * @param {string} drawn.colour - the colour a slope's stand-in is drawn in
 * @param {(point: LonLat) => number | null} drawn.heightAt - the map's terrain height under a point, null where it holds none
 * @returns {{slopes: SegmentCollection["features"], cables: ProposalCable[]}} its slope segments and lift lines
 */
const standInLines = (standIn, { state, colour, heightAt }) => {
  switch (standIn.kind) {
    case "slope": {
      const line = { id: STAND_IN_ID, coords: standIn.line, width: standIn.line.map(() => 0) };
      return { slopes: segmentsOf(line, colour, { current: true }), cables: [] };
    }
    case "lift": {
      const height = lookup(state.station_heights, standIn.type, "lift type");
      return { slopes: [], cables: standInCable({ line: standIn.line, height, heightAt }) };
    }
    case "accept": {
      const taken = state.proposals.filter((proposal) => standIn.ids.includes(proposal.id));
      return {
        slopes: taken.flatMap((proposal) => slopeSegments(proposal.slopes, { current: true }).features),
        cables: taken.flatMap((proposal) => proposal.lifts.map((lift) => ({ cable: lift.cable, k: null }))),
      };
    }
    case "retype":
    case "move":
    case "delete":
    case "discard":
    case "edit": {
      return { slopes: [], cables: [] };
    }
    default: {
      throw unreachable(standIn);
    }
  }
};

/**
 * A slope's stretches between consecutive chain nodes, from its top: each one's two nodes and the vertices of its line it runs from and to.
 * @param {Pick<import("./protocol.mjs").Slope, "chain">} slope - the slope
 * @returns {{start: string, end: string, first: number, last: number}[]} the stretches
 */
export const chainStretches = (slope) =>
  slope.chain.slice(1).map(([end, last], index) => {
    const [start, first] = itemAt(slope.chain, index);
    return { start, end, first, last };
  });

/**
 * A node's place where the moves in the planner's queue take it.
 * @param {ReadonlyMap<string, import("./protocol.mjs").PlanNode>} nodes - every node where the moves take it
 * @param {string} id - the node, a slope's chain node or a lift's station
 * @returns {LonLat} [lon, lat]
 */
const placeOf = (nodes, id) => {
  const node = defined(nodes.get(id), `the node ${id}`);
  return [node.lon, node.lat];
};

/**
 * A rebuilt slope's line as its stand-in draws it: every stretch between two chain nodes of which one is moved runs straight between their places, every other keeps its line.
 * @param {import("./protocol.mjs").Slope} slope - the slope
 * @param {ReadonlyMap<string, LonLat>} moved - each moved node's new place
 * @param {ReadonlyMap<string, import("./protocol.mjs").PlanNode>} nodes - every node where the moves take it
 * @returns {LonLat[]} the line, from its top
 */
const rebuiltLine = (slope, moved, nodes) => {
  const stretches = chainStretches(slope).map(({ start, end, first, last }) => {
    const isStraight = moved.has(start) || moved.has(end);
    if (isStraight) {
      return [placeOf(nodes, start)];
    } else if (!isStraight) {
      return slope.coords.slice(first, last).map(([lon, lat]) => /** @type {LonLat} */ ([lon, lat]));
    } else {
      throw new Error("unreachable: a stretch has a moved end or not");
    }
  });
  return [...stretches.flat(), placeOf(nodes, itemAt(slope.chain, -1)[0])];
};

/**
 * The stand-ins of the slopes and lifts the builds in the planner's queue rebuild, all drawn as the current proposal's: a lift's straight line between its stations, a moved one where it was dropped, at its queued type's station height over the terrain under it, and a slope's line on the terrain, straight from each neighbour of a moved node to the node's new place; one a delete in the queue takes away draws nothing.
 * @param {object} drawn - what is drawn
 * @param {import("./protocol.mjs").State} drawn.state - the planner state with every type's station height
 * @param {readonly StandIn[]} drawn.building - the builds still in the planner's queue
 * @param {string} drawn.colour - the colour a slope's stand-in is drawn in
 * @param {(point: LonLat) => number | null} drawn.heightAt - the map's terrain height under a point, null where it holds none
 * @returns {{slopes: SegmentCollection["features"], cables: ProposalCable[]}} the slope segments and lift lines
 */
const rebuiltLines = ({ state, building, colour, heightAt }) => {
  const held = heldAll(state, building);
  const moved = movedNodes(building);
  const nodes = new Map(state.nodes.map((node) => [node.id, placedNode(node, moved)]));
  /**
   * Whether a build rebuilds an object no delete takes away.
   * @param {string} id - the object
   * @returns {boolean} true for a rebuilt one
   */
  const isRebuilt = (id) => held.rebuilt.has(id) && !held.gone.has(id);
  return {
    slopes: state.slopes
      .filter((slope) => isRebuilt(slope.id))
      .flatMap((slope) => {
        const coords = rebuiltLine(slope, moved, nodes);
        return segmentsOf({ id: STAND_IN_ID, coords, width: coords.map(() => 0) }, colour, { current: true });
      }),
    cables: state.lifts
      .filter((lift) => isRebuilt(lift.id))
      .flatMap((lift) =>
        standInCable({
          line: [placeOf(nodes, lift.bottom), placeOf(nodes, lift.top)],
          height: lookup(state.station_heights, queuedType(lift, building), "lift type"),
          heightAt,
        }),
      ),
  };
};

/**
 * What the proposal layers draw: every offered proposal's slopes and lift lines, then the stand-in of each build still in the planner's queue as one more current proposal. A slope's stand-in is its line on the terrain in the given colour, as its difficulty follows only from the planner: a sketched slope's polyline, or a slope at a moved node with its line straight on to the node's new place. A lift's is its straight line at its type's station height over the terrain under it, as the planner draws a proposal's lift, none where the map holds no terrain under it, as the planner then refuses the lift: a placed lift's between its clicked stations, a retyped one or one at a moved node between its stations where the queue takes them. An accept's is the proposals it takes.
 * @param {object} drawn - what is drawn
 * @param {import("./protocol.mjs").State} drawn.state - the planner state with the open proposals and every type's station height
 * @param {number} drawn.currentProposal - the index of the current proposal among the offered ones
 * @param {readonly StandIn[]} drawn.building - the builds still in the planner's queue, in order
 * @param {string} drawn.colour - the colour a slope's stand-in is drawn in
 * @param {(point: LonLat) => number | null} drawn.heightAt - the map's terrain height under a point, null where it holds none
 * @returns {{slopes: SegmentCollection["features"], cables: ProposalCable[]}} the slope segments and lift lines
 */
export const proposalLines = ({ state, currentProposal, building, colour, heightAt }) => {
  const standIns = [
    ...building.map((standIn) => standInLines(standIn, { state, colour, heightAt })),
    rebuiltLines({ state, building, colour, heightAt }),
  ];
  const offered = offeredProposals(state, building);
  return {
    slopes: [
      ...offered.flatMap(
        (proposal, index) => slopeSegments(proposal.slopes, { current: index === currentProposal }).features,
      ),
      ...standIns.flatMap((lines) => lines.slopes),
    ],
    cables: [
      ...offered.flatMap((proposal, k) => proposal.lifts.map((lift) => ({ cable: lift.cable, k }))),
      ...standIns.flatMap((lines) => lines.cables),
    ],
  };
};

// --- controls ---------------------------------------------------------------------------------------------------

/**
 * A build mode or lasso tool of the menu.
 * @typedef {"slope" | "lift" | "nodes" | "route" | "ski" | "connect" | "extend"} Mode
 */

// Owner rule: a control's hover hint, and the reason it names while greyed out, has at most this many words.
const MOST_HINT_WORDS = 10;

/**
 * Throw at import where a table of hints or reasons holds one of more than MOST_HINT_WORDS words.
 * @param {Readonly<Record<string, string>>} table - the hints or reasons, by their control
 * @param {string} what - what the table holds, for the error
 */
export const assertHintWords = (table, what) => {
  const long = Object.entries(table).filter(([, text]) => text.split(/\s+/u).length > MOST_HINT_WORDS);
  if (long.length > 0) {
    throw new Error(`${what} of more than ${String(MOST_HINT_WORDS)} words: ${long.map(([key]) => key).join(", ")}`);
  } else if (long.length === 0) {
    // Every one reads at a glance.
  } else {
    throw new Error("unreachable: a table holds a long text or not");
  }
};

/**
 * Why a control is greyed out: the one source of every reason a control names while it cannot act.
 */
export const REASON = Object.freeze({
  starting: "The app is starting",
  waiting: "Waiting for the planner",
  unable: "Not possible right now",
  noTerrain: "Load a resort first",
  fewNodes: "Place two nodes first",
  noObject: "Build a slope or lift first",
  oneResort: "Load a second resort to connect",
  nothingToUndo: "Nothing to undo",
  nothingToSave: "Nothing to save yet",
  nothingToClear: "Nothing to clear",
  noName: "Give it a name first",
  notMergeable: "Select at least two nodes to merge",
  noNode: "Select a node first",
  notNeighbours: "Select two neighbouring nodes",
  oneOpen: "Only one route or proposal open",
  noRoute: "No route within this difficulty",
  inTool: "Leave the tool first",
});
assertHintWords(REASON, "reasons");

/**
 * The first unmet of a control's needs, null where all hold.
 * @param {readonly (string | null)[]} needs - each need's unmet reason or null
 * @returns {string | null} the first unmet reason
 */
export const firstUnmet = (needs) => {
  const unmet = needs.filter((reason) => reason !== null);
  if (unmet.length > 0) {
    return itemAt(unmet, 0);
  } else if (unmet.length === 0) {
    return null;
  } else {
    throw new Error("unreachable: a need is unmet or not");
  }
};

/**
 * A control's need: null where it holds, else the reason the control names while greyed for it.
 * @param {boolean} holds - whether the need holds
 * @param {string} reason - the reason it names while it does not
 * @returns {string | null} the unmet reason, null where it holds
 */
export const need = (holds, reason) => firstUnmet([reason].filter(() => !holds));

/**
 * Why a control is greyed out, null while it is offered: exactly while its own action can act, and no action can while another is in flight. The one rule every control of the menu and the panel is enabled by, and the reason it names while greyed until the moment it can act again.
 * @param {boolean} busy - whether an action is in flight
 * @param {string | null} unmet - the control's own unmet need, null where it can act now
 * @returns {string | null} the reason, null while offered
 */
export const greyedBecause = (busy, unmet) => firstUnmet([need(!busy, REASON.waiting), unmet]);

/**
 * Whether a control is offered, by the one rule of greyedBecause, for a control that names no reason of its own.
 * @param {boolean} busy - whether an action is in flight
 * @param {boolean} canAct - whether the control's own action can act now
 * @returns {boolean} true while offered
 */
export const isOffered = (busy, canAct) => greyedBecause(busy, need(canAct, REASON.unable)) === null;

/**
 * A control's hover title: what it does while offered, and why it is greyed while not.
 * @param {string} hint - what it does
 * @param {string | null} why - why it is greyed, null while offered
 * @returns {string} the title
 */
export const titleOf = (hint, why) => {
  if (why === null) {
    return hint;
  } else if (typeof why === "string") {
    return why;
  } else {
    throw new Error("unreachable: a control is greyed or not");
  }
};

/**
 * Whether the planner holds terrain to build, edit and plan on.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {boolean} true while it holds terrain
 */
const hasTerrain = (state) => state.dem_window !== null;

/**
 * The need of terrain to build, edit and plan on.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {string | null} the unmet reason, null while it holds terrain
 */
const terrainNeed = (state) => need(hasTerrain(state), REASON.noTerrain);

/**
 * What each tool needs of the design before it can act, as its unmet reason: terrain to build, edit and extend on, two nodes on terrain to plan a route between, a slope or lift to ski, and two resorts to connect.
 * @type {Readonly<Record<Mode, (state: import("./protocol.mjs").State) => string | null>>}
 */
export const TOOL_NEEDS = Object.freeze({
  slope: terrainNeed,
  lift: terrainNeed,
  nodes: terrainNeed,
  route: (state) => firstUnmet([terrainNeed(state), need(state.nodes.length >= 2, REASON.fewNodes)]),
  ski: (state) => need(state.slopes.length + state.lifts.length > 0, REASON.noObject),
  connect: (state) => need(state.resort_ids.length >= 2, REASON.oneResort),
  extend: terrainNeed,
});

/**
 * Whether the design is empty: it holds no resort and no node, so a loaded design file replaces nothing and a save would keep nothing.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {boolean} true while it holds nothing
 */
export const isEmptyDesign = (state) => state.resort_ids.length === 0 && state.nodes.length === 0;

/**
 * Whether the app is at its start: an empty design and no terrain, which 🗑️ Clear would leave as it is.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {boolean} true at the start
 */
export const isEmptyApp = (state) => isEmptyDesign(state) && !hasTerrain(state);

/**
 * Whether every build handed to the planner is built, so a control that reads the built design can act.
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {boolean} true while none is pending
 */
export const isBuilt = (building) => building.length === 0;

/**
 * The need of a control that reads the built design: every build built.
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {string | null} the unmet reason, null while none is pending
 */
export const builtNeed = (building) => need(isBuilt(building), REASON.waiting);

/**
 * What ↩️ Undo needs, as its unmet reason: a step kept to undo, and no build pending.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {string | null} the unmet reason, null while it can undo
 */
export const undoNeed = (state, building) =>
  firstUnmet([need(state.undo_depth > 0, REASON.nothingToUndo), builtNeed(building)]);

/**
 * Whether ↩️ Undo can act: a step is kept to undo and no build is pending, as an undo is never queued behind one.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @returns {boolean} true while it can undo
 */
export const isUndoable = (state, building) => undoNeed(state, building) === null;

/**
 * The tools that read the built design, a planned route and the ski scene: greyed while a build is pending, so no input ever waits for the planner, and their map input held while an undo pressed inside them is.
 * @type {ReadonlySet<string>}
 */
export const READS_BUILT = new Set(["route", "ski"]);

/**
 * What entering a tool needs, as its unmet reason: what the design must hold for it, and for a tool that reads the built design no build pending.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @param {string} mode - the tool
 * @returns {string | null} the unmet reason, null while it can be entered
 */
export const toolNeed = (state, building, mode) =>
  firstUnmet([
    lookup(TOOL_NEEDS, mode, "mode")(state),
    need(isBuilt(building) || !READS_BUILT.has(mode), REASON.waiting),
  ]);

/**
 * Whether a tool can be entered now: the design holds what it needs, and a tool that reads the built design waits for no build.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {readonly StandIn[]} building - the builds still in the planner's queue
 * @param {string} mode - the tool
 * @returns {boolean} true while it can be entered
 */
export const canEnterTool = (state, building, mode) => toolNeed(state, building, mode) === null;

/**
 * Whether some nodes are two neighbours on a slope, joined by one of its segments, which ✂️ Cut cuts.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {ReadonlySet<string>} nodes - the nodes
 * @returns {boolean} true for two nodes a segment joins
 */
export const areNeighbours = (state, nodes) =>
  nodes.size === 2 &&
  state.slopes.some((slope) => chainStretches(slope).some(({ start, end }) => nodes.has(start) && nodes.has(end)));

/**
 * The distinct routes of one difficulty cap: each route is listed under the first criterion it wins, so the criteria that list a route of their own count them.
 * @param {import("./protocol.mjs").Routes} routes - the planned routes
 * @param {string} cap - the difficulty cap
 * @returns {number} how many distinct routes it holds
 */
export const routeCount = (routes, cap) =>
  ROUTE_CRITERIA.filter(([criterion]) => {
    const route = lookup(lookup(routes, cap, "route cap"), criterion, "route criterion");
    return route !== null && itemAt(route.criteria, 0) === criterion;
  }).length;

/**
 * Route-planner caps in display order: the maximum class of each difficulty colour.
 * @type {readonly import("./planner.mjs").RunClass[]}
 */
export const ROUTE_CAPS = COLOURS;

/**
 * The easiest difficulty cap that holds a route, which every new plan shows first, never a cap an earlier plan left that holds none; a plan the planner answers holds a route, as it refuses one without any.
 * Regression (owner): a plan opened at the cap the last one was left at and showed no route where only a harder cap held one.
 * @param {import("./protocol.mjs").Routes} routes - the planned routes
 * @returns {string} the cap
 */
export const easiestCap = (routes) =>
  defined(
    ROUTE_CAPS.find((cap) => routeCount(routes, cap) > 0),
    "a planned route",
  );

/**
 * Whether ◀ ▶ can act: more than one proposal or route is open to browse to.
 * @param {number} count - how many are open
 * @returns {boolean} true with another to show
 */
export const isBrowsable = (count) => count > 1;

/**
 * A slope's ribbon on the map: one polygon, carrying the slope's id and colour.
 * @typedef {Feature<{id: string, colour: string}, {type: "Polygon", coordinates: number[][][]}>} RibbonFeature
 */
/**
 * An edge of a ribbon: its points from the slope's first point to its last, each lon and lat first.
 * @typedef {ReadonlyArray<ReadonlyArray<number>>} RibbonEdge
 */

/**
 * A slope as one ribbon: the polygon between its left and its right edge, so a translucent ribbon covers every point of the slope once and its colour is the same all along it, however its width changes and its line bends.
 * @param {Pick<import("./protocol.mjs").Slope, "id" | "class">} slope - the slope
 * @param {[RibbonEdge, RibbonEdge]} edges - its left and its right edge
 * @returns {RibbonFeature} the ribbon
 */
export const slopeRibbon = (slope, [left, right]) => ({
  type: "Feature",
  properties: { id: slope.id, colour: COLOUR_HEX[colourOf(slope.class)] },
  geometry: {
    type: "Polygon",
    coordinates: [
      [...left, ...right.toReversed(), itemAt(left, 0)].map((point) => [itemAt(point, 0), itemAt(point, 1)]),
    ],
  },
});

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
    geometry: {
      type: "LineString",
      coordinates: [link.a_lonlat, link.b_lonlat],
    },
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
  return ["interpolate", ["exponential", ZOOM_BASE], ["zoom"], ...ZOOM_STOPS.flatMap((zoom) => stop(zoom))];
};

/**
 * The nodes where several lifts' stations stand.
 * @param {readonly import("./protocol.mjs").Lift[]} lifts - the lifts
 * @returns {Set<string>} their ids
 */
const hubNodes = (lifts) => {
  const ends = lifts.flatMap((lift) => [lift.bottom, lift.top]);
  return new Set(ends.filter((node, k) => ends.indexOf(node) !== k));
};

/**
 * The nodes as points, a node where several lifts' stations stand marked as a hub.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {NodeCollection} the points
 */
export const nodeFeatures = (state) => {
  const hubs = hubNodes(state.lifts);
  return {
    type: "FeatureCollection",
    features: state.nodes.map((node) => ({
      type: "Feature",
      properties: {
        id: node.id,
        station: node.is_station,
        hub: hubs.has(node.id),
      },
      geometry: { type: "Point", coordinates: [node.lon, node.lat] },
    })),
  };
};

/**
 * A lift's end as the map draws it: the node it ends at, its station's point at the cable's end there, and the cable's other end.
 * @typedef {{node: import("./protocol.mjs").PlanNode, station: import("./protocol.mjs").LonLatZ, far: import("./protocol.mjs").LonLatZ}} LiftEnd
 */

/**
 * A node of the drawn state by its id; a lift names only nodes of its own state.
 * @param {ReadonlyMap<string, import("./protocol.mjs").PlanNode>} nodes - the nodes by id
 * @param {string} id - the node id
 * @returns {import("./protocol.mjs").PlanNode} the node
 */
const nodeOf = (nodes, id) => defined(nodes.get(id), `a lift ends at the unknown node ${id}`);

/**
 * A lift's bottom and top end.
 * @param {Pick<import("./protocol.mjs").Lift, "bottom" | "top" | "cable">} lift - the lift
 * @param {ReadonlyMap<string, import("./protocol.mjs").PlanNode>} nodes - the nodes by id
 * @returns {[LiftEnd, LiftEnd]} its ends
 */
const liftEnds = (lift, nodes) => {
  const [first, last] = [itemAt(lift.cable, 0), itemAt(lift.cable, -1)];
  return [
    { node: nodeOf(nodes, lift.bottom), station: first, far: last },
    { node: nodeOf(nodes, lift.top), station: last, far: first },
  ];
};

/**
 * The stretch the map's line of a lift runs from its node to its station at one end: none where the station stands on the node, else the node at the rope's height there, so the line runs level into the node.
 * @param {LiftEnd} end - the end
 * @returns {import("./protocol.mjs").LonLatZ[]} the node's point, or none
 */
const toNode = ({ node, station }) => {
  const isOnNode = node.lon === station[0] && node.lat === station[1];
  if (isOnNode) {
    return [];
  } else if (!isOnNode) {
    return [[node.lon, node.lat, station[2]]];
  } else {
    throw unreachable(isOnNode);
  }
};

/**
 * A lift's line as the map draws it: its cable, carried on from each station the planner moved off its node to that node, so every lift line meets its node and, at a node several lifts share, its station's dot on the node's rim.
 * @param {Pick<import("./protocol.mjs").Lift, "bottom" | "top" | "cable">} lift - the lift
 * @param {ReadonlyMap<string, import("./protocol.mjs").PlanNode>} nodes - the nodes by id
 * @returns {import("./protocol.mjs").LonLatZ[]} the line from bottom to top
 */
export const liftLine = (lift, nodes) => {
  const [bottom, top] = liftEnds(lift, nodes);
  return [...toNode(bottom), ...lift.cable, ...toNode(top)];
};

/**
 * A point in metres east and north of a node, on the plane at the node's latitude.
 * @param {import("./protocol.mjs").PlanNode} node - the node
 * @param {readonly number[]} point - lon and lat
 * @returns {[number, number]} metres east and north
 */
const metresFrom = (node, point) => metresBetween([node.lon, node.lat], point);

/**
 * The compass bearing of a point east and north of the origin.
 * @param {readonly [number, number]} point - metres east and north
 * @returns {number} degrees clockwise from north
 */
const bearingOf = ([east, north]) => Math.atan2(east, north) / RAD_PER_DEG;

/**
 * The bearing from a lift end's node to where the map's line of the lift crosses a circle round the node: the line runs from the node to its station and straight on to its other station, as a lift's cable runs straight between its stations; a lift that ends inside the circle points at its other station.
 * @param {LiftEnd} end - the lift's end
 * @param {number} radius - the circle's radius, m
 * @returns {number} degrees clockwise from north
 */
const crossingBearing = (end, radius) => {
  const station = metresFrom(end.node, end.station);
  const far = metresFrom(end.node, end.far);
  if (Math.hypot(...station) >= radius) {
    // The stretch from the node to its station crosses the circle.
    return bearingOf(station);
  } else if (Math.hypot(...far) < radius) {
    return bearingOf(far);
  } else if (Math.hypot(...far) >= radius) {
    // The cable from the station inside the circle crosses it: the far root of |station + t (far - station)| = radius.
    const [dx, dy] = [far[0] - station[0], far[1] - station[1]];
    const [a, b, c] = [dx * dx + dy * dy, station[0] * dx + station[1] * dy, Math.hypot(...station) ** 2 - radius ** 2];
    const t = (-b + Math.sqrt(b * b - a * c)) / a;
    return bearingOf([station[0] + t * dx, station[1] + t * dy]);
  } else {
    throw new Error("unreachable: a lift's line crosses the circle on its way to its station, beyond it or not at all");
  }
};

/**
 * The name of a station dot's bearing property at a zoom stop.
 * @param {number} zoom - the zoom stop
 * @returns {string} the property name
 */
const rimProperty = (zoom) => `rim${String(zoom)}`;

/**
 * The bearing properties of a station dot, one per zoom stop: where its lift's line crosses the rim of its node, the rim a fixed number of pixels round the node, so that many metres fewer at each deeper zoom; each bearing is unwrapped onto the one before, so the map turns the dot the short way between two stops.
 * @param {LiftEnd} end - the lift's end at the node
 * @param {number} rimPx - the rim's radius, px
 * @returns {Record<string, number>} the bearing at each stop, degrees, by its property name
 */
const rimBearings = (end, rimPx) => {
  const bearings = ZOOM_STOPS.map((zoom) =>
    crossingBearing(end, rimPx / (pxPerMetreZ0(end.node.lat) * ZOOM_BASE ** zoom)),
  );
  const unwrapped = bearings.reduce(
    (/** @type {number[]} */ done, bearing) => {
      const before = itemAt(done, -1);
      const turn = 2 * DEGREES_PER_HALF_TURN;
      return [...done, bearing - turn * Math.round((bearing - before) / turn)];
    },
    [itemAt(bearings, 0)],
  );
  return Object.fromEntries(ZOOM_STOPS.map((zoom, k) => [rimProperty(zoom), itemAt(unwrapped, k + 1)]));
};

/**
 * The bearing stop of one zoom level of the station dots.
 * @param {number} zoom - the zoom level
 * @returns {[number, Expression]} the zoom and a dot's bearing there
 */
const rimStop = (zoom) => [zoom, ["get", rimProperty(zoom)]];

/**
 * The icon-rotate expression of the station dots: each dot's bearing at the zoom stops, interpolated between them.
 * @returns {Expression} the expression
 */
export const rimRotation = () => ["interpolate", ["linear"], ["zoom"], ...ZOOM_STOPS.flatMap((zoom) => rimStop(zoom))];

/**
 * One dot per station at a node several lifts share, on the node's rim where its lift's line leaves it: the planner moves the stations of a shared node apart, forward along their lines or aside, and the map draws the node larger, each lift's line carried on to it, so every dot shows which lift leaves where and its line meets it at every zoom. Each dot stands at its node, turned by its bearing and pushed out to the rim.
 * @param {import("./protocol.mjs").State} state - the planner state
 * @param {number} rimPx - the radius of a shared node's circle, px
 * @returns {Collection<Feature<Record<string, number>, PointGeometry>>} the dots
 */
export const stationDotFeatures = (state, rimPx) => {
  const hubs = hubNodes(state.lifts);
  const nodes = nodeById(state);
  return {
    type: "FeatureCollection",
    features: state.lifts.flatMap((lift) =>
      liftEnds(lift, nodes)
        .filter((end) => hubs.has(end.node.id))
        .map((end) => ({
          type: "Feature",
          properties: rimBearings(end, rimPx),
          geometry: {
            type: "Point",
            coordinates: [end.node.lon, end.node.lat],
          },
        })),
    ),
  };
};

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
      features: [
        {
          type: "Feature",
          properties: {},
          geometry: { type: "LineString", coordinates: points },
        },
      ],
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
export const bboxOf = ([west, south, east, north]) => ({
  west,
  south,
  east,
  north,
});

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
 * The four corners of a box, the points a camera framing it keeps on screen.
 * @param {Box} box - the box
 * @returns {LonLat[]} its corners
 */
export const cornersOf = (box) => [
  [box.west, box.south],
  [box.east, box.south],
  [box.east, box.north],
  [box.west, box.north],
];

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
 * @param {readonly (readonly (LonLat | import("./protocol.mjs").LonLatZ)[])[]} lines - the lines, each of at least one point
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
export const HEX = 16;
// The largest value of a colour channel.
export const CHANNEL_MAX = 255;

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
const legObject = (objects, id) =>
  defined(
    objects.find((object) => object.id === id),
    `a route leg names ${id}, which the state does not hold`,
  );

/**
 * The text of one slope of a ski leg, after its difficulty's dot.
 * @param {import("./protocol.mjs").RoutePart} part - the slope part
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {string} its text
 */
const slopeText = (part, state) => {
  const slope = legObject(state.slopes, part.id);
  return `${COLOUR_EMOJI[colourOf(slope.class)]} ${slope.name}`;
};

/**
 * The slope parts of a ski leg: walks are the planner's own links and never listed.
 * @param {import("./protocol.mjs").RoutePart[]} parts - its parts
 * @returns {import("./protocol.mjs").RoutePart[]} its slopes in order
 */
const slopePartsOf = (parts) => parts.filter((part) => part.kind === "slope");

/**
 * The text of a ski leg: its first slopes, then "…" when it has more.
 * @param {import("./protocol.mjs").RoutePart[]} parts - its parts, at least one slope
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {string} its text
 */
const skiLegText = (parts, state) => {
  const slopes = slopePartsOf(parts);
  const named = `⛷️ ${slopes
    .slice(0, ROUTE_PREVIEW)
    .map((part) => slopeText(part, state))
    .join(" · ")}`;
  const hasMore = slopes.length > ROUTE_PREVIEW;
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
 * The line of a route leg in the route planner: a lift ride its type's icon and name, marked when ridden downhill; the slopes between two rides their first names, each after its difficulty's dot.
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

/**
 * Whether the route planner lists a leg: every lift ride, and every ski leg holding a slope; a leg of walks alone is not listed.
 * @param {import("./protocol.mjs").RouteLeg} leg - the leg
 * @returns {boolean} true when it is listed
 */
const isListed = (leg) => leg.kind !== "ski" || slopePartsOf(leg.parts).length > 0;

/**
 * The lines of a route in the route planner, one per listed leg in order.
 * @param {readonly import("./protocol.mjs").RouteLeg[]} legs - the route's legs
 * @param {import("./protocol.mjs").State} state - the planner state
 * @returns {string[]} the lines
 */
export const routeLines = (legs, state) => legs.filter((leg) => isListed(leg)).map((leg) => routeLegText(leg, state));
