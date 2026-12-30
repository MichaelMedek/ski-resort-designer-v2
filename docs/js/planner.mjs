/*
The planner's closed sets as the worker names them, and the shapes of everything the worker returns.
The main thread only reads these; every value in them is computed by the planner.
*/

// The planner's run classes are the three difficulty colours, easiest first, exactly as its RunClass names them (a pytest compares the two).
/**
 * The difficulty colours in display order, the planner's run classes.
 * @type {readonly ["blue", "red", "black"]}
 */
export const COLOURS = Object.freeze(/** @type {const} */ (["blue", "red", "black"]));

/**
 * A difficulty colour, the planner's run class.
 * @typedef {(typeof COLOURS)[number]} Colour
 */
/**
 * A run class of the difficulty classification: its colour.
 * @typedef {Colour} RunClass
 */

/** @type {Readonly<Record<Colour, string>>} */
export const COLOUR_HEX = Object.freeze({ blue: "#1f6feb", red: "#d1242f", black: "#111111" });
/** @type {Readonly<Record<Colour, string>>} */
export const COLOUR_EMOJI = Object.freeze({ blue: "🔵", red: "🔴", black: "⚫" });
// The mark of a height above sea level: the guest's in the 🏂 Ski card and the elevation range of the resort summary.
export const ELEVATION_EMOJI = "🏔️";
// The owner's three classes are named by their colour wherever the user reads them.
/** @type {Readonly<Record<Colour, string>>} */
const COLOUR_NAME = Object.freeze({
  blue: "Blue",
  red: "Red",
  black: "Black",
});

/**
 * The label of a difficulty colour.
 * @param {Colour} colour - the colour
 * @returns {string} its emoji and name
 */
export const colourLabel = (colour) => `${COLOUR_EMOJI[colour]} ${COLOUR_NAME[colour]}`;

/**
 * The difficulties an edit can set, in order, each labelled by its colour.
 * @type {readonly (readonly [RunClass, string])[]}
 */
export const CLASS_CHOICES = Object.freeze(
  COLOURS.map((colour) => /** @type {const} */ ([colour, colourLabel(colour)])),
);

export const LIFT_EMOJI = Object.freeze({
  surface_lift: "🎿",
  chairlift: "💺",
  gondola: "🚡",
  three_s: "🚟",
  aerial_tram: "🚠",
});
export const LIFT_NAME = Object.freeze({
  surface_lift: "Surface lift",
  chairlift: "Chairlift",
  gondola: "Gondola",
  three_s: "3S lift",
  aerial_tram: "Aerial tram",
});
export const LIFT_PLURAL = Object.freeze({
  surface_lift: "surface lifts",
  chairlift: "chairlifts",
  gondola: "gondolas",
  three_s: "3S lifts",
  aerial_tram: "aerial trams",
});

/**
 * A lift type of the lift-type table.
 * @typedef {keyof typeof LIFT_NAME} LiftType
 */
/**
 * The lift types in display order.
 * @type {readonly LiftType[]}
 */
export const LIFT_TYPES = Object.freeze(["surface_lift", "chairlift", "gondola", "three_s", "aerial_tram"]);

/**
 * The route criteria in browsing order, with their label.
 * @type {readonly (readonly [import("./protocol.mjs").Criterion, string])[]}
 */
export const ROUTE_CRITERIA = Object.freeze([
  ["fewest_lifts", "Fewest lifts"],
  ["shortest_slope", "Shortest slope"],
]);
// The route overlay's colour per criterion it wins first, bright cyan for the fewest lifts and bright gold for the shortest slope, drawn semi-transparent at this alpha out of 255.
export const ROUTE_HEX = Object.freeze({ fewest_lifts: "#00c8d2", shortest_slope: "#f0c814" });
export const ROUTE_ALPHA = 150;
// The route overlay is wider than any piste belt, so it reads as an overlay and not as another run, and never thinner than a few pixels when zoomed out.
export const ROUTE_WIDTH_M = 60;
export const ROUTE_MIN_PX = 6;
// It floats this far above the pistes and lifts it traces, so it hovers clearly over them.
export const ROUTE_FLOAT_M = 100;
// A ski leg of the route names at most this many of its slopes and walks, then "…" when it has more.
export const ROUTE_PREVIEW = 3;

for (const table of [COLOUR_HEX, COLOUR_EMOJI, COLOUR_NAME]) {
  const agrees = Object.keys(table).join(",") === COLOURS.join(",");
  if (!agrees) {
    throw new Error("colour tables disagree");
  } else if (agrees) {
    // The table names exactly the colours.
  } else {
    throw new Error("unreachable: a colour table agrees or not");
  }
}
for (const table of [LIFT_EMOJI, LIFT_NAME, LIFT_PLURAL]) {
  const agrees = Object.keys(table).join(",") === LIFT_TYPES.join(",");
  if (!agrees) {
    throw new Error("lift-type tables disagree");
  } else if (agrees) {
    // The table names exactly the lift types.
  } else {
    throw new Error("unreachable: a lift-type table agrees or not");
  }
}

const criteriaAgree = Object.keys(ROUTE_HEX).join(",") === ROUTE_CRITERIA.map(([criterion]) => criterion).join(",");
if (!criteriaAgree) {
  throw new Error("route colours disagree with the route criteria");
} else if (criteriaAgree) {
  // Every criterion has its colour.
} else {
  throw new Error("unreachable: the route colours agree or not");
}

/**
 * The entry of a closed table under a key the worker or the data named; an unknown key is a broken contract.
 * @template T
 * @param {Readonly<Record<string, T>>} table - the closed table
 * @param {string} key - the key to look up
 * @param {string} what - what the key names, for the error message
 * @returns {T} the entry
 */
export const lookup = (table, key, what) => {
  const value = table[key];
  if (value === undefined || !Object.hasOwn(table, key)) {
    throw new Error(`unknown ${what} ${key}`);
  } else if (value !== undefined) {
    return value;
  } else {
    throw new Error("unreachable: a closed table holds the key or not");
  }
};

/**
 * Whether a string is one of the run classes, the difficulty colours.
 * @param {string} key - the name to test
 * @returns {key is Colour} true for a run class
 */
export const isColour = (key) => Object.hasOwn(COLOUR_HEX, key);

/**
 * Whether a string is one of the lift types.
 * @param {string} key - the name to test
 * @returns {key is LiftType} true for a lift type
 */
export const isLiftType = (key) => Object.hasOwn(LIFT_NAME, key);
