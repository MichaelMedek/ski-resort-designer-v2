/*
The planner's closed sets as the worker names them, and the shapes of everything the worker returns.
The main thread only reads these; every value in them is computed by the planner.
*/

export const COLOUR_HEX = Object.freeze({ green: "#2ec27e", blue: "#1f6feb", red: "#d1242f", black: "#111111" });
export const COLOUR_EMOJI = Object.freeze({ green: "🟢", blue: "🔵", red: "🔴", black: "⚫" });
export const COLOUR_NAME = Object.freeze({
  green: "Beginner",
  blue: "Easy",
  red: "Intermediate",
  black: "Advanced and expert",
});

/**
 * A difficulty colour.
 * @typedef {keyof typeof COLOUR_HEX} Colour
 */
/**
 * The difficulty colours in display order.
 * @type {readonly Colour[]}
 */
export const COLOURS = Object.freeze(["green", "blue", "red", "black"]);

// Run class -> difficulty colour, the colour table of the difficulty classification.
export const CLASS_COLOUR = Object.freeze({
  novice: "green",
  easy: "blue",
  intermediate: "red",
  advanced: "black",
  expert: "black",
});

/**
 * A run class of the difficulty classification.
 * @typedef {keyof typeof CLASS_COLOUR} RunClass
 */

/**
 * The difficulties an edit can set, in order, with their label.
 * @type {readonly (readonly [RunClass, string])[]}
 */
export const CLASS_CHOICES = Object.freeze([
  ["novice", "🟢 Beginner"],
  ["easy", "🔵 Easy"],
  ["intermediate", "🔴 Intermediate"],
  ["advanced", "⚫ Advanced"],
  ["expert", "⚫ Expert"],
]);

export const LIFT_EMOJI = Object.freeze({
  surface_lift: "🎿",
  chairlift: "💺",
  gondola: "🚡",
  aerial_tram: "🚠",
  funicular: "🚞",
});
export const LIFT_NAME = Object.freeze({
  surface_lift: "Surface lift",
  chairlift: "Chairlift",
  gondola: "Gondola",
  aerial_tram: "Aerial tram",
  funicular: "Funicular",
});
export const LIFT_PLURAL = Object.freeze({
  surface_lift: "surface lifts",
  chairlift: "chairlifts",
  gondola: "gondolas",
  aerial_tram: "aerial trams",
  funicular: "funiculars",
});

/**
 * A lift type of the lift-type table.
 * @typedef {keyof typeof LIFT_NAME} LiftType
 */
/**
 * The lift types in display order.
 * @type {readonly LiftType[]}
 */
export const LIFT_TYPES = Object.freeze(["surface_lift", "chairlift", "gondola", "aerial_tram", "funicular"]);

for (const table of [COLOUR_HEX, COLOUR_EMOJI, COLOUR_NAME]) {
  if (Object.keys(table).join(",") !== COLOURS.join(",")) {
    throw new Error("colour tables disagree");
  }
}
for (const table of [LIFT_EMOJI, LIFT_NAME, LIFT_PLURAL]) {
  if (Object.keys(table).join(",") !== LIFT_TYPES.join(",")) {
    throw new Error("lift-type tables disagree");
  }
}

/**
 * The entry of a closed table under a key the worker or the data named; an unknown key is a broken contract.
 * @template T
 * @param {Readonly<Record<string, T>>} table - the closed table
 * @param {string} key - the key to look up
 * @param {string} what - what the key names, for the error message
 * @returns {T} the entry
 * @throws {Error} when the table has no entry for the key
 */
export const lookup = (table, key, what) => {
  const value = Object.hasOwn(table, key) ? table[key] : undefined;
  if (value === undefined) {
    throw new Error(`unknown ${what} ${key}`);
  }
  return value;
};

/**
 * Whether a string is one of the run classes.
 * @param {string} key - the name to test
 * @returns {key is RunClass} true for a run class
 */
export const isRunClass = (key) => Object.hasOwn(CLASS_COLOUR, key);

/**
 * Whether a string is one of the lift types.
 * @param {string} key - the name to test
 * @returns {key is LiftType} true for a lift type
 */
export const isLiftType = (key) => Object.hasOwn(LIFT_NAME, key);
