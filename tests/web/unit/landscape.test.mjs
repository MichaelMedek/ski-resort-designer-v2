// The landscape cells: the contract every cell holds and the crash on a broken one, the forest mask's rows north to south, the ski scene's tiles of forests and lakes shown on the loaded terrain only, and its trees beyond every piste and every lift's lane.
import {
  LANDSCAPE_MAXZOOM,
  MASK_SIDE,
  cellsOver,
  cellsUnder,
  landscapePixels,
  parseCell,
  parseLandscapeIndex,
  TREE_LOOK,
  clearingsOf,
  forestTrees,
} from "../../../docs/js/landscape.mjs";
import { TILE_PX, drapeOf, tileX, tileY } from "../../../docs/js/drape.mjs";
import { EARTH_CIRCUMFERENCE_M, RAD_PER_DEG } from "../../../docs/js/state.mjs";
import { ContractError } from "../../../docs/js/hf.mjs";
import { FIXTURE_HF } from "../e2e/routes.mjs";
import assert from "node:assert/strict";
import { deflateSync } from "node:zlib";
import { itemAt, numberAt } from "../../../docs/js/strict.mjs";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const KEY = "40_188";
const BOX = Object.freeze([10, 47, 10.25, 47.25]);
// A forest square of 36 x 36 arc seconds inside the cell.
const FOREST = Object.freeze({ west: 10.1, south: 47.1, east: 10.11, north: 47.11 });
const ZOOM = 14;
const RGBA = 4;
const ALPHA = 3;

/**
 * Whether a point lies inside a box.
 * @param {{west: number, south: number, east: number, north: number}} box - the box
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {boolean} true inside
 */
const within = (box, lon, lat) => lon >= box.west && lon <= box.east && lat >= box.south && lat <= box.north;

/**
 * A mask as the data build writes it: rows north to south, bits packed most significant first, zlib-deflated, base64.
 * @param {(lon: number, lat: number) => boolean} inside - whether a pixel centre lies in the layer
 * @returns {string} the mask's text
 */
const maskText = (inside) => {
  const packed = new Uint8Array((MASK_SIDE * MASK_SIDE) / 8);
  for (let row = 0; row < MASK_SIDE; row += 1) {
    const lat = itemAt(BOX, 3) - (row + 0.5) / 3600;
    for (let column = 0; column < MASK_SIDE; column += 1) {
      const k = row * MASK_SIDE + column;
      const bit = Number(inside(itemAt(BOX, 0) + (column + 0.5) / 3600, lat)) * 2 ** (7 - (k % 8));
      packed[Math.floor(k / 8)] = numberAt(packed, Math.floor(k / 8)) + bit;
    }
  }
  return deflateSync(packed).toBase64();
};

const FOREST_TEXT = maskText((lon, lat) => within(FOREST, lon, lat));
// A lake of 18 x 18 arc seconds south of the forest.
const LAKE = Object.freeze({ west: 10.1, south: 47.05, east: 10.105, north: 47.055 });
const LAKE_TEXT = maskText((lon, lat) => within(LAKE, lon, lat));

/**
 * A valid cell file: the forest square and the lake.
 * @returns {Record<string, unknown>} the parsed file
 */
const validCell = () => ({
  cell: KEY,
  bbox: [...BOX],
  forest: FOREST_TEXT,
  water: LAKE_TEXT,
});

/**
 * A copy of the valid cell with one field of the first row of a list, or one whole value, replaced.
 * @param {string} key - the key it breaks
 * @param {number | null} at - the field of its first row, null for the whole value
 * @param {unknown} value - the broken value
 * @returns {Record<string, unknown>} the broken file
 */
const broken = (key, at, value) => {
  const cell = validCell();
  if (at === null) {
    cell[key] = value;
  } else if (typeof at === "number") {
    itemAt(/** @type {unknown[][]} */ (cell[key]), 0)[at] = value;
  } else {
    throw new Error("unreachable: a field or the whole value is broken");
  }
  return cell;
};

/**
 * The tile at a zoom that holds a point, and the index in it of the pixel of any point of it.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @param {number} z - the zoom
 * @returns {{tile: {z: number, x: number, y: number}, pixel: (lon: number, lat: number) => number}} the tile and the pixel index
 */
const tileAt = (lon, lat, z) => {
  const tile = { z, x: Math.floor(tileX(lon, z)), y: Math.floor(tileY(lat, z)) };
  const pixel = (/** @type {number} */ pointLon, /** @type {number} */ pointLat) =>
    Math.floor((tileY(pointLat, z) - tile.y) * TILE_PX) * TILE_PX + Math.floor((tileX(pointLon, z) - tile.x) * TILE_PX);
  return { tile, pixel };
};

/**
 * A terrain that holds data west of a longitude only.
 * @param {number} east - the longitude it ends at
 * @param {(lon: number) => number} height - its height west of it
 * @returns {(lon: number, lat: number) => number} its elevation, NaN beyond it
 */
const terrainWestOf = (east, height) => (lon) => {
  const isOn = lon < east;
  if (isOn) {
    return height(lon);
  } else if (!isOn) {
    return NaN;
  } else {
    throw new Error("unreachable: a point lies on the terrain or beyond it");
  }
};

/**
 * The stretch and yaw of one placed mesh, read back from its model matrix.
 * @param {import("../../../docs/js/landscape.mjs").Placed} placed - the placed meshes
 * @param {number} k - the item
 * @returns {{across: number, along: number, up: number, yaw: number}} its stretch, m, and its yaw, degrees
 */
const stretchOf = (placed, k) => {
  const m = (/** @type {number} */ at) => Number(placed.matrix[12 * k + at]);
  return {
    across: Math.hypot(m(0), m(1)),
    along: Math.hypot(m(3), m(4)),
    up: m(8),
    yaw: (Math.atan2(m(1), m(0)) * 180) / Math.PI,
  };
};

await test("a valid cell parses whole, its forest and water masks rows north to south", async () => {
  const cell = await parseCell(validCell(), KEY);
  assert.equal(
    cell.masks.forest.reduce((sum, pixel) => sum + pixel, 0),
    36 * 36,
  );
  // The square's north-west pixel lies 0.14 degrees below the cell's north edge and 0.1 degrees east of its west edge.
  assert.equal(cell.masks.forest[504 * MASK_SIDE + 360], 1);
  assert.equal(cell.masks.forest[503 * MASK_SIDE + 360], 0);
  assert.equal(cell.masks.forest[504 * MASK_SIDE + 359], 0);
  assert.equal(
    cell.masks.water.reduce((sum, pixel) => sum + pixel, 0),
    18 * 18,
  );
});

// Each broken cell: the key it breaks, the field of its first row (null: the whole value) and the broken value.
/** @type {Readonly<Record<string, [string, number | null, unknown]>>} */
const BROKEN = Object.freeze({
  "a mask one row short": ["forest", null, deflateSync(new Uint8Array(((MASK_SIDE - 8) * MASK_SIDE) / 8)).toBase64()],
  "a mask that is no base64": ["forest", null, "not base64!"],
  "a mask with a line break": ["forest", null, `${FOREST_TEXT.slice(0, 8)}\n${FOREST_TEXT.slice(8)}`],
  "a mask that is no zlib stream": ["forest", null, new TextEncoder().encode("not deflated").toBase64()],
  "a buildings key the contract does not hold": ["buildings", null, []],
  "a roads key the contract does not hold": ["roads", null, []],
  "another cell's box": ["bbox", null, [10.25, 47, 10.5, 47.25]],
  "another cell's name": ["cell", null, "41_188"],
  "no water mask": ["water", null, undefined],
  "a water mask one row short": [
    "water",
    null,
    deflateSync(new Uint8Array(((MASK_SIDE - 8) * MASK_SIDE) / 8)).toBase64(),
  ],
  "a mask layer the contract does not hold": ["lakes", null, FOREST_TEXT],
});

for (const [why, [key, at, value]] of Object.entries(BROKEN)) {
  await test(`a cell with ${why} breaks the contract`, async () => {
    // A number too large for a double parses as Infinity, the one non-finite number JSON carries.
    const text = JSON.stringify(broken(key, at, value)).replace('"1e999"', "1e999");
    await assert.rejects(parseCell(JSON.parse(text), KEY), ContractError);
  });
}

await test("landscape.json lists each cell once with its own box, and a terrain reaching a cell it lacks breaks the contract", () => {
  const listed = parseLandscapeIndex([
    [KEY, [...BOX]],
    ["41_188", [10.25, 47, 10.5, 47.25]],
  ]);
  assert.deepEqual(cellsUnder(listed, [{ west: 10.2, south: 47.1, east: 10.3, north: 47.2 }]), [KEY, "41_188"]);
  // A rectangle that ends exactly on a cell's edge reaches no further.
  assert.deepEqual(cellsUnder(listed, [{ west: 10.1, south: 47.1, east: 10.25, north: 47.2 }]), [KEY]);
  assert.throws(() => cellsUnder(listed, [{ west: 10.1, south: 47.2, east: 10.2, north: 47.3 }]), ContractError);
  assert.throws(() => parseLandscapeIndex([[KEY, [10, 47, 10.25, 47.5]]]), ContractError);
  assert.throws(
    () =>
      parseLandscapeIndex([
        [KEY, [...BOX]],
        [KEY, [...BOX]],
      ]),
    ContractError,
  );
  assert.throws(() => parseLandscapeIndex([["40-188", [...BOX]]]), ContractError);
});

await test("a tile of the ski scene's landscape shows the forest and the lake on the loaded terrain and nothing beyond it", async () => {
  const cell = await parseCell(validCell(), KEY);
  const { tile, pixel } = tileAt(10.105, 47.105, ZOOM);
  // The loaded terrain ends at 10.107 E, inside the forest square.
  const heightAt = terrainWestOf(10.107, () => 1500);
  const cells = cellsOver([cell], tile);
  assert.equal(cells.length, 1);
  const forest = landscapePixels({ tile, cells, drape: drapeOf(tile, heightAt) });
  assert.ok(forest !== null);
  const alpha = (/** @type {number} */ lon, /** @type {number} */ lat) => forest[RGBA * pixel(lon, lat) + ALPHA];
  assert.ok(Number(alpha(10.103, 47.105)) > 0, "forest on the terrain");
  assert.equal(alpha(10.109, 47.105), 0, "forest beyond the terrain");
  assert.equal(alpha(10.097, 47.105), 0, "no forest");
  const lake = tileAt(10.1025, 47.0525, ZOOM);
  const ice = landscapePixels({ tile: lake.tile, cells: [cell], drape: { kind: "whole" } });
  assert.ok(ice !== null);
  assert.ok(Number(ice[RGBA * lake.pixel(10.1025, 47.0525) + ALPHA]) > 0, "the lake");
  assert.equal(landscapePixels({ tile, cells, drape: { kind: "none" } }), null);
});

await test("a lake's shore is drawn crisp on the deepest landscape tile, halfway between the mask's pixel centres, not smeared over a mask pixel", async () => {
  const cell = await parseCell(validCell(), KEY);
  // The lake's west shore runs along 10.1 E, between the centres of its westernmost marked pixels and the unmarked ones beside them.
  const lake = tileAt(10.1, 47.0525, LANDSCAPE_MAXZOOM);
  const rgba = landscapePixels({ tile: lake.tile, cells: [cell], drape: { kind: "whole" } });
  assert.ok(rgba !== null);
  const alpha = (/** @type {number} */ arcsec) =>
    numberAt(rgba, RGBA * lake.pixel(10.1 + arcsec / 3600, 47.0525) + ALPHA);
  assert.equal(alpha(0.2), 255, "a fifth of a mask pixel inside the shore is ice");
  assert.equal(alpha(-0.2), 0, "a fifth of a mask pixel outside it is none");
  // Across the shore the ice rises from none to whole within a few of the tile's pixels.
  const across = Array.from({ length: 64 }, (_unused, k) => alpha((k - 32) / 64));
  assert.ok(across.filter((value) => value > 0 && value < 255).length <= 2);
});

await test("the committed landscape fixtures hold the contract and some forest", async () => {
  const listed = parseLandscapeIndex(JSON.parse(readFileSync(`${FIXTURE_HF}landscape.json`, "utf8")));
  assert.ok(listed.size > 0);
  const cells = await Promise.all(
    Array.from(listed.keys(), async (key) =>
      parseCell(JSON.parse(readFileSync(`${FIXTURE_HF}landscape/${key}.json`, "utf8")), key),
    ),
  );
  assert.ok(cells.some((cell) => cell.masks.forest.includes(1)));
});

/**
 * The places of placed trees, lon and lat.
 * @param {import("../../../docs/js/landscape.mjs").Placed} trees - the trees
 * @returns {[number, number][]} their places
 */
const placesOf = (trees) =>
  Array.from({ length: trees.count }, (_unused, k) => [Number(trees.at[3 * k]), Number(trees.at[3 * k + 1])]);

await test("conifers stand repeatably only on the mapped forest near the guest, on the terrain, and never in a clearing", async () => {
  const cell = await parseCell(validCell(), KEY);
  const at = /** @type {const} */ ([10.105, 47.105]);
  const trees = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], []) });
  // Every forest pixel of the square holds its trees, and the square lies well within the trees' distance.
  assert.equal(trees.count, 36 * 36 * TREE_LOOK.perPixel);
  assert.ok(
    placesOf(trees).every(([lon, lat]) => within(FOREST, lon, lat)),
    "on the forest only",
  );
  assert.equal(trees.at[2], 1500 - TREE_LOOK.sinkM);
  assert.ok(stretchOf(trees, 0).up >= TREE_LOOK.lowM + TREE_LOOK.sinkM - 1e-3);
  const again = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], []) });
  assert.deepEqual([...again.at], [...trees.at], "the same places on every load");
  // A piste across the square clears its trees: a piece of earthwork whose rows run from bank to bank.
  const piste = {
    rows: [
      [
        [10.1, 47.104, 0],
        [10.1, 47.1045, 0],
        [10.1, 47.1055, 0],
        [10.1, 47.106, 0],
      ],
      [
        [10.11, 47.104, 0],
        [10.11, 47.1045, 0],
        [10.11, 47.1055, 0],
        [10.11, 47.106, 0],
      ],
    ],
  };
  const cleared = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([piste], []) });
  assert.ok(cleared.count < trees.count);
  assert.ok(
    placesOf(cleared).every(([, lat]) => lat < 47.104 || lat > 47.106),
    "none on the piste or its banks",
  );
  // Far from the forest, and beyond the terrain, no tree stands.
  const far = forestTrees({ cells: [cell], at: [10.2, 47.2], heightAt: () => 1500, clearings: new Map() });
  assert.equal(far.count, 0);
  const beyond = forestTrees({ cells: [cell], at, heightAt: () => NaN, clearings: new Map() });
  assert.equal(beyond.count, 0);
});

await test("no conifer stands in a lift's lane: the strip along its line from station to station, its half width either side", async () => {
  const cell = await parseCell(validCell(), KEY);
  const at = /** @type {const} */ ([10.105, 47.105]);
  const all = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], []) });
  // A lift running diagonally across the forest square from its south-west corner to its north-east corner, 15 m either side.
  const lane = {
    line: /** @type {const} */ ([
      [10.1, 47.1],
      [10.11, 47.11],
    ]),
    half: 15,
  };
  const cleared = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [lane]) });
  const metresPerLat = EARTH_CIRCUMFERENCE_M / 360;
  const metresPerLon = metresPerLat * Math.cos(47.1 * RAD_PER_DEG);
  const [lineEast, lineNorth] = [0.01 * metresPerLon, 0.01 * metresPerLat];
  const length = Math.hypot(lineEast, lineNorth);
  /**
   * How far a place lies across the lift's line, and where along it as a share of the line.
   * @param {[number, number]} place - lon and lat
   * @returns {{across: number, share: number}} the distance across, m, and the share along
   */
  const offLine = ([lon, lat]) => {
    const [east, north] = [(lon - 10.1) * metresPerLon, (lat - 47.1) * metresPerLat];
    return {
      across: Math.abs(east * lineNorth - north * lineEast) / length,
      share: (east * lineEast + north * lineNorth) / length ** 2,
    };
  };
  const inLane = (/** @type {[number, number]} */ place) => {
    const { across, share } = offLine(place);
    return across < lane.half && share > 0 && share < 1;
  };
  assert.ok(
    placesOf(all).some((place) => inLane(place)),
    "the forest holds trees where the lane runs",
  );
  assert.ok(
    placesOf(cleared).every((place) => !inLane(place)),
    "none in the lane",
  );
  assert.ok(
    placesOf(cleared).some((place) => offLine(place).across < lane.half + 5),
    "trees stand close beside it",
  );
  assert.equal(cleared.count, placesOf(all).filter((place) => !inLane(place)).length, "every tree beyond it stands");
});
