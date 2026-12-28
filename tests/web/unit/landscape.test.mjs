// The landscape cells: the contract every cell holds and the crash on a broken one, the forest mask's rows north to south, the ski scene's tiles of the forest floor shown on the loaded terrain only, its trees beyond every piste, every lift's lane and every lake, and the planner's lakes: the basins they sink the scene's terrain into and the flat sheets of their water.
import {
  LAKE_LOOK,
  OPEN_LOOK,
  LANDSCAPE_MAXZOOM,
  MASK_SIDE,
  TREE_LOOK,
  basinFloor,
  basinFloorNear,
  basinRange,
  cellsOver,
  cellsUnder,
  clearingsOf,
  forestTrees,
  isLake,
  lakeIndexOf,
  lakeSheets,
  lakesReach,
  openGround,
  landscapePixels,
  parseCell,
  parseLandscapeIndex,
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
  // The planner shapes the water into lakes from the mask exactly as the cell file holds it.
  assert.deepEqual(cell.water, { cell: KEY, bbox: [...BOX], water: LAKE_TEXT });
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

await test("a tile of the ski scene's landscape shows the forest floor on the loaded terrain and nothing beyond it, and never paints a lake", async () => {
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
  // The lake is a sheet of its own: its tile, which holds no forest, shows nothing.
  const lake = tileAt(10.1025, 47.0525, ZOOM);
  assert.equal(landscapePixels({ tile: lake.tile, cells: [cell], drape: { kind: "whole" } }), null);
  assert.equal(landscapePixels({ tile, cells, drape: { kind: "none" } }), null);
});

await test("a forest's edge is drawn crisp on the deepest landscape tile, halfway between the mask's pixel centres, not smeared over a mask pixel", async () => {
  const cell = await parseCell(validCell(), KEY);
  // The forest's west edge runs along 10.1 E, between the centres of its westernmost marked pixels and the unmarked ones beside them.
  const edge = tileAt(10.1, 47.105, LANDSCAPE_MAXZOOM);
  const rgba = landscapePixels({ tile: edge.tile, cells: [cell], drape: { kind: "whole" } });
  assert.ok(rgba !== null);
  const alpha = (/** @type {number} */ arcsec) =>
    numberAt(rgba, RGBA * edge.pixel(10.1 + arcsec / 3600, 47.105) + ALPHA);
  const whole = alpha(1);
  assert.ok(whole > 0, "the forest floor is tinted");
  assert.equal(alpha(0.2), whole, "a fifth of a mask pixel inside the edge is tinted whole");
  assert.equal(alpha(-0.2), 0, "a fifth of a mask pixel outside it is none");
  // Across the edge the tint rises from none to whole within a few of the tile's pixels.
  const across = Array.from({ length: 64 }, (_unused, k) => alpha((k - 32) / 64));
  assert.ok(across.filter((value) => value > 0 && value < whole).length <= 2);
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
  const trees = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [], []) });
  // Every forest pixel of the square holds its trees, and the square lies well within the trees' distance.
  assert.equal(trees.count, 36 * 36 * TREE_LOOK.perPixel);
  assert.ok(
    placesOf(trees).every(([lon, lat]) => within(FOREST, lon, lat)),
    "on the forest only",
  );
  assert.equal(trees.at[2], 1500 - TREE_LOOK.sinkM);
  assert.ok(stretchOf(trees, 0).up >= TREE_LOOK.lowM + TREE_LOOK.sinkM - 1e-3);
  const again = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [], []) });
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
  const cleared = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([piste], [], []) });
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
  const all = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [], []) });
  // A lift running diagonally across the forest square from its south-west corner to its north-east corner, 15 m either side.
  const lane = {
    line: /** @type {const} */ ([
      [10.1, 47.1],
      [10.11, 47.11],
    ]),
    half: 15,
  };
  const cleared = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [lane], []) });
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

// A lake as the planner sends it over the forest square's south-west quarter: its water one square fan, its shore anticlockwise round it with the water on its left.
const LAKE_BOX = Object.freeze({ west: 10.1, south: 47.1, east: 10.105, north: 47.105 });
/** @type {import("../../../docs/js/protocol.mjs").SkiLake} */
const SQUARE_LAKE = Object.freeze({
  level: 1490,
  water: [[10.1, 47.1, 10.105, 47.1, 10.105, 47.105, 10.1, 47.105]],
  edge: [[10.1, 47.1, 10.105, 47.1, 10.105, 47.105, 10.1, 47.105, 10.1, 47.1]],
});

await test("a lake sinks the scene's drawn terrain just below its level inside its water only, and a coarse tile's range holds its floor", () => {
  const index = lakeIndexOf([SQUARE_LAKE, { level: 1600, water: [], edge: [] }]);
  const floor = SQUARE_LAKE.level - LAKE_LOOK.sinkM;
  assert.equal(basinFloor(index, 10.102, 47.102), floor, "inside the water");
  assert.equal(basinFloor(index, 10.106, 47.102), Infinity, "beside it");
  assert.equal(basinFloor(index, 10.3, 47.2), Infinity, "far from it");
  // A tile's ground sinks within one of its pixels of the water too, so the mesh never rises above the level inside the shore.
  const pixel = /** @type {const} */ ([0.0002, 0.0002]);
  assert.equal(basinFloorNear(index, pixel, 10.1051, 47.102), floor, "a fraction of a pixel beside the water");
  assert.equal(basinFloorNear(index, pixel, 10.1055, 47.102), Infinity, "two pixels beside it");
  assert.ok(lakesReach(index, { west: 10.104, south: 47.104, east: 10.2, north: 47.2 }));
  assert.ok(!lakesReach(index, { west: 10.2, south: 47.104, east: 10.3, north: 47.2 }));
  // A lake whose water every belt covers draws none and sinks nothing.
  assert.equal(index.lakes.length, 1);
  const range = basinRange(index, { west: 10, south: 47, east: 10.25, north: 47.25 });
  assert.equal(range.low.height, floor);
  assert.equal(range.high.height, -Infinity, "a basin only sinks the terrain");
  // A tile the lake reaches into holds the floor at a point of the lake's water inside the tile, so a coarse tile sinks no ground beside the lake.
  const corner = { west: 10.104, south: 47.104, east: 10.2, north: 47.2 };
  const [lon, lat] = basinRange(index, corner).low.at;
  assert.ok(within(corner, lon, lat) && within(LAKE_BOX, lon, lat));
  assert.equal(basinRange(index, { west: 10.2, south: 47.2, east: 10.25, north: 47.25 }).low.height, Infinity);
});

await test("a lake's sheet lies flat at its level, looking up, and its edge reaches into the ground facing out of the lake", () => {
  const sheets = lakeSheets([SQUARE_LAKE]);
  const corners = sheets.positions.value.length / 3;
  const point = (/** @type {number} */ k) => [0, 1, 2].map((axis) => numberAt(sheets.positions.value, 3 * k + axis));
  const normal = (/** @type {number} */ k) => [0, 1, 2].map((axis) => numberAt(sheets.normals.value, 3 * k + axis));
  // The square fan's two triangles, then four sides of two triangles each.
  assert.equal(corners, 2 * 3 + 4 * 2 * 3);
  for (let k = 0; k < 6; k += 1) {
    assert.equal(point(k)[2], SQUARE_LAKE.level);
    assert.deepEqual(normal(k), [0, 0, 1]);
  }
  const heights = Array.from({ length: corners - 6 }, (_unused, k) => Number(point(k + 6)[2]));
  assert.deepEqual(
    [...new Set(heights)].toSorted((first, second) => first - second),
    [SQUARE_LAKE.level - LAKE_LOOK.edgeM, SQUARE_LAKE.level],
  );
  // Each side faces away from the lake's middle.
  const middle = [(LAKE_BOX.west + LAKE_BOX.east) / 2, (LAKE_BOX.south + LAKE_BOX.north) / 2];
  for (let k = 6; k < corners; k += 1) {
    const [east, north, up] = normal(k);
    const [lon, lat] = point(k);
    assert.equal(up, 0);
    assert.ok(Number(east) * (Number(lon) - Number(middle[0])) + Number(north) * (Number(lat) - Number(middle[1])) > 0);
  }
  assert.equal(lakeSheets([]).positions.value.length, 0);
});

await test("no conifer stands in a lake's water", async () => {
  const cell = await parseCell(validCell(), KEY);
  const at = /** @type {const} */ ([10.105, 47.105]);
  const all = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [], []) });
  const dry = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [], [SQUARE_LAKE]) });
  assert.ok(
    placesOf(all).some(([lon, lat]) => within(LAKE_BOX, lon, lat)),
    "the forest holds trees where the lake lies",
  );
  assert.ok(
    placesOf(dry).every(([lon, lat]) => !within(LAKE_BOX, lon, lat)),
    "none in the lake",
  );
  assert.equal(dry.count, placesOf(all).filter(([lon, lat]) => !within(LAKE_BOX, lon, lat)).length);
});

await test("a lake the terrain worker receives is whole: a finite level and its water's fans and its edge's polylines of finite lon and lat", () => {
  assert.ok(isLake(SQUARE_LAKE));
  assert.ok(isLake({ level: 1500, water: [], edge: [] }));
  for (const lake of [
    { ...SQUARE_LAKE, level: NaN },
    { ...SQUARE_LAKE, water: [[10.1, 47.1, 10.105, 47.1]] },
    { ...SQUARE_LAKE, water: [[10.1, 47.1, 10.105, 47.1, 10.105]] },
    { ...SQUARE_LAKE, edge: [[10.1, 47.1]] },
    { ...SQUARE_LAKE, edge: [[10.1, 47.1, Infinity, 47.1]] },
    { level: 1500, water: [] },
    null,
  ]) {
    assert.ok(!isLake(lake), JSON.stringify(lake));
  }
});

await test("rocks and bushes stand sparsely and repeatably on the open ground only, off every clearing and lake, and bushes only below their height", async () => {
  const cell = await parseCell(validCell(), KEY);
  const at = /** @type {const} */ ([10.105, 47.105]);
  const low = { cells: [cell], at, heightAt: () => OPEN_LOOK.bushBelowM - 1, clearings: clearingsOf([], [], []) };
  const { rocks, bushes } = openGround(low);
  assert.ok(rocks.count > 0 && bushes.count > 0);
  assert.deepEqual([...openGround(low).rocks.at], [...rocks.at], "the same places on every load");
  const places = [...placesOf(rocks), ...placesOf(bushes)];
  assert.ok(
    places.every(([lon, lat]) => !within(FOREST, lon, lat) && !within(LAKE, lon, lat)),
    "on the open ground beside the forest and the water only",
  );
  // Far sparser than a forest, whose every pixel holds its trees.
  const forest = forestTrees({ ...low, clearings: clearingsOf([], [], []) });
  assert.ok(places.length < forest.count / TREE_LOOK.perPixel);
  // A rock is a third to a whole tree's height, a bush a quarter of one, each partly sunk into the terrain.
  for (const k of Array.from({ length: rocks.count }, (_unused, index) => index)) {
    const { up } = stretchOf(rocks, k);
    const height = up / (1 + OPEN_LOOK.sinkShare);
    assert.ok(height >= TREE_LOOK.lowM * OPEN_LOOK.rockLow - 1e-6 && height <= TREE_LOOK.highM + 1e-6);
  }
  // At and above their height no bush stands, and the rocks stay.
  const high = openGround({ ...low, heightAt: () => OPEN_LOOK.bushBelowM });
  assert.equal(high.bushes.count, 0);
  assert.equal(high.rocks.count, rocks.count);
  // Nothing stands in a lake's water or on a piste.
  const lake = { level: 1490, water: [[10.11, 47.1, 10.12, 47.1, 10.12, 47.11, 10.11, 47.11]], edge: [] };
  const piste = {
    rows: [
      [
        [10.09, 47.104, 0],
        [10.09, 47.1045, 0],
        [10.09, 47.1055, 0],
        [10.09, 47.106, 0],
      ],
      [
        [10.13, 47.104, 0],
        [10.13, 47.1045, 0],
        [10.13, 47.1055, 0],
        [10.13, 47.106, 0],
      ],
    ],
  };
  const cleared = openGround({ ...low, clearings: clearingsOf([piste], [], [lake]) });
  const kept = [...placesOf(cleared.rocks), ...placesOf(cleared.bushes)];
  const water = { west: 10.11, south: 47.1, east: 10.12, north: 47.11 };
  assert.ok(
    places.some(([lon, lat]) => within(water, lon, lat)),
    "open ground where the lake lies",
  );
  assert.ok(
    kept.every(([lon, lat]) => !within(water, lon, lat)),
    "none in the lake",
  );
  assert.ok(
    kept.every(([, lat]) => lat < 47.104 || lat > 47.106),
    "none on the piste or its banks",
  );
});
