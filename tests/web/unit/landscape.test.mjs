// The landscape cells: the contract every cell holds and the crash on a broken one, the forest mask's rows north to south, the ski scene's tiles of the forest floor and the bare rock of steep ground shown on the loaded terrain only, its trees beyond every piste, every lift's lane and every lake, its snow cannons along the slopes' left edges, then its bushes and rocks on the open ground in that order by the fall line's grade, and the planner's lakes: the basins they sink the scene's terrain into and the flat sheets of their water.
import {
  CANNON_LOOK,
  LAKE_LOOK,
  OPEN_LOOK,
  LANDSCAPE_MAXZOOM,
  MASK_SIDE,
  TREE_LOOK,
  basinRange,
  cannonsOf,
  cellsOver,
  cellsUnder,
  clearingsOf,
  forestTrees,
  isLake,
  lakeIndexOf,
  lakeSheets,
  lakesNear,
  offOtherBelts,
  openGround,
  openShares,
  landscapePixels,
  parseCell,
  parseLandscapeIndex,
  sunkGround,
} from "../../../docs/js/landscape.mjs";
import {
  SKI_TERRAIN_ZOOMS,
  TILE_PX,
  basinRimAt,
  drapeOf,
  gradedHeights,
  tileLat,
  tileLon,
  tileX,
  tileY,
} from "../../../docs/js/drape.mjs";
import { EARTH_CIRCUMFERENCE_M, METRES_PER_DEGREE, RAD_PER_DEG, distanceBetween } from "../../../docs/js/state.mjs";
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

// Level terrain, where no rock bares.
const LEVEL = () => 1500;

/**
 * A plane rising to the east at a grade.
 * @param {number} grade - rise over run
 * @returns {(lon: number, lat: number) => number} the terrain
 */
const planeOf = (grade) => (lon, lat) => 1500 + grade * (lon - 10.1) * METRES_PER_DEGREE * Math.cos(lat * RAD_PER_DEG);

await test("steep ground shows bare rock on the scene's tiles: none below the snow's angle, whole above the rock's, darker the steeper, under the forest floor", async () => {
  const cell = await parseCell(validCell(), KEY);
  const open = tileAt(10.2, 47.2, ZOOM);
  /**
   * A tile of open ground on a plane of a grade.
   * @param {number} grade - rise over run
   * @returns {Uint8ClampedArray | null} its pixels
   */
  const tileOn = (grade) =>
    landscapePixels({ tile: open.tile, cells: [cell], drape: { kind: "whole" }, heightAt: planeOf(grade) });
  assert.equal(tileOn(Math.tan(25 * RAD_PER_DEG)), null, "snow below the snow's angle");
  const cliff = tileOn(Math.tan(60 * RAD_PER_DEG));
  assert.ok(cliff !== null);
  assert.ok(
    Array.from({ length: TILE_PX * TILE_PX }, (_unused, k) => numberAt(cliff, RGBA * k + ALPHA)).every(
      (alpha) => alpha === 255,
    ),
    "whole rock above the rock's angle",
  );
  const middle = tileOn(Math.tan(42 * RAD_PER_DEG));
  assert.ok(middle !== null);
  const alphas = Array.from({ length: TILE_PX * TILE_PX }, (_unused, k) => numberAt(middle, RGBA * k + ALPHA));
  assert.ok(
    alphas.some((alpha) => alpha > 0 && alpha < 255),
    "partly bared inside the band",
  );
  assert.ok(new Set(alphas).size > 1, "the edge bent by noise, never one flat band");
  const brightness = (/** @type {Uint8ClampedArray} */ rgba, /** @type {number} */ k) =>
    numberAt(rgba, RGBA * k) + numberAt(rgba, RGBA * k + 1) + numberAt(rgba, RGBA * k + 2);
  const justBared = alphas.findIndex((alpha) => alpha > 0 && alpha < 128);
  assert.ok(justBared !== -1);
  assert.ok(brightness(cliff, 0) < brightness(middle, justBared), "darker the steeper");
  // On a steep forest the forest floor lies over the rock.
  const forest = tileAt(10.105, 47.105, ZOOM);
  const wooded = landscapePixels({
    tile: forest.tile,
    cells: [cell],
    drape: { kind: "whole" },
    heightAt: planeOf(Math.tan(60 * RAD_PER_DEG)),
  });
  const floor = landscapePixels({ tile: forest.tile, cells: [cell], drape: { kind: "whole" }, heightAt: LEVEL });
  assert.ok(wooded !== null && floor !== null);
  const inside = RGBA * forest.pixel(10.105, 47.105);
  assert.equal(numberAt(wooded, inside + ALPHA), 255);
  assert.ok(
    Math.abs(numberAt(wooded, inside) - numberAt(floor, inside)) < 40,
    "the forest floor's colour over the rock",
  );
});

await test("a tile of the ski scene's landscape shows the forest floor on the loaded terrain and nothing beyond it, and never paints a lake", async () => {
  const cell = await parseCell(validCell(), KEY);
  const { tile, pixel } = tileAt(10.105, 47.105, ZOOM);
  // The loaded terrain ends at 10.107 E, inside the forest square.
  const heightAt = terrainWestOf(10.107, () => 1500);
  const cells = cellsOver([cell], tile);
  assert.equal(cells.length, 1);
  const forest = landscapePixels({ tile, cells, drape: drapeOf(tile, heightAt), heightAt });
  assert.ok(forest !== null);
  const alpha = (/** @type {number} */ lon, /** @type {number} */ lat) => forest[RGBA * pixel(lon, lat) + ALPHA];
  assert.ok(Number(alpha(10.103, 47.105)) > 0, "forest on the terrain");
  assert.equal(alpha(10.109, 47.105), 0, "forest beyond the terrain");
  assert.equal(alpha(10.097, 47.105), 0, "no forest");
  // The lake is a sheet of its own: its tile, which holds no forest, shows nothing.
  const lake = tileAt(10.1025, 47.0525, ZOOM);
  assert.equal(landscapePixels({ tile: lake.tile, cells: [cell], drape: { kind: "whole" }, heightAt: LEVEL }), null);
  assert.equal(landscapePixels({ tile, cells, drape: { kind: "none" }, heightAt }), null);
});

await test("a forest's edge is drawn crisp on the deepest landscape tile, halfway between the mask's pixel centres, not smeared over a mask pixel", async () => {
  const cell = await parseCell(validCell(), KEY);
  // The forest's west edge runs along 10.1 E, between the centres of its westernmost marked pixels and the unmarked ones beside them.
  const edge = tileAt(10.1, 47.105, LANDSCAPE_MAXZOOM);
  const rgba = landscapePixels({ tile: edge.tile, cells: [cell], drape: { kind: "whole" }, heightAt: LEVEL });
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
  const trees = forestTrees({
    cells: [cell],
    at,
    heightAt: () => 1500,
    clearings: clearingsOf([], [], []),
    cannons: [],
  });
  // Every forest pixel of the square holds its trees, and the square lies well within the trees' distance.
  assert.equal(trees.count, 36 * 36 * TREE_LOOK.perPixel);
  assert.ok(
    placesOf(trees).every(([lon, lat]) => within(FOREST, lon, lat)),
    "on the forest only",
  );
  assert.equal(trees.at[2], 1500 - TREE_LOOK.sinkM);
  assert.ok(stretchOf(trees, 0).up >= TREE_LOOK.lowM + TREE_LOOK.sinkM - 1e-3);
  const again = forestTrees({
    cells: [cell],
    at,
    heightAt: () => 1500,
    clearings: clearingsOf([], [], []),
    cannons: [],
  });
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
  const cleared = forestTrees({
    cells: [cell],
    at,
    heightAt: () => 1500,
    clearings: clearingsOf([piste], [], []),
    cannons: [],
  });
  assert.ok(cleared.count < trees.count);
  assert.ok(
    placesOf(cleared).every(([, lat]) => lat < 47.104 || lat > 47.106),
    "none on the piste or its banks",
  );
  // Far from the forest, and beyond the terrain, no tree stands.
  const far = forestTrees({ cells: [cell], at: [10.2, 47.2], heightAt: () => 1500, clearings: new Map(), cannons: [] });
  assert.equal(far.count, 0);
  const beyond = forestTrees({ cells: [cell], at, heightAt: () => NaN, clearings: new Map(), cannons: [] });
  assert.equal(beyond.count, 0);
});

await test("no conifer stands in a lift's lane: the strip along its line from station to station, its half width either side", async () => {
  const cell = await parseCell(validCell(), KEY);
  const at = /** @type {const} */ ([10.105, 47.105]);
  const all = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [], []), cannons: [] });
  // A lift running diagonally across the forest square from its south-west corner to its north-east corner, 15 m either side.
  const lane = {
    line: /** @type {const} */ ([
      [10.1, 47.1],
      [10.11, 47.11],
    ]),
    half: 15,
  };
  const cleared = forestTrees({
    cells: [cell],
    at,
    heightAt: () => 1500,
    clearings: clearingsOf([], [lane], []),
    cannons: [],
  });
  const metresPerLon = METRES_PER_DEGREE * Math.cos(47.1 * RAD_PER_DEG);
  const [lineEast, lineNorth] = [0.01 * metresPerLon, 0.01 * METRES_PER_DEGREE];
  const length = Math.hypot(lineEast, lineNorth);
  /**
   * How far a place lies across the lift's line, and where along it as a share of the line.
   * @param {[number, number]} place - lon and lat
   * @returns {{across: number, share: number}} the distance across, m, and the share along
   */
  const offLine = ([lon, lat]) => {
    const [east, north] = [(lon - 10.1) * metresPerLon, (lat - 47.1) * METRES_PER_DEGREE];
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

await test("no conifer's crown reaches a snow cannon standing in the forest, and the forest stands on round it", async () => {
  // Regression: trees knew nothing of the cannons, so a cannon beside a piste through the forest had a tree through it.
  const cell = await parseCell(validCell(), KEY);
  const at = /** @type {const} */ ([10.105, 47.105]);
  const all = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [], []), cannons: [] });
  // The cannon stands right on a tree's foot.
  const foot = itemAt(placesOf(all), 0);
  const cannon = { lon: numberAt(foot, 0), lat: numberAt(foot, 1), heading: 0 };
  const kept = forestTrees({
    cells: [cell],
    at,
    heightAt: () => 1500,
    clearings: clearingsOf([], [], []),
    cannons: [cannon],
  });
  const metresPerLon = METRES_PER_DEGREE * Math.cos(cannon.lat * RAD_PER_DEG);
  const apart = (/** @type {[number, number]} */ [lon, lat]) =>
    Math.hypot((lon - cannon.lon) * metresPerLon, (lat - cannon.lat) * METRES_PER_DEGREE);
  const widest = CANNON_LOOK.reachM + (TREE_LOOK.highM * TREE_LOOK.crownShare) / 2;
  assert.ok(
    placesOf(all).some((place) => apart(place) <= widest),
    "the forest holds trees where the cannon stands",
  );
  assert.ok(
    placesOf(kept).every((place) => apart(place) > CANNON_LOOK.reachM),
    "none over its footprint",
  );
  assert.ok(kept.count < all.count && kept.count > 0, "only the trees round the cannon give way");
});

// A lake as the planner sends it over the forest square's south-west quarter: its water one square fan, its shore anticlockwise round it with the water on its left.
const LAKE_BOX = Object.freeze({ west: 10.1, south: 47.1, east: 10.105, north: 47.105 });
/** @type {import("../../../docs/js/protocol.mjs").SkiLake} */
const SQUARE_LAKE = Object.freeze({
  level: 1490,
  water: [[10.1, 47.1, 10.105, 47.1, 10.105, 47.105, 10.1, 47.105]],
  edge: [[10.1, 47.1, 10.105, 47.1, 10.105, 47.105, 10.1, 47.105, 10.1, 47.1]],
});

// A pixel of the shallower ski zoom at the square lake's latitude, degrees of longitude.
const FACE_DEG = 360 / (TILE_PX * 2 ** SKI_TERRAIN_ZOOMS.shallow);

await test("a lake sinks the scene's drawn terrain just below its level under its water and round it, its rim rising to the terrain beyond, and a coarse tile's range holds its floor", () => {
  const index = lakeIndexOf([SQUARE_LAKE, { level: 1600, water: [], edge: [] }]);
  const floor = SQUARE_LAKE.level - LAKE_LOOK.sinkM;
  const plain = SQUARE_LAKE.level + 4;
  const rim = basinRimAt(SKI_TERRAIN_ZOOMS.shallow);
  const ground = sunkGround(index, rim, () => plain);
  // The rim's flat reach and its face, in pixels of the shallower ski zoom.
  const [flat, face] = [rim.flat * TILE_PX, rim.face * TILE_PX];
  assert.equal(ground(10.102, 47.102), floor, "inside the water");
  // The ground sinks within a pixel's diagonal of the water too, so the mesh never rises above the level inside the shore.
  assert.equal(ground(10.105 + 0.9 * flat * FACE_DEG, 47.102), floor, "within the flat reach beside the water");
  const onFace = ground(10.105 + (flat + face / 2) * FACE_DEG, 47.102);
  assert.ok(onFace > floor && onFace < plain, "the rim's face climbs from the floor to the terrain");
  assert.equal(ground(10.105 + (flat + face + 0.1) * FACE_DEG, 47.102), plain, "beyond the rim the terrain shows");
  assert.equal(ground(10.3, 47.2), plain, "far from it");
  assert.equal(sunkGround(index, rim, () => floor - 10)(10.102, 47.102), floor - 10, "a basin only sinks the terrain");
  assert.ok(Number.isNaN(sunkGround(index, rim, () => NaN)(10.102, 47.102)), "no terrain stays no terrain");
  // A tile looks only at the lakes whose basin with its rim reaches into it.
  const reaching = (/** @type {{west: number, south: number, east: number, north: number}} */ box) =>
    lakesNear(index, rim, box).lakes.length;
  assert.equal(reaching({ west: 10.104, south: 47.104, east: 10.2, north: 47.2 }), 1);
  assert.equal(reaching({ west: 10.105 + flat * FACE_DEG, south: 47.104, east: 10.2, north: 47.2 }), 1);
  assert.equal(reaching({ west: 10.2, south: 47.104, east: 10.3, north: 47.2 }), 0);
  // North of the water too: a face pixel spans this many degrees of latitude there.
  const faceLatDeg = FACE_DEG * Math.cos(47.105 * RAD_PER_DEG);
  assert.equal(reaching({ west: 10.1, south: 47.105 + flat * faceLatDeg, east: 10.105, north: 47.2 }), 1);
  assert.equal(reaching({ west: 10.1, south: 47.105 + 2 * (flat + face) * faceLatDeg, east: 10.105, north: 47.2 }), 0);
  // Where two lakes' rims meet the lower basin prevails, and neither sinks the other's water.
  const gap = (flat + face) * FACE_DEG;
  const east = 10.105 + gap;
  const lower = {
    level: SQUARE_LAKE.level - 2,
    water: [[east, 47.1, 10.11, 47.1, 10.11, 47.105, east, 47.105]],
    edge: [[east, 47.1, 10.11, 47.1, 10.11, 47.105, east, 47.105, east, 47.1]],
  };
  const pair = sunkGround(lakeIndexOf([SQUARE_LAKE, lower]), rim, () => plain);
  assert.equal(pair(10.105 + gap / 2, 47.102), lower.level - LAKE_LOOK.sinkM, "between them the lower floor");
  assert.equal(pair(10.102, 47.102), floor, "the higher lake keeps its own floor");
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

// The round lake: its centre in the middle of a tile of the deeper ski zoom, so the lake with its rim lies inside the tiles of both ski zooms, its radius, m, the points of its shore, the plain round it, as high above its level as the uphill shore of a lake on a slope, m, and the degrees of latitude per metre.
const ROUND = Object.freeze({
  lon: tileLon(34_643.5, SKI_TERRAIN_ZOOMS.deep),
  lat: tileLat(23_050.5, SKI_TERRAIN_ZOOMS.deep),
  radiusM: 40,
  points: 360,
  riseM: 6,
});
const ROUND_KX = METRES_PER_DEGREE * Math.cos(ROUND.lat * RAD_PER_DEG);
// How far the shore's straight segments lie inside its circle at most, m.
const ROUND_SAGITTA_M = ROUND.radiusM * (1 - Math.cos(Math.PI / ROUND.points));

/**
 * A round lake as the planner sends it: its water one fan through its shore's points, which lie on its circle, and its shore round it with the water on its left.
 * @returns {import("../../../docs/js/protocol.mjs").SkiLake} the lake
 */
const roundLake = () => {
  const shore = Array.from({ length: ROUND.points }, (_unused, k) => {
    const turn = (2 * Math.PI * k) / ROUND.points;
    return [
      ROUND.lon + (ROUND.radiusM * Math.cos(turn)) / ROUND_KX,
      ROUND.lat + (ROUND.radiusM * Math.sin(turn)) / METRES_PER_DEGREE,
    ];
  });
  return { level: 2000, water: [shore.flat()], edge: [[...shore, itemAt(shore, 0)].flat()] };
};

await test("a round lake's sunk basin rim climbs from its floor to the terrain over one pixel of the shallower ski zoom at both ski zooms, never as a staircase of whole pixels, and holds the water whole", () => {
  // Regression (Ischgl, the lake beside the Piz Davo Lais lift): the basin sank every sample within one pixel of the water and none beyond, so its rim jumped from the floor to the terrain between two pixel centres and stood as a staircase of whole pixels beside the water sheet's rounded outline.
  // Criterion, at both ski zooms: no two neighbouring pixels of a graded tile differ by more than the face's slope, the rise from the basin's floor to the terrain over one pixel of the shallower zoom, times how far apart from the shore their centres lie, give or take the shore's sagitta; a staircase jumps the whole rise between two centres that lie nearly as far from the shore. Every pixel within one of the tile's pixels of the water in both axes lies at the floor, so the ground the mesh interpolates over the water never rises above its level, and every pixel beyond the rim shows the terrain.
  const lake = roundLake();
  const index = lakeIndexOf([lake]);
  const floor = lake.level - LAKE_LOOK.sinkM;
  const plain = lake.level + ROUND.riseM;
  const faceM =
    (EARTH_CIRCUMFERENCE_M * Math.cos(ROUND.lat * RAD_PER_DEG)) / (TILE_PX * 2 ** SKI_TERRAIN_ZOOMS.shallow);
  const slope = (plain - floor) / faceM;
  for (const z of [SKI_TERRAIN_ZOOMS.shallow, SKI_TERRAIN_ZOOMS.deep]) {
    const tile = { z, x: Math.floor(tileX(ROUND.lon, z)), y: Math.floor(tileY(ROUND.lat, z)) };
    const rim = basinRimAt(z);
    const heights = gradedHeights(
      tile,
      sunkGround(index, rim, () => plain),
      [],
    );
    const pixelM = faceM / 2 ** (z - SKI_TERRAIN_ZOOMS.shallow);
    const centres = Array.from({ length: TILE_PX * TILE_PX }, (_unused, pixel) => {
      const east = (tileLon(tile.x + ((pixel % TILE_PX) + 0.5) / TILE_PX, z) - ROUND.lon) * ROUND_KX;
      const north =
        (tileLat(tile.y + (Math.floor(pixel / TILE_PX) + 0.5) / TILE_PX, z) - ROUND.lat) * METRES_PER_DEGREE;
      // How far out of the shore the centre lies, 0 inside it, and how far from the water its box of one pixel either way reaches.
      const out = Math.max(Math.hypot(east, north) - ROUND.radiusM, 0);
      const box = Math.hypot(Math.max(Math.abs(east) - pixelM, 0), Math.max(Math.abs(north) - pixelM, 0));
      return { out, isOverWater: box < ROUND.radiusM - ROUND_SAGITTA_M, height: numberAt(heights, pixel) };
    });
    const steps = centres.flatMap((here, pixel) =>
      [1, TILE_PX]
        .filter((step) => pixel + step < centres.length && (step === TILE_PX || pixel % TILE_PX < TILE_PX - 1))
        .map((step) => {
          const next = itemAt(centres, pixel + step);
          return { rise: Math.abs(next.height - here.height), apart: Math.abs(next.out - here.out) };
        }),
    );
    const steep = steps.filter(({ rise, apart }) => rise > slope * (apart + 2 * ROUND_SAGITTA_M) * 1.001 + 1e-6);
    assert.deepEqual(steep.slice(0, 5), [], `steps steeper than the face at zoom ${String(z)}`);
    const risen = centres.filter(({ isOverWater, height }) => isOverWater && height > floor + 1e-9);
    assert.deepEqual(risen.slice(0, 5), [], `the ground over the water rises at zoom ${String(z)}`);
    const beyond = (rim.flat + rim.face) * TILE_PX * faceM + ROUND_SAGITTA_M;
    const changed = centres.filter(({ out, height }) => out > beyond && height !== plain);
    assert.deepEqual(changed.slice(0, 5), [], `the terrain beyond the rim changes at zoom ${String(z)}`);
    const onFace = centres.filter(({ height }) => height > floor + 0.05 && height < plain - 0.05);
    assert.ok(
      onFace.length > (2 * Math.PI * ROUND.radiusM) / pixelM,
      `${String(onFace.length)} pixels on the rim's face at zoom ${String(z)}`,
    );
  }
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
  const all = forestTrees({ cells: [cell], at, heightAt: () => 1500, clearings: clearingsOf([], [], []), cannons: [] });
  const dry = forestTrees({
    cells: [cell],
    at,
    heightAt: () => 1500,
    clearings: clearingsOf([], [], [SQUARE_LAKE]),
    cannons: [],
  });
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

// A merge distance of the size the planner learns, whose share the rocks and bushes keep from what was placed before them, m.
const MERGE_M = 40;
const SPACING_M = MERGE_M * OPEN_LOOK.spacingShare;

/**
 * Whether no two places lie within the open ground's spacing of each other.
 * @param {readonly [number, number][]} places - the places, lon and lat
 * @returns {boolean} true where all lie apart
 */
const isApart = (places) =>
  places.every((place, k) => places.every((other, j) => j === k || distanceBetween(place, other) > SPACING_M));

/**
 * The open ground's things round a point on a terrain, with no cannon placed before them.
 * @param {import("../../../docs/js/landscape.mjs").LandscapeCell} cell - the cell
 * @param {(lon: number, lat: number) => number} heightAt - the terrain
 * @returns {Parameters<typeof openGround>[0]} the arguments
 */
const openArgs = (cell, heightAt) => ({
  cells: [cell],
  at: /** @type {const} */ ([10.105, 47.105]),
  heightAt,
  clearings: clearingsOf([], [], []),
  cannons: [],
  merge: MERGE_M,
});

await test("rocks and bushes stand sparsely and repeatably on the open ground only, off every clearing and lake, and bushes only below their height", async () => {
  const cell = await parseCell(validCell(), KEY);
  const low = openArgs(cell, () => OPEN_LOOK.bushBelowM - 1);
  const { rocks, bushes } = openGround(low);
  assert.ok(rocks.count > 0 && bushes.count > 0);
  assert.deepEqual([...openGround(low).rocks.at], [...rocks.at], "the same places on every load");
  const places = [...placesOf(rocks), ...placesOf(bushes)];
  assert.ok(
    places.every(([lon, lat]) => !within(FOREST, lon, lat) && !within(LAKE, lon, lat)),
    "on the open ground beside the forest and the water only",
  );
  // Far sparser than a forest, whose every pixel holds its trees.
  const forest = forestTrees({ ...low, clearings: clearingsOf([], [], []), cannons: [] });
  assert.ok(places.length < forest.count / TREE_LOOK.perPixel);
  // A rock is a bush's to a full tree's height, a bush an eighth to a quarter of a tree's, each partly sunk into the terrain, most of them small and the big ones few.
  const heightsOf = (/** @type {import("../../../docs/js/landscape.mjs").Placed} */ placed) =>
    Array.from({ length: placed.count }, (_unused, k) => stretchOf(placed, k).up / (1 + OPEN_LOOK.sinkShare));
  // The rocks are judged on a steep plane, where they stand many.
  const [rockHeights, bushHeights] = [
    heightsOf(openGround(openArgs(cell, planeOf(OPEN_LOOK.rockSteepGrade))).rocks),
    heightsOf(bushes),
  ];
  const [lowest, tallest] = [TREE_LOOK.lowM * OPEN_LOOK.bushHeight, TREE_LOOK.highM];
  assert.ok(rockHeights.every((height) => height >= lowest - 1e-6 && height <= tallest + 1e-6));
  const third = (tallest - lowest) / 3;
  assert.ok(
    rockHeights.some((height) => height > tallest - third),
    "some rocks as tall as a tree",
  );
  const middle = (lowest + tallest) / 2;
  assert.ok(
    rockHeights.filter((height) => height < middle).length > (2 * rockHeights.length) / 3,
    "most rocks smaller than the middle of their range",
  );
  const [bushLow, bushHigh] = [lowest * OPEN_LOOK.bushLowShare, TREE_LOOK.highM * OPEN_LOOK.bushHeight];
  assert.ok(bushHeights.every((height) => height >= bushLow - 1e-6 && height <= bushHigh + 1e-6));
  assert.ok(
    bushHeights.filter((height) => height < (bushLow + bushHigh) / 2).length > (2 * bushHeights.length) / 3,
    "most bushes small",
  );
  // At and above their height no bush stands, and every rock stays, joined by those the bushes kept away.
  const high = openGround({ ...low, heightAt: () => OPEN_LOOK.bushBelowM });
  assert.equal(high.bushes.count, 0);
  const highRocks = new Set(placesOf(high.rocks).map((place) => place.join(" ")));
  assert.ok(placesOf(rocks).every((place) => highRocks.has(place.join(" "))));
  assert.ok(high.rocks.count > rocks.count, "no bush keeps a rock away");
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

await test("bushes stand the more the flatter and rocks the more the steeper the fall line, each by a continuous function of its grade", async () => {
  const grades = Array.from({ length: 401 }, (_unused, k) => k / 200);
  const shares = grades.map((grade) => openShares(grade));
  for (const [k, share] of shares.slice(1).entries()) {
    const before = itemAt(shares, k);
    assert.ok(share.bush <= before.bush && share.rock >= before.rock, "bushes never rise and rocks never fall");
    // Continuous: a step of a two-hundredth of the grade changes either share by little.
    assert.ok(Math.abs(share.bush - before.bush) < 5e-3 && Math.abs(share.rock - before.rock) < 5e-3);
  }
  assert.ok(itemAt(shares, 0).bush > itemAt(shares, 0).rock, "level ground holds more bushes than rocks");
  assert.ok(itemAt(shares, -1).rock > itemAt(shares, -1).bush, "a cliff holds more rocks than bushes");
  // The rocks rise ever faster: the second half of the way to the steep grade adds more than the first.
  const rises = [0, OPEN_LOOK.rockSteepGrade / 2, OPEN_LOOK.rockSteepGrade].map((grade) => openShares(grade).rock);
  assert.ok(itemAt(rises, 2) - itemAt(rises, 1) > itemAt(rises, 1) - itemAt(rises, 0));
  assert.equal(itemAt(shares, -1).bush, 0);
  // On the terrain the ground's own fall line decides: a plane rising one in one to the east against a level one.
  const cell = await parseCell(validCell(), KEY);
  const level = openGround(openArgs(cell, () => 1500));
  const steep = openGround(
    openArgs(cell, (lon, lat) => 1500 + (lon - 10.1) * METRES_PER_DEGREE * Math.cos(lat * RAD_PER_DEG)),
  );
  assert.ok(steep.rocks.count > level.rocks.count, "more rocks on the steep plane");
  assert.ok(steep.bushes.count < level.bushes.count, "fewer bushes on the steep plane");
  assert.ok(level.bushes.count > level.rocks.count, "on level ground bushes outnumber rocks");
});

await test("the open ground is placed in order, snow cannons, bushes, rocks, none within half the merge distance of one placed before, the same wherever the guest stands", async () => {
  const cell = await parseCell(validCell(), KEY);
  // The cannon stands where a bush would, so without it something stands there.
  const [cannonLon, cannonLat] = itemAt(placesOf(openGround(openArgs(cell, () => 1500)).bushes), 0);
  const cannon = { lon: cannonLon, lat: cannonLat, heading: 0 };
  const args = { ...openArgs(cell, () => 1500), cannons: [cannon] };
  const { rocks, bushes } = openGround(args);
  const [bushPlaces, rockPlaces] = [placesOf(bushes), placesOf(rocks)];
  assert.ok(bushPlaces.length > 0 && rockPlaces.length > 0);
  const foot = [cannon.lon, cannon.lat];
  assert.ok(
    [...bushPlaces, ...rockPlaces].every((place) => distanceBetween(place, foot) > SPACING_M),
    "nothing within the spacing of a cannon",
  );
  assert.ok(
    rockPlaces.every((rock) => bushPlaces.every((bush) => distanceBetween(rock, bush) > SPACING_M)),
    "no rock within the spacing of a bush",
  );
  assert.ok(isApart(bushPlaces), "no two bushes within the spacing");
  assert.ok(isApart(rockPlaces), "no two rocks within the spacing");
  // Without the cannon, things stand where it stood.
  const free = openGround({ ...args, cannons: [] });
  assert.ok(
    [...placesOf(free.bushes), ...placesOf(free.rocks)].some((place) => distanceBetween(place, foot) <= SPACING_M),
  );
  // A guest a little away sees the same things wherever both views reach, so nothing flickers as it skis.
  const moved = openGround({ ...args, at: [10.107, 47.106] });
  /**
   * The places of things that both views see well inside the trees' distance.
   * @param {[number, number][]} places - the places
   * @returns {string[]} the places both views hold, as text
   */
  const shared = (places) =>
    places
      .filter(
        (place) =>
          distanceBetween(place, args.at) < TREE_LOOK.nearM - 50 &&
          distanceBetween(place, [10.107, 47.106]) < TREE_LOOK.nearM - 50,
      )
      .map((place) => place.join(" "));
  assert.deepEqual(shared(placesOf(moved.bushes)), shared(bushPlaces));
  assert.deepEqual(shared(placesOf(moved.rocks)), shared(rockPlaces));
});

/**
 * A place in metres east and north of an origin, lon and lat.
 * @param {readonly [number, number]} origin - lon and lat
 * @param {readonly [number, number]} metres - east and north, m
 * @returns {[number, number]} the place
 */
const placeAt = ([lon, lat], [east, north]) => [
  lon + east / (METRES_PER_DEGREE * Math.cos(lat * RAD_PER_DEG)),
  lat + north / METRES_PER_DEGREE,
];

// An open stretch of the test cell, far from its forest and its lake.
const OPEN = /** @type {const} */ ([10.2, 47.2]);
const NOTHING = Object.freeze({ boxes: [], signs: [] });

await test("snow cannons stand at their places along the slopes' left edges, each left out where a lift lane, a lake, a station's box or a signpost stands, and none moves to make room", () => {
  // Five places 300 m apart due east, each facing north across its piste.
  const sites = [0, 1, 2, 3, 4].map((k) => {
    const [lon, lat] = placeAt(OPEN, [k * 300, 0]);
    return { lon, lat, heading: 0 };
  });
  const args = { sites, lanes: [], lakes: [], taken: NOTHING, merge: MERGE_M };
  assert.deepEqual(cannonsOf(args), sites, "on open ground every place holds its cannon");
  // A lane passing beside the first within the cannon's reach, a lake under the second, a station's box over the third and a signpost by the fourth.
  const lane = {
    line: [placeAt(OPEN, [CANNON_LOOK.reachM - 1, -100]), placeAt(OPEN, [CANNON_LOOK.reachM - 1, 100])],
    half: 1,
  };
  const lake = {
    level: 1490,
    water: [
      [
        ...placeAt(OPEN, [290, -10]),
        ...placeAt(OPEN, [310, -10]),
        ...placeAt(OPEN, [310, 10]),
        ...placeAt(OPEN, [290, 10]),
      ],
    ],
    edge: [],
  };
  const box = /** @type {const} */ ([
    [598, -2],
    [602, -2],
    [602, 2],
    [598, 2],
  ]).map((corner) => placeAt(OPEN, corner));
  const sign = placeAt(OPEN, [900, MERGE_M - 1]);
  const standing = cannonsOf({ ...args, lanes: [lane], lakes: [lake], taken: { boxes: [box], signs: [sign] } });
  assert.deepEqual(standing, [itemAt(sites, 4)], "only the last place stands, in its own place");
  // A signpost beyond the merge distance takes none.
  const far = cannonsOf({ ...args, taken: { ...NOTHING, signs: [placeAt(OPEN, [900, MERGE_M + 1])] } });
  assert.deepEqual(far, sites);
});

// Regression: a cannon just beyond one piste's left edge stood on a neighbouring piste that ran close beside that edge without meeting it.
await test("a snow cannon stands beside its own piste's edge, and none stands on another piste running close beside that edge", () => {
  /**
   * A straight belt due east, its line this far north of the open stretch, as wide as twice its half width.
   * @param {number} north - its line north of the open stretch, m
   * @param {number} half - its half width, m
   * @returns {import("../../../docs/js/landscape.mjs").Lane} the belt
   */
  const belt = (north, half) => ({ line: [placeAt(OPEN, [-200, north]), placeAt(OPEN, [200, north])], half });
  // Its own piste 15 m wide either side, its left edge the cannon's place out south of it.
  const ownBelt = belt(-(15 + CANNON_LOOK.outM), 15);
  const own = clearingsOf([], [ownBelt], []);
  const [lon, lat] = placeAt(OPEN, [0, 0]);
  const sites = [{ lon, lat, heading: 180 }];
  const apart = clearingsOf([], [ownBelt, belt(CANNON_LOOK.reachM + 1 + 10, 10)], []);
  assert.deepEqual(offOtherBelts(sites, { own, belts: apart }), sites, "its own belt under its footprint takes none");
  const close = clearingsOf([], [ownBelt, belt(CANNON_LOOK.reachM - 1 + 10, 10)], []);
  assert.deepEqual(offOtherBelts(sites, { own, belts: close }), [], "another piste within its reach takes it");
});
