// The ski scene's graded terrain: the planner's graded rows painted into a terrain tile, each belt level across its line, its banks out to the terrain, and overlapping earthwork joined without a step.
import { TILE_PX, gradedHeights, gradingOf, tileHeights } from "../../../docs/js/drape.mjs";
import assert from "node:assert/strict";
import { test } from "node:test";

const ZOOM = 15;
const ORIGIN = { lon: 10.1, lat: 47.1 };
const M_PER_DEG = 111_320;
const KX = M_PER_DEG * Math.cos((ORIGIN.lat * Math.PI) / 180);
// The planner's norm bank slope, 2 : 3.
const BANK = 2 / 3;
// A sidehill rising east at 30 % and falling south at 20 %.
const BASE_M = 2000;
const EAST = 0.3;
const SOUTH = 0.2;
const HALF_M = 15;

/**
 * A point of the test's local frame, x east and y north in metres from the origin.
 * @param {number} x - east, m
 * @param {number} y - north, m
 * @returns {[number, number]} lon, lat
 */
const lonLat = (x, y) => [ORIGIN.lon + x / KX, ORIGIN.lat + y / M_PER_DEG];

/**
 * The sidehill's natural terrain.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {number} the elevation, m
 */
const sidehill = (lon, lat) => BASE_M + EAST * (lon - ORIGIN.lon) * KX - SOUTH * (lat - ORIGIN.lat) * M_PER_DEG;

/**
 * The terrain at a local point.
 * @param {number} x - east, m
 * @param {number} y - north, m
 * @returns {number} the elevation, m
 */
const terrainAt = (x, y) => sidehill(...lonLat(x, y));

/**
 * The tile and pixel of a local point.
 * @param {number} x - east, m
 * @param {number} y - north, m
 * @returns {{tile: {z: number, x: number, y: number}, pixel: number}} the tile and the pixel's index in it
 */
const pixelOf = (x, y) => {
  const [lon, lat] = lonLat(x, y);
  const scale = TILE_PX * 2 ** ZOOM;
  const phi = (lat * Math.PI) / 180;
  const column = Math.floor(((lon + 180) / 360) * scale);
  const row = Math.floor(((1 - Math.log(Math.tan(phi) + 1 / Math.cos(phi)) / Math.PI) / 2) * scale);
  return {
    tile: { z: ZOOM, x: Math.floor(column / TILE_PX), y: Math.floor(row / TILE_PX) },
    pixel: (row % TILE_PX) * TILE_PX + (column % TILE_PX),
  };
};

/**
 * The graded rows of a straight run due south along x on the sidehill, as the planner builds them: level across at the terrain of its centre, a cut bank east and a fill bank west, each meeting the plane.
 * @param {number} x - its centre line's east coordinate, m
 * @param {{half: number, fills: boolean, level: (y: number) => number}} belt - its half width, whether it fills and its height along the line
 * @returns {[number, number, number][][]} the rows, its end rows repeating its first and last vertex rows
 */
const runRows = (x, { half, fills, level }) => {
  const vertexRows = [120, 60, 0, -60, -120].map((y) => {
    const z = level(y);
    const cut = (terrainAt(x + half, y) - z) / (BANK - EAST);
    const fill = (z - terrainAt(x - half, y)) / (BANK - EAST);
    const westReach = Math.max(fill, 0) * Number(fills);
    return [
      [...lonLat(x + half + Math.max(cut, 0), y), z + BANK * Math.max(cut, 0)],
      [...lonLat(x + half, y), z],
      [...lonLat(x - half, y), z],
      [...lonLat(x - half - westReach, y), z - BANK * westReach],
    ];
  });
  return [vertexRows[0], ...vertexRows, vertexRows.at(-1)].map((row = []) =>
    row.map(([lon, lat, z]) => [Number(lon), Number(lat), Number(z)]),
  );
};

/**
 * A run on the sidehill whose belt lies at the terrain of its centre.
 * @param {number} x - its centre line's east coordinate, m
 * @returns {import("../../../docs/js/drape.mjs").GradedPiece} the piece
 */
const run = (x) => ({
  kind: "slope",
  id: `x${String(x)}`,
  rows: runRows(x, { half: HALF_M, fills: true, level: (y) => terrainAt(x, y) }),
});

/**
 * The graded terrain of the tile under the origin with these pieces.
 * @param {import("../../../docs/js/drape.mjs").GradedPiece[]} pieces - the pieces
 * @returns {(x: number, y: number) => number} the graded height at a local point
 */
const graded = (pieces) => {
  const { tile } = pixelOf(0, 0);
  const heights = gradedHeights(tile, sidehill, gradingOf(pieces));
  return (x, y) => {
    const at = pixelOf(x, y);
    assert.deepEqual(at.tile, tile);
    return Number(heights[at.pixel]);
  };
};

/**
 * The graded and the natural height across the line y = 0, one per pixel's width from west to east.
 * @param {(x: number, y: number) => number} surface - the graded surface
 * @param {[number, number]} span - from and to, m east
 * @returns {number[]} the graded heights
 */
const across = (surface, [from, to]) => {
  const step = (40_075_016 * Math.cos((ORIGIN.lat * Math.PI) / 180)) / (TILE_PX * 2 ** ZOOM);
  return Array.from({ length: Math.floor((to - from) / step) }, (_unused, k) => surface(from + k * step, 0));
};

/**
 * The bend between neighbouring pixels along a profile: its second differences.
 * @param {number[]} heights - the profile
 * @returns {number[]} the bends, m
 */
const bends = (heights) =>
  heights.slice(2).map((height, k) => Math.abs(height - 2 * Number(heights[k + 1]) + Number(heights[k])));

await test("a single run lies level across its belt, its cut and fill banks run out at 2:3 to the terrain, and beyond them the terrain is untouched", () => {
  const surface = graded([run(0)]);
  const centre = terrainAt(0, 0);
  // Pixels sample at their centres, so a point reads the height a few metres off it on the 30 % sidehill at most.
  const pixelM = 3.3;
  for (const x of [-12, -6, 0, 6, 12]) {
    assert.ok(Math.abs(surface(x, 0) - centre) < 0.05, `the belt at ${String(x)} m is level`);
  }
  const reach = (EAST * HALF_M) / (BANK - EAST);
  assert.ok(
    Math.abs(surface(HALF_M + reach / 2, 0) - (centre + BANK * (reach / 2))) < BANK * pixelM,
    "the cut bank rises at 2:3",
  );
  assert.ok(
    Math.abs(surface(-HALF_M - reach / 2, 0) - (centre - BANK * (reach / 2))) < BANK * pixelM,
    "the fill bank falls at 2:3",
  );
  for (const x of [-HALF_M - reach - 10, HALF_M + reach + 10, 200]) {
    assert.equal(surface(x, 0), surface(x, 0));
    assert.ok(Math.abs(surface(x, 0) - terrainAt(x, 0)) < EAST * pixelM, `the terrain at ${String(x)} m is natural`);
  }
});

await test("pixels outside every footprint keep the natural terrain exactly", () => {
  const { tile } = pixelOf(0, 0);
  const natural = tileHeights(tile, sidehill);
  const heights = gradedHeights(tile, sidehill, gradingOf([run(0)]));
  const far = pixelOf(-300, 0);
  assert.equal(heights[far.pixel], natural[far.pixel]);
  assert.deepEqual(gradedHeights(tile, sidehill, []), natural);
});

await test("two parallel runs whose banks overlap join without a step: the lower run's cut bank runs on at 2:3 into the upper one's fill", () => {
  // Regression: adding the deepest cut and the highest fill of overlapping earthwork stood terraces of metres between them.
  const heights = across(graded([run(0), run(40)]), [-40, 80]);
  const step = (40_075_016 * Math.cos((ORIGIN.lat * Math.PI) / 180)) / (TILE_PX * 2 ** ZOOM);
  const jumps = heights.slice(1).map((h, k) => Math.abs(h - Number(heights[k])));
  assert.ok(Math.max(...jumps) <= BANK * step * 1.05, `the steepest pixel step is ${String(Math.max(...jumps))} m`);
  // The upper belt keeps its level where the lower run's bank has risen to it.
  // The final smoothing rounds the crease where the bank runs into the upper belt, so that belt bends without a kink.
  assert.ok(Math.max(...bends(across(graded([run(0), run(40)]), [27, 52]))) < BANK * step * 0.1);
});

await test("where slopes overlap at different levels the final smoothing joins the groomed area as a whole without a crease, and a lone belt stays level", () => {
  // Regression: overlapping belts kept their own levels and the bank of the lower one, so junctions of many slopes stood bumps and holes.
  const step = (40_075_016 * Math.cos((ORIGIN.lat * Math.PI) / 180)) / (TILE_PX * 2 ** ZOOM);
  assert.ok(Math.max(...bends(across(graded([run(0), run(10)]), [-12, 22]))) < BANK * step * 0.05);
  const lone = across(graded([run(0)]), [-12, 12]);
  assert.ok(Math.max(...lone) - Math.min(...lone) < 0.05);
});

await test("a notch under a rope only digs: above the terrain it fills nothing, below it it cuts its floor and its banks", () => {
  const high = {
    kind: "notch",
    id: "high",
    rows: runRows(0, { half: 5, fills: false, level: (y) => terrainAt(0, y) + 5 }),
  };
  const low = {
    kind: "notch",
    id: "low",
    rows: runRows(0, { half: 5, fills: false, level: (y) => terrainAt(0, y) - 5 }),
  };
  const { tile } = pixelOf(0, 0);
  const natural = tileHeights(tile, sidehill);
  assert.deepEqual(
    gradedHeights(tile, sidehill, gradingOf([/** @type {import("../../../docs/js/drape.mjs").GradedPiece} */ (high)])),
    natural,
  );
  const dug = graded([/** @type {import("../../../docs/js/drape.mjs").GradedPiece} */ (low)]);
  assert.ok(Math.abs(dug(0, 0) - (terrainAt(0, 0) - 5)) < 0.05);
  assert.ok(Math.abs(dug(-2, 0) - (terrainAt(0, 0) - 5)) < 0.05, "the floor is level across");
  assert.ok(Math.abs(dug(2, 0) - (terrainAt(0, 0) - 5)) < 0.05, "the floor is level across");
});

/**
 * A station platform level at a height over the run's line.
 * @param {"bottom_platform" | "top_platform"} kind - a bottom or a top station's platform
 * @param {number} rise - its level over the terrain at the origin, m
 * @returns {import("../../../docs/js/drape.mjs").GradedPiece} the piece
 */
const platformAt = (kind, rise) => ({
  kind,
  id: `${kind}${String(rise)}`,
  rows: runRows(0, { half: 5, fills: true, level: () => terrainAt(0, 0) + rise }),
});

await test("a station platform lies over the slopes: its belt stays at its own level whether the piste lies above or below it", () => {
  // Regression: a piste through a station cut its platform down to the piste's belt.
  for (const rise of [-3, 3]) {
    const surface = graded([run(0), platformAt("bottom_platform", rise)]);
    for (const x of [-2, 0, 2]) {
      assert.ok(Math.abs(surface(x, 0) - (terrainAt(0, 0) + rise)) < 0.05, `the platform at ${String(rise)} m holds`);
    }
  }
});

await test("where two top platforms overlap the higher prevails, where two bottom platforms overlap the lower, and a top prevails over a bottom", () => {
  const tops = graded([platformAt("top_platform", -2), platformAt("top_platform", 2)]);
  const bottoms = graded([platformAt("bottom_platform", -2), platformAt("bottom_platform", 2)]);
  const mixed = graded([platformAt("top_platform", -2), platformAt("bottom_platform", 2)]);
  assert.ok(Math.abs(tops(0, 0) - (terrainAt(0, 0) + 2)) < 0.05);
  assert.ok(Math.abs(bottoms(0, 0) - (terrainAt(0, 0) - 2)) < 0.05);
  assert.ok(Math.abs(mixed(0, 0) - (terrainAt(0, 0) - 2)) < 0.05);
});
