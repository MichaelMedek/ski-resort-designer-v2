// The ski scene's graded terrain: the planner's graded rows painted into a terrain tile, each belt level across its line, its banks out to the terrain, and overlapping earthwork joined without a step.
import {
  SKI_TERRAIN_ZOOMS,
  TILE_PX,
  gradedHeights,
  gradingOf,
  guarded,
  smoothingAt,
  tileHeights,
  tileLat,
  tileLon,
  tileX,
  tileY,
} from "../../../docs/js/drape.mjs";
import { itemAt, numberAt } from "../../../docs/js/strict.mjs";
import { pisteSurfaces, trackLines } from "../../../docs/js/ski.mjs";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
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
  const heights = gradedHeights(tile, sidehill, gradingOf(pieces, sidehill));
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
  const heights = gradedHeights(tile, sidehill, gradingOf([run(0)], sidehill));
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
    gradedHeights(
      tile,
      sidehill,
      gradingOf([/** @type {import("../../../docs/js/drape.mjs").GradedPiece} */ (high)], sidehill),
    ),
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

await test("a tunnel portal's platform lies over the run at its own level as a station's does, the lower prevailing where it meets a bottom station's, a top station's prevailing over it", () => {
  const portal = {
    kind: /** @type {const} */ ("portal_platform"),
    id: "portal",
    rows: runRows(0, { half: 5, fills: true, level: () => terrainAt(0, 0) + 2 }),
  };
  const surface = graded([run(0), portal]);
  for (const x of [-2, 0, 2]) {
    assert.ok(Math.abs(surface(x, 0) - (terrainAt(0, 0) + 2)) < 0.05, "the portal's platform holds its level");
  }
  assert.ok(Math.abs(graded([portal, platformAt("bottom_platform", -2)])(0, 0) - (terrainAt(0, 0) - 2)) < 0.05);
  assert.ok(Math.abs(graded([portal, platformAt("top_platform", 3)])(0, 0) - (terrainAt(0, 0) + 3)) < 0.05);
});

await test("where two top platforms overlap the higher prevails, where two bottom platforms overlap the lower, and a top prevails over a bottom", () => {
  const tops = graded([platformAt("top_platform", -2), platformAt("top_platform", 2)]);
  const bottoms = graded([platformAt("bottom_platform", -2), platformAt("bottom_platform", 2)]);
  const mixed = graded([platformAt("top_platform", -2), platformAt("bottom_platform", 2)]);
  assert.ok(Math.abs(tops(0, 0) - (terrainAt(0, 0) + 2)) < 0.05);
  assert.ok(Math.abs(bottoms(0, 0) - (terrainAt(0, 0) - 2)) < 0.05);
  assert.ok(Math.abs(mixed(0, 0) - (terrainAt(0, 0) - 2)) < 0.05);
});

/**
 * The corners of the triangles a piece paints, in a tile's pixels with their heights, two per quad between neighbouring rows.
 * @param {{rows: readonly (readonly import("../../../docs/js/drape.mjs").GradePoint[])[]}} piece - the piece, as the planner sends it or as it is drawn
 * @param {{z: number, x: number, y: number}} tile - the tile
 * @param {{pairs: (k: number) => boolean, quads: readonly number[]}} take - which pairs of rows to take, by the first's index, and which quads across: 0 the left bank, 1 the belt, 2 the right bank
 * @returns {(readonly [number, number, number])[][]} each triangle's three corners: column, row, height
 */
const trianglesOf = (piece, tile, { pairs, quads }) => {
  const pixels = piece.rows.map((row) =>
    row.map(
      ([lon, lat, z]) =>
        /** @type {const} */ ([
          (tileX(lon, tile.z) - tile.x) * TILE_PX - 1 / 2,
          (tileY(lat, tile.z) - tile.y) * TILE_PX - 1 / 2,
          z,
        ]),
    ),
  );
  return pixels
    .slice(0, -1)
    .filter((_row, k) => pairs(k))
    .flatMap((row) => {
      const next = itemAt(pixels, pixels.indexOf(row) + 1);
      return quads.flatMap((q) => {
        const corners = [itemAt(row, q), itemAt(row, q + 1), itemAt(next, q + 1), itemAt(next, q)];
        return [
          [itemAt(corners, 0), itemAt(corners, 1), itemAt(corners, 2)],
          [itemAt(corners, 0), itemAt(corners, 2), itemAt(corners, 3)],
        ];
      });
    });
};

/**
 * The height of a triangle's plane at a pixel's centre where the triangle holds the pixel, minus infinity elsewhere.
 * @param {(readonly [number, number, number])[]} corners - column, row and height of its three corners
 * @param {number} column - the pixel's column
 * @param {number} row - the pixel's row
 * @returns {number} the height
 */
const planeAt = (corners, column, row) => {
  const [a, b, c] = [itemAt(corners, 0), itemAt(corners, 1), itemAt(corners, 2)];
  const area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const wb = ((column - a[0]) * (c[1] - a[1]) - (row - a[1]) * (c[0] - a[0])) / area;
  const wc = ((b[0] - a[0]) * (row - a[1]) - (b[1] - a[1]) * (column - a[0])) / area;
  const isInside = area !== 0 && wb >= 0 && wc >= 0 && wb + wc <= 1;
  if (isInside) {
    return (1 - wb - wc) * a[2] + wb * b[2] + wc * c[2];
  } else if (!isInside) {
    return -Infinity;
  } else {
    throw new Error("unreachable: a triangle holds a pixel or not");
  }
};

await test("off every slope's belt the graded surface never stands above the terrain raised to the highest plane any graded row paints there", () => {
  // The pylon planner clears exactly this bound beyond the stations' boxes: cuts, notches and carried cut banks only lower the surface, and the final smoothing moves only the belts' pixels.
  const { tile } = pixelOf(0, 0);
  const notch = /** @type {import("../../../docs/js/drape.mjs").GradedPiece} */ ({
    kind: "notch",
    id: "n",
    rows: runRows(10, { half: 5, fills: false, level: (y) => terrainAt(10, y) - 4 }),
  });
  const raising = [run(0), run(25), platformAt("bottom_platform", 3)];
  const heights = gradedHeights(tile, sidehill, gradingOf([...raising, notch], sidehill));
  const natural = tileHeights(tile, sidehill);
  const planes = raising.flatMap((piece) => trianglesOf(piece, tile, { pairs: () => true, quads: [0, 1, 2] }));
  const belts = raising
    .filter((piece) => piece.kind === "slope")
    .flatMap((piece) => trianglesOf(piece, tile, { pairs: (k) => k > 0 && k < piece.rows.length - 2, quads: [1] }));
  const offBelt = Array.from({ length: TILE_PX * TILE_PX }, (_unused, pixel) => pixel).filter((pixel) =>
    belts.every((corners) => planeAt(corners, pixel % TILE_PX, Math.floor(pixel / TILE_PX)) === -Infinity),
  );
  const above = offBelt.filter((pixel) => {
    const [column, row] = [pixel % TILE_PX, Math.floor(pixel / TILE_PX)];
    const bound = Math.max(numberAt(natural, pixel), ...planes.map((corners) => planeAt(corners, column, row)));
    return numberAt(heights, pixel) > bound + 1e-9;
  });
  assert.ok(offBelt.length > 0);
  assert.deepEqual(above, []);
});

// A belt falls along its line by the sidehill's fall over half a pixel at most between a point and its pixel's centre, m.
const PIXEL_FALL_M = 0.35;

/**
 * A surface lift's track on the sidehill as the planner builds it: a belt level across at the terrain of its centre line.
 * @param {number} x - its centre line's east coordinate, m
 * @returns {import("../../../docs/js/drape.mjs").GradedPiece} the piece
 */
const track = (x) => ({
  kind: "track",
  id: `t${String(x)}`,
  rows: runRows(x, { half: HALF_M / 4, fills: true, level: (y) => terrainAt(x, y) }),
});

await test("a surface lift's track is graded first, on the terrain under its line, and a slope over it overrides it", () => {
  const alone = graded([track(0)]);
  for (const y of [-40, -20, 0]) {
    assert.ok(Math.abs(alone(0, y) - terrainAt(0, y)) < PIXEL_FALL_M, "the track lies on the terrain under its line");
  }
  // A slope whose belt lies above the track's fills it up to its own level wherever it reaches, in whatever order the planner sends them.
  const fill = { ...run(0), rows: runRows(0, { half: HALF_M, fills: true, level: (y) => terrainAt(0, y) + 3 }) };
  for (const pieces of [
    [track(0), fill],
    [fill, track(0)],
  ]) {
    const surface = graded(pieces);
    for (const x of [-1, 0, 1]) {
      assert.ok(Math.abs(surface(x, 0) - (terrainAt(0, 0) + 3)) < PIXEL_FALL_M, "the slope overrides the track");
    }
  }
});

// A surface lift's station plan is this wide either side of its line, so its track is; the probe row lies this far south of the origin, m, on tiles this deep, about 0.4 m per pixel.
const TRACK_HALF_M = 2.5;
const PROBE_Y_M = -20;
const FINE_ZOOM = 18;

/**
 * Whether a point lies inside a polygon, by the even-odd rule.
 * @param {number[][]} ring - the polygon's closed ring of lon and lat
 * @param {[number, number]} point - lon and lat
 * @returns {boolean} true inside
 */
const inRing = (ring, [lon, lat]) =>
  ring.slice(0, -1).filter((from, k) => {
    const to = itemAt(ring, k + 1);
    const [lon0, lat0, lon1, lat1] = [numberAt(from, 0), numberAt(from, 1), numberAt(to, 0), numberAt(to, 1)];
    return lat0 > lat !== lat1 > lat && lon < lon0 + ((lat - lat0) * (lon1 - lon0)) / (lat1 - lat0);
  }).length %
    2 ===
  1;

await test("a surface lift's track is graded level across its whole width, and painted groomed like a piste", () => {
  const piece = {
    kind: /** @type {const} */ ("track"),
    id: "t",
    rows: runRows(0, { half: TRACK_HALF_M, fills: true, level: (y) => terrainAt(0, y) }),
  };
  // On tiles fine enough to hold several pixels across the track it lies level across while the sidehill rises across it.
  const [lon, lat] = lonLat(0, PROBE_Y_M);
  const tile = {
    z: FINE_ZOOM,
    x: Math.floor(tileX(lon, FINE_ZOOM)),
    y: Math.floor(tileY(lat, FINE_ZOOM)),
  };
  const heights = gradedHeights(tile, sidehill, gradingOf([piece], sidehill));
  const drawn = (/** @type {number} */ x) => {
    const [pointLon, pointLat] = lonLat(x, PROBE_Y_M);
    const column = Math.floor((tileX(pointLon, tile.z) - tile.x) * TILE_PX);
    const row = Math.floor((tileY(pointLat, tile.z) - tile.y) * TILE_PX);
    return numberAt(heights, row * TILE_PX + column);
  };
  const flat = [-1.5, -0.5, 0.5, 1.5].map((x) => drawn(x));
  assert.ok(Math.max(...flat) - Math.min(...flat) < 0.05, "level across the track");
  assert.ok(Math.abs(drawn(4) - drawn(-4)) > EAST * 4, "the sidehill rises across it beyond its banks");
  // The track is drawn as a piste is: its belt's quads painted groomed, the powder beside it not.
  const [line] = trackLines([piece]);
  assert.ok(line !== undefined);
  assert.ok(line.width.every((width) => Math.abs(width - 2 * TRACK_HALF_M) < 0.01));
  const rings = pisteSurfaces([line], 0).features.map((quad) => itemAt(quad.geometry.coordinates, 0));
  const painted = (/** @type {number} */ x) => rings.some((ring) => inRing(ring, lonLat(x, PROBE_Y_M)));
  assert.ok(
    [-2, 0, 2].every((x) => painted(x)),
    "groomed across its width",
  );
  assert.ok(
    [-4, 4].every((x) => !painted(x)),
    "powder beside it",
  );
});

// The SHA-256 of a graded fixture tile at the ski scene's shallower zoom, its banks cutting on a rising face and filling on a falling one and its smoothing set in metres; any change to the grading shows here.
const FROZEN_Z15_SHA256 = "568126ecefd251947c88bc62b36b33414bce643def389e94dbc26208dd905c6b";

/**
 * A wavy sidehill, so the final smoothing has bumps to remove.
 * @param {number} x - east, m
 * @param {number} y - north, m
 * @returns {number} the elevation, m
 */
const waved = (x, y) => terrainAt(x, y) + 2 * Math.sin(x / 7) * Math.cos(y / 5);

await test("the ski scene's shallower zoom grades tracks, joined slopes, a notch and platforms byte for byte as frozen", () => {
  const pieces = [
    track(-40),
    { ...run(0), rows: runRows(0, { half: HALF_M, fills: true, level: (y) => waved(0, y) }) },
    { ...run(20), rows: runRows(20, { half: HALF_M, fills: true, level: (y) => waved(20, y) - 1 }) },
    {
      kind: /** @type {const} */ ("notch"),
      id: "n",
      rows: runRows(0, { half: 2, fills: false, level: () => terrainAt(0, 0) - 4 }),
    },
    platformAt("top_platform", 1),
    platformAt("bottom_platform", -1),
  ];
  const { tile } = pixelOf(0, 0);
  const heights = gradedHeights(tile, sidehill, gradingOf(pieces, sidehill));
  assert.equal(
    createHash("sha256")
      .update(new Uint8Array(heights.buffer, heights.byteOffset, heights.byteLength))
      .digest("hex"),
    FROZEN_Z15_SHA256,
  );
});

/**
 * A pixel's width at the origin's latitude on tiles of a zoom.
 * @param {number} z - the zoom
 * @returns {number} the width, m
 */
const pixelM = (z) => (40_075_016 * Math.cos((ORIGIN.lat * Math.PI) / 180)) / (TILE_PX * 2 ** z);

await test("the final smoothing spreads a height as far in metres at the deeper ski zoom as at the shallower, over a margin of the same metres", () => {
  const { shallow, deep } = SKI_TERRAIN_ZOOMS;
  // After n damped Jacobi passes a height has spread by h√n/2 over pixels h metres wide.
  const spread = (/** @type {number} */ z) => (pixelM(z) * Math.sqrt(smoothingAt(z).passes)) / 2;
  const margin = (/** @type {number} */ z) => pixelM(z) * smoothingAt(z).margin;
  assert.ok(
    Math.abs(spread(deep) - spread(shallow)) < 1e-9,
    `${String(spread(deep))} m and ${String(spread(shallow))} m`,
  );
  assert.ok(
    Math.abs(margin(deep) - margin(shallow)) < 1e-9,
    `${String(margin(deep))} m and ${String(margin(shallow))} m`,
  );
  assert.deepEqual(smoothingAt(shallow), { passes: 48, margin: 48 });
  // The margin holds many spreads, so a seam's two tiles agree.
  assert.ok(margin(deep) > 10 * spread(deep));
});

/**
 * A run on the sidehill cut below the terrain of its centre whose banks stand vertical at its belt's edges, as the planner builds them where the terrain beyond an edge is steeper than the norm slope: each toe at its edge, on the terrain there.
 * @param {number} x - its centre line's east coordinate, m
 * @param {number} drop - how far its belt lies below the terrain of its centre, m
 * @returns {import("../../../docs/js/drape.mjs").GradedPiece} the piece
 */
const walled = (x, drop) => ({
  kind: "slope",
  id: `w${String(x)}`,
  rows: runRows(x, { half: HALF_M, fills: true, level: (y) => terrainAt(x, y) - drop }).map((row) => {
    const [east, west] = [itemAt(row, 1), itemAt(row, 2)];
    return [[east[0], east[1], sidehill(east[0], east[1])], east, west, [west[0], west[1], sidehill(west[0], west[1])]];
  }),
});

await test("a vertical bank draws its face over one pixel of the shallower ski zoom beyond its belt's edge and the terrain beyond it, and off every belt a graded tile never leaves the terrain and the planes its drawn rows paint there", () => {
  // Owner rule: a bank whose terrain beyond its belt's edge is steeper than the norm slope stands vertical at the edge, a rock cut or a retaining wall; the ski scene draws it as steep as one pixel of its shallower zoom allows.
  const { tile } = pixelOf(0, 0);
  const notch = /** @type {import("../../../docs/js/drape.mjs").GradedPiece} */ ({
    kind: "notch",
    id: "n",
    rows: runRows(10, { half: 5, fills: false, level: (y) => terrainAt(10, y) - 4 }),
  });
  const pieces = [walled(-60, 5), run(0), run(25), platformAt("bottom_platform", 3), notch];
  const drawn = gradingOf(pieces, sidehill);
  const heights = gradedHeights(tile, sidehill, drawn);
  const natural = tileHeights(tile, sidehill);
  const surface = graded(pieces);
  const level = terrainAt(-60, 0) - 5;
  assert.ok(Math.abs(surface(-60, 0) - level) < 0.05, "the walled belt lies at its level");
  const face = surface(-60 + HALF_M + pixelM(ZOOM) / 2, 0);
  assert.ok(
    face > level + 0.05 && face < terrainAt(-60 + HALF_M, 0),
    "the cut's face climbs from the belt to the terrain",
  );
  for (const x of [-60 - HALF_M - pixelM(ZOOM) - 3, -60 + HALF_M + pixelM(ZOOM) + 3]) {
    const { pixel } = pixelOf(x, 0);
    assert.equal(
      numberAt(heights, pixel),
      numberAt(natural, pixel),
      `beyond the face at ${String(x)} m the terrain shows`,
    );
  }
  const planes = drawn.flatMap((piece) => trianglesOf(piece, tile, { pairs: () => true, quads: [0, 1, 2] }));
  const belts = pieces
    .filter((piece) => piece.kind === "slope")
    .flatMap((piece) => trianglesOf(piece, tile, { pairs: (k) => k > 0 && k < piece.rows.length - 2, quads: [1] }));
  const offBelt = Array.from({ length: TILE_PX * TILE_PX }, (_unused, pixel) => pixel).filter((pixel) =>
    belts.every((corners) => planeAt(corners, pixel % TILE_PX, Math.floor(pixel / TILE_PX)) === -Infinity),
  );
  const outside = offBelt.filter((pixel) => {
    const [column, row] = [pixel % TILE_PX, Math.floor(pixel / TILE_PX)];
    const painted = planes.map((corners) => planeAt(corners, column, row)).filter((height) => height > -Infinity);
    const ground = numberAt(natural, pixel);
    const height = numberAt(heights, pixel);
    return height < Math.min(ground, ...painted) - 1e-9 || height > Math.max(ground, ...painted) + 1e-9;
  });
  assert.ok(offBelt.length > 0);
  assert.deepEqual(outside, []);
});

// The diagonal run's line heads this far north of east, radians, across the pixels' rows and columns, on a hillside rising to its left across it this steeply, steeper than the norm slope, so the planner stands both its banks vertical.
const DIAGONAL_RAD = Math.PI / 6;
const SHEER = 0.9;
// The diagonal run's centre lies this far south of the origin, m, well inside the tiles of both ski zooms under it, and the stretch of it whose walls are judged reaches this far either side of its centre along its line, m, short of its ends.
const DIAGONAL_SOUTH_M = 200;
const JUDGED_M = 150;

/**
 * A point's place on the diagonal run's line and across it, from its centre.
 * @param {number} x - east, m
 * @param {number} y - north, m
 * @returns {{along: number, left: number}} how far along its line from its centre and how far to its left, m
 */
const diagonalOf = (x, y) => ({
  along: x * Math.cos(DIAGONAL_RAD) + (y + DIAGONAL_SOUTH_M) * Math.sin(DIAGONAL_RAD),
  left: -x * Math.sin(DIAGONAL_RAD) + (y + DIAGONAL_SOUTH_M) * Math.cos(DIAGONAL_RAD),
});

/**
 * The sheer hillside, rising to the left of the diagonal run's line.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {number} the elevation, m
 */
const sheer = (lon, lat) => BASE_M + SHEER * diagonalOf((lon - ORIGIN.lon) * KX, (lat - ORIGIN.lat) * M_PER_DEG).left;

/**
 * A point of the diagonal run's rows.
 * @param {number} along - how far along its line from its centre, m
 * @param {{left: number, height: (lon: number, lat: number) => number}} place - how far to its left, m, and its height there
 * @returns {[number, number, number]} lon, lat, z
 */
const diagonalPoint = (along, { left, height }) => {
  const [lon, lat] = lonLat(
    along * Math.cos(DIAGONAL_RAD) - left * Math.sin(DIAGONAL_RAD),
    along * Math.sin(DIAGONAL_RAD) + left * Math.cos(DIAGONAL_RAD) - DIAGONAL_SOUTH_M,
  );
  return [lon, lat, height(lon, lat)];
};

// The diagonal run's belt lies level at the hillside's height on its line.
const diagonalLevel = () => BASE_M;

/**
 * A run along the diagonal, level at the hillside's height on its line, both its banks vertical as the planner builds them where the terrain beyond its edges is steeper than the norm slope: a cut on the left and a fill on the right, each toe at its edge on the terrain there.
 * @returns {import("../../../docs/js/drape.mjs").GradedPiece} the piece
 */
const diagonalRun = () => {
  const vertexRows = [-240, -120, 0, 120, 240].map((along) => [
    diagonalPoint(along, { left: HALF_M, height: sheer }),
    diagonalPoint(along, { left: HALF_M, height: diagonalLevel }),
    diagonalPoint(along, { left: -HALF_M, height: diagonalLevel }),
    diagonalPoint(along, { left: -HALF_M, height: sheer }),
  ]);
  return {
    kind: "slope",
    id: "diagonal",
    rows: [itemAt(vertexRows, 0), ...vertexRows, itemAt(vertexRows, vertexRows.length - 1)],
  };
};

/**
 * Every row of a graded tile's pixels that crosses one wall of the diagonal run within its judged stretch, from inside its belt to beyond its face, each pixel with how far out of the belt's edge its centre lies and its height.
 * @param {{z: number, x: number, y: number}} tile - the tile
 * @param {Float64Array} heights - its graded heights
 * @param {{sense: number, faceM: number}} wall - +1 for the cut on the left, -1 for the fill on the right, and how far out of the edge the face reaches, m
 * @returns {{out: number, height: number}[][]} the rows, each in order outwards
 */
const wallProfiles = (tile, heights, { sense, faceM }) =>
  Array.from({ length: TILE_PX }, (_unused, row) => {
    const north = (tileLat(tile.y + (row + 1 / 2) / TILE_PX, tile.z) - ORIGIN.lat) * M_PER_DEG;
    return Array.from({ length: TILE_PX }, (_unusedColumn, column) => {
      const at = diagonalOf((tileLon(tile.x + (column + 1 / 2) / TILE_PX, tile.z) - ORIGIN.lon) * KX, north);
      return { along: at.along, out: sense * at.left - HALF_M, height: numberAt(heights, row * TILE_PX + column) };
    })
      .filter(({ along, out }) => Math.abs(along) < JUDGED_M && out > -2 * faceM && out < 3 * faceM)
      .toSorted((a, b) => a.out - b.out);
  }).filter(
    (profile) => profile.length > 0 && itemAt(profile, 0).out < 0 && itemAt(profile, profile.length - 1).out > faceM,
  );

await test("a vertical bank along a diagonal edge climbs across every row of pixels from the belt to the terrain over one pixel of the shallower ski zoom, never as a staircase of whole pixels", () => {
  // Regression (Sölden, beside its second tunnel portal): a vertical bank's face of no width fell between the pixel centres, so along a belt's diagonal edge every row of pixels jumped the whole wall from one pixel to the next, a staircase.
  // Criterion, at both ski zooms and for the cut and the fill: across the wall every row of pixels runs monotonically from the belt's level to the terrain, and no two neighbouring pixels of it differ by more than the face's slope, its height from the belt's level to the terrain one pixel of the shallower zoom beyond the edge over that pixel's width, times how far apart across the edge their centres lie; a staircase jumps the whole wall over that distance.
  const piece = diagonalRun();
  const faceM = pixelM(SKI_TERRAIN_ZOOMS.shallow);
  const slope = (SHEER * (HALF_M + faceM)) / faceM;
  const [lon, lat] = lonLat(0, -DIAGONAL_SOUTH_M);
  for (const z of [SKI_TERRAIN_ZOOMS.shallow, SKI_TERRAIN_ZOOMS.deep]) {
    const tile = { z, x: Math.floor(tileX(lon, z)), y: Math.floor(tileY(lat, z)) };
    const heights = gradedHeights(tile, sheer, gradingOf([piece], sheer));
    for (const sense of [1, -1]) {
      const profiles = wallProfiles(tile, heights, { sense, faceM });
      assert.ok(profiles.length > TILE_PX / 8, `${String(profiles.length)} rows cross the wall at zoom ${String(z)}`);
      const steps = profiles.flatMap((profile) =>
        profile.slice(1).map((next, k) => {
          const here = itemAt(profile, k);
          return { rise: sense * (next.height - here.height), apart: next.out - here.out };
        }),
      );
      const back = steps.filter(({ rise }) => rise < -1e-9);
      const steep = steps.filter(({ rise, apart }) => rise > slope * apart * 1.01 + 1e-6);
      assert.deepEqual(back, [], `the wall's profile turns back at zoom ${String(z)}`);
      assert.deepEqual(steep, [], `steps steeper than the face at zoom ${String(z)}`);
      const climbs = profiles.map(
        (profile) => sense * (itemAt(profile, profile.length - 1).height - itemAt(profile, 0).height),
      );
      assert.ok(Math.min(...climbs) > SHEER * HALF_M, "every row climbs the whole wall");
    }
  }
});

await test("the guard flattens a spike, a wall and a trench beyond the heights the terrain and the earthwork reaching them were built with, and leaves every other height as it is", () => {
  const { tile } = pixelOf(0, 0);
  const { margin } = smoothingAt(tile.z);
  const side = TILE_PX + 2 * margin;
  const terrain = Float64Array.from({ length: side * side }, (_unused, pixel) =>
    sidehill(
      tileLon(tile.x + ((pixel % side) - margin + 1 / 2) / TILE_PX, tile.z),
      tileLat(tile.y + (Math.floor(pixel / side) - margin + 1 / 2) / TILE_PX, tile.z),
    ),
  );
  /**
   * The pixel of the grid round the tile at a local point.
   * @param {number} x - east, m
   * @param {number} y - north, m
   */
  const gridPixel = (x, y) => {
    const { pixel } = pixelOf(x, y);
    return (Math.floor(pixel / TILE_PX) + margin) * side + (pixel % TILE_PX) + margin;
  };
  const pieces = gradingOf([run(0)], sidehill);
  const bank = HALF_M + (EAST * HALF_M) / (BANK - EAST) / 2;
  const places = [pixelOf(0, 0), pixelOf(bank, 0), pixelOf(-300, 0)].map(({ pixel }) => pixel);
  const [needle, trench, wall] = [gridPixel(0, 0), gridPixel(bank, 0), gridPixel(-300, 0)];
  const heights = Float64Array.from(terrain);
  heights[needle] = numberAt(terrain, needle) + 500;
  heights[trench] = numberAt(terrain, trench) - 30;
  heights[wall] = numberAt(terrain, wall) + 40;
  const flattened = guarded(heights, terrain, pieces, tile);
  const [onBelt, onBank, offEarthwork] = places.map((pixel) => numberAt(flattened, pixel));
  // Off every earthwork the terrain shows; on a cut bank the bank as built, its plane the lowest height there.
  assert.equal(offEarthwork, numberAt(terrain, wall));
  assert.equal(onBank, numberAt(gradedHeights(tile, sidehill, pieces), itemAt(places, 1)));
  assert.ok(onBank < numberAt(terrain, trench));
  // On the groomed belt the highest height within the final smoothing's reach: the terrain at the window's highest corner, above every plane of the run there.
  const [row, column] = [Math.floor(needle / side), needle % side];
  const reached = Array.from({ length: (2 * margin + 1) ** 2 }, (_unused, k) =>
    numberAt(
      terrain,
      (row - margin + Math.floor(k / (2 * margin + 1))) * side + column - margin + (k % (2 * margin + 1)),
    ),
  );
  assert.equal(onBelt, Math.max(...reached));
  const kept = Array.from({ length: TILE_PX * TILE_PX }, (_unused, pixel) => pixel).filter(
    (pixel) =>
      !places.includes(pixel) &&
      numberAt(flattened, pixel) !==
        numberAt(heights, (Math.floor(pixel / TILE_PX) + margin) * side + (pixel % TILE_PX) + margin),
  );
  assert.deepEqual(kept, []);
});
