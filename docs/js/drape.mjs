/*
Web-mercator tile geometry, the heights of the terrain mesh MapLibre draws and the drape of the topo tiles on it.
MapLibre lays every DEM sample at the height its terrarium pixel encodes, so a sample without data needs a height too: it takes the height of the nearest sample of its tile with data, so the mesh runs on level beyond the edge of the loaded terrain and around a hole in it instead of dropping to 0 m, and no wall stands there at any zoom, however few DEM texels the terrain spans.
The topo tile shows exactly where the loaded terrain holds data and is cleared everywhere else, so the mesh beyond the terrain, which carries no terrain of its own, is never drawn.
In the ski scene the mesh carries the planner's earthwork: every slope and station platform graded as built.
Pure functions without DOM access, so the terrain worker and node --test both import them.
*/
import { DEGREES_PER_HALF_TURN, RAD_PER_DEG } from "./state.mjs";
import { itemAt, numberAt, unreachable } from "./strict.mjs";

export const TILE_PX = 256;
// 256-px tiles at zoom 12 sample finer than the 2" DEM cells, so deeper DEM tiles add nothing.
export const TERRAIN_MAXZOOM = 12;
// Web-mercator tiles: each zoom level splits a tile in two per axis over the full round of longitudes.
const TILE_SPLIT = 2;
// Pixels are sampled at their centres.
const PIXEL_CENTRE = 0.5;
const TILE_SAMPLES = TILE_PX * TILE_PX;
// MapLibre's own height of the map beyond its DEM tiles, which a tile without any data keeps.
const MESH_FLOOR_M = 0;
// The two sweeps of the nearest-sample transform: each takes over the nearest data sample of the four neighbours it has already visited, the first from the top left, the second from the bottom right (Danielsson 1980).
const FORWARD = Object.freeze([
  [-1, -1],
  [-1, 0],
  [-1, 1],
  [0, -1],
]);
const BACKWARD = Object.freeze([
  [1, 1],
  [1, 0],
  [1, -1],
  [0, 1],
]);
const FORWARD_ORDER = Int32Array.from({ length: TILE_SAMPLES }, (_, pixel) => pixel);
const BACKWARD_ORDER = FORWARD_ORDER.toReversed();

/**
 * A web-mercator tile.
 * @typedef {{z: number, x: number, y: number}} Tile
 */
/**
 * The drape of one topo tile: whole, or the pixels to keep, one byte per pixel row by row, 1 to keep and 0 to clear.
 * @typedef {{kind: "whole"} | {kind: "none"} | {kind: "masked", keep: Uint8Array}} Drape
 */
/**
 * The drape of one topo tile as the terrain worker answers it: whole, none, or a mask of the pixels that show.
 * @typedef {{kind: "whole"} | {kind: "none"} | {kind: "masked", mask: ImageBitmap}} DrapeImage
 */
/**
 * The nearest data sample of each sample of a tile found so far: its index, -1 for none, and its squared distance in pixels.
 * @typedef {{source: Int32Array, distance: Float64Array}} NearestField
 */

/**
 * The longitude of a tile column edge.
 * @param {number} x - fractional tile column
 * @param {number} z - zoom
 */
export const tileLon = (x, z) => (x / TILE_SPLIT ** z) * 2 * DEGREES_PER_HALF_TURN - DEGREES_PER_HALF_TURN;

/**
 * The latitude of a tile row edge.
 * @param {number} y - fractional tile row
 * @param {number} z - zoom
 */
export const tileLat = (y, z) => Math.atan(Math.sinh(Math.PI * (1 - (TILE_SPLIT * y) / TILE_SPLIT ** z))) / RAD_PER_DEG;

/**
 * The fractional tile column of a longitude, the inverse of tileLon.
 * @param {number} lon - longitude
 * @param {number} z - zoom
 */
export const tileX = (lon, z) => ((lon + DEGREES_PER_HALF_TURN) / (2 * DEGREES_PER_HALF_TURN)) * TILE_SPLIT ** z;

/**
 * The fractional tile row of a latitude, the inverse of tileLat.
 * @param {number} lat - latitude
 * @param {number} z - zoom
 */
export const tileY = (lat, z) =>
  ((1 - Math.asinh(Math.tan(lat * RAD_PER_DEG)) / Math.PI) / TILE_SPLIT) * TILE_SPLIT ** z;

/**
 * The elevation at the centre of every pixel of a tile and a margin round it, row by row.
 * @param {Tile} tile - the tile
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data
 * @param {number} margin - the margin's width, px
 * @returns {Float64Array} one elevation per pixel, NaN without data
 */
const sampledHeights = ({ z, x, y }, heightAt, margin) => {
  const side = TILE_PX + 2 * margin;
  const heights = new Float64Array(side * side);
  for (let row = 0; row < side; row += 1) {
    const lat = tileLat(y + (row - margin + PIXEL_CENTRE) / TILE_PX, z);
    for (let column = 0; column < side; column += 1) {
      heights[row * side + column] = heightAt(tileLon(x + (column - margin + PIXEL_CENTRE) / TILE_PX, z), lat);
    }
  }
  return heights;
};

/**
 * The elevation at the centre of every pixel of a tile, row by row.
 * @param {Tile} tile - the tile
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data
 * @returns {Float64Array} one elevation per pixel, NaN without data
 */
export const tileHeights = (tile, heightAt) => sampledHeights(tile, heightAt, 0);

/**
 * The squared distance in pixels between two samples of a tile.
 * @param {number} a - one sample's index
 * @param {number} b - the other's
 */
const squaredDistance = (a, b) =>
  (Math.floor(a / TILE_PX) - Math.floor(b / TILE_PX)) ** 2 + ((a % TILE_PX) - (b % TILE_PX)) ** 2;

/**
 * Take over a neighbour's nearest data sample where it lies nearer than the sample's own.
 * @param {NearestField} field - the nearest data samples found so far
 * @param {number} pixel - the sample
 * @param {number} neighbour - the neighbour's index, inside the tile
 */
const takeOver = (field, pixel, neighbour) => {
  const source = numberAt(field.source, neighbour);
  const isOffered = source >= 0 && squaredDistance(pixel, source) < numberAt(field.distance, pixel);
  if (isOffered) {
    field.source[pixel] = source;
    field.distance[pixel] = squaredDistance(pixel, source);
  } else if (!isOffered) {
    // The sample keeps the nearer data sample it holds.
  } else {
    throw new Error("unreachable: a neighbour offers a nearer data sample or not");
  }
};

/**
 * One sweep of the nearest-sample transform over a tile.
 * @param {NearestField} field - the nearest data samples found so far
 * @param {Int32Array} order - the samples in sweep order
 * @param {readonly (readonly number[])[]} neighbours - the row and column steps to the neighbours visited before
 */
const sweep = (field, order, neighbours) => {
  for (const pixel of order) {
    const row = Math.floor(pixel / TILE_PX);
    const column = pixel % TILE_PX;
    for (const [rowStep, columnStep] of neighbours) {
      const at = { row: row + Number(rowStep), column: column + Number(columnStep) };
      const isInside = at.row >= 0 && at.row < TILE_PX && at.column >= 0 && at.column < TILE_PX;
      if (isInside) {
        takeOver(field, pixel, at.row * TILE_PX + at.column);
      } else if (!isInside) {
        // Beyond the tile's edge no sample offers anything.
      } else {
        throw new Error("unreachable: a neighbour lies inside the tile or not");
      }
    }
  }
};

/**
 * The height MapLibre lays each sample of a DEM tile at: its elevation, and without data the elevation of the nearest sample of the tile with data, so the mesh runs on level beyond the loaded terrain; MapLibre's own 0 m in a tile without data, as beyond its DEM tiles.
 * @param {Float64Array} heights - one elevation per pixel, NaN without data
 * @returns {Float64Array} one finite height per pixel
 */
export const meshHeights = (heights) => {
  const field = { source: new Int32Array(TILE_SAMPLES).fill(-1), distance: new Float64Array(TILE_SAMPLES) };
  field.distance.fill(Infinity);
  for (const [pixel, height] of heights.entries()) {
    const hasData = !Number.isNaN(height);
    if (hasData) {
      field.source[pixel] = pixel;
      field.distance[pixel] = 0;
    } else if (!hasData) {
      // The sweeps find the nearest data sample.
    } else {
      throw new Error("unreachable: a sample has data or not");
    }
  }
  sweep(field, FORWARD_ORDER, FORWARD);
  sweep(field, BACKWARD_ORDER, BACKWARD);
  return Float64Array.from(field.source, (source) => {
    const isFound = source >= 0;
    const isNone = !isFound;
    if (isFound) {
      return numberAt(heights, source);
    } else if (isNone) {
      return MESH_FLOOR_M;
    } else {
      throw new Error("unreachable: a tile holds a data sample or not");
    }
  });
};

/**
 * The drape of a topo tile on the mesh of the loaded terrain: it shows exactly where the tile lies on data, whole where every pixel does, none where no pixel does, otherwise the pixels to keep. The mesh under it holds no wall, so a small terrain seen from far out shows as it is.
 * @param {Tile} tile - the topo tile
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data (everywhere while there is no window)
 * @returns {Drape} the drape
 */
export const drapeOf = (tile, heightAt) => {
  const keep = Uint8Array.from(tileHeights(tile, heightAt), (height) => Number(!Number.isNaN(height)));
  if (keep.every((flag) => flag === 1)) {
    return { kind: "whole" };
  } else if (keep.every((flag) => flag === 0)) {
    return { kind: "none" };
  } else if (keep.includes(1)) {
    return { kind: "masked", keep };
  } else {
    throw new Error("unreachable: a drape keeps every pixel, none or some");
  }
};

// --- the graded terrain of the ski scene ----------------------------------------------------------------------------

// CHOICE rendering: the ski scene draws its terrain from tiles this deep, about 3 m per pixel in the Alps, so the narrowest piste spans six pixels and its banks show, and one level deeper, about 1.5 m per pixel, where the device's memory budget holds that scene; the planner's own terrain needs no deeper tile than TERRAIN_MAXZOOM.
export const SKI_TERRAIN_ZOOMS = Object.freeze({ shallow: 15, deep: 16 });
// CHOICE drawing: the final smoothing pass over the groomed area as a whole, damped Jacobi relaxation of its Laplacian, set in passes over the shallower ski zoom's pixels and the same in metres at every zoom: after n passes a height has spread by h√n/2 over pixels h metres wide, so each level deeper takes four times the passes. Each pass carries a pixel's height one pixel on, so the grid holds that many pixels round the tile at the shallower ski zoom and the same metres at every zoom, fourteen times the smoothing's spread, where a seam's two tiles agree to far below a float's precision; half the step to the neighbours' mean damps the finest ripples too.
const SMOOTH = Object.freeze({ passes: 48, damping: 0.5 });
// CHOICE drawing: a vertical bank, a rock cut or a retaining wall, is drawn as a face out from its belt's edge over one pixel of the shallower ski zoom, the same metres at every zoom, and so is the rim of a lake's basin out from its floor (basinRimAt). A face of no width falls between the pixel centres, so along an edge that runs across the pixels it stood as a staircase of whole pixels; over a pixel each row's pixels climb it where it really lies.
const FACE = Object.freeze({ zoom: SKI_TERRAIN_ZOOMS.shallow, pixels: 1 });
// The four neighbours of a pixel in the graded grid, west, east, north and south, as column and row steps, and the mark of a neighbour that takes no part.
/** @type {ReadonlyArray<readonly [number, number]>} */
const NEIGHBOURS = Object.freeze([
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
]);
const NO_NEIGHBOUR = -1;
// A pixel's part in the smoothing: left out, a fixed neighbour (a station platform), smoothed at a slope's belt, or smoothed where another slope's bank cuts through a belt and so runs on from that bank.
const SMOOTH_ROLE = Object.freeze({ out: 0, fixed: 1, belt: 2, cut: 3 });
// The quads between two rows: the left bank, the belt and the right bank.
const BELT_QUAD = 1;
const QUADS = Object.freeze([0, BELT_QUAD, 2]);
// A side bank quad's edge and toe point in a row.
const SIDE_BANKS = Object.freeze([
  { edge: 1, toe: 0 },
  { edge: 2, toe: 3 },
]);

/**
 * A point of a graded row: lon, lat, z.
 * @typedef {readonly [number, number, number]} GradePoint
 */
/**
 * The grid a tile is graded on: the tile's pixels and a margin round them, its side and samples, and the final smoothing's passes at the tile's zoom.
 * @typedef {{tile: Tile, margin: number, side: number, samples: number, passes: number}} GradeGrid
 */
/**
 * A piece of the planner's earthwork as ski_signs sends it: a surface lift's track, a slope, the level platform before a tunnel portal, a bottom or top station's platform or the notch under a rope leaving a station, and its graded rows, the first and last its end banks.
 * @typedef {{kind: "track" | "slope" | "portal_platform" | "bottom_platform" | "top_platform" | "notch", id: string, rows: (readonly GradePoint[])[]}} GradedPiece
 */
/**
 * A piece ready for painting: its kind, its layer (the surface lifts' tracks first, then the slopes and notches over them, then the bottom and the top platforms over those), whether its belt fills up to itself where the terrain lies below (a notch only digs), its rows as drawn and the box of all its points.
 * @typedef {{kind: GradedPiece["kind"], layer: "track" | "earth" | "bottom" | "top", fills: boolean, rows: (readonly GradePoint[])[], box: {west: number, south: number, east: number, north: number}}} Grading
 */
/**
 * Per pixel of a tile's grid of this side: the surface a layer of earthwork lies on, and the highest fill and the lowest cut over it.
 * @typedef {{side: number, terrain: Float64Array, fill: Float64Array, cut: Float64Array}} GradeField
 */
/**
 * A point of a graded row in a tile's pixels, with its height and its rise above its row's belt level: positive on a cut bank's face, negative on a fill bank's, 0 on the belt.
 * @typedef {readonly [number, number, number, number]} PixelPoint
 */
/**
 * A quad between two neighbouring graded rows in a tile's pixels, its corners in order round it.
 * @typedef {readonly [PixelPoint, PixelPoint, PixelPoint, PixelPoint]} Quad
 */
/**
 * The places along a line of a grid from the first and below the second.
 * @typedef {readonly [number, number]} Span
 */

/**
 * A piece's layer and whether its belt fills: a track's, a slope's and a platform's do, the notch under a rope only digs; the slopes and notches lie over the tracks, the platforms over them, a tunnel portal's with the bottom stations'.
 * @param {GradedPiece["kind"]} kind - the piece's kind
 * @returns {{layer: Grading["layer"], fills: boolean}} its layer and fill
 */
const layerOf = (kind) => {
  switch (kind) {
    case "track": {
      return { layer: "track", fills: true };
    }
    case "slope": {
      return { layer: "earth", fills: true };
    }
    case "notch": {
      return { layer: "earth", fills: false };
    }
    case "portal_platform":
    case "bottom_platform": {
      return { layer: "bottom", fills: true };
    }
    case "top_platform": {
      return { layer: "top", fills: true };
    }
    default: {
      throw unreachable(kind);
    }
  }
};

/**
 * A point in the tiles of the zoom a vertical bank's face is measured in, as a fractional column and row.
 * @param {readonly [number, number, ...number[]]} point - lon and lat, and any height
 * @returns {[number, number]} the column and the row
 */
export const faceTiles = ([lon, lat]) => [tileX(lon, FACE.zoom), tileY(lat, FACE.zoom)];

/**
 * A point of the face's tiles in lon and lat, the inverse of faceTiles.
 * @param {number} column - its fractional column
 * @param {number} row - its fractional row
 * @returns {[number, number]} lon and lat
 */
export const faceLonLat = (column, row) => [tileLon(column, FACE.zoom), tileLat(row, FACE.zoom)];

/**
 * The rim of a lake's basin as a tile draws it, in the face's tiles: how far round its water the basin lies at its floor, and the width of the face its rim rises over beyond.
 * @typedef {{flat: number, face: number}} BasinRim
 */

/**
 * The rim of a lake's basin in a tile of a zoom, in the face's tiles. The basin lies at its floor within a pixel's diagonal of its water, so all four samples the ground over any point of the water is interpolated from lie there and the water shows whole, a pixel of the tile but never finer than one of the face's zoom, so both ski zooms sink the same metres; beyond, its rim rises to the terrain as a vertical bank's face does, over the face's pixels, so on every tile at least as deep as the face's zoom it follows the water's rounded outline instead of standing as a staircase of whole pixels.
 * @param {number} z - the tile's zoom
 * @returns {BasinRim} the rim
 */
export const basinRimAt = (z) => ({
  flat: (Math.SQRT2 * TILE_SPLIT ** Math.max(FACE.zoom - z, 0)) / TILE_PX,
  face: FACE.pixels / TILE_PX,
});

/**
 * A bank's toe as the ski scene draws it. A vertical bank, its toe at its edge in plan and off the belt's level, has its foot carried out along its way over the face's pixels, at the terrain there but never nearer the belt's level than its own toe, so its face runs from the belt's edge to the terrain without a step whatever the terrain does beyond the edge; every other toe stays as built, and so does a vertical one whose foot would lie beyond the loaded terrain.
 * @param {{toe: GradePoint, edge: GradePoint, way: readonly [number, number]}} bank - its toe, its edge on the belt at the belt's level, and its unit way out in the face's tiles
 * @param {(lon: number, lat: number) => number} heightAt - the terrain, NaN without data
 * @returns {GradePoint} the toe drawn
 */
const drawnToe = ({ toe, edge, way }, heightAt) => {
  const isVertical = toe[0] === edge[0] && toe[1] === edge[1] && toe[2] !== edge[2];
  if (isVertical) {
    const [column, row] = faceTiles(edge);
    const [lon, lat] = faceLonLat(column + (FACE.pixels * way[0]) / TILE_PX, row + (FACE.pixels * way[1]) / TILE_PX);
    const ground = heightAt(lon, lat);
    // +1 for a cut, which rises from the belt, -1 for a fill, which falls.
    const sense = Math.sign(toe[2] - edge[2]);
    const isKnown = !Number.isNaN(ground);
    if (isKnown) {
      return [lon, lat, edge[2] + sense * Math.max(sense * (ground - edge[2]), sense * (toe[2] - edge[2]))];
    } else if (!isKnown) {
      return toe;
    } else {
      throw unreachable(isKnown);
    }
  } else if (!isVertical) {
    return toe;
  } else {
    throw unreachable(isVertical);
  }
};

/**
 * A piece's rows as the ski scene draws them: every vertical bank's toe carried out over the face's pixels (drawnToe), a side bank's across the belt from its edge, an end bank's along the line from its end's edges.
 * @param {readonly (readonly GradePoint[])[]} rows - the piece's rows, its end rows first and last
 * @param {(lon: number, lat: number) => number} heightAt - the terrain, NaN without data
 * @returns {GradePoint[][]} the rows drawn
 */
const drawnRows = (rows, heightAt) =>
  rows.map((row, k) => {
    const vertex = itemAt(rows, Math.min(Math.max(k, 1), rows.length - 2));
    const [leftBank, rightBank] = [itemAt(SIDE_BANKS, 0), itemAt(SIDE_BANKS, 1)];
    const [left, right] = [itemAt(vertex, leftBank.edge), itemAt(vertex, rightBank.edge)];
    const [l, r] = [faceTiles(left), faceTiles(right)];
    const span = Math.hypot(l[0] - r[0], l[1] - r[1]);
    /** @type {[number, number]} */
    const across = [(l[0] - r[0]) / span, (l[1] - r[1]) / span];
    // Along the line in tiles whose rows run south, out of its end at the last row and back out of its start at the first; a vertex row's edges are no toes.
    const forward = 2 * Number(k > 0) - 1;
    /** @type {[number, number]} */
    const along = [-forward * across[1], forward * across[0]];
    return [
      drawnToe({ toe: itemAt(row, leftBank.toe), edge: left, way: across }, heightAt),
      drawnToe({ toe: itemAt(row, leftBank.edge), edge: left, way: along }, heightAt),
      drawnToe({ toe: itemAt(row, rightBank.edge), edge: right, way: along }, heightAt),
      drawnToe({ toe: itemAt(row, rightBank.toe), edge: right, way: [-across[0], -across[1]] }, heightAt),
    ];
  });

/**
 * The pieces of the planner's earthwork ready for painting, every vertical bank drawn as its face (drawnRows), so the tiles, the guard over them and the clearings of the landscape all see one face.
 * @param {readonly GradedPiece[]} pieces - the pieces
 * @param {(lon: number, lat: number) => number} heightAt - the terrain, NaN without data
 * @returns {Grading[]} each with its fill and box
 */
export const gradingOf = (pieces, heightAt) =>
  pieces.map(({ kind, rows }) => {
    const drawn = drawnRows(rows, heightAt);
    const points = drawn.flat();
    const lons = points.map((point) => point[0]);
    const lats = points.map((point) => point[1]);
    return {
      kind,
      ...layerOf(kind),
      rows: drawn,
      box: { west: Math.min(...lons), south: Math.min(...lats), east: Math.max(...lons), north: Math.max(...lats) },
    };
  });

/**
 * The final smoothing's passes and margin at a zoom, the same in metres at every zoom: four times the passes and twice the margin per level deeper than the shallower ski zoom.
 * @param {number} z - the zoom
 * @returns {{passes: number, margin: number}} the passes, and the margin round a tile, px
 */
export const smoothingAt = (z) => {
  const scale = TILE_SPLIT ** (z - SKI_TERRAIN_ZOOMS.shallow);
  return { passes: Math.round(SMOOTH.passes * scale ** 2), margin: Math.ceil(SMOOTH.passes * scale) };
};

/**
 * The grid a tile is graded on.
 * @param {Tile} tile - the tile
 * @returns {GradeGrid} the grid
 */
const gridOf = (tile) => {
  const { passes, margin } = smoothingAt(tile.z);
  const side = TILE_PX + 2 * margin;
  return { tile, margin, side, samples: side * side, passes };
};

/**
 * A point in a tile's grid, a pixel's centre at its whole column and row.
 * @param {GradeGrid} grid - the grid
 * @param {GradePoint} point - lon, lat, z
 * @param {number} level - the belt level of the point's row, m
 * @returns {PixelPoint} column, row, z and the rise above the level
 */
const pixelOf = ({ tile: { z, x, y }, margin }, [lon, lat, height], level) => [
  (tileX(lon, z) - x) * TILE_PX - PIXEL_CENTRE + margin,
  (tileY(lat, z) - y) * TILE_PX - PIXEL_CENTRE + margin,
  height,
  height - level,
];

/**
 * The belt level of a piece's row: its edges' height on a vertex row, and the neighbouring vertex row's on an end row, whose points are the toes of its end banks.
 * @param {readonly (readonly GradePoint[])[]} rows - the piece's rows
 * @param {number} k - the row's index
 * @returns {number} the level, m
 */
const rowLevel = (rows, k) => itemAt(itemAt(rows, Math.min(Math.max(k, 1), rows.length - 2)), 1)[2];

/**
 * Visit every pixel centre of a grid inside a triangle with the triangle's height and rise there, interpolated linearly between its corners.
 * @param {number} side - the grid's side, px
 * @param {readonly [PixelPoint, PixelPoint, PixelPoint]} corners - the three corners
 * @param {(pixel: number, height: number, rise: number) => void} visit - called per pixel inside
 */
const eachInside = (side, [a, b, c], visit) => {
  // A degenerate triangle of no area holds no pixel: every weight over its zero area is infinite or NaN.
  const area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  const columns = [
    Math.max(0, Math.ceil(Math.min(a[0], b[0], c[0]))),
    Math.min(side - 1, Math.floor(Math.max(a[0], b[0], c[0]))),
  ];
  const rows = [
    Math.max(0, Math.ceil(Math.min(a[1], b[1], c[1]))),
    Math.min(side - 1, Math.floor(Math.max(a[1], b[1], c[1]))),
  ];
  for (let row = numberAt(rows, 0); row <= numberAt(rows, 1); row += 1) {
    for (let column = numberAt(columns, 0); column <= numberAt(columns, 1); column += 1) {
      const wb = ((column - a[0]) * (c[1] - a[1]) - (row - a[1]) * (c[0] - a[0])) / area;
      const wc = ((b[0] - a[0]) * (row - a[1]) - (b[1] - a[1]) * (column - a[0])) / area;
      const isInside = wb >= 0 && wc >= 0 && wb + wc <= 1;
      if (isInside) {
        visit(
          row * side + column,
          (1 - wb - wc) * a[2] + wb * b[2] + wc * c[2],
          (1 - wb - wc) * a[3] + wb * b[3] + wc * c[3],
        );
      } else if (!isInside) {
        // A pixel beside the triangle keeps what it holds.
      } else {
        throw new Error("unreachable: a pixel lies inside a triangle or not");
      }
    }
  }
};

/**
 * Visit every pixel of a grid inside a quad, as its two triangles.
 * @param {number} side - the grid's side, px
 * @param {Quad} quad - the quad
 * @param {(pixel: number, height: number, rise: number) => void} visit - called per pixel inside
 */
const eachInQuad = (side, [p, q, r, s], visit) => {
  eachInside(side, [p, q, r], visit);
  eachInside(side, [p, r, s], visit);
};

/**
 * Lower the lowest cut at a pixel to a height.
 * @param {GradeField} field - the tile's field
 * @param {number} pixel - the pixel
 * @param {number} height - the cut's height there
 */
const cutTo = (field, pixel, height) => {
  field.cut[pixel] = Math.min(numberAt(field.cut, pixel), height);
};

/**
 * Raise the highest fill at a pixel to a height.
 * @param {GradeField} field - the tile's field
 * @param {number} pixel - the pixel
 * @param {number} height - the fill's height there
 */
const fillTo = (field, pixel, height) => {
  field.fill[pixel] = Math.max(numberAt(field.fill, pixel), height);
};

/**
 * Paint one point of a belt: it bounds the surface from above, and from below where the belt fills.
 * @param {GradeField} field - the tile's field
 * @param {boolean} fills - whether the belt fills
 * @returns {(pixel: number, height: number) => void} the painter
 */
const beltPainter = (field, fills) => (pixel, height) => {
  cutTo(field, pixel, height);
  if (fills) {
    fillTo(field, pixel, height);
  } else if (!fills) {
    // A notch only digs.
  } else {
    throw unreachable(fills);
  }
};

/**
 * Paint one point of a bank by its own sense, as the planner built it: where its face rises from its belt it is a cut and caps the surface, where it falls a fill and raises it, wherever its plane lies against the surface under it. Between two rows the planner's bank is a plane through its toes on the terrain, which the terrain between them bulges above or dips below; judged against that surface, a cut's face above it filled and stopped capping the fill of other earthwork, and a fill's face below it dug, so isolated spikes, walls and trenches stood along its toe, the more of them the finer the tile. So a station platform's cut bank only digs and never fills the notch its rope leaves through, a notch's bank never fills, and nothing a layer before graded changes how a bank cuts or fills.
 * @param {GradeField} field - the tile's field
 * @param {boolean} fills - whether the belt fills
 * @returns {(pixel: number, height: number, rise: number) => void} the painter
 */
const bankPainter = (field, fills) => (pixel, height, rise) => {
  const isCut = rise > 0;
  const isFill = rise < 0;
  if (isCut) {
    cutTo(field, pixel, height);
  } else if (isFill && fills) {
    fillTo(field, pixel, height);
  } else if (isFill && !fills) {
    // A notch only digs.
  } else if (rise === 0) {
    // A point on the belt's edge is the belt's.
  } else {
    throw new Error("unreachable: a bank's face rises from its belt, falls from it or lies at its level");
  }
};

/**
 * Visit every quad between two neighbouring rows of a piece in the tile's pixels, its corners in order round it, and whether it is a belt between two vertex rows or a bank or end bank.
 * @param {readonly (readonly GradePoint[])[]} rows - the piece's rows
 * @param {(point: GradePoint, level: number) => PixelPoint} toPixel - a point in the tile's pixels with its rise above a belt level
 * @param {(quad: Quad, isBelt: boolean) => void} visit - called per quad
 */
const eachQuad = (rows, toPixel, visit) => {
  const pixels = rows.map((row, k) => row.map((point) => toPixel(point, rowLevel(rows, k))));
  for (const [pair, row] of pixels.slice(0, -1).entries()) {
    const next = itemAt(pixels, pair + 1);
    const isEnd = pair === 0 || pair === pixels.length - 2;
    for (const k of QUADS) {
      visit([itemAt(row, k), itemAt(row, k + 1), itemAt(next, k + 1), itemAt(next, k)], k === BELT_QUAD && !isEnd);
    }
  }
};

/**
 * Paint every quad of a piece into the tile's field: the belt between two vertex rows with its own painter, and its banks and end banks.
 * @param {GradeField} field - the tile's field
 * @param {Grading} piece - the piece
 * @param {{toPixel: (point: GradePoint, level: number) => PixelPoint, belt: (pixel: number, height: number) => void}} paint - a point in the tile's pixels with its rise above a belt level, and the belt's painter
 */
const paintPiece = (field, { fills, rows }, { toPixel, belt }) => {
  eachQuad(rows, toPixel, (quad, isBelt) => {
    if (isBelt) {
      eachInQuad(field.side, quad, belt);
    } else if (!isBelt) {
      eachInQuad(field.side, quad, bankPainter(field, fills));
    } else {
      throw unreachable(isBelt);
    }
  });
};

/**
 * A cut bank's face carried on beyond its toe up to a height: its toe and the point where its face reaches the height, or none for no cut or one already as high.
 * @param {PixelPoint} edge - the bank's edge point
 * @param {PixelPoint} toe - its toe
 * @param {number} top - the height
 * @returns {PixelPoint | null} the far point
 */
const farOn = (edge, toe, top) => {
  const run = Math.hypot(toe[0] - edge[0], toe[1] - edge[1]);
  const isCarried = run > 0 && toe[2] > edge[2] && top > toe[2];
  if (isCarried) {
    const out = (top - toe[2]) / ((toe[2] - edge[2]) / run);
    return [toe[0] + ((toe[0] - edge[0]) / run) * out, toe[1] + ((toe[1] - edge[1]) / run) * out, top, top - edge[2]];
  } else if (!isCarried) {
    return null;
  } else {
    throw unreachable(isCarried);
  }
};

/**
 * Carry every cut bank of a piece on beyond its toe where other earthwork fills, so that cut caps that fill there and the surface runs on without a step; it never cuts the natural terrain beyond its toe.
 * @param {GradeField} field - the tile's field
 * @param {Grading} piece - the piece
 * @param {{toPixel: (point: GradePoint, level: number) => PixelPoint, top: number}} reach - a point in the tile's pixels with its rise above a belt level, and the highest fill of the tile
 */
const carryCuts = (field, { rows }, { toPixel, top }) => {
  const pixels = rows.slice(1, -1).map((row, k) => row.map((point) => toPixel(point, rowLevel(rows, k + 1))));
  for (const [pair, row] of pixels.slice(0, -1).entries()) {
    const next = itemAt(pixels, pair + 1);
    for (const { edge, toe } of SIDE_BANKS) {
      const far = [farOn(itemAt(row, edge), itemAt(row, toe), top), farOn(itemAt(next, edge), itemAt(next, toe), top)];
      const [a, b] = far;
      if (a === null || a === undefined || b === null || b === undefined) {
        // A bank that is no cut on both rows, or already above every fill, caps nothing beyond its toe.
      } else if (typeof a === "object" && typeof b === "object") {
        eachInQuad(field.side, [itemAt(row, toe), a, b, itemAt(next, toe)], (pixel, height) => {
          const terrain = numberAt(field.terrain, pixel);
          const isFilled = numberAt(field.fill, pixel) > terrain;
          if (isFilled) {
            cutTo(field, pixel, Math.max(height, terrain));
          } else if (!isFilled) {
            // Where nothing fills, the cut beyond its toe would lie above the terrain and changes nothing.
          } else {
            throw unreachable(isFilled);
          }
        });
      } else {
        throw new Error("unreachable: a bank carries on beyond its toe on both rows or not");
      }
    }
  }
};

/**
 * The highest fill above the terrain anywhere in a tile, -Infinity where nothing fills.
 * @param {GradeField} field - the tile's field
 * @returns {number} the height, m
 */
const highestFill = (field) => {
  let top = -Infinity;
  for (const [pixel, fill] of field.fill.entries()) {
    const isFill = fill > numberAt(field.terrain, pixel);
    if (isFill) {
      top = Math.max(top, fill);
    } else if (!isFill) {
      // The terrain, or a cut, lies here.
    } else {
      throw unreachable(isFill);
    }
  }
  return top;
};

/**
 * Whether a piece's box, with its banks, reaches into a tile.
 * @param {Grading} piece - the piece
 * @param {{west: number, south: number, east: number, north: number}} bounds - the tile's bounds
 */
const reaches = ({ box }, bounds) =>
  box.west <= bounds.east && box.east >= bounds.west && box.south <= bounds.north && box.north >= bounds.south;

/**
 * The surface of one layer of earthwork over a terrain: min(lowest cut, max(terrain, highest fill)), each belt painted by its own painter, and every cut bank carried on beyond its toe over the layer's fill.
 * @param {Float64Array} terrain - the surface under the layer per pixel, NaN without data
 * @param {readonly Grading[]} pieces - the layer's pieces
 * @param {{toPixel: (point: GradePoint, level: number) => PixelPoint, side: number, belt: (field: GradeField, piece: Grading) => (pixel: number, height: number) => void}} paint - a point in the tile's grid with its rise above a belt level, the grid's side, and each piece's belt painter
 * @returns {Float64Array} the surface per pixel
 */
const layerSurface = (terrain, pieces, { toPixel, side, belt }) => {
  const field = {
    side,
    terrain,
    fill: new Float64Array(side * side).fill(-Infinity),
    cut: new Float64Array(side * side).fill(Infinity),
  };
  for (const piece of pieces) {
    paintPiece(field, piece, { toPixel, belt: belt(field, piece) });
  }
  const top = highestFill(field);
  for (const piece of pieces) {
    carryCuts(field, piece, { toPixel, top });
  }
  return Float64Array.from(terrain, (height, pixel) =>
    Math.min(numberAt(field.cut, pixel), Math.max(height, numberAt(field.fill, pixel))),
  );
};

/**
 * An earthwork piece's belt painter; a slope's also records the lowest and the highest belt per pixel, a notch's only digs and grooms nothing.
 * @param {GradeField} field - the cut and fill per pixel
 * @param {Grading} piece - the slope or notch
 * @param {{low: Float64Array, high: Float64Array}} belts - the lowest and the highest slope belt per pixel
 * @returns {(pixel: number, height: number) => void} the painter
 */
const earthPainter = (field, piece, belts) => {
  const paint = beltPainter(field, piece.fills);
  if (piece.fills) {
    return (pixel, height) => {
      belts.low[pixel] = Math.min(numberAt(belts.low, pixel), height);
      belts.high[pixel] = Math.max(numberAt(belts.high, pixel), height);
      paint(pixel, height);
    };
  } else if (!piece.fills) {
    return paint;
  } else {
    throw unreachable(piece.fills);
  }
};

/**
 * The platforms' belt painter: two top platforms at the highest of their levels, two bottom ones at the lowest.
 * @param {{top: Float64Array, bottom: Float64Array}} platforms - the levels per pixel, not finite off a platform
 * @param {Grading["layer"]} layer - the platform's layer
 * @returns {(pixel: number, height: number) => void} the painter
 */
const platformPainter = (platforms, layer) => (pixel, height) => {
  switch (layer) {
    case "top": {
      platforms.top[pixel] = Math.max(numberAt(platforms.top, pixel), height);
      break;
    }
    case "bottom": {
      platforms.bottom[pixel] = Math.min(numberAt(platforms.bottom, pixel), height);
      break;
    }
    case "earth":
    case "track": {
      throw new Error("unreachable: the platform pass holds no track, slope or notch");
    }
    default: {
      throw unreachable(layer);
    }
  }
};

/**
 * Each pixel's part in the final smoothing: a platform stays fixed and holds its neighbours, every pixel of a slope's belt off every platform is groomed and smoothed, at a belt or where another slope's bank cuts through it, and everything else is left out.
 * @param {Float64Array} carved - the surface the slopes carved
 * @param {{low: Float64Array, high: Float64Array}} belts - the lowest and the highest slope belt per pixel
 * @param {{top: Float64Array, bottom: Float64Array}} platforms - the platforms' levels per pixel
 * @returns {Uint8Array} the role per pixel
 */
const smoothRoles = (carved, belts, platforms) =>
  Uint8Array.from(carved, (height, pixel) => {
    const isPlatform =
      Number.isFinite(numberAt(platforms.top, pixel)) || Number.isFinite(numberAt(platforms.bottom, pixel));
    const isGroomed = Number.isFinite(numberAt(belts.low, pixel));
    const isBelt = height === numberAt(belts.low, pixel) || height === numberAt(belts.high, pixel);
    if (isPlatform) {
      return SMOOTH_ROLE.fixed;
    } else if (isGroomed && isBelt) {
      return SMOOTH_ROLE.belt;
    } else if (isGroomed && !isBelt) {
      return SMOOTH_ROLE.cut;
    } else if (!isGroomed) {
      return SMOOTH_ROLE.out;
    } else {
      throw new Error("unreachable: a pixel lies on a platform, on a belt, on a bank through a belt or off them");
    }
  });

/**
 * One neighbour of a groomed pixel if it takes part in its smoothing: on the grid, and groomed or fixed, or any neighbour of a pixel where a bank cuts through a belt.
 * @param {{roles: Uint8Array, side: number}} grid - the role per pixel and the grid's side
 * @param {number} pixel - the groomed pixel
 * @param {readonly [number, number]} step - the column and row step to the neighbour
 * @returns {number} the neighbour, NO_NEIGHBOUR where it takes no part
 */
const neighbourOf = ({ roles, side }, pixel, [columnStep, rowStep]) => {
  const column = (pixel % side) + columnStep;
  const row = Math.floor(pixel / side) + rowStep;
  const isOnGrid = column >= 0 && column < side && row >= 0 && row < side;
  if (isOnGrid) {
    const neighbour = row * side + column;
    const isTaken = numberAt(roles, pixel) === SMOOTH_ROLE.cut || numberAt(roles, neighbour) !== SMOOTH_ROLE.out;
    if (isTaken) {
      return neighbour;
    } else if (!isTaken) {
      return NO_NEIGHBOUR;
    } else {
      throw unreachable(isTaken);
    }
  } else if (!isOnGrid) {
    return NO_NEIGHBOUR;
  } else {
    throw unreachable(isOnGrid);
  }
};

/**
 * The known neighbours of every groomed pixel that take part in its smoothing, west, east, north and south in turn: on the grid, not left out beside a belt, whose edge so stays level across, and with data. No pass changes which pixels hold data, so they are found once.
 * @param {{roles: Uint8Array, side: number}} grid - the role per pixel and the grid's side
 * @param {Int32Array} free - the groomed pixels
 * @param {Float64Array} surface - the graded surface per pixel
 * @returns {{starts: Int32Array, known: Int32Array}} each groomed pixel's neighbours, from its start to the next one's
 */
const smoothNeighbours = (grid, free, surface) => {
  const steps = Array.from(free, (pixel) =>
    NEIGHBOURS.map((step) => neighbourOf(grid, pixel, step)).filter(
      (neighbour) => neighbour !== NO_NEIGHBOUR && Number.isFinite(numberAt(surface, neighbour)),
    ),
  );
  const starts = new Int32Array(free.length + 1);
  for (const [k, known] of steps.entries()) {
    starts[k + 1] = numberAt(starts, k) + known.length;
  }
  return { starts, known: Int32Array.from(steps.flat()) };
};

/**
 * One damped Jacobi pass over the groomed pixels: each moves half way to the mean of its known neighbours, summed in their order, and one without any keeps its height; every other pixel holds its height in both buffers.
 * @param {{from: Float64Array, to: Float64Array}} buffers - the heights before the pass, and the buffer for those after it
 * @param {Int32Array} free - the groomed pixels
 * @param {{starts: Int32Array, known: Int32Array}} neighbours - each groomed pixel's known neighbours
 */
const smoothPass = ({ from, to }, free, { starts, known }) => {
  for (const [k, pixel] of free.entries()) {
    const start = numberAt(starts, k);
    const end = numberAt(starts, k + 1);
    const height = numberAt(from, pixel);
    let sum = 0;
    for (let j = start; j < end; j += 1) {
      sum += numberAt(from, numberAt(known, j));
    }
    const isAlone = end === start;
    if (isAlone) {
      to[pixel] = height;
    } else if (!isAlone) {
      to[pixel] = height + SMOOTH.damping * (sum / (end - start) - height);
    } else {
      throw unreachable(isAlone);
    }
  }
};

/**
 * The final smoothing pass over the groomed area as a whole, after every slope and platform is graded: it no longer knows single slopes, so where many meet their joins run on without a bump or a hole; a level belt and an even fall stay exactly as they are, and every platform stays at its level.
 * @param {Float64Array} surface - the graded surface per pixel of the grid
 * @param {{roles: Uint8Array, side: number, passes: number}} grid - each pixel's part in it, the grid's side and the passes
 * @returns {Float64Array} the smoothed surface
 */
const smoothed = (surface, grid) => {
  const free = Int32Array.from(grid.roles.keys()).filter((pixel) => numberAt(grid.roles, pixel) >= SMOOTH_ROLE.belt);
  const neighbours = smoothNeighbours(grid, free, surface);
  const buffers = { from: Float64Array.from(surface), to: Float64Array.from(surface) };
  for (let pass = 0; pass < grid.passes; pass += 1) {
    smoothPass(buffers, free, neighbours);
    const { from } = buffers;
    buffers.from = buffers.to;
    buffers.to = from;
  }
  return buffers.from;
};

/**
 * The lowest and the highest of a range per pixel within a radius round each place along lines of a grid, at the places a window keeps (van Herk 1992; Gil and Werman 1993): along a line each block as wide as the window holds the running lowest and highest from its start and from its end, and the window round a place spans the end of one block and the start of the next, or, clipped by the grid's edge, more of its block, so it is never narrower.
 * @param {{low: Float64Array, high: Float64Array}} range - the lowest and the highest per pixel of the grid, none NaN
 * @param {{side: number, radius: number, lines: Span, keep: Span}} window - the grid's side, the window's radius, the lines it runs along and the places along them it keeps, each from and below to
 * @param {(line: number, k: number) => number} at - the pixel at place k along a line
 * @returns {{low: Float64Array, high: Float64Array}} the window's lowest and highest at every pixel kept, per pixel of the grid
 */
const alongLines = ({ low, high }, { side, radius, lines, keep }, at) => {
  const width = 2 * radius + 1;
  const out = { low: new Float64Array(low.length), high: new Float64Array(high.length) };
  const start = { low: new Float64Array(side), high: new Float64Array(side) };
  const end = { low: new Float64Array(side), high: new Float64Array(side) };
  for (let line = lines[0]; line < lines[1]; line += 1) {
    for (let block = 0; block < side; block += width) {
      const last = Math.min(block + width, side) - 1;
      let [lowest, highest] = [Infinity, -Infinity];
      for (let k = block; k <= last; k += 1) {
        lowest = Math.min(lowest, numberAt(low, at(line, k)));
        highest = Math.max(highest, numberAt(high, at(line, k)));
        start.low[k] = lowest;
        start.high[k] = highest;
      }
      [lowest, highest] = [Infinity, -Infinity];
      for (let k = last; k >= block; k -= 1) {
        lowest = Math.min(lowest, numberAt(low, at(line, k)));
        highest = Math.max(highest, numberAt(high, at(line, k)));
        end.low[k] = lowest;
        end.high[k] = highest;
      }
    }
    for (let k = keep[0]; k < keep[1]; k += 1) {
      const [from, to] = [Math.max(k - radius, 0), Math.min(k + radius, side - 1)];
      out.low[at(line, k)] = Math.min(numberAt(end.low, from), numberAt(start.low, to));
      out.high[at(line, k)] = Math.max(numberAt(end.high, from), numberAt(start.high, to));
    }
  }
  return out;
};

/**
 * The guard over the finished ground of a tile, whatever produced it: every height held between the lowest and the highest height the terrain and the earthwork reaching its pixel were built with, so no spike, wall or trench the earthwork does not hold is ever drawn and a pixel no earthwork reaches shows the terrain. A quad of graded rows reaches the pixels it holds with the height its plane gives there; on the groomed area, which the final smoothing moves, the earthwork within the smoothing's reach, the grid's margin, reaches a pixel too, as the smoothing carries a height that far as a mean of heights and never beyond their range. So every height the grading paints lies in its range, and the guard flattens only what lies beyond.
 * @param {Float64Array} heights - the finished surface per pixel of the tile's grid
 * @param {Float64Array} terrain - the terrain per pixel of the grid, NaN without data
 * @param {readonly Grading[]} pieces - the earthwork reaching the grid
 * @param {Tile} tile - the tile
 * @returns {Float64Array} the guarded surface per pixel of the tile, NaN without data
 */
export const guarded = (heights, terrain, pieces, tile) => {
  const grid = gridOf(tile);
  const { side, margin } = grid;
  const built = { low: new Float64Array(grid.samples), high: new Float64Array(grid.samples) };
  for (const [pixel, height] of terrain.entries()) {
    const isKnown = !Number.isNaN(height);
    if (isKnown) {
      built.low[pixel] = height;
      built.high[pixel] = height;
    } else if (!isKnown) {
      built.low[pixel] = Infinity;
      built.high[pixel] = -Infinity;
    } else {
      throw unreachable(isKnown);
    }
  }
  const groomed = new Uint8Array(grid.samples);
  for (const { layer, fills, rows } of pieces) {
    const isSlope = layer === "earth" && fills;
    eachQuad(
      rows,
      (point, level) => pixelOf(grid, point, level),
      (quad, isBelt) => {
        const grooms = Number(isSlope && isBelt);
        eachInQuad(side, quad, (pixel, height) => {
          built.low[pixel] = Math.min(numberAt(built.low, pixel), height);
          built.high[pixel] = Math.max(numberAt(built.high, pixel), height);
          groomed[pixel] = Math.max(numberAt(groomed, pixel), grooms);
        });
      },
    );
  }
  // The tile's own pixels lie a margin inside the grid, so a window of the margin's radius round them is never clipped.
  const tilePlaces = /** @type {const} */ ([margin, margin + TILE_PX]);
  const across = alongLines(
    built,
    { side, radius: margin, lines: [0, side], keep: tilePlaces },
    (line, k) => line * side + k,
  );
  const reached = alongLines(
    across,
    { side, radius: margin, lines: tilePlaces, keep: tilePlaces },
    (line, k) => k * side + line,
  );
  return Float64Array.from({ length: TILE_SAMPLES }, (_unused, tilePixel) => {
    const pixel = (Math.floor(tilePixel / TILE_PX) + margin) * side + (tilePixel % TILE_PX) + margin;
    const isGroomed = numberAt(groomed, pixel) === 1;
    const height = numberAt(heights, pixel);
    if (isGroomed) {
      return Math.min(Math.max(height, numberAt(reached.low, pixel)), numberAt(reached.high, pixel));
    } else if (!isGroomed) {
      return Math.min(Math.max(height, numberAt(built.low, pixel)), numberAt(built.high, pixel));
    } else {
      throw unreachable(isGroomed);
    }
  });
};

/**
 * The bounds of a tile widened by a margin of its pixels.
 * @param {Tile} tile - the tile
 * @param {number} margin - the margin, px
 * @returns {{west: number, south: number, east: number, north: number}} the bounds
 */
const boundsOf = ({ z, x, y }, margin) => ({
  west: tileLon(x - margin / TILE_PX, z),
  east: tileLon(x + 1 + margin / TILE_PX, z),
  north: tileLat(y - margin / TILE_PX, z),
  south: tileLat(y + 1 + margin / TILE_PX, z),
});

/**
 * The bounds of a tile.
 * @param {Tile} tile - the tile
 * @returns {{west: number, south: number, east: number, north: number}} the bounds
 */
export const tileBounds = (tile) => boundsOf(tile, 0);

/**
 * The bounds of the terrain and the earthwork a graded tile is made of: the tile and the final smoothing's margin round it.
 * @param {Tile} tile - the tile
 * @returns {{west: number, south: number, east: number, north: number}} the bounds
 */
export const gradedBounds = (tile) => boundsOf(tile, smoothingAt(tile.z).margin);

/**
 * The graded terrain of a tile: the natural terrain where no earthwork lies, else the planner's graded rows painted on it in three passes, then smoothed over the groomed area as a whole.
 * First every surface lift's track lies on the terrain as a belt of its own, its banks running out to the terrain, so its riders are towed up on groomed snow.
 * Then the slopes and notches carve that surface, overriding every track they reach: where they overlap the surface is min(lowest cut, max(terrain, highest fill)), a cut bank carrying on beyond its toe over other earthwork's fill, so the surface is continuous and the lower belt of two prevails.
 * Then the station platforms and the tunnel portals' platforms lie over that surface and take priority: each belt stands at its own level whatever a slope made of it, its banks run out to the carved surface, each a cut or a fill as the planner built it, so a cut bank never fills the notch its station's rope leaves through, a top platform prevails over a bottom one or a portal's, two top platforms at the highest of their levels and two bottom or portal platforms at the lowest.
 * Then the final smoothing pass relaxes every slope's belt together, the platforms holding it.
 * Last the guard holds every height within the heights the terrain and the earthwork reaching it were built with, and only the surface it leaves carries the skier, the signs and the piste markers.
 * @param {Tile} tile - the tile
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data
 * @param {readonly Grading[]} pieces - the planner's earthwork
 * @returns {Float64Array} the graded terrain per pixel, NaN without data
 */
export const gradedHeights = (tile, heightAt, pieces) => {
  const near = pieces.filter((piece) => reaches(piece, gradedBounds(tile)));
  const grid = gridOf(tile);
  const { side } = grid;
  /**
   * A point of a graded row in the grid's pixels, with its rise above its row's belt level.
   * @param {GradePoint} point - lon, lat, z
   * @param {number} level - the belt level of its row, m
   */
  const toPixel = (point, level) => pixelOf(grid, point, level);
  const belts = {
    low: new Float64Array(grid.samples).fill(Infinity),
    high: new Float64Array(grid.samples).fill(-Infinity),
  };
  const terrain = sampledHeights(tile, heightAt, grid.margin);
  // Each step grades on the surface the one before it left: the tracks on the terrain, the slopes over the tracks.
  const tracked = layerSurface(
    terrain,
    near.filter((piece) => piece.layer === "track"),
    { toPixel, side, belt: (field, { fills }) => beltPainter(field, fills) },
  );
  const carved = layerSurface(
    tracked,
    near.filter((piece) => piece.layer === "earth"),
    { toPixel, side, belt: (field, piece) => earthPainter(field, piece, belts) },
  );
  const platforms = {
    top: new Float64Array(grid.samples).fill(-Infinity),
    bottom: new Float64Array(grid.samples).fill(Infinity),
  };
  const banked = layerSurface(
    carved,
    near.filter((piece) => piece.layer === "bottom" || piece.layer === "top"),
    { toPixel, side, belt: (_field, { layer }) => platformPainter(platforms, layer) },
  );
  const surface = Float64Array.from(banked, (height, pixel) => {
    // A top platform prevails over a bottom one.
    const platform = [numberAt(platforms.top, pixel), numberAt(platforms.bottom, pixel)].find((level) =>
      Number.isFinite(level),
    );
    if (platform === undefined) {
      return height;
    } else if (typeof platform === "number") {
      return platform;
    } else {
      throw new Error("unreachable: a pixel lies on a platform or not");
    }
  });
  const smooth = smoothed(surface, { roles: smoothRoles(carved, belts, platforms), side, passes: grid.passes });
  return guarded(smooth, terrain, near, tile);
};

// --- the range of a coarse tile -------------------------------------------------------------------------------------

/**
 * A point of the terrain and its height: where it lies, lon and lat, and how high, m; an infinite height for none.
 * @typedef {{at: [number, number], height: number}} TerrainPoint
 */
/**
 * The lowest and the highest point of the terrain under a tile.
 * @typedef {{low: TerrainPoint, high: TerrainPoint}} TerrainRange
 */

/**
 * The lower of two points of the terrain.
 * @param {TerrainPoint} a - one point
 * @param {TerrainPoint} b - the other
 * @returns {TerrainPoint} the lower
 */
const lowerOf = (a, b) => {
  const isLower = b.height < a.height;
  if (isLower) {
    return b;
  } else if (!isLower) {
    return a;
  } else {
    throw unreachable(isLower);
  }
};

/**
 * The higher of two points of the terrain.
 * @param {TerrainPoint} a - one point
 * @param {TerrainPoint} b - the other
 * @returns {TerrainPoint} the higher
 */
const higherOf = (a, b) => {
  const isHigher = b.height > a.height;
  if (isHigher) {
    return b;
  } else if (!isHigher) {
    return a;
  } else {
    throw unreachable(isHigher);
  }
};

/**
 * The wider of two ranges: the lower of their lows and the higher of their highs.
 * @param {TerrainRange} a - one range
 * @param {TerrainRange} b - the other
 * @returns {TerrainRange} the range holding both
 */
export const widerRange = (a, b) => ({ low: lowerOf(a.low, b.low), high: higherOf(a.high, b.high) });

/**
 * The range of the earthwork's points inside a box, whose graded surface, made of the terrain and those points, lies between them and the terrain there. Regression: the range held every point of each piece reaching the box, so a coarse tile wrote the top of a long slope far beyond it, hundreds of metres higher, into its edge pixel, a needle the ski scene showed wherever it drew that tile.
 * @param {readonly Grading[]} pieces - the earthwork
 * @param {{west: number, south: number, east: number, north: number}} bounds - the box
 * @returns {TerrainRange} the range, at infinite heights where no point lies in the box
 */
export const earthworkRange = (pieces, bounds) =>
  pieces
    .filter((piece) => reaches(piece, bounds))
    .flatMap((piece) => piece.rows.flat())
    .filter(([lon, lat]) => lon >= bounds.west && lon <= bounds.east && lat >= bounds.south && lat <= bounds.north)
    .reduce(
      (/** @type {TerrainRange} */ range, [lon, lat, height]) => {
        const point = { at: /** @type {[number, number]} */ ([lon, lat]), height };
        return { low: lowerOf(range.low, point), high: higherOf(range.high, point) };
      },
      { low: { at: [0, 0], height: Infinity }, high: { at: [0, 0], height: -Infinity } },
    );

/**
 * The pixel of a tile nearest a point: the one holding it, or the one at the tile's edge nearest it.
 * @param {Tile} tile - the tile
 * @param {[number, number]} at - lon and lat
 * @returns {number} the pixel's index
 */
const nearestPixel = ({ z, x, y }, [lon, lat]) => {
  const column = Math.min(Math.max(Math.floor((tileX(lon, z) - x) * TILE_PX), 0), TILE_PX - 1);
  const row = Math.min(Math.max(Math.floor((tileY(lat, z) - y) * TILE_PX), 0), TILE_PX - 1);
  return row * TILE_PX + column;
};

/**
 * A coarse tile's heights with the lowest and the highest point of the terrain under it written into the pixels nearest them, so its range holds every height of the finer tiles under it.
 * MapLibre bounds a terrain tile whose own heights have not arrived by the range of a coarser tile's, and culls it where the camera's view lies outside that range; a coarse tile's samples miss the valleys and summits narrower than its pixels, so a camera low in a valley culled the terrain round it, and the finer tiles it culled never loaded.
 * @param {Tile} tile - the tile
 * @param {Float64Array} heights - its heights per pixel, NaN without data
 * @param {TerrainRange} range - the range of the terrain under it, at infinite heights where none is known
 * @returns {Float64Array} the heights
 */
export const boundedHeights = (tile, heights, { low, high }) => {
  const bounded = Float64Array.from(heights);
  const lowPixel = nearestPixel(tile, low.at);
  const highNearest = nearestPixel(tile, high.at);
  // The highest point takes the next pixel in its row where the lowest holds the same one.
  const highPixel =
    highNearest + Number(highNearest === lowPixel) * (1 - 2 * Number(highNearest % TILE_PX === TILE_PX - 1));
  for (const [pixel, point] of /** @type {const} */ ([
    [lowPixel, low],
    [highPixel, high],
  ])) {
    const isKnown = Number.isFinite(point.height);
    if (isKnown) {
      bounded[pixel] = point.height;
    } else if (!isKnown) {
      // No terrain lies under the tile, which keeps its samples as they are.
    } else {
      throw unreachable(isKnown);
    }
  }
  return bounded;
};
