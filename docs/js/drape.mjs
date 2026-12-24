/*
Web-mercator tile geometry, the heights of the terrain mesh MapLibre draws and the drape of the topo tiles on it.
MapLibre lays every DEM sample at the height its terrarium pixel encodes, so a sample without data needs a height too: it takes the height of the nearest sample of its tile with data, so the mesh runs on level beyond the edge of the loaded terrain and around a hole in it instead of dropping to 0 m, and no wall stands there at any zoom, however few DEM texels the terrain spans.
The topo tile shows exactly where the loaded terrain holds data and is cleared everywhere else, so the mesh beyond the terrain, which carries no terrain of its own, is never drawn.
Pure functions without DOM access, so the terrain worker and node --test both import them.
*/
import { numberAt } from "./strict.mjs";

export const TILE_PX = 256;
// 256-px tiles at zoom 12 sample finer than the 2" DEM cells, so deeper DEM tiles add nothing.
export const TERRAIN_MAXZOOM = 12;
// Web-mercator tiles: each zoom level splits a tile in two per axis over the full round of longitudes.
const TILE_SPLIT = 2;
const FULL_ROUND = 360;
const HALF_ROUND = 180;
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
export const tileLon = (x, z) => (x / TILE_SPLIT ** z) * FULL_ROUND - HALF_ROUND;

/**
 * The latitude of a tile row edge.
 * @param {number} y - fractional tile row
 * @param {number} z - zoom
 */
export const tileLat = (y, z) =>
  (Math.atan(Math.sinh(Math.PI * (1 - (TILE_SPLIT * y) / TILE_SPLIT ** z))) * HALF_ROUND) / Math.PI;

/**
 * The elevation at the centre of every pixel of a tile, row by row.
 * @param {Tile} tile - the tile
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data
 * @returns {Float64Array} one elevation per pixel, NaN without data
 */
export const tileHeights = ({ z, x, y }, heightAt) => {
  const heights = new Float64Array(TILE_SAMPLES);
  for (let row = 0; row < TILE_PX; row += 1) {
    const lat = tileLat(y + (row + PIXEL_CENTRE) / TILE_PX, z);
    for (let column = 0; column < TILE_PX; column += 1) {
      heights[row * TILE_PX + column] = heightAt(tileLon(x + (column + PIXEL_CENTRE) / TILE_PX, z), lat);
    }
  }
  return heights;
};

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
