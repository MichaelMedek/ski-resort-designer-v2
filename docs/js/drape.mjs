/*
Web-mercator tile geometry and the drape mask of the topo tiles: where the terrain mesh MapLibre draws rests on DEM cells with data, on cells without data, or on both.
MapLibre knows no elevation without data: it lays every DEM sample without data, and the whole map beyond its DEM tiles, at 0 m, so the mesh drops to 0 m wherever the window holds no data.
The map shows the topo tile flat where the mesh rests on no data at all and draped on the terrain where it rests on data alone; where it rests on both it would draw a wall to 0 m, and the topo tile is cleared there.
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
// Pixels and DEM texels are sampled at their centres.
const PIXEL_CENTRE = 0.5;
// MapLibre's terrain draws tiles of twice the raster tile size from DEM tiles one zoom further out, so the mesh under a topo tile comes from DEM tiles two zooms below it.
const MESH_ZOOM_DROP = 2;
// A mesh vertex blends the DEM texels around it and a mesh triangle spans its vertices, so the mesh under a pixel rests on the texels within two texels of it.
const MESH_SUPPORT_TEXELS = 2;

/**
 * A web-mercator tile.
 * @typedef {{z: number, x: number, y: number}} Tile
 */
/**
 * The drape of one topo tile: whole, or the pixels to keep, one byte per pixel row by row, 1 to keep and 0 to clear.
 * @typedef {{kind: "whole"} | {kind: "masked", keep: Uint8Array}} Drape
 */

/**
 * The longitude of a tile column edge.
 * @param {number} x - fractional tile column
 * @param {number} z - zoom
 * @returns {number} the longitude
 */
export const tileLon = (x, z) => (x / TILE_SPLIT ** z) * FULL_ROUND - HALF_ROUND;

/**
 * The latitude of a tile row edge.
 * @param {number} y - fractional tile row
 * @param {number} z - zoom
 * @returns {number} the latitude
 */
export const tileLat = (y, z) =>
  (Math.atan(Math.sinh(Math.PI * (1 - (TILE_SPLIT * y) / TILE_SPLIT ** z))) * HALF_ROUND) / Math.PI;

/**
 * The zoom of the DEM tiles MapLibre lays the mesh under a topo tile from.
 * @param {number} z - the topo tile's zoom
 * @returns {number} the DEM zoom
 */
export const demZoomOf = (z) => Math.min(Math.max(z - MESH_ZOOM_DROP, 0), TERRAIN_MAXZOOM);

/**
 * Whether each DEM texel around a topo tile has data, out to the mesh support beyond the tile's edges.
 * @param {Tile} tile - the topo tile
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data
 * @returns {{valid: Uint8Array, side: number, texels: number, ratio: number}} the validity grid (side by side texels, the tile's own texels starting MESH_SUPPORT_TEXELS in), the tile's texels per side and the topo pixels per texel
 */
const texelValidity = ({ z, x, y }, heightAt) => {
  const demZoom = demZoomOf(z);
  const ratio = TILE_SPLIT ** (z - demZoom);
  const texels = TILE_PX / ratio;
  const side = texels + 2 * MESH_SUPPORT_TEXELS;
  const first = { column: x * texels - MESH_SUPPORT_TEXELS, row: y * texels - MESH_SUPPORT_TEXELS };
  const valid = new Uint8Array(side * side);
  for (let row = 0; row < side; row += 1) {
    const lat = tileLat((first.row + row + PIXEL_CENTRE) / TILE_PX, demZoom);
    for (let column = 0; column < side; column += 1) {
      const lon = tileLon((first.column + column + PIXEL_CENTRE) / TILE_PX, demZoom);
      valid[row * side + column] = Number.isNaN(heightAt(lon, lat)) ? 0 : 1;
    }
  }
  return { valid, side, texels, ratio };
};

/**
 * The summed-area table of a square grid, one row and column larger, so any box sum takes four reads.
 * @param {Uint8Array} grid - the grid, row by row
 * @param {number} side - its side
 * @returns {Int32Array} the table
 */
const summedArea = (grid, side) => {
  const width = side + 1;
  const table = new Int32Array(width * width);
  for (let row = 0; row < side; row += 1) {
    let rowSum = 0;
    for (let column = 0; column < side; column += 1) {
      rowSum += numberAt(grid, row * side + column);
      table[(row + 1) * width + column + 1] = numberAt(table, row * width + column + 1) + rowSum;
    }
  }
  return table;
};

/**
 * Whether the mesh under each texel of the tile rests on data alone or on no data alone, so the drape may show there.
 * @param {{valid: Uint8Array, side: number, texels: number}} grid - the validity grid of the tile's texels and their support
 * @returns {Uint8Array} one byte per texel of the tile, 1 where the drape shows
 */
const texelKeep = ({ valid, side, texels }) => {
  const table = summedArea(valid, side);
  const width = side + 1;
  const span = 2 * MESH_SUPPORT_TEXELS + 1;
  const full = span * span;
  const keep = new Uint8Array(texels * texels);
  for (let row = 0; row < texels; row += 1) {
    for (let column = 0; column < texels; column += 1) {
      // The support box of texel (row, column) starts at the same index of the grid, which begins MESH_SUPPORT_TEXELS before the tile.
      const top = row * width;
      const bottom = (row + span) * width;
      const count =
        numberAt(table, bottom + column + span) -
        numberAt(table, top + column + span) -
        numberAt(table, bottom + column) +
        numberAt(table, top + column);
      keep[row * texels + column] = count === 0 || count === full ? 1 : 0;
    }
  }
  return keep;
};

/**
 * The drape of a topo tile on the mesh of the current window: whole where no pixel of it lies over a wall the mesh draws between DEM cells with and without data, otherwise the pixels to keep.
 * @param {Tile} tile - the topo tile
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data (everywhere while there is no window)
 * @returns {Drape} the drape
 */
export const drapeOf = (tile, heightAt) => {
  const grid = texelValidity(tile, heightAt);
  const keepTexel = texelKeep(grid);
  if (keepTexel.every((flag) => flag === 1)) {
    return { kind: "whole" };
  }
  const keep = new Uint8Array(TILE_PX * TILE_PX);
  for (let row = 0; row < TILE_PX; row += 1) {
    const texelRow = Math.floor(row / grid.ratio) * grid.texels;
    for (let column = 0; column < TILE_PX; column += 1) {
      keep[row * TILE_PX + column] = numberAt(keepTexel, texelRow + Math.floor(column / grid.ratio));
    }
  }
  return { kind: "masked", keep };
};
