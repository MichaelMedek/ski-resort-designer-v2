/*
Web-mercator tile geometry and the drape mask of the topo tiles: where the terrain mesh MapLibre draws rests on DEM cells with data alone.
MapLibre lays every DEM sample without data, and the whole map beyond its DEM tiles, at 0 m, so the mesh drops to 0 m wherever the loaded terrain holds none; the topo tile therefore shows only where the mesh rests on data alone and is cleared over that wall and the flat mesh beyond.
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
// Terrain and raster tiles choose their level of detail apart, so a topo tile may lie one zoom deeper or shallower on the mesh; its drape is cleared over a wall at any of these DEM zooms.
const LOD_SLACK = 1;
// A tile clears the wall down to 0 m at a DEM zoom where the terrain around it holds a square of at least this many texels a side with data, so the wall is a narrow strip at the edge of terrain that is wide there (CHOICE architecture); where the terrain around a tile covers only a few texels of a coarse zoom it shows as MapLibre drapes it. There every texel lies within the mesh support of a texel without data, so clearing the wall would clear the whole terrain, while the rim that slopes to 0 m spans at most that support, a few screen pixels of a terrain that is itself only a few dozen pixels across. Each tile decides this for itself, from the terrain within this many texels of it.
const WALL_TEXELS = 8;
// A mesh vertex blends the DEM texels around it and a mesh triangle spans its vertices, so the mesh under a pixel rests on the texels within two texels of it.
const MESH_SUPPORT_TEXELS = 2;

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
 * The zoom of the DEM tiles MapLibre lays the mesh under a topo tile from.
 * @param {number} z - the topo tile's zoom
 */
export const demZoomOf = (z) => Math.min(Math.max(z - MESH_ZOOM_DROP, 0), TERRAIN_MAXZOOM);

/**
 * Whether each DEM texel around a topo tile has data, out to WALL_TEXELS beyond the tile's edges: the mesh support and the local terrain that decides whether the tile clears a wall at this zoom.
 * @param {Tile} tile - the topo tile
 * @param {number} demZoom - the zoom of the DEM tiles
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data
 * @returns {{valid: Uint8Array, side: number, texels: number, ratio: number}} the validity grid (side by side texels, the tile's own texels starting WALL_TEXELS in), the tile's texels per side and the topo pixels per texel
 */
const texelValidity = ({ z, x, y }, demZoom, heightAt) => {
  const ratio = TILE_SPLIT ** (z - demZoom);
  const texels = TILE_PX / ratio;
  const side = texels + 2 * WALL_TEXELS;
  const first = { column: x * texels - WALL_TEXELS, row: y * texels - WALL_TEXELS };
  const valid = new Uint8Array(side * side);
  for (let row = 0; row < side; row += 1) {
    const lat = tileLat((first.row + row + PIXEL_CENTRE) / TILE_PX, demZoom);
    for (let column = 0; column < side; column += 1) {
      const lon = tileLon((first.column + column + PIXEL_CENTRE) / TILE_PX, demZoom);
      valid[row * side + column] = Number(!Number.isNaN(heightAt(lon, lat)));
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
 * The sum of a square box of a grid from its summed-area table.
 * @param {Int32Array} table - the summed-area table
 * @param {number} width - the table's width, one more than the grid's side
 * @param {number} row - the box's first row
 * @param {number} column - the box's first column
 * @param {number} span - the box's side
 */
const boxSum = (table, width, row, column, span) =>
  numberAt(table, (row + span) * width + column + span) -
  numberAt(table, row * width + column + span) -
  numberAt(table, (row + span) * width + column) +
  numberAt(table, row * width + column);

/**
 * Whether the mesh under each texel of the tile rests on data alone, so the drape may show there.
 * @param {{side: number, texels: number}} grid - the validity grid's side and the tile's texels
 * @param {Int32Array} table - the grid's summed-area table
 * @returns {Uint8Array} one byte per texel of the tile, 1 where the drape shows
 */
const texelKeep = ({ side, texels }, table) => {
  const width = side + 1;
  const span = 2 * MESH_SUPPORT_TEXELS + 1;
  const full = span * span;
  const keep = new Uint8Array(texels * texels);
  for (let row = 0; row < texels; row += 1) {
    for (let column = 0; column < texels; column += 1) {
      // The support box of texel (row, column) starts MESH_SUPPORT_TEXELS before it, in a grid that begins WALL_TEXELS before the tile.
      keep[row * texels + column] = Number(
        boxSum(
          table,
          width,
          row + WALL_TEXELS - MESH_SUPPORT_TEXELS,
          column + WALL_TEXELS - MESH_SUPPORT_TEXELS,
          span,
        ) === full,
      );
    }
  }
  return keep;
};

/**
 * Whether the terrain around a tile is wide at a DEM zoom: the validity grid holds a square of WALL_TEXELS texels a side with data, so a wall the mesh draws there is a narrow strip at its edge.
 * @param {{side: number}} grid - the validity grid's side
 * @param {Int32Array} table - the grid's summed-area table
 * @returns {boolean} true where the tile clears the wall at this zoom
 */
const isWide = ({ side }, table) => {
  const full = WALL_TEXELS * WALL_TEXELS;
  // Every corner a square of WALL_TEXELS texels fits from, searched row by row as the square scans.
  const corners = Array.from({ length: Math.max(0, side - WALL_TEXELS + 1) }, (_, k) => k);
  return corners.some((row) => corners.some((column) => boxSum(table, side + 1, row, column, WALL_TEXELS) === full));
};

/**
 * Whether each pixel of a topo tile may show on the mesh laid from DEM tiles of one zoom: everywhere where the terrain around the tile is not wide at that zoom, otherwise where the mesh rests on data alone.
 * @param {Tile} tile - the topo tile
 * @param {number} demZoom - the zoom of the DEM tiles
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data
 * @returns {Uint8Array} one byte per pixel, 1 where it shows
 */
const pixelKeep = (tile, demZoom, heightAt) => {
  const grid = texelValidity(tile, demZoom, heightAt);
  const keep = new Uint8Array(TILE_PX * TILE_PX).fill(1);
  // One summed-area table of the grid serves both questions asked of it.
  const table = summedArea(grid.valid, grid.side);
  const wide = isWide(grid, table);
  if (!wide) {
    return keep;
  } else if (wide) {
    const keepTexel = texelKeep(grid, table);
    for (let row = 0; row < TILE_PX; row += 1) {
      const texelRow = Math.floor(row / grid.ratio) * grid.texels;
      for (let column = 0; column < TILE_PX; column += 1) {
        keep[row * TILE_PX + column] = numberAt(keepTexel, texelRow + Math.floor(column / grid.ratio));
      }
    }
    return keep;
  } else {
    throw new Error("unreachable: the terrain around a tile is wide or not");
  }
};

/**
 * Whether each pixel of a topo tile lies on data itself.
 * @param {Tile} tile - the topo tile
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data
 * @returns {Uint8Array} one byte per pixel, 1 on data
 */
const pixelData = ({ z, x, y }, heightAt) => {
  const data = new Uint8Array(TILE_PX * TILE_PX);
  for (let row = 0; row < TILE_PX; row += 1) {
    const lat = tileLat(y + (row + PIXEL_CENTRE) / TILE_PX, z);
    for (let column = 0; column < TILE_PX; column += 1) {
      data[row * TILE_PX + column] = Number(
        !Number.isNaN(heightAt(tileLon(x + (column + PIXEL_CENTRE) / TILE_PX, z), lat)),
      );
    }
  }
  return data;
};

/**
 * The drape of a topo tile on the mesh of the loaded terrain: it shows where the tile lies on data, and is cleared over the wall the mesh draws down to 0 m at every DEM zoom the tile may lie on where the terrain around the tile is wide at that zoom; where it covers only a few texels of a coarse zoom it shows as draped there. Each tile decides from its own terrain, so a small rectangle elsewhere never keeps the walls of a large one. Whole where every pixel shows, none where no pixel does, otherwise the pixels to keep.
 * @param {Tile} tile - the topo tile
 * @param {(lon: number, lat: number) => number} heightAt - the window's elevation, NaN without data (everywhere while there is no window)
 * @returns {Drape} the drape
 */
export const drapeOf = (tile, heightAt) => {
  const zooms = new Set(Array.from({ length: 2 * LOD_SLACK + 1 }, (_, k) => demZoomOf(tile.z - LOD_SLACK + k)));
  const keep = pixelData(tile, heightAt);
  for (const demZoom of zooms) {
    const atZoom = pixelKeep(tile, demZoom, heightAt);
    for (const [pixel, flag] of atZoom.entries()) {
      keep[pixel] = Math.min(numberAt(keep, pixel), flag);
    }
  }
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
