// The terrain mesh MapLibre draws and the drape of the topo tiles on it: the mesh runs on level beyond the loaded terrain and around its holes, and the drape shows exactly over data, after the real validity of every DEM cell, holes inside the window included.
import { TILE_PX, drapeOf, meshHeights, tileHeights } from "../../../docs/js/drape.mjs";
import assert from "node:assert/strict";
import { test } from "node:test";

const ZOOM = 13;
// A window with data in a box, and a hole without data inside it, as an interior run of no-data cells.
const WINDOW = { west: 10, south: 47, east: 10.2, north: 47.2 };
const HOLE = { west: 10.08, south: 47.08, east: 10.12, north: 47.12 };
const HEIGHT_M = 2000;

/**
 * Whether a point lies inside a box.
 * @param {{west: number, south: number, east: number, north: number}} box - the box
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {boolean} true inside
 */
const inside = (box, lon, lat) => lon >= box.west && lon <= box.east && lat >= box.south && lat <= box.north;

/**
 * The elevation of the test window: data in the window, none in the hole and none beyond.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {number} the elevation, NaN without data
 */
const heightAt = (lon, lat) => {
  const hasData = inside(WINDOW, lon, lat) && !inside(HOLE, lon, lat);
  const lacksData = !hasData;
  if (hasData) {
    return HEIGHT_M;
  } else if (lacksData) {
    return NaN;
  } else {
    throw new Error("unreachable: a point has data or not");
  }
};

/**
 * The tile and pixel of a point at the test zoom.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {{tile: {z: number, x: number, y: number}, pixel: number}} the tile and the pixel's index in it
 */
const pixelOf = (lon, lat) => {
  const scale = TILE_PX * 2 ** ZOOM;
  const phi = (lat * Math.PI) / 180;
  const column = Math.floor(((lon + 180) / 360) * scale);
  const row = Math.floor(((1 - Math.log(Math.tan(phi) + 1 / Math.cos(phi)) / Math.PI) / 2) * scale);
  const tile = { z: ZOOM, x: Math.floor(column / TILE_PX), y: Math.floor(row / TILE_PX) };
  return { tile, pixel: (row % TILE_PX) * TILE_PX + (column % TILE_PX) };
};

/**
 * Whether the drape shows the topo tile at a point.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {boolean} true where it shows
 */
const shows = (lon, lat) => {
  const { tile, pixel } = pixelOf(lon, lat);
  const drape = drapeOf(tile, heightAt);
  switch (drape.kind) {
    case "whole": {
      return true;
    }
    case "none": {
      return false;
    }
    case "masked": {
      return drape.keep[pixel] === 1;
    }
    default: {
      throw new Error("unreachable: a drape is whole, none or masked");
    }
  }
};

await test("tile geometry: tile 0 samples pixel centres from -180° to 180° and symmetric about the equator", () => {
  const world = { z: 0, x: 0, y: 0 };
  const lons = [...tileHeights(world, (lon) => lon).subarray(0, TILE_PX)];
  const halfPixel = 180 / TILE_PX;
  assert.ok(Math.abs(Number(lons.at(0)) - (halfPixel - 180)) < 1e-9);
  assert.ok(Math.abs(Number(lons.at(-1)) - (180 - halfPixel)) < 1e-9);
  const middle = TILE_PX / 2;
  const lats = tileHeights(world, (_lon, lat) => lat);
  const [north, south] = [Number(lats.at((middle - 1) * TILE_PX)), Number(lats.at(middle * TILE_PX))];
  assert.ok(Math.abs(north + south) < 1e-9);
  assert.ok(north > 0);
});

await test("a tile wholly over data shows whole, and outside the loaded terrain nothing shows", () => {
  assert.equal(drapeOf(pixelOf(10.04, 47.04).tile, heightAt).kind, "whole");
  assert.equal(drapeOf(pixelOf(9.5, 46.5).tile, heightAt).kind, "none");
  // Without any loaded terrain nothing holds data, so no tile shows.
  assert.equal(drapeOf(pixelOf(10.1, 47.1).tile, () => NaN).kind, "none");
});

await test("the drape shows exactly over data: cleared beyond the edge and inside an interior hole, shown right up to both", () => {
  const lat = 47.04;
  assert.equal(shows(WINDOW.west - 0.01, lat), false);
  assert.equal(shows(WINDOW.west - 0.0005, lat), false);
  assert.equal(shows(WINDOW.west + 0.0005, lat), true);
  assert.equal(shows(WINDOW.west + 0.01, lat), true);
  // The hole's real cells decide, not a rectangle of the window.
  const holeLat = (HOLE.south + HOLE.north) / 2;
  assert.equal(shows(HOLE.west - 0.0005, holeLat), true);
  assert.equal(shows(HOLE.west + 0.0005, holeLat), false);
  assert.equal(shows((HOLE.west + HOLE.east) / 2, holeLat), false);
  assert.equal(shows(HOLE.east + 0.0005, holeLat), true);
});

await test("seen from far out, where the loaded terrain spans only a few coarse DEM texels, the terrain still shows on a mesh without a wall", () => {
  // Regression: at coarse zooms the drape of a small window kept every pixel over data, so the topo tile hung on the wall the mesh dropped to 0 m beyond it.
  const scale = 2 ** 7;
  const phi = (47.1 * Math.PI) / 180;
  const tile = {
    z: 7,
    x: Math.floor(((10.1 + 180) / 360) * scale),
    y: Math.floor(((1 - Math.log(Math.tan(phi) + 1 / Math.cos(phi)) / Math.PI) / 2) * scale),
  };
  const drape = drapeOf(tile, heightAt);
  assert.equal(drape.kind, "masked");
  assert.ok(drape.keep.includes(1));
  assert.ok(drape.keep.includes(0));
  // Every sample, with data or without, lies at the height of the terrain.
  assert.ok(meshHeights(tileHeights(tile, heightAt)).every((height) => height === HEIGHT_M));
});

await test("the mesh runs on level from the nearest data sample beyond the edge and over a hole, and lies at 0 m in a tile without data", () => {
  /**
   * Terrain rising eastward across the window, so the height of a sample tells its nearest data sample.
   * @param {number} lon - longitude
   * @param {number} lat - latitude
   * @returns {number} the elevation, NaN without data
   */
  const rising = (lon, lat) => heightAt(lon, lat) + 10_000 * (lon - WINDOW.west);
  const { tile, pixel } = pixelOf(WINDOW.west, 47.04);
  const heights = tileHeights(tile, rising);
  const mesh = meshHeights(heights);
  const row = Math.floor(pixel / TILE_PX);
  const line = [...heights.subarray(row * TILE_PX, (row + 1) * TILE_PX)];
  const first = line.findIndex((height) => !Number.isNaN(height));
  assert.ok(first > 0);
  // West of the edge every sample takes the height of the first data sample of its row, the nearest one, and that sample keeps its own.
  assert.ok(mesh.subarray(row * TILE_PX, row * TILE_PX + first + 1).every((height) => height === line[first]));
  assert.ok(mesh.every((height) => Number.isFinite(height)));
  // A hole takes the heights of its rim, never 0 m.
  const hole = pixelOf((HOLE.west + HOLE.east) / 2, (HOLE.south + HOLE.north) / 2);
  assert.ok(meshHeights(tileHeights(hole.tile, heightAt)).every((height) => height === HEIGHT_M));
  // Far from the loaded terrain a tile holds no data and lies at the 0 m MapLibre lays beyond its DEM tiles.
  assert.ok(meshHeights(tileHeights(pixelOf(9.5, 46.5).tile, heightAt)).every((height) => height === 0));
});
