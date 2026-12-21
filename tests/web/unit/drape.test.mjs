// The drape of the topo tiles on MapLibre's terrain mesh: flat where the window holds no data, draped where it holds data, cleared over the wall the mesh draws between them, after the real validity of every DEM cell, holes inside the window included.
import { TILE_PX, demZoomOf, drapeOf, tileLat, tileLon } from "../../../docs/js/drape.mjs";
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
const heightAt = (lon, lat) => (inside(WINDOW, lon, lat) && !inside(HOLE, lon, lat) ? HEIGHT_M : NaN);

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
  return drape.kind === "whole" || drape.keep[pixel] === 1;
};

await test("tile geometry: edges of tile 0 and the DEM zoom two levels below, at most 12", () => {
  assert.equal(tileLon(0, 0), -180);
  assert.equal(tileLon(1, 0), 180);
  assert.ok(Math.abs(tileLat(0.5, 0)) < 1e-12);
  assert.equal(demZoomOf(13), 11);
  assert.equal(demZoomOf(1), 0);
  assert.equal(demZoomOf(17), 12);
});

await test("a tile wholly over data or wholly without data shows whole", () => {
  assert.equal(drapeOf(pixelOf(10.04, 47.04).tile, heightAt).kind, "whole");
  // Far beyond the window MapLibre lays the mesh flat at 0 m, and the base map shows there as a flat map.
  assert.equal(drapeOf(pixelOf(9.5, 46.5).tile, heightAt).kind, "whole");
  // Without any window nothing holds data, so every tile shows whole.
  assert.equal(drapeOf(pixelOf(10.1, 47.1).tile, () => NaN).kind, "whole");
});

await test("the drape is cleared over every wall to 0 m: at the window's edge and around an interior hole", () => {
  const lat = 47.04;
  // Across the west edge: flat map beyond, a cleared strip on the edge, terrain inside.
  assert.equal(shows(WINDOW.west - 0.01, lat), true);
  assert.equal(shows(WINDOW.west, lat), false);
  assert.equal(shows(WINDOW.west - 0.0005, lat), false);
  assert.equal(shows(WINDOW.west + 0.0005, lat), false);
  assert.equal(shows(WINDOW.west + 0.01, lat), true);
  // Across the hole: terrain around it, a cleared rim on its edge, the flat map at its floor; the rim is cleared on the hole's real cells, not on a rectangle of the window.
  const holeLat = (HOLE.south + HOLE.north) / 2;
  assert.equal(shows(HOLE.west - 0.01, holeLat), true);
  assert.equal(shows(HOLE.west, holeLat), false);
  assert.equal(shows(HOLE.east, holeLat), false);
  assert.equal(shows((HOLE.west + HOLE.east) / 2, holeLat), true);
  assert.equal(shows(HOLE.east + 0.01, holeLat), true);
});

await test("a cleared strip is as narrow as the mesh support: two DEM texels on either side of the edge", () => {
  const { tile } = pixelOf(WINDOW.west, 47.04);
  const drape = drapeOf(tile, heightAt);
  assert.equal(drape.kind, "masked");
  const { pixel } = pixelOf(WINDOW.west, 47.04);
  const row = Math.floor(pixel / TILE_PX);
  const cleared = [...drape.keep.subarray(row * TILE_PX, (row + 1) * TILE_PX)].filter((flag) => flag === 0).length;
  // At zoom 13 a DEM texel of zoom 11 spans 4 pixels, and the strip covers the four texels whose support meets both sides.
  assert.equal(cleared, 4 * 4);
});
