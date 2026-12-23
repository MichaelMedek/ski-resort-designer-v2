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

await test("tile geometry: edges of tile 0 and the DEM zoom two levels below, at most 12", () => {
  assert.equal(tileLon(0, 0), -180);
  assert.equal(tileLon(1, 0), 180);
  assert.ok(Math.abs(tileLat(0.5, 0)) < 1e-12);
  assert.equal(demZoomOf(13), 11);
  assert.equal(demZoomOf(1), 0);
  assert.equal(demZoomOf(17), 12);
});

await test("a tile wholly over data shows whole, and outside the loaded terrain nothing shows", () => {
  assert.equal(drapeOf(pixelOf(10.04, 47.04).tile, heightAt).kind, "whole");
  // Far beyond the window MapLibre lays the mesh flat at 0 m, and nothing shows there.
  assert.equal(drapeOf(pixelOf(9.5, 46.5).tile, heightAt).kind, "none");
  // Without any loaded terrain nothing holds data, so no tile shows.
  assert.equal(drapeOf(pixelOf(10.1, 47.1).tile, () => NaN).kind, "none");
});

await test("the drape shows only over data: cleared beyond the edge, over the wall to 0 m and inside an interior hole", () => {
  const lat = 47.04;
  // Across the west edge: nothing beyond and on the edge, terrain inside.
  assert.equal(shows(WINDOW.west - 0.01, lat), false);
  assert.equal(shows(WINDOW.west - 0.0005, lat), false);
  assert.equal(shows(WINDOW.west, lat), false);
  assert.equal(shows(WINDOW.west + 0.0005, lat), false);
  assert.equal(shows(WINDOW.west + 0.01, lat), true);
  // Across the hole: terrain around it, nothing on its rim and at its floor; the hole's real cells decide, not a rectangle of the window.
  const holeLat = (HOLE.south + HOLE.north) / 2;
  assert.equal(shows(HOLE.west - 0.01, holeLat), true);
  assert.equal(shows(HOLE.west, holeLat), false);
  assert.equal(shows((HOLE.west + HOLE.east) / 2, holeLat), false);
  assert.equal(shows(HOLE.east, holeLat), false);
  assert.equal(shows(HOLE.east + 0.01, holeLat), true);
});

await test("inside the edge the cleared strip is as narrow as the mesh support at the coarsest DEM zoom the tile may lie on", () => {
  const { tile, pixel } = pixelOf(WINDOW.west, 47.04);
  const drape = drapeOf(tile, heightAt);
  assert.equal(drape.kind, "masked");
  const row = Math.floor(pixel / TILE_PX);
  const edge = pixel % TILE_PX;
  const line = [...drape.keep.subarray(row * TILE_PX, (row + 1) * TILE_PX)];
  const firstShown = line.indexOf(1);
  // Nothing shows west of the edge; at zoom 13 the tile may lie on DEM zooms 10 to 12, and a texel of zoom 10 spans 8 pixels, so terrain shows again within three such texels of the edge.
  assert.ok(line.slice(0, edge + 1).every((flag) => flag === 0));
  assert.ok(
    firstShown > edge && firstShown - edge <= 3 * 8,
    `first shown pixel ${String(firstShown)}, edge ${String(edge)}`,
  );
});

await test("seen from far out, where the loaded terrain spans only a few coarse DEM texels, the terrain still shows", () => {
  // At zoom 7 the mesh lies on DEM zooms 4 to 6, whose texels are 0.02 to 0.09 degrees wide: the window spans fewer than eight of them.
  const scale = 2 ** 7;
  const phi = (47.1 * Math.PI) / 180;
  const x = Math.floor(((10.1 + 180) / 360) * scale);
  const y = Math.floor(((1 - Math.log(Math.tan(phi) + 1 / Math.cos(phi)) / Math.PI) / 2) * scale);
  const drape = drapeOf({ z: 7, x, y }, heightAt);
  assert.equal(drape.kind, "masked");
  assert.ok(drape.keep.includes(1));
});

await test("each tile decides from its own terrain whether it clears the wall, so a small rectangle elsewhere keeps no wall of a large one", () => {
  // Regression: the wall was cleared only at DEM zooms where the smallest rectangle of the whole mosaic spanned eight texels, so a small rectangle anywhere left the walls of every large one standing at coarse zooms.
  const wide = { west: 11, south: 46, east: 12, north: 47 };
  const island = { west: 13, south: 46.5, east: 13.01, north: 46.51 };
  /**
   * The elevation of a large window and a tiny one far from it.
   * @param {number} lon - longitude
   * @param {number} lat - latitude
   * @returns {number} the elevation, NaN without data
   */
  const mosaicHeight = (lon, lat) => {
    const hasData = inside(wide, lon, lat) || inside(island, lon, lat);
    const lacksData = !hasData;
    if (hasData) {
      return HEIGHT_M;
    } else if (lacksData) {
      return NaN;
    } else {
      throw new Error("unreachable: a point has data or not");
    }
  };
  const zoom = 9;
  /**
   * The drape at a point at the coarse zoom and the pixel's index in it.
   * @param {number} lon - longitude
   * @param {number} lat - latitude
   * @returns {boolean} whether the drape shows there
   */
  const showsAt = (lon, lat) => {
    const scale = TILE_PX * 2 ** zoom;
    const phi = (lat * Math.PI) / 180;
    const column = Math.floor(((lon + 180) / 360) * scale);
    const row = Math.floor(((1 - Math.log(Math.tan(phi) + 1 / Math.cos(phi)) / Math.PI) / 2) * scale);
    const drape = drapeOf({ z: zoom, x: Math.floor(column / TILE_PX), y: Math.floor(row / TILE_PX) }, mosaicHeight);
    const pixel = (row % TILE_PX) * TILE_PX + (column % TILE_PX);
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
  // On the large window's west edge the wall is cleared at this coarse zoom, and its inside shows.
  assert.equal(showsAt(wide.west, 46.5), false);
  assert.equal(showsAt(wide.west + 0.005, 46.5), false);
  assert.equal(showsAt(wide.west + 0.3, 46.5), true);
  // The tiny window covers less than a texel of these zooms, so it shows as draped.
  assert.equal(showsAt((island.west + island.east) / 2, (island.south + island.north) / 2), true);
});
