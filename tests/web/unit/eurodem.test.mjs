// The browser EuroDEM reader against geotiff.js, an independent TIFF decoder, on strips cut from the real file.
import {
  COVERAGE,
  DEM,
  EDGE_STEP_CELLS,
  cellRange,
  copyHeldRows,
  decodeWindow,
  grownMosaic,
  lzwDecode,
  mergeRects,
  readHeader,
  rowsToLoad,
  sampleMosaic,
  sameRect,
  sampledBox,
  terrainEdges,
  unionRects,
  windowBounds,
  withinCoverage,
} from "../../../docs/js/eurodem.mjs";
import assert from "node:assert/strict";
import { fromArrayBuffer } from "geotiff";
import { readFileSync } from "node:fs";
import { test } from "node:test";

/**
 * @typedef {object} FixtureWindow
 * @property {number} row0 - first fixture row
 * @property {number} row1 - end of the fixture rows (exclusive)
 * @property {number} col0 - first fixture column
 * @property {number} col1 - end of the fixture columns (exclusive)
 * @property {number} blobStart - file offset of the first fixture strip byte
 */

const directory = new URL("../fixtures/dem/", import.meta.url);

/**
 * Bytes of one fixture file.
 * @param {string} name - file name inside the DEM fixture folder
 * @returns {Uint8Array} the file's bytes
 */
const bytes = (name) => new Uint8Array(readFileSync(new URL(name, directory)));

/**
 * The value at one index, which the fixture guarantees exists.
 * @param {ArrayLike<number>} values - the array
 * @param {number} index - the index
 * @returns {number} the value
 * @throws {Error} when the index lies outside the array
 */
const valueAt = (values, index) => {
  const value = values[index];
  if (value === undefined) {
    throw new Error(`no value at index ${String(index)}`);
  } else if (value !== undefined) {
    return value;
  } else {
    throw new Error("unreachable: a value exists or not");
  }
};

/**
 * Parse one JSON fixture file; its shape is cast where it is read.
 * @param {URL} url - the file
 * @returns {unknown} the parsed value
 */
const readJson = (url) => JSON.parse(readFileSync(url, "utf8"));

const fixture =
  /**
   * @type {FixtureWindow}
   */
  (readJson(new URL("window.json", directory)));
const headerBytes = bytes("header.bin");
const strips = bytes("strips.bin");
const header = await readHeader({
  head: headerBytes,
  fetchRange: async () => {
    await Promise.resolve();
    assert.fail("header needs no second range");
  },
});

/**
 * The fixture rows as geotiff.js decodes them from the standalone TIFF.
 * @returns {Promise<ArrayLike<number> & { subarray: (begin: number, end: number) => ArrayLike<number> }>} the band
 * @throws {Error} when the standalone TIFF has no band
 */
const reference = async () => {
  const mini = readFileSync(new URL("mini.tif", directory));
  const tiff = await fromArrayBuffer(mini.buffer.slice(mini.byteOffset, mini.byteOffset + mini.byteLength));
  const image = await tiff.getImage();
  const rasters = await image.readRasters();
  const [band] = rasters;
  if (band === undefined || typeof band === "number") {
    throw new Error("the standalone TIFF has no band");
  } else if (band !== undefined && typeof band !== "number") {
    return band;
  } else {
    throw new Error("unreachable: the standalone TIFF has a band or not");
  }
};

/**
 * Compare a decoded window with the reference band, cell by cell.
 * @param {Float32Array} values - the decoded window, row-major
 * @param {ArrayLike<number>} band - the reference rows of the whole DEM width
 * @param {{ col0: number, col1: number }} range - the cropped columns
 * @returns {number} the number of no-data cells, which must be NaN
 */
const countMatchingNoData = (values, band, range) => {
  const cols = range.col1 - range.col0;
  let nan = 0;
  for (const [cell, value] of values.entries()) {
    const want = valueAt(band, Math.floor(cell / cols) * DEM.width + range.col0 + (cell % cols));
    const isNodata = want === DEM.nodata;
    const isHeight = !isNodata;
    if (isNodata) {
      assert.ok(Number.isNaN(value));
      nan += 1;
    } else if (isHeight) {
      assert.equal(value, want);
    } else {
      throw new Error("unreachable: a cell holds no data or a height");
    }
  }
  return nan;
};

/**
 * Longitude and latitude of one cell centre of the DEM grid.
 * @param {number} row - grid row
 * @param {number} col - grid column
 * @returns {[number, number]} the cell centre
 */
const centre = (row, col) => {
  const lon = (DEM.tieX + DEM.cellArcsec * (col + 0.5)) / 3600;
  const lat = (DEM.tieY - DEM.cellArcsec * (row + 0.5)) / 3600;
  return [lon, lat];
};

await test("the header matches the documented facts and its strips are contiguous", () => {
  assert.equal(header.offsets.length, DEM.height);
  assert.equal(header.offsets[0], headerBytes.length);
});

await test("LZW decoding of every fixture strip is bit-exact against geotiff.js", async () => {
  const band = await reference();
  for (let row = fixture.row0; row < fixture.row1; row += 1) {
    const at = valueAt(header.offsets, row) - fixture.blobStart;
    const raw = lzwDecode(strips.subarray(at, at + valueAt(header.counts, row)), 2 * DEM.width);
    const ours = new Int16Array(raw.buffer, raw.byteOffset, DEM.width);
    const theirs = band.subarray((row - fixture.row0) * DEM.width, (row - fixture.row0 + 1) * DEM.width);
    assert.deepEqual(ours, theirs, `row ${String(row)}`);
  }
});

await test("a decoded window crops the columns and turns exactly the no-data cells into NaN", async () => {
  const band = await reference();
  const range = { row0: fixture.row0, row1: fixture.row1, col0: fixture.col0, col1: fixture.col1 };
  const values = decodeWindow({ header, range, blob: strips, blobStart: fixture.blobStart });
  const nan = countMatchingNoData(values, band, range);
  assert.ok(nan > 0 && nan < values.length, "the fixture crosses a no-data edge");
});

await test("a corrupt strip and a truncated strip throw instead of returning data", () => {
  const at = valueAt(header.offsets, fixture.row0) - fixture.blobStart;
  const strip = strips.slice(at, at + valueAt(header.counts, fixture.row0));
  assert.throws(() => lzwDecode(strip.subarray(0, Math.floor(strip.length / 2)), 2 * DEM.width));
  const corrupt = strip.slice();
  corrupt.fill(0xff, 4, 40);
  assert.throws(() => lzwDecode(corrupt, 2 * DEM.width));
});

await test("a complete strip that decodes to more or fewer bytes than its row holds throws", () => {
  // Regression: only a short strip was rejected; an oversized one was silently cropped to the row.
  const at = valueAt(header.offsets, fixture.row0) - fixture.blobStart;
  const strip = strips.slice(at, at + valueAt(header.counts, fixture.row0));
  const row = 2 * DEM.width;
  assert.equal(lzwDecode(strip, row).length, row);
  assert.throws(() => lzwDecode(strip, row - 2), /decodes to \d+ bytes, expected/v);
  assert.throws(() => lzwDecode(strip, row + 2), /decodes to \d+ bytes, expected/v);
});

await test("a header with another grid is a broken contract", async () => {
  const broken = headerBytes.slice();
  const view = new DataView(broken.buffer);
  const entries = view.getUint16(8, true);
  for (let entry = 0; entry < entries; entry += 1) {
    if (view.getUint16(10 + 12 * entry, true) === 256) {
      view.setUint16(18 + 12 * entry, DEM.width - 1, true);
    } else if (view.getUint16(10 + 12 * entry, true) !== 256) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
  }
  await assert.rejects(
    readHeader({
      head: broken,
      fetchRange: async () => {
        await Promise.resolve();
        return new Uint8Array();
      },
    }),
    /width/u,
  );
});

await test("cell ranges and window bounds follow the DEM grid", () => {
  const range = cellRange({ west: 10.3, south: 47.55, east: 10.35, north: 47.6 });
  const meta = { row0: range.row0, col0: range.col0, rows: range.row1 - range.row0, cols: range.col1 - range.col0 };
  const bounds = windowBounds(meta);
  assert.ok(bounds.west <= 10.3 && bounds.east >= 10.35 && bounds.south <= 47.55 && bounds.north >= 47.6);
  assert.ok(COVERAGE.west < 4.5 && COVERAGE.east > 16.99 && COVERAGE.south < 42.76 && COVERAGE.north > 48.5);
  assert.throws(() => cellRange({ west: 20, south: 50, east: 21, north: 51 }));
});

await test("a box that is not finite or reaches beyond the coverage is refused, never clamped to the whole file", () => {
  // Regression: an absurd box from a design file became the whole 300 MB file and a 931 MB window.
  assert.throws(() => cellRange({ west: -1e300, south: -1e300, east: 1e300, north: 1e300 }), /inside the coverage/u);
  assert.throws(() => cellRange({ west: NaN, south: 47, east: 10, north: 47.1 }), /inside the coverage/u);
  assert.throws(
    () => cellRange({ west: COVERAGE.west - 0.01, south: 47, east: 10, north: 47.1 }),
    /inside the coverage/u,
  );
  assert.throws(() => cellRange({ west: 10.2, south: 47, east: 10.1, north: 47.1 }), /inside the coverage/u);
  // Regression: an infinite box was clipped into the finite coverage before anything refused it.
  assert.throws(() => withinCoverage({ west: -Infinity, south: 47, east: 10, north: 47.1 }), /finite ordered/u);
  assert.throws(() => withinCoverage({ west: 10, south: 47, east: Infinity, north: 47.1 }), /finite ordered/u);
  assert.throws(() => withinCoverage({ west: 10.2, south: 47, east: 10.1, north: 47.1 }), /finite ordered/u);
  // A window padded beyond the edge of the coverage ends at the edge, where the file's cells end.
  const edge = withinCoverage({ west: COVERAGE.west - 0.05, south: 45, east: COVERAGE.west + 0.1, north: 45.1 });
  assert.equal(edge.west, COVERAGE.west);
  assert.equal(cellRange(edge).col0, 0);
});

await test("bilinear sampling hits cell values at cell centres and is NaN outside the window", () => {
  const meta = { row0: 100, col0: 200, rows: 2, cols: 2 };
  const win = { meta, values: Float32Array.from([1, 2, 3, 4]) };
  assert.equal(sampleMosaic([win], ...centre(100, 200)), 1);
  const middle = centre(100.5, 200.5);
  assert.ok(Math.abs(sampleMosaic([win], ...middle) - 2.5) < 1e-6);
  const outside = centre(99, 200);
  assert.ok(Number.isNaN(sampleMosaic([win], ...outside)));
});

await test("the sampled box holds exactly the points where a window has an elevation", () => {
  const meta = { row0: 100, col0: 200, rows: 3, cols: 4 };
  const win = { meta, values: Float32Array.from({ length: 12 }, (_, k) => k) };
  const box = sampledBox(windowBounds(meta));
  const inset = 1e-9;
  const lat = (box.south + box.north) / 2;
  const lon = (box.west + box.east) / 2;
  /** @type {[number, number][]} */
  const within = [
    [box.west + inset, lat],
    [box.east - inset, lat],
    [lon, box.south + inset],
    [lon, box.north - inset],
  ];
  /** @type {[number, number][]} */
  const beyond = [
    [box.west - inset, lat],
    [box.east + inset, lat],
    [lon, box.south - inset],
    [lon, box.north + inset],
  ];
  for (const [x, y] of within) {
    assert.ok(Number.isFinite(sampleMosaic([win], x, y)));
  }
  for (const [x, y] of beyond) {
    assert.ok(Number.isNaN(sampleMosaic([win], x, y)));
  }
});

/**
 * The cells of rectangles together.
 * @param {{rows: number, cols: number}[]} rects - the rectangles
 * @returns {number} their cells
 */
const cells = (rects) => rects.reduce((sum, rect) => sum + rect.rows * rect.cols, 0);

await test("rectangles merge only where their bounding rectangle costs no memory, and every cell is held once", () => {
  const north = { row0: 100, col0: 100, rows: 50, cols: 50 };
  // A rectangle along a whole side merges: the bounding rectangle holds exactly their cells.
  const below = { row0: 150, col0: 100, rows: 20, cols: 50 };
  // A rectangle that meets the merged one only after the first merge joins it too.
  const chained = { row0: 170, col0: 100, rows: 5, cols: 50 };
  assert.deepEqual(mergeRects([north, below, chained]), [{ row0: 100, col0: 100, rows: 75, cols: 50 }]);
  // Regression: rectangles touching at a corner or along part of a side merged into their bounding rectangle, which loads cells neither holds.
  const corner = { row0: 150, col0: 150, rows: 10, cols: 10 };
  const partial = { row0: 150, col0: 120, rows: 20, cols: 10 };
  assert.deepEqual(mergeRects([corner, north]), [north, corner]);
  assert.deepEqual(mergeRects([partial, north]), [north, partial]);
  // An overlapping rectangle whose bounding rectangle costs memory adds only its cells outside the one it overlaps.
  const overlapping = { row0: 140, col0: 140, rows: 30, cols: 30 };
  const split = mergeRects([north, overlapping]);
  assert.deepEqual(split, [
    north,
    { row0: 140, col0: 150, rows: 10, cols: 20 },
    { row0: 150, col0: 140, rows: 20, cols: 30 },
  ]);
  assert.equal(cells(split), 50 * 50 + 30 * 30 - 10 * 10);
  assert.deepEqual(mergeRects([north, { row0: 110, col0: 110, rows: 5, cols: 5 }]), [north]);
  assert.deepEqual(mergeRects([north, north]), [north]);
});

await test("the mosaic samples across touching rectangles as one surface", () => {
  // Two rectangles side by side along part of a side: sampling between their cell centres reads cells of both.
  const westHalf = { meta: { row0: 100, col0: 200, rows: 2, cols: 2 }, values: Float32Array.from([1, 2, 3, 4]) };
  const eastHalf = { meta: { row0: 100, col0: 202, rows: 3, cols: 2 }, values: Float32Array.from([5, 6, 7, 8, 9, 10]) };
  assert.equal(sampleMosaic([westHalf, eastHalf], ...centre(100, 201.5)), 3.5);
  assert.ok(Number.isNaN(sampleMosaic([westHalf, eastHalf], ...centre(101.5, 201.5))));
});

await test("a grown rectangle copies the rows it held and loads only the others, one run per gap", () => {
  const held = {
    meta: { row0: 10, col0: 20, rows: 3, cols: 4 },
    values: Float32Array.from({ length: 12 }, (_, k) => k),
  };
  // Grown north by two rows: those two rows are one run, the three held rows are copied.
  const northward = { row0: 8, col0: 20, rows: 5, cols: 4 };
  assert.deepEqual(rowsToLoad(northward, [held]), [[8, 10]]);
  const target = { meta: northward, values: new Float32Array(20).fill(-1) };
  copyHeldRows(target, [held]);
  assert.deepEqual([...target.values.subarray(8)], [...held.values]);
  assert.deepEqual(
    [...target.values.subarray(0, 8)],
    Array.from({ length: 8 }, () => -1),
  );
  // Grown east: no held rectangle holds a whole row of it, so every row is loaded again in one run.
  assert.deepEqual(rowsToLoad({ row0: 10, col0: 20, rows: 3, cols: 6 }, [held]), [[10, 13]]);
  // A narrower rectangle inside the held one copies all of its cells.
  const inner = { meta: { row0: 11, col0: 21, rows: 2, cols: 2 }, values: new Float32Array(4) };
  assert.deepEqual(rowsToLoad(inner.meta, [held]), []);
  copyHeldRows(inner, [held]);
  assert.deepEqual([...inner.values], [5, 6, 9, 10]);
});

await test("the mosaic samples each rectangle and is NaN between them", () => {
  const first = { meta: { row0: 100, col0: 200, rows: 2, cols: 2 }, values: Float32Array.from([1, 2, 3, 4]) };
  const second = { meta: { row0: 300, col0: 400, rows: 2, cols: 2 }, values: Float32Array.from([5, 6, 7, 8]) };
  assert.equal(sampleMosaic([first, second], ...centre(100, 200)), 1);
  assert.equal(sampleMosaic([first, second], ...centre(300.5, 400.5)), 6.5);
  assert.ok(Number.isNaN(sampleMosaic([first, second], ...centre(200, 300))));
  assert.ok(Number.isNaN(sampleMosaic([], ...centre(100, 200))));
});

await test("the union of overlapping boxes holds exactly their cells in few rectangles, an L shape no empty corner", () => {
  // Regression: a design's line boxes joined into their bounding rectangle and so loaded the empty corner of an L.
  const arm = { row0: 100, col0: 100, rows: 20, cols: 200 };
  const leg = { row0: 110, col0: 100, rows: 190, cols: 20 };
  const inside = { row0: 150, col0: 102, rows: 10, cols: 10 };
  const union = unionRects([arm, leg, inside]);
  assert.deepEqual(union, [
    { row0: 100, col0: 100, rows: 20, cols: 200 },
    { row0: 120, col0: 100, rows: 180, cols: 20 },
  ]);
  assert.deepEqual(mergeRects(union), union);
  // Many overlapping boxes along one chain: every cell of the union once, and no other cell.
  const chain = Array.from({ length: 40 }, (_, k) => ({ row0: 1000 + 3 * k, col0: 1000 + 2 * k, rows: 30, cols: 25 }));
  /**
   * Every cell of some rectangles, as row:column keys.
   * @param {readonly import("../../../docs/js/eurodem.mjs").WindowMeta[]} rects - the rectangles
   * @returns {string[]} the keys, once per rectangle holding the cell
   */
  const cellKeys = (rects) =>
    rects.flatMap((rect) =>
      Array.from({ length: rect.rows * rect.cols }, (_, k) => {
        const row = rect.row0 + Math.floor(k / rect.cols);
        const column = rect.col0 + (k % rect.cols);
        return `${String(row)}:${String(column)}`;
      }),
    );
  const pieces = unionRects(chain);
  const held = cellKeys(pieces);
  assert.equal(new Set(held).size, held.length);
  assert.deepEqual(new Set(held), new Set(cellKeys(chain)));
});

await test("a side whose next range another rectangle holds whole is a seam, no edge", () => {
  // Regression: the e2e loader clicked such a seam between two touching rectangles forever, since it grew nothing.
  const upper = { row0: 1000, col0: 1000, rows: 100, cols: 100 };
  const lower = { row0: 1100, col0: 950, rows: 200, cols: 250 };
  const mosaic = mergeRects([upper, lower]);
  assert.equal(mosaic.length, 2);
  const sides = terrainEdges(mosaic)
    .filter((edge) => sameRect(edge.rect, upper))
    .map((edge) => edge.side);
  assert.deepEqual(sides, ["north", "west", "east"]);
  // Regression: the lower rectangle's whole north side was an edge, the seam under the upper one included.
  const lowerNorth = terrainEdges(mosaic).filter((edge) => sameRect(edge.rect, lower) && edge.side === "north");
  const centres = sampledBox(windowBounds(lower));
  const westOfUpper = sampledBox(windowBounds({ ...lower, cols: 50 }));
  const eastOfUpper = sampledBox(windowBounds({ ...lower, col0: 1100, cols: 100 }));
  assert.deepEqual(
    lowerNorth.map((edge) => edge.line),
    [
      [
        [centres.west, centres.north],
        [westOfUpper.east, centres.north],
      ],
      [
        [eastOfUpper.west, centres.north],
        [centres.east, centres.north],
      ],
    ],
  );
});

await test("a side another rectangle touches over its whole length is no edge, and one open cell of a side is one", () => {
  const rect = { row0: 2000, col0: 2000, rows: 50, cols: 50 };
  const wide = { row0: 1900, col0: 1990, rows: 100, cols: 70 };
  const sides = terrainEdges(mergeRects([rect, wide]))
    .filter((edge) => sameRect(edge.rect, rect))
    .map((edge) => edge.side);
  assert.deepEqual(sides, ["south", "west", "east"]);
  const narrow = { row0: 1900, col0: 2001, rows: 100, cols: 49 };
  const open = terrainEdges(mergeRects([rect, narrow])).filter(
    (edge) => sameRect(edge.rect, rect) && edge.side === "north",
  );
  const cell = sampledBox(windowBounds({ ...rect, cols: 1 }));
  assert.deepEqual(
    open.map((edge) => edge.line),
    [
      [
        [cell.west, cell.north],
        [cell.east, cell.north],
      ],
    ],
  );
});

await test("a click on an edge adds the resort margin beyond it in whole strips as a rectangle of its own, and the coverage edge has none", () => {
  // The resort margin of 0.05 degrees in 2 arcsecond strips.
  assert.equal(EDGE_STEP_CELLS, 90);
  const rect = { row0: 500, col0: 600, rows: 100, cols: 200 };
  const other = { row0: 320, col0: 600, rows: 100, cols: 10 };
  const mosaic = mergeRects([rect, other]);
  assert.equal(mosaic.length, 2);
  // Regression: a click east or west grew the clicked rectangle, so every one of its rows was loaded again; the new range is a rectangle of its own and the loaded ones stay as they are.
  assert.deepEqual(grownMosaic(mosaic, rect, "south"), [other, rect, { row0: 600, col0: 600, rows: 90, cols: 200 }]);
  assert.deepEqual(grownMosaic(mosaic, rect, "east"), [other, rect, { row0: 500, col0: 800, rows: 100, cols: 90 }]);
  assert.deepEqual(grownMosaic(mosaic, rect, "west"), [other, { row0: 500, col0: 510, rows: 100, cols: 90 }, rect]);
  // The range north overlaps the other rectangle, so it adds only its cells outside the other.
  assert.deepEqual(grownMosaic(mosaic, rect, "north"), [
    other,
    { row0: 410, col0: 610, rows: 10, cols: 190 },
    { row0: 420, col0: 600, rows: 80, cols: 200 },
    rect,
  ]);
  // Only the new range downloads: every row of the clicked rectangle is held whole.
  const held = mosaic.map((meta) => ({ meta, values: new Float32Array(meta.rows * meta.cols) }));
  assert.deepEqual(
    grownMosaic(mosaic, rect, "east")
      .filter((piece) => mosaic.every((loaded) => !sameRect(loaded, piece)))
      .flatMap((piece) => rowsToLoad(piece, held)),
    [[500, 600]],
  );
  assert.throws(() => grownMosaic(mosaic, { ...rect, rows: 1 }, "north"), /no edge/u);
  const corner = { row0: 0, col0: 0, rows: 10, cols: 10 };
  assert.deepEqual(
    terrainEdges([corner]).map((edge) => edge.side),
    ["south", "east"],
  );
  assert.throws(() => grownMosaic([corner], corner, "north"), /no edge/u);
  const last = { row0: DEM.height - 10, col0: DEM.width - 10, rows: 10, cols: 10 };
  assert.deepEqual(grownMosaic([last], last, "west"), [{ ...last, col0: DEM.width - 100, cols: 90 }, last]);
  assert.deepEqual(
    terrainEdges([last]).map((edge) => edge.side),
    ["north", "west"],
  );
  // Each edge lies on the outermost cell centres of its side.
  const box = sampledBox(windowBounds(rect));
  assert.deepEqual(
    terrainEdges([rect])
      .filter((edge) => edge.side === "north")
      .map((edge) => edge.line),
    [
      [
        [box.west, box.north],
        [box.east, box.north],
      ],
    ],
  );
});
