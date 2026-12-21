// The browser EuroDEM reader against geotiff.js, an independent TIFF decoder, on strips cut from the real file.
import {
  COVERAGE,
  DEM,
  cellRange,
  decodeWindow,
  lzwDecode,
  readHeader,
  sampleWindow,
  sampledBox,
  windowBounds,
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
  }
  return value;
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
  }
  return band;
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
    if (want === DEM.nodata) {
      assert.ok(Number.isNaN(value));
      nan += 1;
    } else {
      assert.equal(value, want);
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

await test("bilinear sampling hits cell values at cell centres and is NaN outside the window", () => {
  const meta = { row0: 100, col0: 200, rows: 2, cols: 2 };
  const win = { meta, values: Float32Array.from([1, 2, 3, 4]) };
  assert.equal(sampleWindow(win, ...centre(100, 200)), 1);
  const middle = centre(100.5, 200.5);
  assert.ok(Math.abs(sampleWindow(win, ...middle) - 2.5) < 1e-6);
  const outside = centre(99, 200);
  assert.ok(Number.isNaN(sampleWindow(win, ...outside)));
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
    assert.ok(Number.isFinite(sampleWindow(win, x, y)));
  }
  for (const [x, y] of beyond) {
    assert.ok(Number.isNaN(sampleWindow(win, x, y)));
  }
});
