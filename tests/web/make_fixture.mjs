/*
Cut the committed EuroDEM decoder fixture from the cached alps_dem.tif (run by hand: node make_fixture.mjs).
It writes the file's header bytes, the raw LZW strips of a few rows that cross a no-data edge, and the same strips re-wrapped as a standalone TIFF so geotiff.js can decode them independently of our reader.
*/
import { DEM, HEADER_BYTES, readHeader, stripSpan } from "../../docs/js/eurodem.mjs";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { open } from "node:fs/promises";
import { DEM_FILE, LOCAL_HF } from "./e2e/routes.mjs";
import { pathToFileURL } from "node:url";
import process from "node:process";

/**
 * @typedef {[number, number, number, number]} Box west, south, east, north
 * @typedef {[string, string, string, number, number, Box, number, number]} IndexRow one row of index.json
 * @typedef {{ tag: number, type: number, count: number, value: number | null }} IfdEntry one TIFF directory entry
 */

const ROW0 = 10_000;
const ROW1 = 10_012;
const COL0 = 2650;
const COL1 = 2760;
const ROWS = { row0: ROW0, row1: ROW1, col0: COL0, col1: COL1 };
const JSON_INDENT = 4;
const out = new URL("fixtures/dem/", import.meta.url);
mkdirSync(out, { recursive: true });

/**
 * One element of a typed array, which must exist.
 * @param {Float64Array} values - the array
 * @param {number} index - the element's index
 * @returns {number} the element
 * @throws {Error} when the index lies outside the array
 */
const at = (values, index) => {
  const value = values[index];
  if (value === undefined) {
    throw new Error(`no element ${String(index)}`);
  } else if (value !== undefined) {
    return value;
  } else {
    throw new Error("unreachable: an element exists or not");
  }
};

/**
 * A value as indented JSON with a final newline, the layout of every committed JSON fixture.
 * @param {unknown} value - the value to write
 * @returns {string} the file content
 */
const pretty = (value) => `${JSON.stringify(value, null, JSON_INDENT)}\n`;

const dem = await open(DEM_FILE, "r");

/**
 * The bytes [start, end) of the cached DEM file.
 * @param {number} start - first byte
 * @param {number} end - byte after the last one
 * @returns {Promise<Uint8Array>} the bytes
 */
const read = async (start, end) => {
  const buffer = new Uint8Array(end - start);
  const { bytesRead } = await dem.read(buffer, 0, buffer.length, start);
  if (bytesRead !== buffer.length) {
    throw new Error(`read ${String(bytesRead)} of the ${String(buffer.length)} bytes at ${String(start)}`);
  } else if (bytesRead === buffer.length) {
    return buffer;
  } else {
    throw new Error("unreachable: every byte is read or not");
  }
};
const head = await read(0, HEADER_BYTES);
const header =
  /** @type {{ offsets: Float64Array, counts: Float64Array }} */
  (await readHeader({ head, fetchRange: read }));
const headerEnd = at(header.offsets, 0);
const span =
  /** @type {[number, number]} */
  (stripSpan(header, ROWS));
const [start, end] = span;
const strips = await read(start, end);
await dem.close();
writeFileSync(new URL("header.bin", out), head.subarray(0, headerEnd));
writeFileSync(new URL("strips.bin", out), strips);
writeFileSync(new URL("window.json", out), pretty({ ...ROWS, blobStart: start }));

/*
Standalone TIFF: same width, compression and sample format, one strip per fixture row.
*/
const rowCount = ROWS.row1 - ROWS.row0;
const SHORT = 3;
const LONG = 4;
const IMAGE_WIDTH = 256;
const IMAGE_LENGTH = 257;
const BITS_PER_SAMPLE = 258;
const COMPRESSION = 259;
const PHOTOMETRIC = 262;
const STRIP_OFFSETS = 273;
const SAMPLES_PER_PIXEL = 277;
const ROWS_PER_STRIP = 278;
const STRIP_BYTE_COUNTS = 279;
const PLANAR_CONFIGURATION = 284;
const PREDICTOR = 317;
const SAMPLE_FORMAT = 339;
const BLACK_IS_ZERO = 1;
const CHUNKY = 1;
const LITTLE_ENDIAN = 0x49_49;
const TIFF_MAGIC = 42;
const MAGIC_AT = 2;
const IFD_POINTER_AT = 4;
const IFD_AT = 8;
const COUNT_BYTES = 2;
const ENTRY_BYTES = 12;
const NEXT_IFD_BYTES = 4;
const TYPE_AT = 2;
const COUNT_AT = 4;
const VALUE_AT = 8;
const LONG_BYTES = 4;
/** @type {IfdEntry[]} */
const tags = [
  { tag: IMAGE_WIDTH, type: SHORT, count: 1, value: DEM.width },
  { tag: IMAGE_LENGTH, type: SHORT, count: 1, value: rowCount },
  { tag: BITS_PER_SAMPLE, type: SHORT, count: 1, value: DEM.bits },
  { tag: COMPRESSION, type: SHORT, count: 1, value: DEM.compression },
  { tag: PHOTOMETRIC, type: SHORT, count: 1, value: BLACK_IS_ZERO },
  { tag: STRIP_OFFSETS, type: LONG, count: rowCount, value: null },
  { tag: SAMPLES_PER_PIXEL, type: SHORT, count: 1, value: 1 },
  { tag: ROWS_PER_STRIP, type: SHORT, count: 1, value: 1 },
  { tag: STRIP_BYTE_COUNTS, type: LONG, count: rowCount, value: null },
  { tag: PLANAR_CONFIGURATION, type: SHORT, count: 1, value: CHUNKY },
  { tag: PREDICTOR, type: SHORT, count: 1, value: DEM.predictor },
  { tag: SAMPLE_FORMAT, type: SHORT, count: 1, value: DEM.sampleFormat },
];
// The two strip tables follow the directory, the strips follow the tables.
const tablesAt = IFD_AT + COUNT_BYTES + ENTRY_BYTES * tags.length + NEXT_IFD_BYTES;
const countsAt = tablesAt + LONG_BYTES * rowCount;
const dataAt = countsAt + LONG_BYTES * rowCount;
const TABLES = new Map([
  [STRIP_OFFSETS, tablesAt],
  [STRIP_BYTE_COUNTS, countsAt],
]);

/**
 * The position of a strip table, which an entry without a value must be.
 * @param {number} tag - the entry's tag
 * @returns {number} the table's position
 * @throws {Error} when the tag is no strip table
 */
const tablePosition = (tag) => {
  const position = TABLES.get(tag);
  if (position === undefined) {
    throw new Error(`tag ${String(tag)} has no value`);
  } else if (position !== undefined) {
    return position;
  } else {
    throw new Error("unreachable: a tag is a strip table or not");
  }
};

/**
 * The value an entry stores: its own, or for a strip table the table's position.
 * @param {IfdEntry} entry - the directory entry
 * @returns {number} the stored value
 * @throws {Error} when an entry without a value is no strip table
 */
const entryValue = ({ tag, value }) => {
  if (value !== null) {
    return value;
  } else if (value === null) {
    return tablePosition(tag);
  } else {
    throw new Error("unreachable: an entry has a value or not");
  }
};
const tiff = new Uint8Array(dataAt + strips.length);
const view = new DataView(tiff.buffer);
view.setUint16(0, LITTLE_ENDIAN, true);
view.setUint16(MAGIC_AT, TIFF_MAGIC, true);
view.setUint32(IFD_POINTER_AT, IFD_AT, true);
view.setUint16(IFD_AT, tags.length, true);
for (const [index, entry] of tags.entries()) {
  const { tag, type, count } = entry;
  const entryAt = IFD_AT + COUNT_BYTES + ENTRY_BYTES * index;
  view.setUint16(entryAt, tag, true);
  view.setUint16(entryAt + TYPE_AT, type, true);
  view.setUint32(entryAt + COUNT_AT, count, true);
  const isShort = type === SHORT;
  const isLong = !isShort;
  if (isShort) {
    view.setUint16(entryAt + VALUE_AT, entryValue(entry), true);
  } else if (isLong) {
    view.setUint32(entryAt + VALUE_AT, entryValue(entry), true);
  } else {
    throw new Error("unreachable: an entry value is short or long");
  }
}
for (let row = ROWS.row0; row < ROWS.row1; row += 1) {
  const slot = LONG_BYTES * (row - ROWS.row0);
  view.setUint32(tablesAt + slot, dataAt + at(header.offsets, row) - start, true);
  view.setUint32(countsAt + slot, at(header.counts, row), true);
}
tiff.set(strips, dataAt);
writeFileSync(new URL("mini.tif", out), tiff);
process.stdout.write(
  `fixture: rows ${String(ROWS.row0)}-${String(ROWS.row1)}, ${String(strips.length)} strip bytes, header ${String(headerEnd)} bytes\n`,
);

/*
HF dataset fixture: two pairs of neighbouring resorts from the local data build, laid out exactly like the published dataset; the app loads only a resort's own area file.
*/
const HF_SOURCE = pathToFileURL(`${LOCAL_HF}/`);
const HF_OUT = new URL("fixtures/hf/", import.meta.url);
const AREA_SHARD_LENGTH = 2;
const AREAS = new Set([
  // Grünten (Rettenberg)
  "7b2a59ce0b8fe5294ef35d77fe24f11f7f09c797",
  // Adelharz- und Breitensteinlifte Kranzegg
  "25ee088e6dc7293a78ff6d3cbeef6526c5495df3",
  // Gletscher-Skigebiet Zugspitze
  "9e8a091097aeb5af7c87b5f53922e3db043a9849",
  // Skigebiet Ehrwalder Wettersteinbahnen
  "f0287cd7d10f61a4bdce90120aa9055593b0f55f",
]);

/**
 * One JSON file of the local data build.
 * @param {string} relative - path inside the dataset
 * @returns {unknown} the parsed content
 */
const readJson = (relative) => JSON.parse(readFileSync(new URL(relative, HF_SOURCE), "utf8"));

/**
 * Write one file of the HF fixture, creating its folder.
 * @param {string} relative - path inside the dataset
 * @param {string} data - the file content
 */
const put = (relative, data) => {
  const target = new URL(relative, HF_OUT);
  mkdirSync(new URL(".", target), { recursive: true });
  writeFileSync(target, data);
};

/**
 * The index rows of the fixture areas, every one of which the local build must hold.
 * @returns {IndexRow[]} the rows
 * @throws {Error} when the index lacks a fixture area
 */
const fixtureRows = () => {
  const found = /** @type {IndexRow[]} */ (readJson("index.json")).filter((row) => AREAS.has(row[0]));
  if (found.length !== AREAS.size) {
    throw new Error(`index.json holds ${String(found.length)} of the ${String(AREAS.size)} fixture areas`);
  } else if (found.length === AREAS.size) {
    return found;
  } else {
    throw new Error("unreachable: the index holds every fixture area or not");
  }
};

const rows = fixtureRows();
const version = /** @type {Record<string, unknown>} */ (readJson("version.json"));
put("version.json", pretty({ ...version, n_areas: rows.length }));
put("index.json", pretty(rows));
for (const id of AREAS) {
  const relative = `areas/${id.slice(0, AREA_SHARD_LENGTH)}/${id}.geojson`;
  put(relative, pretty(readJson(relative)));
}
process.stdout.write(`HF fixture: ${String(rows.length)} areas\n`);
