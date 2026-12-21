/*
Reader of the published EuroDEM file alps_dem.tif: IFD check, strip tables, TIFF-LZW decoding and window crop.
Pure functions without DOM access, so the terrain worker and node --test both import them.
*/
import { numberAt } from "./strict.mjs";

const probe = new Uint8Array([1, 0]);
if (new Uint16Array(probe.buffer, probe.byteOffset, 1)[0] !== 1) {
  throw new Error("EuroDEM reader needs a little-endian platform");
}

// Documented facts of the file; any deviation is a broken contract.
export const DEM = Object.freeze({
  width: 22_501,
  height: 10_351,
  cellArcsec: 2,
  tieX: 16_198.148893600155,
  tieY: 174_601.84721960023,
  nodata: 32_767,
  compression: 5,
  bits: 16,
  sampleFormat: 2,
  predictor: 1,
});
const ARCSEC_PER_DEGREE = 3600;
const BITS_PER_BYTE = 8;

export const COVERAGE = Object.freeze({
  west: DEM.tieX / ARCSEC_PER_DEGREE,
  south: (DEM.tieY - DEM.height * DEM.cellArcsec) / ARCSEC_PER_DEGREE,
  east: (DEM.tieX + DEM.width * DEM.cellArcsec) / ARCSEC_PER_DEGREE,
  north: DEM.tieY / ARCSEC_PER_DEGREE,
});

// The first chunk holds the IFD and, for this file, both strip tables; a later table costs one more range.
export const HEADER_BYTES = 131_072;

// A sample's bytes, and the offset of a cell centre from its cell's corner.
const SAMPLE_BYTES = DEM.bits / BITS_PER_BYTE;
const CELL_CENTRE = 0.5;
// Bilinear sampling needs the cell after the last centre, and the range is half-open.
const BILINEAR_SPAN = 2;

/**
 * The cell range of a window, half-open in rows and columns.
 * @typedef {object} CellRange
 * @property {number} row0 - first row
 * @property {number} row1 - row after the last
 * @property {number} col0 - first column
 * @property {number} col1 - column after the last
 */
/**
 * The position and size of a loaded window in cells.
 * @typedef {object} WindowMeta
 * @property {number} row0 - first row
 * @property {number} col0 - first column
 * @property {number} rows - number of rows
 * @property {number} cols - number of columns
 */
/**
 * A loaded terrain window.
 * @typedef {object} DemWindow
 * @property {WindowMeta} meta - its cells
 * @property {Float32Array} values - row-major elevations, NaN at no-data
 * @property {import("./protocol.mjs").Box} bounds - its geographic bounds (cell edges)
 */
/**
 * The strip tables of the file, one strip per row.
 * @typedef {object} DemHeader
 * @property {Float64Array} offsets - file offset of each strip
 * @property {Float64Array} counts - byte count of each strip
 */

/**
 * Fractional cell coordinates (column, row) of a point, measured from the grid's corner.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {[number, number]} column and row
 */
export const toCell = (lon, lat) => [
  (ARCSEC_PER_DEGREE * lon - DEM.tieX) / DEM.cellArcsec,
  (DEM.tieY - ARCSEC_PER_DEGREE * lat) / DEM.cellArcsec,
];

/**
 * Half-open cell range of the cell centres bilinear sampling inside the bbox needs. A box that is not finite or reaches beyond the coverage is a broken invariant, never clamped to the whole file.
 * @param {import("./protocol.mjs").Box} bbox - the box to cover
 * @returns {CellRange} the cell range
 * @throws {Error} when the box is not finite or not inside the coverage
 */
export const cellRange = (bbox) => {
  const isInside = isInsideCoverage(bbox);
  const isOutside = !isInside;
  if (isInside) {
    return insideRange(bbox);
  } else if (isOutside) {
    throw new Error(`DEM window ${JSON.stringify(bbox)} is no finite box inside the coverage`);
  } else {
    throw new Error("unreachable: a box lies inside the coverage or not");
  }
};

/**
 * Whether a box is finite, ordered and inside the coverage, the only boxes the file holds cells for.
 * @param {import("./protocol.mjs").Box} bbox - the box
 * @returns {boolean} true for such a box
 */
const isInsideCoverage = (bbox) =>
  [bbox.west, bbox.south, bbox.east, bbox.north].every((edge) => Number.isFinite(edge)) &&
  bbox.west <= bbox.east &&
  bbox.south <= bbox.north &&
  bbox.west >= COVERAGE.west &&
  bbox.east <= COVERAGE.east &&
  bbox.south >= COVERAGE.south &&
  bbox.north <= COVERAGE.north;

/**
 * The part of a box the DEM holds cells for: no terrain exists beyond the coverage, so a window that would reach past it ends at its edge.
 * @param {import("./protocol.mjs").Box} bbox - the box
 * @returns {import("./protocol.mjs").Box} the box within the coverage, which cellRange refuses when it is empty or not finite
 */
export const withinCoverage = (bbox) => ({
  west: Math.max(bbox.west, COVERAGE.west),
  south: Math.max(bbox.south, COVERAGE.south),
  east: Math.min(bbox.east, COVERAGE.east),
  north: Math.min(bbox.north, COVERAGE.north),
});

/**
 * The cell range of a box inside the coverage; only the support cell beyond the grid's edge, which bilinear sampling at the edge would read, is left out.
 * @param {import("./protocol.mjs").Box} bbox - a finite box inside the coverage
 * @returns {CellRange} the cell range
 */
const insideRange = (bbox) => {
  const [c0, r0] = toCell(bbox.west, bbox.north);
  const [c1, r1] = toCell(bbox.east, bbox.south);
  const row0 = Math.max(0, Math.floor(r0 - CELL_CENTRE));
  const col0 = Math.max(0, Math.floor(c0 - CELL_CENTRE));
  const row1 = Math.min(DEM.height, Math.floor(r1 - CELL_CENTRE) + BILINEAR_SPAN);
  const col1 = Math.min(DEM.width, Math.floor(c1 - CELL_CENTRE) + BILINEAR_SPAN);
  return { row0, row1, col0, col1 };
};

/**
 * Geographic bounds of a cell window (cell edges, not centres).
 * @param {WindowMeta} meta - the window's cells
 * @returns {import("./protocol.mjs").Box} its bounds
 */
export const windowBounds = (meta) => ({
  west: (DEM.tieX + DEM.cellArcsec * meta.col0) / ARCSEC_PER_DEGREE,
  south: (DEM.tieY - DEM.cellArcsec * (meta.row0 + meta.rows)) / ARCSEC_PER_DEGREE,
  east: (DEM.tieX + DEM.cellArcsec * (meta.col0 + meta.cols)) / ARCSEC_PER_DEGREE,
  north: (DEM.tieY - DEM.cellArcsec * meta.row0) / ARCSEC_PER_DEGREE,
});

/**
 * The box in which sampleWindow gives a window's elevation: the window's cell centres, half a cell inside its bounds.
 * @param {import("./protocol.mjs").Box} bounds - the window's bounds
 * @returns {import("./protocol.mjs").Box} the sampled box
 */
export const sampledBox = (bounds) => {
  const half = (CELL_CENTRE * DEM.cellArcsec) / ARCSEC_PER_DEGREE;
  return { west: bounds.west + half, south: bounds.south + half, east: bounds.east - half, north: bounds.north - half };
};

// The classic little-endian TIFF signature and the IFD entry layout.
const LITTLE_ENDIAN_MARK = 0x49_49;
const TIFF_VERSION = 42;
const VERSION_AT = 2;
const IFD_OFFSET_AT = 4;
const ENTRY_COUNT_BYTES = 2;
const ENTRY_BYTES = 12;
const ENTRY_TYPE_AT = 2;
const ENTRY_COUNT_AT = 4;
const ENTRY_VALUE_AT = 8;
// Values of at most this many bytes sit inside the entry itself.
const INLINE_BYTES = 4;

/**
 * One IFD entry: its TIFF type, value count and the byte position of its value field.
 * @typedef {object} IfdEntry
 * @property {number} type - TIFF field type
 * @property {number} count - number of values
 * @property {number} at - byte position of the value field
 */
/**
 * A supported TIFF field type: its value size and reader.
 * @typedef {object} TiffType
 * @property {number} size - bytes per value
 * @property {(view: DataView, at: number) => number} read - reads one value
 */

const SHORT_BYTES = 2;
const LONG_BYTES = 4;
const DOUBLE_BYTES = 8;
const TIFF_ASCII = 2;
const TIFF_SHORT = 3;
const TIFF_LONG = 4;
const TIFF_DOUBLE = 12;

/**
 * @type {ReadonlyMap<number, TiffType>}
 */
const TIFF_TYPES = new Map([
  [TIFF_ASCII, { size: 1, read: (view, at) => view.getUint8(at) }],
  [TIFF_SHORT, { size: SHORT_BYTES, read: (view, at) => view.getUint16(at, true) }],
  [TIFF_LONG, { size: LONG_BYTES, read: (view, at) => view.getUint32(at, true) }],
  [TIFF_DOUBLE, { size: DOUBLE_BYTES, read: (view, at) => view.getFloat64(at, true) }],
]);

/**
 * The supported TIFF type of an entry.
 * @param {IfdEntry} entry - the IFD entry
 * @returns {TiffType} its type
 * @throws {Error} when the type is not supported
 */
const tiffType = (entry) => {
  const type = TIFF_TYPES.get(entry.type);
  if (type === undefined) {
    throw new Error(`DEM header uses unsupported TIFF type ${String(entry.type)}`);
  }
  return type;
};

/**
 * The IFD entries by tag.
 * @param {DataView} view - the header bytes
 * @returns {Map<number, IfdEntry>} the entries
 * @throws {Error} when the file is not a little-endian classic TIFF
 */
const ifdEntries = (view) => {
  if (view.getUint16(0, true) !== LITTLE_ENDIAN_MARK || view.getUint16(VERSION_AT, true) !== TIFF_VERSION) {
    throw new Error("DEM is not a little-endian classic TIFF");
  }
  const offset = view.getUint32(IFD_OFFSET_AT, true);
  const count = view.getUint16(offset, true);
  /**
   * @type {Map<number, IfdEntry>}
   */
  const tags = new Map();
  for (let entry = 0; entry < count; entry += 1) {
    const at = offset + ENTRY_COUNT_BYTES + ENTRY_BYTES * entry;
    tags.set(view.getUint16(at, true), {
      type: view.getUint16(at + ENTRY_TYPE_AT, true),
      count: view.getUint32(at + ENTRY_COUNT_AT, true),
      at: at + ENTRY_VALUE_AT,
    });
  }
  return tags;
};

/**
 * Byte span [start, end) of a tag's values, inline (inside the entry) or at its offset.
 * @param {DataView} view - the header bytes
 * @param {IfdEntry} entry - the IFD entry
 * @returns {[number, number]} the byte span
 */
const valueSpan = (view, entry) => {
  const byteLength = tiffType(entry).size * entry.count;
  const start = byteLength <= INLINE_BYTES ? entry.at : view.getUint32(entry.at, true);
  return [start, start + byteLength];
};

/**
 * Every value of a tag.
 * @param {DataView} view - the header bytes
 * @param {IfdEntry} entry - the IFD entry
 * @returns {number[]} its values
 */
const readValues = (view, entry) => {
  const [start] = valueSpan(view, entry);
  const type = tiffType(entry);
  return Array.from({ length: entry.count }, (_unused, index) => type.read(view, start + type.size * index));
};

const TAG_WIDTH = 256;
const TAG_HEIGHT = 257;
const TAG_BITS = 258;
const TAG_COMPRESSION = 259;
const TAG_STRIP_OFFSETS = 273;
const TAG_ROWS_PER_STRIP = 278;
const TAG_STRIP_COUNTS = 279;
const TAG_PREDICTOR = 317;
const TAG_SAMPLE_FORMAT = 339;
const TAG_PIXEL_SCALE = 33_550;
const TAG_TIEPOINT = 33_922;
const TAG_NODATA = 42_113;
const REQUIRED_TAGS = [
  TAG_WIDTH,
  TAG_HEIGHT,
  TAG_BITS,
  TAG_COMPRESSION,
  TAG_STRIP_OFFSETS,
  TAG_ROWS_PER_STRIP,
  TAG_STRIP_COUNTS,
  TAG_PREDICTOR,
  TAG_SAMPLE_FORMAT,
  TAG_PIXEL_SCALE,
  TAG_TIEPOINT,
  TAG_NODATA,
];
// The model tiepoint holds (i, j, k, x, y, z); x and y are the grid corner.
const TIE_X_AT = 3;
const TIE_Y_AT = 4;

/**
 * The entry of a required tag.
 * @param {Map<number, IfdEntry>} tags - the IFD entries
 * @param {number} tag - the tag
 * @returns {IfdEntry} its entry
 * @throws {Error} when the header lacks the tag
 */
const tagEntry = (tags, tag) => {
  const entry = tags.get(tag);
  if (entry === undefined) {
    throw new Error(`DEM header lacks tag ${String(tag)}`);
  }
  return entry;
};

/**
 * The header bytes, extended by one more range when a strip table lies beyond them.
 * @param {object} args - the header
 * @param {Uint8Array} args.head - the first header bytes
 * @param {Map<number, IfdEntry>} args.tags - the IFD entries
 * @param {(start: number, end: number) => Promise<Uint8Array>} args.fetchRange - loads the bytes [start, end)
 * @returns {Promise<DataView>} a view of every header byte
 */
const headerView = async ({ head, tags, fetchRange }) => {
  const view = new DataView(head.buffer, head.byteOffset, head.byteLength);
  const end = Math.max(...REQUIRED_TAGS.map((tag) => valueSpan(view, tagEntry(tags, tag))[1]));
  if (end <= head.byteLength) {
    return view;
  }
  const more = await fetchRange(head.byteLength, end);
  const joined = new Uint8Array(end);
  joined.set(head);
  joined.set(more, head.byteLength);
  return new DataView(joined.buffer, joined.byteOffset, joined.byteLength);
};

/**
 * Assert the documented layout, grid and no-data value.
 * @param {DataView} view - the header bytes
 * @param {Map<number, IfdEntry>} tags - the IFD entries
 * @throws {Error} when the file differs from the documented one
 */
const checkFacts = (view, tags) => {
  /**
   * The first value of a tag.
   * @param {number} tag - the tag
   * @returns {number | undefined} its first value
   */
  const one = (tag) => readValues(view, tagEntry(tags, tag))[0];
  const facts = [
    ["width", one(TAG_WIDTH), DEM.width],
    ["height", one(TAG_HEIGHT), DEM.height],
    ["bits", one(TAG_BITS), DEM.bits],
    ["compression", one(TAG_COMPRESSION), DEM.compression],
    ["rows per strip", one(TAG_ROWS_PER_STRIP), 1],
    ["predictor", one(TAG_PREDICTOR), DEM.predictor],
    ["sample format", one(TAG_SAMPLE_FORMAT), DEM.sampleFormat],
  ];
  for (const [name, got, want] of facts) {
    if (got !== want) {
      throw new Error(`DEM ${String(name)} is ${String(got)}, documented ${String(want)}`);
    }
  }
  const [scaleX, scaleY] = readValues(view, tagEntry(tags, TAG_PIXEL_SCALE));
  const tie = readValues(view, tagEntry(tags, TAG_TIEPOINT));
  const [tieX, tieY] = [tie[TIE_X_AT], tie[TIE_Y_AT]];
  if (scaleX !== DEM.cellArcsec || scaleY !== DEM.cellArcsec || tieX !== DEM.tieX || tieY !== DEM.tieY) {
    const grid = [scaleX, scaleY].join(",");
    throw new Error(`DEM grid ${grid} / tie ${[tieX, tieY].join(",")} differs from the documented one`);
  }
  // The no-data tag is an ASCII string padded with NUL bytes.
  const codes = readValues(view, tagEntry(tags, TAG_NODATA));
  const nodata = String.fromCodePoint(...codes.slice(0, codes.findLastIndex((code) => code !== 0) + 1));
  if (Number(nodata) !== DEM.nodata) {
    throw new Error(`DEM no-data is ${nodata}, documented ${String(DEM.nodata)}`);
  }
};

/**
 * The strip tables, asserted to hold one contiguous strip per row.
 * @param {DataView} view - the header bytes
 * @param {Map<number, IfdEntry>} tags - the IFD entries
 * @returns {DemHeader} the strip tables
 * @throws {Error} when the tables do not hold one contiguous strip per row
 */
const stripTables = (view, tags) => {
  const offsets = Float64Array.from(readValues(view, tagEntry(tags, TAG_STRIP_OFFSETS)));
  const counts = Float64Array.from(readValues(view, tagEntry(tags, TAG_STRIP_COUNTS)));
  if (offsets.length !== DEM.height || counts.length !== DEM.height) {
    throw new Error("DEM strip tables do not hold one strip per row");
  }
  for (let row = 1; row < DEM.height; row += 1) {
    if (offsets[row] !== numberAt(offsets, row - 1) + numberAt(counts, row - 1)) {
      throw new Error(`DEM strip ${String(row)} is not contiguous`);
    }
  }
  return { offsets, counts };
};

/**
 * Parse the header bytes [0, n) and assert the documented facts.
 * @param {object} args - the header source
 * @param {Uint8Array} args.head - the first header bytes
 * @param {(start: number, end: number) => Promise<Uint8Array>} args.fetchRange - loads more bytes when a strip table lies beyond them
 * @returns {Promise<DemHeader>} the strip offsets and counts (one strip per row)
 * @throws {Error} when the file differs from the documented one
 */
export const readHeader = async ({ head, fetchRange }) => {
  const tags = ifdEntries(new DataView(head.buffer, head.byteOffset, head.byteLength));
  for (const tag of REQUIRED_TAGS) {
    if (!tags.has(tag)) {
      throw new Error(`DEM header lacks tag ${String(tag)}`);
    }
  }
  const view = await headerView({ head, tags, fetchRange });
  checkFacts(view, tags);
  return stripTables(view, tags);
};

// TIFF LZW codes: below the clear code a code is a literal byte; the table starts after the end code.
const CLEAR_CODE = 256;
const END_CODE = 257;
const FIRST_CODE = 258;
const MIN_CODE_BITS = 9;
const MAX_CODE_BITS = 12;
const TABLE_SIZE = 4096;
// The accumulator keeps 24 bits before shifting in the next byte, so it never overflows 32 bits.
const KEEP_BITS_MASK = 0xff_ff_ff;
// The output grows by doubling when a strip decodes longer than expected.
const GROWTH = 2;

/**
 * The decoder state of one strip.
 * @typedef {object} Lzw
 * @property {Uint8Array} data - the compressed strip
 * @property {Uint8Array} out - the output so far
 * @property {Int32Array} entryStart - output start of each table entry
 * @property {Int32Array} entryLength - length of each table entry
 * @property {number} next - next free table code
 * @property {number} width - current code width in bits
 * @property {number} accumulator - bits read but not yet consumed
 * @property {number} bits - number of bits in the accumulator
 * @property {number} position - next input byte
 * @property {number} written - output bytes written
 * @property {number} previousStart - output start of the previous string, -1 after a clear code
 * @property {number} previousLength - length of the previous string
 */

/**
 * Read the next code, MSB first.
 * @param {Lzw} lzw - the decoder state
 * @returns {number} the code
 * @throws {Error} when the strip ends without an end code
 */
const readCode = (lzw) => {
  while (lzw.bits < lzw.width) {
    if (lzw.position >= lzw.data.length) {
      throw new Error(`LZW strip ends without an end code after ${String(lzw.written)} bytes`);
    }
    lzw.accumulator = ((lzw.accumulator & KEEP_BITS_MASK) << BITS_PER_BYTE) | numberAt(lzw.data, lzw.position);
    lzw.position += 1;
    lzw.bits += BITS_PER_BYTE;
  }
  lzw.bits -= lzw.width;
  return (lzw.accumulator >>> lzw.bits) & ((1 << lzw.width) - 1);
};

/**
 * Start a new table after a clear code.
 * @param {Lzw} lzw - the decoder state
 */
const clearTable = (lzw) => {
  lzw.next = FIRST_CODE;
  lzw.width = MIN_CODE_BITS;
  lzw.previousStart = -1;
};

/**
 * The length of the string a code stands for.
 * @param {Lzw} lzw - the decoder state
 * @param {number} code - the code
 * @returns {number} the string length
 * @throws {Error} when the code is neither in the table nor the next one
 */
const codeLength = (lzw, code) => {
  if (code < CLEAR_CODE) {
    return 1;
  }
  if (code < lzw.next) {
    return numberAt(lzw.entryLength, code);
  }
  if (code === lzw.next && lzw.previousStart >= 0) {
    return lzw.previousLength + 1;
  }
  throw new Error(`invalid LZW code ${String(code)} at table size ${String(lzw.next)}`);
};

/**
 * Grow the output when the next string does not fit.
 * @param {Lzw} lzw - the decoder state
 * @param {number} stringLength - the next string's length
 */
const makeRoom = (lzw, stringLength) => {
  if (lzw.written + stringLength <= lzw.out.length) {
    return;
  }
  const grown = new Uint8Array(Math.max(GROWTH * lzw.out.length, lzw.written + stringLength));
  grown.set(lzw.out);
  lzw.out = grown;
};

/**
 * Write the string of a code: every table entry is a run of the output itself, copied with copyWithin.
 * @param {Lzw} lzw - the decoder state
 * @param {number} code - the code
 * @param {number} stringLength - its string's length
 */
const emit = (lzw, code, stringLength) => {
  if (code < CLEAR_CODE) {
    lzw.out[lzw.written] = code;
  } else if (code < lzw.next) {
    const from = numberAt(lzw.entryStart, code);
    lzw.out.copyWithin(lzw.written, from, from + stringLength);
  } else {
    // The code being defined: the previous string plus its own first byte.
    lzw.out.copyWithin(lzw.written, lzw.previousStart, lzw.previousStart + lzw.previousLength);
    lzw.out.copyWithin(lzw.written + lzw.previousLength, lzw.previousStart, lzw.previousStart + 1);
  }
};

/**
 * Decode one data code: write its string, add the previous string plus its first byte to the table, widen the codes.
 * @param {Lzw} lzw - the decoder state
 * @param {number} code - the code
 * @throws {Error} when the table overflows without a clear code
 */
const decodeCode = (lzw, code) => {
  const stringLength = codeLength(lzw, code);
  makeRoom(lzw, stringLength);
  emit(lzw, code, stringLength);
  if (lzw.previousStart >= 0) {
    lzw.entryStart[lzw.next] = lzw.previousStart;
    lzw.entryLength[lzw.next] = lzw.previousLength + 1;
    lzw.next += 1;
  }
  lzw.previousStart = lzw.written;
  lzw.previousLength = stringLength;
  lzw.written += stringLength;
  if (lzw.next + 1 < 1 << lzw.width) {
    return;
  }
  if (lzw.width === MAX_CODE_BITS) {
    throw new Error("LZW table overflow without a clear code");
  }
  lzw.width += 1;
};

/**
 * TIFF LZW: MSB-first codes of 9-12 bits with early change, clear code 256, end code 257.
 * @param {Uint8Array} data - the compressed strip
 * @param {number} size - the expected number of bytes
 * @returns {Uint8Array} exactly `size` bytes
 * @throws {Error} on a strip that decodes to more or fewer than `size` bytes, an invalid code or a table overflow without clear
 */
export const lzwDecode = (data, size) => {
  /**
   * @type {Lzw}
   */
  const lzw = {
    data,
    out: new Uint8Array(size + TABLE_SIZE),
    entryStart: new Int32Array(TABLE_SIZE),
    entryLength: new Int32Array(TABLE_SIZE),
    next: FIRST_CODE,
    width: MIN_CODE_BITS,
    accumulator: 0,
    bits: 0,
    position: 0,
    written: 0,
    previousStart: -1,
    previousLength: 0,
  };
  for (let code = readCode(lzw); code !== END_CODE; code = readCode(lzw)) {
    if (code === CLEAR_CODE) {
      clearTable(lzw);
    } else {
      decodeCode(lzw, code);
    }
  }
  if (lzw.written !== size) {
    throw new Error(`LZW strip decodes to ${String(lzw.written)} bytes, expected ${String(size)}`);
  }
  return lzw.out.subarray(0, size);
};

/**
 * Decode the rows [row0, row1) from the contiguous strip bytes, crop the columns and convert no-data to NaN.
 * @param {object} args - the window to decode
 * @param {DemHeader} args.header - the strip tables
 * @param {CellRange} args.range - the cells of the window
 * @param {Uint8Array} args.blob - the strip bytes of its rows
 * @param {number} args.blobStart - the file offset of the blob
 * @returns {Float32Array} row-major values of (row1-row0) x (col1-col0) cells
 */
export const decodeWindow = ({ header, range, blob, blobStart }) => {
  const { row0, row1, col0, col1 } = range;
  const cols = col1 - col0;
  const values = new Float32Array((row1 - row0) * cols);
  for (let row = row0; row < row1; row += 1) {
    const from = numberAt(header.offsets, row) - blobStart;
    const raw = lzwDecode(blob.subarray(from, from + numberAt(header.counts, row)), SAMPLE_BYTES * DEM.width);
    const samples = new Int16Array(raw.buffer, raw.byteOffset, DEM.width);
    const base = (row - row0) * cols;
    for (let col = 0; col < cols; col += 1) {
      const sample = numberAt(samples, col0 + col);
      values[base + col] = sample === DEM.nodata ? NaN : sample;
    }
  }
  return values;
};

/**
 * Byte range [start, end) of the strips of rows [row0, row1): one HTTP Range request.
 * @param {DemHeader} header - the strip tables
 * @param {CellRange} range - the cells of the window
 * @returns {[number, number]} the byte range
 */
export const stripSpan = (header, range) => [
  numberAt(header.offsets, range.row0),
  numberAt(header.offsets, range.row1 - 1) + numberAt(header.counts, range.row1 - 1),
];

/**
 * Bilinear elevation of the cell centres at (lon, lat) inside one window, NaN outside it or next to no-data.
 * @param {Pick<DemWindow, "meta" | "values">} win - the window
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {number} the elevation
 */
export const sampleWindow = (win, lon, lat) => {
  const [column, row] = toCell(lon, lat);
  const across = column - CELL_CENTRE - win.meta.col0;
  const down = row - CELL_CENTRE - win.meta.row0;
  const left = Math.floor(across);
  const top = Math.floor(down);
  if (left < 0 || top < 0 || left + 1 >= win.meta.cols || top + 1 >= win.meta.rows) {
    return NaN;
  }
  const fx = across - left;
  const fy = down - top;
  const at = top * win.meta.cols + left;
  const below = at + win.meta.cols;
  const upper = numberAt(win.values, at) * (1 - fx) + numberAt(win.values, at + 1) * fx;
  const lower = numberAt(win.values, below) * (1 - fx) + numberAt(win.values, below + 1) * fx;
  return upper * (1 - fy) + lower * fy;
};
