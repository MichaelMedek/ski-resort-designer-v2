/*
Reader of the published EuroDEM file alps_dem.tif: IFD check, strip tables, TIFF-LZW decoding, window crop, and the terrain mosaic of disjoint rectangles with its clickable edges.
Pure functions without DOM access, so the terrain worker and node --test both import them.
*/
import { itemAt, numberAt, unreachable } from "./strict.mjs";

const probe = new Uint8Array([1, 0]);
const isLittleEndian = new Uint16Array(probe.buffer, probe.byteOffset, 1)[0] === 1;
if (!isLittleEndian) {
  throw new Error("EuroDEM reader needs a little-endian platform");
} else if (isLittleEndian) {
  // The samples read in the platform's own byte order.
} else {
  throw new Error("unreachable: the platform is little-endian or not");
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
const toCell = (lon, lat) => [
  (ARCSEC_PER_DEGREE * lon - DEM.tieX) / DEM.cellArcsec,
  (DEM.tieY - ARCSEC_PER_DEGREE * lat) / DEM.cellArcsec,
];

/**
 * Whether a box is finite and ordered, the only boxes that name a part of the earth.
 * @param {import("./protocol.mjs").Box} bbox - the box
 * @returns {boolean} true for such a box
 */
const isFiniteBox = (bbox) =>
  [bbox.west, bbox.south, bbox.east, bbox.north].every((edge) => Number.isFinite(edge)) &&
  bbox.west <= bbox.east &&
  bbox.south <= bbox.north;

/**
 * Whether a box is finite, ordered and inside the coverage, the only boxes the file holds cells for.
 * @param {import("./protocol.mjs").Box} bbox - the box
 * @returns {boolean} true for such a box
 */
const isInsideCoverage = (bbox) =>
  isFiniteBox(bbox) &&
  bbox.west >= COVERAGE.west &&
  bbox.east <= COVERAGE.east &&
  bbox.south >= COVERAGE.south &&
  bbox.north <= COVERAGE.north;

/**
 * The part of a box the DEM holds cells for: no terrain exists beyond the coverage, so a window that would reach past it ends at its edge. A box that is not finite or not ordered is invalid data, refused before any clipping could turn it into a finite one.
 * @param {import("./protocol.mjs").Box} bbox - the box
 * @returns {import("./protocol.mjs").Box} the box within the coverage, which cellRange refuses when it is empty
 */
export const withinCoverage = (bbox) => {
  const isValid = isFiniteBox(bbox);
  const isInvalid = !isValid;
  if (isValid) {
    return {
      west: Math.max(bbox.west, COVERAGE.west),
      south: Math.max(bbox.south, COVERAGE.south),
      east: Math.min(bbox.east, COVERAGE.east),
      north: Math.min(bbox.north, COVERAGE.north),
    };
  } else if (isInvalid) {
    throw new Error(`DEM window ${JSON.stringify(bbox)} is no finite ordered box`);
  } else {
    throw new Error("unreachable: a box is finite and ordered or not");
  }
};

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
 * Half-open cell range of the cell centres bilinear sampling inside the bbox needs. A box that is not finite or reaches beyond the coverage is a broken invariant, never clamped to the whole file.
 * @param {import("./protocol.mjs").Box} bbox - the box to cover
 * @returns {CellRange} the cell range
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
 * The box in which sampleMosaic gives a lone window's elevation: the window's cell centres, half a cell inside its bounds.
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
 */
const tiffType = (entry) => {
  const type = TIFF_TYPES.get(entry.type);
  if (type === undefined) {
    throw new Error(`DEM header uses unsupported TIFF type ${String(entry.type)}`);
  } else if (type !== undefined) {
    return type;
  } else {
    throw unreachable(type);
  }
};

/**
 * The IFD entries by tag of a little-endian classic TIFF.
 * @param {DataView} view - the header bytes
 * @returns {Map<number, IfdEntry>} the entries
 */
const entriesAt = (view) => {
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
 * The IFD entries by tag.
 * @param {DataView} view - the header bytes
 * @returns {Map<number, IfdEntry>} the entries
 */
const ifdEntries = (view) => {
  if (view.getUint16(0, true) !== LITTLE_ENDIAN_MARK || view.getUint16(VERSION_AT, true) !== TIFF_VERSION) {
    throw new Error("DEM is not a little-endian classic TIFF");
  } else if (view.getUint16(0, true) === LITTLE_ENDIAN_MARK && view.getUint16(VERSION_AT, true) === TIFF_VERSION) {
    return entriesAt(view);
  } else {
    throw new Error("unreachable: a file is a little-endian classic TIFF or not");
  }
};

/**
 * Byte span [start, end) of a tag's values, inline (inside the entry) or at its offset.
 * @param {DataView} view - the header bytes
 * @param {IfdEntry} entry - the IFD entry
 * @returns {[number, number]} the byte span
 */
const valueSpan = (view, entry) => {
  const byteLength = tiffType(entry).size * entry.count;
  const isInline = byteLength <= INLINE_BYTES;
  const isOffset = !isInline;
  if (isInline) {
    return [entry.at, entry.at + byteLength];
  } else if (isOffset) {
    const start = view.getUint32(entry.at, true);
    return [start, start + byteLength];
  } else {
    throw new Error("unreachable: a TIFF value sits inline or at an offset");
  }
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
 */
const tagEntry = (tags, tag) => {
  const entry = tags.get(tag);
  if (entry === undefined) {
    throw new Error(`DEM header lacks tag ${String(tag)}`);
  } else if (entry !== undefined) {
    return entry;
  } else {
    throw unreachable(entry);
  }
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
  } else if (end > head.byteLength) {
    const more = await fetchRange(head.byteLength, end);
    const joined = new Uint8Array(end);
    joined.set(head);
    joined.set(more, head.byteLength);
    return new DataView(joined.buffer, joined.byteOffset, joined.byteLength);
  } else {
    throw new Error("unreachable: a strip table lies within the first header bytes or beyond them");
  }
};

/**
 * Assert the documented no-data value.
 * @param {DataView} view - the header bytes
 * @param {Map<number, IfdEntry>} tags - the IFD entries
 */
const checkNodata = (view, tags) => {
  // The no-data tag is an ASCII string padded with NUL bytes.
  const codes = readValues(view, tagEntry(tags, TAG_NODATA));
  const nodata = String.fromCodePoint(...codes.slice(0, codes.findLastIndex((code) => code !== 0) + 1));
  if (Number(nodata) !== DEM.nodata) {
    throw new Error(`DEM no-data is ${nodata}, documented ${String(DEM.nodata)}`);
  } else if (Number(nodata) === DEM.nodata) {
    // The no-data value is the documented one.
  } else {
    throw new Error("unreachable: the no-data value is the documented one or not");
  }
};

/**
 * Assert the documented grid and no-data value.
 * @param {DataView} view - the header bytes
 * @param {Map<number, IfdEntry>} tags - the IFD entries
 */
const checkGrid = (view, tags) => {
  const [scaleX, scaleY] = readValues(view, tagEntry(tags, TAG_PIXEL_SCALE));
  const tie = readValues(view, tagEntry(tags, TAG_TIEPOINT));
  const [tieX, tieY] = [tie[TIE_X_AT], tie[TIE_Y_AT]];
  const isDocumented = scaleX === DEM.cellArcsec && scaleY === DEM.cellArcsec && tieX === DEM.tieX && tieY === DEM.tieY;
  if (!isDocumented) {
    const grid = [scaleX, scaleY].join(",");
    throw new Error(`DEM grid ${grid} / tie ${[tieX, tieY].join(",")} differs from the documented one`);
  } else if (isDocumented) {
    checkNodata(view, tags);
  } else {
    throw new Error("unreachable: the grid is the documented one or not");
  }
};

/**
 * Assert the documented layout, grid and no-data value.
 * @param {DataView} view - the header bytes
 * @param {Map<number, IfdEntry>} tags - the IFD entries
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
  const wrong = facts.find(([, got, want]) => got !== want);
  if (wrong !== undefined) {
    const [name, got, want] = wrong;
    throw new Error(`DEM ${String(name)} is ${String(got)}, documented ${String(want)}`);
  } else if (wrong === undefined) {
    checkGrid(view, tags);
  } else {
    throw unreachable(wrong);
  }
};

/**
 * The strip tables, asserted to hold one contiguous strip per row.
 * @param {DataView} view - the header bytes
 * @param {Map<number, IfdEntry>} tags - the IFD entries
 * @returns {DemHeader} the strip tables
 */
const stripTables = (view, tags) => {
  const offsets = Float64Array.from(readValues(view, tagEntry(tags, TAG_STRIP_OFFSETS)));
  const counts = Float64Array.from(readValues(view, tagEntry(tags, TAG_STRIP_COUNTS)));
  if (offsets.length !== DEM.height || counts.length !== DEM.height) {
    throw new Error("DEM strip tables do not hold one strip per row");
  } else if (offsets.length === DEM.height && counts.length === DEM.height) {
    const gap = Array.from({ length: DEM.height - 1 }, (_unused, index) => index + 1).find(
      (row) => offsets[row] !== numberAt(offsets, row - 1) + numberAt(counts, row - 1),
    );
    if (gap !== undefined) {
      throw new Error(`DEM strip ${String(gap)} is not contiguous`);
    } else if (gap === undefined) {
      return { offsets, counts };
    } else {
      throw unreachable(gap);
    }
  } else {
    throw new Error("unreachable: the strip tables hold one strip per row or not");
  }
};

/**
 * Parse the header bytes [0, n) and assert the documented facts.
 * @param {object} args - the header source
 * @param {Uint8Array} args.head - the first header bytes
 * @param {(start: number, end: number) => Promise<Uint8Array>} args.fetchRange - loads more bytes when a strip table lies beyond them
 * @returns {Promise<DemHeader>} the strip offsets and counts (one strip per row)
 */
export const readHeader = async ({ head, fetchRange }) => {
  const tags = ifdEntries(new DataView(head.buffer, head.byteOffset, head.byteLength));
  // headerView reads every required tag first, so a missing one stops the parse before any fact is read.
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
 */
const readCode = (lzw) => {
  while (lzw.bits < lzw.width) {
    if (lzw.position >= lzw.data.length) {
      throw new Error(`LZW strip ends without an end code after ${String(lzw.written)} bytes`);
    } else if (lzw.position < lzw.data.length) {
      lzw.accumulator = ((lzw.accumulator & KEEP_BITS_MASK) << BITS_PER_BYTE) | numberAt(lzw.data, lzw.position);
      lzw.position += 1;
      lzw.bits += BITS_PER_BYTE;
    } else {
      throw new Error("unreachable: the strip holds more bytes or not");
    }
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
 */
const codeLength = (lzw, code) => {
  if (code < CLEAR_CODE) {
    return 1;
  } else if (code < lzw.next) {
    return numberAt(lzw.entryLength, code);
  } else if (code === lzw.next && lzw.previousStart >= 0) {
    return lzw.previousLength + 1;
  } else if (code >= lzw.next) {
    throw new Error(`invalid LZW code ${String(code)} at table size ${String(lzw.next)}`);
  } else {
    throw new Error("unreachable: an LZW code is a literal, in the table, the next one or invalid");
  }
};

/**
 * Grow the output when the next string does not fit.
 * @param {Lzw} lzw - the decoder state
 * @param {number} stringLength - the next string's length
 */
const makeRoom = (lzw, stringLength) => {
  if (lzw.written + stringLength <= lzw.out.length) {
    // The string fits.
  } else if (lzw.written + stringLength > lzw.out.length) {
    const grown = new Uint8Array(Math.max(GROWTH * lzw.out.length, lzw.written + stringLength));
    grown.set(lzw.out);
    lzw.out = grown;
  } else {
    throw new Error("unreachable: the next string fits the output or not");
  }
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
  } else if (code === lzw.next) {
    // The code being defined: the previous string plus its own first byte.
    lzw.out.copyWithin(lzw.written, lzw.previousStart, lzw.previousStart + lzw.previousLength);
    lzw.out.copyWithin(lzw.written + lzw.previousLength, lzw.previousStart, lzw.previousStart + 1);
  } else {
    throw new Error(`unreachable: codeLength admits no LZW code ${String(code)} beyond the table`);
  }
};

/**
 * Decode one data code: write its string, add the previous string plus its first byte to the table, widen the codes.
 * @param {Lzw} lzw - the decoder state
 * @param {number} code - the code
 */
const decodeCode = (lzw, code) => {
  const stringLength = codeLength(lzw, code);
  makeRoom(lzw, stringLength);
  emit(lzw, code, stringLength);
  if (lzw.previousStart >= 0) {
    lzw.entryStart[lzw.next] = lzw.previousStart;
    lzw.entryLength[lzw.next] = lzw.previousLength + 1;
    lzw.next += 1;
  } else if (lzw.previousStart < 0) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  lzw.previousStart = lzw.written;
  lzw.previousLength = stringLength;
  lzw.written += stringLength;
  if (lzw.next + 1 < 1 << lzw.width) {
    // The codes keep their width.
  } else if (lzw.width === MAX_CODE_BITS) {
    throw new Error("LZW table overflow without a clear code");
  } else if (lzw.width !== MAX_CODE_BITS) {
    lzw.width += 1;
  } else {
    throw new Error("unreachable: the codes keep their width, overflow or widen");
  }
};

/**
 * TIFF LZW: MSB-first codes of 9-12 bits with early change, clear code 256, end code 257.
 * @param {Uint8Array} data - the compressed strip
 * @param {number} size - the expected number of bytes
 * @returns {Uint8Array} exactly `size` bytes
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
    const isClear = code === CLEAR_CODE;
    const isData = !isClear;
    if (isClear) {
      clearTable(lzw);
    } else if (isData) {
      decodeCode(lzw, code);
    } else {
      throw new Error("unreachable: an LZW code clears the table or carries data");
    }
  }
  if (lzw.written !== size) {
    throw new Error(`LZW strip decodes to ${String(lzw.written)} bytes, expected ${String(size)}`);
  } else if (lzw.written === size) {
    return lzw.out.subarray(0, size);
  } else {
    throw new Error("unreachable: a strip decodes to its size or not");
  }
};

/**
 * The elevation of one sample: the no-data value becomes NaN, never a height.
 * @param {number} sample - the stored sample
 * @returns {number} the elevation, NaN without data
 */
const elevationOf = (sample) => {
  const isNoData = sample === DEM.nodata;
  const isHeight = !isNoData;
  if (isNoData) {
    return NaN;
  } else if (isHeight) {
    return sample;
  } else {
    throw new Error("unreachable: a sample is the no-data value or a height");
  }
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
      values[base + col] = elevationOf(sample);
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

// --- the terrain mosaic -----------------------------------------------------------------------------------------

/**
 * A side of a rectangle of the loaded terrain.
 * @typedef {"north" | "south" | "west" | "east"} Side
 */
/**
 * One loaded rectangle of the mosaic: its cells and their row-major elevations.
 * @typedef {Pick<DemWindow, "meta" | "values">} MosaicRect
 */
/**
 * An edge of the loaded terrain the user can click: the rectangle, its side and the line it is drawn along.
 * @typedef {object} TerrainEdge
 * @property {WindowMeta} rect - the rectangle
 * @property {Side} side - its side
 * @property {[[number, number], [number, number]]} line - the edge's line from end to end, on the outermost cell centres
 */

// The terrain margins of the product rules: a loaded resort's box plus RESORT_MARGIN_DEG, and a loaded design's stored lines plus GROWTH_MARGIN_DEG.
export const RESORT_MARGIN_DEG = 0.05;
export const GROWTH_MARGIN_DEG = 0.025;
// The next natural range beyond a clicked edge is the initial margin a loaded resort's terrain gets, rounded to whole strips: one strip is one row of 2" cells, so 0.05° are 90 strips north or south, and as many columns of the same cells west or east. The range is a rectangle of its own beside the clicked one, so nothing loaded is copied or downloaded again. A strip spans the file's whole width, so a range north or south downloads its 90 new strips, at most 3.8 MB (the file's largest compressed strip is 42.1 KB, MEAS), while a range west or east needs its columns of every row of the clicked side and so downloads the strips of those rows, at most their count times 42.1 KB; either one Range request reports its bytes as they arrive, so its progress moves long before the watchdog's 25 s.
export const EDGE_STEP_CELLS = Math.round((RESORT_MARGIN_DEG * ARCSEC_PER_DEGREE) / DEM.cellArcsec);
export const SIDES = Object.freeze(/** @type {const} */ (["north", "south", "west", "east"]));

/**
 * The row after the last row of a rectangle.
 * @param {WindowMeta} rect - the rectangle
 */
const rowEnd = (rect) => rect.row0 + rect.rows;

/**
 * The column after the last column of a rectangle.
 * @param {WindowMeta} rect - the rectangle
 */
const colEnd = (rect) => rect.col0 + rect.cols;

/**
 * The rectangle of a cell range.
 * @param {CellRange} range - the cell range
 * @returns {WindowMeta} its rectangle
 */
export const rectOfRange = (range) => ({
  row0: range.row0,
  col0: range.col0,
  rows: range.row1 - range.row0,
  cols: range.col1 - range.col0,
});

/**
 * Whether two rectangles hold the same cells.
 * @param {WindowMeta} first - one rectangle
 * @param {WindowMeta} second - the other
 * @returns {boolean} true for the same cells
 */
export const sameRect = (first, second) =>
  first.row0 === second.row0 && first.col0 === second.col0 && first.rows === second.rows && first.cols === second.cols;

/**
 * The cells two rectangles share.
 * @param {WindowMeta} first - one rectangle
 * @param {WindowMeta} second - the other
 * @returns {number} the shared cells, 0 when they are disjoint
 */
const sharedCells = (first, second) =>
  Math.max(0, Math.min(rowEnd(first), rowEnd(second)) - Math.max(first.row0, second.row0)) *
  Math.max(0, Math.min(colEnd(first), colEnd(second)) - Math.max(first.col0, second.col0));

/**
 * The cells of a rectangle.
 * @param {WindowMeta} rect - the rectangle
 */
const cellsOf = (rect) => rect.rows * rect.cols;

/**
 * The bounding rectangle of two rectangles.
 * @param {WindowMeta} first - one rectangle
 * @param {WindowMeta} second - the other
 * @returns {WindowMeta} the rectangle that holds both
 */
const boundingRect = (first, second) => {
  const row0 = Math.min(first.row0, second.row0);
  const col0 = Math.min(first.col0, second.col0);
  return {
    row0,
    col0,
    rows: Math.max(rowEnd(first), rowEnd(second)) - row0,
    cols: Math.max(colEnd(first), colEnd(second)) - col0,
  };
};

/**
 * The parts of a rectangle outside another one it overlaps: the bands above and below it at full width and the pieces left and right of it within its rows, disjoint, holding every cell of the rectangle the other does not.
 * @param {WindowMeta} rect - the rectangle
 * @param {WindowMeta} other - the rectangle it overlaps
 * @returns {WindowMeta[]} the parts, none when the other holds it whole
 */
const outside = (rect, other) => {
  const top = Math.max(rect.row0, other.row0);
  const bottom = Math.min(rowEnd(rect), rowEnd(other));
  const parts = [
    { row0: rect.row0, col0: rect.col0, rows: top - rect.row0, cols: rect.cols },
    { row0: bottom, col0: rect.col0, rows: rowEnd(rect) - bottom, cols: rect.cols },
    { row0: top, col0: rect.col0, rows: bottom - top, cols: Math.max(rect.col0, other.col0) - rect.col0 },
    { row0: top, col0: colEnd(other), rows: bottom - top, cols: colEnd(rect) - colEnd(other) },
  ];
  return parts.filter((part) => part.rows > 0 && part.cols > 0);
};

/**
 * Add a rectangle to disjoint rectangles. It merges with the first one whose bounding rectangle holds no more cells than the two together, again after each growth, since merging there costs no memory and saves a rectangle; a rectangle it overlaps without such a merge keeps its cells and the new one adds only its parts outside it; otherwise it stays apart, also where it touches another along a side or at a corner, whose sampling reads the cells of both.
 * @param {readonly WindowMeta[]} merged - disjoint rectangles
 * @param {WindowMeta} rect - the rectangle to add
 * @returns {WindowMeta[]} disjoint rectangles holding every cell of both
 */
const absorb = (merged, rect) => {
  const cheap = merged.findIndex(
    (other) => cellsOf(boundingRect(rect, other)) <= cellsOf(rect) + cellsOf(other) - sharedCells(rect, other),
  );
  if (cheap !== -1) {
    return absorb(merged.toSpliced(cheap, 1), boundingRect(rect, itemAt(merged, cheap)));
  } else if (cheap === -1) {
    const overlapped = merged.find((other) => sharedCells(rect, other) > 0);
    if (overlapped !== undefined) {
      return outside(rect, overlapped).reduce((all, part) => absorb(all, part), [...merged]);
    } else if (overlapped === undefined) {
      return [...merged, rect];
    } else {
      throw unreachable(overlapped);
    }
  } else {
    throw new Error("unreachable: a rectangle merges cheaply or not");
  }
};

/**
 * The order of the mosaic's rectangles: by first row, then first column; columns never differ by the grid's width, so one difference orders both.
 * @param {WindowMeta} first - one rectangle
 * @param {WindowMeta} second - the other
 * @returns {number} negative when the first comes first
 */
const byRowThenColumn = (first, second) => (first.row0 - second.row0) * DEM.width + first.col0 - second.col0;

/**
 * The mosaic of rectangles: disjoint rectangles that hold every cell of every rectangle and no other cell, as one rectangle wherever their bounding rectangle holds no more cells than they do, so a merge never costs memory. Ordered by first row, then first column.
 * @param {readonly WindowMeta[]} rects - the rectangles
 * @returns {WindowMeta[]} the disjoint rectangles of the mosaic
 */
export const mergeRects = (rects) =>
  rects.reduce((merged, rect) => absorb(merged, rect), /** @type {WindowMeta[]} */ ([])).toSorted(byRowThenColumn);

/**
 * The union of the column spans of the rectangles over one row, each span half-open, in order, touching ones as one.
 * @param {readonly WindowMeta[]} rects - the rectangles
 * @param {number} row - the row
 * @returns {[number, number][]} the spans
 */
const rowSpans = (rects, row) => {
  /** @type {[number, number][]} */
  const spans = [];
  const over = rects
    .filter((rect) => rect.row0 <= row && row < rowEnd(rect))
    .map((rect) => /** @type {[number, number]} */ ([rect.col0, colEnd(rect)]))
    .toSorted((first, second) => first[0] - second[0]);
  for (const [col0, col1] of over) {
    const last = spans.at(-1);
    if (last !== undefined && col0 <= last[1]) {
      last[1] = Math.max(last[1], col1);
    } else if (last === undefined || col0 > last[1]) {
      spans.push([col0, col1]);
    } else {
      throw new Error("unreachable: a span joins the last one or starts a new one");
    }
  }
  return spans;
};

/**
 * The union of rectangles as disjoint rectangles that hold exactly its cells. The rows are cut at every rectangle's first row and the row after its last; each band of rows between two cuts holds the union of the column spans over it, and a span that goes on unchanged into the next band extends its rectangle. So the union of many overlapping boxes (the stored lines of a design) loads no cell outside them, an L-shaped union no empty corner, and each band downloads its strips once per span of the union beside it, never once per overlapping box.
 * @param {readonly WindowMeta[]} rects - the rectangles, overlapping or not
 * @returns {WindowMeta[]} the disjoint rectangles of their union
 */
export const unionRects = (rects) => {
  const cuts = [...new Set(rects.flatMap((rect) => [rect.row0, rowEnd(rect)]))].toSorted(
    (first, second) => first - second,
  );
  /** @type {WindowMeta[]} */
  const out = [];
  /** @type {Map<string, WindowMeta>} */
  let open = new Map();
  for (const [band, row0] of cuts.slice(0, -1).entries()) {
    const row1 = itemAt(cuts, band + 1);
    /** @type {Map<string, WindowMeta>} */
    const next = new Map();
    for (const [col0, col1] of rowSpans(rects, row0)) {
      const key = `${String(col0)}:${String(col1)}`;
      const going = open.get(key);
      if (going === undefined) {
        const rect = { row0, col0, rows: row1 - row0, cols: col1 - col0 };
        out.push(rect);
        next.set(key, rect);
      } else if (typeof going === "object") {
        going.rows = row1 - going.row0;
        next.set(key, going);
      } else {
        throw unreachable(going);
      }
    }
    open = next;
  }
  return out;
};

/**
 * The geographic bounds of a mosaic: those of its bounding rectangle.
 * @param {readonly WindowMeta[]} rects - the rectangles of the mosaic, at least one
 * @returns {import("./protocol.mjs").Box} the bounds
 */
export const mosaicBounds = (rects) => windowBounds(rects.reduce((all, rect) => boundingRect(all, rect)));

/**
 * The loaded rectangle that holds a whole row of a new rectangle.
 * @param {WindowMeta} rect - the new rectangle
 * @param {readonly MosaicRect[]} held - the loaded rectangles
 * @param {number} row - the row
 * @returns {MosaicRect | undefined} the loaded rectangle, undefined when none holds the whole row
 */
const lenderOf = (rect, held, row) =>
  held.find(
    ({ meta }) => meta.row0 <= row && row < rowEnd(meta) && meta.col0 <= rect.col0 && colEnd(meta) >= colEnd(rect),
  );

/**
 * The rows of a new rectangle no loaded rectangle holds whole, as half-open runs of consecutive rows: each run is one HTTP Range request over its strips.
 * @param {WindowMeta} rect - the new rectangle
 * @param {readonly MosaicRect[]} held - the loaded rectangles
 * @returns {[number, number][]} the runs [first row, row after the last)
 */
export const rowsToLoad = (rect, held) => {
  /**
   * @type {[number, number][]}
   */
  const runs = [];
  for (let row = rect.row0; row < rowEnd(rect); row += 1) {
    const isHeld = lenderOf(rect, held, row) !== undefined;
    const last = runs.at(-1);
    if (isHeld) {
      // A loaded rectangle holds the whole row.
    } else if (last !== undefined && last[1] === row) {
      last[1] = row + 1;
    } else if (last === undefined || last[1] !== row) {
      runs.push([row, row + 1]);
    } else {
      throw new Error("unreachable: a row is held, extends the last run or starts a new one");
    }
  }
  return runs;
};

/**
 * Copy into a new rectangle's values every row a loaded rectangle holds whole; rowsToLoad names the others.
 * @param {MosaicRect} target - the new rectangle and its values
 * @param {readonly MosaicRect[]} held - the loaded rectangles
 */
export const copyHeldRows = (target, held) => {
  const { meta, values } = target;
  for (let row = meta.row0; row < rowEnd(meta); row += 1) {
    const lender = lenderOf(meta, held, row);
    if (lender === undefined) {
      // rowsToLoad names the row.
    } else if (lender !== undefined) {
      const from = (row - lender.meta.row0) * lender.meta.cols + meta.col0 - lender.meta.col0;
      values.set(lender.values.subarray(from, from + meta.cols), (row - meta.row0) * meta.cols);
    } else {
      throw unreachable(lender);
    }
  }
};

/**
 * The value of one cell of the mosaic, NaN where no rectangle holds it.
 * @param {readonly MosaicRect[]} rects - the loaded rectangles
 * @param {number} row - the cell's row
 * @param {number} column - the cell's column
 */
const mosaicCell = (rects, row, column) => {
  const holder = rects.find(
    ({ meta }) => meta.row0 <= row && row < rowEnd(meta) && meta.col0 <= column && column < colEnd(meta),
  );
  if (holder === undefined) {
    return NaN;
  } else if (holder !== undefined) {
    return numberAt(holder.values, (row - holder.meta.row0) * holder.meta.cols + column - holder.meta.col0);
  } else {
    throw unreachable(holder);
  }
};

/**
 * A cell of the mosaic: its centre, lon and lat, and its elevation, m; an infinite elevation for none.
 * @typedef {{at: [number, number], height: number}} MosaicPoint
 */

/**
 * The centre of a cell.
 * @param {number} row - its row
 * @param {number} column - its column
 * @returns {[number, number]} lon and lat
 */
const cellCentre = (row, column) => [
  (DEM.tieX + DEM.cellArcsec * (column + CELL_CENTRE)) / ARCSEC_PER_DEGREE,
  (DEM.tieY - DEM.cellArcsec * (row + CELL_CENTRE)) / ARCSEC_PER_DEGREE,
];

/**
 * A cell found so far: its row, its column and its elevation.
 * @typedef {{row: number, column: number, height: number}} FoundCell
 */

/**
 * The lowest and the highest cell with data of one rectangle within a span of cells, each against the lowest and highest found so far; a cell without data compares false both ways and changes nothing.
 * @param {MosaicRect} rect - the rectangle
 * @param {{row0: number, row1: number, col0: number, col1: number}} span - the cells, inclusive
 * @param {{low: FoundCell, high: FoundCell}} found - the lowest and highest so far
 * @returns {{low: FoundCell, high: FoundCell}} the lowest and highest now
 */
const rectExtremes = ({ meta, values }, span, found) => {
  let { low, high } = found;
  for (let row = Math.max(span.row0, meta.row0); row <= Math.min(span.row1, rowEnd(meta) - 1); row += 1) {
    for (let column = Math.max(span.col0, meta.col0); column <= Math.min(span.col1, colEnd(meta) - 1); column += 1) {
      const height = numberAt(values, (row - meta.row0) * meta.cols + column - meta.col0);
      const isLower = height < low.height;
      const isHigher = height > high.height;
      if (isLower) {
        low = { row, column, height };
      } else if (!isLower) {
        // The lowest so far stays.
      } else {
        throw unreachable(isLower);
      }
      if (isHigher) {
        high = { row, column, height };
      } else if (!isHigher) {
        // The highest so far stays.
      } else {
        throw unreachable(isHigher);
      }
    }
  }
  return { low, high };
};

/**
 * The lowest and the highest cell of the mosaic that sampleMosaic reads anywhere inside a box, each with its centre, so their elevations bound every elevation it gives there; at infinite elevations where it reads no cell with data.
 * @param {readonly MosaicRect[]} rects - the loaded rectangles
 * @param {import("./protocol.mjs").Box} box - the box
 * @returns {{low: MosaicPoint, high: MosaicPoint}} the lowest and the highest cell
 */
export const mosaicRange = (rects, box) => {
  const [west, north] = toCell(box.west, box.north);
  const [east, south] = toCell(box.east, box.south);
  // sampleMosaic reads the cell before and the cell after each sample's position in rows and columns.
  const span = {
    row0: Math.floor(north - CELL_CENTRE),
    row1: Math.floor(south - CELL_CENTRE) + 1,
    col0: Math.floor(west - CELL_CENTRE),
    col1: Math.floor(east - CELL_CENTRE) + 1,
  };
  const { low, high } = rects.reduce((found, rect) => rectExtremes(rect, span, found), {
    low: { row: span.row0, column: span.col0, height: Infinity },
    high: { row: span.row0, column: span.col0, height: -Infinity },
  });
  return {
    low: { at: cellCentre(low.row, low.column), height: low.height },
    high: { at: cellCentre(high.row, high.column), height: high.height },
  };
};

/**
 * Bilinear elevation of the mosaic's cell centres at (lon, lat), from the four cells around it whichever rectangles hold them, so touching rectangles sample seamlessly as the planner does; NaN where a rectangle holds none of them or next to no-data.
 * @param {readonly MosaicRect[]} rects - the loaded rectangles
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 */
export const sampleMosaic = (rects, lon, lat) => {
  const [column, row] = toCell(lon, lat);
  const left = Math.floor(column - CELL_CENTRE);
  const top = Math.floor(row - CELL_CENTRE);
  const fx = column - CELL_CENTRE - left;
  const fy = row - CELL_CENTRE - top;
  const upper = mosaicCell(rects, top, left) * (1 - fx) + mosaicCell(rects, top, left + 1) * fx;
  const lower = mosaicCell(rects, top + 1, left) * (1 - fx) + mosaicCell(rects, top + 1, left + 1) * fx;
  return upper * (1 - fy) + lower * fy;
};

/**
 * Whether the coverage holds cells beyond a side of a rectangle.
 * @param {WindowMeta} rect - the rectangle
 * @param {Side} side - the side
 * @returns {boolean} true when the next range beyond it holds cells
 */
const canGrow = (rect, side) => {
  switch (side) {
    case "north": {
      return rect.row0 > 0;
    }
    case "south": {
      return rowEnd(rect) < DEM.height;
    }
    case "west": {
      return rect.col0 > 0;
    }
    case "east": {
      return colEnd(rect) < DEM.width;
    }
    default: {
      throw new Error(`unreachable: ${JSON.stringify(side)} is no side`);
    }
  }
};

/**
 * The next natural range beyond one side of a rectangle, along its whole side, ending at the coverage's edge.
 * @param {WindowMeta} rect - the rectangle
 * @param {Side} side - the side
 * @returns {WindowMeta} the range's rectangle
 */
const rangeBeyond = (rect, side) => {
  switch (side) {
    case "north": {
      const row0 = Math.max(0, rect.row0 - EDGE_STEP_CELLS);
      return { ...rect, row0, rows: rect.row0 - row0 };
    }
    case "south": {
      return { ...rect, row0: rowEnd(rect), rows: Math.min(DEM.height, rowEnd(rect) + EDGE_STEP_CELLS) - rowEnd(rect) };
    }
    case "west": {
      const col0 = Math.max(0, rect.col0 - EDGE_STEP_CELLS);
      return { ...rect, col0, cols: rect.col0 - col0 };
    }
    case "east": {
      return { ...rect, col0: colEnd(rect), cols: Math.min(DEM.width, colEnd(rect) + EDGE_STEP_CELLS) - colEnd(rect) };
    }
    default: {
      throw new Error(`unreachable: ${JSON.stringify(side)} is no side`);
    }
  }
};

/**
 * Add a rectangle to disjoint rectangles apart from them: only its parts outside every one of them join, each a rectangle of its own.
 * @param {readonly WindowMeta[]} rects - disjoint rectangles
 * @param {WindowMeta} rect - the rectangle to add
 * @returns {WindowMeta[]} disjoint rectangles holding every cell of both
 */
const addApart = (rects, rect) => {
  const overlapped = rects.find((other) => sharedCells(rect, other) > 0);
  if (overlapped !== undefined) {
    return outside(rect, overlapped).reduce((all, part) => addApart(all, part), [...rects]);
  } else if (overlapped === undefined) {
    return [...rects, rect];
  } else {
    throw unreachable(overlapped);
  }
};

/**
 * The mosaic after a click on an edge: the next natural range beyond that side joins as a rectangle of its own, without the cells another rectangle already holds, so every loaded rectangle stays as it is and only the new range downloads.
 * @param {readonly WindowMeta[]} rects - the rectangles of the mosaic
 * @param {WindowMeta} rect - the clicked rectangle
 * @param {Side} side - the clicked side
 * @returns {WindowMeta[]} the grown mosaic, which holds the old one, ordered by first row, then first column
 */
export const grownMosaic = (rects, rect, side) => {
  const isEdge = rects.some((other) => sameRect(other, rect)) && canGrow(rect, side);
  if (!isEdge) {
    throw new Error(`the ${side} edge of ${JSON.stringify(rect)} is no edge of the loaded terrain`);
  } else if (isEdge) {
    return addApart(rects, rangeBeyond(rect, side)).toSorted(byRowThenColumn);
  } else {
    throw new Error("unreachable: a side is an edge of the loaded terrain or not");
  }
};

/**
 * The line of one side of a rectangle, on its outermost cell centres, where its terrain ends.
 * @param {WindowMeta} rect - the rectangle
 * @param {Side} side - the side
 * @returns {[[number, number], [number, number]]} the line
 */
const edgeLine = (rect, side) => {
  const { west, south, east, north } = sampledBox(windowBounds(rect));
  switch (side) {
    case "north": {
      return [
        [west, north],
        [east, north],
      ];
    }
    case "south": {
      return [
        [west, south],
        [east, south],
      ];
    }
    case "west": {
      return [
        [west, south],
        [west, north],
      ];
    }
    case "east": {
      return [
        [east, south],
        [east, north],
      ];
    }
    default: {
      throw new Error(`unreachable: ${JSON.stringify(side)} is no side`);
    }
  }
};

/**
 * The cells just beyond one side of a rectangle: the row or column there, and the span of columns or rows along the side.
 * @param {WindowMeta} rect - the rectangle
 * @param {Side} side - the side
 * @returns {{at: number, span: [number, number]}} the row (north, south) or column (west, east) beyond it and the half-open span along it
 */
const beyondSide = (rect, side) => {
  switch (side) {
    case "north": {
      return { at: rect.row0 - 1, span: [rect.col0, colEnd(rect)] };
    }
    case "south": {
      return { at: rowEnd(rect), span: [rect.col0, colEnd(rect)] };
    }
    case "west": {
      return { at: rect.col0 - 1, span: [rect.row0, rowEnd(rect)] };
    }
    case "east": {
      return { at: colEnd(rect), span: [rect.row0, rowEnd(rect)] };
    }
    default: {
      throw new Error(`unreachable: ${JSON.stringify(side)} is no side`);
    }
  }
};

/**
 * Whether a rectangle holds the row or column beyond a side, and the span of it along the side it holds.
 * @param {WindowMeta} other - the rectangle
 * @param {Side} side - the side
 * @param {number} at - the row (north, south) or column (west, east) beyond it
 * @returns {{holds: boolean, span: [number, number]}} whether it holds any of it, and the half-open span along the side
 */
const heldBeyond = (other, side, at) => {
  switch (side) {
    case "north":
    case "south": {
      return { holds: other.row0 <= at && at < rowEnd(other), span: [other.col0, colEnd(other)] };
    }
    case "west":
    case "east": {
      return { holds: other.col0 <= at && at < colEnd(other), span: [other.row0, rowEnd(other)] };
    }
    default: {
      throw new Error(`unreachable: ${JSON.stringify(side)} is no side`);
    }
  }
};

/**
 * The part of a rectangle along one side over a span of it: its columns (north, south) or rows (west, east) cut to the span.
 * @param {WindowMeta} rect - the rectangle
 * @param {Side} side - the side
 * @param {[number, number]} span - the half-open span along the side
 * @returns {WindowMeta} the part
 */
const partAlong = (rect, side, [from, to]) => {
  switch (side) {
    case "north":
    case "south": {
      return { ...rect, col0: from, cols: to - from };
    }
    case "west":
    case "east": {
      return { ...rect, row0: from, rows: to - from };
    }
    default: {
      throw new Error(`unreachable: ${JSON.stringify(side)} is no side`);
    }
  }
};

/**
 * The spans of a side the loaded terrain ends at: the side's span less every span another rectangle holds just beyond it, in order along the side.
 * @param {readonly WindowMeta[]} rects - the rectangles of the mosaic
 * @param {WindowMeta} rect - the rectangle
 * @param {Side} side - the side
 * @returns {[number, number][]} the half-open spans, none where loaded terrain lies beyond the whole side
 */
const exposedSpans = (rects, rect, side) => {
  const { at, span } = beyondSide(rect, side);
  return rects
    .map((other) => heldBeyond(other, side, at))
    .filter(({ holds }) => holds)
    .reduce(
      (parts, held) =>
        parts.flatMap(([first, end]) =>
          /** @type {[number, number][]} */ ([
            [first, Math.min(end, held.span[0])],
            [Math.max(first, held.span[1]), end],
          ]).filter(([lo, hi]) => lo < hi),
        ),
      [span],
    );
};

/**
 * Every edge of the loaded terrain: each stretch of a rectangle's side where no loaded cell lies beyond it and the coverage goes on, the only places a click loads more terrain. A stretch along which another rectangle touches the side is a seam inside the terrain, no edge of it; a click on an edge loads the next range beyond its rectangle's whole side.
 * @param {readonly WindowMeta[]} rects - the rectangles of the mosaic
 * @returns {TerrainEdge[]} the edges
 */
export const terrainEdges = (rects) =>
  rects.flatMap((rect) =>
    SIDES.filter((side) => canGrow(rect, side)).flatMap((side) =>
      exposedSpans(rects, rect, side).map((span) => ({
        rect,
        side,
        line: edgeLine(partAlong(rect, side, span), side),
      })),
    ),
  );
