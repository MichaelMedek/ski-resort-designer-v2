/*
Terrain worker: loads DEM windows (one Range request each, decoded off the main thread), keeps exactly the planner's current window, and renders from it the terrarium tiles of the map and the drape of its topo tiles.
*/
import { ContractError, cachedBytes, openCache } from "./hf.mjs";
import { designSummary } from "./state.mjs";
import {
  HEADER_BYTES,
  cellRange,
  decodeWindow,
  readHeader,
  sampleWindow,
  stripSpan,
  windowBounds,
} from "./eurodem.mjs";
import { TILE_PX, drapeOf, tileLat, tileLon } from "./drape.mjs";
import { lookup } from "./planner.mjs";

/**
 * @typedef {import("./eurodem.mjs").DemWindow} DemWindow
 * @typedef {import("./eurodem.mjs").WindowMeta} WindowMeta
 * @typedef {import("./eurodem.mjs").CellRange} CellRange
 * @typedef {import("./protocol.mjs").Box} Box
 */
/**
 * The answer of one operation and the buffers it hands over.
 * @typedef {object} OpResult
 * @property {unknown} result - the answer
 * @property {Transferable[]} transfer - the transferred buffers
 */
/**
 * One request of the main thread.
 * @typedef {object} TerrainRequest
 * @property {number} id - the request id
 * @property {string} op - the operation
 * @property {unknown} args - its arguments
 */

const PERCENT = 100;
// Terrarium encoding z + 32768 = R * 256 + G + B / 256, one opaque RGBA pixel per sample.
const TERRARIUM_OFFSET = 32_768;
const BYTE_BASE = 256;
const OPAQUE = 255;
const RGBA = 4;
const GREEN = 1;
const BLUE = 2;
const ALPHA = 3;
// Pixels are sampled at their centres.
const PIXEL_CENTRE = 0.5;

/**
 * The session's cache bucket, the DEM file at its pinned revision and the file header, each set once, and the planner's current window, null while it holds none.
 * @type {{cache: Cache | null, url: string | null, header: import("./eurodem.mjs").DemHeader | null, current: DemWindow | null}}
 */
const session = { cache: null, url: null, header: null, current: null };

/**
 * Report terrain bytes as progress.
 * @param {number} received - bytes received
 * @param {number} total - bytes expected, 0 when unknown
 */
const progress = (received, total) => {
  postMessage({ progress: "terrain", pct: total > 0 ? (PERCENT * received) / total : 0 });
};

/**
 * Report a download without progress.
 */
const onSlow = () => {
  postMessage({ slow: "terrain" });
};

/**
 * Ignore byte progress of the small header ranges.
 */
const ignoreBytes = () => {
  // The header ranges are small; only window downloads report bytes.
};

/**
 * The cache bucket opened by init.
 * @returns {Cache} the bucket
 * @throws {Error} before init
 */
const sessionCache = () => {
  if (session.cache === null) {
    throw new Error("the terrain worker has no cache before init");
  }
  return session.cache;
};

/**
 * The DEM file at the revision init pinned.
 * @returns {string} its URL
 * @throws {Error} before init
 */
const demUrl = () => {
  if (session.url === null) {
    throw new Error("the terrain worker has no DEM file before init");
  }
  return session.url;
};

/**
 * The DEM header, loaded once.
 * @returns {Promise<import("./eurodem.mjs").DemHeader>} the strip tables
 */
const ensureHeader = async () => {
  if (session.header !== null) {
    return session.header;
  }
  const cache = sessionCache();
  const url = demUrl();
  const head = await cachedBytes({ cache, url, range: [0, HEADER_BYTES], onBytes: ignoreBytes, onSlow });
  /**
   * Load more header bytes.
   * @param {number} start - first byte
   * @param {number} end - byte after the last
   * @returns {Promise<Uint8Array>} the bytes
   */
  const fetchRange = async (start, end) =>
    cachedBytes({ cache, url, range: [start, end], onBytes: ignoreBytes, onSlow });
  session.header = await readHeader({ head, fetchRange });
  return session.header;
};

/**
 * The cells bilinear sampling inside the box needs, joined with the cells of a window the new one must contain.
 * A loaded window's cells are authoritative: its edge bounds never pass through cellRange again, which would pad them once more on every request.
 * @param {Box} bbox - the box to sample in
 * @param {WindowMeta | null} within - the cells to keep, or null
 * @returns {CellRange} the cells to load
 */
const coveringRange = (bbox, within) => {
  const range = cellRange(bbox);
  if (within === null) {
    return range;
  }
  return {
    row0: Math.min(range.row0, within.row0),
    row1: Math.max(range.row1, within.row0 + within.rows),
    col0: Math.min(range.col0, within.col0),
    col1: Math.max(range.col1, within.col0 + within.cols),
  };
};

/**
 * Whether a window holds every cell of a range.
 * @param {WindowMeta} meta - the window's cells
 * @param {CellRange} range - the range
 * @returns {boolean} true when it holds them
 */
const holds = (meta, range) =>
  meta.row0 <= range.row0 &&
  meta.col0 <= range.col0 &&
  meta.row0 + meta.rows >= range.row1 &&
  meta.col0 + meta.cols >= range.col1;

/**
 * Whether a window holds exactly the cells of a range.
 * @param {WindowMeta} meta - the window's cells
 * @param {CellRange} range - the range
 * @returns {boolean} true for the same cells
 */
const isExactly = (meta, range) =>
  meta.row0 === range.row0 &&
  meta.col0 === range.col0 &&
  meta.row0 + meta.rows === range.row1 &&
  meta.col0 + meta.cols === range.col1;

/**
 * The planner's next window, which replaces the current one: a grown window keeps the current one's cells, so the current one serves when it already covers the box; a fresh start (within null) holds exactly the box's cells, so nothing of an earlier design shapes the mesh.
 * @param {Box} bbox - the box to sample in
 * @param {WindowMeta | null} within - the cells the window must contain as well, or null for a fresh start
 * @returns {Promise<DemWindow>} the window
 */
const loadWindow = async (bbox, within) => {
  const header = await ensureHeader();
  const range = coveringRange(bbox, within);
  const { current } = session;
  if (current !== null && (within === null ? isExactly(current.meta, range) : holds(current.meta, range))) {
    progress(1, 1);
    return current;
  }
  const span = stripSpan(header, range);
  const blob = await cachedBytes({ cache: sessionCache(), url: demUrl(), range: span, onBytes: progress, onSlow });
  const values = decodeWindow({ header, range, blob, blobStart: span[0] });
  const meta = { row0: range.row0, col0: range.col0, rows: range.row1 - range.row0, cols: range.col1 - range.col0 };
  const win = { meta, values, bounds: windowBounds(meta) };
  session.current = win;
  return win;
};

/**
 * Write one terrarium pixel. MapLibre knows no elevation without data: it decodes every pixel's RGB to a height and lays the terrain beyond a DEM source's tiles at 0 m, so a cell without data takes that same 0 m here, and the drape of the topo tiles is cleared wherever the mesh joins such cells to cells with data, so the map draws no wall to 0 m.
 * @param {Uint8ClampedArray} rgba - the tile pixels
 * @param {number} pixel - the pixel's byte offset
 * @param {number} height - the elevation, NaN without data
 */
const encodePixel = (rgba, pixel, height) => {
  const value = (Number.isNaN(height) ? 0 : height) + TERRARIUM_OFFSET;
  rgba[pixel] = Math.floor(value / BYTE_BASE);
  rgba[pixel + GREEN] = Math.floor(value) % BYTE_BASE;
  rgba[pixel + BLUE] = Math.floor((value - Math.floor(value)) * BYTE_BASE);
  rgba[pixel + ALPHA] = OPAQUE;
};

/**
 * The elevation of the current window at a point, NaN outside it or while the planner holds none.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {number} the elevation
 */
const elevation = (lon, lat) => (session.current === null ? NaN : sampleWindow(session.current, lon, lat));

/**
 * Render one terrarium tile from the current window.
 * @param {{z: number, x: number, y: number}} tileId - the tile
 * @returns {Promise<ImageBitmap>} the tile image
 */
const tile = async ({ z, x, y }) => {
  const rgba = new Uint8ClampedArray(TILE_PX * TILE_PX * RGBA);
  for (let row = 0; row < TILE_PX; row += 1) {
    const lat = tileLat(y + (row + PIXEL_CENTRE) / TILE_PX, z);
    for (let col = 0; col < TILE_PX; col += 1) {
      const lon = tileLon(x + (col + PIXEL_CENTRE) / TILE_PX, z);
      encodePixel(rgba, RGBA * (row * TILE_PX + col), elevation(lon, lat));
    }
  }
  return createImageBitmap(new ImageData(rgba, TILE_PX, TILE_PX));
};

/**
 * The drape of one topo tile on the mesh of the current window: whole, or an alpha mask that keeps the pixels over terrain with data and over the flat map without data, and clears those over a wall between them.
 * @param {{z: number, x: number, y: number}} tileId - the topo tile
 * @returns {Promise<{kind: "whole"} | {kind: "masked", mask: ImageBitmap}>} the drape
 */
const drape = async (tileId) => {
  const found = drapeOf(tileId, elevation);
  if (found.kind === "whole") {
    return found;
  }
  const rgba = new Uint8ClampedArray(TILE_PX * TILE_PX * RGBA);
  for (const [pixel, flag] of found.keep.entries()) {
    rgba[RGBA * pixel + ALPHA] = flag * OPAQUE;
  }
  return { kind: "masked", mask: await createImageBitmap(new ImageData(rgba, TILE_PX, TILE_PX)) };
};

/**
 * The arguments of a request as an object.
 * @param {unknown} args - the arguments
 * @returns {object} the arguments
 * @throws {TypeError} when they are no object
 */
const argsObject = (args) => {
  if (typeof args !== "object" || args === null) {
    throw new TypeError("terrain arguments are no object");
  }
  return args;
};

/**
 * The bbox argument of a window request.
 * @param {unknown} args - the arguments
 * @returns {Box} the box
 * @throws {TypeError} when it is no box
 */
const boxArg = (args) => {
  const object = argsObject(args);
  if (!("bbox" in object)) {
    throw new TypeError("terrain window arguments hold no bbox");
  }
  const bbox = argsObject(object.bbox);
  if (
    "west" in bbox &&
    typeof bbox.west === "number" &&
    "south" in bbox &&
    typeof bbox.south === "number" &&
    "east" in bbox &&
    typeof bbox.east === "number" &&
    "north" in bbox &&
    typeof bbox.north === "number"
  ) {
    return { west: bbox.west, south: bbox.south, east: bbox.east, north: bbox.north };
  }
  throw new TypeError("terrain window bbox is not {west, south, east, north}");
};

/**
 * A whole number of cells of a window description.
 * @param {object} within - the window description
 * @param {string} key - the field
 * @returns {number} its value
 * @throws {TypeError} when the field is missing or no whole number
 */
const wholeCells = (within, key) => {
  // A missing field reads as undefined, which is no number.
  const value = /** @type {Readonly<Record<string, unknown>>} */ (within)[key];
  if (typeof value !== "number" || !Number.isSafeInteger(value)) {
    throw new TypeError(`terrain window within.${key} is no whole number of cells`);
  }
  return value;
};

/**
 * The cells a window request must keep: null, or the whole cells of a loaded window.
 * @param {unknown} args - the arguments
 * @returns {WindowMeta | null} the cells
 * @throws {TypeError} when they are neither null nor whole cells
 */
const withinArg = (args) => {
  const object = argsObject(args);
  if (!("within" in object)) {
    throw new TypeError("terrain window arguments hold no within");
  }
  if (object.within === null) {
    return null;
  }
  const within = argsObject(object.within);
  return {
    row0: wholeCells(within, "row0"),
    col0: wholeCells(within, "col0"),
    rows: wholeCells(within, "rows"),
    cols: wholeCells(within, "cols"),
  };
};

/**
 * The tile argument of a tile request.
 * @param {unknown} args - the arguments
 * @returns {{z: number, x: number, y: number}} the tile
 * @throws {TypeError} when it is no tile
 */
const tileArg = (args) => {
  const object = argsObject(args);
  if (
    "z" in object &&
    typeof object.z === "number" &&
    "x" in object &&
    typeof object.x === "number" &&
    "y" in object &&
    typeof object.y === "number"
  ) {
    return { z: object.z, x: object.x, y: object.y };
  }
  throw new TypeError("terrain tile arguments are not {z, x, y}");
};

/**
 * The text argument of a design request.
 * @param {unknown} args - the arguments
 * @returns {string} the design file
 * @throws {TypeError} when it holds no text
 */
const textArg = (args) => {
  const object = argsObject(args);
  const hasText = "text" in object && typeof object.text === "string";
  const lacksText = !hasText;
  if (hasText) {
    return String(object.text);
  } else if (lacksText) {
    throw new TypeError("a design request holds no text");
  } else {
    throw new Error("unreachable: a design request holds its text or not");
  }
};

/**
 * The arguments of the init request.
 * @param {unknown} args - the arguments
 * @returns {{version: string, dem: string}} the alpinfans data version and the DEM file at its pinned revision
 * @throws {TypeError} when either is no string
 */
const initArgs = (args) => {
  const object = argsObject(args);
  if ("version" in object && typeof object.version === "string" && "dem" in object && typeof object.dem === "string") {
    return { version: object.version, dem: object.dem };
  }
  throw new TypeError("terrain init arguments hold no version and dem strings");
};

/**
 * @type {Readonly<Record<string, (args: unknown) => OpResult | Promise<OpResult>>>}
 */
const OPS = Object.freeze({
  init: async (args) => {
    const { version, dem } = initArgs(args);
    session.cache = await openCache(version);
    session.url = dem;
    return { result: {}, transfer: [] };
  },
  window: async (args) => {
    const win = await loadWindow(boxArg(args), withinArg(args));
    const values = win.values.slice();
    return { result: { meta: win.meta, bounds: win.bounds, values }, transfer: [values.buffer] };
  },
  // A design file is parsed here, off the main thread, however large it is.
  design: (args) => ({ result: designSummary(textArg(args)), transfer: [] }),
  // The planner dropped its window (a design without terrain was loaded), so the mesh drops it too.
  drop: () => {
    session.current = null;
    return { result: {}, transfer: [] };
  },
  tile: async (args) => {
    const bitmap = await tile(tileArg(args));
    return { result: bitmap, transfer: [bitmap] };
  },
  drape: async (args) => {
    const found = await drape(tileArg(args));
    return { result: found, transfer: found.kind === "whole" ? [] : [found.mask] };
  },
});

/**
 * Run one request's operation.
 * @param {TerrainRequest} request - the request
 * @returns {Promise<OpResult>} the operation's answer
 */
const run = async (request) => lookup(OPS, request.op, "terrain operation")(request.args);

/**
 * The message of a thrown value, as the error reply carries it.
 * @param {unknown} thrown - the thrown value
 * @returns {string} its message
 */
const messageOf = (thrown) =>
  String(typeof thrown === "object" && thrown !== null && "message" in thrown ? thrown.message : thrown);

/**
 * A request of the main thread, checked at the boundary.
 * @param {unknown} data - the message data
 * @returns {TerrainRequest} the request
 * @throws {TypeError} when the message is not {id, op, args}
 */
const parseRequest = (data) => {
  if (
    typeof data === "object" &&
    data !== null &&
    "id" in data &&
    typeof data.id === "number" &&
    "op" in data &&
    typeof data.op === "string" &&
    "args" in data
  ) {
    return { id: data.id, op: data.op, args: data.args };
  }
  throw new TypeError("a terrain request is not {id, op, args}");
};

/**
 * Run one request and post its answer.
 * @param {TerrainRequest} request - the request
 * @returns {Promise<void>} resolves once the answer is posted
 */
const respond = async (request) => {
  const out = await run(request);
  postMessage({ id: request.id, result: out.result }, out.transfer);
};

/**
 * The error type of a failed terrain request: a broken data contract, or a failure of the terrain worker itself.
 * @param {unknown} error - what the request threw
 * @returns {"contract" | "terrain"} the type
 */
const failureType = (error) => {
  const isContract = error instanceof ContractError;
  const isOwn = !isContract;
  if (isContract) {
    return "contract";
  } else if (isOwn) {
    return "terrain";
  } else {
    throw new Error("unreachable: an error breaks a contract or not");
  }
};

/**
 * Answer one request with {id, result} or {id, error}.
 * @param {TerrainRequest} request - the request
 * @returns {Promise<void>} resolves once the answer or the error is posted
 */
const answer = async (request) => {
  try {
    await respond(request);
  } catch (error) {
    postMessage({ id: request.id, error: { type: failureType(error), message: messageOf(error), where: request.op } });
  }
};

// The request is checked synchronously, so a malformed message is a worker error the main thread turns into the crash screen.
addEventListener("message", (event) => {
  void answer(parseRequest(event.data));
});
