/*
Terrain worker: loads the terrain mosaic (disjoint rectangles of DEM cells, one Range request per run of strips it lacks, decoded off the main thread), keeps exactly the planner's current mosaic, and renders from it the terrarium tiles of the map and the drape of its topo tiles.
*/
import { ContractError, downloadBytes } from "./hf.mjs";
import {
  HEADER_BYTES,
  SIDES,
  cellRange,
  copyHeldRows,
  decodeWindow,
  grownMosaic,
  mergeRects,
  mosaicBounds,
  readHeader,
  rectOfRange,
  rowsToLoad,
  sameRect,
  sampleMosaic,
  stripSpan,
  unionRects,
  withinCoverage,
} from "./eurodem.mjs";
import { TILE_PX, drapeOf, tileLat, tileLon } from "./drape.mjs";
import { lookup } from "./planner.mjs";
import { messageOf, unreachable } from "./strict.mjs";

/**
 * @typedef {import("./eurodem.mjs").MosaicRect} MosaicRect
 * @typedef {import("./eurodem.mjs").WindowMeta} WindowMeta
 * @typedef {import("./eurodem.mjs").Side} Side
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
 * The DEM file at its pinned revision and the file header, each set once, and the rectangles of the planner's current mosaic, none while it holds no terrain.
 * @type {{url: string | null, header: import("./eurodem.mjs").DemHeader | null, current: MosaicRect[]}}
 */
const session = { url: null, header: null, current: [] };

/**
 * Report terrain bytes as progress.
 * @param {number} received - bytes received
 * @param {number} total - bytes expected, 0 when unknown
 */
const progress = (received, total) => {
  const isSized = total > 0;
  const isUnsized = !isSized;
  if (isSized) {
    postMessage({ progress: "terrain", pct: (PERCENT * received) / total });
  } else if (isUnsized) {
    postMessage({ progress: "terrain", pct: 0 });
  } else {
    throw new Error("unreachable: a download size is known or not");
  }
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
  // The header ranges are small; only mosaic downloads report bytes.
};

/**
 * The DEM file at the revision init pinned.
 */
const demUrl = () => {
  if (session.url === null) {
    throw new Error("the terrain worker has no DEM file before init");
  } else if (session.url !== null) {
    return session.url;
  } else {
    throw new Error("unreachable: init pinned the DEM file or not");
  }
};

/**
 * The DEM header, loaded once.
 * @returns {Promise<import("./eurodem.mjs").DemHeader>} the strip tables
 */
const ensureHeader = async () => {
  if (session.header !== null) {
    return session.header;
  } else if (session.header === null) {
    const url = demUrl();
    const head = await downloadBytes({ url, range: [0, HEADER_BYTES], onBytes: ignoreBytes, onSlow });
    /**
     * Load more header bytes.
     * @param {number} start - first byte
     * @param {number} end - byte after the last
     * @returns {Promise<Uint8Array>} the bytes
     */
    const fetchRange = async (start, end) => downloadBytes({ url, range: [start, end], onBytes: ignoreBytes, onSlow });
    session.header = await readHeader({ head, fetchRange });
    return session.header;
  } else {
    throw unreachable(session.header);
  }
};

/**
 * The loaded terrain as the planner receives it: the rectangles of the mosaic, their values concatenated in the same order, and the bounds of the whole.
 * @typedef {object} LoadedMosaic
 * @property {WindowMeta[]} rects - the disjoint rectangles
 * @property {Float32Array} values - every rectangle's row-major values, one after the other
 * @property {Box} bounds - the bounds of the mosaic's bounding rectangle
 */

/**
 * The downloads of one rectangle of the new mosaic: one cell range and its byte span per run of consecutive rows no loaded rectangle holds whole.
 * @param {WindowMeta} rect - the rectangle
 * @param {import("./eurodem.mjs").DemHeader} header - the strip tables
 * @returns {{range: import("./eurodem.mjs").CellRange, span: [number, number]}[]} the downloads
 */
const downloads = (rect, header) =>
  rowsToLoad(rect, session.current).map(([row0, row1]) => {
    const range = { row0, row1, col0: rect.col0, col1: rect.col0 + rect.cols };
    return { range, span: stripSpan(header, range) };
  });

/**
 * The values of one rectangle of the new mosaic: a loaded rectangle of the same cells keeps its values; any other copies the rows a loaded rectangle holds whole and downloads the others, one Range request per run of consecutive rows.
 * @param {object} args - the rectangle and the downloads
 * @param {WindowMeta} args.rect - the rectangle
 * @param {import("./eurodem.mjs").DemHeader} args.header - the strip tables
 * @param {(span: [number, number]) => Promise<Uint8Array>} args.fetchSpan - downloads one byte range
 * @returns {Promise<MosaicRect>} the rectangle and its values
 */
const rectValues = async ({ rect, header, fetchSpan }) => {
  const same = session.current.find(({ meta }) => sameRect(meta, rect));
  if (same !== undefined) {
    return same;
  } else if (same === undefined) {
    const target = { meta: rect, values: new Float32Array(rect.rows * rect.cols) };
    copyHeldRows(target, session.current);
    for (const { range, span } of downloads(rect, header)) {
      const blob = await fetchSpan(span);
      target.values.set(
        decodeWindow({ header, range, blob, blobStart: span[0] }),
        (range.row0 - rect.row0) * rect.cols,
      );
    }
    return target;
  } else {
    throw unreachable(same);
  }
};

/**
 * The bytes the new mosaic downloads: the strips of every run of rows no loaded rectangle holds whole.
 * @param {readonly WindowMeta[]} rects - the rectangles of the new mosaic
 * @param {import("./eurodem.mjs").DemHeader} header - the strip tables
 */
const bytesToLoad = (rects, header) =>
  rects
    .filter((rect) => session.current.every(({ meta }) => !sameRect(meta, rect)))
    .flatMap((rect) => downloads(rect, header).map(({ span }) => span[1] - span[0]))
    .reduce((sum, bytes) => sum + bytes, 0);

/**
 * Every rectangle's values one after the other, in the order of the rectangles: the buffer the planner receives.
 * @param {readonly MosaicRect[]} rects - the rectangles
 * @returns {Float32Array} the values
 */
const concatenated = (rects) => {
  const values = new Float32Array(rects.reduce((sum, rect) => sum + rect.values.length, 0));
  let at = 0;
  for (const rect of rects) {
    values.set(rect.values, at);
    at += rect.values.length;
  }
  return values;
};

/**
 * Load the planner's next mosaic, which replaces the current one, while the bytes of all its downloads drive one progress bar.
 * @param {readonly WindowMeta[]} rects - the disjoint rectangles of the new mosaic
 * @returns {Promise<LoadedMosaic>} the mosaic
 */
const loadMosaic = async (rects) => {
  const header = await ensureHeader();
  const total = bytesToLoad(rects, header);
  const done = { bytes: 0 };
  /**
   * Download one byte range, its bytes counted after those of the ranges before it.
   * @param {[number, number]} span - the byte range
   * @returns {Promise<Uint8Array>} the bytes
   */
  const fetchSpan = async (span) => {
    const blob = await downloadBytes({
      url: demUrl(),
      range: span,
      onBytes: (received) => {
        progress(done.bytes + received, total);
      },
      onSlow,
    });
    done.bytes += blob.byteLength;
    return blob;
  };
  /**
   * @type {MosaicRect[]}
   */
  const loadedRects = [];
  for (const rect of rects) {
    loadedRects.push(await rectValues({ rect, header, fetchSpan }));
  }
  progress(1, 1);
  session.current = loadedRects;
  return { rects: loadedRects.map(({ meta }) => meta), values: concatenated(loadedRects), bounds: mosaicBounds(rects) };
};

/**
 * The mosaic of the boxes: each box's cells, merged where rectangles meet; a grown mosaic also holds every rectangle loaded now, a fresh start (a loaded design) exactly the union of the boxes, so its many overlapping line boxes neither splinter nor load the empty corners of their bounding rectangles.
 * @param {readonly Box[]} boxes - the boxes to sample in, at least one
 * @param {boolean} keep - whether the mosaic keeps the loaded rectangles
 * @returns {WindowMeta[]} the rectangles
 */
const boxMosaic = (boxes, keep) => {
  const fresh = boxes.map((box) => rectOfRange(cellRange(withinCoverage(box))));
  const isFresh = !keep;
  if (keep) {
    return mergeRects([...session.current.map(({ meta }) => meta), ...fresh]);
  } else if (isFresh) {
    return mergeRects(unionRects(fresh));
  } else {
    throw new Error("unreachable: a mosaic keeps the loaded terrain or starts afresh");
  }
};

/**
 * The height MapLibre lays the mesh at: the elevation, or its own 0 m without data.
 * @param {number} height - the elevation, NaN without data
 */
const meshHeight = (height) => {
  const isNoData = Number.isNaN(height);
  const isHeight = !isNoData;
  if (isNoData) {
    return 0;
  } else if (isHeight) {
    return height;
  } else {
    throw new Error("unreachable: an elevation is a number or NaN");
  }
};

/**
 * Write one terrarium pixel. MapLibre knows no elevation without data: it decodes every pixel's RGB to a height and lays the terrain beyond a DEM source's tiles at 0 m, so a cell without data takes that same 0 m here, and the drape of the topo tiles is cleared wherever the mesh joins such cells to cells with data, so the map draws no wall to 0 m.
 * @param {Uint8ClampedArray} rgba - the tile pixels
 * @param {number} pixel - the pixel's byte offset
 * @param {number} height - the elevation, NaN without data
 */
const encodePixel = (rgba, pixel, height) => {
  const value = meshHeight(height) + TERRARIUM_OFFSET;
  rgba[pixel] = Math.floor(value / BYTE_BASE);
  rgba[pixel + GREEN] = Math.floor(value) % BYTE_BASE;
  rgba[pixel + BLUE] = Math.floor((value - Math.floor(value)) * BYTE_BASE);
  rgba[pixel + ALPHA] = OPAQUE;
};

/**
 * The elevation of the planner's current mosaic at a point, NaN outside every rectangle and while the planner holds no terrain.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 */
const elevation = (lon, lat) => sampleMosaic(session.current, lon, lat);

/**
 * Render one terrarium tile from the current mosaic.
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
 * The drape of one topo tile on the mesh of the current mosaic: whole, or an alpha mask that keeps the pixels over terrain with data and over the flat map without data, and clears those over a wall between them.
 * @param {{z: number, x: number, y: number}} tileId - the topo tile
 * @returns {Promise<OpResult>} the drape, with its mask transferred
 */
const drape = async (tileId) => {
  const found = drapeOf(tileId, elevation);
  if (found.kind === "whole" || found.kind === "none") {
    return { result: found, transfer: [] };
  } else if (found.kind === "masked") {
    const rgba = new Uint8ClampedArray(TILE_PX * TILE_PX * RGBA);
    for (const [pixel, flag] of found.keep.entries()) {
      rgba[RGBA * pixel + ALPHA] = flag * OPAQUE;
    }
    const mask = await createImageBitmap(new ImageData(rgba, TILE_PX, TILE_PX));
    /**
     * @type {import("./drape.mjs").DrapeImage}
     */
    const result = { kind: "masked", mask };
    return { result, transfer: [mask] };
  } else {
    throw unreachable(found);
  }
};

/**
 * The arguments of a request as an object.
 * @param {unknown} args - the arguments
 * @returns {object} the arguments
 */
const argsObject = (args) => {
  if (typeof args !== "object" || args === null) {
    throw new TypeError("terrain arguments are no object");
  } else if (typeof args === "object") {
    return args;
  } else {
    throw new Error("unreachable: terrain arguments are an object or not");
  }
};

/**
 * One box of a mosaic request.
 * @param {unknown} value - the box
 * @returns {Box} the box
 */
const boxOf = (value) => {
  const bbox = argsObject(value);
  if (
    !("west" in bbox) ||
    typeof bbox.west !== "number" ||
    !("south" in bbox) ||
    typeof bbox.south !== "number" ||
    !("east" in bbox) ||
    typeof bbox.east !== "number" ||
    !("north" in bbox) ||
    typeof bbox.north !== "number"
  ) {
    throw new TypeError("a terrain box is not {west, south, east, north}");
  } else if (typeof bbox.north === "number") {
    return { west: bbox.west, south: bbox.south, east: bbox.east, north: bbox.north };
  } else {
    throw new Error("unreachable: a terrain box is a box or not");
  }
};

/**
 * The arguments of a mosaic request: at least one box, and whether the mosaic keeps the loaded terrain.
 * @param {unknown} args - the arguments
 * @returns {{boxes: Box[], keep: boolean}} the boxes and the flag
 */
const mosaicArgs = (args) => {
  const object = argsObject(args);
  if (
    !("boxes" in object) ||
    !Array.isArray(object.boxes) ||
    object.boxes.length === 0 ||
    !("keep" in object) ||
    typeof object.keep !== "boolean"
  ) {
    throw new TypeError("terrain mosaic arguments are not {boxes, keep} with at least one box");
  } else if (typeof object.keep === "boolean") {
    return { boxes: object.boxes.map((box) => boxOf(box)), keep: object.keep };
  } else {
    throw new Error("unreachable: mosaic arguments are {boxes, keep} or not");
  }
};

/**
 * A whole number of cells of a rectangle.
 * @param {object} rect - the rectangle
 * @param {string} key - the field
 */
const wholeCells = (rect, key) => {
  // A missing field reads as undefined, which is no number.
  const value = /** @type {Readonly<Record<string, unknown>>} */ (rect)[key];
  if (typeof value !== "number" || !Number.isSafeInteger(value)) {
    throw new TypeError(`terrain rectangle ${key} is no whole number of cells`);
  } else if (Number.isSafeInteger(value)) {
    return value;
  } else {
    throw new Error("unreachable: a field is a whole number of cells or not");
  }
};

/**
 * Whether a value names a side.
 * @param {unknown} value - the value
 * @returns {value is Side} true for a side
 */
const isSide = (value) => SIDES.some((side) => side === value);

/**
 * The arguments of an edge request: the clicked rectangle and its side.
 * @param {unknown} args - the arguments
 * @returns {{rect: WindowMeta, side: Side}} the rectangle and the side
 */
const edgeArgs = (args) => {
  const object = argsObject(args);
  if (!("rect" in object) || !("side" in object) || !isSide(object.side)) {
    throw new TypeError("terrain edge arguments are not {rect, side}");
  } else if (isSide(object.side)) {
    const rect = argsObject(object.rect);
    return {
      rect: {
        row0: wholeCells(rect, "row0"),
        col0: wholeCells(rect, "col0"),
        rows: wholeCells(rect, "rows"),
        cols: wholeCells(rect, "cols"),
      },
      side: object.side,
    };
  } else {
    throw new Error("unreachable: edge arguments are {rect, side} or not");
  }
};

/**
 * The tile argument of a tile request.
 * @param {unknown} args - the arguments
 * @returns {{z: number, x: number, y: number}} the tile
 */
const tileArg = (args) => {
  const object = argsObject(args);
  if (
    !("z" in object) ||
    typeof object.z !== "number" ||
    !("x" in object) ||
    typeof object.x !== "number" ||
    !("y" in object) ||
    typeof object.y !== "number"
  ) {
    throw new TypeError("terrain tile arguments are not {z, x, y}");
  } else if (typeof object.y === "number") {
    return { z: object.z, x: object.x, y: object.y };
  } else {
    throw new Error("unreachable: tile arguments are {z, x, y} or not");
  }
};

/**
 * The argument of the init request: the DEM file at its pinned revision.
 * @param {unknown} args - the arguments
 */
const initArgs = (args) => {
  const object = argsObject(args);
  if (!("dem" in object) || typeof object.dem !== "string") {
    throw new TypeError("terrain init arguments hold no dem string");
  } else if (typeof object.dem === "string") {
    return object.dem;
  } else {
    throw new Error("unreachable: init arguments hold a dem string or not");
  }
};

/**
 * @type {Readonly<Record<string, (args: unknown) => OpResult | Promise<OpResult>>>}
 */
const OPS = Object.freeze({
  init: (args) => {
    session.url = initArgs(args);
    return { result: {}, transfer: [] };
  },
  mosaic: async (args) => {
    const { boxes, keep } = mosaicArgs(args);
    const loaded = await loadMosaic(boxMosaic(boxes, keep));
    return { result: loaded, transfer: [loaded.values.buffer] };
  },
  // A click on an edge of the loaded terrain loads the next natural range beyond it as a rectangle of its own.
  edge: async (args) => {
    const { rect, side } = edgeArgs(args);
    const loaded = await loadMosaic(
      grownMosaic(
        session.current.map(({ meta }) => meta),
        rect,
        side,
      ),
    );
    return { result: loaded, transfer: [loaded.values.buffer] };
  },
  // The planner dropped its terrain (a design without terrain was loaded), so the mesh drops it too.
  drop: () => {
    session.current = [];
    return { result: {}, transfer: [] };
  },
  tile: async (args) => {
    const bitmap = await tile(tileArg(args));
    return { result: bitmap, transfer: [bitmap] };
  },
  drape: async (args) => drape(tileArg(args)),
});

/**
 * Run one request's operation.
 * @param {TerrainRequest} request - the request
 * @returns {Promise<OpResult>} the operation's answer
 */
const run = async (request) => lookup(OPS, request.op, "terrain operation")(request.args);

/**
 * A request of the main thread, checked at the boundary.
 * @param {unknown} data - the message data
 * @returns {TerrainRequest} the request
 */
const parseRequest = (data) => {
  if (
    typeof data !== "object" ||
    data === null ||
    !("id" in data) ||
    typeof data.id !== "number" ||
    !("op" in data) ||
    typeof data.op !== "string" ||
    !("args" in data)
  ) {
    throw new TypeError("a terrain request is not {id, op, args}");
  } else if ("args" in data) {
    return { id: data.id, op: data.op, args: data.args };
  } else {
    throw new Error("unreachable: a terrain request is {id, op, args} or not");
  }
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
