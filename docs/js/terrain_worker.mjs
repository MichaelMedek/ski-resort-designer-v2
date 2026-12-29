/*
Terrain worker: loads the terrain mosaic (disjoint rectangles of DEM cells, one Range request per run of strips it lacks, decoded off the main thread), keeps exactly the planner's current mosaic, and renders from it the terrarium tiles of the map, in the ski scene sunk under the planner's lakes and graded with its earthwork, and the drape of its topo tiles; while the ski scene shows, it holds the landscape cells under the mosaic, downloaded on the scene's entry and forgotten on its exit, hands their water to the planner, and renders from them the scene's tiles of the forest floor and its trees, which give way to the planner's earthwork, every lift's lane and every lake, and from the planner's lakes the sheets of their water.
*/
import { ContractError, downloadBytes, downloadJson, landscapeCellUrl, landscapeIndexUrl } from "./hf.mjs";
import {
  HEADER_BYTES,
  SIDES,
  cellRange,
  copyHeldRows,
  decodeWindow,
  grownMosaic,
  mergeRects,
  mosaicBounds,
  mosaicRange,
  readHeader,
  rectOfRange,
  rowsToLoad,
  sameRect,
  sampleMosaic,
  stripSpan,
  unionRects,
  windowBounds,
  withinCoverage,
} from "./eurodem.mjs";
import {
  SKI_TERRAIN_ZOOMS,
  TILE_PX,
  TERRAIN_MAXZOOM,
  basinRimAt,
  boundedHeights,
  drapeOf,
  earthworkRange,
  gradedBounds,
  gradedHeights,
  gradingOf,
  meshHeights,
  tileBounds,
  tileHeights,
  widerRange,
} from "./drape.mjs";
import {
  basinRange,
  cannonsNear,
  cannonsOf,
  cellsOver,
  cellsUnder,
  clearingsOf,
  forestTrees,
  isLake,
  lakeIndexOf,
  lakeSheets,
  lakesNear,
  openGround,
  landscapePixels,
  parseCell,
  parseLandscapeIndex,
  sunkGround,
} from "./landscape.mjs";
import { messageOf, present, unreachable } from "./strict.mjs";
import { CHANNEL_MAX } from "./state.mjs";
import { lookup } from "./planner.mjs";

/**
 * @typedef {import("./eurodem.mjs").MosaicRect} MosaicRect
 * @typedef {import("./eurodem.mjs").WindowMeta} WindowMeta
 * @typedef {import("./eurodem.mjs").Side} Side
 * @typedef {import("./protocol.mjs").Box} Box
 * @typedef {import("./landscape.mjs").LandscapeCell} LandscapeCell
 * @typedef {import("./landscape.mjs").Layout} Layout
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
const RGBA = 4;
const GREEN = 1;
const BLUE = 2;
const ALPHA = 3;
// A graded point is lon, lat and z, a row holds four points, and a piece at least its two end rows and two vertex rows; a piece is a surface lift's track, a slope, a tunnel portal's or a station's platform or the notch under a rope.
const GRADE_POINT_LENGTH = 3;
const GRADE_ROW_POINTS = 4;
const GRADE_LEAST_ROWS = 4;
const GRADE_KINDS = Object.freeze(["track", "slope", "portal_platform", "bottom_platform", "top_platform", "notch"]);
// A place of the lay request, a point of a lane's line, a corner of a station's box or a signpost's or piste marker's foot, is lon and lat, and a lane's line holds its two stations at least.
const LONLAT_LENGTH = 2;
const LANE_LEAST_POINTS = 2;
// A station's protected box is a polygon of three corners at least.
const POLYGON_LEAST_POINTS = 3;

/**
 * The DEM file at its pinned revision and the file header, each set once, the rectangles of the planner's current mosaic, none while it holds no terrain, and the planner's earthwork the ski scene's tiles are graded with, null outside the scene, and its lakes, whose basins they sink under first, none outside it, and the zoom of its deepest tiles; the dataset folder at its pinned revision, set once, the landscape cells the ski scene shows, where nothing stands on them, the snow cannons that stand on them and the planner's merge distance its rocks and bushes keep from what was placed before them, none outside it, and the number of the scene's entries and exits so far, so a download the scene left before it ended is never shown.
 * @type {{url: string | null, header: import("./eurodem.mjs").DemHeader | null, current: MosaicRect[], grading: import("./drape.mjs").Grading[] | null, lakes: import("./protocol.mjs").SkiLake[], zoom: number, basins: import("./landscape.mjs").LakeIndex, dataset: string | null, cells: LandscapeCell[], clearings: import("./landscape.mjs").Clearings, cannons: import("./landscape.mjs").Cannon[], merge: number, turns: number}}
 */
const session = {
  url: null,
  header: null,
  current: [],
  grading: null,
  lakes: [],
  zoom: SKI_TERRAIN_ZOOMS.shallow,
  basins: lakeIndexOf([]),
  dataset: null,
  cells: [],
  clearings: new Map(),
  cannons: [],
  merge: 0,
  turns: 0,
};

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
const demUrl = () => present(session.url, "the terrain worker's DEM file");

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
 * Write one terrarium pixel. MapLibre knows no elevation without data: it decodes every pixel's RGB to a height, so the tile encodes the mesh heights, every sample without data at the height of its nearest sample with data, and the mesh never drops into a wall beyond the loaded terrain.
 * @param {Uint8ClampedArray} rgba - the tile pixels
 * @param {number} pixel - the pixel's byte offset
 * @param {number} height - the mesh height, finite
 */
const encodePixel = (rgba, pixel, height) => {
  const value = height + TERRARIUM_OFFSET;
  rgba[pixel] = Math.floor(value / BYTE_BASE);
  rgba[pixel + GREEN] = Math.floor(value) % BYTE_BASE;
  rgba[pixel + BLUE] = Math.floor((value - Math.floor(value)) * BYTE_BASE);
  rgba[pixel + ALPHA] = CHANNEL_MAX;
};

/**
 * The elevation of the planner's current mosaic at a point, NaN outside every rectangle and while the planner holds no terrain.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 */
const elevation = (lon, lat) => sampleMosaic(session.current, lon, lat);

/**
 * The ground the ski scene's earthwork is graded on in a graded tile: the current mosaic, sunk first just below every lake's level under its water and round it, its rim rising to the terrain as the tile's zoom draws it.
 * @param {{z: number, x: number, y: number}} tileId - the tile
 * @returns {(lon: number, lat: number) => number} its height at a point, NaN without data
 */
const sunkUnder = (tileId) => {
  const rim = basinRimAt(tileId.z);
  const near = lakesNear(session.basins, rim, gradedBounds(tileId));
  const reaches = near.lakes.length > 0;
  if (reaches) {
    return sunkGround(near, rim, elevation);
  } else if (!reaches) {
    return elevation;
  } else {
    throw unreachable(reaches);
  }
};

/**
 * The terrain of one tile: the current mosaic's, in the ski scene sunk under the planner's lakes and graded with its earthwork.
 * @param {{z: number, x: number, y: number, graded: boolean}} tileId - the tile and whether it is graded
 * @returns {Float64Array} one height per pixel, NaN without data
 */
const terrainOf = (tileId) => {
  if (tileId.graded) {
    return gradedHeights(tileId, sunkUnder(tileId), present(session.grading, "a graded tile's earthwork"));
  } else if (!tileId.graded) {
    return tileHeights(tileId, elevation);
  } else {
    throw new Error("unreachable: a tile is graded or not");
  }
};

/**
 * The range of the terrain under a tile itself, never under the margin its grading reads: the mosaic's under it, and in the ski scene the mosaic's, the lakes' basins' and the earthwork's its graded heights are made of there, so the pixels it is written into hold heights of the ground they show.
 * @param {{z: number, x: number, y: number, graded: boolean}} tileId - the tile and whether it is graded
 * @returns {import("./drape.mjs").TerrainRange} the range
 */
const rangeOf = (tileId) => {
  if (tileId.graded) {
    const bounds = tileBounds(tileId);
    return widerRange(
      widerRange(mosaicRange(session.current, bounds), basinRange(session.basins, bounds)),
      earthworkRange(present(session.grading, "a graded tile's earthwork"), bounds),
    );
  } else if (!tileId.graded) {
    return mosaicRange(session.current, tileBounds(tileId));
  } else {
    throw new Error("unreachable: a tile is graded or not");
  }
};

/**
 * The heights of one tile as the mesh is drawn from them: a tile coarser than the deepest holds the lowest and the highest terrain under it, so its range bounds every finer tile under it.
 * @param {{z: number, x: number, y: number, graded: boolean}} tileId - the tile and whether it is graded
 * @returns {Float64Array} one height per pixel, NaN without data
 */
const heightsOf = (tileId) => {
  const deepest = Number(tileId.graded) * session.zoom + Number(!tileId.graded) * TERRAIN_MAXZOOM;
  const isCoarse = tileId.z < deepest;
  // Regression: a ski camera low in a valley saw the ground only in the two tiles round its centre, MapLibre culling the rest by a coarse tile's samples, all above the valley's floor.
  if (isCoarse) {
    return boundedHeights(tileId, terrainOf(tileId), rangeOf(tileId));
  } else if (!isCoarse) {
    return terrainOf(tileId);
  } else {
    throw unreachable(isCoarse);
  }
};

/**
 * Render one terrarium tile from the current mosaic.
 * @param {{z: number, x: number, y: number, graded: boolean}} tileId - the tile and whether it is graded
 * @returns {Promise<ImageBitmap>} the tile image
 */
const tile = async (tileId) => {
  const rgba = new Uint8ClampedArray(TILE_PX * TILE_PX * RGBA);
  for (const [pixel, height] of meshHeights(heightsOf(tileId)).entries()) {
    encodePixel(rgba, RGBA * pixel, height);
  }
  return createImageBitmap(new ImageData(rgba, TILE_PX, TILE_PX));
};

/**
 * The drape of one topo tile on the mesh of the current mosaic: whole, none, or an alpha mask that keeps exactly the pixels over terrain with data.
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
      rgba[RGBA * pixel + ALPHA] = flag * CHANNEL_MAX;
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
 * The dataset folder at the revision init pinned.
 */
const datasetUrl = () => present(session.dataset, "the terrain worker's dataset folder");

/**
 * The landscape index, downloaded anew on every entry of the ski scene like its cells, since the browser keeps no copy of dataset files: the only cells the worker downloads.
 * @returns {Promise<Map<string, Box>>} every cell's bounds by name
 */
const landscapeIndex = async () =>
  parseLandscapeIndex(await downloadJson({ url: landscapeIndexUrl(datasetUrl()), onBytes: ignoreBytes, onSlow }));

/**
 * The landscape cells under the current mosaic, every one its rectangles reach, each downloaded and checked whole; each whole cell moves the ski scene's loading bar by its share of the cells.
 * @returns {Promise<LandscapeCell[]>} the cells
 */
const loadCells = async () => {
  const listed = await landscapeIndex();
  const keys = cellsUnder(
    listed,
    session.current.map(({ meta }) => windowBounds(meta)),
  );
  // Each cell that arrives whole moves the ski scene's loading bar by its share of the cells, and the last one fills its stage, also where no cell lies under the terrain.
  const arrived = { count: 0 };
  const cells = await Promise.all(
    keys.map(async (key) => {
      const cell = parseCell(
        await downloadJson({ url: landscapeCellUrl(datasetUrl(), listed, key), onBytes: ignoreBytes, onSlow }),
        key,
      );
      arrived.count += 1;
      postMessage({ progress: "landscape", pct: (PERCENT * arrived.count) / keys.length });
      return cell;
    }),
  );
  postMessage({ progress: "landscape", pct: PERCENT });
  return cells;
};

/**
 * The planner's earthwork the ski scene's terrain is graded with, none outside the scene.
 * @returns {import("./drape.mjs").Grading[]} the pieces
 */
const earthwork = () => {
  const { grading } = session;
  if (grading === null) {
    return [];
  } else if (Array.isArray(grading)) {
    return grading;
  } else {
    throw unreachable(grading);
  }
};

/**
 * Placed meshes as a worker's answer, their arrays transferred.
 * @param {unknown} result - the answer
 * @param {readonly import("./landscape.mjs").Placed[]} placed - the placed meshes it holds
 * @returns {OpResult} the answer
 */
const placedAnswer = (result, placed) => ({
  result,
  transfer: placed.flatMap(({ at, matrix }) => [at.buffer, matrix.buffer]),
});

/**
 * The ski scene's entry: the landscape cells under the current mosaic, downloaded anew and held for the scene's tiles and trees; a download the scene left before it ended is dropped.
 * @returns {Promise<OpResult>} the water of every cell, which the planner shapes into lakes
 */
const enterLandscape = async () => {
  session.turns += 1;
  const turn = session.turns;
  const cells = await loadCells();
  const isCurrent = turn === session.turns;
  if (isCurrent) {
    session.cells = cells;
  } else if (!isCurrent) {
    // The scene was left meanwhile, and holds no landscape.
  } else {
    throw unreachable(isCurrent);
  }
  return { result: cells.map(({ water }) => water), transfer: [] };
};

/**
 * Lay out the ski scene's landscape on its ground: where nothing stands, the planner's earthwork, every lift's lane and every lake's water; the snow cannons at the slopes' corners where nothing else stands; and the sheets of the lakes' water.
 * @param {Layout} layout - every lift's lane, what else stands where a snow cannon would, and the planner's merge distance
 * @returns {OpResult} the sheets of the lakes' water, their arrays transferred
 */
const layLandscape = ({ lanes, taken, merge }) => {
  session.clearings = clearingsOf(earthwork(), lanes, session.lakes);
  session.cannons = cannonsOf({
    pieces: earthwork(),
    cells: session.cells,
    clearings: session.clearings,
    taken,
    merge,
  });
  session.merge = merge;
  const sheets = lakeSheets(session.lakes);
  return {
    result: sheets,
    transfer: [sheets.positions.value.buffer, sheets.normals.value.buffer, sheets.colors.value.buffer],
  };
};

/**
 * The ski scene's trees, snow cannons, rocks and bushes near a point: the trees on the forest the landscape it holds marks, the cannons that stand and then the bushes and the rocks on the open ground beside it, each on the drawn terrain, sunk under the lakes as its deepest tiles draw it, which off every clearing is the final graded ground.
 * @param {{lon: number, lat: number}} at - the point
 * @returns {OpResult} the trees, cannons, rocks and bushes
 */
const treesNear = ({ lon, lat }) => {
  /** @type {import("./landscape.mjs").Ground} */
  const ground = {
    at: [lon, lat],
    heightAt: sunkGround(session.basins, basinRimAt(session.zoom), elevation),
    clearings: session.clearings,
  };
  const trees = forestTrees({ cells: session.cells, ...ground });
  const cannons = cannonsNear(session.cannons, ground);
  const { rocks, bushes } = openGround({
    cells: session.cells,
    ...ground,
    cannons: session.cannons,
    merge: session.merge,
  });
  return placedAnswer({ trees, cannons, rocks, bushes }, [trees, cannons, rocks, bushes]);
};

/**
 * A landscape tile's answer: none where it shows nothing, else its image, transferred.
 * @param {Uint8ClampedArray<ArrayBuffer> | null} pixels - its RGBA pixels, null where it shows nothing
 * @returns {Promise<OpResult>} the answer
 */
const landscapeImage = async (pixels) => {
  if (pixels === null) {
    return { result: { kind: "none" }, transfer: [] };
  } else if (pixels instanceof Uint8ClampedArray) {
    const image = await createImageBitmap(new ImageData(pixels, TILE_PX, TILE_PX));
    /** @type {import("./landscape.mjs").LandscapeImage} */
    const result = { kind: "image", image };
    return { result, transfer: [image] };
  } else {
    throw unreachable(pixels);
  }
};

/**
 * The ski scene's tile of the forests and lakes of the landscape it holds, shown exactly where the topo tile's drape shows: none where it shows nothing, and none outside the scene, which holds no cell.
 * @param {{z: number, x: number, y: number}} tileId - the tile
 * @returns {Promise<OpResult>} the tile, with its image transferred
 */
const landscapeTile = async (tileId) => {
  const cells = cellsOver(session.cells, tileId);
  const isBeyond = cells.length === 0;
  if (isBeyond) {
    // A tile beyond every held cell lies beyond the loaded terrain or outside the scene, so it is not even draped.
    return { result: { kind: "none" }, transfer: [] };
  } else if (!isBeyond) {
    return landscapeImage(landscapePixels({ tile: tileId, cells, drape: drapeOf(tileId, elevation) }));
  } else {
    throw unreachable(isBeyond);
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
 * The arguments of a terrain tile request: the tile and whether it is graded.
 * @param {unknown} args - the arguments
 * @returns {{z: number, x: number, y: number, graded: boolean}} the tile and the flag
 */
const terrainTileArg = (args) => {
  const object = argsObject(args);
  if (!("graded" in object) || typeof object.graded !== "boolean") {
    throw new TypeError("terrain tile arguments hold no graded flag");
  } else if (typeof object.graded === "boolean") {
    return { ...tileArg(args), graded: object.graded };
  } else {
    throw new Error("unreachable: tile arguments hold a graded flag or not");
  }
};

/**
 * A point of a graded row: three finite numbers.
 * @param {unknown} value - the point
 * @returns {import("./drape.mjs").GradePoint} the point
 */
const gradePoint = (value) => {
  if (!Array.isArray(value) || value.length !== GRADE_POINT_LENGTH || value.some((v) => !Number.isFinite(v))) {
    throw new TypeError("a graded point is not [lon, lat, z] of finite numbers");
  } else if (Array.isArray(value)) {
    return [Number(value[0]), Number(value[1]), Number(value[2])];
  } else {
    throw new Error("unreachable: a graded point is [lon, lat, z] or not");
  }
};

/**
 * A graded row: four points.
 * @param {unknown} value - the row
 * @returns {import("./drape.mjs").GradePoint[]} the points
 */
const gradeRow = (value) => {
  if (!Array.isArray(value) || value.length !== GRADE_ROW_POINTS) {
    throw new TypeError("a graded row is not four points");
  } else if (Array.isArray(value)) {
    return value.map((point) => gradePoint(point));
  } else {
    throw new Error("unreachable: a graded row is four points or not");
  }
};

/**
 * Whether a value names a kind of graded piece.
 * @param {unknown} value - the value
 * @returns {value is import("./drape.mjs").GradedPiece["kind"]} true for a track, a slope, a platform or a notch
 */
const isGradeKind = (value) => GRADE_KINDS.some((kind) => kind === value);

/**
 * One piece of the planner's earthwork: its kind, its object and its rows, its two end rows and at least two vertex rows.
 * @param {unknown} value - the piece
 * @returns {import("./drape.mjs").GradedPiece} the piece
 */
const gradedPiece = (value) => {
  const piece = argsObject(value);
  if (
    !("kind" in piece) ||
    !isGradeKind(piece.kind) ||
    !("id" in piece) ||
    typeof piece.id !== "string" ||
    !("rows" in piece) ||
    !Array.isArray(piece.rows) ||
    piece.rows.length < GRADE_LEAST_ROWS
  ) {
    throw new TypeError("a graded piece is not {kind, id, rows} with at least four rows");
  } else if (Array.isArray(piece.rows)) {
    return { kind: piece.kind, id: piece.id, rows: piece.rows.map((row) => gradeRow(row)) };
  } else {
    throw new Error("unreachable: a graded piece is {kind, id, rows} or not");
  }
};

/**
 * One place of the lay request, a point of a lane's line, a corner of a station's box or a signpost's or piste marker's foot: lon and lat.
 * @param {unknown} value - the place
 * @param {string} what - what the place is, named in the error
 * @returns {[number, number]} the place
 */
const lonLatArg = (value, what) => {
  if (!Array.isArray(value) || value.length !== LONLAT_LENGTH || value.some((v) => !Number.isFinite(v))) {
    throw new TypeError(`${what} is not [lon, lat] of finite numbers`);
  } else if (Array.isArray(value)) {
    return [Number(value[0]), Number(value[1])];
  } else {
    throw new Error(`unreachable: ${what} is [lon, lat] or not`);
  }
};

/**
 * One lift's lane: its line of at least two points and its half width, a positive number.
 * @param {unknown} value - the lane
 * @returns {import("./landscape.mjs").Lane} the lane
 */
const laneArg = (value) => {
  const lane = argsObject(value);
  if (
    !("line" in lane) ||
    !Array.isArray(lane.line) ||
    lane.line.length < LANE_LEAST_POINTS ||
    !("half" in lane) ||
    typeof lane.half !== "number" ||
    !Number.isFinite(lane.half) ||
    lane.half <= 0
  ) {
    throw new TypeError("a lane is not {line, half} with at least two points and a positive half width");
  } else if (Array.isArray(lane.line) && typeof lane.half === "number") {
    return { line: lane.line.map((point) => lonLatArg(point, "a lane's point")), half: lane.half };
  } else {
    throw new Error("unreachable: a lane is {line, half} or not");
  }
};

/**
 * The places of the lay request, a polygon's corners or the feet of signposts or piste markers: lon and lat each.
 * @param {unknown} value - the places
 * @param {string} what - what they are, named in the error
 * @returns {[number, number][]} the places
 */
const placesArg = (value, what) => {
  if (!Array.isArray(value)) {
    throw new TypeError(`${what} are no array`);
  } else if (Array.isArray(value)) {
    return value.map((place) => lonLatArg(place, `a place of ${what}`));
  } else {
    throw new Error(`unreachable: ${what} are an array or not`);
  }
};

/**
 * What else stands where a snow cannon would: every station's protected box, of at least three corners, and the feet of every signpost and piste marker.
 * @param {unknown} value - what stands
 * @returns {import("./landscape.mjs").Taken} what stands
 */
const takenArg = (value) => {
  const taken = argsObject(value);
  if (!("boxes" in taken) || !Array.isArray(taken.boxes) || !("signs" in taken) || !("poles" in taken)) {
    throw new TypeError("what stands where a snow cannon would is not {boxes, signs, poles}");
  } else if (Array.isArray(taken.boxes)) {
    const boxes = taken.boxes.map((box) => placesArg(box, "a station's protected box"));
    const isWhole = boxes.every((box) => box.length >= POLYGON_LEAST_POINTS);
    if (isWhole) {
      return {
        boxes,
        signs: placesArg(taken.signs, "the signposts"),
        poles: placesArg(taken.poles, "the piste markers"),
      };
    } else if (!isWhole) {
      throw new TypeError("a station's protected box has fewer than three corners");
    } else {
      throw unreachable(isWhole);
    }
  } else {
    throw new Error("unreachable: what stands is {boxes, signs, poles} or not");
  }
};

/**
 * The arguments of the lay request: every lift's lane, where no tree stands, what else stands where a snow cannon would, and the planner's merge distance, a positive number.
 * @param {unknown} args - the arguments
 * @returns {import("./landscape.mjs").Layout} the layout
 */
const layoutArgs = (args) => {
  const object = argsObject(args);
  if (!("lanes" in object) || !Array.isArray(object.lanes)) {
    throw new TypeError("terrain lay arguments hold no lanes array");
  } else if (!("taken" in object)) {
    throw new TypeError("terrain lay arguments hold nothing that stands where a snow cannon would");
  } else if (
    !("merge" in object) ||
    typeof object.merge !== "number" ||
    !Number.isFinite(object.merge) ||
    object.merge <= 0
  ) {
    throw new TypeError("terrain lay arguments hold no positive merge distance");
  } else if (Array.isArray(object.lanes) && typeof object.merge === "number") {
    return {
      lanes: object.lanes.map((lane) => laneArg(lane)),
      taken: takenArg(object.taken),
      merge: object.merge,
    };
  } else {
    throw new Error("unreachable: the lay arguments are {lanes, taken, merge} or not");
  }
};

/**
 * One lake of the planner's ground: its level and its water's fans and its edge's polylines of finite lon and lat.
 * @param {unknown} value - the lake
 * @returns {import("./protocol.mjs").SkiLake} the lake
 */
const lakeArg = (value) => {
  if (!isLake(value)) {
    throw new TypeError("a lake is not {level, water, edge} of finite lon and lat");
  } else if (isLake(value)) {
    return value;
  } else {
    throw new Error("unreachable: a lake is whole or not");
  }
};

/**
 * Whether the ski scene's ground of a grade request holds its parts: the earthwork's and the lakes' arrays and a whole zoom.
 * @param {object} value - the ground
 * @returns {value is {earthwork: unknown[], lakes: unknown[], zoom: number}} true for a ground of its parts
 */
const isGround = (value) =>
  "earthwork" in value &&
  Array.isArray(value.earthwork) &&
  "lakes" in value &&
  Array.isArray(value.lakes) &&
  "zoom" in value &&
  Number.isSafeInteger(value.zoom) &&
  typeof value.zoom === "number";

/**
 * The ski scene's ground of a grade request: the planner's earthwork and its lakes.
 * @param {object} value - the ground
 * @returns {{grading: import("./drape.mjs").Grading[], lakes: import("./protocol.mjs").SkiLake[], zoom: number}} the earthwork ready for painting, the lakes and the zoom of the deepest tiles
 */
const groundArg = (value) => {
  if (!isGround(value)) {
    throw new TypeError("the ski scene's ground is not {earthwork, lakes, zoom} of graded pieces, lakes and a zoom");
  } else if (isGround(value)) {
    return {
      grading: gradingOf(
        value.earthwork.map((piece) => gradedPiece(piece)),
        elevation,
      ),
      lakes: value.lakes.map((lake) => lakeArg(lake)),
      zoom: value.zoom,
    };
  } else {
    throw new Error("unreachable: the ground is {earthwork, lakes, zoom} or not");
  }
};

/**
 * The argument of the grade request: the ski scene's ground, the planner's earthwork and its lakes, or null outside the scene.
 * @param {unknown} args - the arguments
 * @returns {{grading: import("./drape.mjs").Grading[], lakes: import("./protocol.mjs").SkiLake[], zoom: number} | null} the earthwork ready for painting, the lakes and the zoom of the deepest tiles
 */
const gradeArgs = (args) => {
  const object = argsObject(args);
  if (!("ground" in object)) {
    throw new TypeError("terrain grade arguments hold no ground");
  } else if (object.ground === null) {
    return null;
  } else if (typeof object.ground === "object") {
    return groundArg(object.ground);
  } else {
    throw new TypeError("the ski scene's ground is no object or null");
  }
};

/**
 * Hold the ski scene's ground, or none outside the scene: the earthwork its tiles are graded with, and the lakes whose basins they sink under first.
 * @param {ReturnType<typeof gradeArgs>} ground - the ground, null for none
 */
const holdGround = (ground) => {
  if (ground === null) {
    session.grading = null;
    session.lakes = [];
  } else if (typeof ground === "object") {
    session.grading = ground.grading;
    session.lakes = ground.lakes;
    session.zoom = ground.zoom;
  } else {
    throw unreachable(ground);
  }
  session.basins = lakeIndexOf(session.lakes);
};

/**
 * The arguments of a trees request: the point the trees stand near.
 * @param {unknown} args - the arguments
 * @returns {{lon: number, lat: number}} the point
 */
const pointArgs = (args) => {
  const object = argsObject(args);
  if (!("lon" in object) || typeof object.lon !== "number" || !("lat" in object) || typeof object.lat !== "number") {
    throw new TypeError("trees arguments are not {lon, lat}");
  } else if (typeof object.lat === "number") {
    return { lon: object.lon, lat: object.lat };
  } else {
    throw new Error("unreachable: trees arguments are {lon, lat} or not");
  }
};

/**
 * The arguments of the init request: the DEM file and the dataset folder, each at its pinned revision.
 * @param {unknown} args - the arguments
 * @returns {{dem: string, dataset: string}} the DEM file and the dataset folder
 */
const initArgs = (args) => {
  const object = argsObject(args);
  if (!("dem" in object) || typeof object.dem !== "string") {
    throw new TypeError("terrain init arguments hold no dem string");
  } else if (!("dataset" in object) || typeof object.dataset !== "string") {
    throw new TypeError("terrain init arguments hold no dataset string");
  } else if (typeof object.dem === "string" && typeof object.dataset === "string") {
    return { dem: object.dem, dataset: object.dataset };
  } else {
    throw new Error("unreachable: init arguments hold a dem and a dataset string or not");
  }
};

/**
 * @type {Readonly<Record<string, (args: unknown) => OpResult | Promise<OpResult>>>}
 */
const OPS = Object.freeze({
  init: (args) => {
    const { dem, dataset } = initArgs(args);
    session.url = dem;
    session.dataset = dataset;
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
  // The ski scene's tiles are graded with the planner's earthwork, which it hands over on entry and drops on leaving.
  grade: (args) => {
    holdGround(gradeArgs(args));
    return { result: {}, transfer: [] };
  },
  tile: async (args) => {
    const bitmap = await tile(terrainTileArg(args));
    return { result: bitmap, transfer: [bitmap] };
  },
  drape: async (args) => drape(tileArg(args)),
  landscape: async (args) => landscapeTile(tileArg(args)),
  // The ski scene downloads its landscape on every entry and the worker forgets it on its exit, as the scene draws nothing outside its mode.
  enter: async () => enterLandscape(),
  // The scene lays its landscape out once the terrain is graded with the planner's ground: where no tree stands, and the lakes' sheets.
  lay: (args) => layLandscape(layoutArgs(args)),
  leave: () => {
    session.turns += 1;
    session.cells = [];
    session.clearings = new Map();
    session.cannons = [];
    return { result: {}, transfer: [] };
  },
  trees: (args) => treesNear(pointArgs(args)),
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
