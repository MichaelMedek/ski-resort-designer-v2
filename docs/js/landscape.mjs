/*
The dataset's landscape cells: their contract, the masks they hold, the raster tiles of the forest floor and of the bare rock of steep ground the ski scene lays on its snow, on the loaded terrain only, and the trees it stands on that terrain beyond every piste, platform, lift lane and lake, the snow cannons along the slopes' left edges, and on the open ground beside them the bushes and then the rocks.
The planner's lakes: their basins sunk into the scene's drawn terrain and the flat sheets of their water.
Pure functions without DOM access, so the terrain worker and node --test both import them.
*/
import {
  CHANNEL_MAX,
  DEGREES_PER_HALF_TURN,
  METRES_PER_DEGREE,
  RAD_PER_DEG,
  XYZ,
  bilinear,
  distanceBetween,
  eased,
  lerp,
  metresBetween,
  metresPerLonAt,
  ramp,
  rgbOf,
  segmentGap,
} from "./state.mjs";
import { ContractError, arrayOf, exactKeys, numbersOf } from "./hf.mjs";
import { cornersMesh, fanTriangles } from "./meshes.mjs";
import { TILE_PX, faceLonLat, faceTiles, tileHeights, tileLat, tileLon } from "./drape.mjs";
import { itemAt, memo, numberAt, unreachable } from "./strict.mjs";

/**
 * @typedef {import("./protocol.mjs").Box} Box
 * @typedef {import("./drape.mjs").Tile} Tile
 * @typedef {import("./drape.mjs").Drape} Drape
 */

// The dataset's landscape grid: quarter-degree cells named <column>_<row> after floor(lon / size) and floor(lat / size).
const CELL_DEG = 0.25;
const ARCSEC_PER_DEGREE = 3600;
// A mask holds one pixel per arc second of its cell, each centred inside it, rows north to south, bit-packed most significant bit first.
export const MASK_SIDE = CELL_DEG * ARCSEC_PER_DEGREE;
const BITS_PER_BYTE = 8;
const BYTE_VALUES = 256;
const MASK_BYTES = (MASK_SIDE * MASK_SIDE) / BITS_PER_BYTE;
const PIXEL_CENTRE = 0.5;
// The bilinear share of a mask layer on its outline, halfway between a marked and an unmarked pixel centre.
const OUTLINE_SHARE = 0.5;
// The mask layers a cell holds, each a deflated, base64 bit mask under its own key: one table entry per layer; OpenStreetMap's forest and wood, and its standing water (lakes, reservoirs and ponds), which the planner shapes into lakes.
const MASK_LAYERS = Object.freeze(/** @type {const} */ (["forest", "water"]));
// The dataset holds no buildings and no roads: a cell is its name, its bounds and its masks, nothing else.
const CELL_KEYS = Object.freeze(["cell", "bbox", ...MASK_LAYERS]);
// A row of landscape.json is [cell, box]; a box is [w, s, e, n].
const INDEX_FIELDS = 2;
const BOX_SIZE = 4;
// CHOICE rendering: the ski scene draws the forest floor dark under its trees, this colour at this opacity where the forest covers a pixel whole.
const FOREST_FLOOR = Object.freeze({ hex: "#2b4232", alpha: 0.85 });
// CHOICE rendering: the scene's landscape tiles are drawn this deep, about 0.4 m per pixel in the Alps, so a forest's edge stays crisp at the guest's feet.
export const LANDSCAPE_MAXZOOM = 18;
// deck's model matrix of a mesh: three columns of three, then an offset of three.
const MATRIX_SIZE = 12;
const RGBA = 4;

/**
 * A mask layer of the landscape cells.
 * @typedef {(typeof MASK_LAYERS)[number]} MaskLayer
 */
/**
 * A landscape cell, checked whole: its name, its column and row of the grid, its bounds and its masks (one byte per pixel, 1 inside, rows north to south).
 * @typedef {object} LandscapeCell
 * @property {string} key - its name
 * @property {number} column - its column, floor(lon / size)
 * @property {number} row - its row, floor(lat / size)
 * @property {Box} box - its bounds
 * @property {Readonly<Record<MaskLayer, Uint8Array>>} masks - its masks
 * @property {import("./protocol.mjs").WaterCell} water - its water mask exactly as its file holds it, which the planner shapes into lakes
 */
/**
 * A landscape tile as the terrain worker answers it: none where it shows nothing, else its image.
 * @typedef {{kind: "none"} | {kind: "image", image: ImageBitmap}} LandscapeImage
 */
/**
 * Placed meshes in deck's binary form: their number and, per item, its base (lon, lat, z) and its model matrix as deck's mesh layer takes it, the three columns of its turn and stretch and its offset, none.
 * @typedef {{count: number, at: Float64Array, matrix: Float32Array}} Placed
 */
/**
 * What the terrain worker stands on the landscape near the guest: the trees on the forest, and the rocks and bushes on the open ground beside it.
 * @typedef {{trees: Placed, rocks: Placed, bushes: Placed}} Scatter
 */
/**
 * A snow cannon the scene stands beside a slope's left edge: its foot, lon and lat, and the bearing it faces, degrees clockwise from north.
 * @typedef {{lon: number, lat: number, heading: number}} Cannon
 */

// A cell's name: its column and row of the grid.
const CELL_NAME = /^(?<column>-?\d+)_(?<row>-?\d+)$/u;
// Base64 text without whitespace, padded to whole groups of four characters.
const BASE64 = /^(?:[\d+/A-Za-z]{4})*(?:[\d+/A-Za-z]{2}==|[\d+/A-Za-z]{3}=)?$/u;

/**
 * A text field.
 * @param {unknown} value - the parsed value
 * @param {string} where - the location named in the error
 * @returns {string} the text
 */
const textOf = (value, where) => {
  if (typeof value !== "string") {
    throw new ContractError(`${where} is no string`);
  } else if (typeof value === "string") {
    return value;
  } else {
    throw unreachable(value);
  }
};

/**
 * The column, row and bounds of the cell a name names.
 * @param {string} key - the name, <column>_<row>
 * @param {string} where - the location named in the error
 * @returns {{column: number, row: number, box: Box}} the cell
 */
const cellOf = (key, where) => {
  const match = CELL_NAME.exec(key);
  if (match === null || match.groups === undefined) {
    throw new ContractError(`${where} names no cell <column>_<row>: ${JSON.stringify(key)}`);
  } else if (match.groups !== undefined) {
    const column = Number(match.groups["column"]);
    const row = Number(match.groups["row"]);
    return {
      column,
      row,
      box: {
        west: column * CELL_DEG,
        south: row * CELL_DEG,
        east: (column + 1) * CELL_DEG,
        north: (row + 1) * CELL_DEG,
      },
    };
  } else {
    throw new Error("unreachable: a name names a cell or not");
  }
};

/**
 * Whether [w, s, e, n] are exactly a box's bounds; a cell's bounds are multiples of a quarter degree, which JSON writes exactly.
 * @param {number[]} bounds - the numbers
 * @param {Box} box - the box
 * @returns {boolean} true for the same bounds
 */
const isBox = (bounds, box) =>
  itemAt(bounds, 0) === box.west &&
  itemAt(bounds, 1) === box.south &&
  itemAt(bounds, 2) === box.east &&
  itemAt(bounds, BOX_SIZE - 1) === box.north;

/**
 * landscape.json, checked whole: one row [cell, [w, s, e, n]] per cell, each box its cell's own, each cell once.
 * @param {unknown} data - the parsed file
 * @returns {Map<string, Box>} every cell's bounds by name
 */
export const parseLandscapeIndex = (data) => {
  /** @type {Map<string, Box>} */
  const listed = new Map();
  for (const [position, value] of arrayOf(data, "landscape.json").entries()) {
    const where = `landscape.json row ${String(position)}`;
    const row = arrayOf(value, where);
    const key = textOf(row[0], where);
    const { box } = cellOf(key, where);
    if (row.length !== INDEX_FIELDS) {
      throw new ContractError(`${where} has ${String(row.length)} fields, not ${String(INDEX_FIELDS)}`);
    } else if (!isBox(numbersOf(row[1], BOX_SIZE, `${where} box`), box)) {
      throw new ContractError(`${where} gives the cell ${key} another box than its own`);
    } else if (listed.has(key)) {
      throw new ContractError(`${where} lists the cell ${key} again`);
    } else if (!listed.has(key)) {
      listed.set(key, box);
    } else {
      throw new Error("unreachable: an index row is broken, a repeat or new");
    }
  }
  return listed;
};

/**
 * The names of the cells under the loaded terrain: every cell whose box overlaps a rectangle of the terrain. The data build writes a cell for every cell of the terrain's coverage, so one that landscape.json lacks breaks the contract.
 * @param {ReadonlyMap<string, Box>} listed - the cells of landscape.json
 * @param {readonly Box[]} bounds - the bounds of the terrain's rectangles
 * @returns {string[]} the names, in order
 */
export const cellsUnder = (listed, bounds) => {
  const keys = new Set(
    bounds.flatMap((box) => {
      const columns = Math.ceil(box.east / CELL_DEG) - Math.floor(box.west / CELL_DEG);
      const rows = Math.ceil(box.north / CELL_DEG) - Math.floor(box.south / CELL_DEG);
      return Array.from({ length: columns * rows }, (_unused, k) => {
        const column = Math.floor(box.west / CELL_DEG) + Math.floor(k / rows);
        return `${String(column)}_${String(Math.floor(box.south / CELL_DEG) + (k % rows))}`;
      });
    }),
  );
  const missing = [...keys].filter((key) => !listed.has(key));
  if (missing.length > 0) {
    throw new ContractError(`landscape.json lists no cell ${missing.join(", ")}, which the loaded terrain reaches`);
  } else if (missing.length === 0) {
    return [...keys].toSorted((first, second) => first.localeCompare(second));
  } else {
    throw new Error("unreachable: some cell is missing or none is");
  }
};

/**
 * The bytes a zlib stream inflates to; anything else breaks the contract.
 * @param {Uint8Array<ArrayBuffer>} bytes - the stream
 * @param {string} where - the location named in the error
 * @returns {Promise<Uint8Array>} the inflated bytes
 */
const inflated = async (bytes, where) => {
  try {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  } catch (error) {
    // The boundary: a broken cell file is a broken contract.
    throw new ContractError(`${where} is no deflated mask`, { cause: error });
  }
};

// The eight bits of every byte value, most significant first, one byte per bit.
const BYTE_BITS = Uint8Array.from(
  { length: BYTE_VALUES * BITS_PER_BYTE },
  (_unused, k) => Math.floor(Math.floor(k / BITS_PER_BYTE) / 2 ** (BITS_PER_BYTE - 1 - (k % BITS_PER_BYTE))) % 2,
);

/**
 * A bit-packed mask as one byte per pixel.
 * @param {Uint8Array} packed - the packed bits, most significant first
 * @returns {Uint8Array} 1 for a set bit, 0 otherwise
 */
const unpacked = (packed) => {
  const pixels = new Uint8Array(packed.length * BITS_PER_BYTE);
  for (const [k, byte] of packed.entries()) {
    pixels.set(BYTE_BITS.subarray(byte * BITS_PER_BYTE, (byte + 1) * BITS_PER_BYTE), k * BITS_PER_BYTE);
  }
  return pixels;
};

/**
 * A mask of one cell as the data build writes it: base64 text of a zlib stream of the bit-packed pixels.
 * @param {unknown} value - the parsed field
 * @param {string} where - the location named in the error
 * @returns {Promise<Uint8Array>} one byte per pixel, rows north to south
 */
const decodeMask = async (value, where) => {
  const text = textOf(value, where);
  const isBase64 = BASE64.test(text);
  if (!isBase64) {
    throw new ContractError(`${where} is no base64 text`);
  } else if (isBase64) {
    // The pattern admits whole, padded groups only, so the strict text decodes without a repair.
    const raw = await inflated(Uint8Array.fromBase64(text), where);
    if (raw.length !== MASK_BYTES) {
      throw new ContractError(`${where} holds ${String(raw.length)} bytes, not the ${String(MASK_BYTES)} of one cell`);
    } else if (raw.length === MASK_BYTES) {
      return unpacked(raw);
    } else {
      throw new Error("unreachable: a mask holds one cell or not");
    }
  } else {
    throw unreachable(isBase64);
  }
};

/**
 * A landscape cell file, checked whole exactly as the data build writes it: its own name and box and each mask of one cell; any other key breaks the contract.
 * @param {unknown} data - the parsed file
 * @param {string} key - the cell landscape.json names
 * @returns {Promise<LandscapeCell>} the cell
 */
export const parseCell = async (data, key) => {
  const where = `landscape cell ${key}`;
  const file = exactKeys(data, CELL_KEYS, where);
  const { column, row, box } = cellOf(key, where);
  if (file["cell"] !== key) {
    throw new ContractError(`${where} names itself ${JSON.stringify(file["cell"])}`);
  } else if (!isBox(numbersOf(file["bbox"], BOX_SIZE, `${where} bbox`), box)) {
    throw new ContractError(`${where} has another bbox than its own`);
  } else if (file["cell"] === key) {
    const decoded = await Promise.all(MASK_LAYERS.map(async (layer) => decodeMask(file[layer], `${where} ${layer}`)));
    const masks = /** @type {Record<MaskLayer, Uint8Array>} */ (
      Object.fromEntries(MASK_LAYERS.map((layer, k) => [layer, itemAt(decoded, k)]))
    );
    const water = {
      cell: key,
      bbox: [box.west, box.south, box.east, box.north],
      water: textOf(file["water"], where),
    };
    return { key, column, row, box, masks, water };
  } else {
    throw new Error("unreachable: a cell file names its own cell or not");
  }
};

// --- the landscape tiles ------------------------------------------------------------------------------------------

/**
 * Whether two boxes overlap in more than an edge.
 * @param {Box} first - one box
 * @param {Box} second - the other
 * @returns {boolean} true where they overlap
 */
const overlaps = (first, second) =>
  first.west < second.east && first.east > second.west && first.south < second.north && first.north > second.south;

/**
 * The bounds of a tile.
 * @param {Tile} tile - the tile
 * @returns {Box} its bounds
 */
const tileBox = ({ z, x, y }) => ({
  west: tileLon(x, z),
  south: tileLat(y + 1, z),
  east: tileLon(x + 1, z),
  north: tileLat(y, z),
});

/**
 * The cells a tile overlaps.
 * @param {Iterable<LandscapeCell>} cells - the loaded cells
 * @param {Tile} tile - the tile
 * @returns {LandscapeCell[]} the cells under it
 */
export const cellsOver = (cells, tile) => [...cells].filter((cell) => overlaps(cell.box, tileBox(tile)));

/**
 * One pixel of a mask layer at global arc-second pixel indices, its column from the west and its row from the south; 0 beyond the given cells, which lie beyond the loaded terrain.
 * @param {readonly LandscapeCell[]} cells - the cells
 * @param {MaskLayer} layer - the mask layer
 * @param {number} column - the global pixel column
 * @param {number} row - the global pixel row
 * @returns {number} 1 inside the layer, 0 otherwise
 */
const maskPixel = (cells, layer, column, row) => {
  const cellColumn = Math.floor(column / MASK_SIDE);
  const cellRow = Math.floor(row / MASK_SIDE);
  const found = cells.find((cell) => cell.column === cellColumn && cell.row === cellRow);
  if (found === undefined) {
    return 0;
  } else if (typeof found === "object") {
    const pixel = (MASK_SIDE - 1 - (row - cellRow * MASK_SIDE)) * MASK_SIDE + (column - cellColumn * MASK_SIDE);
    return numberAt(found.masks[layer], pixel);
  } else {
    throw unreachable(found);
  }
};

/**
 * The share of a mask layer at a point, bilinear between the centres of the mask's four pixels around it.
 * @param {readonly LandscapeCell[]} cells - the cells
 * @param {MaskLayer} layer - the mask layer
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {number} the share, from 0 to 1
 */
const maskShare = (cells, layer, lon, lat) => {
  const x = lon * ARCSEC_PER_DEGREE - PIXEL_CENTRE;
  const y = lat * ARCSEC_PER_DEGREE - PIXEL_CENTRE;
  const column = Math.floor(x);
  const row = Math.floor(y);
  return bilinear((across, along) => maskPixel(cells, layer, column + across, row + along), x - column, y - row);
};

/**
 * The forest's share of every pixel of a tile, row by row, sampled at the pixel centres the tile's heights are: the forest's outline runs where the bilinear share is one half, halfway between a marked and an unmarked mask pixel, and the share rises across it within one tile pixel, so a forest's edge is drawn crisp at every zoom rather than smeared over a whole mask pixel; a tile pixel wider than a mask pixel keeps the bilinear share.
 * @param {Tile} tile - the tile
 * @param {readonly LandscapeCell[]} cells - the cells under it
 * @returns {Float32Array} one share per pixel
 */
const forestShares = (tile, cells) => {
  // The arc seconds a tile pixel spans east to west, over which the bilinear share changes by as much at the outline.
  const soft = Math.min((2 * DEGREES_PER_HALF_TURN * ARCSEC_PER_DEGREE) / (TILE_PX * 2 ** tile.z), 1);
  return Float32Array.from(
    tileHeights(tile, (lon, lat) => maskShare(cells, "forest", lon, lat)),
    (share) => ramp(share, lerp(OUTLINE_SHARE, 0, soft), lerp(OUTLINE_SHARE, 1, soft)),
  );
};

/**
 * Whether the drape keeps each pixel of a tile: every one for a whole drape, its mask's for a masked one, none for none.
 * @param {Drape} drape - the drape of the tile on the loaded terrain
 * @returns {Uint8Array} 1 to keep, 0 to clear, per pixel
 */
const keptPixels = (drape) => {
  switch (drape.kind) {
    case "whole": {
      return new Uint8Array(TILE_PX * TILE_PX).fill(1);
    }
    case "none": {
      return new Uint8Array(TILE_PX * TILE_PX);
    }
    case "masked": {
      return drape.keep;
    }
    default: {
      throw unreachable(drape);
    }
  }
};

/**
 * Placed meshes in deck's binary form: deck's mesh layer reads a mesh's turn and stretch only through its model matrix when they are given per item, so each item's matrix is made here, as deck makes it from a yaw about the upright axis and a stretch along the mesh's own axes.
 * @param {readonly {at: number[], scale: number[], yaw: number}[]} items - each item's base, its stretch across, along and up, m, and its yaw, degrees anticlockwise
 * @returns {Placed} the placed meshes
 */
const placedOf = (items) => {
  const placed = {
    count: items.length,
    at: new Float64Array(items.length * XYZ),
    matrix: new Float32Array(items.length * MATRIX_SIZE),
  };
  for (const [k, { at, scale, yaw }] of items.entries()) {
    const [across, along, up] = /** @type {[number, number, number]} */ (scale);
    const [cos, sin] = [Math.cos(yaw * RAD_PER_DEG), Math.sin(yaw * RAD_PER_DEG)];
    placed.at.set(at, k * XYZ);
    placed.matrix.set(
      [across * cos, across * sin, 0, -along * sin, along * cos, 0, 0, 0, up, 0, 0, 0],
      k * MATRIX_SIZE,
    );
  }
  return placed;
};

// --- the trees ----------------------------------------------------------------------------------------------------

// CHOICE rendering: the scene's conifers stand only on pixels the mapped forest mask marks, this many on each, between this least and greatest height, their crown this share of their height across and their trunk this far into the drawn terrain, m; they stand within this distance of the guest, who asks for them anew once it moved this far, m.
export const TREE_LOOK = Object.freeze({
  perPixel: 3,
  lowM: 12,
  highM: 24,
  crownShare: 0.38,
  sinkM: 2,
  nearM: 900,
  refreshM: 150,
});
// The repeatable pseudo-random shares of a tree: a whole number's sine stretched by these weights, its fraction kept; per pixel the indices stay below a cell's side, where the sine is exact enough.
const SCATTER = Object.freeze({
  column: 12.9898,
  row: 78.233,
  draw: 37.719,
  stretch: 43_758.5453,
});
// A tree draws three shares: its place across and along its pixel, and its height; its turn is a fourth.
const SHARES_PER_TREE = 4;
const FULL_TURN_DEG = 2 * DEGREES_PER_HALF_TURN;
// The clearings are binned on a grid of this many degrees, about a hundred metres in the Alps.
const BIN_DEG = 0.001;
const BIN_STRIDE = 1_000_000;

/**
 * A polygon of points in one plane's coordinates.
 * @typedef {readonly (readonly [number, number])[]} Polygon
 */
/**
 * A clearing where no tree stands: a polygon of lon and lat points.
 * @typedef {Polygon} Clearing
 */
/**
 * The clearings of the loaded landscape, binned by place: each bin's polygons.
 * @typedef {Map<number, Clearing[]>} Clearings
 */
/**
 * A lift's lane, where no tree stands.
 * @typedef {object} Lane
 * @property {readonly (readonly [number, number])[]} line - its line in plan, lon and lat, from station to station
 * @property {number} half - its half width, m
 */
/**
 * How the ski scene lays its landscape out: every lift's lane, where no tree stands, the snow cannons that stand, and the planner's merge distance, m, whose share the rocks and bushes keep from what was placed before them.
 * @typedef {{lanes: ReadonlyArray<Lane>, cannons: ReadonlyArray<Cannon>, merge: number}} Layout
 */

/**
 * The repeatable share of one draw of a pixel's tree.
 * @param {number} column - the pixel's column in its cell
 * @param {number} row - the pixel's row in its cell
 * @param {number} draw - the draw, its tree's number times the draws per tree plus the draw
 * @returns {number} the share, from 0 to 1
 */
const shareOf = (column, row, draw) => {
  const value = Math.sin(column * SCATTER.column + row * SCATTER.row + draw * SCATTER.draw) * SCATTER.stretch;
  return value - Math.floor(value);
};

/**
 * The key of a bin of the clearings.
 * @param {number} column - the bin's column, floor(lon / size)
 * @param {number} row - the bin's row, floor(lat / size)
 * @returns {number} its key
 */
const binKey = (column, row) => column * BIN_STRIDE + row;

// A flat list of lon and lat holds two numbers per point.
const LONLAT = 2;

/**
 * The points of a flat list of lon and lat.
 * @param {readonly number[]} flat - lon, lat, lon, lat, …
 * @returns {[number, number][]} the points
 */
const pairsOf = (flat) =>
  Array.from({ length: flat.length / LONLAT }, (_unused, k) => [
    numberAt(flat, LONLAT * k),
    numberAt(flat, LONLAT * k + 1),
  ]);

/**
 * The key of the bin holding a point.
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {number} its key
 */
const binAt = (lon, lat) => binKey(Math.floor(lon / BIN_DEG), Math.floor(lat / BIN_DEG));

/**
 * The bounds of a polygon's points.
 * @param {Clearing} polygon - the polygon
 * @returns {Box} its bounds
 */
const boundsOf = (polygon) => {
  const lons = polygon.map(([lon]) => lon);
  const lats = polygon.map(([, lat]) => lat);
  return {
    west: Math.min(...lons),
    south: Math.min(...lats),
    east: Math.max(...lons),
    north: Math.max(...lats),
  };
};

/**
 * The keys of every bin a box reaches.
 * @param {Box} box - the box
 * @returns {number[]} their keys
 */
const binsOver = ({ west, south, east, north }) => {
  const keys = [];
  for (let column = Math.floor(west / BIN_DEG); column <= Math.floor(east / BIN_DEG); column += 1) {
    for (let row = Math.floor(south / BIN_DEG); row <= Math.floor(north / BIN_DEG); row += 1) {
      keys.push(binKey(column, row));
    }
  }
  return keys;
};

/**
 * File an item under every bin its polygon's box reaches.
 * @template T
 * @param {Map<number, T[]>} bins - the bins, which this extends
 * @param {Clearing} polygon - the item's polygon
 * @param {T} item - the item
 */
const fileUnder = (bins, polygon, item) => {
  for (const key of binsOver(boundsOf(polygon))) {
    memo(bins, key, () => []).push(item);
  }
};

/**
 * The quadrilateral a strip along a segment covers, half its width either side of it.
 * @param {readonly [number, number]} from - one end, lon and lat
 * @param {readonly [number, number]} to - the other end
 * @param {number} half - half the strip's width, m
 * @returns {Clearing} the quadrilateral
 */
const segmentClearing = ([lon0, lat0], [lon1, lat1], half) => {
  const metresPerLon = metresPerLonAt(lat0);
  const [east, north] = metresBetween([lon0, lat0], [lon1, lat1]);
  const length = Math.max(Math.hypot(east, north), Number.EPSILON);
  // Across the segment, a quarter turn from it.
  const [acrossLon, acrossLat] = [
    ((north / length) * half) / metresPerLon,
    ((-east / length) * half) / METRES_PER_DEGREE,
  ];
  return [
    [lon0 + acrossLon, lat0 + acrossLat],
    [lon1 + acrossLon, lat1 + acrossLat],
    [lon1 - acrossLon, lat1 - acrossLat],
    [lon0 - acrossLon, lat0 - acrossLat],
  ];
};

/**
 * The clearings of the loaded landscape where no tree stands: every piece of the planner's earthwork, a piste with its banks, a tunnel portal's or a station's platform or the cut under a rope leaving a station, every lift's lane, each segment of its line a strip its half width either side, so no carrier or rope passes through a crown, and every lake's water.
 * @param {readonly {rows: readonly (readonly (readonly number[])[])[]}[]} pieces - the planner's earthwork, each piece's rows of four points across it from bank to bank
 * @param {readonly Lane[]} lanes - every lift's lane
 * @param {readonly SkiLake[]} lakes - the planner's lakes
 * @returns {Clearings} the clearings, binned
 */
export const clearingsOf = (pieces, lanes, lakes) => {
  /** @type {Clearings} */
  const clearings = new Map();
  /**
   * File a clearing under every bin it reaches.
   * @param {Clearing} polygon - the clearing
   */
  const file = (polygon) => {
    fileUnder(clearings, polygon, polygon);
  };
  for (const { rows } of pieces) {
    for (const [k, row] of rows.slice(0, -1).entries()) {
      // Out along one row and back along the next: a vertex row's four points lie on one line, and an end row's middle two are its end bank's toes, so the outline holds the end banks too.
      const outline = [...row, ...itemAt(rows, k + 1).toReversed()];
      file(outline.map((point) => /** @type {[number, number]} */ ([numberAt(point, 0), numberAt(point, 1)])));
    }
  }
  for (const { line, half } of lanes) {
    for (const [k, from] of line.slice(0, -1).entries()) {
      file(segmentClearing(from, itemAt(line, k + 1), half));
    }
  }
  for (const { water } of lakes) {
    for (const fan of water) {
      file(pairsOf(fan));
    }
  }
  return clearings;
};

/**
 * Whether a point lies inside a polygon, by the even-odd rule, both in lon and lat or both in the same plane coordinates.
 * @param {Polygon} polygon - the polygon
 * @param {number} lon - the point's longitude, or its first coordinate
 * @param {number} lat - its latitude, or its second coordinate
 * @returns {boolean} true inside
 */
const isInside = (polygon, lon, lat) =>
  polygon.filter((point, k) => {
    const [lon0, lat0] = point;
    const [lon1, lat1] = itemAt(polygon, (k + 1) % polygon.length);
    return lat0 > lat !== lat1 > lat && lon < lon0 + ((lat - lat0) * (lon1 - lon0)) / (lat1 - lat0);
  }).length %
    2 ===
  1;

/**
 * Whether a point lies in a clearing.
 * @param {Clearings} clearings - the clearings
 * @param {number} lon - longitude
 * @param {number} lat - latitude
 * @returns {boolean} true where no tree stands
 */
const isCleared = (clearings, lon, lat) => {
  const near = clearings.get(binAt(lon, lat));
  if (near === undefined) {
    return false;
  } else if (Array.isArray(near)) {
    return near.some((polygon) => isInside(polygon, lon, lat));
  } else {
    throw unreachable(near);
  }
};

/**
 * The trees of one forest pixel of a cell: each at a repeatable place inside the pixel, with its height and turn.
 * @param {LandscapeCell} cell - the cell
 * @param {number} column - the pixel's column, west to east
 * @param {number} row - the pixel's row, north to south
 * @returns {{lon: number, lat: number, height: number, turn: number}[]} the trees
 */
const pixelTrees = (cell, column, row) =>
  Array.from({ length: TREE_LOOK.perPixel }, (_unused, tree) => {
    const share = (/** @type {number} */ draw) => shareOf(column, row, tree * SHARES_PER_TREE + draw);
    return {
      lon: cell.box.west + (column + share(0)) / ARCSEC_PER_DEGREE,
      lat: cell.box.north - (row + share(1)) / ARCSEC_PER_DEGREE,
      height: TREE_LOOK.lowM + share(2) * (TREE_LOOK.highM - TREE_LOOK.lowM),
      turn: share(SHARES_PER_TREE - 1) * FULL_TURN_DEG,
    };
  });

/**
 * The pixels of a cell within a box that the water mask leaves dry, on the forest or off it.
 * @param {LandscapeCell} cell - the cell
 * @param {Box} box - the box
 * @param {0 | 1} forest - 1 for the pixels the forest mask marks, 0 for the open ground beside them
 * @returns {{column: number, row: number}[]} their columns and rows
 */
const dryPixels = (cell, box, forest) => {
  const columns = [box.west, box.east].map((lon) => Math.floor((lon - cell.box.west) * ARCSEC_PER_DEGREE));
  const rows = [box.north, box.south].map((lat) => Math.floor((cell.box.north - lat) * ARCSEC_PER_DEGREE));
  const [west, east] = columns.map((column) => Math.min(Math.max(column, 0), MASK_SIDE - 1));
  const [north, south] = rows.map((row) => Math.min(Math.max(row, 0), MASK_SIDE - 1));
  const pixels = [];
  for (let row = Number(north); row <= Number(south); row += 1) {
    for (let column = Number(west); column <= Number(east); column += 1) {
      const pixel = row * MASK_SIDE + column;
      pixels.push({
        column,
        row,
        isWanted: numberAt(cell.masks.forest, pixel) === forest && numberAt(cell.masks.water, pixel) === 0,
      });
    }
  }
  return pixels.filter(({ isWanted }) => isWanted);
};

/**
 * The box within a reach of a point.
 * @param {readonly [number, number]} at - the point, lon and lat
 * @param {number} reach - the reach, m
 * @returns {Box} the box
 */
const reachBox = ([lon, lat], reach) => {
  const [reachLon, reachLat] = [reach / metresPerLonAt(lat), reach / METRES_PER_DEGREE];
  return {
    west: lon - reachLon,
    south: lat - reachLat,
    east: lon + reachLon,
    north: lat + reachLat,
  };
};

/**
 * How far apart two places lie in plan, m.
 * @param {{lon: number, lat: number}} first - one place
 * @param {{lon: number, lat: number}} second - the other
 * @returns {number} metres
 */
const metresApart = (first, second) => distanceBetween([first.lon, first.lat], [second.lon, second.lat]);

/**
 * The places within a distance of a place: the places binned in squares twice as wide as the distance on one scale of longitude, their mean latitude's, so each is measured only against the squares round its own whatever the scale's error over the places.
 * @template {{lon: number, lat: number}} T
 * @param {readonly T[]} places - the places
 * @param {number} reach - the distance, m
 * @returns {(place: {lon: number, lat: number}) => T[]} the places within the distance of a place
 */
const placesNear = (places, reach) => {
  const side = 2 * reach;
  const metresPerLon = metresPerLonAt(places.reduce((sum, { lat }) => sum + lat, 0) / Math.max(places.length, 1));
  /**
   * The square a place lies in.
   * @param {{lon: number, lat: number}} place - the place
   * @returns {[number, number]} its column and row
   */
  const squareOf = ({ lon, lat }) => [
    Math.floor((lon * metresPerLon) / side),
    Math.floor((lat * METRES_PER_DEGREE) / side),
  ];
  /** @type {Map<string, T[]>} */
  const squares = new Map();
  for (const place of places) {
    memo(squares, squareOf(place).join(":"), () => []).push(place);
  }
  return (place) => {
    const [column, row] = squareOf(place);
    return [-1, 0, 1]
      .flatMap((east) => [-1, 0, 1].map((north) => squares.get(`${String(column + east)}:${String(row + north)}`)))
      .flatMap((square) => [square].filter((found) => found !== undefined).flat())
      .filter((other) => metresApart(place, other) <= reach);
  };
};

/**
 * Where the things of the landscape stand near a point: the point, lon and lat, the drawn terrain's height and where nothing stands.
 * @typedef {{at: Readonly<[number, number]>, heightAt: (lon: number, lat: number) => number, clearings: Clearings}} Ground
 */

/**
 * The things of the landscape that stand on the drawn terrain: beyond every clearing, on the loaded terrain, each with the drawn terrain's height under it.
 * @template {{lon: number, lat: number}} T
 * @param {readonly T[]} things - the things
 * @param {Pick<Ground, "heightAt" | "clearings">} ground - the drawn terrain's height, NaN beyond the loaded terrain, and where nothing stands
 * @returns {(T & {ground: number})[]} the things that stand
 */
const grounded = (things, { heightAt, clearings }) =>
  things
    .filter((thing) => !isCleared(clearings, thing.lon, thing.lat))
    .map((thing) => ({ ...thing, ground: heightAt(thing.lon, thing.lat) }))
    .filter(({ ground }) => !Number.isNaN(ground));

/**
 * The things within the trees' distance of a point.
 * @template {{lon: number, lat: number}} T
 * @param {readonly T[]} things - the things
 * @param {Readonly<[number, number]>} at - the point, lon and lat
 * @returns {T[]} the things near it
 */
const nearTo = (things, [lon, lat]) => things.filter((thing) => metresApart(thing, { lon, lat }) <= TREE_LOOK.nearM);

/**
 * The things of the landscape that stand near a point: those near it (nearTo) that stand on the drawn terrain (grounded).
 * @template {{lon: number, lat: number}} T
 * @param {readonly T[]} things - the things
 * @param {Ground} ground - the point, the drawn terrain's height, NaN beyond the loaded terrain, and where nothing stands
 * @returns {(T & {ground: number})[]} the things that stand
 */
const standing = (things, ground) => grounded(nearTo(things, ground.at), ground);

// Owner design: a snow cannon stands every this many metres along each slope's left edge looking downhill, by the very stepping its piste markers stand by. CHOICE drawing: its foot stands this far beyond the marker line on that edge, m, so the cannon never stands on the piste or on a marker; nothing else stands within this reach of its foot, m, judged at its foot and this many places round it, and no signpost within the merge distance.
export const CANNON_LOOK = Object.freeze({
  stepM: 150,
  outM: 2.5,
  reachM: 3,
  ring: 12,
});

/**
 * The ski scene's trees near a point: on every pixel the mapped forest mask marks, never on water, a few conifers at repeatable places, each standing on the drawn terrain, beyond every clearing, with no crown over a snow cannon's footprint, and within the trees' distance of the point.
 * @param {object} args - where and on what the trees stand
 * @param {readonly LandscapeCell[]} args.cells - the loaded cells
 * @param {readonly [number, number]} args.at - the point, lon and lat
 * @param {(lon: number, lat: number) => number} args.heightAt - the drawn terrain's height, NaN beyond the loaded terrain
 * @param {Clearings} args.clearings - where no tree stands
 * @param {readonly Cannon[]} args.cannons - the cannons that stand, which every tree gives way round
 * @returns {Placed} the trees
 */
export const forestTrees = ({ cells, at, heightAt, clearings, cannons }) => {
  const box = reachBox(at, TREE_LOOK.nearM);
  const trees = standing(
    cells
      .filter((cell) => overlaps(cell.box, box))
      .flatMap((cell) => dryPixels(cell, box, 1).flatMap(({ column, row }) => pixelTrees(cell, column, row))),
    { at, heightAt, clearings },
  ).filter((tree) =>
    cannons.every(
      (cannon) => metresApart(tree, cannon) > CANNON_LOOK.reachM + (tree.height * TREE_LOOK.crownShare) / 2,
    ),
  );
  return placedOf(
    trees.map(({ lon: treeLon, lat: treeLat, height, turn, ground }) => ({
      at: [treeLon, treeLat, ground - TREE_LOOK.sinkM],
      scale: [height * TREE_LOOK.crownShare, height * TREE_LOOK.crownShare, height + TREE_LOOK.sinkM],
      yaw: turn,
    })),
  );
};

// --- the snow cannons ---------------------------------------------------------------------------------------------

/**
 * What else stands where a snow cannon would: every station's protected box, its corners round it, and the foot of every signpost, lon and lat.
 * @typedef {{boxes: ReadonlyArray<Polygon>, signs: ReadonlyArray<readonly [number, number]>}} Taken
 */

/**
 * The places of a cannon's footprint: its foot and the places round it at a reach.
 * @param {{lon: number, lat: number}} foot - the cannon's foot
 * @param {number} reach - the reach, m
 * @returns {[number, number][]} the places, lon and lat
 */
const footprintOf = ({ lon, lat }, reach) => [
  [lon, lat],
  ...Array.from({ length: CANNON_LOOK.ring }, (_unused, k) => {
    const angle = (2 * Math.PI * k) / CANNON_LOOK.ring;
    return /** @type {[number, number]} */ ([
      lon + (reach * Math.cos(angle)) / metresPerLonAt(lat),
      lat + (reach * Math.sin(angle)) / METRES_PER_DEGREE,
    ]);
  }),
];

/**
 * The ski scene's snow cannons, placed before its bushes and rocks: of the places along the slopes' left edges where the markers' stepping stands them (cannonSitesOf), those whose footprint meets no lift lane, lake or station's protected box and with no signpost within the merge distance; a place where anything stands holds none, and no cannon moves to make room.
 * @param {object} args - where the cannons would stand and what else stands there
 * @param {readonly Cannon[]} args.sites - the places along the slopes' left edges
 * @param {ReadonlyArray<Lane>} args.lanes - every lift's lane
 * @param {readonly import("./protocol.mjs").SkiLake[]} args.lakes - the lakes
 * @param {Taken} args.taken - the stations' protected boxes and the signposts' feet
 * @param {number} args.merge - the planner's merge distance, m
 * @returns {Cannon[]} the cannons
 */
export const cannonsOf = ({ sites, lanes, lakes, taken, merge }) => {
  const clearings = clearingsOf([], lanes, lakes);
  for (const box of taken.boxes) {
    fileUnder(clearings, box, box);
  }
  const signs = placesNear(
    taken.signs.map(([lon, lat]) => ({ lon, lat })),
    merge,
  );
  return sites.filter(
    (site) =>
      footprintOf(site, CANNON_LOOK.reachM).every(([lon, lat]) => !isCleared(clearings, lon, lat)) &&
      signs(site).length === 0,
  );
};

/**
 * The places along one slope's left edge whose cannon stands on no other slope's belt: every place of its footprint lies off every belt but its own slope's, so no cannon stands on a piste that runs close beside that edge without meeting it.
 * @param {readonly Cannon[]} sites - the places along the slope's left edge
 * @param {{own: Clearings, belts: Clearings}} on - the slope's own belt and every slope's belt
 * @returns {Cannon[]} the places off the other slopes' belts
 */
export const offOtherBelts = (sites, { own, belts }) =>
  sites.filter((site) =>
    footprintOf(site, CANNON_LOOK.reachM).every(
      ([lon, lat]) => !isCleared(belts, lon, lat) || isCleared(own, lon, lat),
    ),
  );

// --- the rocks and bushes -----------------------------------------------------------------------------------------

// CHOICE drawing: on the open ground beside the forest, never on water, a rock and a bush each stand on a share of the mask's pixels that follows the grade of the fall line there, judged this far either way, m: a bush's share falls linearly from its level ground share to none at its gone grade, and a rock's rises from its level ground share to its steep share at its steep grade by this power of its way there and holds beyond, so bushes stand the more the flatter and rocks the more the steeper, the rocks ever faster on steep ground; bushes stand only below this height, m. Each stands at a repeatable place inside its pixel, so they lie far sparser than a forest's trees; a rock is a bush's to a full tree's height high, from the lowest bush to the tallest tree, a bush this share of a tree's height high at most and this share of that at least, each sized by its size draw raised to this power, so most are small and the big ones few, each as wide as it is high, and each reaches this share of its height into the drawn terrain; each keeps this share of the merge distance from what was placed before it.
export const OPEN_LOOK = Object.freeze({
  gradeStepM: 20,
  bushFlat: 0.24,
  bushGoneGrade: 0.9,
  rockFlat: 0.01,
  rockSteep: 0.4,
  rockSteepGrade: 1.2,
  rockRise: 2,
  bushBelowM: 2300,
  bushHeight: 0.25,
  bushLowShare: 0.5,
  sizePower: 3,
  sinkShare: 0.2,
  spacingShare: 0.5,
});
// The draws of a pixel's rock and then its bush follow its trees' draws, so neither repeats a tree's place: whether it stands, its place across and along the pixel, its size, its turn and its place in its kind's order.
const OPEN_SHARES = Object.freeze({
  stands: 0,
  east: 1,
  south: 2,
  size: 3,
  turn: 4,
  order: 5,
});
const OPEN_DRAW = TREE_LOOK.perPixel * SHARES_PER_TREE;
const BUSH_DRAW = OPEN_DRAW + Object.keys(OPEN_SHARES).length;
// The height of the lowest rock, m: a quarter of the lowest tree.
const ROCK_LOW_M = TREE_LOOK.lowM * OPEN_LOOK.bushHeight;
// The heights each kind of the open ground spans, m: a rock from the lowest rock to the tallest tree, a bush from its share of the lowest rock to its share of the tallest tree.
const OPEN_HEIGHTS = Object.freeze({
  rock: Object.freeze({ low: ROCK_LOW_M, high: TREE_LOOK.highM }),
  bush: Object.freeze({ low: ROCK_LOW_M * OPEN_LOOK.bushLowShare, high: TREE_LOOK.highM * OPEN_LOOK.bushHeight }),
});
// Whether a rock stands depends on the bushes within its spacing, and whether those stand on the bushes within their spacing.
const ORDER_REACH = 2;

/**
 * The shares of the open ground's pixels a rock and a bush stand on where the fall line has a grade: bushes the more the flatter and rocks the more the steeper, the rocks ever faster, each a continuous function of the grade.
 * @param {number} grade - the fall line's grade, rise over run
 * @returns {{rock: number, bush: number}} the shares
 */
export const openShares = (grade) => ({
  rock:
    OPEN_LOOK.rockFlat +
    (OPEN_LOOK.rockSteep - OPEN_LOOK.rockFlat) * ramp(grade, 0, OPEN_LOOK.rockSteepGrade) ** OPEN_LOOK.rockRise,
  bush: OPEN_LOOK.bushFlat * (1 - ramp(grade, 0, OPEN_LOOK.bushGoneGrade)),
});
// The most of the pixels each kind ever stands on, at the grade its share is greatest.
const MOST_SHARES = Object.freeze({
  rock: Math.max(OPEN_LOOK.rockFlat, OPEN_LOOK.rockSteep),
  bush: OPEN_LOOK.bushFlat,
});

/**
 * The grade of the fall line of the drawn terrain at a point: the steepest rise over run of its central differences east and north, NaN where one of them lies beyond the loaded terrain.
 * @param {(lon: number, lat: number) => number} heightAt - the drawn terrain's height, NaN beyond the loaded terrain
 * @param {{lon: number, lat: number}} place - the point
 * @returns {number} the grade
 */
const fallGrade = (heightAt, { lon, lat }) => {
  const step = OPEN_LOOK.gradeStepM;
  const [stepLon, stepLat] = [step / metresPerLonAt(lat), step / METRES_PER_DEGREE];
  return Math.hypot(
    (heightAt(lon + stepLon, lat) - heightAt(lon - stepLon, lat)) / (2 * step),
    (heightAt(lon, lat + stepLat) - heightAt(lon, lat - stepLat)) / (2 * step),
  );
};

// --- the bare rock of steep ground and the scene's tiles -----------------------------------------------------------

// CHOICE rendering: steep ground shows bare rock instead of snow, its grade judged as the open ground's is (fallGrade) and sampled on a lattice of the tile every this many of its pixels, whose nodes lie on whole multiples of that step, so two tiles agree on their shared edge: none below the snow's angle and whole above the rock's, degrees, the grade bent by up to this much either way by a noise this many arc seconds across, so the edge breaks into ribs; rock just bared is a light grey that darkens to its full tone over this share of its band, the full tone between a warm and a cool rock by a noise this many arc seconds across.
const WALL_LOOK = Object.freeze({
  latticePx: 16,
  snowDeg: 35,
  rockDeg: 50,
  bendGrade: 0.08,
  bendArcsec: 2,
  darkShare: 0.6,
  toneArcsec: 4,
  hex: Object.freeze({ light: "#77736c", warm: "#3d3832", cool: "#3a4152" }),
});
// The grades the rock bares from and is whole at.
const WALL_GRADES = Object.freeze({
  from: Math.tan(WALL_LOOK.snowDeg * RAD_PER_DEG),
  to: Math.tan(WALL_LOOK.rockDeg * RAD_PER_DEG),
});
const WALL_RGB = Object.freeze({
  light: rgbOf(WALL_LOOK.hex.light),
  warm: rgbOf(WALL_LOOK.hex.warm),
  cool: rgbOf(WALL_LOOK.hex.cool),
});
const FLOOR_RGB = rgbOf(FOREST_FLOOR.hex);
// The lattice's nodes along a tile's side, both edges included.
const LATTICE_SIDE = TILE_PX / WALL_LOOK.latticePx + 1;
// The draws of the two noises follow every draw of a pixel's things; their grid's indices reach some hundred thousand, where the sine stays exact far below the noise's own steps.
const NOISE_FROM = BUSH_DRAW + Object.keys(OPEN_SHARES).length;
const NOISE_DRAW = Object.freeze({ bend: NOISE_FROM, tone: NOISE_FROM + 1 });
// A pixel's alpha follows its red, green and blue.
const ALPHA_AT = 3;

/**
 * A smooth noise from 0 to 1 at a point of a grid: the repeatable shares of the four nodes round it, blended across and along by eased shares, so it has no kink at a node.
 * @param {number} x - the point across, in the grid's steps
 * @param {number} y - the point along, in the grid's steps
 * @param {number} draw - the noise's draw
 * @returns {number} the noise
 */
const valueNoise = (x, y, draw) => {
  const [column, row] = [Math.floor(x), Math.floor(y)];
  return bilinear((across, along) => shareOf(column + across, row + along, draw), eased(x - column), eased(y - row));
};

/**
 * The lattice of a tile: at each node the fall line's grade bent by its noise, and the rock's tone; a node beyond the loaded terrain has no grade.
 * @param {Tile} tile - the tile
 * @param {(lon: number, lat: number) => number} heightAt - the terrain, NaN beyond the loaded terrain
 * @returns {{grade: Float64Array, tone: Float64Array}} the nodes' grades and tones, row by row from the north-west
 */
const wallLattice = (tile, heightAt) => {
  const grade = new Float64Array(LATTICE_SIDE * LATTICE_SIDE);
  const tone = new Float64Array(LATTICE_SIDE * LATTICE_SIDE);
  for (let row = 0; row < LATTICE_SIDE; row += 1) {
    const lat = tileLat(tile.y + (row * WALL_LOOK.latticePx) / TILE_PX, tile.z);
    for (let column = 0; column < LATTICE_SIDE; column += 1) {
      const lon = tileLon(tile.x + (column * WALL_LOOK.latticePx) / TILE_PX, tile.z);
      const [x, y] = [lon * ARCSEC_PER_DEGREE, lat * ARCSEC_PER_DEGREE];
      const bend = 2 * valueNoise(x / WALL_LOOK.bendArcsec, y / WALL_LOOK.bendArcsec, NOISE_DRAW.bend) - 1;
      grade[row * LATTICE_SIDE + column] = fallGrade(heightAt, { lon, lat }) + WALL_LOOK.bendGrade * bend;
      tone[row * LATTICE_SIDE + column] = valueNoise(
        x / WALL_LOOK.toneArcsec,
        y / WALL_LOOK.toneArcsec,
        NOISE_DRAW.tone,
      );
    }
  }
  return { grade, tone };
};

/**
 * A lattice's value at a tile pixel's centre, bilinear between the four nodes round it.
 * @param {Float64Array} values - the lattice's values, row by row from the north-west
 * @param {number} pixel - the pixel, row by row from the north-west
 * @returns {number} the value, NaN where a node round it has none
 */
const latticeAt = (values, pixel) => {
  const u = ((pixel % TILE_PX) + PIXEL_CENTRE) / WALL_LOOK.latticePx;
  const v = (Math.floor(pixel / TILE_PX) + PIXEL_CENTRE) / WALL_LOOK.latticePx;
  const [column, row] = [Math.floor(u), Math.floor(v)];
  return bilinear(
    (across, along) => numberAt(values, (row + along) * LATTICE_SIDE + column + across),
    u - column,
    v - row,
  );
};

/**
 * How far a tile pixel's rock bares through its band, from none to whole: none on a tile whose every node lies below the band, and none where a node round the pixel lies beyond the loaded terrain, whose grade no one knows.
 * @param {{grade: Float64Array, tone: Float64Array}} lattice - the tile's lattice
 * @param {number} pixel - the pixel, row by row from the north-west
 * @param {boolean} isSteep - whether any node of the tile lies above the band's start
 * @returns {number} the share, from 0 to 1
 */
const bareAt = (lattice, pixel, isSteep) => {
  const grade = latticeAt(lattice.grade, pixel);
  const isKnown = isSteep && Number.isFinite(grade);
  if (isKnown) {
    return ramp(grade, WALL_GRADES.from, WALL_GRADES.to);
  } else if (!isKnown) {
    return 0;
  } else {
    throw unreachable(isKnown);
  }
};

/**
 * One pixel of a landscape tile: the forest floor over the bare rock, composited over each other and kept where the drape keeps the pixel.
 * @param {{forest: number, bare: number, tone: number, kept: number}} pixel - the forest floor's alpha, how far the rock bares, the rock's tone from warm to cool, and 1 where the drape keeps the pixel
 * @returns {number[]} its red, green, blue and alpha, 0 to 255
 */
const tilePixel = ({ forest, bare, tone, kept }) => {
  // The forest floor over the rock: as opaque as the floor, and the rest of the way as the rock is.
  const alpha = lerp(bare, 1, forest);
  const isShown = alpha > 0 && kept > 0;
  if (isShown) {
    const dark = Math.min(bare / WALL_LOOK.darkShare, 1);
    return [
      ...FLOOR_RGB.map((floor, k) => {
        const full = lerp(numberAt(WALL_RGB.warm, k), numberAt(WALL_RGB.cool, k), tone);
        const rock = lerp(numberAt(WALL_RGB.light, k), full, dark);
        return lerp(rock, floor, forest / alpha);
      }),
      CHANNEL_MAX * alpha,
    ];
  } else if (!isShown) {
    return [0, 0, 0, 0];
  } else {
    throw unreachable(isShown);
  }
};

/**
 * The raster of one tile of the ski scene: the forest floor's tint, its share of each pixel bilinear between the mask's pixel centres, over the bare rock of the tile's steep ground, shown only where the drape keeps the pixel, on the loaded terrain. The lakes are sheets of their own, never painted.
 * @param {object} args - the tile and what it shows
 * @param {Tile} args.tile - the tile
 * @param {readonly LandscapeCell[]} args.cells - the cells under it
 * @param {Drape} args.drape - its drape on the loaded terrain
 * @param {(lon: number, lat: number) => number} args.heightAt - the terrain the drape lies on, NaN beyond the loaded terrain
 * @returns {Uint8ClampedArray<ArrayBuffer> | null} its RGBA pixels, null where it shows nothing
 */
export const landscapePixels = ({ tile, cells, drape, heightAt }) => {
  const kept = keptPixels(drape);
  const shares = forestShares(tile, cells);
  const lattice = wallLattice(tile, heightAt);
  const isSteep = lattice.grade.some((grade) => grade > WALL_GRADES.from);
  const rgba = new Uint8ClampedArray(TILE_PX * TILE_PX * RGBA);
  const shown = Array.from(kept, (flag, pixel) => {
    const values = tilePixel({
      forest: FOREST_FLOOR.alpha * numberAt(shares, pixel),
      bare: bareAt(lattice, pixel, isSteep),
      tone: latticeAt(lattice.tone, pixel),
      kept: flag,
    });
    rgba.set(values, RGBA * pixel);
    return numberAt(values, ALPHA_AT) > 0;
  }).filter(Boolean).length;
  if (shown > 0) {
    return rgba;
  } else if (shown === 0) {
    return null;
  } else {
    throw new Error("unreachable: a tile shows some pixel or none");
  }
};

/**
 * A thing of the open ground: a rock or a bush at a repeatable place, with its height and turn, the draw that decides whether it stands and its place in its kind's order.
 * @typedef {{kind: "rock" | "bush", lon: number, lat: number, height: number, turn: number, stands: number, order: number}} OpenThing
 */

/**
 * The rock and the bush one pixel of open ground may hold: each whose draw lies below the most of the pixels its kind ever stands on.
 * @param {LandscapeCell} cell - the cell
 * @param {number} column - the pixel's column, west to east
 * @param {number} row - the pixel's row, north to south
 * @returns {OpenThing[]} the things
 */
const pixelOpenThings = (cell, column, row) =>
  /** @type {const} */ ([
    { kind: "rock", draw: OPEN_DRAW },
    { kind: "bush", draw: BUSH_DRAW },
  ])
    .filter(({ kind, draw }) => shareOf(column, row, draw + OPEN_SHARES.stands) < MOST_SHARES[kind])
    .map(({ kind, draw }) => {
      const share = (/** @type {number} */ k) => shareOf(column, row, draw + k);
      const { low, high } = OPEN_HEIGHTS[kind];
      return {
        kind,
        lon: cell.box.west + (column + share(OPEN_SHARES.east)) / ARCSEC_PER_DEGREE,
        lat: cell.box.north - (row + share(OPEN_SHARES.south)) / ARCSEC_PER_DEGREE,
        height: low + share(OPEN_SHARES.size) ** OPEN_LOOK.sizePower * (high - low),
        turn: share(OPEN_SHARES.turn) * FULL_TURN_DEG,
        stands: share(OPEN_SHARES.stands),
        order: share(OPEN_SHARES.order),
      };
    });

/**
 * The things of one kind that stand in the order of placement: none within a spacing of a thing placed before its kind, and none within it of a thing of its own kind earlier in its order, so whether each stands depends only on the things round it and is the same wherever the guest is.
 * @template {{lon: number, lat: number, order: number}} T
 * @param {readonly T[]} things - the things of the kind
 * @param {readonly {lon: number, lat: number}[]} before - the things placed before the kind
 * @param {number} spacing - the spacing, m
 * @returns {T[]} the things that stand
 */
const placedInOrder = (things, before, spacing) => {
  const earlier = placesNear(before, spacing);
  const free = things.filter((thing) => earlier(thing).length === 0);
  const own = placesNear(free, spacing);
  return free.filter((thing) => own(thing).every((other) => other === thing || other.order > thing.order));
};

/**
 * The ski scene's rocks and bushes near a point, placed after its snow cannons: on the open ground the forest and the water masks leave, each kind on the share of the pixels the fall line's grade there gives it (openShares), at repeatable places, each standing on the drawn terrain beyond every clearing and within the trees' distance of the point, the bushes only below their height; first the bushes, then the rocks, none within their share of the merge distance of a cannon or of a thing placed before it (placedInOrder).
 * @param {object} args - where and on what they stand
 * @param {readonly LandscapeCell[]} args.cells - the loaded cells
 * @param {readonly [number, number]} args.at - the point, lon and lat
 * @param {(lon: number, lat: number) => number} args.heightAt - the drawn terrain's height, NaN beyond the loaded terrain
 * @param {Clearings} args.clearings - where nothing stands
 * @param {readonly Cannon[]} args.cannons - the cannons that stand
 * @param {number} args.merge - the planner's merge distance, m
 * @returns {{rocks: Placed, bushes: Placed}} the rocks and the bushes
 */
export const openGround = ({ cells, at, heightAt, clearings, cannons, merge }) => {
  const spacing = merge * OPEN_LOOK.spacingShare;
  const box = reachBox(at, TREE_LOOK.nearM + ORDER_REACH * spacing);
  const drawn = grounded(
    cells
      .filter((cell) => overlaps(cell.box, box))
      .flatMap((cell) => dryPixels(cell, box, 0).flatMap(({ column, row }) => pixelOpenThings(cell, column, row))),
    { heightAt, clearings },
  ).filter(
    (thing) =>
      thing.stands < openShares(fallGrade(heightAt, thing))[thing.kind] &&
      (thing.kind === "rock" || thing.ground < OPEN_LOOK.bushBelowM),
  );
  const bushes = placedInOrder(
    drawn.filter((thing) => thing.kind === "bush"),
    cannons,
    spacing,
  );
  const rocks = placedInOrder(
    drawn.filter((thing) => thing.kind === "rock"),
    [...cannons, ...bushes],
    spacing,
  );
  /**
   * The things of one kind near the point (nearTo), placed.
   * @param {readonly (OpenThing & {ground: number})[]} things - the things that stand
   * @returns {Placed} the things
   */
  const placed = (things) =>
    placedOf(
      nearTo(things, at).map(({ lon, lat, height, turn, ground }) => ({
        at: [lon, lat, ground - OPEN_LOOK.sinkShare * height],
        scale: [height, height, height * (1 + OPEN_LOOK.sinkShare)],
        yaw: turn,
      })),
    );
  return { rocks: placed(rocks), bushes: placed(bushes) };
};

// --- the lakes ----------------------------------------------------------------------------------------------------

// CHOICE rendering: the ski scene sinks its drawn terrain under a lake's water this far below the lake's level, less than the skis ride above the snow, so the guest skis on the ice and the water shows whole; the sheet's edge reaches this far down into the drawn terrain, so it never floats where the ground falls away beyond the lake's lowest shore, m.
export const LAKE_LOOK = Object.freeze({ sinkM: 0.05, edgeM: 3 });
// A fan holds three points at least, a polyline two.
const FAN_LEAST = 6;
const LINE_LEAST = 4;
// A water sheet's face looks straight up.
const UP = Object.freeze([0, 0, 1]);

/**
 * @typedef {import("./protocol.mjs").SkiLake} SkiLake
 * @typedef {import("./drape.mjs").TerrainRange} TerrainRange
 * @typedef {import("./meshes.mjs").Mesh} Mesh
 */
/**
 * @typedef {import("./drape.mjs").BasinRim} BasinRim
 */
/**
 * A piece of a lake's water as its basin is drawn from it: its polygon in the face's tiles (drape's faceTiles), true to scale in every direction, and its bounds in lon and lat.
 * @typedef {{polygon: Polygon, box: Box}} BasinPiece
 */
/**
 * A lake the scene draws: its bounds, the floor of its basin, the points of its water and every piece of its water filed by place.
 * @typedef {{box: Box, floor: number, points: Clearing, bins: Map<number, BasinPiece[]>}} LakeBasin
 */
/**
 * The ski scene's lakes as the terrain worker holds them.
 * @typedef {{lakes: LakeBasin[]}} LakeIndex
 */

/**
 * Whether a value is a list of flat lists of finite lon and lat, each of at least so many numbers.
 * @param {unknown} value - the value
 * @param {number} least - the fewest numbers of a list
 * @returns {boolean} true for such lists
 */
const isFlatLists = (value, least) =>
  Array.isArray(value) &&
  value.every(
    (flat) =>
      Array.isArray(flat) &&
      flat.length >= least &&
      flat.length % LONLAT === 0 &&
      flat.every((number) => typeof number === "number" && Number.isFinite(number)),
  );

/**
 * Whether a lake as the terrain worker receives it is whole: a level and its water's fans and its edge's polylines as flat lists of finite lon and lat.
 * @param {unknown} value - the lake
 * @returns {value is SkiLake} true for a lake
 */
export const isLake = (value) =>
  typeof value === "object" &&
  value !== null &&
  "level" in value &&
  Number.isFinite(value.level) &&
  "water" in value &&
  isFlatLists(value.water, FAN_LEAST) &&
  "edge" in value &&
  isFlatLists(value.edge, LINE_LEAST);

/**
 * The lakes the scene draws, each with its pieces of water filed for its basin: a lake whose water every belt and platform covers draws none.
 * @param {readonly SkiLake[]} lakes - the planner's lakes
 * @returns {LakeIndex} the lakes
 */
export const lakeIndexOf = (lakes) => ({
  lakes: lakes
    .filter(({ water }) => water.length > 0)
    .map(({ level, water }) => {
      /** @type {LakeBasin["bins"]} */
      const bins = new Map();
      const polygons = water.map((fan) => pairsOf(fan));
      for (const polygon of polygons) {
        fileUnder(bins, polygon, {
          polygon: polygon.map((point) => faceTiles(point)),
          box: boundsOf(polygon),
        });
      }
      const points = polygons.flat();
      return {
        box: boundsOf(points),
        floor: level - LAKE_LOOK.sinkM,
        points,
        bins,
      };
    }),
});

/**
 * The box in lon and lat round a span of the face's tiles, widened by a basin's whole rim.
 * @param {readonly [number, number]} from - the span's west column and north row
 * @param {readonly [number, number]} to - its east column and south row
 * @param {BasinRim} rim - the rim
 * @returns {Box} the box
 */
const boxAround = ([westColumn, northRow], [eastColumn, southRow], { flat, face }) => {
  const [west, north] = faceLonLat(westColumn - flat - face, northRow - flat - face);
  const [east, south] = faceLonLat(eastColumn + flat + face, southRow + flat + face);
  return { west, south, east, north };
};

/**
 * The lakes whose basin with its rim reaches into a box, so a tile's samples look only at the lakes round the tile.
 * @param {LakeIndex} index - the lakes
 * @param {BasinRim} rim - the rim
 * @param {Box} box - the box
 * @returns {LakeIndex} the lakes reaching into it, none where none does
 */
export const lakesNear = (index, rim, box) => {
  const wide = boxAround(faceTiles([box.west, box.north]), faceTiles([box.east, box.south]), rim);
  return { lakes: index.lakes.filter((lake) => overlaps(lake.box, wide)) };
};

/**
 * The pieces of a lake's water filed under a bin.
 * @param {LakeBasin["bins"]} bins - the lake's bins
 * @param {number} key - the bin's key
 * @returns {readonly BasinPiece[]} its pieces, none for a bin its water does not reach
 */
const piecesIn = (bins, key) => {
  const near = bins.get(key);
  if (near === undefined) {
    return [];
  } else if (Array.isArray(near)) {
    return near;
  } else {
    throw unreachable(near);
  }
};

/**
 * How far a point lies from a polygon, in their coordinates: 0 inside it, else to its nearest edge.
 * @param {Polygon} polygon - the polygon
 * @param {number} x - the point's first coordinate
 * @param {number} y - its second
 * @returns {number} the distance
 */
const distanceTo = (polygon, x, y) => {
  const isIn = isInside(polygon, x, y);
  if (isIn) {
    return 0;
  } else if (!isIn) {
    return Math.min(
      ...polygon.map(([x0, y0], k) => {
        const [x1, y1] = itemAt(polygon, (k + 1) % polygon.length);
        return segmentGap({ x0: x0 - x, y0: y0 - y, dx: x1 - x0, dy: y1 - y0 });
      }),
    );
  } else {
    throw unreachable(isIn);
  }
};

/**
 * The height a lake's basin sinks the ground to at a point: its floor within the rim's flat reach of its water, and beyond it climbing to the terrain over the rim's face in proportion to how far out the point lies, the terrain itself beyond the rim; above a terrain that lies below the floor, which the basin never raises (sunkGround).
 * @param {LakeBasin} lake - the lake
 * @param {BasinRim} rim - the rim
 * @param {{terrain: number, at: [number, number], box: Box}} point - the terrain there, the point in the face's tiles and the box of its reach
 * @returns {number} the ground, m
 */
const basinGround = ({ bins, floor }, { flat, face }, { terrain, at, box }) => {
  const [column, row] = at;
  const distance = binsOver(box)
    .flatMap((key) => piecesIn(bins, key))
    .filter((piece) => overlaps(piece.box, box))
    .reduce((nearest, { polygon }) => Math.min(nearest, distanceTo(polygon, column, row)), Infinity);
  const share = ramp(distance - flat, 0, face);
  // Weighted at both ends, so the floor and the terrain each hold exactly where the face starts and ends.
  return lerp(floor, terrain, share);
};

/**
 * The drawn ground sunk under the lakes' basins, measured in the face's tiles, true to scale in every direction, so on every tile at least as deep as the face's zoom each rim follows its water's rounded outline: the terrain, sunk to the lowest height any lake's basin sinks it to (basinGround).
 * @param {LakeIndex} index - the lakes
 * @param {BasinRim} rim - the rim
 * @param {(lon: number, lat: number) => number} heightAt - the terrain, NaN without data
 * @returns {(lon: number, lat: number) => number} the ground, NaN without data
 */
export const sunkGround = (index, rim, heightAt) => (lon, lat) => {
  const terrain = heightAt(lon, lat);
  const at = faceTiles([lon, lat]);
  const box = boxAround(at, at, rim);
  return index.lakes
    .filter((lake) => overlaps(lake.box, box))
    .reduce((ground, lake) => Math.min(ground, basinGround(lake, rim, { terrain, at, box })), terrain);
};

/**
 * A point of a polygon's that lies in a box, its first where none does.
 * @param {Clearing} points - the points
 * @param {Box} box - the box
 * @returns {[number, number]} the point
 */
const pointIn = (points, box) => {
  const inside = points.find(
    ([lon, lat]) => lon >= box.west && lon <= box.east && lat >= box.south && lat <= box.north,
  );
  if (inside === undefined) {
    const [lon, lat] = itemAt(points, 0);
    return [lon, lat];
  } else if (typeof inside === "object") {
    const [lon, lat] = inside;
    return [lon, lat];
  } else {
    throw unreachable(inside);
  }
};

/**
 * The range of the basins under a box: the lowest floor of every lake reaching into it, at a point of that lake's water inside the box where one lies there, and nothing higher, since a basin only sinks the terrain.
 * @param {LakeIndex} index - the lakes
 * @param {Box} box - the box
 * @returns {TerrainRange} the range, at infinite heights where no lake reaches into the box
 */
export const basinRange = (index, box) =>
  index.lakes
    .filter((lake) => overlaps(lake.box, box))
    .reduce(
      (/** @type {TerrainRange} */ range, { floor, points }) => {
        const isLower = floor < range.low.height;
        if (isLower) {
          return {
            low: { at: pointIn(points, box), height: floor },
            high: range.high,
          };
        } else if (!isLower) {
          return range;
        } else {
          throw unreachable(isLower);
        }
      },
      {
        low: { at: [0, 0], height: Infinity },
        high: { at: [0, 0], height: -Infinity },
      },
    );

/**
 * One corner of a water sheet's triangle: its point and its normal, east, north and up.
 * @typedef {{at: number[], normal: readonly number[]}} SheetCorner
 */

/**
 * The corners of the edge a lake's sheet reaches into the ground with along one polyline of its shore, the water on its left: each segment a face from the level down, facing out of the lake.
 * @param {readonly number[]} flat - the polyline, lon, lat, …
 * @param {number} level - the lake's level, m
 * @returns {SheetCorner[]} the corners of its triangles
 */
const edgeCorners = (flat, level) => {
  const line = pairsOf(flat);
  return line.slice(0, -1).flatMap(([lon0, lat0], k) => {
    const [lon1, lat1] = itemAt(line, k + 1);
    const [east, north] = metresBetween([lon0, lat0], [lon1, lat1]);
    const length = Math.max(Math.hypot(east, north), Number.EPSILON);
    // Out of the lake, a quarter turn to the right of the shore.
    const normal = [north / length, -east / length, 0];
    const [top0, top1] = [
      [lon0, lat0, level],
      [lon1, lat1, level],
    ];
    const [foot0, foot1] = [
      [lon0, lat0, level - LAKE_LOOK.edgeM],
      [lon1, lat1, level - LAKE_LOOK.edgeM],
    ];
    return [top0, top1, foot1, top0, foot1, foot0].map((at) => ({
      at,
      normal,
    }));
  });
};

// White, which a mesh layer's colour turns into the lakes' water.
const WHITE_RGB = Object.freeze([1, 1, 1]);

/**
 * The flat sheets of every lake's water at its level, each fan a face looking up, with the edge it reaches into the ground with along its shore, as deck's mesh layer takes them: lon, lat and height per corner, each face's normal and white, which the layer colours.
 * @param {readonly SkiLake[]} lakes - the planner's lakes
 * @returns {Mesh} the sheets
 */
export const lakeSheets = (lakes) => {
  const corners = lakes.flatMap(({ level, water, edge }) => [
    ...water.flatMap((fan) =>
      fanTriangles(pairsOf(fan).map(([lon, lat]) => [lon, lat, level]))
        .flat()
        .map((at) => ({ at, normal: UP })),
    ),
    ...edge.flatMap((line) => edgeCorners(line, level)),
  ]);
  return cornersMesh(corners.map(({ at, normal }) => ({ point: at, normal, rgb: WHITE_RGB })));
};
