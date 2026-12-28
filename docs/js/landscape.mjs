/*
The dataset's landscape cells: their contract, the masks they hold, the raster tiles of forests and lakes the ski scene lays on its snow, on the loaded terrain only, and the trees it stands on that terrain beyond every piste, platform and lift lane.
Pure functions without DOM access, so the terrain worker and node --test both import them.
*/
import { CHANNEL_MAX, DEGREES_PER_HALF_TURN, METRES_PER_DEGREE, RAD_PER_DEG, XYZ, rgbOf } from "./state.mjs";
import { ContractError, arrayOf, exactKeys, numbersOf } from "./hf.mjs";
import { TILE_PX, tileHeights, tileLat, tileLon } from "./drape.mjs";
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
// The mask layers a cell holds, each a deflated, base64 bit mask under its own key: one table entry per layer; OpenStreetMap's forest and wood, and its standing water (lakes, reservoirs and ponds). The tiles paint them in this order, bottom up.
const MASK_LAYERS = Object.freeze(/** @type {const} */ (["forest", "water"]));
// The dataset holds no buildings and no roads: a cell is its name, its bounds and its masks, nothing else.
const CELL_KEYS = Object.freeze(["cell", "bbox", ...MASK_LAYERS]);
// A row of landscape.json is [cell, box]; a box is [w, s, e, n].
const INDEX_FIELDS = 2;
const BOX_SIZE = 4;
// CHOICE rendering: the ski scene draws the forest floor dark under its trees and lakes as a flat sheet of blue-grey winter ice; each paint is a colour and the opacity of a pixel it covers whole. The scene's sky light and sun lay a white veil over everything on the snow, so ice is painted darker than it shows, and an opaque paint keeps it apart from the groomed snow's own blue-grey.
const PAINT = Object.freeze({
  forest: { hex: "#2b4232", alpha: 0.85 },
  water: { hex: "#557fa3", alpha: 1 },
});
// CHOICE rendering: the scene's landscape tiles are drawn this deep, about 0.4 m per pixel in the Alps, so a shore or a forest's edge stays crisp at the guest's feet.
export const LANDSCAPE_MAXZOOM = 18;
// deck's model matrix of a mesh: three columns of three, then an offset of three.
const MATRIX_SIZE = 12;
const RGBA = 4;
const GREEN = 1;
const BLUE = 2;
const ALPHA = 3;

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
 */
/**
 * A landscape tile as the terrain worker answers it: none where it shows nothing, else its image.
 * @typedef {{kind: "none"} | {kind: "image", image: ImageBitmap}} LandscapeImage
 */
/**
 * Placed meshes in deck's binary form: their number and, per item, its base (lon, lat, z) and its model matrix as deck's mesh layer takes it, the three columns of its turn and stretch and its offset, none.
 * @typedef {{count: number, at: Float64Array, matrix: Float32Array}} Placed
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
    return { key, column, row, box, masks };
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
  const east = x - column;
  const north = y - row;
  return (
    (1 - east) * (1 - north) * maskPixel(cells, layer, column, row) +
    east * (1 - north) * maskPixel(cells, layer, column + 1, row) +
    (1 - east) * north * maskPixel(cells, layer, column, row + 1) +
    east * north * maskPixel(cells, layer, column + 1, row + 1)
  );
};

/**
 * The share of a mask layer in every pixel of a tile, row by row, sampled at the pixel centres the tile's heights are: the layer's outline runs where the bilinear share is one half, halfway between a marked and an unmarked mask pixel, and the share rises across it within one tile pixel, so a shore or a forest's edge is drawn crisp at every zoom rather than smeared over a whole mask pixel; a tile pixel wider than a mask pixel keeps the bilinear share.
 * @param {Tile} tile - the tile
 * @param {readonly LandscapeCell[]} cells - the cells under it
 * @param {MaskLayer} layer - the mask layer
 * @returns {Float32Array} one share per pixel
 */
const maskShares = (tile, cells, layer) => {
  // The arc seconds a tile pixel spans east to west, over which the bilinear share changes by as much at the outline.
  const soft = Math.min((2 * DEGREES_PER_HALF_TURN * ARCSEC_PER_DEGREE) / (TILE_PX * 2 ** tile.z), 1);
  return Float32Array.from(
    tileHeights(tile, (lon, lat) => maskShare(cells, layer, lon, lat)),
    (share) => Math.min(Math.max((share - OUTLINE_SHARE) / soft + OUTLINE_SHARE, 0), 1),
  );
};

/**
 * One paint of a tile, bottom up: its colour, 0 to 1 per channel, the opacity of a pixel it covers whole and its share of every pixel.
 * @typedef {{red: number, green: number, blue: number, alpha: number, shares: Float32Array}} PaintLayer
 */

/**
 * A paint of a tile from its hex colour and opacity.
 * @param {{hex: string, alpha: number}} paint - the colour and the opacity
 * @param {Float32Array} shares - its share of every pixel
 * @returns {PaintLayer} the paint
 */
const paintLayer = ({ hex, alpha }, shares) => {
  const [red, green, blue] = rgbOf(hex).map((channel) => channel / CHANNEL_MAX);
  return {
    red: Number(red),
    green: Number(green),
    blue: Number(blue),
    alpha,
    shares,
  };
};

/**
 * Lay the paints over one pixel, each over those below it, and write it with its opacity only where the loaded terrain holds data.
 * @param {Uint8ClampedArray} rgba - the tile's pixels, which this writes
 * @param {readonly PaintLayer[]} paints - the paints, bottom up
 * @param {number} pixel - the pixel
 * @param {number} kept - 1 where the drape keeps the pixel, 0 where it clears it
 * @returns {boolean} whether the pixel shows anything
 */
const paintPixel = (rgba, paints, pixel, kept) => {
  // The colour premultiplied by the opacity, laid over from the bottom paint up.
  const over = { red: 0, green: 0, blue: 0, alpha: 0 };
  for (const { red, green, blue, alpha, shares } of paints) {
    const share = alpha * numberAt(shares, pixel);
    over.red = red * share + over.red * (1 - share);
    over.green = green * share + over.green * (1 - share);
    over.blue = blue * share + over.blue * (1 - share);
    over.alpha = share + over.alpha * (1 - share);
  }
  const isShown = over.alpha * kept > 0;
  if (isShown) {
    const at = RGBA * pixel;
    rgba[at] = (CHANNEL_MAX * over.red) / over.alpha;
    rgba[at + GREEN] = (CHANNEL_MAX * over.green) / over.alpha;
    rgba[at + BLUE] = (CHANNEL_MAX * over.blue) / over.alpha;
    rgba[at + ALPHA] = CHANNEL_MAX * over.alpha;
  } else if (!isShown) {
    // The pixel stays transparent.
  } else {
    throw unreachable(isShown);
  }
  return isShown;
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
 * The raster of one tile of the ski scene: every mask layer's share of each pixel, bilinear between the mask's pixel centres, shown only where the drape keeps the pixel, on the loaded terrain.
 * @param {object} args - the tile and what it shows
 * @param {Tile} args.tile - the tile
 * @param {readonly LandscapeCell[]} args.cells - the cells under it
 * @param {Drape} args.drape - its drape on the loaded terrain
 * @returns {Uint8ClampedArray<ArrayBuffer> | null} its RGBA pixels, null where it shows nothing
 */
export const landscapePixels = ({ tile, cells, drape }) => {
  /** @type {PaintLayer[]} */
  const paints = MASK_LAYERS.map((layer) => paintLayer(PAINT[layer], maskShares(tile, cells, layer)));
  const kept = keptPixels(drape);
  const rgba = new Uint8ClampedArray(TILE_PX * TILE_PX * RGBA);
  const shown = Array.from(kept, (flag, pixel) => paintPixel(rgba, paints, pixel, flag)).filter(Boolean).length;
  if (shown > 0) {
    return rgba;
  } else if (shown === 0) {
    return null;
  } else {
    throw new Error("unreachable: a tile shows some pixel or none");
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
 * A clearing where no tree stands: a polygon of lon and lat points.
 * @typedef {readonly (readonly [number, number])[]} Clearing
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

/**
 * File a polygon under every bin its box reaches.
 * @param {Clearings} clearings - the clearings, which this extends
 * @param {Clearing} polygon - the polygon
 */
const fileClearing = (clearings, polygon) => {
  const lons = polygon.map(([lon]) => lon);
  const lats = polygon.map(([, lat]) => lat);
  const [west, east] = [Math.floor(Math.min(...lons) / BIN_DEG), Math.floor(Math.max(...lons) / BIN_DEG)];
  const [south, north] = [Math.floor(Math.min(...lats) / BIN_DEG), Math.floor(Math.max(...lats) / BIN_DEG)];
  for (let column = west; column <= east; column += 1) {
    for (let row = south; row <= north; row += 1) {
      memo(clearings, binKey(column, row), () => []).push(polygon);
    }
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
  const metresPerLon = METRES_PER_DEGREE * Math.cos(lat0 * RAD_PER_DEG);
  const [east, north] = [(lon1 - lon0) * metresPerLon, (lat1 - lat0) * METRES_PER_DEGREE];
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
 * The clearings of the loaded landscape where no tree stands: every piece of the planner's earthwork, a piste with its banks, a station platform or the cut under a rope leaving a station, and every lift's lane, each segment of its line a strip its half width either side, so no carrier or rope passes through a crown.
 * @param {readonly {rows: readonly (readonly (readonly number[])[])[]}[]} pieces - the planner's earthwork, each piece's rows of four points across it from bank to bank
 * @param {readonly Lane[]} lanes - every lift's lane
 * @returns {Clearings} the clearings, binned
 */
export const clearingsOf = (pieces, lanes) => {
  /** @type {Clearings} */
  const clearings = new Map();
  for (const { rows } of pieces) {
    for (const [k, row] of rows.slice(0, -1).entries()) {
      const next = itemAt(rows, k + 1);
      const corners = [itemAt(row, 0), itemAt(row, -1), itemAt(next, -1), itemAt(next, 0)];
      fileClearing(
        clearings,
        corners.map((point) => /** @type {[number, number]} */ ([numberAt(point, 0), numberAt(point, 1)])),
      );
    }
  }
  for (const { line, half } of lanes) {
    for (const [k, from] of line.slice(0, -1).entries()) {
      fileClearing(clearings, segmentClearing(from, itemAt(line, k + 1), half));
    }
  }
  return clearings;
};

/**
 * Whether a point lies inside a polygon, by the even-odd rule.
 * @param {Clearing} polygon - the polygon
 * @param {number} lon - longitude
 * @param {number} lat - latitude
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
  const near = clearings.get(binKey(Math.floor(lon / BIN_DEG), Math.floor(lat / BIN_DEG)));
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
 * The forest pixels of a cell within a box: their columns and rows.
 * @param {LandscapeCell} cell - the cell
 * @param {Box} box - the box
 * @returns {{column: number, row: number}[]} the pixels the forest mask marks and the water mask does not
 */
const forestPixels = (cell, box) => {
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
        isForest: numberAt(cell.masks.forest, pixel) - numberAt(cell.masks.water, pixel),
      });
    }
  }
  return pixels.filter(({ isForest }) => isForest === 1);
};

/**
 * The ski scene's trees near a point: on every pixel the mapped forest mask marks, never on water, a few conifers at repeatable places, each standing on the terrain, beyond every clearing and within the trees' distance of the point.
 * @param {object} args - where and on what the trees stand
 * @param {readonly LandscapeCell[]} args.cells - the loaded cells
 * @param {readonly [number, number]} args.at - the point, lon and lat
 * @param {(lon: number, lat: number) => number} args.heightAt - the drawn terrain's height, NaN beyond the loaded terrain
 * @param {Clearings} args.clearings - where no tree stands
 * @returns {Placed} the trees
 */
export const forestTrees = ({ cells, at, heightAt, clearings }) => {
  const [lon, lat] = at;
  const metresPerLon = METRES_PER_DEGREE * Math.cos(lat * RAD_PER_DEG);
  const [reachLon, reachLat] = [TREE_LOOK.nearM / metresPerLon, TREE_LOOK.nearM / METRES_PER_DEGREE];
  const box = {
    west: lon - reachLon,
    south: lat - reachLat,
    east: lon + reachLon,
    north: lat + reachLat,
  };
  const trees = cells
    .filter((cell) => overlaps(cell.box, box))
    .flatMap((cell) => forestPixels(cell, box).flatMap(({ column, row }) => pixelTrees(cell, column, row)))
    .filter(
      (tree) =>
        Math.hypot((tree.lon - lon) * metresPerLon, (tree.lat - lat) * METRES_PER_DEGREE) <= TREE_LOOK.nearM &&
        !isCleared(clearings, tree.lon, tree.lat),
    )
    .map((tree) => ({ ...tree, ground: heightAt(tree.lon, tree.lat) }))
    .filter(({ ground }) => !Number.isNaN(ground));
  return placedOf(
    trees.map(({ lon: treeLon, lat: treeLat, height, turn, ground }) => ({
      at: [treeLon, treeLat, ground - TREE_LOOK.sinkM],
      scale: [height * TREE_LOOK.crownShare, height * TREE_LOOK.crownShare, height + TREE_LOOK.sinkM],
      yaw: turn,
    })),
  );
};
