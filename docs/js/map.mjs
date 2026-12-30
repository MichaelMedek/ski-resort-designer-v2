/*
MapLibre map: OpenTopoMap base, the always-on 3D terrain served from the planner's terrain mosaic, and the draped layers for slopes, walk connections, nodes, proposals, the sketch and the clickable edges of the loaded terrain.
It draws only geometry the worker returned and terrain only where the loaded terrain holds data; outside it the map shows nothing.
*/
import * as maplibregl from "../vendor/maplibre-gl/maplibre-gl.mjs";
import {
  extremaOf,
  hubLinkFeatures,
  lineFeature,
  nodeFeatures,
  pointFeatures,
  rimRotation,
  ribbonWidth,
  slopeRibbon,
  proposalLines,
  shownDesign,
  slopeSegments,
  standingLifts,
  stationDotFeatures,
} from "./state.mjs";
import { COLOUR_HEX } from "./planner.mjs";
import { COVERAGE, sampledBox, terrainEdges } from "./eurodem.mjs";
import { TERRAIN_MAXZOOM, TILE_PX } from "./drape.mjs";
import { defined, itemAt, present, unreachable } from "./strict.mjs";
import { LANDSCAPE_MAXZOOM } from "./landscape.mjs";
import { pisteEdges } from "./ski.mjs";

/**
 * @typedef {import("./protocol.mjs").Box} Box
 * @typedef {import("./protocol.mjs").LonLat} LonLat
 * @typedef {import("./protocol.mjs").LonLatZ} LonLatZ
 * @typedef {import("./state.mjs").NodeCollection} NodeCollection
 */
/**
 * @typedef {import("./drape.mjs").DrapeImage} Drape
 */
/**
 * What the map highlights: the selected object, the selected nodes and the current proposal.
 * @typedef {object} MapSelection
 * @property {string | null} selectedId - the selected slope or lift
 * @property {ReadonlySet<string>} selectedNodes - the selected nodes
 * @property {number} currentProposal - the index of the current proposal
 * @property {readonly import("./state.mjs").StandIn[]} building - the builds still in the planner's queue, each drawn as a current proposal until the planner answers it, a moved node where it was dropped, and a slope it rebuilds or deletes not as it is
 */
/**
 * The map and its drawing operations, as createMap resolves them.
 * @typedef {Awaited<ReturnType<typeof createMap>>} MapView
 */

export const LIFT_COLOUR = "#7b3fe4";
export const ACCENT = "#116149";
export const INK = "#15251d";

/**
 * The terrain height the map shows under a point, null where it holds no terrain.
 * @param {maplibregl.Map} map - the map
 * @returns {(point: LonLat) => number | null} the height under a point, m
 */
export const shownHeight = (map) => (point) => map.queryTerrainElevation({ lng: point[0], lat: point[1] });
const rect = (/** @type {string} */ id) => present(document.querySelector(id), id).getBoundingClientRect();

/**
 * The tallest stretch of the map's height that none of some boxes over it covers, as the padding above and below it.
 * @param {number} height - the map's height, px
 * @param {readonly {top: number, bottom: number}[]} boxes - the boxes, px from the map's top
 * @returns {{top: number, bottom: number}} the padding, px
 */
export const freeStretch = (height, boxes) => {
  const sorted = boxes.toSorted((a, b) => a.top - b.top);
  // Each stretch runs from the lowest bottom of the boxes above it down to the top of the next box, or the map's bottom.
  const stretches = [...sorted, { top: height }].map((next, k) => ({
    top: Math.max(0, ...sorted.slice(0, k).map((above) => above.bottom)),
    bottom: next.top,
  }));
  const tallest = itemAt(
    stretches.toSorted((a, b) => b.bottom - b.top - (a.bottom - a.top)),
    0,
  );
  return { top: tallest.top, bottom: height - tallest.bottom };
};
// The tile path of a raster source; a plain string, since the braces are MapLibre's placeholders.
const TILE_XYZ = "/{z}/{x}/{y}";
// The version of a terrain tile URL of the ski scene's graded terrain starts with this letter, the planner's own terrain with v.
const GRADED_PREFIX = "g";
// The trailing z/x/y parts of a tile URL.
const TILE_PARTS = 3;
const TOPO_SUBDOMAINS = ["a", "b", "c"];
const SELECTION_HALO_PX = 6;
const CURRENT_PROPOSAL_OPACITY = 0.9;
const OTHER_PROPOSAL_OPACITY = 0.45;
const PROPOSAL_DASH = 1.5;
const SKETCH_GAP = 1.5;
const NODE_RADIUS_PX = 5.5;
const SELECTED_NODE_RADIUS_PX = 11;
// CHOICE drawing: a node where several lifts' stations stand shows larger, a dot per station at its rim towards its own lift.
const HUB_NODE_RADIUS_PX = 9;
const STATION_DOT_RADIUS_PX = 3.5;
const STATION_DOT_IMAGE = "station-dot";
const NODE_STROKE_PX = 1.5;
const SELECTED_NODE_STROKE_PX = 3;
const SKETCH_POINT_RADIUS_PX = 9;
// Half the side of the square a click hits features in: a mouse is precise, a finger needs a target of about 44 px (WCAG 2.5.8).
const MOUSE_HIT_RADIUS_PX = 6;
const FINGER_HIT_RADIUS_PX = 22;
/**
 * The hit radius of this device's main pointer.
 * @returns {number} half the side of the hit square in CSS px
 */
const hitRadius = () => {
  const isCoarse = matchMedia("(pointer: coarse)").matches;
  if (isCoarse) {
    return FINGER_HIT_RADIUS_PX;
  } else if (!isCoarse) {
    return MOUSE_HIT_RADIUS_PX;
  } else {
    throw new Error("unreachable: the pointer is coarse or not");
  }
};
/** @type {import("./state.mjs").Collection<never>} */
export const EMPTY = { type: "FeatureCollection", features: [] };

// The ski scene's tiles of the forest floor come through the landscape:// protocol, into the scene's own source and layer, which it lays on the snow under its pistes; the map draws no landscape of its own, as its topographic tiles show forests, lakes and roads.
const LANDSCAPE_SCHEME = "landscape://";
const SCENE_LANDSCAPE = "ski-landscape";

/** @type {maplibregl.StyleSpecification} */
const STYLE = {
  version: 8,
  sources: {
    topo: {
      type: "raster",
      tiles: [`topo://v0${TILE_XYZ}`],
      tileSize: 256,
      maxzoom: 17,
    },
  },
  layers: [{ id: "topo", type: "raster", source: "topo" }],
};

// The slopes source changes slope by slope, so each ribbon carries its slope's id, and an edge carries its key for its hover state.
/** @type {Readonly<Record<string, {promoteId?: string}>>} */
const GEOJSON_SOURCES = {
  "terrain-edges": { promoteId: "key" },
  "hub-links": {},
  "proposal-slopes": {},
  selection: {},
  slopes: { promoteId: "id" },
  nodes: {},
  "station-dots": {},
  sketch: {},
  "sketch-points": {},
};
// An edge of the loaded terrain is a line that shows only under the mouse, so nothing is drawn beyond the terrain otherwise; its width is the target a click hits it in, besides the hit radius.
const EDGE_PX = 6;
const HOVERED_EDGE_OPACITY = 0.85;

/**
 * A station dot as an image: a lift-coloured disc with a white rim.
 * @returns {ImageData} the image
 */
const stationDotImage = () => {
  const side = Math.ceil(2 * (STATION_DOT_RADIUS_PX + NODE_STROKE_PX));
  const context = present(new OffscreenCanvas(side, side).getContext("2d"), "the station dot's canvas");
  context.beginPath();
  context.arc(side / 2, side / 2, STATION_DOT_RADIUS_PX, 0, 2 * Math.PI);
  context.fillStyle = LIFT_COLOUR;
  context.fill();
  context.lineWidth = NODE_STROKE_PX;
  context.strokeStyle = "#ffffff";
  context.stroke();
  return context.getImageData(0, 0, side, side);
};

/** @type {maplibregl.FilterSpecification} */
const STATIONS_AND_SELECTED = ["any", ["get", "station"], ["get", "selected"]];

/** @type {maplibregl.LayerSpecification[]} */
const LAYERS = [
  {
    id: "terrain-edges",
    type: "line",
    source: "terrain-edges",
    layout: { "line-cap": "round" },
    paint: {
      "line-color": ACCENT,
      "line-width": EDGE_PX,
      "line-opacity": ["case", ["boolean", ["feature-state", "hover"], false], HOVERED_EDGE_OPACITY, 0],
    },
  },
  {
    id: "hub-links",
    type: "line",
    source: "hub-links",
    paint: {
      "line-color": ["case", ["get", "both"], ACCENT, COLOUR_HEX.blue],
      "line-width": 1.5,
      "line-dasharray": [2, 1],
    },
  },
  {
    id: "selection",
    type: "line",
    source: "selection",
    layout: { "line-join": "round", "line-cap": "round" },
    paint: {
      "line-color": "#ffffff",
      "line-width": ribbonWidth(SELECTION_HALO_PX),
    },
  },
  {
    // Each slope is one translucent ribbon, which covers every point of the slope once, so its colour is the same all along it; its antialiased outline keeps a narrow slope in sight from afar.
    id: "slopes",
    type: "fill",
    source: "slopes",
    paint: {
      "fill-color": ["get", "colour"],
      "fill-opacity": 0.85,
    },
  },
  {
    id: "proposal-slopes",
    type: "line",
    source: "proposal-slopes",
    paint: {
      "line-color": ["get", "colour"],
      "line-width": ribbonWidth(2),
      "line-opacity": ["case", ["get", "current"], CURRENT_PROPOSAL_OPACITY, OTHER_PROPOSAL_OPACITY],
      "line-dasharray": [PROPOSAL_DASH, 1],
    },
  },
  {
    id: "sketch",
    type: "line",
    source: "sketch",
    paint: {
      "line-color": INK,
      "line-width": 2.5,
      "line-dasharray": [2, SKETCH_GAP],
    },
  },
  {
    id: "nodes",
    type: "circle",
    source: "nodes",
    filter: STATIONS_AND_SELECTED,
    paint: {
      "circle-radius": [
        "case",
        ["get", "selected"],
        SELECTED_NODE_RADIUS_PX,
        ["get", "hub"],
        HUB_NODE_RADIUS_PX,
        NODE_RADIUS_PX,
      ],
      "circle-color": ["case", ["get", "selected"], ACCENT, ["get", "station"], LIFT_COLOUR, "#ffffff"],
      "circle-stroke-color": ["case", ["get", "selected"], "#ffffff", INK],
      "circle-stroke-width": ["case", ["get", "selected"], SELECTED_NODE_STROKE_PX, NODE_STROKE_PX],
      // A node lies flat on the map, as its station dots do, so in a pitched view every dot stays on its rim.
      "circle-pitch-alignment": "map",
    },
  },
  {
    id: "station-dots",
    type: "symbol",
    source: "station-dots",
    layout: {
      "icon-image": STATION_DOT_IMAGE,
      "icon-allow-overlap": true,
      "icon-ignore-placement": true,
      "icon-rotation-alignment": "map",
      "icon-pitch-alignment": "map",
      // Each dot stands at its node, turned towards where its lift's line leaves the node and pushed out to the rim of the node's circle, so it keeps to the rim at every zoom.
      "icon-rotate": rimRotation(),
      "icon-offset": [0, -HUB_NODE_RADIUS_PX],
    },
  },
  {
    id: "sketch-points",
    type: "circle",
    source: "sketch-points",
    paint: {
      "circle-radius": SKETCH_POINT_RADIUS_PX,
      "circle-color": ACCENT,
      "circle-stroke-color": "#ffffff",
      "circle-stroke-width": SELECTED_NODE_STROKE_PX,
    },
  },
];
// The map's own 2D layers, bottom up: the topographic map, then the runs, walks, proposals, sketches, nodes and terrain edges.
export const MAP_LAYER_IDS = Object.freeze([...STYLE.layers, ...LAYERS].map((layer) => layer.id));

/**
 * A slope's ribbon on the map, between its edges mitred at each point as the ski scene drapes its pistes, so neighbouring stretches share their edges.
 * @param {import("./protocol.mjs").Slope} slope - the slope
 * @returns {import("./state.mjs").RibbonFeature} the ribbon
 */
const ribbonOf = (slope) => {
  const { features } = pisteEdges([{ coords: slope.coords, width: slope.width }], 0);
  return slopeRibbon(slope, [itemAt(features, 0).geometry.coordinates, itemAt(features, 1).geometry.coordinates]);
};

/**
 * The key of an edge of the loaded terrain: its side, rectangle and line, since a side can end the terrain along several stretches.
 * @param {import("./eurodem.mjs").TerrainEdge} edge - the edge
 */
const edgeKey = (edge) => `${edge.side}:${JSON.stringify(edge.rect)}:${JSON.stringify(edge.line)}`;

/**
 * One of the map's GeoJSON sources.
 * @param {maplibregl.Map} map - the map
 * @param {string} id - the source id
 * @returns {maplibregl.GeoJSONSource} the source
 */
export const geojsonSource = (map, id) => {
  const source = map.getSource(id);
  if (!(source instanceof maplibregl.GeoJSONSource)) {
    throw new TypeError(`map source ${id} is not a GeoJSON source`);
  } else if (source instanceof maplibregl.GeoJSONSource) {
    return source;
  } else {
    throw new Error("unreachable: a map source is a GeoJSON source or not");
  }
};

/**
 * Resolves once every tile of a source the view needs has loaded the source's current data: an update applied to a GeoJSON source reloads its tiles, and a camera move may need new ones. The map draws a frame after every tile it loads, so the source is checked after each frame.
 * @param {maplibregl.Map} map - the map
 * @param {string} id - the source id
 * @returns {Promise<void>} resolves once the source is loaded
 */
const sourceLoaded = async (map, id) =>
  new Promise((resolve) => {
    const isLoaded = map.isSourceLoaded(id);
    if (isLoaded) {
      resolve();
    } else if (!isLoaded) {
      const check = () => {
        const isLoadedNow = map.isSourceLoaded(id);
        if (!isLoadedNow) {
          // The source still loads; the next frame checks again.
        } else if (isLoadedNow) {
          map.off("render", check);
          resolve();
        } else {
          throw new Error("unreachable: a source is loaded or not");
        }
      };
      map.on("render", check);
      map.triggerRepaint();
    } else {
      throw new Error("unreachable: a source is loaded or not");
    }
  });

/**
 * One of the map's raster sources: the topo tiles, the ski scene's landscape, or the raster-dem source of the terrain mesh.
 * @param {maplibregl.Map} map - the map
 * @param {string} id - the source id
 * @returns {maplibregl.RasterTileSource} the source
 */
const rasterSource = (map, id) => {
  const source = map.getSource(id);
  if (!(source instanceof maplibregl.RasterTileSource)) {
    throw new TypeError(`map source ${id} is not a raster source`);
  } else if (source instanceof maplibregl.RasterTileSource) {
    return source;
  } else {
    throw new Error("unreachable: a map source is a raster source or not");
  }
};

/**
 * The z/x/y of a tile URL of one of the map's protocols.
 * @param {string} url - the tile URL
 * @returns {{z: number, x: number, y: number}} the tile
 */
const tileOf = (url) => {
  const [z, x, y] = url.split("/").slice(-TILE_PARTS).map(Number);
  if (z === undefined || x === undefined || y === undefined) {
    throw new Error(`tile URL ${url} lacks z/x/y`);
  } else if (typeof z === "number" && typeof x === "number" && typeof y === "number") {
    return { z, x, y };
  } else {
    throw new Error("unreachable: a tile URL has z/x/y or not");
  }
};

/**
 * The zoom of a ski scene's graded tiles, null for the planner's own terrain.
 * @param {{zoom: number} | null} ground - the ski scene's ground, null for none
 * @returns {number | null} the zoom
 */
const gradedZoomOf = (ground) => {
  if (ground === null) {
    return null;
  } else if (typeof ground === "object") {
    return ground.zoom;
  } else {
    throw unreachable(ground);
  }
};

/**
 * The ski scene's tiles its loading screen counts, its graded terrain's and its forest floor's, asked for and answered since the terrain was last graded.
 * @typedef {{requested: number, answered: number}} TileTally
 */

/**
 * Answer one tile of the ski scene, counted on the tally of the grading it was asked for under.
 * @template T
 * @param {TileTally} tally - the tally
 * @param {() => Promise<T>} answer - draws the tile
 * @returns {Promise<T>} the tile
 */
const counted = async (tally, answer) => {
  tally.requested += 1;
  const tile = await answer();
  tally.answered += 1;
  return tile;
};

/**
 * Serve terrain tiles through the eurodem:// protocol, graded with the planner's earthwork where the URL's version starts with g, each graded one counted on the ski scene's tally.
 * @param {(z: number, x: number, y: number, graded: boolean) => Promise<ImageBitmap>} terrainTile - renders one terrarium tile
 * @param {{tiles: TileTally}} scene - the ski scene's tally of its current grading
 */
const addTerrainProtocol = (terrainTile, scene) => {
  maplibregl.addProtocol("eurodem", async (parameters) => {
    const { z, x, y } = tileOf(parameters.url);
    const isGraded = parameters.url.startsWith(`eurodem://${GRADED_PREFIX}`);
    if (isGraded) {
      return { data: await counted(scene.tiles, async () => terrainTile(z, x, y, true)) };
    } else if (!isGraded) {
      return { data: await terrainTile(z, x, y, false) };
    } else {
      throw unreachable(isGraded);
    }
  });
};

/**
 * The topo tile with the pixels its drape clears made transparent.
 * @param {ArrayBuffer} bytes - the tile image
 * @param {ImageBitmap} mask - opaque where the tile shows, transparent where it is cleared
 * @returns {Promise<ImageBitmap>} the masked tile
 */
const maskTile = async (bytes, mask) => {
  const image = await createImageBitmap(new Blob([bytes]));
  const canvas = new OffscreenCanvas(TILE_PX, TILE_PX);
  const context = canvas.getContext("2d");
  if (context === null) {
    throw new Error("no 2D canvas for the topo tiles");
  } else if (typeof context === "object") {
    // A tile image of another size is scaled to the tile, as MapLibre draws an unmasked one.
    context.drawImage(image, 0, 0, TILE_PX, TILE_PX);
    context.globalCompositeOperation = "destination-in";
    context.drawImage(mask, 0, 0);
    image.close();
    mask.close();
    return canvas.transferToImageBitmap();
  } else {
    throw unreachable(context);
  }
};

/**
 * Load one OpenTopoMap tile.
 * @param {{z: number, x: number, y: number}} tile - the tile
 * @param {AbortSignal} signal - aborts the download when MapLibre no longer needs the tile
 * @returns {Promise<ArrayBuffer>} the tile image
 */
const fetchTopo = async ({ z, x, y }, signal) => {
  const sub = itemAt(TOPO_SUBDOMAINS, (x + y) % TOPO_SUBDOMAINS.length);
  const url = `https://${sub}.tile.opentopomap.org/${String(z)}/${String(x)}/${String(y)}.png`;
  // The browser keeps only the current design persistently, so no tile is kept in its HTTP cache either.
  const response = await fetch(url, { signal, cache: "no-store" });
  if (!response.ok) {
    throw new Error(`OpenTopoMap tile ${url} answered ${String(response.status)}`);
  } else if (response.ok) {
    return response.arrayBuffer();
  } else {
    throw new Error("unreachable: a tile response is ok or not");
  }
};

/**
 * Serve OpenTopoMap tiles through the topo:// protocol, draped as the terrain worker says: MapLibre lays its 3D terrain over the whole map, so the topo tile shows only where the loaded terrain holds data; outside the loaded terrain the map shows nothing, and a tile wholly outside it is never downloaded.
 * @param {(z: number, x: number, y: number) => Promise<Drape>} drape - the drape of one topo tile
 */
const addTopoProtocol = (drape) => {
  maplibregl.addProtocol("topo", async (parameters, abortController) => {
    const tile = tileOf(parameters.url);
    const found = await drape(tile.z, tile.x, tile.y);
    switch (found.kind) {
      case "none": {
        // An empty answer leaves the tile without an image, so MapLibre draws nothing there, and nothing is downloaded.
        return { data: new ArrayBuffer(0) };
      }
      case "whole": {
        return { data: await fetchTopo(tile, abortController.signal) };
      }
      case "masked": {
        return {
          data: await maskTile(await fetchTopo(tile, abortController.signal), found.mask),
        };
      }
      default: {
        throw unreachable(found);
      }
    }
  });
};

/**
 * Serve the ski scene's tiles of the forest floor through the landscape:// protocol, which the terrain worker draws on the loaded terrain only, each counted on the scene's tally; a tile that shows nothing has no image.
 * @param {(z: number, x: number, y: number) => Promise<import("./landscape.mjs").LandscapeImage>} landscapeTile - draws one landscape tile
 * @param {{tiles: TileTally}} scene - the ski scene's tally of its current grading
 */
const addLandscapeProtocol = (landscapeTile, scene) => {
  maplibregl.addProtocol("landscape", async (parameters) => {
    const { z, x, y } = tileOf(parameters.url);
    const found = await counted(scene.tiles, async () => landscapeTile(z, x, y));
    switch (found.kind) {
      case "none": {
        return { data: new ArrayBuffer(0) };
      }
      case "image": {
        return { data: found.image };
      }
      default: {
        throw unreachable(found);
      }
    }
  });
};

/**
 * Create the map, wait for its style and add the sources and layers.
 * @param {object} options - the map's environment
 * @param {HTMLElement} options.container - the map element
 * @param {(z: number, x: number, y: number, graded: boolean) => Promise<ImageBitmap>} options.terrainTile - renders one terrarium tile, graded with the planner's earthwork or not
 * @param {(z: number, x: number, y: number) => Promise<Drape>} options.drape - the drape of one topo tile on the current terrain
 * @param {(z: number, x: number, y: number) => Promise<import("./landscape.mjs").LandscapeImage>} options.landscapeTile - draws one tile of the ski scene's landscape on the current terrain
 */
export const createMap = async ({ container, terrainTile, drape, landscapeTile }) => {
  // The ski scene's tiles asked for and answered since the terrain was last graded; each grading starts a tally of its own, so a tile asked for before counts on the tally it was asked for under.
  /** @type {{tiles: TileTally}} */
  const scene = { tiles: { requested: 0, answered: 0 } };
  addTerrainProtocol(terrainTile, scene);
  addTopoProtocol(drape);
  addLandscapeProtocol(landscapeTile, scene);
  const map = new maplibregl.Map({
    container,
    style: STYLE,
    bounds: [
      [COVERAGE.west, COVERAGE.south],
      [COVERAGE.east, COVERAGE.north],
    ],
    maxPitch: 80,
    attributionControl: false,
    doubleClickZoom: false,
    fadeDuration: 0,
    // Tile skirts hang the edge texels of a tile straight down; where the terrain window ends they would stand as a striped wall over the flat base map.
    terrainSkirtLength: "none",
  });
  await new Promise((resolve) => {
    map.once("load", resolve);
  });
  for (const [id, promoted] of Object.entries(GEOJSON_SOURCES)) {
    map.addSource(id, { type: "geojson", data: EMPTY, ...promoted });
  }
  map.addImage(STATION_DOT_IMAGE, stationDotImage());
  for (const layer of LAYERS) {
    map.addLayer(layer);
  }
  // What the sources show, so a render resends only the sources whose inputs changed.
  const drawn = {
    terrainVersion: 0,
    // The version of the ski scene's landscape tiles.
    landscapeVersion: 0,
    // The sampled box of the mesh's terrain, null for none, and the zoom of the ski scene's graded tiles, null while it is not graded.
    /** @type {Box | null} */
    terrainBox: null,
    /** @type {number | null} */
    gradedZoom: null,
    /** @type {NodeCollection} */
    nodes: EMPTY,
    /** @type {import("./protocol.mjs").State | null} */
    state: null,
    // The design as the map shows it while builds wait in the planner's queue, and the same with every standing lift, which marks the hubs and their station dots, null before the first state.
    /** @type {import("./protocol.mjs").State | null} */
    shown: null,
    /** @type {import("./protocol.mjs").State | null} */
    stationed: null,
    /** @type {string | null} */
    selectedId: null,
    /** @type {ReadonlySet<string>} */
    selectedNodes: new Set(),
    currentProposal: 0,
    /** @type {readonly import("./state.mjs").StandIn[]} */
    building: [],
    // The dragged node and where the drag holds it, kept through every redraw of the nodes until the drag ends, null while none is dragged.
    /** @type {{id: string, at: LonLat} | null} */
    preview: null,
    sketch: "",
    /** @type {Map<string, import("./eurodem.mjs").TerrainEdge>} */
    edges: new Map(),
    /** @type {string | null} */
    hoveredEdge: null,
  };
  /**
   * The source updates the map has not applied yet; an action completes once it has applied them.
   * @type {Set<Promise<void>>}
   */
  const pending = new Set();
  /**
   * Keep a source update pending until the map has applied it.
   * @param {Promise<void>} applied - the update
   */
  const track = (applied) => {
    pending.add(applied);
    // A rejected update reaches the crash screen as an unhandled rejection.
    void applied.then(() => {
      pending.delete(applied);
    });
  };
  /**
   * Replace the data of a source and keep the update pending until the map has applied it.
   * @param {string} id - the source id
   * @param {Parameters<maplibregl.GeoJSONSource["setData"]>[0]} data - the new data
   */
  const update = (id, data) => {
    track(geojsonSource(map, id).setData(data));
  };
  /**
   * The inputs each drawn slope's ribbon was drawn from, by slope id, so a new state resends only the slopes it changed.
   * @type {Map<string, string>}
   */
  const drawnSlopes = new Map();
  /**
   * List a slope that is new or changed for removal and its ribbon for addition, and record it as drawn; an unchanged slope keeps its ribbon.
   * @param {import("./protocol.mjs").Slope} slope - a slope of the new state
   * @param {string[]} remove - the slope ids to remove, which this extends
   * @param {import("./state.mjs").RibbonFeature[]} add - the ribbons to add, which this extends
   */
  const redrawSlope = (slope, remove, add) => {
    const key = JSON.stringify([slope.class, slope.coords, slope.width]);
    const before = drawnSlopes.get(slope.id);
    if (before === key) {
      // An unchanged slope keeps its ribbon.
    } else if (before === undefined) {
      add.push(ribbonOf(slope));
      drawnSlopes.set(slope.id, key);
    } else if (typeof before === "string") {
      remove.push(slope.id);
      add.push(ribbonOf(slope));
      drawnSlopes.set(slope.id, key);
    } else {
      throw unreachable(before);
    }
  };
  /**
   * Send the slopes source only the ribbons of the slopes that are new, changed or gone: a full resend of every ribbon costs the main thread most of a state change.
   * @param {import("./protocol.mjs").Slope[]} slopes - the slopes of the new state
   */
  const updateSlopes = (slopes) => {
    /** @type {string[]} */
    const remove = [];
    /** @type {import("./state.mjs").RibbonFeature[]} */
    const add = [];
    const kept = new Set(slopes.map((slope) => slope.id));
    const gone = [...drawnSlopes].filter(([drawnId]) => !kept.has(drawnId));
    for (const [id] of gone) {
      remove.push(id);
      drawnSlopes.delete(id);
    }
    for (const slope of slopes) {
      redrawSlope(slope, remove, add);
    }
    const isUnchanged = remove.length === 0 && add.length === 0;
    if (isUnchanged) {
      // Nothing changed, so the source keeps its data.
    } else if (!isUnchanged) {
      track(geojsonSource(map, "slopes").updateData({ remove, add }));
    } else {
      throw new Error("unreachable: the slopes changed or not");
    }
  };
  /**
   * Keep the dragged node where the drag holds it in the drawn nodes; a node the design no longer holds is left to the drag's next move, which ends it.
   */
  const holdPreview = () => {
    const { preview } = drawn;
    if (preview === null) {
      // No node is dragged.
    } else if (typeof preview === "object") {
      const feature = drawn.nodes.features.find((node) => node.properties.id === preview.id);
      if (feature === undefined) {
        // A build in the planner's queue took the dragged node away.
      } else if (typeof feature === "object") {
        feature.geometry.coordinates = preview.at;
      } else {
        throw unreachable(feature);
      }
    } else {
      throw unreachable(preview);
    }
  };
  /**
   * Draw the nodes of the shown design at the positions it has, the dragged one where the drag holds it, with the selected ones marked and the hubs of every standing lift.
   * @param {import("./protocol.mjs").State} design - the shown design with every standing lift
   * @param {ReadonlySet<string>} selectedNodes - the selected nodes
   */
  const drawNodes = (design, selectedNodes) => {
    drawn.nodes = nodeFeatures(design);
    for (const feature of drawn.nodes.features) {
      feature.properties.selected = selectedNodes.has(feature.properties.id);
    }
    holdPreview();
    update("nodes", drawn.nodes);
    update("station-dots", stationDotFeatures(design, HUB_NODE_RADIUS_PX));
  };
  /**
   * Draw the clickable edges of the loaded terrain.
   * @param {import("./eurodem.mjs").TerrainEdge[]} edges - the edges, none without terrain
   */
  const drawEdges = (edges) => {
    drawn.edges = new Map(edges.map((edge) => [edgeKey(edge), edge]));
    drawn.hoveredEdge = null;
    map.getCanvas().style.cursor = "grab";
    update("terrain-edges", {
      type: "FeatureCollection",
      features: [...drawn.edges].map(([key, edge]) => ({
        type: "Feature",
        properties: { key },
        geometry: { type: "LineString", coordinates: edge.line },
      })),
    });
  };
  /**
   * Highlight one edge, or none, with the pointer cursor over it.
   * @param {string | null} key - the edge's key, null for none
   */
  const hoverKey = (key) => {
    if (key === drawn.hoveredEdge) {
      // The edge is highlighted already.
    } else if (key !== drawn.hoveredEdge) {
      if (drawn.hoveredEdge !== null) {
        map.setFeatureState({ source: "terrain-edges", id: drawn.hoveredEdge }, { hover: false });
      } else if (drawn.hoveredEdge === null) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
      drawn.hoveredEdge = key;
      if (key === null) {
        map.getCanvas().style.cursor = "grab";
      } else if (typeof key === "string") {
        map.setFeatureState({ source: "terrain-edges", id: key }, { hover: true });
        map.getCanvas().style.cursor = "pointer";
      } else {
        throw unreachable(key);
      }
    } else {
      throw new Error("unreachable: the edge is highlighted or not");
    }
  };
  /**
   * Rendered features under a screen point, nearest layer first.
   * @param {{x: number, y: number}} point - the screen point
   * @param {string[]} layers - the layers to query
   */
  const hit = (point, layers) =>
    map.queryRenderedFeatures(
      [
        [point.x - hitRadius(), point.y - hitRadius()],
        [point.x + hitRadius(), point.y + hitRadius()],
      ],
      { layers },
    );
  /**
   * The edge of the loaded terrain under a screen point.
   * @param {{x: number, y: number}} point - the screen point
   * @returns {import("./eurodem.mjs").TerrainEdge | null} the edge, null for none
   */
  const edgeAt = (point) => {
    const [feature] = hit(point, ["terrain-edges"]);
    if (feature === undefined) {
      return null;
    } else if (typeof feature === "object") {
      const key = String(feature.properties["key"]);
      return defined(drawn.edges.get(key), `the map shows an unknown terrain edge ${key}`);
    } else {
      throw unreachable(feature);
    }
  };
  /**
   * The terrain tile URL of the mesh at its current version and its deepest tiles: graded and deeper in the ski scene.
   * @returns {{url: string, maxzoom: number}} the URL template and the zoom
   */
  const demTiles = () => {
    const zoom = drawn.gradedZoom;
    if (typeof zoom === "number") {
      return {
        url: `eurodem://${GRADED_PREFIX}${String(drawn.terrainVersion)}${TILE_XYZ}`,
        maxzoom: zoom,
      };
    } else if (zoom === null) {
      return {
        url: `eurodem://v${String(drawn.terrainVersion)}${TILE_XYZ}`,
        maxzoom: TERRAIN_MAXZOOM,
      };
    } else {
      throw unreachable(zoom);
    }
  };
  /**
   * Show the mesh of the terrain's box, or none, at the current version: the ski scene's graded terrain from deeper tiles, so its earthwork shows.
   */
  const showDem = () => {
    if (map.getSource("dem") !== undefined) {
      map.setTerrain(null);
      map.removeSource("dem");
    } else if (map.getSource("dem") === undefined) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    const box = drawn.terrainBox;
    if (box === null) {
      // No terrain: the map shows no mesh.
    } else if (typeof box === "object") {
      map.addSource("dem", {
        type: "raster-dem",
        tiles: [demTiles().url],
        tileSize: 256,
        maxzoom: demTiles().maxzoom,
        encoding: "terrarium",
        bounds: [box.west, box.south, box.east, box.north],
      });
      map.setTerrain({ source: "dem", exaggeration: 1 });
    } else {
      throw unreachable(box);
    }
  };
  /**
   * The URL of the ski scene's landscape tiles at a new version, so every tile is drawn anew.
   * @returns {string} the URL template
   */
  const landscapeTiles = () => {
    drawn.landscapeVersion += 1;
    return `${LANDSCAPE_SCHEME}v${String(drawn.landscapeVersion)}${TILE_XYZ}`;
  };
  /**
   * Draw the ski scene's landscape tiles anew: the terrain they lie on changed.
   */
  const redrawLandscape = () => {
    rasterSource(map, SCENE_LANDSCAPE).setTiles([landscapeTiles()]);
  };
  /**
   * Show the terrain of the mosaic whose sampled box is given, or none; new version strings reload every terrain and topo tile.
   * @param {Box | null} box - the sampled box of the mosaic's bounding rectangle, null for no terrain
   */
  const showMesh = (box) => {
    drawn.terrainVersion += 1;
    drawn.terrainBox = box;
    rasterSource(map, "topo").setTiles([`topo://v${String(drawn.terrainVersion)}${TILE_XYZ}`]);
    // The ski scene's landscape lies on the terrain, so its tiles are drawn anew too while the scene shows.
    if (map.getSource(SCENE_LANDSCAPE) !== undefined) {
      redrawLandscape();
    } else if (map.getSource(SCENE_LANDSCAPE) === undefined) {
      // The ski scene is not shown, so no landscape is drawn.
    } else {
      throw new Error("unreachable: the ski scene's landscape is shown or not");
    }
    showDem();
  };

  /**
   * The padding of the part of the map the menu, the tool card and the ski simulator's arrows leave free: a hidden card or control measures zero and pads nothing. A menu across most of the width is the phone layout, where the menu lies over the top, the card under it or over the bottom and the arrows across the bottom, and the tallest stretch between them is free; beside it, the menu pads the left and the card the right, and the arrows leave the bottom's middle free.
   * @returns {{top: number, bottom: number, left: number, right: number}} the padding, px
   */
  const freePadding = () => {
    const [menu, card, arrows] = [rect("#sidebar"), rect("#panel"), rect("#ski-controls .ski-pad")];
    const [shown, across] = [Math.sign(card.width), 2 * menu.width > container.clientWidth];
    const padding = { top: 0, bottom: 0, left: 0, right: 0 };
    if (across) {
      Object.assign(
        padding,
        freeStretch(
          container.clientHeight,
          [menu, card, arrows].filter((box) => box.height > 0),
        ),
      );
    } else if (!across) {
      Object.assign(padding, {
        left: menu.right,
        right: shown * (container.clientWidth - card.left),
      });
    } else {
      throw new Error("unreachable: the menu lies across the map or beside it");
    }
    return padding;
  };

  return {
    map,
    /**
     * The terrain mesh of the planner's mosaic, which replaces any earlier one, and the edges of its rectangles.
     * @param {Box} bounds - the bounds of the mosaic's bounding rectangle
     * @param {import("./eurodem.mjs").WindowMeta[]} rects - the rectangles of the mosaic
     */
    setTerrain(bounds, rects) {
      showMesh(sampledBox(bounds));
      drawEdges(terrainEdges(rects));
    },
    /**
     * No terrain mesh and no edges, once the planner holds no terrain.
     */
    clearTerrain() {
      showMesh(null);
      drawEdges([]);
    },
    edgeAt,
    /**
     * Lay the ski scene's forest floor on its snow, under the scene's layer that is named, from the landscape the terrain worker holds.
     * @param {string} before - the scene's layer the landscape lies under
     */
    showSceneLandscape(before) {
      map.addSource(SCENE_LANDSCAPE, {
        type: "raster",
        tiles: [landscapeTiles()],
        tileSize: TILE_PX,
        // Deeper than the scene's terrain tiles: the mesh's texture is drawn at the camera's zoom, and a forest's edge drawn from a coarser tile smears into a blur.
        maxzoom: LANDSCAPE_MAXZOOM,
      });
      map.addLayer({ id: SCENE_LANDSCAPE, type: "raster", source: SCENE_LANDSCAPE }, before);
    },
    /**
     * Remove the ski scene's landscape, as the scene draws nothing outside its mode.
     */
    hideSceneLandscape() {
      map.removeLayer(SCENE_LANDSCAPE);
      map.removeSource(SCENE_LANDSCAPE);
    },
    /**
     * Grade the mesh with the ground the terrain worker holds for the ski scene, the planner's lakes and earthwork, or show the planner's own terrain again; a new grading of the graded mesh reloads its tiles, the topo tiles stay, and the scene's tiles are counted anew.
     * @param {{zoom: number} | null} ground - the ski scene's ground with the zoom of its deepest tiles, null for the planner's own terrain
     */
    gradeTerrain(ground) {
      const zoom = gradedZoomOf(ground);
      const isRegraded = zoom !== null && zoom === drawn.gradedZoom;
      scene.tiles = { requested: 0, answered: 0 };
      drawn.terrainVersion += 1;
      drawn.gradedZoom = zoom;
      if (isRegraded) {
        rasterSource(map, "dem").setTiles([demTiles().url]);
      } else if (!isRegraded) {
        showDem();
      } else {
        throw unreachable(isRegraded);
      }
    },
    /**
     * The ski scene's graded terrain and forest floor tiles asked for and answered since the terrain was last graded.
     * @returns {Readonly<TileTally>} the tally
     */
    sceneTiles: () => scene.tiles,
    /**
     * The cursor over the map: a pointer over a highlighted edge of the loaded terrain, otherwise the map's grab hand.
     * @param {{isDragging: boolean}} state - whether the map is being dragged
     */
    cursor({ isDragging }) {
      if (drawn.hoveredEdge !== null) {
        return "pointer";
      } else if (isDragging) {
        return "grabbing";
      } else if (!isDragging) {
        return "grab";
      } else {
        throw unreachable(isDragging);
      }
    },
    /**
     * Highlight the edge of the loaded terrain under the mouse, with a pointer cursor, as the sign that a click there loads more terrain.
     * @param {{x: number, y: number}} point - the mouse position
     */
    hoverEdge(point) {
      const edge = edgeAt(point);
      if (edge === null) {
        hoverKey(null);
      } else if (typeof edge === "object") {
        hoverKey(edgeKey(edge));
      } else {
        throw unreachable(edge);
      }
    },
    /**
     * Resolves once the map has applied every source update sent so far, loaded the tiles of every geometry source and drawn a frame of them, so picking and rendered-feature queries see the drawn state. It waits on these sources alone: topo and terrain tiles, and camera moves, do not delay it.
     * @returns {Promise<void>} resolves once the geometry is drawn
     */
    async settled() {
      await Promise.all(pending);
      await Promise.all(Object.keys(GEOJSON_SOURCES).map(async (id) => sourceLoaded(map, id)));
      const rendered = new Promise((resolve) => {
        map.once("render", resolve);
      });
      map.triggerRepaint();
      await rendered;
    },
    /**
     * Draw the state's slopes, walks, nodes and proposals as the builds in the planner's queue show them; a source whose inputs are unchanged keeps its data.
     * @param {import("./protocol.mjs").State} state - the planner state
     * @param {MapSelection} selection - what is highlighted
     */
    render(state, { selectedId, selectedNodes, currentProposal, building }) {
      const isNewState = state !== drawn.state;
      const isNewDesign = isNewState || building !== drawn.building;
      const isNewNodeSelection = [...selectedNodes].join("\n") !== [...drawn.selectedNodes].join("\n");
      if (isNewDesign) {
        drawn.shown = shownDesign(state, building);
        drawn.stationed = { ...drawn.shown, lifts: standingLifts(state, building) };
      } else if (!isNewDesign) {
        // The same state and queue show the same design.
      } else {
        throw new Error("unreachable: the shown design changed or not");
      }
      const shown = present(drawn.shown, "the shown design");
      const stationed = present(drawn.stationed, "the shown design with its standing lifts");
      // Each source with whether its inputs changed and how it is drawn; only the changed ones are drawn again.
      const sources = [
        {
          isStale: isNewDesign,
          draw: () => {
            updateSlopes(shown.slopes);
            update("hub-links", hubLinkFeatures(shown));
          },
        },
        {
          isStale: isNewDesign || isNewNodeSelection,
          draw: () => {
            drawNodes(stationed, selectedNodes);
          },
        },
        {
          isStale: isNewDesign || selectedId !== drawn.selectedId,
          draw: () => {
            update(
              "selection",
              slopeSegments(
                shown.slopes.filter((slope) => slope.id === selectedId),
                {},
              ),
            );
          },
        },
        {
          isStale: isNewState || currentProposal !== drawn.currentProposal || building !== drawn.building,
          draw: () => {
            const { slopes } = proposalLines({
              state,
              currentProposal,
              building,
              colour: INK,
              heightAt: shownHeight(map),
            });
            update("proposal-slopes", { type: "FeatureCollection", features: slopes });
          },
        },
      ];
      const stale = sources.filter((source) => source.isStale);
      for (const source of stale) {
        source.draw();
      }
      drawn.state = state;
      drawn.selectedId = selectedId;
      drawn.selectedNodes = new Set(selectedNodes);
      drawn.currentProposal = currentProposal;
      drawn.building = building;
    },
    /**
     * A dragged node follows the mouse until its release, and stays where the drag holds it when a build in the planner's queue redraws the nodes meanwhile; a node the map no longer shows, as such a build took it away, previews nothing.
     * @param {string} id - the node id
     * @param {LonLat} lngLat - the mouse position
     * @returns {boolean} whether the map shows the node
     */
    previewNode(id, lngLat) {
      const feature = drawn.nodes.features.find((node) => node.properties.id === id);
      if (feature === undefined) {
        drawn.preview = null;
        return false;
      } else if (typeof feature === "object") {
        drawn.preview = { id, at: lngLat };
        feature.geometry.coordinates = lngLat;
        update("nodes", drawn.nodes);
        return true;
      } else {
        throw unreachable(feature);
      }
    },
    /**
     * A drag that ends puts its node back where the shown design has it, which a move's stand-in then takes to where it was dropped.
     */
    endPreview() {
      if (drawn.preview === null) {
        // No node is previewed, so none is put back.
      } else if (drawn.stationed === null) {
        throw new Error("a node was previewed before any state was drawn");
      } else if (typeof drawn.stationed === "object") {
        drawn.preview = null;
        drawNodes(drawn.stationed, drawn.selectedNodes);
      } else {
        throw unreachable(drawn.stationed);
      }
    },
    /**
     * Every node in the node editor and the route planner; otherwise only stations and selected nodes.
     * @param {boolean} all - whether every node shows
     */
    showAllNodes(all) {
      const isSome = !all;
      if (all) {
        map.setFilter("nodes", null);
      } else if (isSome) {
        map.setFilter("nodes", STATIONS_AND_SELECTED);
      } else {
        throw new Error("unreachable: every node shows or not");
      }
    },
    /**
     * Draw the sketch or the lasso.
     * @param {LonLat[]} points - its points
     * @param {boolean} closed - whether it is a closed lasso
     */
    setSketch(points, closed) {
      const sketch = JSON.stringify([points, closed]);
      if (sketch === drawn.sketch) {
        // The sketch is drawn already.
      } else if (sketch !== drawn.sketch) {
        drawn.sketch = sketch;
        const isRing = closed && points.length > 2;
        const isOpen = !isRing;
        if (isRing) {
          update("sketch", lineFeature([...points, itemAt(points, 0)]));
        } else if (isOpen) {
          update("sketch", lineFeature(points));
        } else {
          throw new Error("unreachable: a sketch is a closed ring or not");
        }
        update("sketch-points", pointFeatures(points));
      } else {
        throw new Error("unreachable: the sketch is drawn or not");
      }
    },
    /**
     * The sketch's line carried straight on to the mouse while the tool waits for the next click; the next drawn sketch replaces it.
     * @param {LonLat[]} points - the sketch's points, then the mouse position
     */
    previewSketch(points) {
      // The previewed line is no sketch of the app, so the next sketch is drawn whatever it holds.
      drawn.sketch = "";
      update("sketch", lineFeature(points));
    },
    hit,
    freePadding,
    /**
     * Fly the camera so ground points fill the part of the map the menu and the tool card leave free, every one on the screen under the camera's tilt.
     * MapLibre fits their box as if it looked straight down, so the points are measured under the tilted target with MapLibre's own projection, unseen as no frame renders between the two jumps, and the camera backs off once by their overflow.
     * Where no zoom fits their box into the free part, the camera stays, as MapLibre's own fit leaves it; a resort's thousands of points are reduced by a loop, never spread into one call.
     * @param {readonly (LonLat | LonLatZ)[]} points - the points, at least one
     */
    flyTo(points) {
      const [lon, lat] = [extremaOf(points.map((point) => point[0])), extremaOf(points.map((point) => point[1]))];
      const box = /** @type {[number, number, number, number]} */ ([lon.min, lat.min, lon.max, lat.max]);
      const fit = { padding: freePadding(), pitch: 55 };
      const target = map.cameraForBounds(box, fit);
      if (target === undefined) {
        // No zoom fits the box into the free part of the map: the camera stays, as MapLibre's own fit leaves it.
      } else if (target !== undefined) {
        const here = { center: map.getCenter(), zoom: map.getZoom(), pitch: map.getPitch(), bearing: map.getBearing() };
        map.jumpTo({ ...target, pitch: fit.pitch });
        const shown = points.map((point) => map.project([point[0], point[1]]));
        map.jumpTo(here);
        const { top, bottom, left, right } = fit.padding;
        const free = { x: (container.clientWidth - left - right) / 2, y: (container.clientHeight - top - bottom) / 2 };
        const overflow = extremaOf([
          1,
          ...shown.map(({ x, y }) =>
            Math.max(Math.abs(x - left - free.x) / free.x, Math.abs(y - top - free.y) / free.y),
          ),
        ]).max;
        map.fitBounds(box, { ...fit, maxZoom: defined(target.zoom, "its zoom") - Math.log2(overflow), duration: 1200 });
      } else {
        throw new Error("unreachable: a box fits the free part of the map or not");
      }
    },
  };
};
