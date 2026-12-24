/*
MapLibre map: OpenTopoMap base, the always-on 3D terrain served from the planner's terrain mosaic, and the draped layers for slopes, walk connections, nodes, proposals, the sketch and the clickable edges of the loaded terrain.
It draws only geometry the worker returned and terrain only where the loaded terrain holds data; outside it the map shows nothing.
*/
import * as maplibregl from "../vendor/maplibre-gl/maplibre-gl.mjs";
import { hubLinkFeatures, lineFeature, nodeFeatures, pointFeatures, ribbonWidth, slopeSegments } from "./state.mjs";
import { COLOUR_HEX } from "./planner.mjs";
import { COVERAGE, sampledBox, terrainEdges } from "./eurodem.mjs";
import { TERRAIN_MAXZOOM, TILE_PX } from "./drape.mjs";
import { itemAt, unreachable } from "./strict.mjs";

/**
 * @typedef {import("./protocol.mjs").Box} Box
 * @typedef {import("./protocol.mjs").LonLat} LonLat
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
 */
/**
 * The map and its drawing operations, as createMap resolves them.
 * @typedef {Awaited<ReturnType<typeof createMap>>} MapView
 */

export const LIFT_COLOUR = "#7b3fe4";
export const ACCENT = "#116149";
const INK = "#15251d";
// The tile path of a raster source; a plain string, since the braces are MapLibre's placeholders.
const TILE_XYZ = "/{z}/{x}/{y}";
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
const EMPTY = { type: "FeatureCollection", features: [] };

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

// The slopes source changes feature by feature, so its segments carry their own id, and an edge carries its key for its hover state.
/** @type {Readonly<Record<string, {promoteId?: string}>>} */
const GEOJSON_SOURCES = {
  "terrain-edges": { promoteId: "key" },
  "hub-links": {},
  "proposal-slopes": {},
  selection: {},
  slopes: { promoteId: "fid" },
  nodes: {},
  sketch: {},
  "sketch-points": {},
};
// An edge of the loaded terrain is a line that shows only under the mouse, so nothing is drawn beyond the terrain otherwise; its width is the target a click hits it in, besides the hit radius.
const EDGE_PX = 6;
const HOVERED_EDGE_OPACITY = 0.85;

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
    paint: { "line-color": "#ffffff", "line-width": ribbonWidth(SELECTION_HALO_PX) },
  },
  {
    id: "slopes",
    type: "line",
    source: "slopes",
    layout: { "line-join": "round", "line-cap": "round" },
    paint: { "line-color": ["get", "colour"], "line-width": ribbonWidth(0), "line-opacity": 0.85 },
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
    paint: { "line-color": INK, "line-width": 2.5, "line-dasharray": [2, SKETCH_GAP] },
  },
  {
    id: "nodes",
    type: "circle",
    source: "nodes",
    filter: STATIONS_AND_SELECTED,
    paint: {
      "circle-radius": ["case", ["get", "selected"], SELECTED_NODE_RADIUS_PX, NODE_RADIUS_PX],
      "circle-color": ["case", ["get", "selected"], ACCENT, ["get", "station"], LIFT_COLOUR, "#ffffff"],
      "circle-stroke-color": ["case", ["get", "selected"], "#ffffff", INK],
      "circle-stroke-width": ["case", ["get", "selected"], SELECTED_NODE_STROKE_PX, NODE_STROKE_PX],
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
const geojsonSource = (map, id) => {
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
 * The map's raster source of the topo tiles.
 * @param {maplibregl.Map} map - the map
 * @returns {maplibregl.RasterTileSource} the source
 */
const topoSource = (map) => {
  const source = map.getSource("topo");
  if (!(source instanceof maplibregl.RasterTileSource)) {
    throw new TypeError("map source topo is not a raster source");
  } else if (source instanceof maplibregl.RasterTileSource) {
    return source;
  } else {
    throw new Error("unreachable: the topo source is a raster source or not");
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
 * Serve terrain tiles through the eurodem:// protocol.
 * @param {(z: number, x: number, y: number) => Promise<ImageBitmap>} terrainTile - renders one terrarium tile
 */
const addTerrainProtocol = (terrainTile) => {
  maplibregl.addProtocol("eurodem", async (parameters) => {
    const { z, x, y } = tileOf(parameters.url);
    return { data: await terrainTile(z, x, y) };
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
  // The app stores nothing persistently, so no tile is kept in the browser's HTTP cache either.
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
 * Serve OpenTopoMap tiles through the topo:// protocol, draped as the terrain worker says: MapLibre lays its 3D terrain over the whole map, at 0 m wherever the loaded terrain holds no data, so the topo tile shows only where the mesh rests on data; outside the loaded terrain the map shows nothing, and a tile wholly outside it is never downloaded.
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
        return { data: await maskTile(await fetchTopo(tile, abortController.signal), found.mask) };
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
 * @param {(z: number, x: number, y: number) => Promise<ImageBitmap>} options.terrainTile - renders one terrarium tile
 * @param {(z: number, x: number, y: number) => Promise<Drape>} options.drape - the drape of one topo tile on the current terrain
 */
export const createMap = async ({ container, terrainTile, drape }) => {
  addTerrainProtocol(terrainTile);
  addTopoProtocol(drape);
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
  for (const layer of LAYERS) {
    map.addLayer(layer);
  }
  // What the sources show, so a render resends only the sources whose inputs changed.
  const drawn = {
    terrainVersion: 0,
    /** @type {NodeCollection} */
    nodes: EMPTY,
    /** @type {import("./protocol.mjs").State | null} */
    state: null,
    /** @type {string | null} */
    selectedId: null,
    /** @type {ReadonlySet<string>} */
    selectedNodes: new Set(),
    currentProposal: 0,
    // A dragged node shows its preview position until the next render puts it back where the state has it.
    isPreviewed: false,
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
   * The drawn segments of each slope and the inputs they were drawn from, so a new state resends only the slopes it changed.
   * @type {Map<string, {key: string, fids: string[]}>}
   */
  const drawnSlopes = new Map();
  /**
   * List the segments of a slope that is new or changed for removal and addition, and record them as drawn; an unchanged slope keeps its segments.
   * @param {import("./protocol.mjs").Slope} slope - a slope of the new state
   * @param {string[]} remove - the segment ids to remove, which this extends
   * @param {import("./state.mjs").SegmentCollection["features"]} add - the segments to add, which this extends
   */
  const redrawSlope = (slope, remove, add) => {
    const key = JSON.stringify([slope.class, slope.coords, slope.width]);
    const before = drawnSlopes.get(slope.id);
    if (before !== undefined && before.key === key) {
      // An unchanged slope keeps its segments.
    } else if (before === undefined || before.key !== key) {
      if (before !== undefined) {
        remove.push(...before.fids);
      } else if (before === undefined) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
      const { features } = slopeSegments([slope], {});
      add.push(...features);
      drawnSlopes.set(slope.id, { key, fids: features.map((feature) => feature.properties.fid) });
    } else {
      throw new Error("unreachable: a slope is drawn unchanged or not");
    }
  };
  /**
   * Send the slopes source only the segments of the slopes that are new, changed or gone: a full resend of every segment costs the main thread most of a state change.
   * @param {import("./protocol.mjs").Slope[]} slopes - the slopes of the new state
   */
  const updateSlopes = (slopes) => {
    /** @type {string[]} */
    const remove = [];
    /** @type {import("./state.mjs").SegmentCollection["features"]} */
    const add = [];
    const kept = new Set(slopes.map((slope) => slope.id));
    const gone = [...drawnSlopes].filter(([drawnId]) => !kept.has(drawnId));
    for (const [id, before] of gone) {
      remove.push(...before.fids);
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
   * Draw the nodes of the drawn state at the positions it has, with the selected ones marked.
   * @param {import("./protocol.mjs").State} state - the planner state
   * @param {ReadonlySet<string>} selectedNodes - the selected nodes
   */
  const drawNodes = (state, selectedNodes) => {
    drawn.nodes = nodeFeatures(state.nodes);
    for (const feature of drawn.nodes.features) {
      feature.properties.selected = selectedNodes.has(feature.properties.id);
    }
    update("nodes", drawn.nodes);
    drawn.isPreviewed = false;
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
      const edge = drawn.edges.get(key);
      if (edge === undefined) {
        throw new Error(`the map shows an unknown terrain edge ${key}`);
      } else if (typeof edge === "object") {
        return edge;
      } else {
        throw unreachable(edge);
      }
    } else {
      throw unreachable(feature);
    }
  };
  /**
   * Show the terrain of the mosaic whose sampled box is given, or none; new version strings reload every terrain and topo tile.
   * @param {Box | null} box - the sampled box of the mosaic's bounding rectangle, null for no terrain
   */
  const showMesh = (box) => {
    drawn.terrainVersion += 1;
    if (map.getSource("dem") !== undefined) {
      map.setTerrain(null);
      map.removeSource("dem");
    } else if (map.getSource("dem") === undefined) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    topoSource(map).setTiles([`topo://v${String(drawn.terrainVersion)}${TILE_XYZ}`]);
    if (box === null) {
      // No terrain: the map shows no mesh.
    } else if (typeof box === "object") {
      map.addSource("dem", {
        type: "raster-dem",
        tiles: [`eurodem://v${String(drawn.terrainVersion)}${TILE_XYZ}`],
        tileSize: 256,
        maxzoom: TERRAIN_MAXZOOM,
        encoding: "terrarium",
        bounds: [box.west, box.south, box.east, box.north],
      });
      map.setTerrain({ source: "dem", exaggeration: 1 });
    } else {
      throw unreachable(box);
    }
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
     * Draw the state's slopes, walks, nodes and proposals; a source whose inputs are unchanged keeps its data.
     * @param {import("./protocol.mjs").State} state - the planner state
     * @param {MapSelection} selection - what is highlighted
     */
    render(state, { selectedId, selectedNodes, currentProposal }) {
      const isNewState = state !== drawn.state;
      const isNewNodeSelection = [...selectedNodes].join("\n") !== [...drawn.selectedNodes].join("\n");
      // Each source with whether its inputs changed and how it is drawn; only the changed ones are drawn again.
      const sources = [
        {
          isStale: isNewState,
          draw: () => {
            updateSlopes(state.slopes);
            update("hub-links", hubLinkFeatures(state));
          },
        },
        {
          isStale: isNewState || isNewNodeSelection || drawn.isPreviewed,
          draw: () => {
            drawNodes(state, selectedNodes);
          },
        },
        {
          isStale: isNewState || selectedId !== drawn.selectedId,
          draw: () => {
            update(
              "selection",
              slopeSegments(
                state.slopes.filter((slope) => slope.id === selectedId),
                {},
              ),
            );
          },
        },
        {
          isStale: isNewState || currentProposal !== drawn.currentProposal,
          draw: () => {
            const proposalSlopes = state.proposals.flatMap(
              (proposal, index) => slopeSegments(proposal.slopes, { current: index === currentProposal }).features,
            );
            update("proposal-slopes", { type: "FeatureCollection", features: proposalSlopes });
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
    },
    /**
     * A dragged node follows the mouse until the worker answers the move.
     * @param {string} id - the node id
     * @param {LonLat} lngLat - the mouse position
     */
    previewNode(id, lngLat) {
      const feature = drawn.nodes.features.find((node) => node.properties.id === id);
      if (feature === undefined) {
        throw new Error(`the map shows no node ${id}`);
      } else if (typeof feature === "object") {
        feature.geometry.coordinates = lngLat;
        drawn.isPreviewed = true;
        update("nodes", drawn.nodes);
      } else {
        throw unreachable(feature);
      }
    },
    /**
     * A drag that ends without a move puts its node back where the drawn state has it.
     */
    endPreview() {
      if (!drawn.isPreviewed) {
        // No node is previewed, so none is put back.
      } else if (drawn.state === null) {
        throw new Error("a node was previewed before any state was drawn");
      } else if (typeof drawn.state === "object") {
        drawNodes(drawn.state, drawn.selectedNodes);
      } else {
        throw unreachable(drawn.state);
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
    hit,
    /**
     * Fly the camera to a box.
     * @param {Box} bounds - the box
     */
    flyTo(bounds) {
      map.fitBounds(
        [
          [bounds.west, bounds.south],
          [bounds.east, bounds.north],
        ],
        { padding: { top: 60, bottom: 60, left: 380, right: 420 }, pitch: 55, duration: 1200 },
      );
    },
  };
};
