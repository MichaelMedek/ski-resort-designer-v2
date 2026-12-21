/*
MapLibre map: OpenTopoMap base, the always-on 3D terrain served from the planner's terrain window, and the draped layers for slopes, walk connections, nodes, proposals and the sketch.
It draws only geometry the worker returned and terrain only where the window holds data; elsewhere the base map lies flat, and no wall drops to it.
*/
import * as maplibregl from "../vendor/maplibre-gl/maplibre-gl.mjs";
import { hubLinkFeatures, lineFeature, nodeFeatures, pointFeatures, ribbonWidth, slopeSegments } from "./state.mjs";
import { COLOUR_HEX } from "./planner.mjs";
import { COVERAGE, sampledBox } from "./eurodem.mjs";
import { TERRAIN_MAXZOOM, TILE_PX } from "./drape.mjs";
import { itemAt } from "./strict.mjs";

/**
 * @typedef {import("./protocol.mjs").Box} Box
 * @typedef {import("./protocol.mjs").LonLat} LonLat
 * @typedef {import("./state.mjs").NodeCollection} NodeCollection
 */
/**
 * The drape of one topo tile as the terrain worker answers it: whole, or a mask of the pixels that show.
 * @typedef {{kind: "whole"} | {kind: "masked", mask: ImageBitmap}} Drape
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
const ACCENT = "#116149";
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
const SELECTED_NODE_RADIUS_PX = 8;
const NODE_STROKE_PX = 1.5;
const SELECTED_NODE_STROKE_PX = 3;
// Half the side of the square a click hits features in.
const HIT_RADIUS_PX = 6;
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

const GEOJSON_SOURCES = ["hub-links", "proposal-slopes", "selection", "slopes", "nodes", "sketch", "sketch-points"];

/** @type {maplibregl.FilterSpecification} */
const STATIONS_AND_SELECTED = ["any", ["get", "station"], ["get", "selected"]];

/** @type {maplibregl.LayerSpecification[]} */
const LAYERS = [
  {
    id: "hub-links",
    type: "line",
    source: "hub-links",
    paint: {
      "line-color": ["case", ["get", "both"], COLOUR_HEX.green, COLOUR_HEX.blue],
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
    id: "sketch-points",
    type: "circle",
    source: "sketch-points",
    paint: { "circle-radius": 5.5, "circle-color": ACCENT, "circle-stroke-color": "#ffffff", "circle-stroke-width": 2 },
  },
  {
    id: "nodes",
    type: "circle",
    source: "nodes",
    filter: STATIONS_AND_SELECTED,
    paint: {
      "circle-radius": ["case", ["get", "selected"], SELECTED_NODE_RADIUS_PX, NODE_RADIUS_PX],
      "circle-color": ["case", ["get", "station"], LIFT_COLOUR, "#ffffff"],
      "circle-stroke-color": ["case", ["get", "selected"], ACCENT, INK],
      "circle-stroke-width": ["case", ["get", "selected"], SELECTED_NODE_STROKE_PX, NODE_STROKE_PX],
    },
  },
];

/**
 * Replace the data of one of the map's GeoJSON sources.
 * @param {maplibregl.Map} map - the map
 * @param {string} id - the source id
 * @param {Parameters<maplibregl.GeoJSONSource["setData"]>[0]} data - the new data
 * @returns {Promise<void>} resolves once the source holds the data
 * @throws {Error} when the map has no GeoJSON source of that id
 */
const setData = async (map, id, data) => {
  const source = map.getSource(id);
  if (!(source instanceof maplibregl.GeoJSONSource)) {
    throw new TypeError(`map source ${id} is not a GeoJSON source`);
  }
  await source.setData(data);
};

/**
 * Resolves once every tile of a source the view needs has loaded the source's current data: an update applied to a GeoJSON source reloads its tiles, and a camera move may need new ones. The map draws a frame after every tile it loads, so the source is checked after each frame.
 * @param {maplibregl.Map} map - the map
 * @param {string} id - the source id
 * @returns {Promise<void>} resolves once the source is loaded
 */
const sourceLoaded = async (map, id) =>
  new Promise((resolve) => {
    if (map.isSourceLoaded(id)) {
      resolve();
      return;
    }
    const check = () => {
      if (!map.isSourceLoaded(id)) {
        return;
      }
      map.off("render", check);
      resolve();
    };
    map.on("render", check);
    map.triggerRepaint();
  });

/**
 * The map's raster source of the topo tiles.
 * @param {maplibregl.Map} map - the map
 * @returns {maplibregl.RasterTileSource} the source
 * @throws {TypeError} when the topo source is no raster source
 */
const topoSource = (map) => {
  const source = map.getSource("topo");
  if (!(source instanceof maplibregl.RasterTileSource)) {
    throw new TypeError("map source topo is not a raster source");
  }
  return source;
};

/**
 * The z/x/y of a tile URL of one of the map's protocols.
 * @param {string} url - the tile URL
 * @returns {{z: number, x: number, y: number}} the tile
 * @throws {Error} when the URL lacks z/x/y
 */
const tileOf = (url) => {
  const [z, x, y] = url.split("/").slice(-TILE_PARTS).map(Number);
  if (z === undefined || x === undefined || y === undefined) {
    throw new Error(`tile URL ${url} lacks z/x/y`);
  }
  return { z, x, y };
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
 * @throws {Error} when no 2D canvas is available
 */
const maskTile = async (bytes, mask) => {
  const image = await createImageBitmap(new Blob([bytes]));
  const canvas = new OffscreenCanvas(TILE_PX, TILE_PX);
  const context = canvas.getContext("2d");
  if (context === null) {
    throw new Error("no 2D canvas for the topo tiles");
  }
  context.drawImage(image, 0, 0);
  context.globalCompositeOperation = "destination-in";
  context.drawImage(mask, 0, 0);
  image.close();
  mask.close();
  return canvas.transferToImageBitmap();
};

/**
 * Load one OpenTopoMap tile.
 * @param {{z: number, x: number, y: number}} tile - the tile
 * @param {AbortSignal} signal - aborts the download when MapLibre no longer needs the tile
 * @returns {Promise<ArrayBuffer>} the tile image
 * @throws {Error} when the server answers with an error status
 */
const fetchTopo = async ({ z, x, y }, signal) => {
  const sub = itemAt(TOPO_SUBDOMAINS, (x + y) % TOPO_SUBDOMAINS.length);
  const url = `https://${sub}.tile.opentopomap.org/${String(z)}/${String(x)}/${String(y)}.png`;
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`OpenTopoMap tile ${url} answered ${String(response.status)}`);
  }
  return response.arrayBuffer();
};

/**
 * Serve OpenTopoMap tiles through the topo:// protocol, draped as the terrain worker says: MapLibre lays its 3D terrain over the whole map, at 0 m wherever the window holds no data, so the topo tile shows flat where the mesh rests on no data, draped where it rests on data, and is cleared over the wall the mesh draws between the two.
 * @param {(z: number, x: number, y: number) => Promise<Drape>} drape - the drape of one topo tile
 */
const addTopoProtocol = (drape) => {
  maplibregl.addProtocol("topo", async (parameters, abortController) => {
    const tile = tileOf(parameters.url);
    const [bytes, found] = await Promise.all([fetchTopo(tile, abortController.signal), drape(tile.z, tile.x, tile.y)]);
    return { data: found.kind === "whole" ? bytes : await maskTile(bytes, found.mask) };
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
  });
  await new Promise((resolve) => {
    map.once("load", resolve);
  });
  for (const id of GEOJSON_SOURCES) {
    map.addSource(id, { type: "geojson", data: EMPTY });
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
    nodeSelection: "",
    currentProposal: 0,
    // A dragged node shows its preview position until the next render puts it back where the state has it.
    isPreviewed: false,
    sketch: "",
  };
  /**
   * The source updates the map has not applied yet; an action completes once it has applied them.
   * @type {Set<Promise<void>>}
   */
  const pending = new Set();
  /**
   * Replace the data of a source and keep the update pending until the map has applied it.
   * @param {string} id - the source id
   * @param {Parameters<maplibregl.GeoJSONSource["setData"]>[0]} data - the new data
   */
  const update = (id, data) => {
    const applied = setData(map, id, data);
    pending.add(applied);
    // A rejected update reaches the crash screen as an unhandled rejection.
    void applied.then(() => {
      pending.delete(applied);
    });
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
   * Show the terrain of the window whose sampled box is given, or none; new version strings reload every terrain and topo tile.
   * @param {Box | null} box - the window's sampled box, null for no terrain
   */
  const showMesh = (box) => {
    drawn.terrainVersion += 1;
    if (map.getSource("dem") !== undefined) {
      map.setTerrain(null);
      map.removeSource("dem");
    }
    topoSource(map).setTiles([`topo://v${String(drawn.terrainVersion)}${TILE_XYZ}`]);
    if (box === null) {
      return;
    }
    map.addSource("dem", {
      type: "raster-dem",
      tiles: [`eurodem://v${String(drawn.terrainVersion)}${TILE_XYZ}`],
      tileSize: 256,
      maxzoom: TERRAIN_MAXZOOM,
      encoding: "terrarium",
      bounds: [box.west, box.south, box.east, box.north],
    });
    map.setTerrain({ source: "dem", exaggeration: 1 });
  };

  return {
    map,
    /**
     * The terrain mesh of the planner's window, which replaces any earlier one.
     * @param {Box} bounds - the window's bounds
     */
    setTerrain(bounds) {
      showMesh(sampledBox(bounds));
    },
    /**
     * No terrain mesh, once the planner holds no window.
     */
    clearTerrain() {
      showMesh(null);
    },
    /**
     * Resolves once the map has applied every source update sent so far, loaded the tiles of every geometry source and drawn a frame of them, so picking and rendered-feature queries see the drawn state. It waits on these sources alone: topo and terrain tiles, and camera moves, do not delay it.
     * @returns {Promise<void>} resolves once the geometry is drawn
     */
    async settled() {
      await Promise.all(pending);
      await Promise.all(GEOJSON_SOURCES.map(async (id) => sourceLoaded(map, id)));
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
      const nodeSelection = [...selectedNodes].join("\n");
      if (isNewState) {
        update("slopes", slopeSegments(state.slopes, {}));
        update("hub-links", hubLinkFeatures(state));
      }
      if (isNewState || drawn.isPreviewed || nodeSelection !== drawn.nodeSelection) {
        drawNodes(state, selectedNodes);
      }
      if (isNewState || selectedId !== drawn.selectedId) {
        const selected = state.slopes.filter((slope) => slope.id === selectedId);
        update("selection", slopeSegments(selected, {}));
      }
      if (isNewState || currentProposal !== drawn.currentProposal) {
        const proposalSlopes = state.proposals.flatMap(
          (proposal, index) => slopeSegments(proposal.slopes, { current: index === currentProposal }).features,
        );
        update("proposal-slopes", { type: "FeatureCollection", features: proposalSlopes });
      }
      drawn.state = state;
      drawn.selectedId = selectedId;
      drawn.selectedNodes = new Set(selectedNodes);
      drawn.nodeSelection = nodeSelection;
      drawn.currentProposal = currentProposal;
    },
    /**
     * A dragged node follows the mouse until the worker answers the move.
     * @param {string} id - the node id
     * @param {LonLat} lngLat - the mouse position
     * @throws {Error} when the map shows no node of that id
     */
    previewNode(id, lngLat) {
      const feature = drawn.nodes.features.find((node) => node.properties.id === id);
      if (feature === undefined) {
        throw new Error(`the map shows no node ${id}`);
      }
      feature.geometry.coordinates = lngLat;
      drawn.isPreviewed = true;
      update("nodes", drawn.nodes);
    },
    /**
     * A drag that ends without a move puts its node back where the drawn state has it.
     * @throws {Error} when no state was drawn yet
     */
    endPreview() {
      if (!drawn.isPreviewed) {
        return;
      }
      if (drawn.state === null) {
        throw new Error("a node was previewed before any state was drawn");
      }
      drawNodes(drawn.state, drawn.selectedNodes);
    },
    /**
     * Every node in the node editor and the route planner; otherwise only stations and selected nodes.
     * @param {boolean} all - whether every node shows
     */
    showAllNodes(all) {
      map.setFilter("nodes", all ? null : STATIONS_AND_SELECTED);
    },
    /**
     * Draw the sketch or the lasso.
     * @param {LonLat[]} points - its points
     * @param {boolean} closed - whether it is a closed lasso
     */
    setSketch(points, closed) {
      const sketch = JSON.stringify([points, closed]);
      if (sketch === drawn.sketch) {
        return;
      }
      drawn.sketch = sketch;
      const line = closed && points.length > 2 ? [...points, itemAt(points, 0)] : points;
      update("sketch", lineFeature(line));
      update("sketch-points", pointFeatures(points));
    },
    /**
     * Rendered features under a screen point, nearest layer first.
     * @param {{x: number, y: number}} point - the screen point
     * @param {string[]} layers - the layers to query
     */
    hit: (point, layers) =>
      map.queryRenderedFeatures(
        [
          [point.x - HIT_RADIUS_PX, point.y - HIT_RADIUS_PX],
          [point.x + HIT_RADIUS_PX, point.y + HIT_RADIUS_PX],
        ],
        { layers },
      ),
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
