// Shared input helpers of the build modes.
import { defined, present } from "../strict.mjs";

/**
 * @typedef {import("../main.mjs").App} App
 * @typedef {import("../protocol.mjs").LonLat} LonLat
 * @typedef {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} MapMouseEvent
 * @typedef {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapTouchEvent} MapTouchEvent
 */

// The clicks of a double-click land on one point; a sketch keeps it once.
const SAME_POINT_PX = 4;

/**
 * The map of the booted app.
 * @param {App} app - the app
 * @returns {import("../map.mjs").MapView} the map
 */
export const viewOf = (app) => present(app.view, "the map");

/**
 * The geographic position of a mouse or touch event.
 * @param {MapMouseEvent | MapTouchEvent} event - the event
 * @returns {LonLat} [lon, lat]
 */
export const lngLatOf = (event) => [event.lngLat.lng, event.lngLat.lat];

/**
 * Append a clicked point unless it repeats the previous one on screen.
 * @param {App} app - the app
 * @param {LonLat[]} points - the sketch or lasso
 * @param {{event: MapMouseEvent, at: LonLat}} click - the click and the point it places
 */
export const addPoint = (app, points, { event, at }) => {
  const last = points.at(-1);
  if (last === undefined) {
    points.push(at);
  } else if (last !== undefined) {
    const screen = viewOf(app).map.project(last);
    const isRepeat = Math.hypot(screen.x - event.point.x, screen.y - event.point.y) < SAME_POINT_PX;
    if (isRepeat) {
      // A point that repeats the previous one on screen is not appended.
    } else if (!isRepeat) {
      points.push(at);
    } else {
      throw new Error("unreachable: a point repeats the previous one or not");
    }
  } else {
    throw new Error("unreachable: the points have a last one or none");
  }
};

/**
 * The mouse move of a tool that waits for its next click: while the tool holds a point, a straight line follows the mouse from its last point, drawn only, and nothing is planned until the click. A touch screen has no hover, so no line follows a finger.
 * @param {(app: App) => LonLat[]} held - the points the tool holds, in the order its line runs
 * @returns {(app: App, event: MapMouseEvent) => void} the move handler
 */
export const followFrom = (held) => (app, event) => {
  const points = held(app);
  const isStarted = points.length > 0;
  const isEmpty = !isStarted;
  if (isStarted) {
    viewOf(app).previewSketch([...points, lngLatOf(event)]);
  } else if (isEmpty) {
    // Before the first click no line follows the mouse.
  } else {
    throw new Error("unreachable: the tool holds a point or none");
  }
};

/**
 * The mouse move of the slope sketch and the lift: the line follows from the sketch's last point or the first station.
 */
export const followPointer = followFrom((app) => app.sketch);

/**
 * A build's reply that sets nothing beside the state: the state it carries, or its refusal's sentence, is all it sets.
 */
export const keepState = () => {
  // The state or the refusal's sentence is taken already.
};

/**
 * Build a lift or slope from its completing click: one action that draws its stand-in as a proposal at once and queues its request in the planner, so the next lift or slope can be placed at once while the planner builds this one in the background.
 * @param {App} app - the app
 * @param {import("../state.mjs").StandIn} standIn - the clicked line
 * @param {"place_lift" | "route_slope"} method - the planner request that builds it
 * @param {import("../rpc.mjs").Arguments} args - its arguments
 */
export const buildFromClick = (app, standIn, method, args) => {
  void app.act(() => {
    app.build(standIn, method, args, keepState);
  });
};

/**
 * The hit features with the points nearest the pointer first: a finger's hit box holds several close nodes, and the one under the finger is meant. Lines keep the map's order after the points.
 * @param {App} app - the app
 * @param {{x: number, y: number}} at - the pointer
 * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapGeoJSONFeature[]} hits - the hit features
 * @returns {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapGeoJSONFeature[]} the same features, nearest point first
 */
const nearestFirst = (app, at, hits) => {
  const distance = (/** @type {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapGeoJSONFeature} */ feature) => {
    const { geometry } = feature;
    const isPoint = geometry.type === "Point";
    if (isPoint) {
      const screen = viewOf(app).map.project(/** @type {[number, number]} */ (geometry.coordinates));
      return Math.hypot(screen.x - at.x, screen.y - at.y);
    } else if (!isPoint) {
      return Infinity;
    } else {
      throw new Error("unreachable: a feature is a point or not");
    }
  };
  return hits.toSorted((first, second) => distance(first) - distance(second));
};

/**
 * The id of the topmost feature of a layer under the mouse or the finger, or null.
 * @param {App} app - the app
 * @param {MapMouseEvent | MapTouchEvent} event - the event
 * @param {string} layer - the layer
 * @returns {string | null} the feature id
 */
const featureAt = (app, event, layer) => {
  const [hit] = nearestFirst(app, event.point, viewOf(app).hit(event.point, [layer]));
  if (hit === undefined) {
    return null;
  } else if (hit !== undefined) {
    const { id } = hit.properties;
    if (typeof id !== "string") {
      throw new TypeError(`a ${layer} feature carries no string id`);
    } else if (typeof id === "string") {
      return id;
    } else {
      throw new Error("unreachable: a feature id is a string or not");
    }
  } else {
    throw new Error("unreachable: a feature is under the mouse or none");
  }
};

/**
 * The node under the mouse or the finger, or null.
 * @param {App} app - the app
 * @param {MapMouseEvent | MapTouchEvent} event - the event
 * @returns {string | null} the node id
 */
export const nodeAt = (app, event) => featureAt(app, event, "nodes");

/**
 * Where a click of a building tool places its point: on a node the map shows under the pointer exactly that node, so a slope's point or a lift's station clicked on a node is that node however far the map is zoomed out; elsewhere where it is clicked.
 * @param {App} app - the app
 * @param {MapMouseEvent} event - the click
 * @returns {LonLat} [lon, lat]
 */
export const placedAt = (app, event) => {
  const id = nodeAt(app, event);
  if (id === null) {
    return lngLatOf(event);
  } else if (typeof id === "string") {
    const node = defined(
      present(app.state, "the state").nodes.find((n) => n.id === id),
      `the clicked node ${id}`,
    );
    return [node.lon, node.lat];
  } else {
    throw new Error("unreachable: a node is under the pointer or none");
  }
};

/**
 * A click of the slope sketch or a lasso: one action that adds its point.
 * @param {App} app - the app
 * @param {MapMouseEvent} event - the click
 */
export const sketchClick = (app, event) => {
  void app.act(() => {
    addPoint(app, app.sketch, { event, at: placedAt(app, event) });
  });
};

/**
 * The slope under the mouse, or null.
 * @param {App} app - the app
 * @param {MapMouseEvent} event - the mouse event
 * @returns {string | null} the slope id
 */
export const slopeAt = (app, event) => featureAt(app, event, "slopes");
