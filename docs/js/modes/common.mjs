// Shared input helpers of the build modes.
import { present } from "../strict.mjs";

/**
 * @typedef {import("../main.mjs").App} App
 * @typedef {import("../protocol.mjs").LonLat} LonLat
 * @typedef {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} MapMouseEvent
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
 * The geographic position of a mouse event.
 * @param {MapMouseEvent} event - the mouse event
 * @returns {LonLat} [lon, lat]
 */
export const lngLatOf = (event) => [event.lngLat.lng, event.lngLat.lat];

/**
 * Append a clicked point unless it repeats the previous one on screen.
 * @param {App} app - the app
 * @param {LonLat[]} points - the sketch or lasso
 * @param {MapMouseEvent} event - the click
 */
export const addPoint = (app, points, event) => {
  const last = points.at(-1);
  if (last !== undefined) {
    const screen = viewOf(app).map.project(last);
    if (Math.hypot(screen.x - event.point.x, screen.y - event.point.y) < SAME_POINT_PX) {
      return;
    }
  }
  points.push(lngLatOf(event));
};

/**
 * The id of the topmost feature of a layer under the mouse, or null.
 * @param {App} app - the app
 * @param {MapMouseEvent} event - the mouse event
 * @param {string} layer - the layer
 * @returns {string | null} the feature id
 * @throws {TypeError} when a drawn feature carries no string id
 */
const featureAt = (app, event, layer) => {
  const [hit] = viewOf(app).hit(event.point, [layer]);
  if (hit === undefined) {
    return null;
  }
  const { id } = hit.properties;
  if (typeof id !== "string") {
    throw new TypeError(`a ${layer} feature carries no string id`);
  }
  return id;
};

/**
 * The node under the mouse, or null.
 * @param {App} app - the app
 * @param {MapMouseEvent} event - the mouse event
 * @returns {string | null} the node id
 */
export const nodeAt = (app, event) => featureAt(app, event, "nodes");

/**
 * The slope under the mouse, or null.
 * @param {App} app - the app
 * @param {MapMouseEvent} event - the mouse event
 * @returns {string | null} the slope id
 */
export const slopeAt = (app, event) => featureAt(app, event, "slopes");
