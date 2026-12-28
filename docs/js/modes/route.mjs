// 🧭 Route planner: a start node and an end node send one route_plan request; between them a straight line follows the mouse from the start.
import { followFrom, nodeAt } from "./common.mjs";
import { present, unreachable } from "../strict.mjs";
import { nodeById } from "../state.mjs";

/**
 * Pick a node as the start, or as the end once a start is picked, which plans the routes.
 * @param {import("../main.mjs").App} app - the app
 * @param {string} node - the clicked node
 */
const pickEnd = (app, node) => {
  const [start] = app.routeEnds;
  if (start === undefined || app.routeEnds.length !== 1) {
    void app.act(() => {
      app.routeEnds = [node];
      app.routes = null;
    });
  } else if (app.routeEnds.length === 1) {
    app.routeEnds = [start, node];
    void app.act(async () => {
      const result = await app.request("route_plan", { start, end: node }, null);
      if (result === null) {
        app.routeEnds = [];
      } else if (typeof result === "object") {
        app.routes = result.routes;
        app.routeCriterion = 0;
      } else {
        throw new Error("unreachable: a route plan is refused or answered");
      }
    });
  } else {
    throw new Error("unreachable: a route has its start or not");
  }
};

/**
 * Where the line to the mouse starts: at the start node while the end is still to be clicked, nowhere before the start and once the end is chosen.
 * @param {import("../main.mjs").App} app - the app
 * @returns {import("../protocol.mjs").LonLat[]} the start node's position, or none
 */
const waitingStart = (app) => {
  const [start] = app.routeEnds;
  const isWaiting = start !== undefined && app.routeEnds.length === 1;
  if (isWaiting) {
    const node = nodeById(present(app.state, "the state")).get(start);
    if (node === undefined) {
      throw new Error(`the route start ${start} is no node of the design`);
    } else if (node !== undefined) {
      return [[node.lon, node.lat]];
    } else {
      throw new Error("unreachable: the start is a node or not");
    }
  } else if (!isWaiting) {
    return [];
  } else {
    throw new Error("unreachable: the route waits for its end or not");
  }
};

/**
 * @type {import("../main.mjs").ModeHandlers}
 */
export const routeMode = {
  /**
   * A click on a node picks the start, the next the end, which plans the routes.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  click: (app, event) => {
    const node = nodeAt(app, event);
    if (node === null) {
      // A click beside every node picks nothing.
    } else if (typeof node === "string") {
      pickEnd(app, node);
    } else {
      throw unreachable(node);
    }
  },
  mousemove: followFrom(waitingStart),
};
