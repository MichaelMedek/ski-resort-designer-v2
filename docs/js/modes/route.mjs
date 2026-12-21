// 🧭 Route planner: a start node and an end node send one route_plan request.
import { nodeAt } from "./common.mjs";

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
      return;
    }
    const [start] = app.routeEnds;
    if (start === undefined || app.routeEnds.length !== 1) {
      void app.act(() => {
        app.routeEnds = [node];
        app.routes = null;
      });
      return;
    }
    app.routeEnds = [start, node];
    void app.act(async () => {
      const result = await app.request("route_plan", { start, end: node }, null);
      if (result === null) {
        app.routeEnds = [];
      } else {
        app.routes = result.routes;
        app.routeCriterion = 0;
      }
    });
  },
  /**
   * Each click of a double-click is a click of its own.
   */
  dblclick: () => {
    // Each click of a double-click is a click of its own.
  },
};
