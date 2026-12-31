// ⛷️ Slope: clicks add sketch points, a straight line follows the mouse from the last one, and a double-click finishes and sends one route_slope request, the slope standing as its sketched polyline until the planner has built it.
import { addPoint, buildFromClick, followPointer, placedAt, sketchClick } from "./common.mjs";

/**
 * @type {import("../main.mjs").ModeHandlers}
 */
export const slopeMode = {
  click: sketchClick,
  mousemove: followPointer,
  /**
   * A double-click adds the last point and builds the slope.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  dblclick: (app, event) => {
    addPoint(app, app.sketch, { event, at: placedAt(app, event) });
    const { sketch } = app;
    app.sketch = [];
    buildFromClick(app, { kind: "slope", line: sketch }, "route_slope", { sketch });
  },
};
