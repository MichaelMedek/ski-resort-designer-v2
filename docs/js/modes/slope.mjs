// ⛷️ Slope: clicks add sketch points, a double-click finishes and sends one route_slope request.
import { addPoint } from "./common.mjs";

/**
 * @type {import("../main.mjs").ModeHandlers}
 */
export const slopeMode = {
  /**
   * A click adds a sketch point.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  click: (app, event) => {
    void app.act(() => {
      addPoint(app, app.sketch, event);
    });
  },
  /**
   * A double-click adds the last point and builds the slope.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  dblclick: (app, event) => {
    addPoint(app, app.sketch, event);
    const { sketch } = app;
    app.sketch = [];
    void app.act(async () => {
      await app.request("route_slope", { sketch }, null);
    });
  },
};
