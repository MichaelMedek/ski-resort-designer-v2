// 🎿 💺 🚡 🚠: two clicks in any order send one place_lift request with the active type; between them a straight line follows the mouse from the first station.
import { followPointer, lngLatOf } from "./common.mjs";

/**
 * @type {import("../main.mjs").ModeHandlers}
 */
export const liftMode = {
  /**
   * The first click marks one station, the second places the lift between both.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  click: (app, event) => {
    const [first] = app.sketch;
    if (first === undefined) {
      void app.act(() => {
        app.sketch = [lngLatOf(event)];
      });
    } else if (first !== undefined) {
      app.sketch = [];
      void app.act(async () => {
        await app.request("place_lift", { a: first, b: lngLatOf(event), type: app.liftType }, null);
      });
    } else {
      throw new Error("unreachable: the lift has its first station or not");
    }
  },
  mousemove: followPointer,
};
