// 🎿 💺 🚡 🚠: two clicks in any order send one place_lift request with the active type; between them a straight line follows the mouse from the first station, and from the second click the lift stands as that line until the planner has built it.
import { buildFromClick, followPointer, lngLatOf } from "./common.mjs";
import { present } from "../strict.mjs";

/**
 * @type {import("../main.mjs").ModeHandlers}
 */
export const liftMode = {
  picks: false,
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
      const second = lngLatOf(event);
      const type = present(app.liftType, "the lift type");
      buildFromClick(app, { kind: "lift", type, line: [first, second] }, "place_lift", { a: first, b: second, type });
    } else {
      throw new Error("unreachable: the lift has its first station or not");
    }
  },
  mousemove: followPointer,
};
