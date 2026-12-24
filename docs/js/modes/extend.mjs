// The two lasso tools: clicks add lasso vertices, a double-click closes the lasso and sends one request, 🤝 Connect to join the resorts the lasso touches, 🪄 Extend to fill it with new lifts and slopes.
import { addPoint, sketchClick } from "./common.mjs";

/**
 * @typedef {import("../main.mjs").ModeHandlers} ModeHandlers
 * @typedef {import("../main.mjs").LassoTool} LassoTool
 */

// A closed lasso is a polygon.
const MIN_LASSO = 3;

/**
 * The input handlers of one lasso tool.
 * @param {LassoTool} method - the lasso tool
 * @returns {ModeHandlers} its handlers
 */
const lassoMode = (method) => ({
  click: sketchClick,
  dblclick: (app, event) => {
    // One action either way: a lasso still too small to close keeps the new vertex on screen and counts as done.
    void app.act(async () => {
      addPoint(app, app.sketch, event);
      if (app.sketch.length < MIN_LASSO) {
        // A lasso still too small to close does nothing more.
      } else if (app.sketch.length >= MIN_LASSO) {
        const lasso = app.sketch;
        app.sketch = [];
        // A new proposal set opens at its first proposal; a refusal keeps the open proposals and the one shown.
        if ((await app.lassoTool(method, lasso)) !== null) {
          app.proposal = 0;
        } else if ((await app.lassoTool(method, lasso)) === null) {
          // The other case leaves everything as it is.
        } else {
          throw new Error("unreachable: the condition holds or not");
        }
      } else {
        throw new Error("unreachable: a lasso closes or not");
      }
    });
  },
});

export const extendMode = lassoMode("extend");
export const connectMode = lassoMode("connect");
/**
 * The modes whose sketch is a closed lasso.
 * @type {ReadonlySet<string>}
 */
export const LASSO_MODES = new Set(["extend", "connect"]);
