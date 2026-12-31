// 🏂 Ski as a guest: a click on a node starts the skier there, on the planner's signs of the current design.
import { nodeAt } from "./common.mjs";
import { present, unreachable } from "../strict.mjs";

/**
 * Start the skier at a node behind the scene's loading screen: the scene's landscape downloads first, once per entry, and the planner shapes its water into lakes in the signs it computes once per design version.
 * @param {import("../main.mjs").App} app - the app
 * @param {string} node - the clicked node
 */
const startAt = (app, node) => {
  // The chosen start folds the menu before the scene replaces the map, so it never covers the skiing; the mode's map of nodes leaves it open.
  app.foldMenu(true);
  void app.act(async () => {
    const state = present(app.state, "the state");
    const skier = present(app.skier, "the skier");
    skier.load(state.version);
    const water = await skier.water();
    const isCurrent = skier.isCurrent(state.version);
    if (isCurrent) {
      skier.restart(node);
    } else if (!isCurrent) {
      const signs = present(await app.request("ski_signs", { water }, null), "the ski signs");
      skier.start(state, signs, node);
    } else {
      throw new Error("unreachable: the signs are current or not");
    }
  });
};

/**
 * @type {import("../main.mjs").ModeHandlers}
 */
export const skiMode = {
  /**
   * A click or a tap on a node starts the skier there.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  click: (app, event) => {
    const node = nodeAt(app, event);
    if (node === null) {
      // A click beside every node starts nothing.
    } else if (typeof node === "string") {
      startAt(app, node);
    } else {
      throw unreachable(node);
    }
  },
};
