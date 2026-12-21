// 🔗 Node editor: drag a node with the left button to move it, click nodes to select them, click a slope to insert a node on it; a drag released outside the map moves nothing and puts the node back.
import { lngLatOf, nodeAt, slopeAt, viewOf } from "./common.mjs";

// A press that moves less than this is a click.
const DRAG_PX = 3;

// The main mouse button; any other press on a node rotates or tilts the map as usual.
const LEFT_BUTTON = 0;

/**
 * The press on a node while the mouse is down, with the window listeners that end it when the mouse is released outside the map or the window loses focus.
 * @type {{drag: {node: string, start: {x: number, y: number}, moved: boolean, listeners: AbortController} | null}}
 */
const press = { drag: null };

/**
 * End the press on a node and remove its window listeners.
 */
const endDrag = () => {
  if (press.drag === null) {
    return;
  }
  press.drag.listeners.abort();
  press.drag = null;
};

/**
 * Window listeners that end a press released outside the map, where the map sees no mouseup, or interrupted by the window losing focus; such a drag moves nothing, so its node returns to where the state has it.
 * @param {import("../map.mjs").MapView} view - the map, whose own releases the mouseup handler takes
 * @returns {AbortController} removes the listeners
 */
const listenOutside = (view) => {
  const container = view.map.getContainer();
  const listeners = new AbortController();
  const abandon = () => {
    endDrag();
    view.endPreview();
  };
  addEventListener(
    "pointerup",
    (event) => {
      if (!(event.target instanceof Node && container.contains(event.target))) {
        abandon();
      }
    },
    { signal: listeners.signal },
  );
  addEventListener("blur", abandon, { signal: listeners.signal });
  return listeners;
};

/**
 * @type {import("../main.mjs").ModeHandlers}
 */
export const nodesMode = {
  /**
   * A press on a node starts a drag or a selection click.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  mousedown: (app, event) => {
    if (event.originalEvent.button !== LEFT_BUTTON) {
      return;
    }
    const node = nodeAt(app, event);
    if (node === null) {
      return;
    }
    event.preventDefault();
    endDrag();
    press.drag = { node, start: event.point, moved: false, listeners: listenOutside(viewOf(app)) };
  },
  /**
   * A dragged node follows the mouse once it moved far enough.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  mousemove: (app, event) => {
    const { drag } = press;
    if (drag === null) {
      return;
    }
    if (Math.hypot(event.point.x - drag.start.x, event.point.y - drag.start.y) >= DRAG_PX) {
      drag.moved = true;
    }
    if (drag.moved) {
      viewOf(app).previewNode(drag.node, lngLatOf(event));
    }
  },
  /**
   * A release selects or deselects the pressed node, or moves the dragged one.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  mouseup: (app, event) => {
    const { drag } = press;
    if (drag === null) {
      return;
    }
    const { node, moved } = drag;
    endDrag();
    if (!moved) {
      void app.act(() => {
        if (app.selectedNodes.has(node)) {
          app.selectedNodes.delete(node);
        } else {
          app.selectedNodes.add(node);
        }
      });
      return;
    }
    void app.act(async () => {
      const result = await app.request("move_node", { node_id: node, to: lngLatOf(event) }, null);
      app.detached = result === null ? [] : result.detached.map((id) => app.nameOf(id));
    });
  },
  /**
   * A click on a slope inserts a node there.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  click: (app, event) => {
    // Presses on nodes are handled by mousedown and mouseup.
    if (nodeAt(app, event) !== null) {
      return;
    }
    const slope = slopeAt(app, event);
    if (slope === null) {
      return;
    }
    void app.act(async () => {
      await app.request("insert_node", { object_id: slope, at: lngLatOf(event) }, null);
    });
  },
  /**
   * Each click of a double-click is a click of its own.
   */
  dblclick: () => {
    // Each click of a double-click is a click of its own.
  },
};
