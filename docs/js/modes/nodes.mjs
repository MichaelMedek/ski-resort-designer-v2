// 🔗 Node editor: drag a node with the left button to move it, click nodes to select them, click a slope to insert a node on it; a drag released outside the map moves nothing and puts the node back.
import { lngLatOf, nodeAt, slopeAt, viewOf } from "./common.mjs";
import { unreachable } from "../strict.mjs";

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
    // No press is held, so there is nothing to end.
  } else if (typeof press.drag === "object") {
    press.drag.listeners.abort();
    press.drag = null;
  } else {
    throw unreachable(press.drag);
  }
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
      } else if (event.target instanceof Node && container.contains(event.target)) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    },
    { signal: listeners.signal },
  );
  addEventListener("blur", abandon, { signal: listeners.signal });
  return listeners;
};

/**
 * The node a left-button press lands on, or null for another button or a press beside every node.
 * @param {import("../main.mjs").App} app - the app
 * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
 * @returns {string | null} the pressed node
 */
const pressedNode = (app, event) => {
  const isLeft = event.originalEvent.button === LEFT_BUTTON;
  if (!isLeft) {
    return null;
  } else if (isLeft) {
    return nodeAt(app, event);
  } else {
    throw new Error("unreachable: a press is of the left button or not");
  }
};

/**
 * A release without a drag selects or deselects the pressed node.
 * @param {import("../main.mjs").App} app - the app
 * @param {string} node - the pressed node
 */
const toggleSelection = (app, node) => {
  void app.act(() => {
    const isSelected = app.selectedNodes.has(node);
    const isUnselected = !isSelected;
    if (isSelected) {
      app.selectedNodes.delete(node);
    } else if (isUnselected) {
      app.selectedNodes.add(node);
    } else {
      throw new Error("unreachable: a node is selected or not");
    }
  });
};

/**
 * A release after a drag moves the dragged node there.
 * @param {import("../main.mjs").App} app - the app
 * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
 * @param {string} node - the dragged node
 */
const moveNode = (app, event, node) => {
  void app.act(async () => {
    const result = await app.request("move_node", { node_id: node, to: lngLatOf(event) }, null);
    if (result === null) {
      app.detached = [];
    } else if (typeof result === "object") {
      app.detached = result.detached.map((id) => app.nameOf(id));
    } else {
      throw new Error("unreachable: a move is refused or applied");
    }
  });
};

/**
 * The slope a click lands on, or null for a click on a node, which mousedown and mouseup handle, or beside every slope.
 * @param {import("../main.mjs").App} app - the app
 * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
 * @returns {string | null} the clicked slope
 */
const clickedSlope = (app, event) => {
  const isOnNode = nodeAt(app, event) !== null;
  if (isOnNode) {
    return null;
  } else if (!isOnNode) {
    return slopeAt(app, event);
  } else {
    throw new Error("unreachable: a click is on a node or not");
  }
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
    const node = pressedNode(app, event);
    if (node === null) {
      // Another button, or a press beside every node, rotates or tilts the map as usual.
    } else if (typeof node === "string") {
      event.preventDefault();
      endDrag();
      press.drag = { node, start: event.point, moved: false, listeners: listenOutside(viewOf(app)) };
    } else {
      throw unreachable(node);
    }
  },
  /**
   * A dragged node follows the mouse once it moved far enough.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  mousemove: (app, event) => {
    const { drag } = press;
    if (drag === null) {
      // No node is pressed.
    } else if (typeof drag === "object") {
      if (Math.hypot(event.point.x - drag.start.x, event.point.y - drag.start.y) >= DRAG_PX) {
        drag.moved = true;
      } else if (Math.hypot(event.point.x - drag.start.x, event.point.y - drag.start.y) < DRAG_PX) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
      if (drag.moved) {
        viewOf(app).previewNode(drag.node, lngLatOf(event));
      } else if (!drag.moved) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    } else {
      throw unreachable(drag);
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
      // No node is pressed.
    } else if (typeof drag === "object") {
      const { node, moved } = drag;
      endDrag();
      if (!moved) {
        toggleSelection(app, node);
      } else if (moved) {
        moveNode(app, event, node);
      } else {
        throw unreachable(moved);
      }
    } else {
      throw unreachable(drag);
    }
  },
  /**
   * A click on a slope inserts a node there.
   * @param {import("../main.mjs").App} app - the app
   * @param {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} event - the mouse event
   */
  click: (app, event) => {
    const slope = clickedSlope(app, event);
    if (slope === null) {
      // A click on a node or beside every slope inserts nothing.
    } else if (typeof slope === "string") {
      void app.act(async () => {
        await app.request("insert_node", { object_id: slope, at: lngLatOf(event) }, null);
      });
    } else {
      throw unreachable(slope);
    }
  },
};
