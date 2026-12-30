// 🔗 Node editor: click or tap nodes to select them; drag a node with the mouse, or a selected node with a finger, to move it; a click on a slope beside every node inserts a node there. A drag released outside the map moves nothing and puts the node back. Every move and insert builds in the background behind the edits before it, so the next one starts at once.
import { keepState, lngLatOf, nodeAt, slopeAt, viewOf } from "./common.mjs";
import { unreachable } from "../strict.mjs";

/**
 * @typedef {import("../main.mjs").App} App
 * @typedef {import("../protocol.mjs").LonLat} LonLat
 * @typedef {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} MapMouseEvent
 * @typedef {import("../../vendor/maplibre-gl/maplibre-gl.mjs").MapTouchEvent} MapTouchEvent
 */

// A press that moves less than this is a click, as the map's own click tolerance.
const DRAG_PX = 3;

// The main mouse button; any other press on a node rotates or tilts the map as usual.
const LEFT_BUTTON = 0;

/**
 * The press on a node while the mouse or the finger is down, where it was last, and the window listeners that end it when it is released outside the map or the window loses focus.
 * @type {{drag: {node: string, start: {x: number, y: number}, at: LonLat, moved: boolean, listeners: AbortController} | null}}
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
 * Window listeners that end a press released outside the map, where the map sees no release, or interrupted by the window losing focus or the system cancelling the touch; such a drag moves nothing, so its node returns to where the state has it.
 * @param {import("../map.mjs").MapView} view - the map, whose own releases the release handlers take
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
        // The release handlers take a release on the map.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    },
    { signal: listeners.signal },
  );
  addEventListener("pointercancel", abandon, { signal: listeners.signal });
  addEventListener("blur", abandon, { signal: listeners.signal });
  return listeners;
};

/**
 * Hold a press on a node: the map does not pan under it, and a later move drags the node.
 * @param {App} app - the app
 * @param {MapMouseEvent | MapTouchEvent} event - the press
 * @param {string} node - the pressed node
 */
const holdNode = (app, event, node) => {
  event.preventDefault();
  endDrag();
  press.drag = { node, start: event.point, at: lngLatOf(event), moved: false, listeners: listenOutside(viewOf(app)) };
};

/**
 * The dragged node follows the mouse or the finger; a node a build in the planner's queue took away meanwhile ends the drag, which moves nothing.
 * @param {App} app - the app
 * @param {{node: string, at: LonLat}} drag - the dragged node and where it is
 */
const followDrag = (app, { node, at }) => {
  const isShown = viewOf(app).previewNode(node, at);
  if (!isShown) {
    endDrag();
  } else if (isShown) {
    // The node follows.
  } else {
    throw unreachable(isShown);
  }
};

/**
 * A dragged node follows the mouse or the finger once it moved far enough.
 * @param {App} app - the app
 * @param {MapMouseEvent | MapTouchEvent} event - the move
 */
const follow = (app, event) => {
  const { drag } = press;
  if (drag === null) {
    // No node is pressed.
  } else if (typeof drag === "object") {
    // Once the press moved far enough it stays a drag, even back near where it started.
    drag.moved ||= Math.hypot(event.point.x - drag.start.x, event.point.y - drag.start.y) >= DRAG_PX;
    drag.at = lngLatOf(event);
    if (drag.moved) {
      followDrag(app, drag);
    } else if (!drag.moved) {
      // A press that has not moved far enough is still a click, which the click handler takes.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
  } else {
    throw unreachable(drag);
  }
};

/**
 * Move a node to a point in the background: from the release the node stands where it was dropped, its slopes run straight on to it and its lifts stand as straight lines between their stations, until the planner has moved it; a refused move changes nothing and names its reason in the panel once its turn comes.
 * @param {App} app - the app
 * @param {string} node - the node
 * @param {LonLat} to - where it goes
 */
const moveNode = (app, node, to) => {
  void app.act(() => {
    app.build({ kind: "move", node, to }, "move_node", { node_id: node, to }, (result) => {
      if (result === null) {
        app.detached = [];
      } else if (typeof result === "object") {
        app.detached = result.detached.map((id) => app.nameOf(id));
      } else {
        throw new Error("unreachable: a move is refused or applied");
      }
    });
  });
};

/**
 * A release after a drag moves the dragged node to where it was let go; a release without a drag is a click.
 * @param {App} app - the app
 */
const release = (app) => {
  const { drag } = press;
  if (drag === null) {
    // No node is pressed.
  } else if (typeof drag === "object") {
    const { node, moved, at } = drag;
    endDrag();
    if (moved) {
      viewOf(app).endPreview();
      moveNode(app, node, at);
    } else if (!moved) {
      // The click handler selects or deselects the node.
    } else {
      throw unreachable(moved);
    }
  } else {
    throw unreachable(drag);
  }
};

/**
 * A click or tap on a node selects or deselects it.
 * @param {App} app - the app
 * @param {string} node - the clicked node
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
 * A click or tap beside every node inserts a node on the slope it lands on, in the background: the slope stands as it is until the planner has inserted the node.
 * @param {App} app - the app
 * @param {MapMouseEvent} event - the click
 */
const clickBesideNodes = (app, event) => {
  const slope = slopeAt(app, event);
  if (slope === null) {
    // A click beside every slope inserts nothing.
  } else if (typeof slope === "string") {
    void app.act(() => {
      app.build({ kind: "edit" }, "insert_node", { object_id: slope, at: lngLatOf(event) }, keepState);
    });
  } else {
    throw unreachable(slope);
  }
};

/**
 * @type {import("../main.mjs").ModeHandlers}
 */
export const nodesMode = {
  /**
   * A left-button press on any node may become a drag.
   * @param {App} app - the app
   * @param {MapMouseEvent} event - the press
   */
  mousedown: (app, event) => {
    const isLeft = event.originalEvent.button === LEFT_BUTTON;
    const node = nodeAt(app, event);
    if (isLeft && node !== null) {
      holdNode(app, event, node);
    } else if (!isLeft || node === null) {
      // Another button, or a press beside every node, rotates, tilts or pans the map as usual.
    } else {
      throw new Error("unreachable: the press holds a node or not");
    }
  },
  /**
   * The dragged node follows the mouse.
   * @param {App} app - the app
   * @param {MapMouseEvent} event - the move
   */
  mousemove: (app, event) => {
    follow(app, event);
  },
  /**
   * Letting the mouse go ends the press.
   * @param {App} app - the app
   */
  mouseup: (app) => {
    release(app);
  },
  /**
   * One finger on a selected node may drag it; on any other node or beside them the finger pans the map, so panning on a phone never moves a node by accident.
   * @param {App} app - the app
   * @param {MapTouchEvent} event - the touch
   */
  touchstart: (app, event) => {
    const node = nodeAt(app, event);
    const isOneFinger = event.points.length === 1;
    if (isOneFinger && node !== null && app.selectedNodes.has(node)) {
      holdNode(app, event, node);
    } else if (!isOneFinger || node === null || !app.selectedNodes.has(node)) {
      // A second finger ends a drag in progress and puts the node back; the map zooms, rotates or pans as usual.
      endDrag();
      viewOf(app).endPreview();
    } else {
      throw new Error("unreachable: the touch holds a selected node or not");
    }
  },
  /**
   * The dragged node follows the finger.
   * @param {App} app - the app
   * @param {MapTouchEvent} event - the move
   */
  touchmove: (app, event) => {
    follow(app, event);
  },
  /**
   * Lifting the finger ends the press.
   * @param {App} app - the app
   */
  touchend: (app) => {
    release(app);
  },
  /**
   * A click or tap on a node selects or deselects it; beside every node it moves the one selected node, or inserts a node on a slope.
   * @param {App} app - the app
   * @param {MapMouseEvent} event - the click
   */
  click: (app, event) => {
    const node = nodeAt(app, event);
    if (node !== null) {
      toggleSelection(app, node);
    } else if (node === null) {
      clickBesideNodes(app, event);
    } else {
      throw unreachable(node);
    }
  },
};
