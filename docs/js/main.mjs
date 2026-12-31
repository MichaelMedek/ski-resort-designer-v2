// Boot, wiring and every user action. Each action is exactly one planner request (a load or an edge click loads its terrain first); the main thread keeps only a read-only copy of the last state for rendering.
import "./trusted.mjs";
import {
  BOOT_STAGES,
  GROW_STAGES,
  LASSO_STAGES,
  LOAD_STAGES,
  SKI_STAGES,
  createProgress,
  stageBytes,
} from "./loading.mjs";
import { ContractError, areaUrl, downloadJson, fetchVersion, parseArea, parseIndex, pinRevisions } from "./hf.mjs";
import { LASSO_MODES, connectMode, extendMode } from "./modes/extend.mjs";
import { newDraft, panelContent, shownRoute } from "./ui/panel.mjs";
import { WorkerError, createClient, createRpc } from "./rpc.mjs";
import {
  areasToFetch,
  bboxOf,
  contains,
  cornersOf,
  deletedObjects,
  READS_BUILT,
  ROUTE_CAPS,
  findObject,
  isBuilt,
  isEmptyDesign,
  isUndoable,
  lineBoxes,
  liftTypeName,
  offeredProposals,
  pad,
  queuedType,
  refusalSentence,
  union,
} from "./state.mjs";
import { crash, failureText, installCrashHandlers, isCrashed, requireElement } from "./crash.mjs";
import { COVERAGE, GROWTH_MARGIN_DEG, RESORT_MARGIN_DEG } from "./eurodem.mjs";
import { READ_ONLY_METHODS } from "./protocol.mjs";
import { ROUTE_CRITERIA, isLiftType } from "./planner.mjs";
import { createMap } from "./map.mjs";
import { createOverlay, createSceneLandscape } from "./layers.mjs";
import { createSidebar, showStarting } from "./ui/sidebar.mjs";
import { defined, itemAt, present, unreachable } from "./strict.mjs";
import { liftMode } from "./modes/lift.mjs";
import { nodesMode } from "./modes/nodes.mjs";
import { routeMode } from "./modes/route.mjs";
import { createSkier } from "./skier.mjs";
import { createStore } from "./store.mjs";
import { skiMode } from "./modes/ski.mjs";
import { keepState, slopeAt } from "./modes/common.mjs";
import { slopeMode } from "./modes/slope.mjs";

/**
 * @typedef {import("./protocol.mjs").State} State
 * @typedef {import("./protocol.mjs").Box} Box
 * @typedef {import("./protocol.mjs").LonLat} LonLat
 * @typedef {import("./protocol.mjs").Method} Method
 * @typedef {import("./protocol.mjs").Replies} Replies
 * @typedef {import("./protocol.mjs").Routes} Routes
 * @typedef {import("./protocol.mjs").Route} Route
 * @typedef {import("./planner.mjs").LiftType} LiftType
 * @typedef {import("./state.mjs").IndexRow} IndexRow
 * @typedef {import("./state.mjs").Area} Area
 * @typedef {import("./rpc.mjs").Arguments} Arguments
 * @typedef {import("./rpc.mjs").PlannerWindow} PlannerWindow
 * @typedef {import("./hf.mjs").DataVersion} DataVersion
 * @typedef {import("./hf.mjs").Pinned} Pinned
 * @typedef {import("./eurodem.mjs").WindowMeta} WindowMeta
 * @typedef {import("./eurodem.mjs").Side} Side
 * @typedef {import("./eurodem.mjs").TerrainEdge} TerrainEdge
 * @typedef {import("./map.mjs").MapView} MapView
 * @typedef {import("./layers.mjs").Overlay} Overlay
 * @typedef {import("../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} MapMouseEvent
 * @typedef {import("../vendor/maplibre-gl/maplibre-gl.mjs").MapTouchEvent} MapTouchEvent
 * @typedef {import("../vendor/maplibre-gl/maplibre-gl.mjs").Map} MaplibreMap
 */
/**
 * A build mode or lasso tool of the sidebar.
 * @typedef {import("./state.mjs").Mode} Mode
 */
/**
 * A lasso tool, whose proposals the panel shows.
 * @typedef {"connect" | "extend"} LassoTool
 */
/**
 * The arguments of the one edit of an object's properties; null leaves a property as it is.
 * @typedef {object} EditArgs
 * @property {string} object_id - the slope or lift
 * @property {string | null} name - its new name, null when the user left the name field untouched
 * @property {string | null} difficulty - a slope's new difficulty
 * @property {number | null} capacity - a lift's new capacity
 * @property {number | null} persons - a chairlift's new seats per chair or a surface lift's new persons per hanger, null when the user left its choice untouched
 * @property {boolean | null} rides_down - whether a lift rides down, null when the user left its switch untouched
 */
/**
 * The open edit of a slope or lift: only what the user typed or chose, kept across every render until Apply or until the edit closes; an untouched field holds null and shows the object as it is now, so the edit never shows a value the object no longer has.
 * @typedef {object} EditDraft
 * @property {string} id - the edited object
 * @property {string | null} name - the typed name, null while untouched, so the name the background naming gives meanwhile stays
 * @property {string | null} value - the chosen difficulty or the typed capacity, null while untouched; once changed it sets the value even to the derived one shown
 * @property {number | null} persons - the chosen seats per chair or persons per hanger, null while untouched; once changed it sets them even to those shown
 * @property {boolean | null} ridesDown - whether the lift's rides-down switch is on, null while untouched; once changed it sets the riding down even to the one shown; a slope shows none
 */
/**
 * Every user action of the sidebar and the panel.
 * @typedef {object} Actions
 * @property {(name: string) => void} toggleMode - enter or leave the mode of a sidebar button
 * @property {(name: string) => void} liftButton - place lifts of a type, or change the selected lift's type
 * @property {(row: IndexRow) => void} loadResort - load the chosen resort
 * @property {(file: File) => void} loadProject - load a design file
 * @property {() => void} undo - undo the last change
 * @property {() => void} save - download the design file
 * @property {() => void} clear - empty the app to its start after confirmation
 * @property {() => void} close - close the object panel
 * @property {(id: string) => void} select - select a slope or lift, as a click on it on the map does
 * @property {(lines: readonly (readonly import("./protocol.mjs").LonLatZ[])[]) => void} centre - fly the map to the lines of a slope, a lift or the shown proposal so they fill the free part of the screen
 * @property {() => void} leaveMode - leave the active tool, which discards its open proposals
 * @property {() => void} startEdit - open the edit of the selected object
 * @property {(args: EditArgs) => void} edit - apply an edit
 * @property {(id: string) => void} deleteObject - delete a slope or lift
 * @property {() => void} mergeNodes - merge the selected nodes
 * @property {() => void} deleteNodes - delete the selected nodes
 * @property {() => void} cut - cut the connection between the two selected nodes
 * @property {(cap: string) => void} routeCap - show the routes up to a difficulty
 * @property {(step: number) => void} routeBrowse - show the next or previous route criterion
 * @property {() => void} foldCard - fold the open tool's card to its head or open it again
 * @property {(step: number) => void} proposalBrowse - show the next or previous proposal
 * @property {(id: string) => void} accept - accept the shown proposal, with every proposal it builds on
 * @property {(id: string) => void} discard - discard the shown proposal, with every proposal built on it
 */
/**
 * The input handlers of one mode; a handler it lacks ignores that input.
 * @typedef {object} ModeHandlers
 * @property {(app: App, event: MapMouseEvent) => void} [click] - a click
 * @property {(app: App, event: MapMouseEvent) => void} [dblclick] - a double-click
 * @property {(app: App, event: MapMouseEvent) => void} [mousedown] - a press
 * @property {(app: App, event: MapMouseEvent) => void} [mousemove] - a move
 * @property {(app: App, event: MapMouseEvent) => void} [mouseup] - a release
 * @property {(app: App, event: MapTouchEvent) => void} [touchstart] - a finger down
 * @property {(app: App, event: MapTouchEvent) => void} [touchmove] - a finger move
 * @property {(app: App, event: MapTouchEvent) => void} [touchend] - a finger up
 */
/**
 * A request that builds in the background, every edit of the design and of its proposals: placing a lift, sketching a slope, changing a lift's type, moving, inserting, merging and deleting nodes, cutting a connection, an edit of an object's properties, deleting an object, accepting or discarding a proposal, discarding every open one as a lasso tool is left, and an undo.
 * @typedef {"place_lift" | "route_slope" | "change_lift_type" | "move_node" | "insert_node" | "merge_nodes" | "delete_nodes" | "cut_connection" | "edit" | "delete_object" | "accept" | "discard_proposals" | "close_proposals" | "undo"} BuildMethod
 */
/**
 * The app: what the boot loaded, the last planner state, the interaction state and the actions.
 * @typedef {object} App
 * @property {DataVersion | null} version - the data version, set at boot
 * @property {IndexRow[] | null} index - the search index, set at boot
 * @property {State | null} state - the last planner state, set at boot
 * @property {boolean} busy - whether an action is in flight
 * @property {number} drawing - how many results the map is still drawing, while map input waits for them
 * @property {Mode | null} mode - the active mode
 * @property {LiftType | null} liftType - the type of lifts the lift mode places
 * @property {string | null} selectedId - the selected slope or lift
 * @property {Set<string>} selectedNodes - the selected nodes
 * @property {EditDraft | null} draft - the open edit of the selected object, null while none is open
 * @property {string | null} message - the refusal sentence of the last action
 * @property {string[]} detached - the names of the slopes the last node move detached
 * @property {LonLat[]} sketch - the clicked sketch or lasso points
 * @property {readonly import("./state.mjs").StandIn[]} building - the builds still in the planner's queue, in order, each drawn as its stand-in until its reply arrives; a new list on every change, so the map sees the change
 * @property {string[]} routeEnds - the start and end node of the route planner
 * @property {Routes | null} routes - the planned routes
 * @property {string} routeCap - the difficulty cap of the shown route
 * @property {number} routeCriterion - the index of the shown route criterion
 * @property {boolean} cardFolded - whether the open tool's card, the ski simulator's in its 3D view or the route planner's, is folded to its head; every entry into a tool opens it
 * @property {number} proposal - the index of the shown proposal
 * @property {MapView | null} view - the map, set at boot
 * @property {ReturnType<typeof createSkier> | null} skier - the ski simulator, set at boot
 * @property {Actions} actions - the actions
 * @property {(work: () => Promise<void> | undefined) => Promise<void>} act - run one user action
 * @property {<M extends BuildMethod>(standIn: import("./state.mjs").StandIn, method: M, args: Arguments, settle: (reply: Replies[M] | null) => void) => void} build - build in the background behind every request sent before, settling its reply, null for a refusal, once it arrives
 * @property {<M extends Method>(method: M, args: Arguments, buf: Float32Array | null) => Promise<Replies[M] | null>} request - one planner request
 * @property {(method: LassoTool, lasso: LonLat[]) => Promise<Replies[LassoTool] | null>} lassoTool - one lasso request with its progress bar
 * @property {(id: string) => string} nameOf - the name of a slope or lift
 * @property {(isFolded: boolean) => void} foldMenu - fold the menu to its title or open it again, as its triangle does
 */
/**
 * The loaded terrain as the terrain worker answers it: the disjoint rectangles, their values concatenated in the same order, and the bounds of the whole.
 * @typedef {object} LoadedMosaic
 * @property {WindowMeta[]} rects - the rectangles
 * @property {Float32Array} values - their values
 * @property {Box} bounds - the bounds of their bounding rectangle
 */
/**
 * A request of the terrain worker and its answer.
 * @typedef {object} TerrainOps
 * @property {{args: {dem: string, dataset: string}, result: Record<string, never>}} init - pin the DEM file and the dataset folder
 * @property {{args: {boxes: Box[], keep: boolean}, result: LoadedMosaic}} mosaic - load the mosaic that samples every box, and holds the loaded terrain too when keep is true
 * @property {{args: {rect: WindowMeta, side: Side}, result: LoadedMosaic}} edge - load the next natural range beyond an edge of the loaded terrain
 * @property {{args: {z: number, x: number, y: number, graded: boolean}, result: ImageBitmap}} tile - render a terrain tile, graded with the planner's earthwork in the ski scene
 * @property {{args: {ground: import("./protocol.mjs").SceneGround | null}, result: Record<string, never>}} grade - hold the ground the ski scene's tiles are graded with, the planner's lakes and earthwork, null to drop it
 * @property {{args: {z: number, x: number, y: number}, result: import("./map.mjs").Drape}} drape - the drape of a topo tile on the current window
 * @property {{args: Record<string, never>, result: Record<string, never>}} drop - forget the terrain, as the planner does for a design without terrain
 * @property {{args: {z: number, x: number, y: number}, result: import("./landscape.mjs").LandscapeImage}} landscape - the ski scene's tile of the forest floor of the landscape the worker holds
 * @property {{args: Record<string, never>, result: import("./protocol.mjs").WaterCell[]}} enter - the ski scene's entry: download the landscape under the loaded terrain, hold it for the scene's tiles and trees and answer the water of its cells, which the planner shapes into lakes
 * @property {{args: import("./landscape.mjs").Layout, result: import("./meshes.mjs").Mesh}} lay - lay the landscape out on the graded ground: nothing stands on the planner's earthwork, in a lift's lane or in a lake, the rocks and bushes keep clear of the snow cannons that stand, and the answer is the sheets of the lakes' water
 * @property {{args: Record<string, never>, result: Record<string, never>}} leave - the ski scene's exit: forget the landscape
 * @property {{args: {lon: number, lat: number}, result: import("./landscape.mjs").Scatter}} trees - the ski scene's trees, rocks and bushes near a point
 */

const MOUSE_EVENTS = /** @type {const} */ (["click", "dblclick", "mousedown", "mousemove", "mouseup"]);
const TOUCH_EVENTS = /** @type {const} */ (["touchstart", "touchmove", "touchend"]);
/**
 * One map input of a mode.
 * @typedef {{pointer: "mouse", type: (typeof MOUSE_EVENTS)[number], event: MapMouseEvent} | {pointer: "touch", type: (typeof TOUCH_EVENTS)[number], event: MapTouchEvent}} MapInput
 */
/**
 * The map input that arrived while the map drew the last action's result, in arrival order.
 * @type {MapInput[]}
 */
const heldInput = [];

/**
 * @type {Readonly<Record<Mode, ModeHandlers>>}
 */
const MODES = {
  slope: slopeMode,
  lift: liftMode,
  nodes: nodesMode,
  route: routeMode,
  ski: skiMode,
  connect: connectMode,
  extend: extendMode,
};

/**
 * Whether a sidebar button names a mode.
 * @param {string} name - the name
 * @returns {name is Mode} true for a mode
 */
const isMode = (name) => Object.hasOwn(MODES, name);

// The tools that show every node: the node editor, the route planner, the ski simulator and the slope and lift tools.
const NODE_MODES = new Set(["nodes", "route", "ski", "slope", "lift"]);

installCrashHandlers(clearApp);
// The current design the browser keeps; it is read once the crash screen is ready, so storage the browser denies stops the app with it.
const store = createStore(localStorage);

const loadCard = createProgress(requireElement(document, "#loading", HTMLElement));
const workCard = createProgress(requireElement(document, "#work", HTMLElement));
/**
 * The bar that shows the running operation's progress, the number of completed actions, of namings after an accept, of the ski scene's landscapes laid out and of its scenes loaded.
 * @type {{active: ReturnType<typeof createProgress> | null, done: number, named: number, landscapes: number, scenes: number}}
 */
const progress = { active: loadCard, done: 0, named: 0, landscapes: 0, scenes: 0 };

/**
 * @type {App}
 */
const app = {
  version: null,
  index: null,
  state: null,
  busy: false,
  drawing: 0,
  mode: null,
  liftType: null,
  selectedId: null,
  selectedNodes: new Set(),
  draft: null,
  message: null,
  detached: [],
  sketch: [],
  building: [],
  routeEnds: [],
  routes: null,
  routeCap: itemAt(ROUTE_CAPS, -1),
  routeCriterion: 0,
  cardFolded: false,
  proposal: 0,
  view: null,
  skier: null,
  actions: createActions(),
  act,
  build,
  request,
  lassoTool,
  nameOf,
  foldMenu,
};
/**
 * The ids of the loaded areas, derived from the planner's area_ids in setState, so the page never keeps the features the planner holds; the rectangles of the planner's terrain mosaic, none while it holds no terrain; the session's pinned dataset revisions; the URL of the last download.
 * @type {{ids: Set<string>, rects: WindowMeta[], pinned: Pinned | null, lastDownload: string | null}}
 */
const loaded = { ids: new Set(), rects: [], pinned: null, lastDownload: null };

/**
 * Stop the app with the crash screen for a failed action.
 * @param {unknown} error - what the action threw
 */
const crashFor = (error) => {
  if (error instanceof WorkerError) {
    crash(`The planner stopped (${error.error.type} error in ${error.error.where})`, error.error.message);
  } else if (error instanceof ContractError) {
    crash("A downloaded file breaks the data contract", error.message);
  } else if (!(error instanceof WorkerError) && !(error instanceof ContractError)) {
    crash("The app stopped", failureText(error, String(error)));
  } else {
    throw new Error("unreachable: an error is a worker error, a contract error or another");
  }
};

// --- workers ----------------------------------------------------------------------------------------------------

/**
 * Progress of a stage on the bar of the running operation.
 * @param {string} stage - the stage
 * @param {number} pct - its percentage
 */
const onProgress = (stage, pct) => {
  if (progress.active !== null) {
    progress.active.update(stage, pct);
  } else if (progress.active === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
};

/**
 * A stalled download shows the watchdog message on the bar of the running operation.
 */
const onSlow = () => {
  if (progress.active !== null) {
    progress.active.slow();
  } else if (progress.active === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
};

const sendTerrain = createClient({
  worker: new Worker(new URL("terrain_worker.mjs", import.meta.url), { type: "module" }),
  name: "terrain worker",
  onProgress,
  onSlow,
  onFatal: (message) => {
    crash("The terrain worker stopped", message);
  },
});

/**
 * One request of the terrain worker.
 * @template {keyof TerrainOps} O
 * @param {O} op - the operation
 * @param {TerrainOps[O]["args"]} args - its arguments
 * @returns {Promise<TerrainOps[O]["result"]>} its answer
 */
const terrain = async (op, args) =>
  // The terrain worker answers each operation with the result of that operation.
  /** @type {Promise<TerrainOps[O]["result"]>} */ (sendTerrain({ op, args }, []));

/**
 * Show a loaded mosaic as the terrain mesh, with its edges, and hand it to the planner as {meta, values}: the rectangles and their values in the same order. A mosaic of the same rectangles leaves the mesh as it is.
 * @param {LoadedMosaic} mosaic - the loaded mosaic
 * @returns {PlannerWindow} the terrain for the planner
 */
const plannerTerrain = (mosaic) => {
  if (JSON.stringify(mosaic.rects) !== JSON.stringify(loaded.rects)) {
    present(app.view, "the map").setTerrain(mosaic.bounds, mosaic.rects);
  } else if (JSON.stringify(mosaic.rects) === JSON.stringify(loaded.rects)) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  loaded.rects = mosaic.rects;
  return {
    meta: { rects: mosaic.rects, alpinfans_version: present(app.version, "the data version").alpinfans_version },
    values: mosaic.values,
  };
};

const rpc = createRpc({
  worker: new Worker(new URL("worker.mjs", import.meta.url), { type: "module" }),
  onProgress,
  onSlow,
  onFatal: (message) => {
    crash("The planner stopped", message);
  },
});

// --- state and rendering ----------------------------------------------------------------------------------------

/**
 * Drop every selection a new state, or a new build, no longer holds: the selected object, also one a delete in the planner's queue takes away, selected nodes and a proposal past the end of the offered ones.
 * @param {State} state - the new state
 */
const dropGone = (state) => {
  const isSelectionGone =
    app.selectedId !== null &&
    (findObject(state, app.selectedId) === null || deletedObjects(state, app.building).has(app.selectedId));
  if (isSelectionGone) {
    app.selectedId = null;
    app.draft = null;
  } else if (!isSelectionGone) {
    // The selected object, or none, is still there.
  } else {
    throw new Error("unreachable: the selection is gone or not");
  }
  const ids = new Set(state.nodes.map((node) => node.id));
  for (const id of app.selectedNodes) {
    const isGone = !ids.has(id);
    if (isGone) {
      app.selectedNodes.delete(id);
    } else if (!isGone) {
      // The selected node is still there.
    } else {
      throw new Error("unreachable: a selected node is gone or not");
    }
  }
  const isPastEnd = app.proposal >= offeredProposals(state, app.building).length;
  if (isPastEnd) {
    app.proposal = 0;
  } else if (!isPastEnd) {
    // The shown proposal is still offered.
  } else {
    throw new Error("unreachable: the shown proposal is past the end or not");
  }
};

/**
 * Take a new planner state and drop every selection it no longer holds; a new design version drops the planned routes, which a state that only renames objects keeps, as a route holds ids and no names. Every new version, a renaming too, is kept in the browser's storage.
 * @param {State} state - the new state
 * @param {boolean} isRenameOnly - whether the state differs from the shown one only in names
 */
const setState = (state, isRenameOnly) => {
  const isChanged = app.state !== null && state.version !== app.state.version;
  const isNewDesign = !isRenameOnly && isChanged;
  if (isNewDesign) {
    app.routes = null;
    app.routeEnds = [];
    // A guest skis one design only: a design that changes under it, by a load or an undo, ends the run and clears its scene.
    present(app.skier, "the skier").stop();
  } else if (isRenameOnly) {
    // Only the names changed: the planned routes stay valid and a guest skis on under the new names.
    present(app.skier, "the skier").rename(present(app.state, "the renamed state").version, state);
  } else if (!isNewDesign) {
    // The same design: the planned routes stay valid.
  } else {
    throw new Error("unreachable: the state is a new design or not");
  }
  app.state = state;
  dropGone(state);
  // The planner's loaded areas are the only record of what is loaded: an undone load forgets its areas, so loading them again fetches and imports them.
  loaded.ids = new Set(state.area_ids);
  if (isChanged) {
    void keepDesign();
  } else if (!isChanged) {
    // The browser keeps this design already, or it is the empty start of the boot, which needs no keeping.
  } else {
    throw new Error("unreachable: the state changed or not");
  }
};

/**
 * The shown route, or null while none is planned.
 * @returns {Route | null} the route
 */
const currentRoute = () => {
  if (app.routes === null) {
    return null;
  } else if (typeof app.routes === "object") {
    return shownRoute(app, app.routes);
  } else {
    throw unreachable(app.routes);
  }
};

/**
 * @type {{sidebar: ReturnType<typeof createSidebar> | null, overlay: Overlay | null}}
 */
const ui = { sidebar: null, overlay: null };

/**
 * Give the keyboard back to the panel field of the same class as the one that held it, caret included, so a render while the user types (the background naming's) never takes the focus away.
 * @param {HTMLElement} panel - the panel
 * @param {HTMLInputElement} held - the field that held the keyboard before the render
 */
const refocus = (panel, held) => {
  const field = panel.querySelector(`input.${held.className}`);
  const caret = held.selectionStart;
  if (caret !== null && field instanceof HTMLInputElement) {
    field.focus();
    field.setSelectionRange(caret, held.selectionEnd);
  } else if (caret === null && field instanceof HTMLInputElement) {
    field.focus(); // a number field has no caret to restore
  } else if (field === null) {
    // The render closed the field, so nothing takes the keyboard back.
  } else {
    throw new Error("unreachable: a panel input selector finds an input or nothing");
  }
};

/**
 * Replace a panel's content and give the keyboard back to the field of the same class that held it.
 * @param {HTMLElement} panel - the panel
 * @param {() => void} replace - the replacement of its content
 */
const keepingFocus = (panel, replace) => {
  const held = document.activeElement;
  const isField = held instanceof HTMLInputElement && panel.contains(held) && held.className !== "";
  replace();
  if (isField) {
    refocus(panel, held);
  } else if (!isField) {
    // No panel field held the keyboard, so the render leaves the focus where it is.
  } else {
    throw new Error("unreachable: a panel field held the keyboard or none did");
  }
};

/**
 * Draw the sidebar, the panel, the map and the overlay from the app state.
 */
const render = () => {
  present(ui.sidebar, "the sidebar").render(app.busy);
  // Until a resort is loaded the map is empty, so the centred card says how to start; it gives way to the progress of the first load.
  requireElement(document, "#welcome", HTMLElement).hidden =
    !isEmptyDesign(present(app.state, "the state")) || app.busy;
  const panel = requireElement(document, "#panel-body", HTMLElement);
  const content = panelContent(app, app.busy);
  keepingFocus(panel, () => {
    panel.replaceChildren(...content);
  });
  requireElement(document, "#panel", HTMLElement).hidden =
    content.length === 0 && requireElement(document, "#work", HTMLElement).hidden;
  // The map shows the credits' full line, and the ski scene, which shows no map, none.
  requireElement(document, "#attribution", HTMLElement).hidden = present(app.skier, "the skier").isInScene();
  const view = {
    selectedId: app.selectedId,
    selectedNodes: app.selectedNodes,
    currentProposal: app.proposal,
    building: app.building,
  };
  const state = present(app.state, "the state");
  const map = present(app.view, "the map");
  map.render(state, view);
  present(ui.overlay, "the overlay").render(state, { ...view, route: currentRoute() });
  map.setSketch(app.sketch, app.mode !== null && LASSO_MODES.has(app.mode));
};

/**
 * Whether map input and actions are ignored: a request is in flight or the app crashed. A build is no request in flight: it runs in the background.
 * @returns {boolean} true while ignored
 */
const isIgnored = () => app.busy || isCrashed();

/**
 * Whether map input waits: the map draws a result, or the active tool reads the built design while a build in the planner's queue will still change it, which only an undo pressed inside it can be, as such a tool is greyed while one is pending. Every other input goes on at once, picking what the map shows, the stand-ins of the queued builds included.
 * @returns {boolean} true while held
 */
const isHeld = () => app.drawing > 0 || (app.mode !== null && READS_BUILT.has(app.mode) && !isBuilt(app.building));

/**
 * Whether map input neither runs nor highlights anything now: it is ignored or held.
 * @returns {boolean} true while fenced
 */
const isFenced = () => isIgnored() || isHeld();

/**
 * Count one completed action, naming after an accept, landscape laid out or scene loaded on <body> for the end-to-end tests.
 * @param {"done" | "named" | "landscapes" | "scenes"} counter - what is counted
 */
const tally = (counter) => {
  progress[counter] += 1;
  document.body.dataset[counter] = String(progress[counter]);
};

/**
 * Every user action runs here: input is ignored while a request is in flight, map input waits until the map draws the result, the refusal of the previous action clears, and the done counter on <body> counts completed actions for the end-to-end tests.
 * @param {() => Promise<void> | undefined} work - the action
 */
async function act(work) {
  const isOpen = !isIgnored();
  if (!isOpen) {
    // Input while a request is in flight is ignored.
  } else if (isOpen) {
    await runAction(work);
  } else {
    throw new Error("unreachable: input is ignored or open");
  }
}

/**
 * Run one action that is not ignored: it clears the previous refusal, waits until the map draws its result and counts as done.
 * @param {() => Promise<void> | undefined} work - the action
 */
async function runAction(work) {
  app.busy = true;
  app.message = null;
  app.detached = [];
  render();
  try {
    await work();
  } catch (error) {
    crashFor(error);
    return;
  }
  app.busy = false;
  await drawResult();
  tally("done");
}

/**
 * Draw the app state and wait until the map shows it: map input that arrives meanwhile waits, so it picks what is drawn, never the features before, and once no draw is pending the held input goes on, before the caller counts as done, so a completed action never leaves input waiting unseen.
 */
async function drawResult() {
  app.drawing += 1;
  render();
  await present(app.view, "the map").settled();
  app.drawing -= 1;
  replayInput();
}

/**
 * Build in the background: the stand-in shows at once and the request queues in the planner behind every request sent before, so the next edit (a lift, a slope, a type change, a node move, an edit of an object or its nodes, a delete, an accept or a discard) starts at once while the planner finishes each in turn; its reply turns the stand-in into the built object, or names its refusal in the right panel with the design unchanged.
 * @template {BuildMethod} M
 * @param {import("./state.mjs").StandIn} standIn - what is built
 * @param {M} method - the request that builds it
 * @param {Arguments} args - its arguments
 * @param {(reply: Replies[M] | null) => void} settle - what its reply, null for a refusal, sets beside the state once it arrives
 */
function build(standIn, method, args, settle) {
  app.building = [...app.building, standIn];
  dropGone(present(app.state, "the state"));
  void builtInBackground(standIn, request(method, args, null), settle);
}

/**
 * Take a build's reply once the planner sends it, then draw the built object in place of its stand-in.
 * @template R
 * @param {import("./state.mjs").StandIn} standIn - what is built
 * @param {Promise<R | null>} reply - the reply, null for a refusal, which the request has taken into the state already
 * @param {(reply: R | null) => void} settle - what the reply sets beside the state
 */
async function builtInBackground(standIn, reply, settle) {
  try {
    settle(await reply);
  } catch (error) {
    crashFor(error);
    return;
  }
  app.building = app.building.filter((other) => other !== standIn);
  await drawResult();
}

/**
 * Hand the map input held while the map drew, or while a build changed the design the active mode reads, to the active mode, in order, until one of them starts an action or must wait again; the rest waits on.
 */
function replayInput() {
  const held = heldInput.splice(0);
  for (const [position, input] of held.entries()) {
    const isOpen = !isFenced();
    if (!isOpen) {
      heldInput.push(...held.slice(position));
      return;
    } else if (isOpen) {
      dispatchInput(input);
    } else {
      throw new Error("unreachable: input is fenced or open");
    }
  }
}

/**
 * Whether a reply is a refusal.
 * @param {import("./rpc.mjs").Reply} reply - the reply
 * @returns {reply is import("./protocol.mjs").RefusedReply} true for a refusal
 */
const isRefused = (reply) => "refused" in reply;

/**
 * Whether a reply carries a state.
 * @param {import("./rpc.mjs").Reply} reply - the reply
 * @returns {reply is import("./protocol.mjs").StateReply} true when it carries one
 */
const hasState = (reply) => "state" in reply;

/**
 * The sentence for one thing or for several.
 * @param {number} amount - how many
 * @param {string} one - the sentence for one
 * @param {string} many - the sentence for several
 * @returns {string} the sentence
 */
const byAmount = (amount, one, many) => {
  if (amount === 1) {
    return one;
  } else if (amount !== 1) {
    return many;
  } else {
    throw new Error("unreachable: one or several");
  }
};

/**
 * One planner request; a refusal leaves the state unchanged, names the reason in the panel and returns null. An edit that touches where an open proposal attaches discards that proposal unasked, as every discard of proposals is.
 * @template {Method} M
 * @param {M} method - the planner method
 * @param {Arguments} args - its arguments
 * @param {Float32Array | null} buf - the terrain buffer
 * @returns {Promise<Replies[M] | null>} the reply, or null for a refusal
 */
async function request(method, args, buf) {
  return settledReply(method, await rpc.call(method, args, buf));
}

/**
 * A reply as the app takes it: a refusal names its reason in the panel and gives null, every other reply carries its state, which the app takes.
 * @template {Method} M
 * @param {M} method - the planner method
 * @param {import("./rpc.mjs").Reply} result - its reply
 * @returns {Replies[M] | null} the reply, or null for a refusal
 */
function settledReply(method, result) {
  if (isRefused(result) && hasState(result)) {
    // An edit applied in part: its name is set, its capacity refused.
    setState(result.state, false);
    app.message = refusalSentence(result.refused);
    return null;
  } else if (isRefused(result)) {
    app.message = refusalSentence(result.refused);
    return null;
  } else if (READ_ONLY_METHODS.has(method)) {
    return /** @type {Replies[M]} */ (result);
  } else if (!hasState(result)) {
    throw new Error(`${method} answered without a state`);
  } else if (hasState(result)) {
    setState(result.state, false);
    return /** @type {Replies[M]} */ (result);
  } else {
    throw new Error("unreachable: a reply is refused, read-only, without a state or with one");
  }
}

/**
 * Run an operation while a progress card shows its stages; the panel that holds the work card shows with it, also when it has nothing else to show, so the progress is visible from its start.
 * @template T
 * @param {ReturnType<typeof createProgress>} card - the loading or the work card
 * @param {ReadonlyArray<import("./loading.mjs").Stage>} stages - the operation's stages
 * @param {() => Promise<T>} work - the operation
 * @returns {Promise<T>} its result
 */
const onCard = async (card, stages, work) => {
  card.start(stages);
  progress.active = card;
  render();
  try {
    return await work();
  } finally {
    card.finish();
    progress.active = null;
  }
};

/**
 * A lasso tool (connect or extend), with the panel's progress bar driven by the planner's stages. A new lasso's proposals replace the open ones unasked; a refusal keeps them.
 * @param {LassoTool} method - the lasso tool
 * @param {LonLat[]} lasso - the closed lasso
 * @returns {Promise<Replies[LassoTool] | null>} the reply, or null for a refusal
 */
async function lassoTool(method, lasso) {
  return onCard(workCard, LASSO_STAGES[method], async () => request(method, { lasso }, null));
}

/**
 * The name of a slope or lift of the state.
 * @param {string} id - the object id
 */
function nameOf(id) {
  return present(findObject(present(app.state, "the state"), id), `the object ${id}`).obj.name;
}

/**
 * The ski scene's loading screen: the loading card over the scene with its stages, which the running operation's progress moves on, and the number of scenes loaded on <body> for the end-to-end tests.
 * @type {import("./skier.mjs").SceneLoading}
 */
const sceneLoading = {
  start: () => {
    loadCard.start(SKI_STAGES);
    progress.active = loadCard;
  },
  update: (stage, pct) => {
    loadCard.update(stage, pct);
  },
  finish: () => {
    loadCard.finish();
    progress.active = null;
  },
  loaded: () => {
    tally("scenes");
  },
};

/**
 * Show the names the planner gave after an accept.
 * @param {import("./rpc.mjs").Reply} reply - the reply of name_objects
 */
const applyNamed = (reply) => {
  if (!hasState(reply)) {
    throw new Error("name_objects answered without a state");
  } else if (hasState(reply)) {
    setState(reply.state, true);
    render();
    tally("named");
  } else {
    throw new Error("unreachable: a reply carries a state or not");
  }
};

/**
 * Rename the objects that hold a placeholder after an accept or a load: the accept never waits for its names, each new object shows its placeholder until the planner, in the worker, gives it its place name, and the app stays open meanwhile.
 */
async function nameInBackground() {
  try {
    applyNamed(await rpc.call("name_objects", {}, null));
  } catch (error) {
    crashFor(error);
  }
}

/**
 * The design file of the current design, exactly what 💾 Save downloads.
 * @returns {Promise<string>} the design file
 */
async function savedDesign() {
  const result = await app.request("save", {}, null);
  if (result === null || typeof result.project_json !== "string") {
    throw new TypeError("save returned no project_json string");
  } else if (typeof result.project_json === "string") {
    return result.project_json;
  } else {
    throw new Error("unreachable: a save returns its project_json string or not");
  }
}

/**
 * Show what became of a design handed to the browser's storage: a design larger than the storage has room for is not kept, a limit of the browser and no fault of the design, which the right panel names.
 * @param {import("./store.mjs").KeepOutcome} outcome - kept, full or cleared
 */
const showKept = (outcome) => {
  if (outcome === "full") {
    app.message =
      "The browser's storage has no room for this design, so a reload restores the last one that fitted; 💾 Save keeps all of it.";
    render();
  } else if (outcome === "kept" || outcome === "cleared") {
    // Kept, or the app clears itself and starts anew.
  } else {
    throw unreachable(outcome);
  }
};

/**
 * Keep the current design in the browser's storage, so a reload or a crash loses nothing. Its save queues in the planner behind the request that changed the design, beside the actions, which never wait for it.
 */
async function keepDesign() {
  try {
    showKept(store.keep(await savedDesign()));
  } catch (error) {
    crashFor(error);
  }
}

// --- actions ----------------------------------------------------------------------------------------------------

/**
 * Discard proposals in the background, the one path of 🗑️ Discard and of leaving a lasso tool: they leave the offered ones, the map and the card at once, and the planner drops them in their turn behind every build before.
 * @template {"discard_proposals" | "close_proposals"} M
 * @param {readonly string[]} ids - the proposals that leave at once
 * @param {M} method - the planner request that drops them
 * @param {Arguments} args - its arguments
 * @param {(reply: Replies[M] | null) => void} settle - what its reply, null for a refusal, sets beside the state
 */
const discardInBackground = (ids, method, args, settle) => {
  app.build({ kind: "discard", ids }, method, args, settle);
};

/**
 * Fold the menu to its title or open it again, as its triangle does: a start node chosen in 🏂 Ski Mode folds it before the scene replaces the map, so it never covers the skiing.
 * @param {boolean} isFolded - whether the menu folds
 */
function foldMenu(isFolded) {
  present(ui.sidebar, "the sidebar").foldMenu(isFolded);
}

/**
 * Open the menu again on leaving 🏂 Ski Mode by any of its ways, whose guest's start folded it; any other change of tool leaves the menu as it is.
 * @param {Mode | null} mode - the mode entered
 */
const openMenuLeavingSki = (mode) => {
  const isLeavingSki = app.mode === "ski" && mode !== "ski";
  if (isLeavingSki) {
    foldMenu(false);
  } else if (!isLeavingSki) {
    // A change of tool that leaves no 🏂 Ski Mode leaves the menu as it is.
  } else {
    throw new Error("unreachable: a tool change leaves 🏂 Ski Mode or not");
  }
};

/**
 * Enter a mode, or none, with a fresh sketch and no selection, at once. Leaving a lasso tool, by ✖️ Close, its button again or another tool's button, discards every proposal still open, unasked, and no undo brings one back: proposals live only while their tool is open, and they leave the map and the card at once while the planner drops them in their turn.
 * Regression: ✖️ Close in the Connect card left the proposals open and the card on screen, so it did nothing.
 * Regression (owner): leaving Connect or Extend waited for the builds in the planner's queue before the next tool came.
 * @param {Mode | null} mode - the mode
 */
const enterMode = (mode) => {
  openMenuLeavingSki(mode);
  const isLeavingLasso = app.mode === "connect" || app.mode === "extend";
  if (isLeavingLasso) {
    const open = offeredProposals(present(app.state, "the state"), app.building).map((proposal) => proposal.id);
    discardInBackground(open, "close_proposals", {}, keepState);
  } else if (!isLeavingLasso) {
    // No other mode holds proposals.
  } else {
    throw new Error("unreachable: the active mode is a lasso tool or not");
  }
  app.mode = mode;
  app.sketch = [];
  app.routeEnds = [];
  app.routes = null;
  app.cardFolded = false;
  app.selectedNodes.clear();
  app.selectedId = null;
  app.draft = null;
  // Owner rule: the slope and lift tools show every node too, so a slope or a station is built onto the nodes that stand.
  present(app.view, "the map").showAllNodes(mode !== null && NODE_MODES.has(mode));
  present(app.skier, "the skier").stop();
};

/**
 * The boxes of the terrain of a load: each resort's box plus the resort margin; the terrain worker stitches their rectangles into the mosaic.
 * @param {readonly Box[]} resorts - the resorts' boxes
 * @returns {Box[]} the boxes
 */
const loadBoxes = (resorts) => resorts.map((box) => pad(box, RESORT_MARGIN_DEG));

/**
 * The bytes of the small boot files move no bar: the boot stages are the runtime's.
 */
const ignoreBytes = () => {
  // The boot bar shows the runtime's stages.
};

/**
 * Every area file at once, each checked whole, while the data stage shows the real bytes of all of them.
 * @param {string[]} urls - the area files
 * @returns {Promise<Area[]>} the areas, in order
 */
const fetchAll = async (urls) => {
  const bytes = stageBytes(urls.length, (pct) => {
    onProgress("data", pct);
  });
  return Promise.all(
    urls.map(async (url, file) => {
      const data = await downloadJson({
        url,
        onBytes: bytes.onBytes(file),
        onSlow,
      });
      bytes.complete(file);
      return parseArea(data);
    }),
  );
};

/**
 * Hand the design file to the browser's download. The browser reads a download's blob URL at an unknown later moment, so a save frees only the previous save's URL.
 * @param {string} text - the design file
 */
const download = (text) => {
  if (loaded.lastDownload !== null) {
    URL.revokeObjectURL(loaded.lastDownload);
  } else if (loaded.lastDownload === null) {
    // The other case leaves everything as it is.
  } else {
    throw new Error("unreachable: the condition holds or not");
  }
  loaded.lastDownload = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = loaded.lastDownload;
  link.download = "ski-resort-design.json";
  link.click();
};

/**
 * The selected slope or lift, null while none is selected.
 * @returns {ReturnType<typeof findObject>} the object and its kind
 */
const selectedObject = () => {
  if (app.selectedId === null) {
    return null;
  } else if (typeof app.selectedId === "string") {
    return findObject(present(app.state, "the state"), app.selectedId);
  } else {
    throw unreachable(app.selectedId);
  }
};

/**
 * The ids of the search index, the only resorts the app downloads.
 * @returns {Set<string>} the ids
 */
const indexIds = () => new Set(present(app.index, "the search index").map((row) => row[0]));

/**
 * Import newly fetched areas with their terrain into the planner and record them as loaded.
 * @param {Area[]} fresh - the fetched areas, at least one
 */
const importAreas = async (fresh) => {
  // The loaded terrain stays, and the new resorts' terrain joins it.
  const win = plannerTerrain(
    await terrain("mosaic", { boxes: loadBoxes(fresh.map((area) => bboxOf(area.bbox))), keep: true }),
  );
  const result = await app.request("load_areas", { areas: fresh, dem_meta: win.meta }, win.values);
  if (result === null) {
    throw new Error("load_areas was refused");
  } else if (result !== null) {
    // The state the reply carries holds the planner's area ids, which are the record of what is loaded.
  } else {
    throw new Error("unreachable: a load is refused or applied");
  }
};

/**
 * Load the areas of a chosen resort the design does not hold yet: only the features alpinfans assigns them, never a feature of no area.
 * @param {IndexRow} row - the chosen resort
 */
const loadAreas = async (row) => {
  const ids = areasToFetch(row, loaded.ids);
  const pinned = present(loaded.pinned, "the pinned revisions");
  const fresh = await fetchAll(ids.map((id) => areaUrl(pinned, indexIds(), id)));
  // The chosen resort is always recorded; the planner imports each source feature once, so one whose every feature came
  // with another loaded area adds no object twice.
  if (fresh.length === 0) {
    // Nothing new to import.
  } else if (fresh.length > 0) {
    await importAreas(fresh);
  } else {
    throw new Error("unreachable: a load fetches new areas or none");
  }
};

/**
 * Check a design file's summary before anything is downloaded for it: every resort must be one of the search index, and every stored point must lie inside the terrain coverage, so a file can neither reach another file or dataset nor ask for terrain beyond the DEM.
 * @param {import("./protocol.mjs").DesignSummary} summary - the design file's resorts and stored lines
 */
const checkDesign = (summary) => {
  const ids = indexIds();
  const foreign = summary.resort_ids.filter((id) => !ids.has(id));
  const outside = summary.lines
    .flat()
    .filter(([lon, lat]) => !contains(COVERAGE, { west: lon, south: lat, east: lon, north: lat }));
  if (foreign.length > 0 || outside.length > 0) {
    throw new ContractError(
      `the design file names resorts outside the search index ${JSON.stringify(foreign)} or points outside the terrain coverage ${JSON.stringify(outside)}`,
    );
  } else if (foreign.length === 0 && outside.length === 0) {
    // A design of index resorts inside the coverage passes.
  } else {
    throw new Error("unreachable: a design lies inside the index and the coverage or not");
  }
};

/**
 * The terrain of a loaded design, which starts anew: its resorts' terrain exactly as loading them gives it, and every stored line of the design plus the growth margin, the union of all these boxes and no other cell; a design without resorts or geometry holds none.
 * @param {object} design - the design's resorts and lines
 * @param {Area[]} design.areas - its resorts
 * @param {LonLat[][]} design.lines - its stored lines
 * @returns {Promise<{meta: PlannerWindow["meta"] | null, values: Float32Array | null}>} the terrain for the planner
 */
const designTerrain = async ({ areas, lines }) => {
  const resortBoxes = areas.map((area) => bboxOf(area.bbox));
  const hasTerrain = resortBoxes.length > 0 || lines.length > 0;
  const hasNoTerrain = !hasTerrain;
  if (hasTerrain) {
    const boxes = [...loadBoxes(resortBoxes), ...lineBoxes(lines).map((box) => pad(box, GROWTH_MARGIN_DEG))];
    return plannerTerrain(await terrain("mosaic", { boxes, keep: false }));
  } else if (hasNoTerrain) {
    loaded.rects = [];
    // The terrain worker drops its terrain before the map asks it for the drape of the reloaded topo tiles.
    await terrain("drop", {});
    present(app.view, "the map").clearTerrain();
    return { meta: null, values: null };
  } else {
    throw new Error("unreachable: a design holds terrain or none");
  }
};

/**
 * Load a design file: its resorts and the terrain under all its stored geometry, then the design itself. The planner checks the whole file and summarises it off the main thread, before anything is downloaded for it.
 * @param {string} text - the design file
 */
const loadDesign = async (text) => {
  const summary = present(await app.request("design_summary", { project_json: text }, null), "the design summary");
  checkDesign(summary);
  await onCard(loadCard, LOAD_STAGES, async () => {
    const pinned = present(loaded.pinned, "the pinned revisions");
    const ids = indexIds();
    const areas = await fetchAll(summary.resort_ids.map((id) => areaUrl(pinned, ids, id)));
    const dem = await designTerrain({ areas, lines: summary.lines });
    const args = { project_json: text, areas, dem_meta: dem.meta };
    const result = await app.request("load_project", args, dem.values);
    if (result === null) {
      throw new Error("load_project was refused");
    } else if (result !== null) {
      enterMode(null);
      present(ui.sidebar, "the sidebar").forgetCore();
      // A design saved before its names arrived holds placeholders, which are named again now.
      void nameInBackground();
      const boxes = [...areas.map((area) => bboxOf(area.bbox)), ...lineBoxes(summary.lines)];
      if (boxes.length > 0) {
        present(app.view, "the map").flyTo(cornersOf(union(boxes)));
      } else if (boxes.length === 0) {
        // The other case leaves everything as it is.
      } else {
        throw new Error("unreachable: the condition holds or not");
      }
    } else {
      throw new Error("unreachable: a design load is refused or applied");
    }
  });
};

/**
 * Restore the design the browser keeps by the one path a design file loads by, so it downloads only that design's resorts and terrain; with none kept the app starts empty.
 */
const restoreKept = async () => {
  const text = store.stored();
  if (text === null) {
    // Nothing is kept: the app starts empty.
  } else if (typeof text === "string") {
    await loadDesign(text);
  } else {
    throw unreachable(text);
  }
};

/**
 * Load the next natural range beyond a clicked edge of the loaded terrain, while the work card shows its download, and derive the design on the grown terrain.
 * @param {TerrainEdge} edge - the clicked edge
 */
const growAt = async (edge) =>
  onCard(workCard, GROW_STAGES, async () => {
    const win = plannerTerrain(await terrain("edge", { rect: edge.rect, side: edge.side }));
    await app.request("set_dem", { dem_meta: win.meta }, win.values);
  });

/**
 * Run an action without waiting for it; a failure inside it reaches the crash screen through act.
 * @param {() => Promise<void> | undefined} work - the action
 */
const run = (work) => {
  void app.act(work);
};

/**
 * Leave 🏂 Ski before an action outside its own controls, as another tool's button does, so the scene never meets a change of the map's terrain or design.
 * Regression: a search while skiing loaded new terrain under the running scene and crashed on its sources.
 */
const leaveSki = () => {
  const isSkiing = app.mode === "ski";
  if (isSkiing) {
    enterMode(null);
  } else if (!isSkiing) {
    // Outside 🏂 Ski there is nothing to leave.
  } else {
    throw new Error("unreachable: the guest skis or not");
  }
};

/**
 * Edit the selected nodes in the background, the design standing as it is until the planner has built the edit: the edit takes its nodes out of the selection at once, so the next nodes can be selected for the next edit, as a placed lift's clicked stations leave the tool at once, and a refusal names its reason with the design unchanged.
 * @param {"merge_nodes" | "delete_nodes" | "cut_connection"} method - the node request
 * @param {Arguments} args - its arguments, which name the selected nodes
 */
const nodesBuild = (method, args) => {
  run(() => {
    app.selectedNodes.clear();
    app.build({ kind: "edit" }, method, args, keepState);
  });
};

/**
 * Discard the shown proposal, unasked, in the background: it and every proposal built on it leave the offered ones at once, and the right panel names how many proposals built on it went with it once the planner has discarded them.
 * @param {string} id - the proposal
 */
const discardProposal = (id) => {
  run(() => {
    const dependants = present(app.state, "the state")
      .proposals.filter((open) => open.depends_on.includes(id))
      .map((open) => open.id);
    discardInBackground([id, ...dependants], "discard_proposals", { proposal_ids: [id] }, (reply) => {
      if (reply === null) {
        // An accept before it closed the proposal, which its refusal names.
      } else if (reply.dependants > 0) {
        // A proposal that built on a discarded one could no longer be accepted, so it went with it.
        app.message = byAmount(
          reply.dependants,
          "Also discarded 1 proposal built on it.",
          `Also discarded ${String(reply.dependants)} proposals built on it.`,
        );
      } else if (reply.dependants === 0) {
        // Only the shown proposal went.
      } else {
        throw new Error("unreachable: a discard took dependants or none");
      }
    });
  });
};

/**
 * Drop the persons per carrier an open edit of a lift chose: they are the carrier sizes of the type the lift leaves, and its edit offers the new type's once the planner has rebuilt it.
 * @param {string} id - the lift
 */
const forgetPersons = (id) => {
  const { draft } = app;
  if (draft !== null && draft.id === id) {
    draft.persons = null;
  } else if (draft === null || draft.id !== id) {
    // No open edit of the lift holds persons.
  } else {
    throw new Error("unreachable: the lift's edit is open or not");
  }
};

/**
 * Run an action once the user confirms its question: every destructive action is confirmed first (deleting objects or nodes, clearing the app, changing a built lift's type), while a cut, a merge and discarding proposals never ask; declining changes nothing. ↩️ Undo still reverts a confirmed edit, while clearing the app starts it anew.
 * @param {string} question - the question
 * @param {() => void} action - the action
 */
const whenConfirmed = (question, action) => {
  const isDeclined = !confirm(question);
  if (isDeclined) {
    // Declining changes nothing.
  } else if (!isDeclined) {
    action();
  } else {
    throw new Error("unreachable: the user confirms or declines");
  }
};

/**
 * Rebuild a lift as another type in the background: from the click it stands as its straight line between its stations at the new type's station height, with no pylons, until the planner has rebuilt it.
 * @param {import("./protocol.mjs").Lift} lift - the lift
 * @param {LiftType} type - its new type
 */
const retype = (lift, type) => {
  run(() => {
    forgetPersons(lift.id);
    app.build({ kind: "retype", lift: lift.id, type }, "change_lift_type", { lift_id: lift.id, type }, keepState);
  });
};

/**
 * A lift type button: it changes the type of the selected lift of another type once the user confirms, else toggles the lift mode with that type, unasked.
 * @param {LiftType} type - the button's lift type
 */
const pressLiftButton = (type) => {
  const found = selectedObject();
  const { building } = app;
  if (found !== null && found.kind === "lift" && queuedType(found.obj, building) !== type) {
    const from = liftTypeName(queuedType(found.obj, building));
    whenConfirmed(`Change the lift type of ${found.obj.name} from ${from} to ${liftTypeName(type)}?`, () => {
      retype(found.obj, type);
    });
  } else if (found === null || found.kind !== "lift" || queuedType(found.obj, building) === type) {
    run(() => {
      const isActive = app.mode === "lift" && app.liftType === type;
      const isInactive = !isActive;
      if (isActive) {
        enterMode(null);
      } else if (isInactive) {
        enterMode("lift");
        app.liftType = type;
      } else {
        throw new Error("unreachable: a lift type is active or not");
      }
    });
  } else {
    throw new Error("unreachable: the selection is a lift of another type or not");
  }
};

/**
 * Empty the app to its start once the user confirms: the browser forgets the kept design and the page starts anew with nothing loaded. 🗑️ Clear and the crash screen's 🗑️ Start empty both do it, so a kept design that cannot load never locks the app.
 */
function clearApp() {
  whenConfirmed("Clear the design and start the app empty, with nothing loaded?", () => {
    store.forget();
    location.reload();
  });
}

/**
 * Select one slope or lift and close any open edit: what a click on it on the map does, and a click on its name in the summary.
 * @param {string} id - the slope or lift
 */
const selectOne = (id) => {
  app.selectedId = id;
  app.draft = null;
};

/**
 * Every user action of the sidebar and the panel.
 * @returns {Actions} the actions
 */
function createActions() {
  return {
    toggleMode: (name) => {
      if (!isMode(name)) {
        throw new Error(`unknown mode ${name}`);
      } else if (isMode(name)) {
        const mode = name;
        run(() => {
          const isActive = app.mode === mode;
          const isInactive = !isActive;
          if (isActive) {
            enterMode(null);
          } else if (isInactive) {
            enterMode(mode);
          } else {
            throw new Error("unreachable: a mode is active or not");
          }
        });
      } else {
        throw new Error("unreachable: a mode is known or not");
      }
    },
    liftButton: (name) => {
      if (!isLiftType(name)) {
        throw new Error(`unknown lift type ${name}`);
      } else if (isLiftType(name)) {
        pressLiftButton(name);
      } else {
        throw new Error("unreachable: a lift type is known or not");
      }
    },
    loadResort: (row) => {
      run(async () => {
        leaveSki();
        await onCard(loadCard, LOAD_STAGES, async () => loadAreas(row));
        present(app.view, "the map").flyTo(cornersOf(bboxOf(row[5])));
      });
    },
    loadProject: (file) => {
      // A loaded design replaces the current one and its undo steps, so a design that holds anything is replaced only after confirmation.
      const isKept =
        !isEmptyDesign(present(app.state, "the state")) && !confirm(`Replace the current design with ${file.name}?`);
      if (isKept) {
        // Declining keeps the current design.
      } else if (!isKept) {
        run(async () => {
          leaveSki();
          await loadDesign(await file.text());
        });
      } else {
        throw new Error("unreachable: the current design is kept or replaced");
      }
    },
    undo: () => {
      // Undo is offered only while no build is pending, and then undoes at once in the background, the design standing as it is until the planner has undone; a press while it is not offered changes nothing and never queues.
      const isOffered = isUndoable(present(app.state, "the state"), app.building);
      if (isOffered) {
        run(() => {
          leaveSki();
          app.build({ kind: "edit" }, "undo", {}, keepState);
        });
      } else if (!isOffered) {
        // Nothing to undo now: a build is pending or no step is kept.
      } else {
        throw new Error("unreachable: undo is offered or not");
      }
    },
    save: () => {
      run(async () => {
        leaveSki();
        download(await savedDesign());
      });
    },
    clear: () => {
      clearApp();
    },
    select: (id) => {
      run(() => {
        leaveSki();
        selectOne(id);
      });
    },
    centre: (lines) => {
      run(() => {
        leaveSki();
        present(app.view, "the map").flyTo(lines.flat());
      });
    },
    close: () => {
      run(() => {
        app.selectedId = null;
        app.draft = null;
      });
    },
    leaveMode: () => {
      run(() => {
        enterMode(null);
      });
    },
    startEdit: () => {
      run(() => {
        const id = present(app.selectedId, "the selected object");
        app.draft = newDraft(present(findObject(present(app.state, "the state"), id), `the object ${id}`));
      });
    },
    edit: (args) => {
      // The object stands as it is until the planner has built the edit, and the next action starts at once.
      run(() => {
        app.draft = null;
        app.build({ kind: "edit" }, "edit", args, keepState);
      });
    },
    deleteObject: (id) => {
      whenConfirmed(`Delete ${app.nameOf(id)}?`, () => {
        run(() => {
          app.build({ kind: "delete", id }, "delete_object", { object_id: id }, keepState);
        });
      });
    },
    mergeNodes: () => {
      nodesBuild("merge_nodes", { node_ids: [...app.selectedNodes] });
    },
    deleteNodes: () => {
      const { size } = app.selectedNodes;
      whenConfirmed(byAmount(size, "Delete this node?", `Delete these ${String(size)} nodes?`), () => {
        nodesBuild("delete_nodes", { node_ids: [...app.selectedNodes] });
      });
    },
    cut: () => {
      const [first, second] = app.selectedNodes;
      nodesBuild("cut_connection", { a: first, b: second });
    },
    routeCap: (cap) => {
      run(() => {
        app.routeCap = cap;
      });
    },
    routeBrowse: (step) => {
      run(() => {
        app.routeCriterion = (app.routeCriterion + step + ROUTE_CRITERIA.length) % ROUTE_CRITERIA.length;
      });
    },
    foldCard: () => {
      run(() => {
        app.cardFolded = !app.cardFolded;
      });
    },
    proposalBrowse: (step) => {
      run(() => {
        const count = offeredProposals(present(app.state, "the state"), app.building).length;
        app.proposal = (app.proposal + step + count) % count;
      });
    },
    accept: (id) => {
      run(() => {
        // Any proposal can be accepted first, the ones it builds on with it; the next is offered at once while the planner builds this one, and the naming queues right behind it.
        const proposal = defined(
          present(app.state, "the state").proposals.find((open) => open.id === id),
          `the proposal ${id}`,
        );
        app.build({ kind: "accept", ids: [id, ...proposal.depends_on] }, "accept", { proposal_ids: [id] }, keepState);
        void nameInBackground();
      });
    },
    discard: (id) => {
      discardProposal(id);
    },
  };
}

/**
 * Outside every mode a click selects the slope or lift under the mouse. The lift pick is asynchronous, so every click is one action, and a click on neither keeps the selection.
 * @type {ModeHandlers}
 */
const selectMode = {
  click: (_app, event) => {
    run(async () => {
      // Cables hang above the draped slopes on screen, so a lift under the mouse wins.
      const lift = await present(ui.overlay, "the overlay").pickLift(event.point);
      if (lift !== null) {
        selectOne(lift);
      } else if (lift === null) {
        const slope = slopeAt(app, event);
        if (slope === null) {
          // A click on neither keeps the selection.
        } else if (typeof slope === "string") {
          selectOne(slope);
        } else {
          throw unreachable(slope);
        }
      } else {
        throw unreachable(lift);
      }
    });
  },
};

/**
 * The input handlers of the active mode, or of the selection outside every mode.
 * @returns {ModeHandlers} the handlers
 */
function activeHandlers() {
  if (app.mode === null) {
    return selectMode;
  } else if (typeof app.mode === "string") {
    return MODES[app.mode];
  } else {
    throw unreachable(app.mode);
  }
}

/**
 * Take one map input: ignored while a request is in flight, held while the map draws or, where it reads the built design, while a build is still in the planner's queue, else handed to the active mode.
 * @param {MapInput} input - the input
 */
function receive(input) {
  if (isIgnored()) {
    // Input while a request is in flight is ignored.
  } else if (isHeld()) {
    heldInput.push(input);
  } else if (!isHeld()) {
    dispatchInput(input);
  } else {
    throw new Error("unreachable: map input is held or not");
  }
}

/**
 * Hand one map input to the active mode; in every mode a click on an edge of the loaded terrain loads the next range beyond it instead, and a double-click there reaches no mode either.
 * @param {MapInput} input - the input
 */
function dispatchInput(input) {
  if (input.pointer === "mouse") {
    const { type, event } = input;
    const isClick = type === "click" || type === "dblclick";
    const edge = isClick && present(app.view, "the map").edgeAt(event.point);
    if (edge !== false && edge !== null) {
      atEdge(type, edge);
    } else if (edge === false || edge === null) {
      handOver(activeHandlers()[type], event);
    } else {
      throw unreachable(edge);
    }
  } else if (input.pointer === "touch") {
    handOver(activeHandlers()[input.type], input.event);
  } else {
    throw unreachable(input);
  }
}

/**
 * Hand an input to the active mode's handler of its type, if the mode takes that input.
 * @template E
 * @param {((app: App, event: E) => void) | undefined} handler - the handler
 * @param {E} event - the input
 */
function handOver(handler, event) {
  if (handler !== undefined) {
    handler(app, event);
  } else if (handler === undefined) {
    // The active mode takes no input of this type.
  } else {
    throw new Error("unreachable: the mode handles the input or not");
  }
}

/**
 * A click or double-click on an edge of the loaded terrain: a click loads the next range beyond it, a double-click nothing.
 * @param {MapInput["type"]} type - the input type
 * @param {TerrainEdge} edge - the edge
 */
function atEdge(type, edge) {
  if (type === "click") {
    run(async () => growAt(edge));
  } else if (type === "dblclick") {
    // A double-click on an edge reaches no mode either.
  } else {
    throw new Error("unreachable: the input is a click or not");
  }
}

/**
 * Route the map's mouse input to the active mode: ignored while a request is in flight, and held, in order, while the map draws the last action's result.
 * @param {MaplibreMap} map - the map
 */
const routeMapEvents = (map) => {
  // The edge of the loaded terrain under the mouse is highlighted in every mode, the sign that a click there loads more terrain; like every map input it waits behind the fence, since a pending edge update has replaced the edges the map has not drawn yet.
  map.on("mousemove", (event) => {
    const isOpen = !isFenced();
    if (!isOpen) {
      // Fenced input highlights no edge: the edges the map shows may be replaced before it draws the new ones.
    } else if (isOpen) {
      present(app.view, "the map").hoverEdge(event.point);
    } else {
      throw new Error("unreachable: map input is fenced or open");
    }
  });
  for (const type of MOUSE_EVENTS) {
    map.on(type, (event) => {
      receive({ pointer: "mouse", type, event });
    });
  }
  for (const type of TOUCH_EVENTS) {
    map.on(type, (event) => {
      receive({ pointer: "touch", type, event });
    });
  }
};

// --- boot -------------------------------------------------------------------------------------------------------

/**
 * An answer of the terrain worker the map asks for, a terrain tile or a topo tile's drape; a failed one stops the app.
 * @template T
 * @param {Promise<T>} answer - the answer
 * @returns {Promise<T>} the same answer
 */
const crashing = async (answer) => {
  try {
    return await answer;
  } catch (error) {
    crashFor(error);
    throw error;
  }
};

/**
 * The designer runs only as its own page: a static page cannot forbid other sites to frame it, so a framed one stops before it loads anything.
 */
const requireOwnPage = () => {
  if (window.top !== window.self) {
    throw new Error("the designer runs only as its own page, never inside a frame of another page");
  } else if (window.top === window.self) {
    // The designer runs as its own page.
  } else {
    throw new Error("unreachable: the page is framed or its own");
  }
};

/**
 * Pin the session's dataset revisions once, then read the data version at them.
 * @returns {Promise<{pinned: Pinned, version: DataVersion}>} the pinned revisions and the data version
 */
const pinVersion = async () => {
  const pinned = await pinRevisions({ onBytes: ignoreBytes, onSlow });
  return { pinned, version: await fetchVersion({ pinned, onBytes: ignoreBytes, onSlow }) };
};

/**
 * Boot the planner, the map and the search data, wire the input, then restore the design the browser keeps.
 */
const boot = async () => {
  requireOwnPage();
  showStarting();
  loadCard.start(BOOT_STAGES);
  const [{ pinned, version }, view] = await Promise.all([
    pinVersion(),
    createMap({
      container: requireElement(document, "#map", HTMLElement),
      terrainTile: async (z, x, y, graded) => crashing(terrain("tile", { z, x, y, graded })),
      drape: async (z, x, y) => crashing(terrain("drape", { z, x, y })),
      landscapeTile: async (z, x, y) => crashing(terrain("landscape", { z, x, y })),
    }),
  ]);
  loaded.pinned = pinned;
  app.version = version;
  app.view = view;
  const overlay = createOverlay(view.map, (cursorState) => view.cursor(cursorState));
  ui.overlay = overlay;
  app.skier = createSkier(view.map, {
    setLayers: (layers, effects) => {
      overlay.setExtra(layers, effects);
    },
    onChange: () => {
      render();
    },
    freePadding: () => view.freePadding(),
    grade: (ground) => {
      void crashing(terrain("grade", { ground }));
      view.gradeTerrain(ground);
    },
    tiles: () => view.sceneTiles(),
    landscape: createSceneLandscape(view, {
      enter: async () => crashing(terrain("enter", {})),
      lay: async (layout) => crashing(terrain("lay", layout)),
      leave: async () => crashing(terrain("leave", {})),
      trees: async (lon, lat) => crashing(terrain("trees", { lon, lat })),
      laid: () => {
        tally("landscapes");
      },
    }),
    loading: sceneLoading,
  });
  await terrain("init", { dem: pinned.dem, dataset: pinned.areas });
  app.index = parseIndex(await downloadJson({ url: `${pinned.areas}index.json`, onBytes: ignoreBytes, onSlow }));
  // The planner names the summary's connected resorts after the search index and loads only its resorts, so it boots with it.
  const first = await rpc.call("boot", { index: app.index }, null);
  if (!hasState(first)) {
    throw new Error("boot answered without a state");
  } else if (hasState(first)) {
    setState(first.state, false);
    ui.sidebar = createSidebar(app);
    loadCard.finish();
    progress.active = null;
    // The boot ends in its first action, the restore of the kept design: map input is ignored while it runs and held until its result is drawn, so it never picks against features not drawn yet.
    routeMapEvents(view.map);
    await runAction(restoreKept);
  } else {
    throw new Error("unreachable: boot answers with a state or without");
  }
};

try {
  await boot();
} catch (error) {
  crashFor(error);
}

// The end-to-end tests aim their real mouse input at worker-returned geometry through this read-only handle.
export { app };
