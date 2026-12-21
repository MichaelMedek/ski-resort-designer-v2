// Boot, wiring and every user action. Each action is exactly one planner request (plus terrain growth when the worker asks for it); the main thread keeps only a read-only copy of the last state for rendering.
import { BOOT_STAGES, LASSO_STAGES, LOAD_STAGES, TERRAIN_STAGES, createProgress, stageBytes } from "./loading.mjs";
import {
  ContractError,
  areaUrl,
  cachedJson,
  cellUrl,
  evictStale,
  fetchVersion,
  openCache,
  parseArea,
  parseCells,
  parseIndex,
  pinRevisions,
} from "./hf.mjs";
import { LASSO_MODES, connectMode, extendMode } from "./modes/extend.mjs";
import { ROUTE_CAPS, ROUTE_CRITERIA, newDraft, panelContent } from "./ui/panel.mjs";
import { WorkerError, createRpc } from "./rpc.mjs";
import {
  areasToFetch,
  bboxOf,
  cellsTouching,
  clipCells,
  contains,
  featuresBox,
  findObject,
  pad,
  refusalSentence,
  union,
} from "./state.mjs";
import { crash, failureText, installCrashHandlers, isCrashed, requireElement } from "./crash.mjs";
import { COVERAGE, withinCoverage } from "./eurodem.mjs";
import { READ_ONLY_METHODS } from "./protocol.mjs";
import { isLiftType, lookup } from "./planner.mjs";
import { createMap } from "./map.mjs";
import { createOverlay } from "./layers.mjs";
import { createSidebar } from "./ui/sidebar.mjs";
import { itemAt, present } from "./strict.mjs";
import { liftMode } from "./modes/lift.mjs";
import { nodesMode } from "./modes/nodes.mjs";
import { routeMode } from "./modes/route.mjs";
import { slopeAt } from "./modes/common.mjs";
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
 * @typedef {import("./state.mjs").CellRow} CellRow
 * @typedef {import("./state.mjs").Area} Area
 * @typedef {import("./rpc.mjs").Arguments} Arguments
 * @typedef {import("./rpc.mjs").PlannerWindow} PlannerWindow
 * @typedef {import("./hf.mjs").DataVersion} DataVersion
 * @typedef {import("./hf.mjs").Pinned} Pinned
 * @typedef {import("./eurodem.mjs").DemWindow} DemWindow
 * @typedef {import("./eurodem.mjs").WindowMeta} WindowMeta
 * @typedef {import("./map.mjs").MapView} MapView
 * @typedef {import("./layers.mjs").Overlay} Overlay
 * @typedef {import("../vendor/maplibre-gl/maplibre-gl.mjs").MapMouseEvent} MapMouseEvent
 * @typedef {import("../vendor/maplibre-gl/maplibre-gl.mjs").Map} MaplibreMap
 */
/**
 * A build mode or lasso tool of the sidebar.
 * @typedef {"slope" | "lift" | "nodes" | "route" | "connect" | "extend"} Mode
 */
/**
 * A lasso tool, whose proposals the panel shows.
 * @typedef {"connect" | "extend"} LassoTool
 */
/**
 * The arguments of the one edit of an object's properties; null leaves a property as it is.
 * @typedef {object} EditArgs
 * @property {string} object_id - the slope or lift
 * @property {string} name - its new name
 * @property {string | null} difficulty - a slope's new difficulty
 * @property {number | null} capacity - a lift's new capacity
 */
/**
 * The open edit of a slope or lift: what the user typed, kept across every render until Apply or until the edit closes.
 * @typedef {object} EditDraft
 * @property {string} id - the edited object
 * @property {string} name - the typed name
 * @property {string} value - the chosen difficulty or the typed capacity
 * @property {boolean} isValueEdited - whether the user changed the difficulty or the capacity, which then sets it even to the derived value shown
 */
/**
 * Every user action of the sidebar and the panel.
 * @typedef {object} Actions
 * @property {(name: string) => void} toggleMode - enter or leave the mode of a sidebar button
 * @property {(name: string) => void} liftButton - place lifts of a type, or change the selected lift's type
 * @property {(row: IndexRow) => void} loadResort - load the chosen resort
 * @property {(file: File) => void} loadProject - load a design file
 * @property {() => void} undo - undo the last change
 * @property {() => void} resetView - fly to the loaded resorts
 * @property {() => void} save - download the design file
 * @property {() => void} close - close the object panel
 * @property {() => void} startEdit - open the edit of the selected object
 * @property {(args: EditArgs) => void} edit - apply an edit
 * @property {(id: string) => void} deleteObject - delete a slope or lift
 * @property {() => void} mergeNodes - merge the selected nodes
 * @property {() => void} deleteNodes - delete the selected nodes
 * @property {() => void} cut - cut the connection between the two selected nodes
 * @property {(cap: string) => void} routeCap - show the routes up to a difficulty
 * @property {(step: number) => void} routeBrowse - show the next or previous route criterion
 * @property {(step: number) => void} proposalBrowse - show the next or previous proposal
 * @property {(ids: string[]) => void} accept - accept proposals
 * @property {(ids: string[]) => void} discard - discard proposals
 * @property {(ids: string[]) => void} discardAll - discard every proposal after confirmation
 */
/**
 * The input handlers of one mode; a handler it lacks ignores that input.
 * @typedef {object} ModeHandlers
 * @property {(app: App, event: MapMouseEvent) => void} [click] - a click
 * @property {(app: App, event: MapMouseEvent) => void} [dblclick] - a double-click
 * @property {(app: App, event: MapMouseEvent) => void} [mousedown] - a press
 * @property {(app: App, event: MapMouseEvent) => void} [mousemove] - a move
 * @property {(app: App, event: MapMouseEvent) => void} [mouseup] - a release
 */
/**
 * The app: what the boot loaded, the last planner state, the interaction state and the actions.
 * @typedef {object} App
 * @property {DataVersion | null} version - the data version, set at boot
 * @property {IndexRow[] | null} index - the search index, set at boot
 * @property {CellRow[] | null} unassigned - the unassigned cells, set at boot
 * @property {State | null} state - the last planner state, set at boot
 * @property {boolean} busy - whether an action is in flight
 * @property {boolean} drawing - whether the map is still drawing the result of the last action, while map input waits for it
 * @property {Mode | null} mode - the active mode
 * @property {LiftType | null} liftType - the type of lifts the lift mode places
 * @property {string | null} selectedId - the selected slope or lift
 * @property {Set<string>} selectedNodes - the selected nodes
 * @property {EditDraft | null} draft - the open edit of the selected object, null while none is open
 * @property {string | null} message - the refusal sentence of the last action
 * @property {string[]} detached - the names of the slopes the last node move detached
 * @property {LonLat[]} sketch - the clicked sketch or lasso points
 * @property {string[]} routeEnds - the start and end node of the route planner
 * @property {Routes | null} routes - the planned routes
 * @property {LassoTool} proposalTool - the lasso tool whose proposals are open
 * @property {string} routeCap - the difficulty cap of the shown route
 * @property {number} routeCriterion - the index of the shown route criterion
 * @property {number} proposal - the index of the shown proposal
 * @property {MapView | null} view - the map, set at boot
 * @property {Actions} actions - the actions
 * @property {(work: () => Promise<void> | undefined) => Promise<void>} act - run one user action
 * @property {<M extends Method>(method: M, args: Arguments, buf: Float32Array | null) => Promise<Replies[M] | null>} request - one planner request
 * @property {(method: LassoTool, lasso: LonLat[]) => Promise<Replies[LassoTool] | null>} lassoTool - one lasso request with its progress bar
 * @property {(id: string) => string} nameOf - the name of a slope or lift
 */
/**
 * A request of the terrain worker and its answer.
 * @typedef {object} TerrainOps
 * @property {{args: {version: string, dem: string}, result: Record<string, never>}} init - open the cache bucket and pin the DEM file
 * @property {{args: {bbox: Box, within: WindowMeta | null}, result: DemWindow}} window - load a DEM window that samples the box and holds the given cells
 * @property {{args: {z: number, x: number, y: number}, result: ImageBitmap}} tile - render a terrain tile
 * @property {{args: {z: number, x: number, y: number}, result: import("./map.mjs").Drape}} drape - the drape of a topo tile on the current window
 * @property {{args: Record<string, never>, result: Record<string, never>}} drop - forget the window, as the planner does for a design without terrain
 * @property {{args: {text: string}, result: import("./state.mjs").DesignSummary}} design - parse a design file off the main thread
 */

// Terrain windows: the loaded resorts' bbox plus the initial margin; work beyond it loads the needed bbox plus the growth margin (product rules of the terrain windows).
const WINDOW_MARGIN_DEG = 0.05;
const GROWTH_MARGIN_DEG = 0.025;
// The id of an unassigned-cell file is cell:<cell key>.
const CELL_PREFIX = "cell:";
const MAP_EVENTS = /** @type {const} */ (["click", "dblclick", "mousedown", "mousemove", "mouseup"]);
/**
 * One map input of a mode.
 * @typedef {{type: (typeof MAP_EVENTS)[number], event: MapMouseEvent}} MapInput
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
  connect: connectMode,
  extend: extendMode,
};

/**
 * Whether a sidebar button names a mode.
 * @param {string} name - the name
 * @returns {name is Mode} true for a mode
 */
const isMode = (name) => Object.hasOwn(MODES, name);

installCrashHandlers();

const loadCard = createProgress(requireElement(document, "#loading", HTMLElement));
const workCard = createProgress(requireElement(document, "#work", HTMLElement));
/**
 * The bar that shows the running operation's progress, and the number of completed actions.
 * @type {{active: ReturnType<typeof createProgress> | null, done: number}}
 */
const progress = { active: loadCard, done: 0 };

/**
 * @type {App}
 */
const app = {
  version: null,
  index: null,
  unassigned: null,
  state: null,
  busy: false,
  drawing: false,
  mode: null,
  liftType: null,
  selectedId: null,
  selectedNodes: new Set(),
  draft: null,
  message: null,
  detached: [],
  sketch: [],
  routeEnds: [],
  routes: null,
  proposalTool: "extend",
  routeCap: itemAt(ROUTE_CAPS, -1),
  routeCriterion: 0,
  proposal: 0,
  view: null,
  actions: createActions(),
  act,
  request,
  lassoTool,
  nameOf,
};
/**
 * The loaded areas, derived from the planner's area_ids in setState; the cells of the planner's terrain window, authoritative over its edge bounds; the session's pinned dataset revisions and Cache Storage bucket; the URL of the last download.
 * @type {{areas: Area[], ids: Set<string>, planCells: WindowMeta | null, pinned: Pinned | null, cache: Cache | null, lastDownload: string | null}}
 */
const loaded = { areas: [], ids: new Set(), planCells: null, pinned: null, cache: null, lastDownload: null };

/**
 * Stop the app with the crash screen for a failed action.
 * @param {unknown} error - what the action threw
 */
const crashFor = (error) => {
  if (error instanceof WorkerError) {
    crash(`The planner stopped (${error.error.type} error in ${error.error.where})`, error.error.message);
  } else if (error instanceof ContractError) {
    crash("A downloaded file breaks the data contract", error.message);
  } else {
    crash("The app stopped", failureText(error, String(error)));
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
  }
};

/**
 * A stalled download shows the watchdog message on the bar of the running operation.
 */
const onSlow = () => {
  if (progress.active !== null) {
    progress.active.slow();
  }
};

/**
 * The client of the terrain worker.
 * @returns {{init: (version: string, dem: string) => Promise<Record<string, never>>, window: (bbox: Box, within: WindowMeta | null) => Promise<DemWindow>, tile: (z: number, x: number, y: number) => Promise<ImageBitmap>, drape: (z: number, x: number, y: number) => Promise<import("./map.mjs").Drape>, drop: () => Promise<Record<string, never>>, design: (text: string) => Promise<import("./state.mjs").DesignSummary>}} its operations
 */
const createTerrainClient = () => {
  const worker = new Worker(new URL("terrain_worker.mjs", import.meta.url), { type: "module" });
  /**
   * @type {Map<number, {resolve: (result: unknown) => void, reject: (error: Error) => void}>}
   */
  const pending = new Map();
  const counter = { next: 1 };
  worker.addEventListener(
    "message",
    /**
     * One message of the terrain worker.
     * @param {MessageEvent<{progress: string, pct: number} | {slow: string} | {id: number, result: unknown} | {id: number, error: import("./rpc.mjs").WorkerFailure}>} event - the message
     * @throws {Error} when the reply answers no pending request
     */
    ({ data }) => {
      if ("progress" in data) {
        onProgress(data.progress, data.pct);
      } else if ("slow" in data) {
        onSlow();
      } else {
        const waiting = pending.get(data.id);
        if (waiting === undefined) {
          throw new Error(`the terrain worker answered the unknown request ${String(data.id)}`);
        }
        pending.delete(data.id);
        if ("error" in data) {
          waiting.reject(new WorkerError(data.error));
        } else {
          waiting.resolve(data.result);
        }
      }
    },
  );
  worker.addEventListener("error", (event) => {
    crash("The terrain worker stopped", event.message);
  });
  /**
   * One request of the terrain worker.
   * @template {keyof TerrainOps} O
   * @param {O} op - the operation
   * @param {TerrainOps[O]["args"]} args - its arguments
   * @returns {Promise<TerrainOps[O]["result"]>} its answer
   */
  const call = async (op, args) =>
    new Promise((resolve, reject) => {
      const id = counter.next;
      counter.next += 1;
      // The terrain worker answers each operation with the result of that operation.
      const settle =
        /**
         * @type {(result: unknown) => void}
         */
        (resolve);
      pending.set(id, { resolve: settle, reject });
      worker.postMessage({ id, op, args });
    });
  return {
    init: async (version, dem) => call("init", { version, dem }),
    window: async (bbox, within) => call("window", { bbox, within }),
    tile: async (z, x, y) => call("tile", { z, x, y }),
    drape: async (z, x, y) => call("drape", { z, x, y }),
    drop: async () => call("drop", {}),
    design: async (text) => call("design", { text }),
  };
};

const terrain = createTerrainClient();

/**
 * Whether two windows hold the same cells.
 * @param {WindowMeta} first - one window
 * @param {WindowMeta} second - the other window
 * @returns {boolean} true for the same cells
 */
const sameCells = (first, second) =>
  first.row0 === second.row0 && first.col0 === second.col0 && first.rows === second.rows && first.cols === second.cols;

/**
 * Load a DEM window, show it as terrain mesh and hand it to the planner as {meta, values}. The planner holds one window, and each new one holds the cells of the one before, so the window samples the given bbox and keeps the given cells; a window of the same cells leaves the mesh as it is.
 * @param {Box} bbox - the area the window must cover
 * @param {WindowMeta | null} within - the cells the window must keep, null for a fresh start
 * @returns {Promise<PlannerWindow>} the window for the planner
 */
const loadWindow = async (bbox, within) => {
  const win = await terrain.window(withinCoverage(bbox), within);
  if (loaded.planCells === null || !sameCells(loaded.planCells, win.meta)) {
    present(app.view, "the map").setTerrain(win.bounds);
  }
  loaded.planCells = win.meta;
  return {
    meta: { ...win.meta, alpinfans_version: present(app.version, "the data version").alpinfans_version },
    values: win.values,
  };
};

/**
 * Load a window that keeps the planner's cells while the work card shows its download.
 * @param {Box} bbox - the area the window must cover
 * @returns {Promise<PlannerWindow>} the window for the planner
 */
const loadWindowOnWorkCard = async (bbox) => {
  workCard.start(TERRAIN_STAGES);
  progress.active = workCard;
  try {
    return await loadWindow(bbox, loaded.planCells);
  } finally {
    workCard.finish();
    progress.active = null;
  }
};

/**
 * Terrain an action needs beyond the loaded window: inside a load or an extension their own bar shows the bytes, otherwise the work card does, so every download is visible and its watchdog message can appear.
 * @param {Box} bbox - the area the action needs
 * @returns {Promise<PlannerWindow>} the window for the planner
 */
const growTerrain = async (bbox) =>
  progress.active === null
    ? loadWindowOnWorkCard(pad(bbox, GROWTH_MARGIN_DEG))
    : loadWindow(pad(bbox, GROWTH_MARGIN_DEG), loaded.planCells);

const rpc = createRpc({
  worker: new Worker(new URL("worker.mjs", import.meta.url), { type: "module" }),
  onProgress,
  onSlow,
  onFatal: (message) => {
    crash("The planner stopped", message);
  },
  growTerrain,
});

// --- state and rendering ----------------------------------------------------------------------------------------

/**
 * Take a new planner state and drop every selection it no longer holds.
 * @param {State} state - the new state
 */
const setState = (state) => {
  if (app.state !== null && state.version !== app.state.version) {
    app.routes = null;
    app.routeEnds = [];
  }
  app.state = state;
  if (app.selectedId !== null && findObject(state, app.selectedId) === null) {
    app.selectedId = null;
    app.draft = null;
  }
  const ids = new Set(state.nodes.map((node) => node.id));
  for (const id of app.selectedNodes) {
    if (!ids.has(id)) {
      app.selectedNodes.delete(id);
    }
  }
  if (app.proposal >= state.proposals.length) {
    app.proposal = 0;
  }
  // The planner's loaded areas are the only record of what is loaded: an undone load forgets its areas and cells, so loading them again fetches and imports them.
  const areaIds = new Set(state.area_ids);
  loaded.areas = loaded.areas.filter((area) => areaIds.has(area.id));
  loaded.ids = new Set(state.area_ids.filter((id) => !id.startsWith(CELL_PREFIX)));
};

/**
 * The shown route, or null while none is planned.
 * @returns {Route | null} the route
 */
const currentRoute = () => {
  if (app.routes === null) {
    return null;
  }
  const [criterion] = itemAt(ROUTE_CRITERIA, app.routeCriterion);
  return lookup(lookup(app.routes, app.routeCap, "route cap"), criterion, "route criterion");
};

/**
 * @type {{sidebar: ReturnType<typeof createSidebar> | null, overlay: Overlay | null}}
 */
const ui = { sidebar: null, overlay: null };

/**
 * Draw the sidebar, the panel, the map and the overlay from the app state.
 */
const render = () => {
  present(ui.sidebar, "the sidebar").render(app.busy);
  const panel = requireElement(document, "#panel-body", HTMLElement);
  const content = panelContent(app, app.busy);
  panel.replaceChildren(...content);
  requireElement(document, "#panel", HTMLElement).hidden =
    content.length === 0 && requireElement(document, "#work", HTMLElement).hidden;
  const view = { selectedId: app.selectedId, selectedNodes: app.selectedNodes, currentProposal: app.proposal };
  const state = present(app.state, "the state");
  const map = present(app.view, "the map");
  map.render(state, view);
  present(ui.overlay, "the overlay").render(state, { ...view, route: currentRoute() });
  map.setSketch(app.sketch, app.mode !== null && LASSO_MODES.has(app.mode));
};

/**
 * Count one completed action on <body> for the end-to-end tests.
 */
const countDone = () => {
  progress.done += 1;
  document.body.dataset["done"] = String(progress.done);
};

/**
 * Every user action runs here: input is ignored while a request is in flight, map input waits until the map draws the result, the refusal of the previous action clears, and the done counter on <body> counts completed actions for the end-to-end tests.
 * @param {() => Promise<void> | undefined} work - the action
 */
async function act(work) {
  if (app.busy || app.drawing || isCrashed()) {
    return;
  }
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
  app.drawing = true;
  render();
  // Map input that arrives until the geometry sources show the action's result waits for them, so it picks what is drawn, never the features before.
  await present(app.view, "the map").settled();
  app.drawing = false;
  // Held input that starts the next action does so before this one counts as done, so a completed action never leaves input waiting unseen.
  replayInput();
  countDone();
}

/**
 * Hand the map input held while the map drew to the active mode, in order, until one of them starts an action; the rest waits for that action's result.
 */
function replayInput() {
  const held = heldInput.splice(0);
  for (const [position, input] of held.entries()) {
    if (app.busy || app.drawing || isCrashed()) {
      heldInput.push(...held.slice(position));
      return;
    }
    dispatchInput(input);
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
 * One planner request; a refusal leaves the state unchanged, names the reason in the panel and returns null.
 * @template {Method} M
 * @param {M} method - the planner method
 * @param {Arguments} args - its arguments
 * @param {Float32Array | null} buf - the terrain buffer
 * @returns {Promise<Replies[M] | null>} the reply, or null for a refusal
 * @throws {Error} when a changing request answers without a state
 */
async function request(method, args, buf) {
  const result = await rpc.call(method, args, buf);
  if (isRefused(result)) {
    app.message = refusalSentence(result.refused);
    return null;
  }
  if (!READ_ONLY_METHODS.has(method)) {
    if (!hasState(result)) {
      throw new Error(`${method} answered without a state`);
    }
    setState(result.state);
  }
  return result;
}

/**
 * One lasso request while the work card shows the planner's stages.
 * @param {LassoTool} method - the lasso tool
 * @param {LonLat[]} lasso - the closed lasso
 * @returns {Promise<Replies[LassoTool] | null>} the reply, or null for a refusal
 */
const lassoOnWorkCard = async (method, lasso) => {
  workCard.start(LASSO_STAGES[method]);
  progress.active = workCard;
  try {
    return await request(method, { lasso }, null);
  } finally {
    workCard.finish();
    progress.active = null;
  }
};

/**
 * A lasso tool (connect or extend), with the panel's progress bar driven by the planner's stages.
 * Only a new proposal set has a new tool: a refusal keeps the open proposals, and with them their tool.
 * @param {LassoTool} method - the lasso tool
 * @param {LonLat[]} lasso - the closed lasso
 * @returns {Promise<Replies[LassoTool] | null>} the reply, or null for a refusal
 */
async function lassoTool(method, lasso) {
  const reply = await lassoOnWorkCard(method, lasso);
  if (reply !== null) {
    app.proposalTool = method;
  }
  return reply;
}

/**
 * The name of a slope or lift of the state.
 * @param {string} id - the object id
 * @returns {string} its name
 */
function nameOf(id) {
  return present(findObject(present(app.state, "the state"), id), `the object ${id}`).obj.name;
}

// --- actions ----------------------------------------------------------------------------------------------------

/**
 * Enter a mode, or none, with a fresh sketch and no selection.
 * @param {Mode | null} mode - the mode
 */
const enterMode = (mode) => {
  app.mode = mode;
  app.sketch = [];
  app.routeEnds = [];
  app.routes = null;
  app.selectedNodes.clear();
  app.selectedId = null;
  app.draft = null;
  present(app.view, "the map").showAllNodes(mode === "nodes" || mode === "route");
};

/**
 * The terrain of a load: the resorts' bbox plus the initial margin, grown like any work beyond it to the whole line of every unassigned feature kept with them, so loading never needs a second window.
 * @param {Box} resorts - the resorts' bbox
 * @param {Area[]} cells - the clipped unassigned cells
 * @returns {Box} the window's area
 */
const loadBox = (resorts, cells) => {
  const kept = featuresBox(cells);
  return union([pad(resorts, WINDOW_MARGIN_DEG), ...(kept === null ? [] : [pad(kept, GROWTH_MARGIN_DEG)])]);
};

/**
 * The bytes of the small boot files move no bar: the boot stages are the runtime's.
 */
const ignoreBytes = () => {
  // The boot bar shows the runtime's stages.
};

/**
 * A cached dataset file of the boot.
 * @param {string} url - its URL
 * @returns {Promise<unknown>} the parsed JSON
 */
const fetchBootFile = async (url) =>
  cachedJson({ cache: present(loaded.cache, "the cache"), url, onBytes: ignoreBytes, onSlow });

/**
 * Every area or cell file at once, each checked whole before anything filters it, while one stage shows the real bytes of all of them.
 * @param {string[]} urls - the area or cell files
 * @param {"data" | "cells"} stage - the stage their download drives
 * @returns {Promise<Area[]>} the areas, in order
 */
const fetchAll = async (urls, stage) => {
  const bytes = stageBytes(urls.length, (pct) => {
    onProgress(stage, pct);
  });
  return Promise.all(
    urls.map(async (url, file) => {
      const data = await cachedJson({
        cache: present(loaded.cache, "the cache"),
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
  }
  loaded.lastDownload = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = loaded.lastDownload;
  link.download = "ski-resort-design.json";
  link.click();
};

/**
 * Every destructive action is confirmed first (deleting objects or nodes, cutting a connection, discarding all proposals); declining changes nothing. ↩️ Undo still reverts a confirmed one.
 * @param {string} question - the question
 * @returns {boolean} true when the user confirms
 */
const isConfirmed = (question) => confirm(question);

/**
 * Run a loading operation on the loading card.
 * @param {() => Promise<void>} work - the operation
 */
const onLoadCard = async (work) => {
  progress.active = loadCard;
  loadCard.start(LOAD_STAGES);
  try {
    await work();
  } finally {
    loadCard.finish();
    progress.active = null;
  }
};

/**
 * Load the areas of a chosen resort the design does not hold yet, with the unassigned cells they touch.
 * @param {IndexRow} row - the chosen resort
 * @throws {Error} when the planner refuses the load
 */
const loadAreas = async (row) => {
  const ids = areasToFetch(row, loaded.ids);
  const pinned = present(loaded.pinned, "the pinned revisions");
  const fresh = await fetchAll(
    ids.map((id) => areaUrl(pinned, indexIds(), id)),
    "data",
  );
  // The chosen resort is always recorded; the planner imports each source feature once, so one whose every feature came
  // with another loaded area adds no object twice.
  if (fresh.length === 0) {
    return;
  }
  const resorts = union([...loaded.areas, ...fresh].map((area) => bboxOf(area.bbox)));
  // Every touching cell, loaded before or not: only its features near the new resorts come with them.
  const keys = cellsTouching(
    present(app.unassigned, "the unassigned cells"),
    fresh.map((area) => bboxOf(area.bbox)),
  );
  const newBoxes = fresh.map((area) => bboxOf(area.bbox));
  const cells = clipCells(
    await fetchAll(
      keys.map((key) => cellUrl(pinned, key)),
      "cells",
    ),
    newBoxes,
    WINDOW_MARGIN_DEG,
  );
  const win = await loadWindow(loadBox(resorts, cells), loaded.planCells);
  const result = await app.request("load_areas", { areas: [...fresh, ...cells], dem_meta: win.meta }, win.values);
  if (result === null) {
    throw new Error("load_areas was refused");
  }
  loaded.areas.push(...fresh);
};

/**
 * The ids of the search index, the only resorts the app downloads.
 * @returns {Set<string>} the ids
 */
const indexIds = () => new Set(present(app.index, "the search index").map((row) => row[0]));

/**
 * Check a design file's summary before anything is downloaded for it: every resort must be one of the search index, and every node must lie inside the terrain coverage, so a file can neither reach another file or dataset nor ask for terrain beyond the DEM.
 * @param {import("./state.mjs").DesignSummary} summary - the design file's resorts and node positions
 * @throws {ContractError} when a resort is no resort of the index or a node lies outside the coverage
 */
const checkDesign = (summary) => {
  const ids = indexIds();
  const foreign = summary.resort_ids.filter((id) => !ids.has(id));
  const outside = summary.nodes.filter(
    ([lon, lat]) => !contains(COVERAGE, { west: lon, south: lat, east: lon, north: lat }),
  );
  const isSound = foreign.length === 0 && outside.length === 0;
  const isBroken = !isSound;
  if (isSound) {
    return;
  } else if (isBroken) {
    throw new ContractError(
      `the design file names resorts outside the search index ${JSON.stringify(foreign)} or nodes outside the terrain coverage ${JSON.stringify(outside)}`,
    );
  } else {
    throw new Error("unreachable: a design file is sound or not");
  }
};

/**
 * Load a design file: its resorts, their cells and the terrain of every node, then the design itself. The terrain worker parses the file, so a large one never blocks the page.
 * @param {string} text - the design file
 * @throws {Error} when the file breaks the contract or the planner refuses it
 */
const loadDesign = async (text) => {
  const summary = await terrain.design(text);
  checkDesign(summary);
  await onLoadCard(async () => {
    const pinned = present(loaded.pinned, "the pinned revisions");
    const ids = indexIds();
    const areas = await fetchAll(
      summary.resort_ids.map((id) => areaUrl(pinned, ids, id)),
      "data",
    );
    const resortBoxes = areas.map((area) => bboxOf(area.bbox));
    const nodes = summary.nodes.map(([lon, lat]) => ({ west: lon, south: lat, east: lon, north: lat }));
    const boxes = [...resortBoxes, ...nodes];
    /**
     * @type {{meta: PlannerWindow["meta"] | null, values: Float32Array | null}}
     */
    let dem = { meta: null, values: null };
    /**
     * @type {Area[]}
     */
    let cells = [];
    if (boxes.length > 0) {
      // The cells of the resorts, exactly as loading them did; the window also covers every node of the design.
      const keys = cellsTouching(present(app.unassigned, "the unassigned cells"), resortBoxes);
      cells = clipCells(
        await fetchAll(
          keys.map((key) => cellUrl(pinned, key)),
          "cells",
        ),
        resortBoxes,
        WINDOW_MARGIN_DEG,
      );
      // A loaded design starts its terrain afresh.
      dem = await loadWindow(loadBox(union(boxes), cells), null);
    } else {
      // A design without resorts or nodes holds no terrain, so the next window starts afresh too.
      loaded.planCells = null;
      // The terrain worker drops its window before the map asks it for the drape of the reloaded topo tiles.
      await terrain.drop();
      present(app.view, "the map").clearTerrain();
    }
    const args = { project_json: text, areas: [...areas, ...cells], dem_meta: dem.meta };
    const result = await app.request("load_project", args, dem.values);
    if (result === null) {
      throw new Error("load_project was refused");
    }
    loaded.areas = areas;
    enterMode(null);
    if (boxes.length > 0) {
      present(app.view, "the map").flyTo(union(boxes));
    }
  });
};

/**
 * Run an action without waiting for it; a failure inside it reaches the crash screen through act.
 * @param {() => Promise<void> | undefined} work - the action
 */
const run = (work) => {
  void app.act(work);
};

/**
 * Request with the selected nodes and clear the selection once the planner did it.
 * @param {"merge_nodes" | "delete_nodes"} method - the node request
 */
const nodesRequest = (method) => {
  run(async () => {
    if ((await app.request(method, { node_ids: [...app.selectedNodes] }, null)) !== null) {
      app.selectedNodes.clear();
    }
  });
};

/**
 * Discard proposals.
 * @param {string[]} ids - the proposals
 */
const discardProposals = (ids) => {
  run(async () => {
    await app.request("discard_proposals", { proposal_ids: ids }, null);
    app.proposal = Math.min(app.proposal, Math.max(present(app.state, "the state").proposals.length - 1, 0));
  });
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
      }
      const mode = name;
      run(() => {
        enterMode(app.mode === mode ? null : mode);
      });
    },
    liftButton: (name) => {
      if (!isLiftType(name)) {
        throw new Error(`unknown lift type ${name}`);
      }
      const type = name;
      const found = app.selectedId === null ? null : findObject(present(app.state, "the state"), app.selectedId);
      if (found !== null && found.kind === "lift" && found.obj.type !== type) {
        const liftId = found.obj.id;
        run(async () => {
          await app.request("change_lift_type", { lift_id: liftId, type }, null);
        });
        return;
      }
      run(() => {
        if (app.mode === "lift" && app.liftType === type) {
          enterMode(null);
        } else {
          enterMode("lift");
          app.liftType = type;
        }
      });
    },
    loadResort: (row) => {
      run(async () => {
        await onLoadCard(async () => loadAreas(row));
        present(app.view, "the map").flyTo(bboxOf(row[5]));
      });
    },
    loadProject: (file) => {
      run(async () => {
        await loadDesign(await file.text());
      });
    },
    undo: () => {
      run(async () => {
        await app.request("undo", {}, null);
      });
    },
    resetView: () => {
      run(() => {
        present(app.view, "the map").flyTo(
          loaded.areas.length > 0 ? union(loaded.areas.map((area) => bboxOf(area.bbox))) : COVERAGE,
        );
      });
    },
    save: () => {
      run(async () => {
        const result = await app.request("save", {}, null);
        if (result === null || typeof result.project_json !== "string") {
          throw new TypeError("save returned no project_json string");
        }
        download(result.project_json);
      });
    },
    close: () => {
      run(() => {
        app.selectedId = null;
        app.draft = null;
      });
    },
    startEdit: () => {
      run(() => {
        const id = present(app.selectedId, "the selected object");
        app.draft = newDraft(present(findObject(present(app.state, "the state"), id), `the object ${id}`));
      });
    },
    edit: (args) => {
      run(async () => {
        app.draft = null;
        await app.request("edit", args, null);
      });
    },
    deleteObject: (id) => {
      if (!isConfirmed(`Delete ${app.nameOf(id)}?`)) {
        return;
      }
      run(async () => {
        await app.request("delete_object", { object_id: id }, null);
      });
    },
    mergeNodes: () => {
      nodesRequest("merge_nodes");
    },
    deleteNodes: () => {
      if (
        !isConfirmed(
          app.selectedNodes.size === 1 ? "Delete this node?" : `Delete these ${app.selectedNodes.size} nodes?`,
        )
      ) {
        return;
      }
      nodesRequest("delete_nodes");
    },
    cut: () => {
      if (!isConfirmed("Cut the connection between these two nodes?")) {
        return;
      }
      run(async () => {
        const [first, second] = app.selectedNodes;
        if ((await app.request("cut_connection", { a: first, b: second }, null)) !== null) {
          app.selectedNodes.clear();
        }
      });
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
    proposalBrowse: (step) => {
      run(() => {
        const count = present(app.state, "the state").proposals.length;
        app.proposal = (app.proposal + step + count) % count;
      });
    },
    accept: (ids) => {
      run(async () => {
        await app.request("accept", { proposal_ids: ids }, null);
      });
    },
    discard: (ids) => {
      discardProposals(ids);
    },
    discardAll: (ids) => {
      if (!isConfirmed(`Discard all ${ids.length} proposals?`)) {
        return;
      }
      discardProposals(ids);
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
      const slope = lift === null ? slopeAt(app, event) : null;
      if (slope === null && lift === null) {
        return;
      }
      app.selectedId = lift === null ? slope : lift;
      app.draft = null;
    });
  },
  dblclick: () => {
    // A double-click outside every mode does nothing.
  },
};

/**
 * Hand one map input to the active mode.
 * @param {MapInput} input - the input
 */
function dispatchInput({ type, event }) {
  const mode = app.mode === null ? selectMode : MODES[app.mode];
  const handler = mode[type];
  if (handler !== undefined) {
    handler(app, event);
  }
}

/**
 * Route the map's mouse input to the active mode: ignored while a request is in flight, and held, in order, while the map draws the last action's result.
 * @param {MaplibreMap} map - the map
 */
const routeMapEvents = (map) => {
  for (const type of MAP_EVENTS) {
    map.on(type, (event) => {
      if (app.busy || isCrashed()) {
        return;
      }
      if (app.drawing) {
        heldInput.push({ type, event });
        return;
      }
      dispatchInput({ type, event });
    });
  }
};

// --- boot -------------------------------------------------------------------------------------------------------

/**
 * A terrain tile for the map; a failed one stops the app.
 * @param {number} z - zoom
 * @param {number} x - column
 * @param {number} y - row
 * @returns {Promise<ImageBitmap>} the tile
 */
const terrainTile = async (z, x, y) => {
  try {
    return await terrain.tile(z, x, y);
  } catch (error) {
    crashFor(error);
    throw error;
  }
};

/**
 * The drape of a topo tile on the current window; a failed one stops the app.
 * @param {number} z - zoom
 * @param {number} x - column
 * @param {number} y - row
 * @returns {Promise<import("./map.mjs").Drape>} the drape
 */
const topoDrape = async (z, x, y) => {
  try {
    return await terrain.drape(z, x, y);
  } catch (error) {
    crashFor(error);
    throw error;
  }
};

/**
 * The designer runs only as its own page: a static page cannot forbid other sites to frame it, so a framed one stops before it loads anything.
 * @throws {Error} when the page is shown inside a frame
 */
const requireOwnPage = () => {
  const isOwnPage = window.top === window.self;
  const isFramed = !isOwnPage;
  if (isOwnPage) {
    return;
  } else if (isFramed) {
    throw new Error("the designer runs only as its own page, never inside a frame of another page");
  } else {
    throw new Error("unreachable: a page is framed or not");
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
 * Boot the planner, the map, the cache and the search data, then wire the input.
 */
const boot = async () => {
  requireOwnPage();
  loadCard.start(BOOT_STAGES);
  const [{ pinned, version }, view] = await Promise.all([
    pinVersion(),
    createMap({ container: requireElement(document, "#map", HTMLElement), terrainTile, drape: topoDrape }),
  ]);
  loaded.pinned = pinned;
  app.version = version;
  app.view = view;
  ui.overlay = createOverlay(view.map);
  loaded.cache = await openCache(version.alpinfans_version);
  await evictStale(loaded.cache, pinned);
  await terrain.init(version.alpinfans_version, pinned.dem);
  const [index, unassigned] = await Promise.all([
    fetchBootFile(`${pinned.areas}index.json`),
    fetchBootFile(`${pinned.areas}unassigned.json`),
  ]);
  app.index = parseIndex(index);
  app.unassigned = parseCells(unassigned);
  // The planner names new objects after the places of the search index, so it boots with it.
  const first = await rpc.call("boot", { index: app.index }, null);
  if (!hasState(first)) {
    throw new Error("boot answered without a state");
  }
  setState(first.state);
  ui.sidebar = createSidebar(app);
  loadCard.finish();
  progress.active = null;
  render();
  await view.settled();
  // Map input starts once the first state is drawn, so it never picks against features not drawn yet.
  routeMapEvents(view.map);
  countDone();
};

try {
  await boot();
} catch (error) {
  crashFor(error);
}

// The end-to-end tests aim their real mouse input at worker-returned geometry through this read-only handle.
export { app };
