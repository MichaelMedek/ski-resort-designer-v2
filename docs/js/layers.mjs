/*
deck.gl layers for what hangs above the terrain: lift cables, pylons, proposal cables and the planned route.
Positions carry the absolute heights the worker returned; nothing is snapped to the terrain.
deck's MapLibreOverlay draws them interleaved in MapLibre's own WebGL2 context, so they share the terrain's depth buffer and the terrain hides what lies behind it.
*/
import { LIFT_COLOUR } from "./map.mjs";
import { itemAt } from "./strict.mjs";

/**
 * @typedef {import("./protocol.mjs").State} State
 * @typedef {import("./protocol.mjs").Route} Route
 * @typedef {import("./protocol.mjs").Lift} Lift
 * @typedef {import("./protocol.mjs").Pylon} Pylon
 * @typedef {[number, number, number]} Rgb
 * @typedef {{l: import("./protocol.mjs").ProposalLift, k: number}} ProposalCable
 * @typedef {NonNullable<ReturnType<InstanceType<typeof deck.MapLibreOverlay>["pickObject"]>>} PickingInfo
 */
/**
 * What the overlay highlights: the selected lift, the current proposal and the planned route.
 * @typedef {object} OverlaySelection
 * @property {string | null} selectedId - the selected slope or lift
 * @property {number} currentProposal - the index of the current proposal
 * @property {Route | null} route - the planned route, null while none is shown
 */
/**
 * The overlay's drawing and picking operations, as createOverlay returns them.
 * @typedef {ReturnType<typeof createOverlay>} Overlay
 */

const { MapLibreOverlay, PathLayer, LineLayer, PathStyleExtension } = deck;

// Where the red, green and blue channels sit in a #rrggbb colour.
const RED_AT = 1;
const GREEN_AT = 3;
const BLUE_AT = 5;
const HEX = 16;
const CABLE_PX = 3;
const SELECTED_CABLE_PX = 6;
const OPAQUE = 255;
const FADED = 110;
const ROUTE_ALPHA = 230;
const DASH_PX = 3;
const PICK_RADIUS_PX = 6;
// A 3D pick carries longitude, latitude and height.
const XYZ = 3;
// A picked cable is hidden when the terrain under the picked pixel lies nearer the camera by more than this share of the cable's distance, the tolerance MapLibre's own occlusion test allows.
const OCCLUSION_SHARE = 0.01;

/**
 * The channels of a #rrggbb colour.
 * @param {string} hex - the colour
 * @returns {Rgb} its red, green and blue
 */
const rgb = (hex) => {
  /**
   * One channel.
   * @param {number} at - where it starts in the string
   * @returns {number} its value
   */
  const channel = (at) => Number.parseInt(hex.slice(at, at + 2), HEX);
  return [channel(RED_AT), channel(GREEN_AT), channel(BLUE_AT)];
};
const LIFT = rgb(LIFT_COLOUR);
const ACCENT = rgb("#116149");
const PYLON = rgb("#4a5a52");

/**
 * The distance between two points of deck's common space.
 * @param {readonly number[]} from - one point
 * @param {readonly number[]} to - the other point
 * @returns {number} the distance
 */
const distance = (from, to) => Math.hypot(...from.map((value, axis) => value - itemAt(to, axis)));

/**
 * Whether the terrain hides a picked cable: deck picks without the terrain's depth, so the cable point under the picked pixel is compared with the terrain point MapLibre sees there.
 * @param {import("../vendor/maplibre-gl/maplibre-gl.mjs").Map} map - the map
 * @param {PickingInfo} info - the pick, unprojected in 3D
 * @returns {boolean} true when the terrain lies in front of the cable
 * @throws {Error} when the pick lacks its 3D point or the map has no terrain
 */
const isBehindTerrain = (map, info) => {
  const { coordinate, viewport, pixel } = info;
  if (coordinate === undefined || viewport === undefined || pixel === undefined) {
    throw new Error("a lift pick lacks its 3D point");
  }
  if (coordinate.length !== XYZ) {
    throw new Error("a lift pick lacks its height");
  }
  const ground = map.unproject(pixel);
  const groundHeight = map.queryTerrainElevation(ground);
  if (groundHeight === null) {
    throw new Error("a lift was picked on a map without terrain");
  }
  const camera = viewport.cameraPosition;
  const cable = distance(camera, viewport.projectPosition(coordinate));
  const terrain = distance(camera, viewport.projectPosition([ground.lng, ground.lat, groundHeight]));
  return terrain < cable * (1 - OCCLUSION_SHARE);
};

/**
 * Add the deck layers to the map, drawn inside its WebGL context.
 * @param {import("../vendor/maplibre-gl/maplibre-gl.mjs").Map} map - the map
 */
export const createOverlay = (map) => {
  const overlay = new MapLibreOverlay({ interleaved: true, layers: [] });
  map.addControl(overlay);
  const dashed = new PathStyleExtension({ dash: true });
  const drawn = {
    /** @type {State | null} */
    state: null,
    /** @type {string | null} */
    selectedId: null,
    currentProposal: 0,
    /** @type {Route | null} */
    route: null,
    /** @type {Route[]} */
    routeData: [],
    /** @type {Pylon[]} */
    pylons: [],
    /** @type {ProposalCable[]} */
    proposalLifts: [],
  };

  return {
    /**
     * Draw the pylons, cables, proposal cables and route.
     * @param {State} state - the planner state
     * @param {OverlaySelection} selection - what is highlighted
     */
    render(state, { selectedId, currentProposal, route }) {
      const isNewState = state !== drawn.state;
      if (
        !isNewState &&
        selectedId === drawn.selectedId &&
        currentProposal === drawn.currentProposal &&
        route === drawn.route
      ) {
        return;
      }
      if (isNewState) {
        drawn.state = state;
        drawn.pylons = state.lifts.flatMap((l) => l.pylons);
        drawn.proposalLifts = state.proposals.flatMap((p, k) => p.lifts.map((l) => ({ l, k })));
      }
      if (route !== drawn.route) {
        drawn.route = route;
        drawn.routeData = route === null ? [] : [route];
      }
      drawn.selectedId = selectedId;
      drawn.currentProposal = currentProposal;
      overlay.setProps({
        layers: [
          new LineLayer({
            id: "pylons",
            data: drawn.pylons,
            getSourcePosition: (/** @type {Pylon} */ p) => [p[0], p[1], p[2]],
            getTargetPosition: (/** @type {Pylon} */ p) => [p[0], p[1], p[3]],
            getColor: PYLON,
            getWidth: 2,
            antialiasing: true,
          }),
          new PathLayer({
            id: "cables",
            data: state.lifts,
            getPath: (/** @type {Lift} */ l) => l.cable,
            getColor: (/** @type {Lift} */ l) => (l.id === selectedId ? ACCENT : LIFT),
            getWidth: (/** @type {Lift} */ l) => (l.id === selectedId ? SELECTED_CABLE_PX : CABLE_PX),
            widthUnits: "pixels",
            antialiasing: true,
            pickable: true,
            updateTriggers: { getColor: selectedId, getWidth: selectedId },
          }),
          new PathLayer({
            id: "proposal-cables",
            data: drawn.proposalLifts,
            getPath: (/** @type {ProposalCable} */ d) => d.l.cable,
            getColor: (/** @type {ProposalCable} */ d) => [...LIFT, d.k === currentProposal ? OPAQUE : FADED],
            getWidth: 3,
            widthUnits: "pixels",
            antialiasing: true,
            getDashArray: [DASH_PX, 2],
            extensions: [dashed],
            updateTriggers: { getColor: currentProposal },
          }),
          new PathLayer({
            id: "route",
            data: drawn.routeData,
            getPath: (/** @type {Route} */ r) => r.coords,
            getColor: [...ACCENT, ROUTE_ALPHA],
            getWidth: 7,
            widthUnits: "pixels",
            antialiasing: true,
          }),
        ],
      });
    },
    /**
     * The visible lift under a screen point, or null; a cable the terrain hides is not under the point.
     * @param {{x: number, y: number}} point - the screen point
     * @returns {Promise<string | null>} the lift id
     * @throws {Error} when a lift is picked before any state was drawn
     */
    async pickLift(point) {
      // The pick reads the frame the map draws next, so the layers of the last render and the terrain's depth are current.
      const rendered = new Promise((resolve) => {
        map.once("render", resolve);
      });
      map.triggerRepaint();
      await rendered;
      const info = overlay.pickObject({
        x: point.x,
        y: point.y,
        radius: PICK_RADIUS_PX,
        layerIds: ["cables"],
        unproject3D: true,
      });
      if (info === null || isBehindTerrain(map, info)) {
        return null;
      }
      // The cables layer draws the drawn state's lifts, so the picked index names the lift.
      if (drawn.state === null) {
        throw new Error("a lift was picked before any state was drawn");
      }
      return itemAt(drawn.state.lifts, info.index).id;
    },
  };
};
