/*
deck.gl layers for what hangs above the terrain: lift cables, pylons, proposal cables and the planned route, one wide translucent line floating above the pistes and lifts it traces.
Positions carry the absolute heights the worker returned; nothing is snapped to the terrain.
deck's MapLibreOverlay draws them interleaved in MapLibre's own WebGL2 context, so they share the terrain's depth buffer and the terrain hides what lies behind it.
*/
import { ACCENT, LIFT_COLOUR } from "./map.mjs";
import { itemAt, unreachable } from "./strict.mjs";
import { ROUTE_FLOAT_M, ROUTE_MIN_PX, ROUTE_WIDTH_M } from "./planner.mjs";
import { rgbOf, routeRgba } from "./state.mjs";

/**
 * @typedef {import("./protocol.mjs").State} State
 * @typedef {import("./protocol.mjs").Route} Route
 * @typedef {import("./protocol.mjs").Lift} Lift
 * @typedef {import("./protocol.mjs").Pylon} Pylon
 * @typedef {import("./state.mjs").Rgb} Rgb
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

const CABLE_PX = 3;
const SELECTED_CABLE_PX = 6;
const OPAQUE = 255;
const FADED = 110;
const DASH_PX = 3;
const PICK_RADIUS_PX = 6;
// A 3D pick carries longitude, latitude and height.
const XYZ = 3;
// A picked cable is hidden when the terrain under the picked pixel lies nearer the camera by more than this share of the cable's distance, the tolerance MapLibre's own occlusion test allows.
const OCCLUSION_SHARE = 0.01;

const LIFT = rgbOf(LIFT_COLOUR);
const ACCENT_RGB = rgbOf(ACCENT);
const PYLON = rgbOf("#4a5a52");

/**
 * The distance between two points of deck's common space.
 * @param {readonly number[]} from - one point
 * @param {readonly number[]} to - the other point
 */
const distance = (from, to) => Math.hypot(...from.map((value, axis) => value - itemAt(to, axis)));

/**
 * Whether the terrain hides a picked cable: deck picks without the terrain's depth, so the cable point under the picked pixel is compared with the terrain point MapLibre sees there.
 * @param {import("../vendor/maplibre-gl/maplibre-gl.mjs").Map} map - the map
 * @param {PickingInfo} info - the pick, unprojected in 3D
 * @returns {boolean} true when the terrain lies in front of the cable
 */
const isBehindTerrain = (map, info) => {
  const { coordinate, viewport, pixel } = info;
  if (coordinate === undefined || viewport === undefined || pixel === undefined) {
    throw new Error("a lift pick lacks its 3D point");
  } else if (coordinate.length !== XYZ) {
    throw new Error("a lift pick lacks its height");
  } else if (coordinate.length === XYZ) {
    const ground = map.unproject(pixel);
    const groundHeight = map.queryTerrainElevation(ground);
    if (groundHeight === null) {
      throw new Error("a lift was picked on a map without terrain");
    } else if (groundHeight !== null) {
      const camera = viewport.cameraPosition;
      const cable = distance(camera, viewport.projectPosition(coordinate));
      const terrain = distance(camera, viewport.projectPosition([ground.lng, ground.lat, groundHeight]));
      return terrain < cable * (1 - OCCLUSION_SHARE);
    } else {
      throw unreachable(groundHeight);
    }
  } else {
    throw new Error("unreachable: a lift pick has its height or not");
  }
};

/**
 * Add the deck layers to the map, drawn inside its WebGL context.
 * @param {import("../vendor/maplibre-gl/maplibre-gl.mjs").Map} map - the map
 * @param {(state: {isDragging: boolean}) => string} getCursor - the map's cursor, which deck sets on every pointer move
 */
export const createOverlay = (map, getCursor) => {
  const overlay = new MapLibreOverlay({ interleaved: true, layers: [], getCursor });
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

  /**
   * Draw the pylons, cables, proposal cables and route of a selection that changed.
   * @param {State} state - the planner state
   * @param {boolean} isNewState - whether the state differs from the drawn one
   * @param {OverlaySelection} selection - what is highlighted
   */
  const draw = (state, isNewState, { selectedId, currentProposal, route }) => {
    if (isNewState) {
      drawn.state = state;
      drawn.pylons = state.lifts.flatMap((l) => l.pylons);
      drawn.proposalLifts = state.proposals.flatMap((p, k) => p.lifts.map((l) => ({ l, k })));
    } else if (!isNewState) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    if (route !== drawn.route) {
      drawn.route = route;
      if (route === null) {
        drawn.routeData = [];
      } else if (typeof route === "object") {
        drawn.routeData = [route];
      } else {
        throw new Error("unreachable: a route is shown or not");
      }
    } else if (route === drawn.route) {
      // The other case leaves everything as it is.
    } else {
      throw new Error("unreachable: the condition holds or not");
    }
    drawn.selectedId = selectedId;
    drawn.currentProposal = currentProposal;
    /**
     * The colour and width of a lift's cable, highlighted while the lift is selected.
     * @param {Lift} lift - the lift
     * @returns {{colour: Rgb, width: number}} its style
     */
    const cableStyle = (lift) => {
      const isSelected = lift.id === selectedId;
      const isOther = !isSelected;
      if (isSelected) {
        return { colour: ACCENT_RGB, width: SELECTED_CABLE_PX };
      } else if (isOther) {
        return { colour: LIFT, width: CABLE_PX };
      } else {
        throw new Error("unreachable: a lift is selected or not");
      }
    };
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
          getColor: (/** @type {Lift} */ l) => cableStyle(l).colour,
          getWidth: (/** @type {Lift} */ l) => cableStyle(l).width,
          widthUnits: "pixels",
          antialiasing: true,
          pickable: true,
          updateTriggers: { getColor: selectedId, getWidth: selectedId },
        }),
        new PathLayer({
          id: "proposal-cables",
          data: drawn.proposalLifts,
          getPath: (/** @type {ProposalCable} */ d) => d.l.cable,
          getColor: (/** @type {ProposalCable} */ d) => {
            const isCurrent = d.k === currentProposal;
            const isOther = !isCurrent;
            if (isCurrent) {
              return [...LIFT, OPAQUE];
            } else if (isOther) {
              return [...LIFT, FADED];
            } else {
              throw new Error("unreachable: a proposal is the current one or not");
            }
          },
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
          getPath: (/** @type {Route} */ r) =>
            r.coords.map(
              ([lon, lat, z]) => /** @type {import("./protocol.mjs").LonLatZ} */ ([lon, lat, z + ROUTE_FLOAT_M]),
            ),
          getColor: (/** @type {Route} */ r) => [...routeRgba(r)],
          getWidth: ROUTE_WIDTH_M,
          widthUnits: "meters",
          widthMinPixels: ROUTE_MIN_PX,
          capRounded: true,
          antialiasing: true,
        }),
      ],
    });
  };

  return {
    /**
     * Draw the pylons, cables, proposal cables and route.
     * @param {State} state - the planner state
     * @param {OverlaySelection} selection - what is highlighted
     */
    render(state, { selectedId, currentProposal, route }) {
      const isNewState = state !== drawn.state;
      const isUnchanged =
        !isNewState &&
        selectedId === drawn.selectedId &&
        currentProposal === drawn.currentProposal &&
        route === drawn.route;
      if (isUnchanged) {
        // An unchanged selection draws nothing.
      } else if (!isUnchanged) {
        draw(state, isNewState, { selectedId, currentProposal, route });
      } else {
        throw new Error("unreachable: the drawn selection changed or not");
      }
    },
    /**
     * The visible lift under a screen point, or null; a cable the terrain hides is not under the point.
     * @param {{x: number, y: number}} point - the screen point
     * @returns {Promise<string | null>} the lift id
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
      } else if (drawn.state === null) {
        // The cables layer draws the drawn state's lifts, so the picked index names the lift.
        throw new Error("a lift was picked before any state was drawn");
      } else if (typeof drawn.state === "object") {
        return itemAt(drawn.state.lifts, info.index).id;
      } else {
        throw unreachable(drawn.state);
      }
    },
  };
};
