/*
deck.gl layers for what hangs above the terrain: lift cables, pylons, proposal cables and the planned route, one wide translucent line floating above the pistes and lifts it traces, and the ski scene's landscape: its trees, with its forests and lakes draped by the map.
Positions carry the absolute heights the workers returned; nothing is snapped to the terrain.
deck's MapLibreOverlay draws them interleaved in MapLibre's own WebGL2 context, so they share the terrain's depth buffer and the terrain hides what lies behind it.
*/
import { ACCENT, LIFT_COLOUR } from "./map.mjs";
import { itemAt, unreachable } from "./strict.mjs";
import { ROUTE_FLOAT_M, ROUTE_MIN_PX, ROUTE_WIDTH_M } from "./planner.mjs";
import { CHANNEL_MAX, XYZ, liftLine, nodeById, rgbOf, routeRgba } from "./state.mjs";
import { TREE_LOOK } from "./landscape.mjs";
import { MATERIAL } from "./skier.mjs";
import { distanceBetween } from "./ski.mjs";

/**
 * @typedef {import("./protocol.mjs").State} State
 * @typedef {import("./protocol.mjs").Route} Route
 * @typedef {import("./protocol.mjs").Lift} Lift
 * @typedef {import("./protocol.mjs").Pylon} Pylon
 * @typedef {import("./state.mjs").Rgb} Rgb
 * @typedef {{l: import("./protocol.mjs").ProposalLift, k: number}} ProposalCable
 * @typedef {{lift: Lift, path: import("./protocol.mjs").LonLatZ[]}} LiftLine
 * @typedef {NonNullable<ReturnType<InstanceType<typeof deck.MapLibreOverlay>["pickObject"]>>} PickingInfo
 * @typedef {import("./landscape.mjs").Placed} Placed
 * @typedef {import("./meshes.mjs").Mesh} Mesh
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
/**
 * The deck layers an overlay draws.
 * @typedef {NonNullable<NonNullable<ConstructorParameters<typeof deck.MapLibreOverlay>[0]>["layers"]>} LayersList
 */
/**
 * The deck effects an overlay draws its layers with, such as the ski simulator's sun.
 * @typedef {NonNullable<NonNullable<ConstructorParameters<typeof deck.MapLibreOverlay>[0]>["effects"]>} Effects
 */

const { MapLibreOverlay, PathLayer, LineLayer, PathStyleExtension, SimpleMeshLayer } = deck;

const CABLE_PX = 3;
const SELECTED_CABLE_PX = 6;
const FADED = 110;
const DASH_PX = 3;
const PICK_RADIUS_PX = 6;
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
 * The layers the overlay shows: the ski simulator's while it runs, which draws its own cables and pylons, else the overlay's own.
 * @param {{base: LayersList, extra: LayersList}} drawn - the overlay's own layers and the simulator's
 * @returns {LayersList} the layers
 */
const shown = ({ base, extra }) => {
  const isSkiing = extra.length > 0;
  if (isSkiing) {
    return extra;
  } else if (!isSkiing) {
    return base;
  } else {
    throw new Error("unreachable: the simulator runs or not");
  }
};

/**
 * Add the deck layers to the map, drawn inside its WebGL context.
 * @param {import("../vendor/maplibre-gl/maplibre-gl.mjs").Map} map - the map
 * @param {(state: {isDragging: boolean}) => string} getCursor - the map's cursor, which deck sets on every pointer move
 */
export const createOverlay = (map, getCursor) => {
  const overlay = new MapLibreOverlay({
    interleaved: true,
    layers: [],
    getCursor,
  });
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
    /** @type {LiftLine[]} */
    lines: [],
    /** @type {ProposalCable[]} */
    proposalLifts: [],
    /** @type {LayersList} */
    base: [],
    /** @type {LayersList} */
    extra: [],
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
      const nodes = nodeById(state);
      drawn.lines = state.lifts.map((lift) => ({ lift, path: liftLine(lift, nodes) }));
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
    drawn.base = [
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
        data: drawn.lines,
        getPath: (/** @type {LiftLine} */ line) => line.path,
        getColor: (/** @type {LiftLine} */ line) => cableStyle(line.lift).colour,
        getWidth: (/** @type {LiftLine} */ line) => cableStyle(line.lift).width,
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
            return [...LIFT, CHANNEL_MAX];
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
    ];
    overlay.setProps({ layers: shown(drawn) });
  };

  return {
    /**
     * Draw the ski simulator's layers under its effects instead of the overlay's own while it runs, none and no effects to show the overlay's own again under deck's own light.
     * @param {LayersList} layers - the simulator's deck layers
     * @param {Effects} effects - the simulator's effects
     */
    setExtra(layers, effects) {
      const isLeaving = drawn.extra.length > 0 && layers.length === 0;
      drawn.extra = layers;
      overlay.setProps({ effects });
      if (isLeaving && drawn.state !== null) {
        // Deck layers that were removed cannot be drawn again, so the overlay's own are built anew.
        const { state, selectedId, currentProposal, route } = drawn;
        draw(state, true, { selectedId, currentProposal, route });
      } else if (!isLeaving || drawn.state === null) {
        overlay.setProps({ layers: shown(drawn) });
      } else {
        throw new Error("unreachable: the simulator is left or not");
      }
    },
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
        // The cables layer draws the drawn state's lift lines, so the picked index names the lift.
        throw new Error("a lift was picked before any state was drawn");
      } else if (typeof drawn.state === "object") {
        return itemAt(drawn.lines, info.index).lift.id;
      } else {
        throw unreachable(drawn.state);
      }
    },
  };
};

// --- the ski scene's landscape ------------------------------------------------------------------------------------

// Half a unit: a conifer's crown is one unit across.
const HALF = 0.5;
// deck's model matrix of a mesh per item: three columns of three, then an offset of three.
const MATRIX_SIZE = 12;
// Each face keeps its own colour, as the scene's own meshes do.
const WHITE = rgbOf("#ffffff");

/**
 * A flat face of a mesh: a convex polygon, its outward normal and its colour.
 * @typedef {{points: number[][], normal: number[], hex: string}} Face
 */

/**
 * A mesh of flat faces, each a fan of triangles from its first point.
 * @param {readonly Face[]} faces - the faces
 * @returns {Mesh} the mesh
 */
const facesMesh = (faces) => {
  const corners = faces.flatMap(({ points, normal, hex }) => {
    const rgb = rgbOf(hex).map((channel) => channel / CHANNEL_MAX);
    return points
      .slice(1, -1)
      .flatMap((point, k) => [itemAt(points, 0), point, itemAt(points, k + 2)])
      .map((point) => ({ point, normal, rgb }));
  });
  return {
    positions: {
      value: new Float32Array(corners.flatMap(({ point }) => point)),
      size: XYZ,
    },
    normals: {
      value: new Float32Array(corners.flatMap(({ normal }) => normal)),
      size: XYZ,
    },
    colors: {
      value: new Float32Array(corners.flatMap(({ rgb }) => rgb)),
      size: XYZ,
    },
  };
};

/**
 * A vector of unit length.
 * @param {number[]} vector - the vector
 * @returns {number[]} its direction
 */
const unitOf = (vector) => vector.map((value) => value / Math.hypot(...vector));

/**
 * A mesh layer of placed meshes in deck's binary form, each at its base under its own model matrix.
 * @param {string} id - the layer id
 * @param {Mesh} mesh - the mesh
 * @param {Placed} placed - where each one stands
 * @returns {LayersList[number]} the layer
 */
const placedLayer = (id, mesh, placed) =>
  new SimpleMeshLayer({
    id,
    mesh,
    data: {
      length: placed.count,
      attributes: {
        getPosition: { value: placed.at, size: XYZ },
        instanceModelMatrix: { value: placed.matrix, size: MATRIX_SIZE },
      },
    },
    getColor: WHITE,
    // Lit as the scene's own plain meshes are, under its sun.
    material: MATERIAL.plain,
  });

// CHOICE rendering: a conifer of the ski scene, one unit across its crown and one tall from its foot in the ground: a brown trunk this share of its crown across up to this share of its height, a lower cone from this height to that and an upper cone of this share of the lower's radius from that height to the top, in two dark greens, each cone this many sides round.
const TREE = Object.freeze({
  trunkHalf: 0.04,
  trunkTop: 0.3,
  lowerFrom: 0.2,
  lowerTo: 0.75,
  upperFrom: 0.5,
  upperShare: 0.7,
  sides: 8,
  hex: Object.freeze({ trunk: "#5b4636", lower: "#2c4733", upper: "#36553f" }),
});

/**
 * The sloping faces of a cone round the upright axis, each a triangle with its outward normal.
 * @param {{from: number, to: number, radius: number, hex: string}} cone - its base height, apex height, base radius and colour
 * @returns {Face[]} the faces
 */
const coneFaces = ({ from, to, radius, hex }) =>
  Array.from({ length: TREE.sides }, (_unused, k) => {
    const [a, b] = [k, k + 1].map((side) => (2 * Math.PI * side) / TREE.sides);
    const middle = (Number(a) + Number(b)) / 2;
    const rise = radius / (to - from);
    return {
      points: [
        [radius * Math.cos(Number(a)), radius * Math.sin(Number(a)), from],
        [radius * Math.cos(Number(b)), radius * Math.sin(Number(b)), from],
        [0, 0, to],
      ],
      normal: unitOf([Math.cos(middle), Math.sin(middle), rise]),
      hex,
    };
  });

/**
 * The upright faces of a box round the upright axis, from one height to another.
 * @param {{half: number, from: number, to: number, hex: string}} box - its half side, heights and colour
 * @returns {Face[]} the faces
 */
const boxSides = ({ half, from, to, hex }) =>
  [
    [1, 0],
    [0, 1],
    [-1, 0],
    [0, -1],
  ].map(([x, y]) => {
    const [across, along] = [Number(x), Number(y)];
    return {
      points: [
        [half * (across - along), half * (along + across), from],
        [half * (across + along), half * (along - across), from],
        [half * (across + along), half * (along - across), to],
        [half * (across - along), half * (along + across), to],
      ],
      normal: [across, along, 0],
      hex,
    };
  });

// A conifer: its trunk and its two cones of crown.
const TREE_MESH = facesMesh([
  ...boxSides({
    half: TREE.trunkHalf,
    from: 0,
    to: TREE.trunkTop,
    hex: TREE.hex.trunk,
  }),
  ...coneFaces({
    from: TREE.lowerFrom,
    to: TREE.lowerTo,
    radius: HALF,
    hex: TREE.hex.lower,
  }),
  ...coneFaces({
    from: TREE.upperFrom,
    to: 1,
    radius: HALF * TREE.upperShare,
    hex: TREE.hex.upper,
  }),
]);
/** @type {Placed} */
const NO_TREES = Object.freeze({
  count: 0,
  at: new Float64Array(0),
  matrix: new Float32Array(0),
});

/**
 * The ski scene's landscape, which only the scene draws: on every entry the terrain worker downloads the landscape under the loaded terrain and holds it with its clearings, the map lays its forests and lakes on the snow under a layer the scene names and its conifers stand on the mapped forest near the guest, beyond the planner's earthwork and every lift's lane, as one deck layer there from the scene's first frame on, empty until the worker holds the landscape. Leaving the scene removes all of it and the worker forgets it; every entry builds its layer anew, since deck layers that were drawn and removed cannot be drawn again.
 * @param {Pick<import("./map.mjs").MapView, "showSceneLandscape" | "redrawLandscape" | "hideSceneLandscape">} view - the map, which draws the landscape's tiles anew once the worker holds it
 * @param {{enter: (lanes: readonly import("./landscape.mjs").Lane[]) => Promise<unknown>, leave: () => Promise<unknown>, trees: (lon: number, lat: number) => Promise<Placed>, laid: () => void}} worker - the terrain worker's landscape: its download on entry, held with every lift's lane, its exit, and the trees near a point; and what is told once an entry's landscape is laid out, its first trees round the guest
 */
export const createSceneLandscape = (view, worker) => {
  /**
   * The scene's entries so far, so what was asked for a scene already left stands nowhere; its trees' layer; whether the worker holds the landscape, where the trees were last asked for and whether an ask is under way.
   * @type {{entry: number, trees: LayersList[number], isHeld: boolean, near: import("./protocol.mjs").LonLatZ | null, isAsking: boolean, isLaid: boolean}}
   */
  const scene = {
    entry: 0,
    trees: placedLayer("ski-trees", TREE_MESH, NO_TREES),
    isHeld: false,
    near: null,
    isAsking: false,
    isLaid: false,
  };
  /**
   * Tell once per entry that its landscape is laid out.
   */
  const tellLaid = () => {
    const isFirst = !scene.isLaid;
    scene.isLaid = true;
    if (isFirst) {
      worker.laid();
    } else if (!isFirst) {
      // The entry's landscape was told laid out already.
    } else {
      throw unreachable(isFirst);
    }
  };
  /**
   * Ask the worker for the trees near the guest, once it moved far enough from where they were last asked for.
   * @param {import("./protocol.mjs").LonLatZ} at - the guest
   */
  const askTrees = (at) => {
    const entry = scene.entry;
    scene.near = at;
    scene.isAsking = true;
    // A rejected answer reaches the crash screen as an unhandled rejection.
    void worker.trees(at[0], at[1]).then((trees) => {
      const isCurrent = entry === scene.entry;
      if (isCurrent) {
        scene.trees = placedLayer("ski-trees", TREE_MESH, trees);
        scene.isAsking = false;
        // The trees are asked for only once the worker holds the landscape, so the first trees complete the entry's landscape.
        tellLaid();
      } else if (!isCurrent) {
        // The guest left the scene meanwhile, so these trees stand nowhere.
      } else {
        throw unreachable(isCurrent);
      }
    });
  };
  return {
    /**
     * Enter the scene: download the landscape, held with every lift's lane, and lay its forests and lakes on the snow.
     * @param {string} before - the scene's layer the forests and lakes lie under
     * @param {readonly import("./landscape.mjs").Lane[]} lanes - every lift's lane, where no tree stands
     */
    enter(before, lanes) {
      scene.entry += 1;
      const entry = scene.entry;
      Object.assign(scene, {
        trees: placedLayer("ski-trees", TREE_MESH, NO_TREES),
        isHeld: false,
        near: null,
        isAsking: false,
        isLaid: false,
      });
      view.showSceneLandscape(before);
      // A rejected answer reaches the crash screen as an unhandled rejection.
      void worker.enter(lanes).then(() => {
        const isCurrent = entry === scene.entry;
        if (isCurrent) {
          scene.isHeld = true;
          view.redrawLandscape();
        } else if (!isCurrent) {
          // The guest left the scene meanwhile, and the worker forgot the landscape on leaving.
        } else {
          throw unreachable(isCurrent);
        }
      });
    },
    /**
     * Leave the scene: remove its forests, lakes and trees, and let the worker forget them.
     */
    leave() {
      scene.entry += 1;
      view.hideSceneLandscape();
      void worker.leave();
    },
    /**
     * The deck layer of the scene's trees, the same one from frame to frame until new trees stand; the trees are asked for anew once the guest moved far enough.
     * @param {import("./ski.mjs").Along | null} where - the guest, null for none
     * @returns {LayersList} the layers
     */
    layers(where) {
      const { near } = scene;
      const isDue =
        where !== null &&
        scene.isHeld &&
        !scene.isAsking &&
        (near === null || distanceBetween(near, where.at) > TREE_LOOK.refreshM);
      if (isDue) {
        askTrees(where.at);
      } else if (!isDue) {
        // The trees near the guest stand already, or are on their way.
      } else {
        throw unreachable(isDue);
      }
      return [scene.trees];
    },
  };
};

/**
 * The ski scene's landscape, as createSceneLandscape returns it.
 * @typedef {ReturnType<typeof createSceneLandscape>} SceneLandscape
 */
