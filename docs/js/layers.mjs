/*
deck.gl layers for what hangs above the terrain: lift cables, pylons, proposal cables and the planned route, one wide translucent line floating above the pistes and lifts it traces, and the ski scene's landscape: its trees, rocks and bushes and the flat sheets of its lakes, with its forest floor draped by the map.
Positions carry the absolute heights the workers returned; nothing is snapped to the terrain.
deck's MapLibreOverlay draws them interleaved in MapLibre's own WebGL2 context, so they share the terrain's depth buffer and the terrain hides what lies behind it.
*/
import { ACCENT, INK, LIFT_COLOUR, shownHeight } from "./map.mjs";
import { itemAt, present, unreachable } from "./strict.mjs";
import { cross, dot, plus } from "./meshes.mjs";
import { ROUTE_FLOAT_M, ROUTE_MIN_PX, ROUTE_WIDTH_M } from "./planner.mjs";
import {
  CHANNEL_MAX,
  XYZ,
  distanceBetween,
  liftLine,
  nodeById,
  proposalLines,
  rgbOf,
  routeRgba,
  shownDesign,
} from "./state.mjs";
import { TREE_LOOK } from "./landscape.mjs";
import { MATERIAL } from "./skier.mjs";

/**
 * @typedef {import("./protocol.mjs").State} State
 * @typedef {import("./protocol.mjs").Route} Route
 * @typedef {import("./protocol.mjs").Lift} Lift
 * @typedef {import("./protocol.mjs").Pylon} Pylon
 * @typedef {import("./state.mjs").Rgb} Rgb
 * @typedef {import("./state.mjs").ProposalCable} ProposalCable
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
 * @property {readonly import("./state.mjs").StandIn[]} building - the builds still in the planner's queue, each drawn as a current proposal until the planner answers it, a lift it rebuilds instead of the lift and one it deletes not at all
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
    /** @type {readonly import("./state.mjs").StandIn[]} */
    building: [],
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
  const draw = (state, isNewState, { selectedId, currentProposal, route, building }) => {
    if (isNewState || building !== drawn.building) {
      drawn.state = state;
      drawn.building = building;
      // A lift a build in the planner's queue rebuilds, as another type or at a moved station, shows only as its stand-in until the planner has rebuilt it, and one it deletes no more.
      const design = shownDesign(state, building);
      const { lifts } = design;
      drawn.pylons = lifts.flatMap((l) => l.pylons);
      const nodes = nodeById(design);
      drawn.lines = lifts.map((lift) => ({
        lift,
        path: liftLine(lift, nodes),
      }));
      drawn.proposalLifts = proposalLines({
        state,
        currentProposal,
        building,
        colour: INK,
        heightAt: shownHeight(map),
      }).cables;
    } else if (!isNewState && building === drawn.building) {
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
        getPath: (/** @type {ProposalCable} */ d) => d.cable,
        getColor: (/** @type {ProposalCable} */ d) => {
          const isCurrent = d.k === currentProposal || d.k === null;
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
        const { state, selectedId, currentProposal, route, building } = drawn;
        draw(state, true, { selectedId, currentProposal, route, building });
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
    render(state, { selectedId, currentProposal, route, building }) {
      const isNewState = state !== drawn.state;
      const isUnchanged =
        !isNewState &&
        selectedId === drawn.selectedId &&
        currentProposal === drawn.currentProposal &&
        route === drawn.route &&
        building === drawn.building;
      if (isUnchanged) {
        // An unchanged selection draws nothing.
      } else if (!isUnchanged) {
        draw(state, isNewState, {
          selectedId,
          currentProposal,
          route,
          building,
        });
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

// CHOICE rendering: a rock of the ski scene, one unit across its foot and one high, a comic grey boulder of this many corners round its axis, each reaching out to a share of its foot's half width between this least and the whole, stepping round the corners by this stride so its outline is jagged, on rings at these heights at these shares of it, joined by flat triangular facets, and a snow cap fanned from its apex, this far east and north off its axis; seen from its middle at this height every facet faces out, and its foot runs on straight down this many of its heights into the ground, as a tower's plinth does, so no steep ground shows its foot; a bush, one unit across and one high, a low dome of two green cones, the upper from this height and this share across.
const ROCK = Object.freeze({
  sides: 7,
  jagLeast: 0.8,
  jagStride: 3,
  rings: Object.freeze([
    Object.freeze({ z: 0, share: 1 }),
    Object.freeze({ z: 0.42, share: 0.96 }),
    Object.freeze({ z: 0.8, share: 0.6 }),
  ]),
  apex: Object.freeze({ east: 0.07, north: -0.05 }),
  middle: 0.4,
  sinkHeights: 4,
  hex: Object.freeze({ side: "#8b8f94", top: "#eef2f5" }),
});
const BUSH = Object.freeze({
  upperFrom: 0.35,
  upperShare: 0.7,
  hex: Object.freeze({ lower: "#3f6b34", upper: "#4f7f40" }),
});

/**
 * The faces of a boulder round the upright axis: its plinth from below its foot up to it, its rings of jagged corners joined by flat triangles, and its cap fanned from its apex, each facet facing out from its middle.
 * @param {typeof ROCK} rock - the boulder
 * @returns {Face[]} the faces
 */
const boulderFaces = ({ sides, jagLeast, jagStride, rings, apex, middle, sinkHeights, hex }) => {
  const corner = (/** @type {number} */ k, /** @type {{z: number, share: number}} */ ring) => {
    const angle = (2 * Math.PI * k) / sides;
    const jag = 1 - ((1 - jagLeast) * ((k * jagStride) % sides)) / (sides - 1);
    const radius = HALF * ring.share * jag;
    return [radius * Math.cos(angle), radius * Math.sin(angle), ring.z];
  };
  /**
   * A flat facet of three points, wound and facing out from the boulder's middle.
   * @param {number[][]} points - its corners
   * @param {string} colour - its colour
   * @returns {Face} the facet
   */
  const facet = (points, colour) => {
    const [first, second, third] = /** @type {[number[], number[], number[]]} */ (points);
    const normal = unitOf(cross(plus(second, first, -1), plus(third, first, -1)));
    const centroid = plus(plus(first, second, 1), third, 1).map((value) => value / points.length);
    const isOut = dot(normal, plus(centroid, [0, 0, middle], -1)) > 0;
    if (isOut) {
      return { points, normal, hex: colour };
    } else if (!isOut) {
      return { points: points.toReversed(), normal: normal.map((value) => -value), hex: colour };
    } else {
      throw unreachable(isOut);
    }
  };
  const foot = itemAt(rings, 0);
  const stack = [{ z: -sinkHeights, share: foot.share }, ...rings];
  const bands = stack.slice(0, -1).flatMap((low, r) => {
    const high = itemAt(stack, r + 1);
    return Array.from({ length: sides }, (_unused, k) => [
      facet([corner(k, low), corner(k + 1, low), corner(k + 1, high)], hex.side),
      facet([corner(k, low), corner(k + 1, high), corner(k, high)], hex.side),
    ]).flat();
  });
  const top = itemAt(stack, -1);
  const cap = Array.from({ length: sides }, (_unused, k) =>
    facet([corner(k, top), corner(k + 1, top), [apex.east, apex.north, 1]], hex.top),
  );
  return [...bands, ...cap];
};

const ROCK_MESH = facesMesh(boulderFaces(ROCK));
const BUSH_MESH = facesMesh([
  ...coneFaces({ from: 0, to: 1, radius: HALF, hex: BUSH.hex.lower }),
  ...coneFaces({
    from: BUSH.upperFrom,
    to: 1,
    radius: HALF * BUSH.upperShare,
    hex: BUSH.hex.upper,
  }),
]);

/**
 * The deck layers of what the terrain worker stands on the landscape: its trees, rocks and bushes.
 * @param {import("./landscape.mjs").Scatter} scatter - the trees, rocks and bushes
 * @returns {LayersList} the layers
 */
const scatterLayers = ({ trees, rocks, bushes }) => [
  placedLayer("ski-trees", TREE_MESH, trees),
  placedLayer("ski-rocks", ROCK_MESH, rocks),
  placedLayer("ski-bushes", BUSH_MESH, bushes),
];
/** @type {import("./landscape.mjs").Scatter} */
const NO_SCATTER = Object.freeze({
  trees: NO_TREES,
  rocks: NO_TREES,
  bushes: NO_TREES,
});

// CHOICE rendering: the ski scene's lakes are open mountain water of this deep turquoise, as stylised games paint alpine lakes, taking the sky's light and the sun's like the scene's other meshes and a broad bright highlight where the sun's rays reflect off the water towards the camera, the glitter deck's per-pixel lighting draws natively; the GPU's depth bias keeps the sheet in front of its basin's floor just below it at every distance.
const LAKE = Object.freeze({
  hex: "#1d7fa8",
  ambient: 1,
  diffuse: 1,
  shininess: 24,
  specular: "#ffffff",
  depthBias: -1,
});
/** @type {import("./skier.mjs").Material} */
const LAKE_MATERIAL = Object.freeze({
  unlit: false,
  ambient: LAKE.ambient,
  diffuse: LAKE.diffuse,
  shininess: LAKE.shininess,
  specularColor: rgbOf(LAKE.specular),
});

/**
 * The layers of the scene's lakes: one mesh of every lake's sheet in lon, lat and height, none where no lake is drawn.
 * @param {Mesh} sheets - the sheets of the lakes' water
 * @returns {LayersList} the layers
 */
const lakeLayers = (sheets) =>
  [sheets]
    .filter(({ positions }) => positions.value.length > 0)
    .map(
      (mesh) =>
        new SimpleMeshLayer({
          id: "ski-lakes",
          mesh,
          data: [{}],
          // The mesh's positions are lon, lat and height themselves, as deck's terrain layer draws its own.
          _instanced: false,
          getPosition: () => [0, 0, 0],
          getColor: rgbOf(LAKE.hex),
          material: LAKE_MATERIAL,
          parameters: {
            depthBias: LAKE.depthBias,
            depthBiasSlopeScale: LAKE.depthBias,
          },
        }),
    );

/**
 * What an entry of the ski scene's landscape starts with: no trees and no lakes yet, nothing laid out or asked for; its layers are new on every call, since deck layers that were drawn and removed cannot be drawn again.
 * @returns {{scatter: LayersList, lakes: LayersList, isHeld: boolean, near: null, isAsking: boolean, isLaid: boolean}} its start
 */
const freshEntry = () => ({
  scatter: scatterLayers(NO_SCATTER),
  lakes: [],
  isHeld: false,
  near: null,
  isAsking: false,
  isLaid: false,
});

/**
 * The ski scene's landscape, which only the scene draws: on every entry the terrain worker downloads the landscape under the loaded terrain, whose water the planner shapes into lakes, then lays it out on the ground the terrain is graded with, the map lays the forest floor on the snow under a layer the scene names, the conifers stand on the mapped forest near the guest, beyond the planner's earthwork, every lift's lane and every lake, and each lake lies as one flat sheet of water at its level, as deck layers there from the scene's first frame on, empty until the worker has laid the landscape out. Leaving the scene removes all of it and the worker forgets it; every entry builds its layers anew, since deck layers that were drawn and removed cannot be drawn again.
 * @param {Pick<import("./map.mjs").MapView, "showSceneLandscape" | "hideSceneLandscape">} view - the map, which draws the forest floor's tiles from the landscape the worker holds
 * @param {{enter: () => Promise<import("./protocol.mjs").WaterCell[]>, lay: (layout: import("./landscape.mjs").Layout) => Promise<Mesh>, leave: () => Promise<unknown>, trees: (lon: number, lat: number) => Promise<import("./landscape.mjs").Scatter>, laid: () => void}} worker - the terrain worker's landscape: its download on entry with the water of its cells, its layout with every lift's lane, the snow cannons that stand and the planner's merge distance, and the sheets of the lakes' water, its exit and the trees, rocks and bushes near a point; and what is told once an entry's landscape is laid out, its first trees round the guest
 */
export const createSceneLandscape = (view, worker) => {
  /**
   * The scene's entries so far, so what was asked for a scene already left stands nowhere; the download of the entry's landscape, none before it; its trees' and its lakes' layers; whether the worker has laid the landscape out, where the trees were last asked for and whether an ask is under way.
   * @type {{entry: number, download: Promise<import("./protocol.mjs").WaterCell[]> | null, scatter: LayersList, lakes: LayersList, isHeld: boolean, near: import("./protocol.mjs").LonLatZ | null, isAsking: boolean, isLaid: boolean}}
   */
  const scene = { entry: 0, download: null, ...freshEntry() };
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
        scene.scatter = scatterLayers(trees);
        scene.isAsking = false;
        // The trees are asked for only once the worker has laid the landscape out, so the first trees complete the entry's landscape.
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
     * The water of the landscape under the loaded terrain, which the planner shapes into lakes: the scene's landscape downloads once per entry, before the scene's ground is graded.
     * @returns {Promise<import("./protocol.mjs").WaterCell[]>} the water of every cell
     */
    async water() {
      const isFresh = scene.download === null;
      if (isFresh) {
        scene.download = worker.enter();
      } else if (!isFresh) {
        // The entry's landscape downloads already.
      } else {
        throw unreachable(isFresh);
      }
      return present(scene.download, "the landscape's download");
    },
    /**
     * Enter the scene on its graded ground: lay the forest floor on the snow and lay the landscape out with every lift's lane, its trees and the sheets of its lakes.
     * @param {string} before - the scene's layer the forest floor lies under
     * @param {import("./landscape.mjs").Layout} layout - every lift's lane, where no tree stands, the snow cannons that stand, and the planner's merge distance
     */
    enter(before, layout) {
      scene.entry += 1;
      const entry = scene.entry;
      Object.assign(scene, freshEntry());
      view.showSceneLandscape(before);
      // A rejected answer reaches the crash screen as an unhandled rejection.
      void worker.lay(layout).then((sheets) => {
        const isCurrent = entry === scene.entry;
        if (isCurrent) {
          scene.lakes = lakeLayers(sheets);
          scene.isHeld = true;
        } else if (!isCurrent) {
          // The guest left the scene meanwhile, and the worker forgot the landscape on leaving.
        } else {
          throw unreachable(isCurrent);
        }
      });
    },
    /**
     * Leave the scene: remove its forest floor, trees and lakes, and let the worker forget them; the next entry downloads its landscape anew.
     */
    leave() {
      scene.entry += 1;
      scene.download = null;
      view.hideSceneLandscape();
      void worker.leave();
    },
    /**
     * Whether the worker has laid the entry's landscape out and its first trees stand.
     * @returns {boolean} true once they stand
     */
    isLaid: () => scene.isLaid,
    /**
     * The deck layers of the scene's trees and lakes, the same ones from frame to frame until new trees stand; the trees are asked for anew once the guest moved far enough.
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
      return [...scene.scatter, ...scene.lakes];
    },
  };
};

/**
 * The ski scene's landscape, as createSceneLandscape returns it.
 * @typedef {ReturnType<typeof createSceneLandscape>} SceneLandscape
 */
