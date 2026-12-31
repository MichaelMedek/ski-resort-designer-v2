/*
The ski simulator's run loop: a guest in third person skis anywhere on the loaded terrain as the player steers and rides the lifts it chooses to board, among piste poles, moving carriers and the planner's signs.
It animates what the planner returned and plans nothing: the guest skis by the planner's glide constants, and every carrier moves along the planner's ropes.
*/
import {
  CORDUROY,
  MOST_BOARDINGS,
  QUARTER_TURN_DEG,
  alightingOf,
  beltOf,
  boardAt,
  cannonSitesOf,
  carrierAt,
  carrierPlacesNear,
  clearSight,
  corduroyMesh,
  countdownOf,
  drawnLine,
  fallOn,
  flyOn,
  liftOffSpeed,
  gradeAt,
  hasArrived,
  laneOf,
  headingOf,
  housingFit,
  isHoodedType,
  lipMesh,
  moved,
  offersNear,
  passedThrough,
  pisteEdges,
  pisteSurfaces,
  footingPadsOf,
  plinthTopOf,
  poleOnSnow,
  polesOf,
  pylonsOf,
  ribbonOf,
  ribbonTop,
  guestPose,
  hangOf,
  ridePlace,
  riderAt,
  ropesOf,
  runAt,
  sideways,
  skiLift,
  skiOn,
  stationPoint,
  stationBox,
  stationsOf,
  trackLines,
  UNASKED,
  turn,
  twoWay,
  wheelHeadingAt,
  KMH_PER_M_S,
} from "./ski.mjs";
import {
  BULL_WHEEL_MESH,
  CANNON_MESH,
  COLUMN_MESH,
  HANGER_BOX_BELOW_M,
  HOOD,
  HOOD_PILLAR_MESH,
  LATTICE_DROP_M,
  LIFT_LOOK,
  PAD_MESH,
  PAD_M,
  PLATE_POLE_MESH,
  PLINTH_MESH,
  PORTAL_MESH,
  ROPE_HEX,
  SEATED_MESH,
  SEAT_M,
  SIGNPOST_M,
  SIGN_ROWS,
  SKIER_CARRY_MESH,
  SKIER_CARVE_MESH,
  SKIER_MESH,
  SKIER_WEDGE_MESH,
  SKIS_MESH,
  SKIS_WEDGE_MESH,
  TERMINAL_GAUGE_M,
  TOW_BARS,
  TOW_CORD,
  TOW_HEAD_MESH,
  chairOf,
  dot,
  hallOf,
  hallSaddlesOf,
  hoodOf,
  latticeBodyOf,
  latticeHeadOf,
  meshRoom,
  nameFacesOf,
  nameMesh,
  plus,
  signpostMesh,
  silhouetteOf,
  towerHeadOf,
  TRAM_WAIT_BEHIND_M,
} from "./meshes.mjs";
import {
  CHANNEL_MAX,
  MS_PER_S,
  RAD_PER_DEG,
  assertHintWords,
  distanceBetween,
  fmtDuration,
  fmtM,
  metresBetween,
  ramp,
  rgbOf,
  ribbonWidth,
} from "./state.mjs";
import { COLOUR_HEX, ELEVATION_EMOJI, LIFT_EMOJI, lookup } from "./planner.mjs";
import { TREE_LOOK, cannonsOf, clearingsOf, offOtherBelts } from "./landscape.mjs";
import { EMPTY, MAP_LAYER_IDS, geojsonSource } from "./map.mjs";
import { defined, itemAt, memo, present, unreachable } from "./strict.mjs";
import { deviceGib, skiTerrainZoom } from "./pool.mjs";
import { PERCENT } from "./loading.mjs";
import { requireElement, showHint } from "./crash.mjs";
import { LngLat } from "../vendor/maplibre-gl/maplibre-gl.mjs";

// The map's own layers the scene hides: all but the nodes, which stay laid out but unseen at no opacity, so a click on another node finds it and starts the skier there again.
const NODES_LAYER = "nodes";
const HIDDEN_IN_SCENE = Object.freeze(MAP_LAYER_IDS.filter((id) => id !== NODES_LAYER));
const UNSEEN_PAINT = Object.freeze(/** @type {const} */ (["circle-opacity", "circle-stroke-opacity"]));

/**
 * The loading screen of a scene: shown on a click that enters the scene or skis another design, moved on by each stage's real progress, hidden once all of it is loaded or the guest leaves before, and told when a scene is loaded.
 * @typedef {{start: () => void, update: (stage: string, pct: number) => void, finish: () => void, loaded: () => void}} SceneLoading
 */

/**
 * @typedef {import("./protocol.mjs").LonLatZ} LonLatZ
 * @typedef {import("./protocol.mjs").State} State
 * @typedef {import("./protocol.mjs").Slope} Slope
 * @typedef {import("./protocol.mjs").Lift} Lift
 * @typedef {import("./protocol.mjs").SkiWay} SkiWay
 * @typedef {import("./protocol.mjs").SkiSigns} SkiSigns
 * @typedef {import("./ski.mjs").Along} Along
 * @typedef {import("./ski.mjs").Pole} Pole
 * @typedef {import("./ski.mjs").Pylon} Pylon
 * @typedef {import("./ski.mjs").Station} Station
 * @typedef {import("./ski.mjs").Carrier} Carrier
 * @typedef {import("./ski.mjs").SkiLift} SkiLift
 * @typedef {import("./meshes.mjs").Mesh} Mesh
 * @typedef {import("./state.mjs").Rgb} Rgb
 * @typedef {import("./layers.mjs").LayersList} LayersList
 * @typedef {LayersList[number]} Layer
 * @typedef {import("../vendor/maplibre-gl/maplibre-gl.mjs").Map} MapLibreMap
 * @typedef {import("../vendor/maplibre-gl/maplibre-gl.mjs").CameraOptions} CameraOptions
 * @typedef {{top: number, bottom: number, left: number, right: number}} Padding
 */
/**
 * What the guest does: nothing before the first click, ski on the run it is on or off the pistes, ride the lift it boarded, fly over the map holding its skis, or fall from where its flight ended to the snow.
 * @typedef {{kind: "idle"} | {kind: "skiing", way: SkiWay | null} | {kind: "riding", way: SkiWay} | {kind: "flying"} | {kind: "falling"}} SkiPhase
 */
/**
 * One board of a junction's signpost: the side of the post it points to, its row on that side from the top, its colour, its text and the text's colour.
 * @typedef {{side: -1 | 1, row: number, colour: string, text: string, ink: string}} Board
 */
/**
 * A junction's signpost as it is laid out once: the heading of the skier it faces, its mesh and the atlas its boards show.
 * @typedef {{heading: number, mesh: import("./meshes.mjs").TexturedMesh, atlas: HTMLCanvasElement}} LaidSign
 */
/**
 * A junction's signpost where it stands: laid out, its foot on the snow as drawn.
 * @typedef {LaidSign & {foot: LonLatZ}} Signpost
 */
/**
 * A junction's sign as the planner places it: its node's key and the sign.
 * @typedef {{key: string, sign: import("./protocol.mjs").SkiSign}} Junction
 */
/**
 * The signpost ahead of a skiing guest as the panel shows it: how far it stands, m, and its left and its right side's boards, top down.
 * @typedef {{metres: number, sides: Board[][]}} SignAhead
 */
/**
 * A station's name written on its walls: its key, where it stands and faces, its mesh and the atlas its faces show.
 * @typedef {{key: string, at: LonLatZ, heading: number, mesh: import("./meshes.mjs").TexturedMesh, atlas: HTMLCanvasElement}} StationName
 */
/**
 * A mesh placed in the scene: its point, its heading, how far it is turned nose up along its heading, degrees, its scale across, along and up, and the height above its point of the middle whose sun ray fixes the snow's plane its silhouette lies in, m.
 * @typedef {{at: LonLatZ, heading: number, pitch: number, scale: [number, number, number], middle: number}} Placed
 */
/**
 * A part of the scene that stands on the terrain: its layer's id, its mesh, where each of its items stands and whether it casts a silhouette onto the snow.
 * @typedef {{id: string, mesh: Mesh, placed: Placed[], casts: boolean}} Part
 */
/**
 * A silhouette on the snow: its caster's point, the matrix that lays the caster's mesh onto the snow and its shade.
 * @typedef {{at: LonLatZ, matrix: number[], shade: Rgb}} Cast
 */
/**
 * A lift's rope: its points and its diameter, m.
 * @typedef {{path: LonLatZ[], diameter: number}} Rope
 */
/**
 * A thin round part as drawn, a rope's piece or a jalon: its points, their colours with opacity and its width on the screen, px.
 * @typedef {{path: LonLatZ[], colours: Rgba[], px: number}} Thin
 */
/**
 * A colour with its opacity, each out of 255.
 * @typedef {[number, number, number, number]} Rgba
 */
/**
 * A lighting material of a mesh layer: whether it is drawn unlit in its own colours, how strongly it takes the ambient and the diffuse light, how sharp and how bright its highlight.
 * @typedef {{unlit: boolean, ambient: number, diffuse: number, shininess: number, specularColor: [number, number, number]}} Material
 */
/**
 * What the map holds on entering, which leaving puts back: the camera's zoom, bearing, pitch and padding, the centre for a guest that never set off, whether the centre is held on the ground, the sky, the opacities of the nodes and the map's own handlers of the mouse, wheel, fingers and keys that were on.
 * @typedef {{view: {zoom: number, bearing: number, pitch: number, padding: import("../vendor/maplibre-gl/maplibre-gl.mjs").PaddingOptions}, center: [number, number], clamped: boolean, sky: import("../vendor/maplibre-gl/maplibre-gl.mjs").SkySpecification, nodes: {property: (typeof UNSEEN_PAINT)[number], value: number | undefined}[], handlers: {isEnabled: () => boolean, enable: () => void, disable: () => void}[]}} Saved
 */
/**
 * What the guest's controls hold down now; fly, the space bar pressed twice, lifts the guest into a flight or ends it, as the Fly switch does.
 * @typedef {"left" | "right" | "forward" | "brake" | "fly"} Control
 */

// CHOICE controls, not planning: the simulation speeds, the on-screen slider's stops in this order, the slowest pausing the guest and every carrier; every entry into the scene runs at real time, whatever speed was set before.
const SPEED = Object.freeze({
  paused: 0,
  normal: 1,
  double: 2,
  fivefold: 5,
  tenfold: 10,
});
export const SPEEDS = Object.freeze(Object.values(SPEED));
// CHOICE controls: a drag turns the view round the guest by this much per pixel, sideways and up and down, degrees, raising the camera from its usual angle over the guest by at most the first and lowering it by at most the second, degrees, never closer to the snow than this, m; a wheel's pixel scales the camera's distance by e to this power, which stays between these shares of the chase distance.
const LOOK = Object.freeze({
  degPerPx: 0.3,
  raiseDeg: 60,
  lowerDeg: 40,
  snowM: 0.5,
  wheelPerPx: 0.002,
  nearest: 0.5,
  farthest: 8,
});
// Every entry starts at the middle of the zooms, the geometric one, as the wheel and a pinch scale the zoom.
const MIDDLE_ZOOM = Math.sqrt(LOOK.nearest * LOOK.farthest);
// CHOICE controls, after creative flight in Minecraft: two presses of fly this close together lift the guest into a flight or end it, ms, a lift-off carries the guest this high above where it was, m, and by the owner's design a flying guest leans this far forward, head down, so it shows the way it flies, degrees.
const FLY = Object.freeze({ doubleMs: 300, liftM: 30, leanDeg: 45 });
// CHOICE the cameras: both hold the horizon this share of the free view's height below its top edge, so the sky shows over the ridges, and look down further only as far as holds their subject no more than this share of the free half view below its middle, the free view being the part of the view the panels and the on-screen controls leave free; they turn towards the direction of travel at this rate per second and look this far ahead along the way, m; MapLibre lets them pitch up to this angle, so a ride camera may look up the line; the camera flies to the skier and back in this many ms.
const CAMERA = Object.freeze({
  horizonShare: 0.22,
  lowestShare: 0.6,
  turnPerS: 2.5,
  lookAheadM: 25,
  maxPitch: 110,
  easeMs: 1500,
});
// CHOICE the chase camera just above head height: this far behind the skier and this far above it or the snow behind it, m.
const CHASE = Object.freeze({ backM: 6, upM: 2.2 });
// A frame after a pause in the browser advances the simulation by at most this much real time, so the skier never jumps.
const MAX_FRAME_MS = 100;
// A junction's signpost shows once the guest is this near it, m.
const SIGN_NEAR_M = 300;
// CHOICE rendering: the panel's sign ahead shows its left and its right side, each its run's board and at most this many of the boards under it, so it never crowds.
const SIGN_AHEAD_SIDES = Object.freeze(
  /** @type {const} */ ([
    { side: -1, way: "left" },
    { side: 1, way: "right" },
  ]),
);
const SIGN_AHEAD_BOARDS = 3;
// CHOICE controls: a guest starting or alighting in a station steps out along its heading by this much at a time, at most this many times, m, to the first point clear of every station.
const CLEAR_STEP_M = 2;
const CLEAR_STEPS = 50;
// The guest's own carrier is the one within this distance of it, which is drawn apart: a chair with its bar lowered, a T-bar reaching down to the guest, m.
const OWN_M = 1;
// CHOICE rendering: a cabin's glass shows what lies behind it at this opacity out of 255.
const GLASS_ALPHA = 179;
// CHOICE rendering: the skier is this tall, m, at its true size at every zoom like every other model, leans this far into a turn, degrees, and crouches to this share in a tuck; deck's pitch is a lean, its roll the snow's slope.
const FIGURE = Object.freeze({
  m: 1.8,
  leanDeg: 12,
  tuckHeight: 0.7,
});
// CHOICE rendering: the skis ride this far above the snow under them, so it never hides them, m.
const SKIS = Object.freeze({ clearM: 0.08 });
// CHOICE rendering: a run plate is a disc this wide, by the owner's design wide enough that a run's name reads from afar, m; at most this many within this distance show their face at this resolution, px: a white rim of this share round the run's colour and the run's name in white capitals in one or two lines this far apart, filling at most this share of the width and this share of the inner radius.
const PLATE = Object.freeze({
  m: 0.75,
  nearM: 150,
  slots: 16,
  columns: 4,
  px: 256,
});
const PLATE_FACE = Object.freeze({
  rim: 0.035,
  lineGap: 1.1,
  fill: 0.86,
  tallest: 0.8,
});
// CHOICE rendering: a jalon is a stake this thick from the snow up to its reflective top this long, its colour changing to its top's over this far, m: orange on the right looking downhill, white on the left; the jalons within the second distance of the guest show, fading out from the first, m.
const JALON = Object.freeze({
  m: 0.08,
  topM: 0.3,
  joinM: 0.001,
  fadeFromM: 60,
  nearM: 150,
});
const POLE_TOP_RGB = Object.freeze({
  right: rgbOf("#ff6a00"),
  left: rgbOf("#eef1f4"),
});
// CHOICE rendering: the carriers within this distance of the view's centre, which the cameras hold just past the guest, are drawn, m.
const CARRIER_DRAW_M = 3000;
const WHITE_HEX = "#ffffff";
const WHITE = rgbOf(WHITE_HEX);
// The letters on a lift's board, which is yellow.
const BLACK_INK_HEX = COLOUR_HEX.black;
// CHOICE rendering: one sun at this azimuth and elevation, degrees, in this warm colour, and the sky's cool light on every face; the snow's shade is the sky's blue at this opacity, and the sky's light from above brightens level snow by this share.
const SUN = Object.freeze({
  azimuthDeg: 150,
  elevationDeg: 35,
  hex: "#ffc146",
  intensity: 0.8,
  skyHex: "#b8c6e0",
  sky: 1,
  shadeHex: "#8fa6d6",
  shadeOpacity: 0.75,
  skyLight: 0.31,
});
// The direction the sun's rays travel, east, north and up: away from the sun and down; and the direction towards the sun.
const SUN_RAY = Object.freeze([
  -Math.sin(SUN.azimuthDeg * RAD_PER_DEG) * Math.cos(SUN.elevationDeg * RAD_PER_DEG),
  -Math.cos(SUN.azimuthDeg * RAD_PER_DEG) * Math.cos(SUN.elevationDeg * RAD_PER_DEG),
  -Math.sin(SUN.elevationDeg * RAD_PER_DEG),
]);
const SUN_TOWARDS = Object.freeze(SUN_RAY.map((value) => -value));
// CHOICE rendering: every object casts its silhouette along the sun's rays onto the snow's plane, sampled this far either side and lying this far above it, m, darkening the lit snow by this share of the way to the shade, fading to none as its caster stands this high above the snow, and cast within this distance of the guest, m, onto snow the rays meet at least at this angle, degrees, so a silhouette stretches at most a few times its length on level snow.
const SHADOW = Object.freeze({
  upM: 0.03,
  probeM: 1,
  strength: 0.85,
  fadeM: 25,
  nearM: 400,
  grazeDeg: 10,
});
// CHOICE rendering: the materials of the scene's meshes under the sun: most take the sky's light fully and the sun's by the angle it falls on them, with a faint highlight; the signposts take the sun only half and no highlight, plain boards whose letters read on either side; the snow's marks and shadows lie unlit in their own colours.
const LIGHTING = Object.freeze({
  plain: { ambient: 1, diffuse: 1, shininess: 32, specular: "#1e1e1e" },
  sign: { ambient: 1.05, diffuse: 0.5, shininess: 1, specular: "#000000" },
  lip: { ambient: 0.75, diffuse: 0.55, shininess: 1, specular: "#000000" },
});
/** @type {Readonly<Record<keyof typeof LIGHTING | "flat", Material>>} */
export const MATERIAL = Object.freeze({
  .../** @type {Record<keyof typeof LIGHTING, Material>} */ (
    Object.fromEntries(
      Object.entries(LIGHTING).map(([name, { ambient, diffuse, shininess, specular }]) => [
        name,
        {
          unlit: false,
          ambient,
          diffuse,
          shininess,
          specularColor: rgbOf(specular),
        },
      ]),
    )
  ),
  flat: {
    unlit: true,
    ambient: 1,
    diffuse: 0,
    shininess: 1,
    specularColor: rgbOf("#000000"),
  },
});
const FONT = "Inter, system-ui, sans-serif";
// CHOICE rendering: a signpost stands where the planner puts it, in the fork where its slopes part; its atlas holds one row of this many pixels per metre per board and one for the post, its letters this tall in capitals at this share of the font, between these margins from a board's square end and its point, m; the post in this grey, the boards' edges in this pale grey.
const SIGNPOST = Object.freeze({
  pxPerM: 320,
  capM: 0.24,
  capShare: 0.72,
  endM: 0.06,
  pointM: 0.03,
  postHex: "#a7adb2",
  edgeHex: "#e0e0e0",
});
// The one font of every signpost's boards.
const SIGN_FONT = `bold ${String(Math.round((SIGNPOST.capM * SIGNPOST.pxPerM) / SIGNPOST.capShare))}px ${FONT}`;
// CHOICE rendering: a station's name is drawn at this many pixels per metre of its face, its letters at most this share of the face's height and this share of its width.
const STATION_NAME = Object.freeze({ pxPerM: 128, tall: 0.8, fill: 0.92 });
// A lift's board is yellow with black letters; a run's is in its colour with white letters.
const LIFT_BOARD_HEX = "#f2c500";
// CHOICE rendering: the pistes lie draped on the terrain in the groomed snow's tone, feathered into the loose snow over this far, and what is drawn around the guest is drawn anew once it moved this far, m, or at most this often once more terrain is drawn, ms; they are handed to the map in batches of the lines that start within this many quadrilaterals, each once the map has taken the one before, so handing a large design over never blocks the page in one long task.
const PISTE = Object.freeze({ featherM: 2, refreshM: 20, terrainMs: 1000, batch: 10_000 });
// The scene's own sources: the pistes and their feathered edges.
const SCENE_SOURCE = Object.freeze({
  surfaces: "ski-piste",
  edges: "ski-piste-feather",
});
// CHOICE rendering: the snow's colours: loose snow lit at the light's neutral angle, groomed snow about 5 % darker and cooler so a piste reads as a band from afar, and where a slope turns squarely to the sun.
const SNOW_HEX = Object.freeze({
  lit: "#e4e9f0",
  piste: "#d4dcea",
  sunlit: "#ffffff",
});
// CHOICE rendering: the steepest terrain reads as rock, tinted in this cool grey at most at this opacity by a shading at the map's greatest exaggeration, the least steep rock any hillshade marks: MapLibre's basic hillshade turns from its highlight to its shadow where the light falls 60° from a slope's normal, which at that exaggeration happens on the ski scene's tiles from about 41° on, tan 41° ≈ tan 60° · TRUE_SLOPE.
const ROCK = Object.freeze({ hex: "#8b95a1", opacity: 0.9 });
// CHOICE rendering: the corduroy's texture is this many pixels across its repeat of two groomer's passes and this many rows from full strength down to none; its fine ribs this far apart darken the snow with this colour by up to this opacity, and the two passes differ by this much, so the ribs read clearly near the guest.
const CORD_TEXTURE = Object.freeze({
  px: 512,
  rows: 64,
  ribM: 0.25,
  hex: "#5d6f86",
  ribAlpha: 0.14,
  passAlpha: 0.04,
});
// CHOICE rendering: the loose snow off the pistes is powder, a seamless pattern this many pixels square of soft bumps on a grid of this many cells, lightening and darkening the snow by up to this share, with this share of its pixels sparkling white; the lip's texture is this many pixels square.
const POWDER = Object.freeze({
  image: "ski-powder",
  px: 128,
  cells: 8,
  depth: 0.05,
  sparkle: 0.012,
  lipPx: 16,
});
// The scattering of the powder's repeatable pseudo-random shares: a whole number's sine stretched by this much, its fraction kept.
const NOISE_STRETCH = Object.freeze({ phase: 12.9898, scale: 43_758.5453 });
// An image's pixel holds red, green, blue and alpha; a pixel's middle lies half a pixel in.
const RGBA = 4;
const HALF_PX = 0.5;
// While the simulator runs the sky is a soft blue with a pale horizon and the distance fades into a haze of the sky's own pale blue, ridge by ridge, lighter and bluer; leaving puts the map's own sky back.
const SKY = Object.freeze({
  "sky-color": "#7fb2e5",
  "horizon-color": "#d3e3f3",
  "fog-color": "#c9dcef",
  "sky-horizon-blend": 0.6,
  "horizon-fog-blend": 0.8,
  "fog-ground-blend": 0.35,
  "atmosphere-blend": 0.8,
});
/**
 * A colour at an opacity as the map's style takes it.
 * @param {string} hex - #rrggbb
 * @param {number} opacity - 0 to 1
 * @returns {string} the rgba colour
 */
const rgba = (hex, opacity) => `rgba(${rgbOf(hex).join(", ")}, ${String(opacity)})`;
// The sky's light falls from straight above, degrees; the map steepens the slopes of terrain tiles only below zoom 15, which no ski zoom lies below, and shades a slope as it is at half its exaggeration's range, up to its greatest exaggeration, so the terrain's true slopes take the neutral exaggeration.
const ZENITH_DEG = 90;
const HILLSHADE = Object.freeze({
  neutral: 0.5,
  most: 1,
});
const TRUE_SLOPE = HILLSHADE.neutral;

/**
 * A shading of the snow by the terrain's slopes at an exaggeration, from a light at an altitude, in the sun's azimuth.
 * @param {string} id - the layer id
 * @param {{shadow: string, highlight: string, altitude: number, exaggeration: number}} light - the colours of the slopes turned from it and to it, its altitude, degrees, and the exaggeration it takes the slopes at, the true slopes' or the map's greatest
 * @returns {{id: string, type: "hillshade", source: string, paint: Record<string, string | number>}} the style layer
 */
const snowShade = (id, { shadow, highlight, altitude, exaggeration }) => ({
  id,
  type: "hillshade",
  source: "dem",
  paint: {
    "hillshade-method": "basic",
    "hillshade-shadow-color": shadow,
    "hillshade-highlight-color": highlight,
    "hillshade-illumination-direction": SUN.azimuthDeg,
    "hillshade-illumination-altitude": altitude,
    "hillshade-illumination-anchor": "map",
    "hillshade-exaggeration": exaggeration,
  },
});
// The snow ground: loose snow, the pistes feathered into it, shaded by the sun, then the sky's light from above, then the rock tint on the steepest slopes.
const SNOW_LAYERS = Object.freeze([
  {
    id: "ski-snow",
    type: "background",
    paint: { "background-pattern": POWDER.image },
  },
  {
    id: "ski-piste-feather",
    type: "line",
    source: SCENE_SOURCE.edges,
    layout: { "line-join": "round", "line-cap": "round" },
    paint: {
      "line-color": SNOW_HEX.piste,
      "line-width": ribbonWidth(0),
      "line-blur": ribbonWidth(0),
    },
  },
  {
    id: "ski-piste",
    type: "fill",
    source: SCENE_SOURCE.surfaces,
    paint: { "fill-color": SNOW_HEX.piste, "fill-antialias": true },
  },
  snowShade("ski-snow-shade", {
    shadow: rgba(SUN.shadeHex, SUN.shadeOpacity),
    highlight: SNOW_HEX.sunlit,
    altitude: SUN.elevationDeg,
    exaggeration: TRUE_SLOPE,
  }),
  snowShade("ski-snow-sky", {
    shadow: rgba(WHITE_HEX, 0),
    highlight: rgba(WHITE_HEX, SUN.skyLight),
    altitude: ZENITH_DEG,
    exaggeration: TRUE_SLOPE,
  }),
  snowShade("ski-rock", {
    shadow: rgba(ROCK.hex, ROCK.opacity),
    highlight: rgba(WHITE_HEX, 0),
    altitude: ZENITH_DEG,
    // Regression: a rock angle chosen apart from the exaggeration it implies made it exceed the map's greatest, 1, which MapLibre rejects.
    exaggeration: HILLSHADE.most,
  }),
]);
// The shade of level snow the sun does not reach, under the sky's full light, which every silhouette on the snow takes, so a shadow on snow already in shade changes nothing.
const SHADE_RGB = /** @type {Rgb} */ (
  rgbOf(SNOW_HEX.lit).map((channel, k) => {
    const shaded = channel + SUN.shadeOpacity * (itemAt(rgbOf(SUN.shadeHex), k) - channel);
    return Math.round(shaded + SUN.skyLight * (CHANNEL_MAX - shaded));
  })
);
// The one key table of the controls, by physical key so it sits alike on every layout: A or ← turns left, D or → right, W or ↑ poles or tucks, S or ↓ brakes, and the space bar pressed twice flies.
/** @type {Readonly<Record<string, Control>>} */
export const KEY_CONTROL = Object.freeze({
  KeyA: "left",
  ArrowLeft: "left",
  KeyD: "right",
  ArrowRight: "right",
  KeyW: "forward",
  ArrowUp: "forward",
  KeyS: "brake",
  ArrowDown: "brake",
  Space: "fly",
});
// The number keys 1 to 9 board the lift of that number.
const BOARD_KEYS = Object.freeze(Array.from({ length: MOST_BOARDINGS }, (_unused, k) => `Digit${String(k + 1)}`));
// CHOICE controls: − and + step the speed slider one stop down and up, as strategy and simulation games step their game speed; read by the character typed, unlike the steering keys, so they work wherever a layout prints them, = being + unshifted on a US keyboard, and the numpad's too.
/** @type {Readonly<Record<string, -1 | 1>>} */
export const SPEED_KEY_STEP = Object.freeze({ "-": -1, "+": 1, "=": 1 });
// A ride's arrow on its button: up or down.
const BOARD_ARROW = Object.freeze({ lift: "↑", lift_down: "↓" });
// A translucent layer never hides what lies behind it, and a mark or shadow lies over the snow it is drawn on.
const GLASS_PARAMETERS = Object.freeze({ depthWriteEnabled: false });
const ON_SNOW_PARAMETERS = Object.freeze({
  depthWriteEnabled: false,
  depthBias: -1,
  depthBiasSlopeScale: -1,
});
// A rope is drawn a little nearer than its depth, so the terrain's coarse far tiles never break a long span into dashes.
const ROPE_PARAMETERS = Object.freeze({
  depthBias: -1,
  depthBiasSlopeScale: -8,
});
// A silhouette lies over the snow and keeps the darker of its shade and the colour under it, the canvas staying opaque.
const CAST_PARAMETERS = Object.freeze({
  ...ON_SNOW_PARAMETERS,
  blend: true,
  blendColorOperation: "min",
  blendAlphaOperation: "max",
});
// The corduroy's texture repeats across the run and blends smoothly at a distance.
const CORD_SAMPLER = Object.freeze({
  addressModeU: "repeat",
  addressModeV: "clamp-to-edge",
  minFilter: "linear",
  magFilter: "linear",
  mipmapFilter: "linear",
  maxAnisotropy: 16,
});
// The lip's texture clears towards its outer foot without wrapping round.
const LIP_SAMPLER = Object.freeze({
  ...CORD_SAMPLER,
  addressModeU: "clamp-to-edge",
});
// A mesh at its true size.
/** @type {[number, number, number]} */
const TRUE_SIZE = [1, 1, 1];

/**
 * A slope or lift of the state by id; an unknown id is a broken contract.
 * @template T
 * @param {Map<string, T>} objects - the objects by id
 * @param {string} id - the id
 * @returns {T} the object
 */
function known(objects, id) {
  return defined(objects.get(id), `the ski signs name an unknown object ${id}`);
}

/**
 * Whether a key press comes from a text field, which keeps its keys; the speed slider and a switch are none, so the keys steer the guest while either has the focus.
 * @param {KeyboardEvent} event - the key event
 * @returns {boolean} true inside a field
 */
function isTyping(event) {
  return (
    event.target instanceof HTMLTextAreaElement ||
    (event.target instanceof HTMLInputElement && event.target.type !== "range" && event.target.type !== "checkbox")
  );
}

/**
 * The simulation speed one stop up or down the slider from a speed, held at the slowest and the fastest.
 * @param {number} speed - the speed, one of the slider's stops
 * @param {-1 | 1} step - down or up
 * @returns {number} the speed
 */
export const steppedSpeed = (speed, step) =>
  itemAt(SPEEDS, Math.min(Math.max(SPEEDS.findIndex((stop) => stop === speed) + step, 0), SPEEDS.length - 1));

/**
 * The key listener that steps the simulation speed one stop down or up by − or +, as the slider would, while the simulator runs; with Ctrl, ⌘ or Alt the keys stay the browser's, which zooms the page by them, and inside a text field they type.
 * @param {{frame: number | null, speed: number}} sim - whether the simulator runs, and its speed, which this sets
 * @param {{input: HTMLInputElement, shown: HTMLSpanElement}} slider - the speed slider's range and its label
 * @returns {(event: KeyboardEvent) => void} the listener
 */
const speedKeys = (sim, slider) => (event) => {
  const by = SPEED_KEY_STEP[event.key];
  const isBrowsers = event.ctrlKey || event.metaKey || event.altKey;
  if (by === undefined || isBrowsers || sim.frame === null || isTyping(event)) {
    // Another key, or a key the simulator does not take now.
  } else if (typeof by === "number") {
    event.preventDefault();
    sim.speed = steppedSpeed(sim.speed, by);
    showSpeed(slider, sim.speed);
  } else {
    throw unreachable(by);
  }
};

/**
 * A simulation speed as the slider's label shows it.
 * @param {number} speed - the speed
 * @returns {string} its label
 */
const speedLabel = (speed) => `×${String(speed)}`;

// The hover hint of every on-screen button of the guest's controls and of the speed slider, at most ten words each.
const SKI_HINTS = Object.freeze({
  left: "Turn left",
  forward: "Push on; hold to tuck",
  brake: "Brake to a stop",
  right: "Turn right",
  speed: "Simulation speed",
  lift: "Board this lift",
  tunnel: "Pass through this tunnel",
});
assertHintWords(SKI_HINTS, "ski simulator hints");

/**
 * One on-screen button of the guest's controls, with its hover hint.
 * @param {string} label - its label
 * @param {string} cls - its class
 * @param {keyof typeof SKI_HINTS} hint - which hint it shows
 * @returns {HTMLButtonElement} the button
 */
function controlButton(label, cls, hint) {
  const element = document.createElement("button");
  element.className = `pill ${cls}`;
  element.textContent = label;
  showHint(element, SKI_HINTS[hint]);
  return element;
}

/**
 * A mesh layer of the scene in the mesh's own colours.
 * @template D
 * @param {string} id - the layer id
 * @param {Mesh} mesh - the mesh
 * @param {{data: D[], at: (d: D) => LonLatZ, heading: (d: D) => number, pitch: (d: D) => number, scale: (d: D) => [number, number, number], material: Material}} place - its items and where each stands, faces, how far it is turned nose up and how it is stretched, and its lighting
 * @returns {Layer} the layer
 */
function meshLayer(id, mesh, { data, at, heading, pitch, scale, material }) {
  return new deck.SimpleMeshLayer({
    id,
    data,
    mesh,
    getPosition: at,
    getOrientation: (/** @type {D} */ d) => [0, -heading(d), pitch(d)],
    getScale: scale,
    getColor: WHITE,
    material,
  });
}

/**
 * The mesh layer of a part of the scene.
 * @param {Part} part - the part
 * @returns {Layer} the layer
 */
const partLayer = (part) =>
  meshLayer(part.id, part.mesh, {
    data: part.placed,
    at: (p) => p.at,
    heading: (p) => p.heading,
    pitch: (p) => p.pitch,
    scale: (p) => p.scale,
    material: MATERIAL.plain,
  });

/**
 * A mesh standing at its true size at a point, its middle at the point.
 * @param {LonLatZ} at - the point
 * @param {number} heading - its heading
 * @returns {Placed} the placed mesh
 */
const standingAt = (at, heading) => ({
  at,
  heading,
  pitch: 0,
  scale: TRUE_SIZE,
  middle: 0,
});

/**
 * How much a station is stretched from the gauge it is built for to its lift's own.
 * @param {Station} station - the station
 * @returns {number} the scale
 */
const stationScale = (station) => station.gauge / TERMINAL_GAUGE_M;

/**
 * The look of a lift type.
 * @param {import("./planner.mjs").LiftType} type - the type
 * @returns {import("./meshes.mjs").LiftLook} its look
 */
const lookOf = (type) => lookup(LIFT_LOOK, type, "lift type");

/**
 * A tower's head at the rope, turned along the rope's slope over the tower.
 * @param {Pylon} p - the tower
 * @returns {Placed} the placed head
 */
const headPlaced = (p) => ({ ...standingAt(p.head, p.heading), pitch: p.pitch });

/**
 * A tower's head by its own lift type's towers, whatever its body is drawn as: a T head holding the rope as the planner's bend of it says, or the girder carrying the track ropes' saddles, which a 3S lift's exit tower carries on its round column too (owner rule); with the key of its mesh and how far below the rope the body ends in it, m.
 * @param {Pylon} p - the tower
 * @returns {{key: string, mesh: Mesh, drop: number}} the head
 */
export const pylonHeadOf = (p) => {
  const { tower } = lookOf(p.type);
  switch (tower) {
    case "column": {
      return { key: `${p.hold}-${String(p.gauge)}`, ...towerHeadOf(p.hold, p.gauge) };
    }
    case "lattice": {
      return { key: `girder-${String(p.gauge)}`, mesh: latticeHeadOf(p.gauge), drop: LATTICE_DROP_M };
    }
    default: {
      throw unreachable(tower);
    }
  }
};

/**
 * The parts of towers' heads, one per mesh: each mesh's towers by a key, each at the rope turned along its slope.
 * @param {{pylons: ReadonlyArray<Pylon>, id: string, keyOf: (p: Pylon) => string, meshOf: (p: Pylon) => Mesh}} heads - the towers, the layers' id and each tower's mesh and its key
 * @returns {Part[]} the parts
 */
function headParts({ pylons, id, keyOf, meshOf }) {
  return [...new Set(pylons.map((p) => keyOf(p)))].map((key) => {
    const alike = pylons.filter((p) => keyOf(p) === key);
    return {
      id: `${id}-${key}`,
      mesh: meshOf(itemAt(alike, 0)),
      placed: alike.map((p) => headPlaced(p)),
      casts: true,
    };
  });
}

/**
 * Whether a tower wears its red pads round its foot: by the look it is drawn with, every one, as a surface lift's groomed track is skied like a slope, or each one within the merge distance of a piste, so a skier who falls off the piste beside it still meets a pad (owner rule).
 * @param {Pylon} p - the tower
 * @param {readonly import("./ski.mjs").Ribbon[]} near - the pistes widened by the merge distance either side
 * @returns {boolean} whether it wears them
 */
const isPadded = (p, near) => {
  const { pads } = lookOf(p.drawnAs);
  switch (pads) {
    case "every": {
      return true;
    }
    case "piste": {
      return ribbonTop(near, p.foot) > -Infinity;
    }
    default: {
      throw unreachable(pads);
    }
  }
};

/**
 * The round towers: a round mast between the two ropes with its plinth, as thick as the look it is drawn with draws it, up into its head, and, where that look pads it, a red pad as thick, so a carrier under its rope always passes beside the mast.
 * @param {Pylon[]} pylons - the pylons
 * @param {readonly import("./ski.mjs").Ribbon[]} near - the pistes widened by the merge distance, for the pads
 * @returns {Part[]} the parts
 */
function columnTowerParts(pylons, near) {
  return [
    {
      id: "ski-tower-columns",
      mesh: COLUMN_MESH,
      // Each column stretches from its plinth's top up into its head's crossarm or girder, below the rope or above it.
      placed: pylons.map((p) => {
        const tall = p.height - pylonHeadOf(p).drop;
        const share = lookOf(p.drawnAs).columnShare;
        return { ...standingAt(p.foot, p.heading), scale: [share, share, tall], middle: tall / 2 };
      }),
      casts: true,
    },
    // A type whose towers show no plinth, a surface lift's, has none: its column starts at the snow.
    {
      id: "ski-tower-plinths",
      mesh: PLINTH_MESH,
      placed: pylons.filter((p) => lookOf(p.drawnAs).plinth > 0).map((p) => standingAt(p.foot, p.heading)),
      casts: false,
    },
    {
      id: "ski-tower-pads",
      mesh: PAD_MESH,
      placed: pylons
        .filter((p) => isPadded(p, near))
        .map((p) => {
          const { plinth, columnShare: share } = lookOf(p.drawnAs);
          return { ...standingAt([p.foot[0], p.foot[1], p.foot[2] - plinth], p.heading), scale: [share, share, 1] };
        }),
      casts: false,
    },
  ];
}

/**
 * A tower as the scene draws it: the planner's pylon, its foot at its plinth's top over the snow as drawn under it and its head at the planner's height, and the planner's own height of it, m.
 * @typedef {Pylon & {planned: number}} DrawnPylon
 */

/**
 * The steel lattice towers: each body of whole bays stretched from its foot up to its girder, one layer for each count of bays with a footing under each of its legs, where its look pads it a red pad round each footing, and the girder at the rope carrying the track ropes on their saddles.
 * @param {DrawnPylon[]} pylons - the pylons
 * @param {readonly import("./ski.mjs").Ribbon[]} near - the pistes widened by the merge distance, for the pads
 * @param {(at: LonLatZ) => number} snow - the snow's height as drawn at a point
 * @returns {Part[]} the parts
 */
function latticeTowerParts(pylons, near, snow) {
  // Regression: the bays followed the drawn height, so every deeper terrain tile built new bodies, a 300 ms frame; they follow the planner's height, once per design, and stretch to the snow as drawn.
  const bodies = pylons.map((p) => {
    const planned = p.planned - LATTICE_DROP_M;
    const tall = p.height - LATTICE_DROP_M;
    const { bays, mesh, footings, stretch } = latticeBodyOf(planned);
    return { p, tall, bays, mesh, footings, stretch: (stretch * tall) / planned };
  });
  const counts = [...new Set(bodies.map(({ bays }) => bays))];
  const pads = {
    id: "ski-footing-pads",
    mesh: PAD_MESH,
    placed: pylons
      .filter((p) => isPadded(p, near))
      .flatMap((p) =>
        footingPadsOf(p, snow).map(({ at, tall }) => ({
          ...standingAt(at, p.heading),
          scale: /** @type {[number, number, number]} */ ([1, 1, tall / PAD_M.tall]),
        })),
      ),
    casts: false,
  };
  return [
    pads,
    ...counts.flatMap((count) => {
      const alike = bodies.filter(({ bays }) => bays === count);
      return [
        {
          id: `ski-tower-lattices-${String(count)}`,
          mesh: itemAt(alike, 0).mesh,
          placed: alike.map(({ p, tall, stretch }) => ({
            ...standingAt(p.foot, p.heading),
            scale: /** @type {[number, number, number]} */ ([1, 1, stretch]),
            middle: tall / 2,
          })),
          casts: true,
        },
        // The footings stand under the legs' splayed feet, their level top at the body's foot, unstretched.
        {
          id: `ski-tower-footings-${String(count)}`,
          mesh: itemAt(alike, 0).footings,
          placed: alike.map(({ p }) => standingAt(p.foot, p.heading)),
          casts: false,
        },
      ];
    }),
  ];
}

/**
 * The lifts' towers on the terrain as drawn, by their type's look: an aerial tram's steel lattice towers, every other lift's round columns; the planner sets where each stands and its head at the rope, and each stands from the snow as drawn under it, where its plinth's top lies, up to that head.
 * @param {MapLibreMap} map - the map
 * @param {readonly Pylon[]} pylons - the pylons
 * @param {{ribbons: ReadonlyArray<import("./ski.mjs").Ribbon>, merge: number}} pistes - the pistes and the merge distance, m, for the pads
 * @returns {Part[]} the parts
 */
function towerParts(map, pylons, { ribbons, merge }) {
  const near = ribbons.map(({ coords, half }) => ribbonOf(coords, 2 * (half + merge)));
  // Regression: a tower stood on the planner's natural terrain, so where a slope or a platform cut the drawn snow below it, its plinth stood metres out of the snow.
  const drawn = pylons.map((p) => {
    /** @type {LonLatZ} */
    const foot = [p.foot[0], p.foot[1], plinthTopOf(p, (at) => snowAt(map, at))];
    return { ...p, foot, height: p.head[2] - foot[2], planned: p.height };
  });
  return [
    ...columnTowerParts(
      drawn.filter((p) => lookOf(p.drawnAs).tower === "column"),
      near,
    ),
    ...latticeTowerParts(
      drawn.filter((p) => lookOf(p.drawnAs).tower === "lattice"),
      near,
      (at) => snowAt(map, at),
    ),
    // Regression: every head held its rope from below, so a rope bending up over a tower in a hollow would lift off it.
    ...headParts({
      pylons: drawn,
      id: "ski-tower-heads",
      keyOf: (p) => pylonHeadOf(p).key,
      meshOf: (p) => pylonHeadOf(p).mesh,
    }),
  ];
}

/**
 * The stations of some kinds.
 * @param {readonly Station[]} stations - the stations
 * @param {ReadonlyArray<import("./meshes.mjs").LiftLook["station"]>} kinds - the kinds
 * @returns {Station[]} those of the kinds
 */
const stationsOfKinds = (stations, kinds) => stations.filter((station) => kinds.includes(lookOf(station.type).station));

// CHOICE rendering: a bull wheel's column is this share of a tower's column across, so it never fills the view of a guest boarding beside it.
const WHEEL_COLUMN_SHARE = 0.4;

/**
 * The surface lifts' open bull wheels at their ropes' height, each turned with its rope at a time, its rim, half its gauge out where the rope runs round it, moving at the line speed.
 * @param {readonly Station[]} stations - the stations
 * @param {number} clock - the time, simulated seconds
 * @returns {Part} the part
 */
const bullWheelsAt = (stations, clock) => ({
  id: "ski-bull-wheels",
  mesh: BULL_WHEEL_MESH,
  placed: stationsOfKinds(stations, ["wheel"]).map((s) => ({
    ...standingAt([s.at[0], s.at[1], s.rope], wheelHeadingAt(s, { rim: s.gauge / 2, clock })),
    scale: /** @type {[number, number, number]} */ ([stationScale(s), stationScale(s), 1]),
  })),
  casts: true,
});

/**
 * The columns of the surface lifts' open bull wheels on the terrain as drawn, each from the snow up to its rope's height; the wheels themselves turn, so they are laid every frame.
 * @param {MapLibreMap} map - the map
 * @param {readonly Station[]} stations - the stations
 * @returns {Part[]} the parts
 */
function wheelParts(map, stations) {
  const wheels = stationsOfKinds(stations, ["wheel"]);
  return [
    {
      id: "ski-wheel-columns",
      mesh: COLUMN_MESH,
      placed: wheels.map((s) => {
        const foot = snowAt(map, s.at);
        return {
          ...standingAt([s.at[0], s.at[1], foot], s.heading),
          scale: [WHEEL_COLUMN_SHARE, WHEEL_COLUMN_SHARE, s.rope - foot],
          middle: (s.rope - foot) / 2,
        };
      }),
      casts: true,
    },
  ];
}

/**
 * Every tunnel's two portals, each standing on its level platform at the planner's level, facing out of its tunnel along it.
 * @param {readonly import("./protocol.mjs").SkiTunnel[]} tunnels - the tunnels
 * @returns {Part[]} the parts
 */
function portalParts(tunnels) {
  return [
    {
      id: "ski-portals",
      mesh: PORTAL_MESH,
      placed: tunnels.flatMap((tunnel) => tunnel.portals.map((at, k) => standingAt(at, itemAt(tunnel.headings, k)))),
      casts: true,
    },
  ];
}

/**
 * What a numbered button offers after its number: a lift's name, its direction and the distance to its station, or the tunnel to its other portal and its length.
 * @param {import("./ski.mjs").Offer} offer - the lift or the tunnel
 * @param {Map<string, SkiLift>} lifts - the design's lifts by id
 * @returns {string} the label
 */
function offerText(offer, lifts) {
  if ("tunnel" in offer) {
    return `Tunnel to the other portal, ${fmtM(offer.tunnel.length)}`;
  } else if ("way" in offer) {
    const { way, distance } = offer;
    return `${known(lifts, way.id).name}  ${lookup(BOARD_ARROW, way.kind, "ride")}  ${fmtM(distance)}`;
  } else {
    throw unreachable(offer);
  }
}

/**
 * Set the guest at rest on the snow at a point, facing a heading, to ski on from there: where a ride or a tunnel ends; the jump there is no motion the speed readout counts.
 * @param {{skier: import("./ski.mjs").Skiing, ride: import("./ski.mjs").Ride | null, shownSpeed: number, lastAt: LonLatZ | null, phase: SkiPhase, runs: readonly SkiWay[]}} guest - the simulator's guest
 * @param {{map: MapLibreMap, at: LonLatZ, facing: number}} where - the map, the point and the heading, degrees
 */
function restAt(guest, { map, at, facing }) {
  guest.skier = {
    at: [at[0], at[1], snowAt(map, at)],
    heading: facing,
    velocity: 0,
  };
  guest.ride = null;
  guest.shownSpeed = 0;
  guest.lastAt = null;
  guest.phase = { kind: "skiing", way: runAt(guest.runs, guest.skier.at) };
}

/**
 * Let a falling guest fall on for some simulated time and, once it lies on the snow as drawn under it, set it down there as a ride sets it down.
 * @param {{skier: import("./ski.mjs").Skiing}} guest - the simulator's guest
 * @param {{map: MapLibreMap, dt: number, glide: import("./protocol.mjs").SkiGlide, onLanded: (out: Along) => void}} fall - the map, the simulated seconds, the planner's glide constants and the arrival that sets the guest down where it landed
 */
function fallTo(guest, { map, dt, glide, onLanded }) {
  const snow = (/** @type {LonLatZ} */ at) => terrainAt(map, at);
  guest.skier = fallOn(guest.skier, { dt, glide, snow });
  const isDown = guest.skier.at[2] <= snow(guest.skier.at);
  if (isDown) {
    onLanded(guest.skier);
  } else if (!isDown) {
    // The guest falls on.
  } else {
    throw unreachable(isDown);
  }
}

/**
 * Whether a guest on its ride stands on the snow: towed by a surface lift, or waiting under a hood for its chair or cabin.
 * @param {{lift: SkiLift, departed: boolean}} ride - its lift and whether its carrier has left
 * @returns {boolean} true while it stands on the snow
 */
const isOnFoot = ({ lift, departed }) => lookOf(lift.type).towed || (!departed && isHoodedType(lift.type));

/**
 * The key of what a numbered button offers, which the buttons are rebuilt by when it changes: a lift's ride or a tunnel from one of its portals.
 * @param {import("./ski.mjs").Offer} offer - the lift or the tunnel
 * @returns {string} the key
 */
function offerKey(offer) {
  if ("tunnel" in offer) {
    return `tunnel ${offer.tunnel.slope} ${String(offer.from)}`;
  } else if ("way" in offer) {
    return `${offer.way.id} ${offer.way.kind}`;
  } else {
    throw unreachable(offer);
  }
}

/**
 * The class of a numbered button: highlighted, as the app's primary buttons are, where the design allows what it offers, plain for the ride down of a lift the design rides up only.
 * @param {import("./ski.mjs").Offer} offer - the lift or the tunnel
 * @returns {string} the class
 */
function boardClass(offer) {
  if (offer.allowed) {
    return "ski-board primary";
  } else if (!offer.allowed) {
    return "ski-board";
  } else {
    throw unreachable(offer.allowed);
  }
}

/**
 * The hover hint of a numbered button: a lift to board or a tunnel to pass through.
 * @param {import("./ski.mjs").Offer} offer - the lift or the tunnel
 * @returns {keyof typeof SKI_HINTS} its hint
 */
function offerHint(offer) {
  if ("tunnel" in offer) {
    return "tunnel";
  } else if ("way" in offer) {
    return "lift";
  } else {
    throw unreachable(offer);
  }
}

/**
 * Stations grouped by their plan, which one mesh draws, each group keyed by its type.
 * @param {readonly Station[]} stations - the stations
 * @returns {{key: string, plan: import("./protocol.mjs").StationPlan, stations: Station[]}[]} the groups
 */
const byPlan = (stations) =>
  Object.values(
    Object.fromEntries(
      stations.map((station) => [
        station.type,
        {
          key: station.type,
          plan: station.plan,
          stations: stations.filter((other) => other.type === station.type),
        },
      ]),
    ),
  );

/**
 * The raised hoods of the detachable lifts over the terrain as drawn, each at its scale on its concrete pillar from the snow, with a plinth inside it reaching into the ground, and its round pillar at the exit side on its plinth.
 * @param {MapLibreMap} map - the map
 * @param {readonly Station[]} stations - the stations
 * @returns {Part[]} the parts
 */
function housingParts(map, stations) {
  return byPlan(stationsOfKinds(stations, ["housing", "hall_hood"])).flatMap(({ key, stations: group }) => {
    const fits = group.map((station) => ({
      station,
      ...housingFit(station, (at) => snowAt(map, at)),
    }));
    const { station: first, scale } = itemAt(fits, 0);
    return [
      {
        id: `ski-hoods-${key}`,
        mesh: hoodOf(present(first.hood, "a hooded station's hood"), scale),
        placed: fits.map(({ station, floor }) => standingAt([station.at[0], station.at[1], floor], station.heading)),
        casts: true,
      },
      {
        id: `ski-hood-pillars-${key}`,
        mesh: HOOD_PILLAR_MESH,
        placed: fits.map(({ station, pillar }) => ({
          ...standingAt(pillar.at, station.heading),
          scale: [scale, scale, pillar.length],
          middle: pillar.length / 2,
        })),
        casts: true,
      },
      {
        id: `ski-hood-columns-${key}`,
        mesh: COLUMN_MESH,
        placed: fits.map(({ station, column }) => ({
          ...standingAt(column.at, station.heading),
          scale: [scale * HOOD.column, scale * HOOD.column, column.length],
          middle: column.length / 2,
        })),
        casts: true,
      },
      // The round pillar's plinth under it, and a plinth inside the concrete pillar from half its height down into the ground, so neither floats on a slope.
      {
        id: `ski-hood-plinths-${key}`,
        mesh: PLINTH_MESH,
        placed: fits.flatMap(({ station, pillar, column }) =>
          [column.at, [pillar.at[0], pillar.at[1], pillar.at[2] + pillar.length / 2]].map((at) => ({
            ...standingAt(/** @type {LonLatZ} */ (at), station.heading),
            scale: /** @type {[number, number, number]} */ ([scale, scale, 1]),
          })),
        ),
        casts: false,
      },
    ];
  });
}

/**
 * The highest and lowest snow under a station's plan as drawn: a hall's floor stands on the highest, and every station's legs and footings reach down to the lowest.
 * @param {MapLibreMap} map - the map
 * @param {Station} station - the station
 * @returns {{floor: number, lowest: number}} metres
 */
function planSnow(map, station) {
  const { back, front, half } = station.plan;
  const corners = [-back, front].flatMap((y) => [-half, half].map((x) => ({ x, y })));
  const snows = [{ x: 0, y: 0 }, ...corners].map(({ x, y }) => {
    const [lon, lat] = stationPoint(station, { x, y });
    return snowAt(map, [lon, lat, station.at[2]]);
  });
  return { floor: Math.max(...snows), lowest: Math.min(...snows) };
}

/**
 * What a hall's track ropes and saddles are built for: its lift's gauge and its rope's slope into the hall.
 * @param {Station} station - the hall's station
 * @returns {string} the key of its build
 */
const saddleBuildOf = (station) => `${String(station.gauge)}|${String(station.ropeSlope)}`;

/**
 * Meshes standing at their true size at fitted points.
 * @param {{at: LonLatZ, heading: number}[]} fitted - each mesh's point and heading
 * @returns {Placed[]} the placed meshes
 */
const placedOf = (fitted) => fitted.map((f) => standingAt(f.at, f.heading));

/**
 * The open halls of the aerial trams and the 3S lifts on the terrain as drawn: each standing at the highest snow under its plan, the snow its floor, its back wall and its columns on concrete reaching down into the ground, and a tram's track ropes running on straight from the line at the rope's height until they rest on their saddles, standing at each station's own rope, and down to their anchors, while a 3S lift's run into its hood; and the halls' glass, drawn last.
 * @param {MapLibreMap} map - the map
 * @param {readonly Station[]} stations - the stations
 * @returns {{opaque: Part[], glass: Part[]}} the parts
 */
function hallParts(map, stations) {
  const groups = byPlan(stationsOfKinds(stations, ["hall", "hall_hood"])).map(({ key, plan, stations: group }) => ({
    key,
    plan,
    group,
    meshes: hallOf(plan),
    fitted: group.map((station) => ({
      at: /** @type {LonLatZ} */ ([station.at[0], station.at[1], planSnow(map, station).floor]),
      heading: station.heading,
    })),
  }));
  return {
    opaque: [
      ...groups.flatMap(({ key, meshes, fitted }) => [
        { id: `ski-halls-${key}`, mesh: meshes.hall, placed: placedOf(fitted), casts: true },
        { id: `ski-hall-footings-${key}`, mesh: meshes.footing, placed: placedOf(fitted), casts: false },
      ]),
      ...groups.flatMap(({ key, plan, group }) =>
        [...new Set(stationsOfKinds(group, ["hall"]).map((station) => saddleBuildOf(station)))].map((build) => {
          const built = group.filter((station) => saddleBuildOf(station) === build);
          const { gauge, ropeSlope } = itemAt(built, 0);
          return {
            id: `ski-hall-saddles-${key}-${build}`,
            mesh: hallSaddlesOf(plan, gauge, ropeSlope),
            placed: built.map((station) => standingAt([station.at[0], station.at[1], station.rope], station.heading)),
            casts: true,
          };
        }),
      ),
    ],
    glass: groups.map(({ key, meshes, fitted }) => ({
      id: `ski-hall-glass-${key}`,
      mesh: meshes.glass,
      placed: placedOf(fitted),
      casts: false,
    })),
  };
}

/**
 * The room a station takes where it stands: its mesh's room at its station's point and heading, lifted onto its base and stretched across and along by its scale, from a lowest height up to its mesh's top.
 * @param {Station} station - the station
 * @param {{mesh: import("./meshes.mjs").Mesh, base: number, scale: number, low: number}} placed - its mesh, the height its origin stands at, m, its stretch across and along, and the room's lowest height, m
 * @returns {import("./ski.mjs").Room} the room
 */
function placedRoom(station, { mesh, base, scale, low }) {
  const { reach, box } = meshRoom(mesh);
  return {
    at: station.at,
    reach: reach * scale,
    top: base + box.z[1] - station.at[2],
    heading: station.heading,
    box: {
      x: [box.x[0] * scale, box.x[1] * scale],
      y: [box.y[0] * scale, box.y[1] * scale],
      z: [low, base + box.z[1]],
    },
  };
}

/**
 * The room of a station, which the cameras keep out of and never look through at their subject: its housing as it stands on the terrain as drawn with the space under it down to the snow, where its legs stand and its carriers swing round, its bull wheel, or its hall down to its footing, a 3S lift's hall over its hood too.
 * @param {MapLibreMap} map - the map
 * @param {Station} station - the station
 * @returns {import("./ski.mjs").Room} the room
 */
function roomOf(map, station) {
  const kind = lookOf(station.type).station;
  const { floor, lowest } = planSnow(map, station);
  switch (kind) {
    case "housing": {
      const { floor: base, scale } = housingFit(station, (at) => snowAt(map, at));
      const mesh = hoodOf(present(station.hood, "a hooded station's hood"), scale);
      return placedRoom(station, { mesh, base, scale: 1, low: lowest });
    }
    case "wheel": {
      // A bull wheel's thin column hides nothing, so its room is the wheel's own.
      const low = station.rope + meshRoom(BULL_WHEEL_MESH).box.z[0];
      return placedRoom(station, { mesh: BULL_WHEEL_MESH, base: station.rope, scale: stationScale(station), low });
    }
    case "hall":
    case "hall_hood": {
      return placedRoom(station, { mesh: hallOf(station.plan).hall, base: floor, scale: 1, low: lowest });
    }
    default: {
      throw unreachable(kind);
    }
  }
}

/**
 * The height of the terrain a map draws at a point; none where its DEM data has not loaded, since MapLibre gives 0 m there.
 * @param {MapLibreMap} map - the map
 * @param {readonly number[]} at - [lon, lat, …]
 * @returns {number} metres, -Infinity where no terrain is drawn
 */
function terrainAt(map, at) {
  const { elevation, demState } = map.terrain.getElevationAndDEMStateForLngLat(
    new LngLat(itemAt(at, 0), itemAt(at, 1)),
    map.getZoom(),
  );
  if (demState === "loaded") {
    return elevation;
  } else if (demState === "loading" || demState === "none") {
    return -Infinity;
  } else {
    throw unreachable(demState);
  }
}

/**
 * The height of the snow as drawn at a point of a line: the terrain the pistes are draped on, or the line's own height where no terrain is drawn yet.
 * @param {MapLibreMap} map - the map
 * @param {LonLatZ} at - the point
 * @returns {number} metres
 */
function snowAt(map, at) {
  const ground = terrainAt(map, at);
  if (ground === -Infinity) {
    return at[2];
  } else if (ground > -Infinity) {
    return ground;
  } else {
    throw new Error("unreachable: the terrain is drawn there or not");
  }
}

/**
 * A point of a skier's way lifted onto the snow as drawn there.
 * @param {MapLibreMap} map - the map
 * @param {LonLatZ} at - the point on the way's line
 * @returns {LonLatZ} the point on the snow
 */
function onSnow(map, at) {
  return [at[0], at[1], snowAt(map, at) + SKIS.clearM];
}

/**
 * How far a camera's axis looks down: to hold the horizon its share below the top of the free view, lifted by as much as the view is lowered below its usual angle, and further only to hold its subject no more than its share of the free half view below the free view's middle, where the padding puts the axis.
 * @param {MapLibreMap} map - the map
 * @param {{below: number, lowered: number, free: number, horizonShare: number, lowestShare: number}} frame - how far below the camera's level its subject lies and how far the view is lowered, radians, the share of the view's height the padding leaves free, and the camera's shares
 * @returns {number} radians
 */
function lookDown(map, { below, lowered, free, horizonShare, lowestShare }) {
  const halfTan = free * Math.tan((map.getVerticalFieldOfView() / 2) * RAD_PER_DEG);
  return Math.max(Math.atan((1 - 2 * horizonShare) * halfTan) - lowered, below - Math.atan(lowestShare * halfTan));
}

/**
 * The share of the map's height a padding leaves free.
 * @param {MapLibreMap} map - the map
 * @param {Padding} padding - the padding, px
 * @returns {number} the share
 */
const freeShare = (map, { top, bottom }) => {
  const height = map.getContainer().clientHeight;
  return (height - top - bottom) / height;
};

/**
 * A camera at its usual offset from its subject swung round it up or down by the view's tilt, at the same distance.
 * @param {{flat: number, up: number, tilt: number}} offset - its usual distance across and height above the subject, m, and the tilt, degrees
 * @returns {{share: number, up: number}} the share of its usual distance across it keeps and its height above the subject, m
 */
function orbit({ flat, up, tilt }) {
  const angle = Math.atan2(up, flat) + tilt * RAD_PER_DEG;
  const reach = Math.hypot(flat, up);
  return {
    share: (reach * Math.cos(angle)) / flat,
    up: reach * Math.sin(angle),
  };
}

/**
 * The camera view from a point to the centre of the view, each at its own height.
 * @param {MapLibreMap} map - the map
 * @param {LonLatZ} from - where the camera stands
 * @param {LonLatZ} to - the centre of the view
 * @returns {CameraOptions} the camera
 */
function lookFromTo(map, from, to) {
  // A fresh LngLat of the map's own class, moved to each point.
  const camera = Object.assign(map.getCenter(), { lng: from[0], lat: from[1] });
  const centre = Object.assign(map.getCenter(), { lng: to[0], lat: to[1] });
  return map.calculateCameraOptionsFromTo(camera, from[2], centre, to[2]);
}

/**
 * The speed slider: one stop for each simulation speed at equal spacing, none between them, set to real time, and its label showing the speed.
 * @returns {{slider: HTMLLabelElement, input: HTMLInputElement, shown: HTMLSpanElement}} the slider, its range and its label
 */
function speedSlider() {
  const input = Object.assign(document.createElement("input"), {
    type: "range",
    min: "0",
    max: String(SPEEDS.length - 1),
    step: "1",
  });
  input.setAttribute("aria-label", "Simulation speed");
  const shown = Object.assign(document.createElement("span"), {
    className: "ski-speed-value",
  });
  showSpeed({ input, shown }, SPEED.normal);
  const slider = document.createElement("label");
  slider.className = "pill ski-speed";
  showHint(slider, SKI_HINTS.speed);
  slider.append(input, shown);
  return { slider, input, shown };
}

/**
 * Show a simulation speed on the speed slider: its stop and its label.
 * @param {{input: HTMLInputElement, shown: HTMLSpanElement}} slider - the slider's range and its label
 * @param {number} speed - the speed, one of the slider's stops
 */
function showSpeed({ input, shown }, speed) {
  input.value = String(SPEEDS.findIndex((stop) => stop === speed));
  shown.textContent = speedLabel(speed);
}

/**
 * A row of the on-screen controls.
 * @param {readonly HTMLElement[]} items - its items, left to right
 * @returns {HTMLDivElement} the row
 */
function controlRow(items) {
  const row = document.createElement("div");
  row.className = "ski-row";
  row.append(...items);
  return row;
}

/**
 * The on-screen controls on the map, hidden until a start and shown in the scene on every device: the lifts to board, the buttons that turn left and right, push on and brake, laid out like a keyboard's arrow keys, forward on top and left, backward and right in a row below it, and the speed slider.
 * @param {HTMLElement} container - the map's container
 * @returns {{controls: HTMLDivElement, boards: HTMLDivElement, speed: {input: HTMLInputElement, shown: HTMLSpanElement}, held: [Control, HTMLButtonElement][]}} the controls
 */
function onScreenControls(container) {
  const controls = document.createElement("div");
  controls.id = "ski-controls";
  controls.hidden = true;
  const boards = document.createElement("div");
  boards.id = "ski-boards";
  const speed = speedSlider();
  const [left, forward, brake, right] = [
    controlButton("◀", "ski-left", "left"),
    controlButton("▲", "ski-forward", "forward"),
    controlButton("▼", "ski-brake", "brake"),
    controlButton("▶", "ski-right", "right"),
  ];
  /** @type {[Control, HTMLButtonElement][]} */
  const held = [
    ["left", left],
    ["forward", forward],
    ["brake", brake],
    ["right", right],
  ];
  const pad = document.createElement("div");
  pad.className = "ski-pad";
  pad.append(controlRow([forward]), controlRow([left, brake, right]));
  controls.append(boards, pad, speed.slider);
  // Holding a control never selects its text or opens the browser's menu.
  controls.addEventListener("contextmenu", (event) => {
    event.preventDefault();
  });
  container.append(controls);
  keepPanelsClear(controls, container);
  return {
    controls,
    boards,
    speed: { input: speed.input, shown: speed.shown },
    held,
  };
}

/**
 * Keep on the page the room the on-screen controls take above the map's bottom, which no panel covers, none while they are hidden, and how far down the menu reaches, which the ski card stands below on an upright phone, as the controls show, hide or change their size, or the menu or the map its own. Both are set in the next frame, as the panels they resize are observed too: set at once, a panel resized within the observer's own round would end it with its notification undelivered.
 * @param {HTMLElement} controls - the controls
 * @param {HTMLElement} container - the map's container, which holds them
 */
function keepPanelsClear(controls, container) {
  const menu = requireElement(document, "#sidebar", HTMLElement);
  const keep = () => {
    const isShown = controls.offsetHeight > 0;
    if (isShown) {
      document.documentElement.style.setProperty(
        "--ski-controls",
        `${String(container.clientHeight - controls.offsetTop)}px`,
      );
    } else if (!isShown) {
      document.documentElement.style.setProperty("--ski-controls", "0px");
    } else {
      throw unreachable(isShown);
    }
    document.documentElement.style.setProperty("--menu-bottom", `${String(menu.offsetTop + menu.offsetHeight)}px`);
  };
  const observer = new ResizeObserver(() => {
    requestAnimationFrame(keep);
  });
  for (const observed of [controls, container, menu]) {
    observer.observe(observed);
  }
}

/**
 * A canvas of a size.
 * @param {number} width - px
 * @param {number} height - px
 * @returns {{canvas: HTMLCanvasElement, context: CanvasRenderingContext2D}} the canvas and its context
 */
function canvasOf(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return { canvas, context: present(canvas.getContext("2d"), "a canvas") };
}

/**
 * How strongly the corduroy darkens the snow at a point across its repeat: each fine rib rising and falling smoothly from its lit to its shaded flank, and the darker of the two groomer's passes fading smoothly into the lighter.
 * @param {number} across - the share across the repeat, 0 to 1
 * @returns {number} the opacity of the darkening, 0 to 1
 */
function cordAlpha(across) {
  const ribs = (CORDUROY.repeatM / CORD_TEXTURE.ribM) * across;
  const flank = (1 + Math.sin(2 * Math.PI * ribs)) / 2;
  const pass = (1 + Math.cos(2 * Math.PI * across)) / 2;
  return CORD_TEXTURE.ribAlpha * flank + CORD_TEXTURE.passAlpha * pass;
}

/**
 * A texture in one colour whose opacity follows a profile across and fades down from full strength in the first row to none in the last, so a mesh's vertices set how strongly it shows: the corduroy's and the snow lip's.
 * @param {{px: number, rows: number, hex: string}} size - its pixels across and down and its colour
 * @param {(across: number) => number} alphaAt - the opacity at a share across, 0 to 1
 * @returns {HTMLCanvasElement} the texture
 */
function fadedTexture({ px, rows, hex }, alphaAt) {
  const { canvas, context } = canvasOf(px, rows);
  const image = context.createImageData(px, rows);
  const rgb = rgbOf(hex);
  for (let x = 0; x < px; x += 1) {
    const alpha = alphaAt((x + HALF_PX) / px);
    for (let y = 0; y < rows; y += 1) {
      const strength = 1 - y / (rows - 1);
      image.data.set([...rgb, Math.round(CHANNEL_MAX * alpha * strength)], RGBA * (y * px + x));
    }
  }
  context.putImageData(image, 0, 0);
  return canvas;
}

/**
 * A repeatable pseudo-random share for a whole number, the same on every run, so the powder looks alike each time.
 * @param {number} k - the number
 * @returns {number} 0 to 1
 */
const noiseAt = (k) => {
  const x = Math.sin(k * NOISE_STRETCH.phase) * NOISE_STRETCH.scale;
  return x - Math.floor(x);
};

/**
 * A smooth step from 0 to 1, level at both ends, so the powder's bumps have no creases.
 * @param {number} t - 0 to 1
 * @returns {number} 0 to 1
 */
const smooth = (t) => (1 - Math.cos(Math.PI * t)) / 2;

/**
 * How much a powder texel brightens by its noise: to full white where the noise falls below the sparkle share, so a crystal sparkles there, not at all elsewhere.
 * @param {number} noise - the texel's noise, 0 to 1
 * @returns {number} the added brightness, 0 to the channel's maximum
 */
const sparkleOf = (noise) => {
  if (noise < POWDER.sparkle) {
    return CHANNEL_MAX;
  } else if (noise >= POWDER.sparkle) {
    return 0;
  } else {
    throw new Error("unreachable: a texel's noise lies below the sparkle share or not");
  }
};

/**
 * The powder's pattern: soft bumps smoothly between random heights on a grid that wraps round, so its tiles meet seamlessly, and here and there a white sparkle.
 * @returns {{width: number, height: number, data: Uint8Array}} the image
 */
function powderImage() {
  const { px, cells } = POWDER;
  const step = px / cells;
  const height = (/** @type {number} */ i, /** @type {number} */ j) => noiseAt((i % cells) + cells * (j % cells));
  const lit = rgbOf(SNOW_HEX.lit);
  const data = new Uint8Array(px * px * RGBA);
  for (let y = 0; y < px; y += 1) {
    for (let x = 0; x < px; x += 1) {
      const [i, j, u, v] = [
        Math.floor(x / step),
        Math.floor(y / step),
        smooth((x % step) / step),
        smooth((y % step) / step),
      ];
      const [a, b, c, d] = [height(i, j), height(i + 1, j), height(i, j + 1), height(i + 1, j + 1)];
      const bump = a + u * (b - a) + v * (c - a) + u * v * (a - b - c + d);
      const sparkle = sparkleOf(noiseAt(px * px + y * px + x));
      const shade = 1 + POWDER.depth * (2 * bump - 1);
      const rgb = lit.map((channel) => Math.min(Math.round(channel * shade) + sparkle, CHANNEL_MAX));
      data.set([...rgb, CHANNEL_MAX], RGBA * (y * px + x));
    }
  }
  return { width: px, height: px, data };
}

/**
 * The ways to set a name in one line or in two split at one of its spaces.
 * @param {string} name - the name
 * @returns {string[][]} each way's lines
 */
const plateLines = (name) => {
  const words = name.split(" ");
  return [[name], ...words.slice(1).map((_word, k) => [words.slice(0, k + 1).join(" "), words.slice(k + 1).join(" ")])];
};

/**
 * How tall the lines of a name can be set in a disc: as tall as lets the widest line fill its share of the width across the disc at the block's outer edge, and never taller than the tallest share of the radius.
 * @param {CanvasRenderingContext2D} context - the atlas, its font set at one pixel per unit of size
 * @param {{lines: ReadonlyArray<string>, radius: number}} block - the lines and the disc's inner radius, px
 * @returns {number} the font size, px
 */
function lineSize(context, { lines, radius }) {
  const widest = Math.max(...lines.map((line) => context.measureText(line).width));
  // A block of n lines h tall with its gaps reaches half its height out from the middle, where the disc is 2√(r² − (half)²) wide.
  const reach = (lines.length * PLATE_FACE.lineGap) / 2;
  const fitting = (2 * radius) / Math.hypot(widest / PLATE_FACE.fill, 2 * reach);
  return Math.min(fitting, PLATE_FACE.tallest * radius);
}

/**
 * Draw a run's name in white capitals filling a plate's disc, in one line or two, whichever sets it larger.
 * @param {CanvasRenderingContext2D} context - the atlas
 * @param {{cx: number, cy: number, radius: number, name: string}} text - the disc's middle and inner radius, px, and the name in capitals
 */
function drawPlateName(context, { cx, cy, radius, name }) {
  context.font = `bold 1px ${FONT}`;
  const ways = plateLines(name).map((lines) => ({
    lines,
    size: lineSize(context, { lines, radius }),
  }));
  const largest = Math.max(...ways.map((way) => way.size));
  const { lines, size } = itemAt(
    ways.filter((way) => way.size === largest),
    0,
  );
  context.font = `bold ${String(Math.floor(size))}px ${FONT}`;
  for (const [k, line] of lines.entries()) {
    context.fillText(line, cx, cy + (k - (lines.length - 1) / 2) * size * PLATE_FACE.lineGap);
  }
}

/**
 * Draw one run plate's face in its slot of the atlas: the disc in the run's colour with a white rim, and the run's name alone in white capitals filling it.
 * @param {CanvasRenderingContext2D} context - the atlas
 * @param {{x: number, y: number}} slot - the slot's corner, px
 * @param {Pole} plate - the plate
 */
function drawPlate(context, { x, y }, plate) {
  const size = PLATE.px;
  const [cx, cy, r] = [x + size / 2, y + size / 2, size / 2];
  const inner = r * (1 - 2 * PLATE_FACE.rim);
  const rim = new Path2D();
  rim.arc(cx, cy, r, 0, 2 * Math.PI);
  const disc = new Path2D();
  disc.arc(cx, cy, inner, 0, 2 * Math.PI);
  context.fillStyle = WHITE_HEX;
  context.fill(rim);
  context.fillStyle = lookup(COLOUR_HEX, plate.runClass, "run class");
  context.fill(disc);
  context.fillStyle = WHITE_HEX;
  context.textAlign = "center";
  context.textBaseline = "middle";
  drawPlateName(context, { cx, cy, radius: inner, name: plate.name });
}

/**
 * The display name of a way.
 * @param {{slopes: Map<string, Slope>, lifts: Map<string, Lift>}} objects - the skied state's slopes and lifts by id
 * @param {SkiWay} way - the way
 * @returns {string} its name
 */
function wayName(objects, way) {
  switch (way.kind) {
    case "slope": {
      return known(objects.slopes, way.id).name;
    }
    case "lift":
    case "lift_down": {
      return known(objects.lifts, way.id).name;
    }
    default: {
      throw unreachable(way.kind);
    }
  }
}

/**
 * A run's difficulty colour, its sign board's and its name's in the panel.
 * @param {{slopes: Map<string, Slope>}} objects - the skied state's slopes by id
 * @param {string} id - the run's slope id
 * @returns {string} the colour, hex
 */
const runColour = (objects, id) => lookup(COLOUR_HEX, known(objects.slopes, id).class, "run class");

/**
 * A run's board on a junction's sign: in the run's difficulty colour with its name in white capitals.
 * @param {{slopes: Map<string, Slope>}} objects - the skied state's slopes by id
 * @param {{side: -1 | 1, row: number, id: string}} place - the side it points to, its row there and the run's slope id
 * @returns {Board} the board
 */
const runBoard = (objects, { side, row, id }) => ({
  side,
  row,
  colour: runColour(objects, id),
  text: known(objects.slopes, id).name.toUpperCase(),
  ink: WHITE_HEX,
});

/**
 * The run a side of a sign branches onto: the slope of the segment that leaves the junction on that side next to the post, the side's innermost run; the planner lists each side's runs left to right, so it is the left side's last and the right side's first.
 * @param {-1 | 1} side - left or right
 * @param {readonly string[]} runs - the side's runs, left to right
 * @returns {string} its slope id
 */
const branchRun = (side, runs) => {
  if (side === -1) {
    return itemAt(runs, -1);
  } else if (side === 1) {
    return itemAt(runs, 0);
  } else {
    throw unreachable(side);
  }
};

/**
 * The boards of one side of a junction's sign under its run's board, from its second row down: a yellow board with black letters for each lift the planner names, with its type's toolbar icon, or, where the planner names no lift for the side, a board for each of its other runs.
 * @param {{slopes: Map<string, Slope>, lifts: Map<string, Lift>}} objects - the skied state's slopes and lifts by id
 * @param {{side: -1 | 1, of: import("./protocol.mjs").SkiSide, onto: string}} side - left or right, what the planner lists for it, and the run its top board names
 * @returns {Board[]} the boards
 */
function boardsBelow(objects, { side, of, onto }) {
  const leadsToLift = of.lifts.length > 0;
  if (leadsToLift) {
    return of.lifts.map((id, k) => {
      const lift = known(objects.lifts, id);
      const text = `${lookup(LIFT_EMOJI, lift.type, "lift type")} ${lift.name.toUpperCase()}`;
      return {
        side,
        row: k + 1,
        colour: LIFT_BOARD_HEX,
        text,
        ink: BLACK_INK_HEX,
      };
    });
  } else if (!leadsToLift) {
    return of.runs.filter((id) => id !== onto).map((id, k) => runBoard(objects, { side, row: k + 1, id }));
  } else {
    throw unreachable(leadsToLift);
  }
}

/**
 * One side's boards of a junction's sign, top down from the side's first row: the board of the run it branches onto, and under it the lifts the planner names for it, or its other runs where it names none.
 * @param {{slopes: Map<string, Slope>, lifts: Map<string, Lift>}} objects - the skied state's slopes and lifts by id
 * @param {{side: -1 | 1, of: import("./protocol.mjs").SkiSide}} side - left or right, and what the planner lists for it
 * @returns {Board[]} the side's boards
 */
function sideBoards(objects, { side, of }) {
  const onto = branchRun(side, of.runs);
  return [runBoard(objects, { side, row: 0, id: onto }), ...boardsBelow(objects, { side, of, onto })];
}

/**
 * The boards of a junction's sign: its left side's boards pointing left and its right side's pointing right, both sides starting at the same top row.
 * @param {{slopes: Map<string, Slope>, lifts: Map<string, Lift>}} objects - the skied state's slopes and lifts by id
 * @param {import("./protocol.mjs").SkiSign} sign - the planner's sign
 * @returns {Board[]} the boards, the left side's first
 */
export const signBoards = (objects, sign) => [
  ...sideBoards(objects, { side: -1, of: sign.left }),
  ...sideBoards(objects, { side: 1, of: sign.right }),
];

/**
 * The run stretch a guest skis, none while it rides, flies, falls or has not started, and none off the pistes.
 * @param {SkiPhase} phase - what the guest does
 * @returns {SkiWay | null} the stretch
 */
const skiedWay = (phase) => {
  switch (phase.kind) {
    case "skiing": {
      return phase.way;
    }
    case "riding":
    case "flying":
    case "falling":
    case "idle": {
      return null;
    }
    default: {
      throw unreachable(phase);
    }
  }
};

/**
 * The sign of the junction the run stretch a skiing guest is on leads into, as its sign shows it, within the signs' near distance: how far it stands, and each side's boards, its run's board and at most SIGN_AHEAD_BOARDS of the boards under it. Only from the stretch above the junction, so never once the guest has passed it, and never off the pistes.
 * @param {{slopes: Map<string, Slope>, lifts: Map<string, Lift>}} objects - the skied state's slopes and lifts by id
 * @param {{junctions: ReadonlyArray<Junction>, way: SkiWay | null, at: LonLatZ}} guest - the junctions' signs, the stretch it skis, none off the pistes, and where it is
 * @returns {SignAhead[]} the sign, none where its stretch leads into none, it is out of reach or the guest is off the pistes
 */
export const signAhead = (objects, { junctions, way, at }) => {
  if (way === null) {
    return [];
  } else if (typeof way === "object") {
    return junctions
      .filter(({ key }) => key === way.to)
      .map(({ sign }) => ({ sign, metres: distanceBetween(at, sign.at) }))
      .filter(({ metres }) => metres <= SIGN_NEAR_M)
      .map(({ sign, metres }) => {
        const boards = signBoards(objects, sign);
        return {
          metres,
          sides: SIGN_AHEAD_SIDES.map(({ side }) =>
            boards.filter((board) => board.side === side).slice(0, 1 + SIGN_AHEAD_BOARDS),
          ),
        };
      });
  } else {
    throw unreachable(way);
  }
};

/**
 * Show the sign ahead in its live line as a little signpost: its distance, then its two sides side by side, each board in its own colour and ink pointing away from the post; nothing where no sign stands ahead. The line is drawn anew only when what it shows changes.
 * @param {HTMLElement} element - the live line
 * @param {SignAhead[]} ahead - the sign ahead, none where none stands ahead
 */
function showSignAhead(element, ahead) {
  const shown = ahead.map((sign) => ({ metres: fmtM(sign.metres), sides: sign.sides }));
  const key = JSON.stringify(shown);
  const isShown = element.dataset["key"] === key;
  if (isShown) {
    // The line already shows it.
  } else if (!isShown) {
    element.dataset["key"] = key;
    const div = (/** @type {string} */ className, /** @type {(string | Node)[]} */ ...parts) => {
      const box = document.createElement("div");
      box.className = className;
      box.append(...parts);
      return box;
    };
    const board = (/** @type {Board} */ { colour, ink, text }, /** @type {string} */ way) => {
      const box = div(`sign-ahead-board ${way}`, text);
      box.style.background = colour;
      box.style.color = ink;
      return box;
    };
    element.replaceChildren(
      ...shown.flatMap((sign) => [
        div("sign-ahead-distance", `🪧 In ${sign.metres}`),
        div(
          "sign-ahead",
          ...SIGN_AHEAD_SIDES.map(({ way }, k) => {
            const side = div(`sign-ahead-side ${way}`, ...itemAt(sign.sides, k).map((one) => board(one, way)));
            // The post between the sides in the signpost's own grey.
            side.style.borderColor = SIGNPOST.postHex;
            return side;
          }),
        ),
      ]),
    );
  } else {
    throw unreachable(isShown);
  }
}

/**
 * A run's name in its difficulty colour, as the panel writes it.
 * @param {string} text - the name
 * @param {string} colour - the colour, hex
 * @returns {HTMLSpanElement} the name
 */
const colouredText = (text, colour) => {
  const span = document.createElement("span");
  span.textContent = text;
  span.style.color = colour;
  return span;
};

// How many pixels of a board's row its square end and its point take, which its name never enters.
const BOARD_MARGIN = Object.freeze({
  end: SIGNPOST.endM * SIGNPOST.pxPerM,
  point: (SIGNPOST_M.point + SIGNPOST.pointM) * SIGNPOST.pxPerM,
});

/**
 * How long every board of a signpost is: as long as its longest name needs at the signpost font between its margins, never shorter than a board's own length.
 * @param {readonly Board[]} boards - the boards
 * @param {(text: string) => number} measure - a name's width at the signpost font, px
 * @returns {number} metres
 */
export const boardLength = (boards, measure) =>
  Math.max(
    SIGNPOST_M.length,
    ...boards.map((board) => (measure(board.text) + BOARD_MARGIN.end + BOARD_MARGIN.point) / SIGNPOST.pxPerM),
  );

/**
 * Where a board's name may start in its row: after its square end on the left of a right-pointing board, after its point on the left of a left-pointing one.
 * @param {-1 | 1} side - the side the board points to
 * @returns {number} px
 */
const boardStart = (side) => {
  if (side === 1) {
    return BOARD_MARGIN.end;
  } else if (side === -1) {
    return BOARD_MARGIN.point;
  } else {
    throw unreachable(side);
  }
};

/**
 * Draw one board's row of a signpost's atlas: its colour and its plain text in capitals at the signpost font, centred between its square end and its point.
 * @param {CanvasRenderingContext2D} context - the atlas
 * @param {Board} board - the board
 * @param {{row: number, length: number}} place - its row and its boards' length, m
 */
function drawBoard(context, board, { row, length }) {
  const width = length * SIGNPOST.pxPerM;
  const height = 2 * SIGNPOST_M.halfZ * SIGNPOST.pxPerM;
  const top = row * height;
  context.fillStyle = board.colour;
  context.fillRect(0, top, width, height);
  const { end, point } = BOARD_MARGIN;
  const start = boardStart(board.side);
  const room = width - end - point;
  context.font = SIGN_FONT;
  context.fillStyle = board.ink;
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(board.text, start + room / 2, top + height / 2);
}

/**
 * A signpost's atlas: a row per board, top down, then a row in the post's grey and a row in the boards' edges' colour.
 * @param {readonly Board[]} boards - the boards
 * @param {number} length - their length, m
 * @returns {HTMLCanvasElement} the atlas
 */
function signAtlas(boards, length) {
  const height = 2 * SIGNPOST_M.halfZ * SIGNPOST.pxPerM;
  const { canvas, context } = canvasOf(Math.ceil(length * SIGNPOST.pxPerM), height * (boards.length + SIGN_ROWS.edge));
  for (const [row, board] of boards.entries()) {
    drawBoard(context, board, { row, length });
  }
  const fillRow = (/** @type {string} */ colour, /** @type {number} */ row) => {
    context.fillStyle = colour;
    context.fillRect(0, height * (boards.length + row - 1), canvas.width, height);
  };
  fillRow(SIGNPOST.postHex, SIGN_ROWS.post);
  fillRow(SIGNPOST.edgeHex, SIGN_ROWS.edge);
  return canvas;
}

/**
 * A station's name atlas: one row per face it is written on, each in its wall's colour with the name in black capitals of one size on every face, as large as the smallest face holds.
 * @param {string} name - the lift's name
 * @param {readonly import("./meshes.mjs").NameFace[]} faces - the faces
 * @returns {HTMLCanvasElement} the atlas
 */
function nameAtlas(name, faces) {
  const widest = Math.max(...faces.map((face) => face.width));
  const rowPx = Math.max(...faces.map((face) => Math.ceil(face.height * STATION_NAME.pxPerM)));
  const { canvas, context } = canvasOf(Math.ceil(widest * STATION_NAME.pxPerM), rowPx * faces.length);
  const text = name.toUpperCase();
  context.font = `bold ${String(rowPx)}px ${FONT}`;
  const measured = context.measureText(text).width;
  // The letters fill the band's height less its margins, or the narrowest face's width less its margins where the name is long, so a hall's back shows them no larger than its sides.
  const px = Math.min(
    rowPx * STATION_NAME.tall,
    ...faces.map((face) => (rowPx * face.width * STATION_NAME.pxPerM * STATION_NAME.fill) / measured),
  );
  for (const [row, face] of faces.entries()) {
    const width = face.width * STATION_NAME.pxPerM;
    context.fillStyle = face.wall;
    context.fillRect(0, row * rowPx, width, rowPx);
    context.font = `bold ${String(Math.floor(px))}px ${FONT}`;
    context.fillStyle = BLACK_INK_HEX;
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(text, width / 2, (row + HALF_PX) * rowPx);
  }
  return canvas;
}

/**
 * The share of the chase distance a zoom asks for, held between the nearest and the farthest.
 * @param {number} zoom - the share asked for
 * @returns {number} the share
 */
const zoomWithin = (zoom) => Math.min(Math.max(zoom, LOOK.nearest), LOOK.farthest);

/**
 * How far apart the first two of some pointers are, none for fewer.
 * @param {Map<number, {x: number, y: number}>} pointers - the pointers on the map
 * @returns {number} px
 */
const spreadOf = (pointers) => {
  const [a, b] = pointers.values();
  if (a === undefined || b === undefined) {
    return 0;
  } else if (typeof a === "object" && typeof b === "object") {
    return Math.hypot(a.x - b.x, a.y - b.y);
  } else {
    throw new Error("unreachable: two pointers are on the map or not");
  }
};

/**
 * Turn the view round the guest sideways and up or down, the one turn the mouse and a finger make, its tilt held between the lowest and the highest.
 * @param {{look: number, tilt: number}} view - the view's turn round the guest, degrees
 * @param {{sideways: number, down: number}} by - degrees to the right, and down, which raises the camera
 */
function turnView(view, { sideways: right, down }) {
  view.look += right;
  view.tilt = Math.min(Math.max(view.tilt + down, -LOOK.lowerDeg), LOOK.raiseDeg);
}

/**
 * Set the view's zoom, the one zoom the wheel, a trackpad and a pinch set, held between the nearest and the farthest.
 * @param {{zoom: number}} view - the view
 * @param {{zoom: number}} to - the share of the chase distance asked for
 */
function zoomTo(view, { zoom }) {
  view.zoom = zoomWithin(zoom);
}

/**
 * A pointer on the map while the guest is out turns the view round it by its drag, sideways and up and down; two fingers zoom by their spread.
 * @param {{pointers: Map<number, {x: number, y: number}>, pinch: {spread: number, zoom: number} | null, phase: SkiPhase, look: number, tilt: number, zoom: number}} view - the pointers on the map, the pinch, what the guest does and the view
 * @param {PointerEvent} event - the pointer event
 */
function lookByPointer(view, event) {
  const last = view.pointers.get(event.pointerId);
  if (last === undefined || view.phase.kind === "idle") {
    // A pointer not pressed on the map, or no guest to look round.
  } else if (view.pointers.size === 1) {
    turnView(view, {
      sideways: (event.clientX - last.x) * LOOK.degPerPx,
      down: (event.clientY - last.y) * LOOK.degPerPx,
    });
    view.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  } else if (view.pointers.size > 1) {
    view.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    const pinch = present(view.pinch, "the pinch");
    zoomTo(view, { zoom: (pinch.zoom * pinch.spread) / spreadOf(view.pointers) });
  } else {
    throw new Error("unreachable: one pointer or more turns the view");
  }
}

/**
 * A group of carriers drawn by one mesh, with its glass, none for an open carrier, and its carriage on the rope drawn apart, none where its grip is part of it: one per type and size of carrier.
 * @typedef {{key: string, mesh: Mesh, glass: Mesh | null, carriage: Mesh | null, carriers: Carrier[]}} CarrierGroup
 */

/**
 * The carriers grouped by the mesh that draws them, one group for each type and size of carrier of the design.
 * @param {readonly {key: string, type: import("./planner.mjs").LiftType, persons: number, hang: number}[]} kinds - the design's types, sizes and hangs of carrier
 * @param {readonly Carrier[]} carriers - the carriers
 * @returns {CarrierGroup[]} the groups
 */
function carrierGroups(kinds, carriers) {
  return kinds.map(({ key, type, persons, hang }) => {
    const { body, glass } = lookOf(type).carrier(persons, hang);
    return {
      key,
      mesh: body,
      glass,
      carriage: lookOf(type).carriage,
      carriers: carriers.filter((c) => c.type === type && c.persons === persons && c.hang === hang),
    };
  });
}

/**
 * The layers of every lift type's carriers: their bodies hanging plumb, a tram's carriages on the rope turned along its slope over them, and their glass, which is drawn last.
 * @param {readonly CarrierGroup[]} groups - the carriers by their mesh
 * @returns {{bodies: LayersList, glass: LayersList}} the layers
 */
function carrierLayers(groups) {
  return {
    bodies: [
      ...groups.map(({ key, mesh, carriers: group }) =>
        meshLayer(`ski-carriers-${key}`, mesh, {
          data: group,
          at: (c) => c.at,
          heading: (c) => c.heading,
          pitch: () => 0,
          scale: () => TRUE_SIZE,
          material: MATERIAL.plain,
        }),
      ),
      // Regression: a tram's carriage lay level on its sloping track rope; it follows the rope's slope over the cabin.
      ...groups.flatMap(({ key, carriage, carriers: group }) =>
        [carriage]
          .filter((mesh) => mesh !== null)
          .map((mesh) =>
            meshLayer(`ski-carriages-${key}`, mesh, {
              data: group,
              at: (c) => /** @type {LonLatZ} */ ([c.at[0], c.at[1], c.at[2] + c.hang]),
              heading: (c) => c.heading,
              pitch: (c) => c.pitch,
              scale: () => TRUE_SIZE,
              material: MATERIAL.plain,
            }),
          ),
      ),
    ],
    glass: groups.flatMap(({ key, glass, carriers: group }) =>
      [glass].filter((pane) => pane !== null).map((mesh) => glassLayer(`ski-glass-${key}`, { mesh, data: group })),
    ),
  };
}

/**
 * A layer of cabins' or halls' glass, which shows what lies behind it at the glass's opacity under the sun.
 * @param {string} id - the layer id
 * @param {{mesh: Mesh, data: ReadonlyArray<{at: LonLatZ, heading: number}>}} glass - the glass and where each pane stands and faces
 * @returns {Layer} the layer
 */
function glassLayer(id, { mesh, data }) {
  return new deck.SimpleMeshLayer({
    id,
    data,
    mesh,
    getPosition: (/** @type {{at: LonLatZ}} */ c) => c.at,
    getOrientation: (/** @type {{heading: number}} */ c) => [0, -c.heading, 0],
    getColor: [...WHITE, GLASS_ALPHA],
    material: true,
    parameters: GLASS_PARAMETERS,
  });
}

/**
 * The plates' layers for a set of plates near the guest.
 * @param {Pole[]} plates - every plate
 * @param {Pole[]} near - the plates whose faces show
 * @param {string[]} keys - their distinct faces
 * @returns {LayersList} the layers
 */
function buildPlateLayers(plates, near, keys) {
  // An atlas of no faces still holds one row, since a canvas of no height cannot be drawn.
  const { canvas, context } = canvasOf(
    PLATE.columns * PLATE.px,
    Math.max(1, Math.ceil(keys.length / PLATE.columns)) * PLATE.px,
  );
  /** @type {Record<string, {x: number, y: number, width: number, height: number, mask: boolean}>} */
  const mapping = {};
  for (const [k, face] of keys.entries()) {
    const slot = {
      x: (k % PLATE.columns) * PLATE.px,
      y: Math.floor(k / PLATE.columns) * PLATE.px,
    };
    drawPlate(
      context,
      slot,
      itemAt(
        near.filter((p) => p.key === face),
        0,
      ),
    );
    mapping[face] = { ...slot, width: PLATE.px, height: PLATE.px, mask: false };
  }
  const shown = new Set(near);
  return [
    new deck.ScatterplotLayer({
      id: "ski-plates",
      data: plates.filter((p) => !shown.has(p)),
      getPosition: (/** @type {Pole} */ p) => p.plate,
      getFillColor: (/** @type {Pole} */ p) => p.colour,
      getRadius: PLATE.m / 2,
      radiusUnits: "meters",
      billboard: true,
    }),
    new deck.IconLayer({
      id: "ski-plate-faces",
      data: near,
      // deck takes any image as an atlas, though its types name only URLs and textures; a data URL would need a fetch the page forbids.
      iconAtlas: /** @type {string} */ (/** @type {unknown} */ (canvas)),
      iconMapping: mapping,
      getIcon: (/** @type {Pole} */ p) => p.key,
      getPosition: (/** @type {Pole} */ p) => p.plate,
      getSize: PLATE.m,
      sizeUnits: "meters",
      billboard: true,
    }),
  ];
}

/**
 * Where the sun's ray through a caster's middle meets the snow as drawn, found in two steps as the snow rises or falls under the ray.
 * @param {MapLibreMap} map - the map
 * @param {LonLatZ} middle - the caster's middle
 * @returns {LonLatZ} the point on the snow
 */
function sunHit(map, middle) {
  const along = (/** @type {number} */ ground) => {
    const reach = (middle[2] - ground) / -itemAt(SUN_RAY, 2);
    return moved(middle, {
      east: itemAt(SUN_RAY, 0) * reach,
      north: itemAt(SUN_RAY, 1) * reach,
      up: 0,
    });
  };
  const first = along(snowAt(map, middle));
  const [lon, lat] = along(snowAt(map, first));
  return [lon, lat, snowAt(map, [lon, lat, middle[2]])];
}

/**
 * The gentler of the snow's two one-sided slopes along an axis at a point, none where they fall opposite ways: a step, a bank's face or a cliff beside the point never tilts the plane of the snow it stands on (the minmod limiter).
 * @param {number} before - the slope from the point behind it, m per m
 * @param {number} after - the slope to the point ahead of it, m per m
 * @returns {number} the slope, m per m
 */
const gentler = (before, after) => {
  const isOneWay = before * after > 0;
  if (isOneWay) {
    return Math.sign(before) * Math.min(Math.abs(before), Math.abs(after));
  } else if (!isOneWay) {
    return 0;
  } else {
    throw unreachable(isOneWay);
  }
};

/**
 * The upward normal of the snow's plane at a point, from its height there and at a probe's distance either side east and north, each slope the gentler of its two one-sided ones. Regression: the central difference across the step at a platform's edge, a bank's face or a cliff tilted the plane a silhouette lies on almost upright, so the sun's rays met it edge on and laid the silhouette out as a pane hanging in the air.
 * @param {{at: number, east: [number, number], north: [number, number]}} heights - the snow's height at the point, a probe west and east of it, and a probe south and north of it, m
 * @param {number} probe - the probe's distance, m
 * @returns {[number, number, number]} the normal, east, north and up, its up component 1
 */
export const snowNormal = ({ at, east, north }, probe) => [
  -gentler((at - east[0]) / probe, (east[1] - at) / probe),
  -gentler((at - north[0]) / probe, (north[1] - at) / probe),
  1,
];

/**
 * Whether the sun's rays meet a plane of the snow steeply enough for a silhouette to lie on it: snow they graze or never reach lies in its own shade, and a silhouette laid along the rays onto its plane would stretch without bound far off the snow.
 * @param {readonly number[]} normal - the plane's upward normal, east, north and up
 * @returns {boolean} true where the rays meet it at least at the graze angle
 */
export const isSunlit = (normal) =>
  -dot(normal, SUN_RAY) >= Math.sin(SHADOW.grazeDeg * RAD_PER_DEG) * Math.hypot(...normal);

/**
 * A caster's silhouette laid along the sun's rays onto the plane of the snow where the ray through its middle meets it: the matrix turns its mesh to its heading, scales it and projects every point along the rays onto that plane, just above it, column by column as deck takes a model matrix; none where the sun's rays meet that plane too flatly for a silhouette to lie on it.
 * @param {MapLibreMap} map - the map
 * @param {Placed} caster - the caster
 * @returns {number[][]} its matrix, none on snow the sun's rays graze or never reach
 */
function castMatrices(map, caster) {
  const hit = sunHit(map, [caster.at[0], caster.at[1], caster.at[2] + caster.middle]);
  const probe = (/** @type {number} */ east, /** @type {number} */ north) =>
    snowAt(map, moved(hit, { east, north, up: 0 }));
  const normal = snowNormal(
    {
      at: hit[2],
      east: [probe(-SHADOW.probeM, 0), probe(SHADOW.probeM, 0)],
      north: [probe(0, -SHADOW.probeM), probe(0, SHADOW.probeM)],
    },
    SHADOW.probeM,
  );
  return [normal].filter((plane) => isSunlit(plane)).map((plane) => castMatrix(caster, { hit, normal: plane }));
}

/**
 * The matrix of a caster's silhouette laid along the sun's rays onto a plane of the snow the rays meet from above.
 * @param {Placed} caster - the caster
 * @param {{hit: LonLatZ, normal: readonly number[]}} snow - a point of the plane and its upward normal
 * @returns {number[]} the matrix
 */
function castMatrix({ at, heading, pitch, scale }, { hit, normal }) {
  const plane = dot(normal, [...metresBetween(at, hit), hit[2] - at[2]]) + SHADOW.upM * Math.hypot(...normal);
  const towardsSun = dot(normal, SUN_RAY);
  const laid = (/** @type {number[]} */ column) => plus(column, SUN_RAY, -dot(normal, column) / towardsSun);
  const yaw = -heading * RAD_PER_DEG;
  const [cos, sin] = [Math.cos(pitch * RAD_PER_DEG), Math.sin(pitch * RAD_PER_DEG)];
  const [across, along, up] = scale;
  return [
    ...laid([across * Math.cos(yaw), across * Math.sin(yaw), 0]),
    0,
    ...laid([-along * Math.sin(yaw) * cos, along * Math.cos(yaw) * cos, along * sin]),
    0,
    ...laid([up * Math.sin(yaw) * sin, -up * Math.cos(yaw) * sin, up * cos]),
    0,
    ...plus([0, 0, 0], SUN_RAY, plane / towardsSun),
    1,
  ];
}

/**
 * The shade of a shadow cast by a part a height above the snow, fading towards the lit snow's white as the part stands or hangs higher.
 * @param {number} height - metres above the snow
 * @returns {Rgb} the shade
 */
function shadeAt(height) {
  const share = 1 - SHADOW.strength * (1 - ramp(height, 0, SHADOW.fadeM));
  return /** @type {Rgb} */ (SHADE_RGB.map((channel, k) => Math.round(channel + share * (itemAt(WHITE, k) - channel))));
}

/**
 * The matrix of a silhouette; deck also asks for the matrix of the first item of a layer without items, which is none.
 * @param {Cast | undefined} cast - the silhouette, undefined for the first of none
 * @returns {number[]} its matrix, empty for none
 */
function matrixOf(cast) {
  if (cast === undefined) {
    return [];
  } else if (typeof cast === "object") {
    return cast.matrix;
  } else {
    throw unreachable(cast);
  }
}

/**
 * A layer of silhouettes cast onto the snow: each fragment keeps the darker of its shade and the snow under it, so overlapping parts and overlapping silhouettes never darken twice and a silhouette never darkens the shaded snow.
 * @param {string} id - the layer id
 * @param {import("./meshes.mjs").Shape} mesh - the casters' mesh
 * @param {Cast[]} casts - the silhouettes
 * @returns {Layer} the layer
 */
function castLayer(id, mesh, casts) {
  return new deck.SimpleMeshLayer({
    id,
    data: casts,
    mesh: silhouetteOf(mesh),
    getPosition: (/** @type {Cast} */ c) => c.at,
    getTransformMatrix: (/** @type {Cast | undefined} */ c) => matrixOf(c),
    getColor: (/** @type {Cast} */ c) => c.shade,
    material: MATERIAL.flat,
    parameters: CAST_PARAMETERS,
  });
}

/**
 * A standing caster's silhouette, in the shade of a shadow on the snow; none on snow the sun's rays graze or never reach.
 * @param {MapLibreMap} map - the map
 * @param {Placed} caster - the caster
 * @returns {Cast[]} the silhouette, none or one
 */
const standing = (map, caster) =>
  castMatrices(map, caster).map((matrix) => ({ at: caster.at, matrix, shade: shadeAt(0) }));

/**
 * A caster hanging over the snow and its shade, which fades as its middle hangs higher above the snow under it; none on snow the sun's rays graze or never reach.
 * @param {MapLibreMap} map - the map
 * @param {Placed} caster - the caster
 * @returns {Cast[]} its silhouette, none or one
 */
function hanging(map, caster) {
  const shade = shadeAt(caster.at[2] + caster.middle - snowAt(map, caster.at));
  return castMatrices(map, caster).map((matrix) => ({ at: caster.at, matrix, shade }));
}

/**
 * The layers of a junction's signpost: its post and its boards, pointing from the post's sides, their faces from its atlas, and the silhouette it casts.
 * @param {MapLibreMap} map - the map
 * @param {{key: string, post: Signpost}} signpost - the junction's key and its signpost
 * @returns {LayersList} the layers
 */
function signLayers(map, { key, post }) {
  return [
    castLayer(`ski-cast-sign-${key}`, post.mesh, standing(map, standingAt(post.foot, post.heading))),
    new deck.SimpleMeshLayer({
      id: `ski-sign-${key}`,
      data: [post],
      mesh: post.mesh,
      texture: post.atlas,
      getPosition: (/** @type {Signpost} */ p) => p.foot,
      getOrientation: (/** @type {Signpost} */ p) => [0, -p.heading, 0],
      material: MATERIAL.sign,
    }),
  ];
}

/**
 * A junction's signpost laid out, facing a skier coming to its fork: its left side's boards pointing left and its right side's pointing right, each side from the same top row down.
 * @param {{slopes: Map<string, Slope>, lifts: Map<string, Lift>}} objects - the skied state's slopes and lifts by id
 * @param {import("./protocol.mjs").SkiSign} sign - the planner's sign
 * @returns {LaidSign} the laid out signpost
 */
function signpostOf(objects, sign) {
  const boards = signBoards(objects, sign);
  const { context } = canvasOf(1, 1);
  context.font = SIGN_FONT;
  const length = boardLength(boards, (text) => context.measureText(text).width);
  return {
    heading: sign.heading,
    mesh: signpostMesh(
      boards.map(({ side, row }) => ({ side, row })),
      length,
    ),
    atlas: signAtlas(boards, length),
  };
}

/**
 * A station's name on its walls, standing where its hood or hall stands on the terrain as drawn.
 * @param {MapLibreMap} map - the map whose drawn terrain the station stands on
 * @param {Station} station - the station
 * @returns {StationName} the name
 */
function stationNameOf(map, station) {
  const kind = lookOf(station.type).station;
  const faces = nameFacesOf(kind, station.plan);
  const floorOf = () => {
    switch (kind) {
      case "housing": {
        return housingFit(station, (at) => snowAt(map, at)).floor;
      }
      case "hall":
      case "hall_hood": {
        return planSnow(map, station).floor;
      }
      case "wheel": {
        throw new Error("unreachable: a bull wheel carries no name");
      }
      default: {
        throw unreachable(kind);
      }
    }
  };
  return {
    key: station.key,
    at: [station.at[0], station.at[1], floorOf()],
    heading: station.heading,
    mesh: nameMesh(faces),
    atlas: nameAtlas(station.name, faces),
  };
}

/**
 * The layer of a station's name on its walls, lit like the walls it lies on.
 * @param {StationName} name - the name
 * @returns {Layer} the layer
 */
function nameLayer(name) {
  return new deck.SimpleMeshLayer({
    id: `ski-name-${name.key}`,
    data: [name],
    mesh: name.mesh,
    texture: name.atlas,
    getPosition: (/** @type {StationName} */ n) => n.at,
    getOrientation: (/** @type {StationName} */ n) => [0, -n.heading, 0],
    material: MATERIAL.plain,
  });
}

/**
 * The groomed lines with the guest's own run first and then the widest, so where they overlap the guest's own corduroy shows, else the widest one's.
 * @param {{way: SkiWay | null, slopes: ReadonlyArray<Slope>, lines: ReadonlyArray<import("./ski.mjs").DrawnLine>}} scene - the way the guest is on, none off the pistes, the slopes, and the groomed lines: each slope's in their order, then each surface lift's track
 * @returns {import("./ski.mjs").DrawnLine[]} the lines
 */
function ownLineFirst({ way, slopes, lines }) {
  const isOwn = (/** @type {number} */ k) =>
    way !== null && way.kind === "slope" && k < slopes.length && itemAt(slopes, k).id === way.id;
  const widest = (/** @type {number} */ k) => Math.max(...itemAt(lines, k).width);
  const byWidth = lines.map((_line, k) => k).toSorted((a, b) => widest(b) - widest(a));
  const order = [...byWidth.filter((k) => isOwn(k)), ...byWidth.filter((k) => !isOwn(k))];
  return order.map((k) => itemAt(lines, k));
}

// CHOICE rendering: a carrier casts its silhouette only within this distance of the guest, so the rows of farther carriers along a line never merge into bands on the snow, m.
const CARRIER_CAST_M = 30;

/**
 * The silhouettes the carriers near the guest cast, by their mesh.
 * @param {MapLibreMap} map - the map
 * @param {{where: Along | null, groups: readonly CarrierGroup[]}} scene - the skier, null for none, and the carriers by their mesh
 * @returns {LayersList} the layers
 */
function carrierCasts(map, { where, groups }) {
  const isNear = (/** @type {Carrier} */ carrier) =>
    where !== null && distanceBetween(carrier.at, where.at) <= CARRIER_CAST_M;
  return groups.map(({ key, mesh, carriers }) =>
    castLayer(
      `ski-cast-${key}`,
      mesh,
      carriers
        .filter((carrier) => isNear(carrier))
        .flatMap((carrier) =>
          hanging(map, {
            ...standingAt(carrier.at, carrier.heading),
            middle: lookOf(carrier.type).frame.middle,
          }),
        ),
    ),
  );
}

/**
 * Hold a control, by its key or its on-screen button alike; a press of forward not yet held is a skating push, and one of fly a flap, two of which close together fly.
 * @param {{held: Set<Control>, kicks: number, flaps: number}} controls - the held controls and the presses of forward and of fly since the last frame
 * @param {Control} control - the control
 */
const press = (controls, control) => {
  const isStroke = !controls.held.has(control);
  if (isStroke && control === "forward") {
    controls.kicks += 1;
  } else if (isStroke && control === "fly") {
    controls.flaps += 1;
  } else if (!isStroke || control === "left" || control === "right" || control === "brake") {
    // A turn or a brake, or a control held already, is no stroke.
  } else {
    throw new Error(`unreachable: ${control} is pressed anew or held already`);
  }
  controls.held.add(control);
};

/**
 * Hold a control while its button is down.
 * @param {{held: Set<Control>, kicks: number, flaps: number}} controls - the held controls and the presses of forward and of fly since the last frame
 * @param {{element: HTMLButtonElement, control: Control}} button - the button and its control
 */
function holdWhileDown(controls, { element, control }) {
  element.addEventListener("pointerdown", () => {
    press(controls, control);
  });
  const letGo = () => {
    controls.held.delete(control);
  };
  element.addEventListener("pointerup", letGo);
  element.addEventListener("pointerleave", letGo);
  element.addEventListener("pointercancel", letGo);
}

/**
 * Whether the flaps of a frame fly, two presses of fly no more than the double press apart, and when the last lone flap was, which a next one within that time completes.
 * @param {{flaps: number, flapAt: number}} flapping - the frame's new presses of fly and when the last lone one was, ms, -Infinity for none
 * @param {number} now - the frame's time, ms
 * @returns {{flies: boolean, flapAt: number}} whether the guest lifts into a flight or ends it, and when the last lone press was now
 */
export const flapped = ({ flaps, flapAt }, now) => {
  const flies = flaps > 1 || (flaps === 1 && now - flapAt <= FLY.doubleMs);
  if (flies) {
    return { flies, flapAt: -Infinity };
  } else if (!flies && flaps === 1) {
    return { flies, flapAt: now };
  } else if (!flies && flaps === 0) {
    return { flies, flapAt };
  } else {
    throw new Error("unreachable: a frame has no, one or several new presses of fly");
  }
};

/**
 * How far the guest's figure tilts about its feet along its heading, positive tipping its head back: a flying guest leans forward, head down, so it shows the way it flies; every other one by the snow's grade under its skis.
 * @param {SkiPhase} phase - what the guest does
 * @param {number} grade - the snow's grade along its heading under its skis, degrees, none for a guest holding its skis
 * @returns {number} degrees
 */
export const guestTilt = (phase, grade) => grade - Number(phase.kind === "flying") * FLY.leanDeg;

/**
 * Whether a flight can start or end in a phase, the one check of the space bar pressed twice and of the Fly switch: in every phase once the guest has started, on the snow, waiting for or riding a lift, flying or falling, and in none before a start, which has no guest to take off.
 * @param {SkiPhase} phase - what the guest does
 * @returns {phase is Exclude<SkiPhase, {kind: "idle"}>} true where a flight can start or end
 */
export const canTakeFlight = (phase) => phase.kind !== "idle";

/**
 * Where the held controls steer: to the left (-1), the right (1) or straight on (0) where neither or both are held.
 * @param {ReadonlySet<Control>} held - the held controls
 * @returns {-1 | 0 | 1} the steer
 */
const steerOf = (held) => twoWay({ less: held.has("left"), more: held.has("right") });

/**
 * What the held controls ask: the steer, whether forward and backward are held, and the presses of forward since the last step.
 * @param {{held: ReadonlySet<Control>, kicks: number}} controls - the held controls and the presses of forward
 * @returns {import("./ski.mjs").Asked} the controls
 */
const heldAsked = ({ held, kicks }) => ({
  steer: steerOf(held),
  forward: held.has("forward"),
  brake: held.has("brake"),
  kicks,
});

/**
 * How the guest stands now: flying, on its boots holding its skis upright beside it, as it waits for and rides a gondola, and otherwise as its ride or its skis have it.
 * @param {SkiPhase} phase - what the guest does
 * @param {{ride: {lift: {type: import("./planner.mjs").LiftType}, departs: number} | null, clock: number}} now - the guest's ride, null without one, and the time, simulated seconds
 * @returns {import("./ski.mjs").GuestPose} the pose
 */
export const poseIn = (phase, { ride, clock }) => {
  const isFlying = phase.kind === "flying";
  if (isFlying) {
    return "carrying";
  } else if (!isFlying) {
    return guestPose(ride, clock);
  } else {
    throw unreachable(isFlying);
  }
};

/**
 * The standing figure's mesh and mirror for a steer: carving into a turn, a left one mirrored, else running straight.
 * @param {number} steer - the steer, to the left (-1), the right (1) or none (0)
 * @returns {{mesh: Mesh, mirror: number}} the mesh and its mirror across
 */
const poseOf = (steer) => {
  if (steer < 0) {
    return { mesh: SKIER_CARVE_MESH, mirror: -1 };
  } else if (steer > 0) {
    return { mesh: SKIER_CARVE_MESH, mirror: 1 };
  } else if (steer === 0) {
    return { mesh: SKIER_MESH, mirror: 1 };
  } else {
    throw new Error("unreachable: a steer turns left, right or not at all");
  }
};

/**
 * The standing figure's height under the controls as a share of its full height: crouched in a tuck while forward is held.
 * @param {import("./ski.mjs").Asked} asked - what the controls ask of the guest
 * @returns {number} the share
 */
const crouchOf = (asked) => {
  if (asked.forward) {
    return FIGURE.tuckHeight;
  } else if (!asked.forward) {
    return 1;
  } else {
    throw unreachable(asked.forward);
  }
};

/**
 * The simulated seconds of a frame: none while the camera flies to the skier, until its flight ends, so time stands still.
 * @param {number} seconds - the frame's seconds at the chosen speed
 * @param {{now: number, easeUntil: number}} frame - the frame's time and the end of the camera's flight, ms
 * @returns {number} the simulated seconds
 */
const simulatedS = (seconds, { now, easeUntil }) => {
  if (now < easeUntil) {
    return 0;
  } else if (now >= easeUntil) {
    return seconds;
  } else {
    throw new Error("unreachable: a frame comes before the end of the camera's flight or not");
  }
};

/**
 * Where the map shows on leaving the mode: the guest's last place, or the view the mode started from where the guest never stood.
 * @param {[number, number]} center - the view's centre the mode started from, lon and lat
 * @param {LonLatZ | null} lastAt - the guest's last place, null for none
 * @returns {[number, number] | LonLatZ} lon and lat first
 */
const leftAt = (center, lastAt) => {
  if (lastAt === null) {
    return center;
  } else if (lastAt !== null) {
    return lastAt;
  } else {
    throw unreachable(lastAt);
  }
};

/**
 * The standing guest's figure now, at its true size: on its skis running straight or carving as it turns, a left turn mirrored, or braking in a wedge, crouched in a tuck, or on its boots holding its skis upright beside it; the skis on its feet, none while it holds them, and the height of its middle, m.
 * @param {{asked: import("./ski.mjs").Asked, pose: import("./ski.mjs").GuestPose}} guest - what the controls ask of the guest, and how it stands
 * @returns {{mesh: Mesh, skis: Mesh[], scale: [number, number, number], middle: number}} the figure
 */
function figureOf({ asked, pose }) {
  const { mesh, mirror } = poseOf(asked.steer);
  const height = crouchOf(asked);
  const shape = {
    scale: /** @type {[number, number, number]} */ ([mirror, 1, height]),
    middle: (height * FIGURE.m) / 2,
  };
  const isCarrying = pose === "carrying";
  if (isCarrying) {
    return { mesh: SKIER_CARRY_MESH, skis: [], scale: TRUE_SIZE, middle: FIGURE.m / 2 };
  } else if (asked.brake) {
    return { mesh: SKIER_WEDGE_MESH, skis: [SKIS_WEDGE_MESH], ...shape };
  } else if (!asked.brake) {
    return { mesh, skis: [SKIS_MESH], ...shape };
  } else {
    throw new Error("unreachable: the guest holds its skis, brakes or not");
  }
}

/**
 * The silhouettes the casting parts near a point cast, one layer per part.
 * @param {MapLibreMap} map - the map
 * @param {{at: LonLatZ, parts: ReadonlyArray<Part>}} scene - the point and the parts
 * @returns {LayersList} the layers
 */
function standingCastLayers(map, { at: here, parts }) {
  return parts
    .filter((part) => part.casts)
    .map((part) =>
      castLayer(
        `ski-cast-${part.id}`,
        part.mesh,
        part.placed.filter((p) => distanceBetween(here, p.at) <= SHADOW.nearM).flatMap((p) => standing(map, p)),
      ),
    );
}

/**
 * The silhouettes the guest casts: the skier standing on its skis, or seated on its own chair.
 * @param {MapLibreMap} map - the map
 * @param {{where: Along | null, chair: {seats: number, hang: number}[], figure: ReturnType<typeof figureOf>}} guest - the skier, null for none, the seats and hang of the chair it sits on, none standing, and its standing figure
 * @returns {LayersList} the layers
 */
function guestCasts(map, { where, chair, figure }) {
  const shown = [where].filter((point) => point !== null);
  const upright = shown
    .filter(() => chair.length === 0)
    .flatMap((p) =>
      hanging(map, {
        ...standingAt(p.at, p.heading),
        scale: figure.scale,
        middle: figure.middle,
      }),
    );
  const onChair = shown.filter(() => chair.length > 0);
  const sitting = onChair.flatMap((p) => hanging(map, standingAt(p.at, p.heading)));
  const lowered = onChair.flatMap((p) =>
    hanging(map, {
      ...standingAt([p.at[0], p.at[1], p.at[2] - SEAT_M], p.heading),
      middle: SEAT_M,
    }),
  );
  return [
    castLayer("ski-cast-skier", figure.mesh, upright),
    ...figure.skis.map((mesh) => castLayer("ski-cast-skis", mesh, upright)),
    castLayer("ski-cast-seated", SEATED_MESH, sitting),
    ...chair.map(({ seats, hang }) => castLayer("ski-cast-guest-chair", chairOf(seats, "lowered", hang), lowered)),
  ];
}

// CHOICE rendering: a thin round part shows at least this many and at most this many pixels across.
const THIN_PX = Object.freeze({ min: 2, max: 12 });

/**
 * How many pixels a thin round part shows across on the screen at its distance from the camera, never zero, between the least and the most width.
 * @param {MapLibreMap} map - the map
 * @param {{diameter: number, from: LonLatZ, to: LonLatZ}} part - its diameter, m, the camera's point and the part's
 * @returns {number} px
 */
function screenPx(map, { diameter, from, to }) {
  const focal = map.getCanvas().clientHeight / 2 / Math.tan((map.getVerticalFieldOfView() / 2) * RAD_PER_DEG);
  const distance = Math.max(Math.hypot(...metresBetween(from, to), to[2] - from[2]), Number.EPSILON);
  return Math.min(Math.max((focal * diameter) / distance, THIN_PX.min), THIN_PX.max);
}

// CHOICE rendering: a rope is one steel-grey tube of its diameter, never thinner on the screen than this, px.
const ROPE = Object.freeze({ hex: ROPE_HEX, minPx: 2 });

/**
 * The jalons near the guest, each one pole from the snow as drawn up to its reflective top, as wide on the screen as it is at its distance from the camera, fading out towards the farthest shown.
 * @param {MapLibreMap} map - the map
 * @param {{poles: ReadonlyArray<Pole>, at: LonLatZ, eye: LonLatZ}} around - every pole, the guest on the snow and the camera's point
 * @returns {Thin[]} the jalons
 */
function jalonsNear(map, { poles, at, eye }) {
  const distance = (/** @type {Pole} */ pole) => distanceBetween(at, pole.from);
  return poles
    .filter((pole) => !pole.hasPlate && distance(pole) <= JALON.nearM)
    .map((pole) => poleOnSnow(pole, (point) => snowAt(map, point)))
    .map((pole) => {
      const [lon, lat, foot] = pole.from;
      const top = pole.to[2];
      const alpha = Math.round(CHANNEL_MAX * (1 - ramp(distance(pole), JALON.fadeFromM, JALON.nearM)));
      /** @type {LonLatZ[]} */
      const path = [
        [lon, lat, foot],
        [lon, lat, top - JALON.topM],
        [lon, lat, top - JALON.topM + JALON.joinM],
        [lon, lat, top],
      ];
      /** @type {[Rgba, Rgba]} */
      const [shaft, reflector] = [
        [...pole.colour, alpha],
        [...lookup(POLE_TOP_RGB, pole.edge, "pole edge"), alpha],
      ];
      return {
        path,
        colours: [shaft, shaft, reflector, reflector],
        px: screenPx(map, {
          diameter: JALON.m,
          from: eye,
          to: [lon, lat, foot],
        }),
      };
    });
}

/**
 * The snow cannons near the guest, within the trees' distance of it, each standing on the snow as drawn and facing across its piste; one where no terrain is drawn yet stands only once it is, never at a height of its own.
 * @param {MapLibreMap} map - the map
 * @param {{cannons: ReadonlyArray<import("./landscape.mjs").Cannon>, at: LonLatZ}} around - every cannon and the guest on the snow
 * @returns {Placed[]} the cannons near the guest
 */
function cannonsNear(map, { cannons, at }) {
  return cannons
    .filter(({ lon, lat }) => distanceBetween(at, [lon, lat, at[2]]) <= TREE_LOOK.nearM)
    .map(({ lon, lat, heading }) => ({
      foot: /** @type {LonLatZ} */ ([lon, lat, terrainAt(map, [lon, lat])]),
      heading,
    }))
    .filter(({ foot }) => foot[2] > -Infinity)
    .map(({ foot, heading }) => standingAt(foot, heading));
}

/**
 * A layer of thin round parts, the jalons, each a path facing the camera at its own width on the screen and its colours along it.
 * @param {string} id - the layer id
 * @param {Thin[]} parts - the parts
 * @returns {Layer} the layer
 */
function thinLayer(id, parts) {
  return new deck.PathLayer({
    id,
    data: parts,
    getPath: (/** @type {Thin} */ part) => part.path,
    getColor: (/** @type {Thin} */ part) => part.colours,
    getWidth: (/** @type {Thin} */ part) => part.px,
    widthUnits: "pixels",
    jointRounded: true,
    // A part's width faces the camera, so a rope seen edge-on from the snow below never thins into dashes.
    billboard: true,
    parameters: ROPE_PARAMETERS,
  });
}

/**
 * Whether the guest has moved on by the refresh distance from where something around it was drawn last, or nothing was drawn yet.
 * @param {LonLatZ | null} last - where it was drawn, null for never
 * @param {LonLatZ} at - the guest
 * @returns {boolean} true when it is drawn anew
 */
const isStale = (last, at) => last === null || distanceBetween(last, at) >= PISTE.refreshM;

/**
 * The halls round a point, each its station and its room.
 * @param {{rooms: ReadonlyArray<import("./ski.mjs").Room>, stations: ReadonlyArray<Station>}} scene - the stations' rooms and the stations, in one order
 * @param {LonLatZ} at - the point
 * @returns {{station: Station, room: import("./ski.mjs").Room}[]} the halls
 */
const hallsAround = ({ rooms, stations }, at) =>
  rooms
    .map((room, k) => ({ station: itemAt(stations, k), room }))
    .filter(
      ({ station, room }) => lookOf(station.type).station === "hall" && distanceBetween(room.at, at) <= room.reach,
    );

/**
 * The drawn lines in the batches their pistes are handed to the map in: each batch the consecutive lines that start within the same run of the batch's quadrilaterals, with the id of its first quadrilateral, so every quadrilateral of the design keeps its own id.
 * @param {readonly import("./ski.mjs").DrawnLine[]} lines - the drawn lines
 * @param {number} most - the quadrilaterals a batch's lines start within
 * @returns {{batch: import("./ski.mjs").DrawnLine[], first: number}[]} the batches in order
 */
const pisteBatches = (lines, most) => {
  /** @type {number[]} */
  const firsts = [];
  let quads = 0;
  for (const line of lines) {
    firsts.push(quads);
    quads += line.coords.length - 1;
  }
  const batchOf = firsts.map((first) => Math.floor(first / most));
  return [...new Set(batchOf)].map((batch) => ({
    batch: lines.filter((_line, j) => itemAt(batchOf, j) === batch),
    first: itemAt(firsts, batchOf.indexOf(batch)),
  }));
};

/**
 * The heading a guest starts in: along the first slope leaving its node, or the heading it was given where none does.
 * @param {ReadonlyArray<SkiWay>} run - the slopes leaving the node
 * @param {number} heading - the heading given
 * @returns {number} degrees
 */
const startHeading = (run, heading) => {
  const sloped = run.length > 0;
  if (sloped) {
    return headingOf(itemAt(run, 0));
  } else if (!sloped) {
    return heading;
  } else {
    throw unreachable(sloped);
  }
};

/**
 * Grade a map's terrain mesh with a design's ground, its lakes and earthwork, or show the planner's own terrain again, and release the framebuffer binding the old mesh leaves: a new mesh deletes the map's render-to-texture framebuffers, one of them still bound in deck's record of the context's state until the map binds another, so a pick before the map draws again, that of the very click that started the guest, would restore the deleted one.
 * @param {MapLibreMap} map - the map
 * @param {{grade: (ground: import("./protocol.mjs").SceneGround | null) => void, ground: import("./protocol.mjs").SceneGround | null}} swap - grades the mesh, and the ground, null for the planner's own terrain
 */
function swapTerrain(map, { grade, ground }) {
  grade(ground);
  // Regression: every entry after the first warned "bindFramebuffer: attempt to use a deleted object" three times. WebGL already unbinds a deleted framebuffer; binding none through the context tells deck's record so too.
  const gl = present(map.getCanvas().getContext("webgl2"), "the map's WebGL2 context");
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
}

/**
 * The ground a design's scene is graded with: the planner's lakes, whose basins come first, and its earthwork, on tiles as deep as the device's memory budget holds.
 * @param {SkiSigns} signs - the design's signs
 * @returns {import("./protocol.mjs").SceneGround} the ground
 */
function groundOf(signs) {
  return { earthwork: signs.earthwork, lakes: signs.lakes, zoom: skiTerrainZoom(deviceGib(navigator)) };
}

// What a ride's countdown names, by what it counts down to.
const COUNTDOWN_WORD = Object.freeze({ departure: "Departs", arrival: "Arrives" });

/**
 * The line of a guest's ride countdown at a time, in whole seconds as the lift details show a ride time; none while it skis.
 * @param {import("./ski.mjs").Ride | null} ride - the ride, null while the guest skis
 * @param {number} clock - simulated seconds
 * @returns {string} e.g. "⏳ Departs in 0:12 min"
 */
export const countdownLine = (ride, clock) => {
  if (ride === null) {
    return "";
  } else if (ride !== null) {
    const { to, seconds } = countdownOf(ride, clock);
    return `⏳ ${lookup(COUNTDOWN_WORD, to, "countdown")} in ${fmtDuration(seconds)}`;
  } else {
    throw unreachable(ride);
  }
};

/**
 * End the loading screen of a scene that loads, when it is loaded or the guest leaves before.
 * @param {{isLoading: boolean}} scene - whether the scene loads, which this clears
 * @param {SceneLoading} loading - the loading screen
 */
const endLoading = (scene, loading) => {
  const { isLoading } = scene;
  scene.isLoading = false;
  if (isLoading) {
    loading.finish();
  } else if (!isLoading) {
    // No scene loads.
  } else {
    throw unreachable(isLoading);
  }
};

/**
 * Move the loading screen on through the scene's parts in their order, the first one still loading by its share, and end it once all of them are loaded, telling the panel, which shows the 3D view's own controls from then on.
 * @param {{isLoading: boolean}} scene - whether the scene loads
 * @param {{loading: SceneLoading, onChange: () => void, parts: readonly (readonly [import("./loading.mjs").Stage, number])[]}} screen - the loading screen, what tells the panel, and each part of the scene in order by its stage, with the share of it loaded, 1 once it is loaded
 */
const showLoaded = (scene, { loading, onChange, parts }) => {
  // A part ticks its step once it and every part before it are loaded, so the steps run in order and never go back; the parts load at once, so only the first one still loading moves the bar.
  const pending = parts.findIndex(([, share]) => share < 1);
  const isLoaded = pending === -1;
  if (isLoaded) {
    for (const [stage] of parts) {
      loading.update(stage, PERCENT);
    }
    endLoading(scene, loading);
    onChange();
    loading.loaded();
  } else if (!isLoaded) {
    for (const [stage] of parts.slice(0, pending)) {
      loading.update(stage, PERCENT);
    }
    const [stage, share] = itemAt(parts, pending);
    loading.update(stage, PERCENT * share);
  } else {
    throw unreachable(isLoaded);
  }
};

/**
 * The share of the scene's graded terrain and forest floor tiles loaded: each tile asked for since the grading counts once answered, and the map's drawing of every tile of its view at rest counts once more and alone completes it, so the step never ticks while the map still draws or moves; the camera's flight comes first, so by then the map has asked for the tiles of its view.
 * @param {Readonly<import("./map.mjs").TileTally>} tally - the scene's tiles asked for and answered
 * @param {MapLibreMap} map - the map that draws them
 * @returns {number} the share, from 0 to 1
 */
const tilesShare = ({ requested, answered }, map) => {
  const isDrawn = map.areTilesLoaded() && !map.isMoving();
  if (isDrawn) {
    return 1;
  } else if (!isDrawn) {
    return answered / (requested + 1);
  } else {
    throw unreachable(isDrawn);
  }
};

/**
 * A live line of the panel, which the simulator updates every frame: a paragraph of text, or a block where it holds blocks of its own, as the sign ahead's boards.
 * @template {"p" | "div"} T
 * @param {T} tag - its element, a paragraph or a block
 * @param {string} kind - its class besides the panel's info line
 * @returns {HTMLElementTagNameMap[T]} the line
 */
const liveLine = (tag, kind) => Object.assign(document.createElement(tag), { className: `info ${kind}` });

/**
 * Start the simulator on a map and its deck overlay.
 * @param {MapLibreMap} map - the map
 * @param {{setLayers: (layers: LayersList, effects: import("./layers.mjs").Effects) => void, onChange: () => void, freePadding: () => Padding, grade: (ground: import("./protocol.mjs").SceneGround | null) => void, tiles: () => Readonly<import("./map.mjs").TileTally>, landscape: import("./layers.mjs").SceneLandscape, loading: SceneLoading}} host - draws the simulator's deck layers instead of the overlay's own under the simulator's sun, none and no sun to show the overlay's own again, is told when the skier sets off on another object, so the panel shows it, gives the part of the map the menu and the card leave free, grades the terrain mesh with the planner's ground, its lakes and earthwork, null for the planner's own terrain again, counts the scene's graded terrain and forest floor tiles asked for and answered since, shows the loaded terrain's landscape, its forest floor and trees and its lakes, in the scene only, and shows the loading screen of a scene until all of it is loaded
 */
export const createSkier = (
  map,
  { setLayers, onChange, freePadding, grade: gradeTerrain, tiles: sceneTiles, landscape, loading },
) => {
  const sim = {
    /** @type {SkiSigns | null} */
    signs: null,
    /** @type {State | null} */
    state: null,
    /** @type {SkiPhase} */
    phase: { kind: "idle" },
    /** @type {number} */
    speed: SPEED.normal,
    // The guest's speed the readout shows, m/s, held while no simulated time passes.
    shownSpeed: 0,
    /** @type {import("./ski.mjs").Skiing} */
    skier: { at: [0, 0, 0], heading: 0, velocity: 0 },
    /** @type {import("./ski.mjs").Ride | null} */
    ride: null,
    // Every run's ways, which tell the run the guest skis, and the lifts it may board where it is now.
    /** @type {SkiWay[]} */
    runs: [],
    /** @type {import("./ski.mjs").Offer[]} */
    boardings: [],
    clock: 0,
    // The camera's heading, eased after the guest's, the view's turn round the guest by mouse or finger, sideways and up, degrees, and the share of the chase distance the wheel, a trackpad or a pinch sets.
    bearing: 0,
    look: 0,
    tilt: 0,
    zoom: MIDDLE_ZOOM,
    // The mouse or the fingers turning or zooming the view: where each pointer was last, px, and the spread of two fingers when they met with the zoom then.
    /** @type {Map<number, {x: number, y: number}>} */
    pointers: new Map(),
    /** @type {{spread: number, zoom: number} | null} */
    pinch: null,
    /** @type {Pole[]} */
    poles: [],
    // The snow cannons that stand along the slopes' left edges, placed once per entry.
    /** @type {import("./landscape.mjs").Cannon[]} */
    cannons: [],
    /** @type {Station[]} */
    stations: [],
    /** @type {import("./ski.mjs").Room[]} */
    rooms: [],
    // The lifts' towers and the pistes, which the towers' pads mark, placed once per design, and the ropes' layer.
    /** @type {Pylon[]} */
    pylons: [],
    /** @type {import("./ski.mjs").Ribbon[]} */
    ribbons: [],
    /** @type {LayersList} */
    markers: [],
    // The towers on their plinths and the stations on their legs on the terrain as drawn, laid anew whenever more terrain is drawn.
    /** @type {Part[]} */
    groundParts: [],
    /** @type {LayersList} */
    grounded: [],
    // The halls' glass on the terrain as drawn, laid with them and drawn last, its layers made anew every frame.
    /** @type {Part[]} */
    groundGlass: [],
    groundStale: true,
    // Where the silhouettes of the parts near the guest were laid last and their layers.
    /** @type {LonLatZ | null} */
    castsAt: null,
    /** @type {LayersList} */
    castLayers: [],
    // The runs' drawn lines, which the pistes and the corduroy follow.
    /** @type {import("./ski.mjs").DrawnLine[]} */
    lines: [],
    // The piste batches still to drape, the next last, one a frame once its source is ready: whether the map has taken the batch before, and the handing over; and how many the scene drapes in all.
    /** @type {{isReady: () => boolean, hand: () => void}[]} */
    drapes: [],
    drapeCount: 0,
    // The plates whose faces show, the plates in sight they were drawn among, and their layers; where the corduroy, the jalons and the plates in sight were drawn last, when more terrain was drawn since, the plates in sight on the snow, and their layers.
    plateKeys: "",
    /** @type {Pole[]} */
    plateSeen: [],
    /** @type {LayersList} */
    plateLayers: [],
    /** @type {LonLatZ | null} */
    nearAt: null,
    nearDrawnMs: 0,
    terrainMs: 0,
    /** @type {Pole[]} */
    seenPlates: [],
    /** @type {LayersList} */
    nearLayers: [],
    // Where the camera stood last, which sets how wide the jalons near the guest show; null before the first view.
    /** @type {LonLatZ | null} */
    eye: null,
    // Where the guest was last, which leaving shows.
    /** @type {LonLatZ | null} */
    lastAt: null,
    /** @type {Map<string, SkiLift>} */
    lifts: new Map(),
    /** @type {Map<string, Slope>} */
    slopes: new Map(),
    // Each type and size of carrier of the design, one layer each.
    /** @type {{key: string, type: import("./planner.mjs").LiftType, persons: number, hang: number}[]} */
    carrierKinds: [],
    // The junctions where slopes meet and their signposts, laid out once each.
    /** @type {Junction[]} */
    junctions: [],
    /** @type {Map<string, LaidSign>} */
    signCache: new Map(),
    // The names on the stations' walls near the guest, laid out once each until more terrain is drawn.
    /** @type {Map<string, StationName>} */
    nameCache: new Map(),
    /** @type {Set<Control>} */
    held: new Set(),
    // The presses of forward since the last step, any number of them one skating push, and those of fly since the last frame with when the last lone one was, ms.
    kicks: 0,
    flaps: 0,
    flapAt: -Infinity,
    /** @type {number | null} */
    frame: null,
    // Whether the scene still loads behind its loading screen, where the guest and every carrier stand still and the controls steer nothing.
    isLoading: false,
    // Whether the panel is folded in the scene, never on an entry.
    isFolded: false,
    // The share of the scene's layers the last frame drew, 1 once it drew every one.
    layersShown: 0,
    last: 0,
    // What the map held on entering, which leaving puts back, and until when the camera flies to the skier, ms.
    /** @type {Saved | null} */
    saved: null,
    easeUntil: 0,
    // How many of the simulator's layers are drawn: they join one per frame after a start.
    revealed: 0,
    // The map's own pitch limit, which leaving restores once the camera is back, even after a quick start again.
    freeMaxPitch: map.getMaxPitch(),
  };
  const screen = onScreenControls(map.getContainer());
  // The live lines of the guest's speed and elevation, of its ride's countdown, which the panel shows while it rides, and of the sign ahead, which it shows while it skis.
  const [readout, countdown, signAheadLine] = [
    liveLine("p", "ski-readout"),
    liveLine("p", "ski-countdown"),
    liveLine("div", "ski-sign-ahead"),
  ];
  // The textures the scene draws its corduroy and its snow lips with, and its one sun and the sky's light, which every mesh takes while the simulator runs.
  /** @type {{corduroy: HTMLCanvasElement, lip: HTMLCanvasElement, sunlight: import("./layers.mjs").Effects}} */
  const textures = {
    corduroy: fadedTexture(CORD_TEXTURE, (across) => cordAlpha(across)),
    lip: fadedTexture({ px: POWDER.lipPx, rows: POWDER.lipPx, hex: SNOW_HEX.lit }, (across) => 1 - across),
    sunlight: [
      new deck.LightingEffect({
        sky: new deck.AmbientLight({
          color: rgbOf(SUN.skyHex),
          intensity: SUN.sky,
        }),
        sun: new deck.DirectionalLight({
          color: rgbOf(SUN.hex),
          intensity: SUN.intensity,
          direction: [itemAt(SUN_RAY, 0), itemAt(SUN_RAY, 1), itemAt(SUN_RAY, 2)],
        }),
      }),
    ],
  };
  wireControls();

  /**
   * Every lift of the skied state on its rope, in the state's order.
   * @returns {SkiLift[]} the lifts
   */
  function skiLifts() {
    return present(sim.state, "the skied state").lifts.map((lift) => known(sim.lifts, lift.id));
  }

  /**
   * The ways out of a node, none where no way leads on.
   * @param {string} node - the node
   * @returns {SkiWay[]} its ways
   */
  function waysOf(node) {
    const signs = present(sim.signs, "the ski signs");
    const isListed = Object.hasOwn(signs.nodes, node);
    if (isListed) {
      return lookup(signs.nodes, node, "ski node").ways;
    } else if (!isListed) {
      return [];
    } else {
      throw new Error("unreachable: a node is listed or not");
    }
  }

  /**
   * The run the guest skis, none off the pistes, on a ride and before the start.
   * @returns {SkiWay | null} the run
   */
  function ownRun() {
    const { phase } = sim;
    switch (phase.kind) {
      case "skiing": {
        return phase.way;
      }
      case "riding":
      case "flying":
      case "falling":
      case "idle": {
        return null;
      }
      default: {
        throw unreachable(phase);
      }
    }
  }

  /**
   * The signposts of the junctions near the guest, each laid out once, one more each frame, each standing every frame on the snow as drawn under it, so it stands on the final graded terrain once all of it is drawn, and none where no terrain is drawn under it yet.
   * @param {Along | null} where - the guest, null for none
   * @returns {{key: string, post: Signpost}[]} the signposts
   */
  function signpostsNear(where) {
    const near = [where]
      .filter((point) => point !== null)
      .flatMap((point) => sim.junctions.filter(({ sign }) => distanceBetween(sign.at, point.at) <= SIGN_NEAR_M))
      .map((junction) => ({ junction, snow: terrainAt(map, junction.sign.at) }))
      .filter(({ snow }) => snow > -Infinity);
    // At most one signpost is laid out anew per frame, so drawing their atlases never blocks the page in one long task.
    return [
      ...near.filter(({ junction }) => sim.signCache.has(junction.key)),
      ...near.filter(({ junction }) => !sim.signCache.has(junction.key)).slice(0, 1),
    ].map(({ junction, snow }) => {
      const [lon, lat] = junction.sign.at;
      return {
        key: junction.key,
        post: {
          ...memo(sim.signCache, junction.key, () => signpostOf(sim, junction.sign)),
          foot: /** @type {LonLatZ} */ ([lon, lat, snow]),
        },
      };
    });
  }

  /**
   * The names on the walls of the stations near the guest, each laid out once, one more each frame; none on a bull wheel.
   * @param {Along | null} where - the guest, null for none
   * @returns {StationName[]} the names
   */
  function stationNamesNear(where) {
    const near = [where]
      .filter((point) => point !== null)
      .flatMap((point) =>
        sim.stations.filter(
          (station) => lookOf(station.type).station !== "wheel" && distanceBetween(station.at, point.at) <= SIGN_NEAR_M,
        ),
      );
    const laid = near.filter(({ key }) => sim.nameCache.has(key));
    return [...laid, ...near.filter(({ key }) => !sim.nameCache.has(key)).slice(0, 1)].map((station) =>
      memo(sim.nameCache, station.key, () => stationNameOf(map, station)),
    );
  }

  /**
   * The guest on its ride, facing the way it rides: towed on the snow under its T-bar, waiting on the snow under a hood for its chair or cabin, or on its carrier's floor, a shuttle's standing at its platform.
   * @param {import("./ski.mjs").Ride} ride - the ride
   * @returns {Along} where the guest is
   */
  function onRide(ride) {
    const look = lookOf(ride.lift.type);
    const { at, heading } = riderAt(ride, sim.clock);
    const onFoot = isOnFoot({ lift: ride.lift, departed: sim.clock >= ride.departs });
    if (onFoot) {
      return { at: onSnow(map, at), heading };
    } else if (!onFoot) {
      return aboard(ride, { at: [at[0], at[1], at[2] + look.floor], heading });
    } else {
      throw unreachable(onFoot);
    }
  }

  /**
   * The guest on its carrier's floor, or, while its shuttle's cabin has not yet docked in the hall, on the hall's snow just behind the back of the cabin docking on its track, facing the line the cabin comes in on.
   * @param {import("./ski.mjs").Ride} ride - the ride
   * @param {Along} floor - the carrier's floor and heading
   * @returns {Along} where the guest is
   */
  function aboard(ride, floor) {
    const { dock, waits } = waitingFor(ride);
    const halls = hallsAround(sim, dock);
    const inHall = waits && halls.length > 0;
    if (inHall) {
      const { heading } = itemAt(halls, 0).station;
      return {
        at: onSnow(map, stationPoint({ at: dock, heading }, { x: 0, y: -TRAM_WAIT_BEHIND_M })),
        heading,
      };
    } else if (!inHall) {
      return floor;
    } else {
      throw unreachable(inHall);
    }
  }

  /**
   * Where a shuttle's cabin docks at the guest's boarding station, the cabin's place when it departs, and whether the guest still waits for it there: from boarding until the cabin has docked, wherever it is on the line meanwhile.
   * @param {import("./ski.mjs").Ride} ride - the ride
   * @returns {{dock: LonLatZ, waits: boolean}} the docking point and whether the guest waits
   */
  function waitingFor(ride) {
    const dock = carrierAt(ride.lift, ridePlace(ride, ride.departs)).at;
    const shuttle = ride.lift.headway === null;
    const waits = shuttle && sim.clock < ride.departs - present(ride.lift.dwell, "a shuttle's dwell");
    return { dock, waits };
  }

  /**
   * The guest now: on its skis on the snow as drawn under it this frame, on its ride, or flying or falling through the air.
   * @returns {Along | null} where the guest is, null before the start
   */
  function guest() {
    const { phase } = sim;
    switch (phase.kind) {
      case "skiing": {
        // Regression: the guest stood at the height of the snow drawn at its last step, so deeper graded tiles drawn after a start or while paused sank it into the station platform.
        const [lon, lat] = sim.skier.at;
        return { at: [lon, lat, snowAt(map, sim.skier.at) + SKIS.clearM], heading: sim.skier.heading };
      }
      case "riding": {
        return onRide(present(sim.ride, "the ride"));
      }
      case "flying":
      case "falling": {
        return { at: sim.skier.at, heading: sim.skier.heading };
      }
      case "idle": {
        return null;
      }
      default: {
        throw unreachable(phase);
      }
    }
  }

  /**
   * The lift the guest rides now and how: none while skiing.
   * @returns {{lift: SkiLift, departed: boolean}[]} the ride, or none
   */
  function riding() {
    return [sim.ride]
      .filter((ride) => ride !== null)
      .map((ride) => ({
        lift: ride.lift,
        departed: sim.clock >= ride.departs,
      }));
  }

  /**
   * The seats and hang of the chair the guest sits on once its chair has left, none otherwise.
   * @returns {{seats: number, hang: number}[]} the chair, or none
   */
  const seatedOn = () =>
    riding()
      .filter(() => poseIn(sim.phase, sim) === "seated")
      .map(({ lift }) => ({ seats: lift.persons, hang: hangOf(lift) }));

  /**
   * The guest's own carrier once it left, when it is drawn apart from the others: its chair with the bar lowered, or its T-bar reaching down to it.
   * @returns {{lift: SkiLift, place: import("./ski.mjs").CarrierPlace}[]} the carrier, or none
   */
  const ownCarrier = () =>
    riding()
      .filter(({ lift, departed }) => departed && (lift.type === "chairlift" || lookOf(lift.type).towed))
      .map(({ lift }) => ({
        lift,
        place: ridePlace(present(sim.ride, "the ride"), sim.clock),
      }));

  /**
   * The carriers of every lift near the view's centre now, without the guest's own chair or T-bar.
   * @returns {Carrier[]} the carriers
   */
  function carriersNow() {
    const { lng, lat } = map.getCenter();
    const near = {
      at: /** @type {LonLatZ} */ ([lng, lat, map.getCenterElevation()]),
      reach: CARRIER_DRAW_M,
    };
    const own = ownCarrier();
    const isOwn = (/** @type {SkiLift} */ lift, /** @type {import("./ski.mjs").CarrierPlace} */ place) =>
      own.some(
        (o) => o.lift.id === lift.id && o.place.strand === place.strand && Math.abs(o.place.s - place.s) < OWN_M,
      );
    return skiLifts().flatMap((lift) =>
      carrierPlacesNear(lift, sim.clock, near)
        .filter((place) => !isOwn(lift, place))
        .map((place) => carrierAt(lift, place)),
    );
  }

  /**
   * The guest's own hanger once it tows: its head on the rope, its T-bar or J-bar by the persons it tows at the guest's hips, one layer for each, and its cord drawn out between them.
   * @param {Along | null} where - the guest, null for none
   * @returns {LayersList} the layers
   */
  function ownTbarLayers(where) {
    const towing = ownCarrier()
      .filter(({ lift }) => lookOf(lift.type).towed)
      .flatMap(({ lift, place }) =>
        [where].filter((point) => point !== null).map((point) => ({ point, head: carrierAt(lift, place) })),
      );
    const eye = present(sim.eye, "the camera's point");
    return [
      partLayer({
        id: "ski-own-tbar-head",
        mesh: TOW_HEAD_MESH,
        placed: towing.map(({ head }) => standingAt([head.at[0], head.at[1], head.at[2] + head.hang], head.heading)),
        casts: false,
      }),
      ...TOW_BARS.map(({ persons, mesh }) =>
        partLayer({
          id: `ski-own-tbar-bar-${String(persons)}`,
          mesh,
          placed: towing
            .filter(({ head }) => head.persons === persons)
            .map(({ point }) => standingAt([point.at[0], point.at[1], point.at[2] - SKIS.clearM], point.heading)),
          casts: false,
        }),
      ),
      thinLayer(
        "ski-own-tbar-cord",
        towing.map(({ point, head }) => {
          /** @type {Rgba} */
          const colour = [...rgbOf(TOW_CORD.hex), CHANNEL_MAX];
          return {
            path: [
              [head.at[0], head.at[1], head.at[2] + head.hang - HANGER_BOX_BELOW_M],
              [point.at[0], point.at[1], point.at[2] - SKIS.clearM + TOW_CORD.end],
            ],
            colours: [colour, colour],
            px: screenPx(map, {
              diameter: 2 * TOW_CORD.r,
              from: eye,
              to: point.at,
            }),
          };
        }),
      ),
    ];
  }

  /**
   * What the controls ask of the guest now: only a skiing guest steers, pushes on and brakes; flying, it stands as in a gondola while the held controls fly it.
   * @returns {import("./ski.mjs").Asked} the controls
   */
  function asked() {
    const isSkiing = sim.phase.kind === "skiing";
    if (isSkiing) {
      return heldAsked(sim);
    } else if (!isSkiing) {
      return UNASKED;
    } else {
      throw unreachable(isSkiing);
    }
  }

  /**
   * The layers of the guest: the figure standing on its skis, which follow the snow, or on its boots holding its skis, or seated on its own chair with the bar lowered.
   * @param {Along | null} where - the guest, null for none
   * @returns {LayersList} the layers
   */
  function guestLayers(where) {
    const shown = [where].filter((point) => point !== null);
    const chair = seatedOn();
    const upright = shown.filter(() => chair.length === 0);
    const controls = asked();
    const figure = figureOf({ asked: controls, pose: poseIn(sim.phase, sim) });
    // A guest on its skis leans with the snow under them, one holding its skis stands upright, and a flying one leans forward.
    const tilt = guestTilt(
      sim.phase,
      upright
        .filter(() => figure.skis.length > 0)
        .map((p) => gradeAt(p.at, { heading: p.heading, snow: (at) => snowAt(map, at) }))
        .reduce((sum, grade) => sum + grade, 0),
    );
    const lean = controls.steer * FIGURE.leanDeg;
    const ownChair = shown
      .filter(() => chair.length > 0)
      .map((p) => standingAt([p.at[0], p.at[1], p.at[2] - SEAT_M], p.heading));
    return [
      ...figure.skis.map(
        (mesh) =>
          new deck.SimpleMeshLayer({
            id: "ski-skis",
            data: upright,
            mesh,
            getPosition: (/** @type {Along} */ p) => p.at,
            getOrientation: (/** @type {Along} */ p) => [lean, -p.heading, tilt],
            getScale: TRUE_SIZE,
            getColor: WHITE,
            material: MATERIAL.plain,
          }),
      ),
      ...chair.map(({ seats, hang }) =>
        partLayer({
          id: "ski-guest-chair",
          mesh: chairOf(seats, "lowered", hang),
          placed: ownChair,
          casts: false,
        }),
      ),
      partLayer({
        id: "ski-skier-seated",
        mesh: SEATED_MESH,
        placed: shown.filter(() => chair.length > 0).map((p) => standingAt(p.at, p.heading)),
        casts: false,
      }),
      new deck.SimpleMeshLayer({
        id: "ski-skier",
        data: upright,
        mesh: figure.mesh,
        getPosition: (/** @type {Along} */ p) => p.at,
        getOrientation: (/** @type {Along} */ p) => [lean, -p.heading, tilt],
        getScale: figure.scale,
        getColor: WHITE,
        material: MATERIAL.plain,
      }),
      ...ownTbarLayers(where),
    ];
  }

  /**
   * The plates' layers: the faces of the plates near the guest from an atlas drawn for them, and plain discs for the rest.
   * @param {Along | null} where - the skier, null for none
   * @returns {LayersList} the layers
   */
  function plateLayers(where) {
    const plates = sim.seenPlates;
    const near = [where]
      .filter((point) => point !== null)
      .flatMap((point) => {
        const distance = (/** @type {Pole} */ p) => distanceBetween(p.plate, point.at);
        return plates
          .filter((p) => distance(p) <= PLATE.nearM)
          .toSorted((a, b) => distance(a) - distance(b))
          .slice(0, PLATE.slots);
      });
    const keys = [...new Set(near.map((p) => p.key))];
    const key = keys.join("\n");
    const isDrawn = key === sim.plateKeys && plates === sim.plateSeen && sim.plateLayers.length > 0;
    if (isDrawn) {
      return sim.plateLayers;
    } else if (!isDrawn) {
      sim.plateKeys = key;
      sim.plateSeen = plates;
      sim.plateLayers = buildPlateLayers(plates, near, keys);
      return sim.plateLayers;
    } else {
      throw unreachable(isDrawn);
    }
  }

  /**
   * The towers and the stations, laid anew on the terrain as drawn whenever more terrain is drawn: every tower on its plinth on the snow, the housings on their legs, the open bull wheels on their columns and the halls on their columns and back walls, and the stations' rooms and the halls' glass with them.
   * @returns {LayersList} the layers
   */
  function groundLayers() {
    const stale = sim.groundStale;
    if (stale) {
      sim.rooms = sim.stations.map((station) => roomOf(map, station));
      const halls = hallParts(map, sim.stations);
      sim.groundParts = [
        ...towerParts(map, sim.pylons, { ribbons: sim.ribbons, merge: present(sim.signs, "the ski signs").board_m }),
        ...housingParts(map, sim.stations),
        ...wheelParts(map, sim.stations),
        ...portalParts(present(sim.signs, "the ski signs").tunnels),
        ...halls.opaque,
      ];
      sim.grounded = sim.groundParts.map((part) => partLayer(part));
      sim.groundGlass = halls.glass;
      sim.groundStale = false;
      sim.castsAt = null;
      sim.nameCache = new Map();
      return sim.grounded;
    } else if (!stale) {
      return sim.grounded;
    } else {
      throw unreachable(stale);
    }
  }

  /**
   * The silhouettes the parts near the guest cast, laid anew once the guest moved on by the refresh distance or more terrain is drawn.
   * @param {Along | null} where - the skier, null for none
   * @returns {LayersList} the layers
   */
  function standingCasts(where) {
    // The layers near the guest drawn anew in this very frame put the shadows off to the next, so the two never share one frame's time.
    if (where === null || sim.nearAt === where.at) {
      return sim.castLayers;
    } else if (isStale(sim.castsAt, where.at)) {
      sim.castsAt = where.at;
      // The turning bull wheels cast the silhouette of their wheel as it stands now.
      sim.castLayers = standingCastLayers(map, {
        at: where.at,
        parts: [...sim.groundParts, bullWheelsAt(sim.stations, sim.clock)],
      });
      return sim.castLayers;
    } else if (!isStale(sim.castsAt, where.at)) {
      return sim.castLayers;
    } else {
      throw new Error("unreachable: the guest moved on or not, or the layers near it were drawn anew in this frame");
    }
  }

  /**
   * The layers drawn anew around the guest: the corduroy and the snow lips near it, the jalons fading with their distance from it, and the plates in sight, every foot on the snow as drawn.
   * @param {Along | null} where - the skier, null for none
   * @returns {LayersList} the layers
   */
  function nearLayers(where) {
    // Drawn anew once the guest moved on by the refresh distance, or once more terrain was drawn since, at most once per terrain refresh.
    const isFresh =
      where !== null &&
      (isStale(sim.nearAt, where.at) ||
        (sim.terrainMs > sim.nearDrawnMs && performance.now() - sim.nearDrawnMs >= PISTE.terrainMs));
    if (isFresh) {
      sim.nearAt = where.at;
      sim.nearDrawnMs = performance.now();
      const at = /** @type {LonLatZ} */ ([where.at[0], where.at[1], snowAt(map, where.at)]);
      const eye = present(sim.eye, "the camera's point");
      const snow = (/** @type {LonLatZ} */ point) => snowAt(map, point);
      sim.seenPlates = sim.poles.filter((pole) => pole.hasPlate).map((pole) => poleOnSnow(pole, snow));
      const lines = ownLineFirst({
        way: ownRun(),
        slopes: present(sim.state, "the skied state").slopes,
        lines: sim.lines,
      });
      sim.nearLayers = [
        new deck.SimpleMeshLayer({
          id: "ski-corduroy",
          data: [{ at }],
          mesh: corduroyMesh(lines, { at, snow, sun: SUN_TOWARDS }),
          texture: textures.corduroy,
          textureParameters: CORD_SAMPLER,
          getPosition: (/** @type {{at: LonLatZ}} */ d) => d.at,
          material: MATERIAL.flat,
          parameters: ON_SNOW_PARAMETERS,
        }),
        new deck.SimpleMeshLayer({
          id: "ski-lip",
          data: [{ at }],
          mesh: lipMesh(lines, { at, snow }),
          texture: textures.lip,
          textureParameters: LIP_SAMPLER,
          getPosition: (/** @type {{at: LonLatZ}} */ d) => d.at,
          material: MATERIAL.lip,
          parameters: ON_SNOW_PARAMETERS,
        }),
        thinLayer("ski-poles", jalonsNear(map, { poles: sim.poles, at, eye })),
        partLayer({
          id: "ski-cannons",
          mesh: CANNON_MESH,
          placed: cannonsNear(map, { cannons: sim.cannons, at }),
          casts: false,
        }),
        partLayer({
          id: "ski-plate-poles",
          mesh: PLATE_POLE_MESH,
          placed: sim.seenPlates.map((p) => standingAt(p.from, 0)),
          casts: false,
        }),
      ];
      return sim.nearLayers;
    } else if (!isFresh) {
      return sim.nearLayers;
    } else {
      throw unreachable(isFresh);
    }
  }

  /**
   * Show the guest's speed over the snow or on its ride, from how far it moved in the frame's simulated time, held while no simulated time passes, paused or while the camera flies to the guest, and its elevation; nothing without a guest.
   * @param {Along | null} where - the guest, null for none
   * @param {number} simS - the frame's simulated seconds
   */
  function showReadout(where, simS) {
    const last = sim.lastAt;
    const speedOf = (/** @type {Along} */ point) => {
      if (last === null) {
        return 0;
      } else if (simS > 0) {
        return Math.hypot(distanceBetween(point.at, last), point.at[2] - last[2]) / simS;
      } else if (simS <= 0) {
        return sim.shownSpeed;
      } else {
        throw new Error("unreachable: a last place exists or not, and simulated time passes or not");
      }
    };
    if (where === null) {
      readout.textContent = "";
    } else if (where !== null) {
      sim.shownSpeed = speedOf(where);
      readout.textContent = `⏲️ ${String(Math.round(sim.shownSpeed * KMH_PER_M_S))} km/h · ${ELEVATION_EMOJI} ${String(Math.round(where.at[2]))} m`;
    } else {
      throw unreachable(where);
    }
  }

  /**
   * Draw the markers, the carriers, the guest and the sign, and follow the guest with the camera.
   * @param {number} realS - the real seconds since the last frame
   * @param {number} movedS - the seconds the guest moved in this frame, the real ones during a flight
   */
  function draw(realS, movedS) {
    const where = guest();
    showReadout(where, movedS);
    // The countdown runs on the simulated clock, so it holds while no simulated time passes.
    countdown.textContent = countdownLine(sim.ride, sim.clock);
    showSignAhead(
      signAheadLine,
      signAhead(sim, { junctions: sim.junctions, way: skiedWay(sim.phase), at: sim.skier.at }),
    );
    if (where === null) {
      // Without a guest the camera keeps the guest's last place.
    } else if (where !== null) {
      sim.lastAt = where.at;
    } else {
      throw unreachable(where);
    }
    const groups = carrierGroups(sim.carrierKinds, carriersNow());
    const { bodies, glass } = carrierLayers(groups);
    // The corduroy lies over the silhouettes, so its ribs show in a shadow too; the layers near the guest are drawn anew before the shadows, which then wait a frame.
    const near = nearLayers(where);
    const figure = figureOf({ asked: asked(), pose: poseIn(sim.phase, sim) });
    const layers = [
      ...landscape.layers(where),
      ...sim.markers,
      ...groundLayers(),
      ...standingCasts(where),
      ...carrierCasts(map, { where, groups }),
      ...guestCasts(map, { where, chair: seatedOn(), figure }),
      ...near,
      ...bodies,
      // The bull wheels turn with their ropes, so they are laid anew every frame.
      partLayer(bullWheelsAt(sim.stations, sim.clock)),
      ...plateLayers(where),
      ...signpostsNear(where).flatMap((signpost) => signLayers(map, signpost)),
      ...stationNamesNear(where).map((name) => nameLayer(name)),
      ...guestLayers(where),
      // Regression: the hall glass's layers were kept across frames, so a frame that revealed fewer layers dropped them and the next one initialised the same layer again, a deck.gl assertion.
      ...sim.groundGlass.map((part) => glassLayer(part.id, { mesh: part.mesh, data: part.placed })),
      ...glass,
    ];
    // The pistes are draped one batch a frame, each once the map has taken the one before, so building and handing them to the map never blocks the page in one long task.
    const drape = sim.drapes.at(-1);
    if (drape === undefined) {
      // Every piste batch is draped.
    } else if (drape.isReady()) {
      sim.drapes.pop();
      drape.hand();
    } else if (!drape.isReady()) {
      // The map still takes the batch before.
    } else {
      throw new Error("unreachable: a piste batch is ready or not");
    }
    // One more layer joins each frame after a start, so compiling their shaders never blocks the page in one long task; the first frame draws one already, so the overlay's own layers never show in the scene.
    sim.revealed = Math.min(sim.revealed + 1, layers.length);
    sim.layersShown = sim.revealed / layers.length;
    setLayers(layers.slice(0, sim.revealed), textures.sunlight);
    follow(where, realS);
  }

  /**
   * Turn the camera behind the guest, smoothly towards its heading turned by the view's look, and follow it there, skiing, waiting or riding alike.
   * @param {Along | null} where - the guest, null for none
   * @param {number} realS - the real seconds since the last frame
   */
  function follow(where, realS) {
    if (where === null || sim.last < sim.easeUntil) {
      // No guest to follow, or the camera still flies to it.
    } else if (where !== null) {
      const ease = 1 - Math.exp(-CAMERA.turnPerS * realS);
      sim.bearing += ease * turn(sim.bearing, where.heading);
      const padding = freePadding();
      map.jumpTo({ ...skiView(where, padding), padding });
    } else {
      throw unreachable(where);
    }
  }

  /**
   * Take the state the simulator shows, with every lift on the planner's densely sampled rope of its signs: the plates' names follow its runs and every signpost is laid out anew with its names.
   * @param {State} state - the planner state
   * @param {SkiSigns} signs - its signs
   */
  function takeState(state, signs) {
    sim.state = state;
    sim.signs = signs;
    sim.poles = state.slopes.flatMap((slope) => polesOf(slope, lookup(signs.markers, slope.id, "slope markers")));
    sim.lifts = new Map(state.lifts.map((lift) => [lift.id, skiLift(lift, lookup(signs.ropes, lift.id, "lift rope"))]));
    sim.slopes = new Map(state.slopes.map((slope) => [slope.id, slope]));
    sim.runs = Object.values(signs.nodes).flatMap((node) => node.ways.filter((way) => way.kind === "slope"));
    sim.junctions = Object.entries(signs.signs).map(([key, sign]) => ({
      key,
      sign,
    }));
    sim.carrierKinds = Object.values(
      Object.fromEntries(
        skiLifts().map((lift) => {
          const key = `${lift.type}-${String(lift.persons)}-${String(hangOf(lift))}`;
          return [key, { key, type: lift.type, persons: lift.persons, hang: hangOf(lift) }];
        }),
      ),
    );
    sim.signCache = new Map();
  }

  /**
   * Ski on from a point at rest, heading down the first run leaving it, else along a heading; the run it skis tells the panel.
   * @param {{at: LonLatZ, node: string, heading: number}} from - the point, its node and the heading where no run leaves it
   */
  function skiFrom({ at, node, heading }) {
    const run = waysOf(node).filter((way) => way.kind === "slope");
    const facing = startHeading(run, heading);
    // A station's node lies inside its hood: the guest steps out along its heading to the first point clear of every station.
    const steps = Array.from({ length: CLEAR_STEPS }, (_unused, k) =>
      sideways({ at, heading: facing - QUARTER_TURN_DEG }, k * CLEAR_STEP_M, 0),
    );
    const clear = steps.filter((point) => sim.rooms.every((room) => distanceBetween(room.at, point) > room.reach));
    const found = clear.length > 0;
    if (found) {
      const [lon, lat] = itemAt(clear, 0);
      restAt(sim, { map, at: [lon, lat, at[2]], facing });
      onChange();
    } else if (!found) {
      throw new Error(
        `no point within ${String(CLEAR_STEPS * CLEAR_STEP_M)} m of node ${node} lies clear of every station`,
      );
    } else {
      throw unreachable(found);
    }
  }

  /**
   * Set the guest down at rest on the ground at the drop point where a ride or a tunnel ends, its carrier's or the other portal, facing on along its way, ready to ski on.
   * @param {Along} out - the drop point and the heading
   */
  function arrive({ at, heading }) {
    restAt(sim, { map, at, facing: heading });
    showBoardings([]);
    onChange();
  }

  /**
   * Take what the guest chose: board a lift, where it waits for its carrier and rides it up or down, or pass through a tunnel, arriving at its other portal at rest, facing out of it along the run, as a ride arrives.
   * @param {import("./ski.mjs").Offer} offer - the lift or the tunnel
   */
  function board(offer) {
    if ("tunnel" in offer) {
      arrive(passedThrough(offer));
    } else if ("way" in offer) {
      const { way } = offer;
      sim.ride = boardAt(known(sim.lifts, way.id), {
        down: way.kind === "lift_down",
        clock: sim.clock,
      });
      sim.phase = { kind: "riding", way };
      // Regression: the jump from the snow onto the ride counted as motion, so the readout showed some 2000 km/h for a frame.
      sim.lastAt = null;
      showBoardings([]);
      // The panel shows the ride's countdown at once, before the next frame updates it.
      countdown.textContent = countdownLine(sim.ride, sim.clock);
      onChange();
    } else {
      throw unreachable(offer);
    }
  }

  /**
   * One step of the guest: skiing over the snow as the controls ask, steered in real time, telling the panel when it comes onto another run or off the pistes, riding until its carrier is there, where it skis on at rest, falling until it lands on the snow, where it skis on at rest, or flying as the held controls fly it, in real time.
   * @param {{dt: number, viewS: number}} time - the simulated seconds, and the real ones the controls steer over and a flight takes, as the view's look and zoom do, none while the camera flies
   */
  function step({ dt, viewS }) {
    const { phase } = sim;
    switch (phase.kind) {
      case "flying": {
        // Looking down dives, looking up climbs.
        sim.skier = flyOn(sim.skier, {
          asked: heldAsked(sim),
          rises: sim.held.has("fly"),
          glide: present(sim.signs, "the ski signs").glide,
          dt: viewS,
          climb: -sim.tilt,
          snow: (at) => terrainAt(map, at),
        });
        sim.kicks = 0;
        break;
      }
      case "falling": {
        fallTo(sim, { map, dt, glide: present(sim.signs, "the ski signs").glide, onLanded: arrive });
        break;
      }
      case "skiing": {
        const signs = present(sim.signs, "the ski signs");
        sim.skier = skiOn(sim.skier, {
          asked: asked(),
          dt,
          steerS: viewS,
          glide: signs.glide,
          snow: (at) => terrainAt(map, at),
        });
        sim.kicks = 0;
        const run = runAt(sim.runs, sim.skier.at);
        const isOther = run !== phase.way;
        if (isOther) {
          sim.phase = { kind: "skiing", way: run };
          onChange();
        } else if (!isOther) {
          // The guest skis on its run, or on off the pistes.
        } else {
          throw unreachable(isOther);
        }
        showBoardings(offersNear(signs, sim.skier.at));
        break;
      }
      case "riding": {
        const ride = present(sim.ride, "the ride");
        const isThere = hasArrived(ride, sim.clock);
        if (isThere) {
          // Regression: an alighting guest stood 1 m inside a corner of its station's platform, away from its carrier; it stands where its carrier sets it down.
          arrive(alightingOf(ride));
        } else if (!isThere) {
          // The guest rides on.
        } else {
          throw unreachable(isThere);
        }
        break;
      }
      case "idle": {
        // The carriers move on while no guest skis.
        break;
      }
      default: {
        throw unreachable(phase);
      }
    }
  }

  /**
   * One animation frame: time runs at the chosen speed, the guest moves on and the carriers with it.
   * @param {number} now - the frame time, ms
   */
  function tick(now) {
    const realS = Math.min(now - sim.last, MAX_FRAME_MS) / MS_PER_S;
    // Time stands still while the camera flies to the skier and at the paused speed 0, which only the camera's look and zoom outlast.
    const dt = simulatedS(realS * sim.speed, {
      now,
      easeUntil: sim.easeUntil,
    });
    sim.last = now;
    const { isLoading } = sim;
    if (isLoading) {
      // Behind the loading screen the guest and every carrier stand still, and a control pressed meanwhile steers nothing.
      sim.kicks = 0;
      sim.flaps = 0;
      sim.held.clear();
      draw(realS, 0);
      // The scene is loaded once its pistes are draped batch by batch and its landscape laid out with its first trees, rocks and snow cannons, its models drawn layer by layer and its camera flown to the guest, and its graded terrain and forest floor tiles drawn: they load at once and finish in this order.
      const flown = Math.min(1, Math.max(0, 1 - (sim.easeUntil - now) / CAMERA.easeMs));
      showLoaded(sim, {
        loading,
        parts: [
          ["pistes", (sim.drapeCount - sim.drapes.length + Number(landscape.isLaid())) / (sim.drapeCount + 1)],
          ["view", (sim.layersShown + flown) / 2],
          ["tiles", tilesShare(sceneTiles(), map)],
        ],
        onChange,
      });
    } else if (!isLoading) {
      const flight = flapped({ flaps: sim.flaps, flapAt: sim.flapAt }, now);
      sim.flaps = 0;
      sim.flapAt = flight.flapAt;
      takeFlight(flight.flies);
      // A flight moves the guest and its camera in real time, as the look and the zoom do, and stands still while the camera flies.
      const viewS = simulatedS(realS, { now, easeUntil: sim.easeUntil });
      sim.clock += dt;
      step({ dt, viewS });
      const isFlying = sim.phase.kind === "flying";
      if (isFlying) {
        draw(realS, viewS);
      } else if (!isFlying) {
        draw(realS, dt);
      } else {
        throw unreachable(isFlying);
      }
    } else {
      throw unreachable(isLoading);
    }
    sim.frame = requestAnimationFrame(tick);
  }

  /**
   * Lift the guest into a flight from where it is, holding its skis at once and rising smoothly to rest the lift height up, or end the flight, where the guest stands again below the camera and falls to the snow; before a start no guest takes off.
   * @param {boolean} flies - whether two presses of fly came close together, or the Fly switch was flipped
   */
  function takeFlight(flies) {
    const { phase } = sim;
    if (!flies || !canTakeFlight(phase)) {
      // No double press and no flip of the switch, or no flight to start or end now.
    } else if (phase.kind === "flying") {
      sim.skier = { ...sim.skier, velocity: 0 };
      sim.phase = { kind: "falling" };
      sim.lastAt = null;
      onChange();
    } else if (phase.kind === "skiing" || phase.kind === "riding" || phase.kind === "falling") {
      // Regression: the guest jumped up to its flight while the camera eased after it for a while, so it left the view; it lifts off from where it is, rising smoothly, its camera following it every frame.
      const where = present(guest(), "the guest");
      const { glide } = present(sim.signs, "the ski signs");
      sim.skier = { at: where.at, heading: where.heading, velocity: liftOffSpeed(FLY.liftM, glide) };
      sim.ride = null;
      sim.phase = { kind: "flying" };
      sim.lastAt = null;
      showBoardings([]);
      onChange();
    } else {
      throw unreachable(phase);
    }
  }

  /**
   * Show the lifts the guest may board and the tunnels it may pass through as numbered buttons in the order offersNear gives, what the design allows highlighted, drawn anew only when they change.
   * @param {import("./ski.mjs").Offer[]} boardings - the lifts and tunnels
   */
  function showBoardings(boardings) {
    const labels = boardings.map((offer, k) => `${String(k + 1)}  ${offerText(offer, sim.lifts)}`);
    sim.boardings = boardings;
    // The buttons are rebuilt only when the lifts change, so a click lands while the guest moves and only the distances
    // change; a click boards the lift its button shows now.
    const lifts = boardings.map((offer) => offerKey(offer)).join("\n");
    const sameLifts = lifts === screen.boards.dataset["lifts"];
    if (sameLifts) {
      for (const [k, button] of [...screen.boards.children].entries()) {
        button.textContent = itemAt(labels, k);
      }
    } else if (!sameLifts) {
      screen.boards.dataset["lifts"] = lifts;
      screen.boards.replaceChildren(
        ...labels.map((label, k) => {
          const offer = itemAt(boardings, k);
          const button = controlButton(label, boardClass(offer), offerHint(offer));
          button.addEventListener("click", () => {
            board(itemAt(sim.boardings, k));
          });
          return button;
        }),
      );
    } else {
      throw unreachable(sameLifts);
    }
  }

  /**
   * A key listener that presses or releases the control its key holds while the simulator runs; any other key, and every key inside a text field, it leaves alone.
   * @param {(control: Control) => void} apply - what it does with the control
   * @returns {(event: KeyboardEvent) => void} the listener
   */
  function onKey(apply) {
    return (event) => {
      const control = KEY_CONTROL[event.code];
      if (control === undefined || sim.frame === null || isTyping(event)) {
        // Another key, or a key the simulator does not take now.
      } else if (typeof control === "string") {
        event.preventDefault();
        apply(control);
      } else {
        throw unreachable(control);
      }
    };
  }

  /**
   * Board the lift a number key names, if the guest may board one by it.
   * @param {KeyboardEvent} event - the key event
   */
  function boardByKey(event) {
    const chosen = sim.boardings[BOARD_KEYS.indexOf(event.code)];
    if (chosen === undefined || sim.frame === null || isTyping(event)) {
      // No lift to board by this key now.
    } else if (typeof chosen === "object") {
      event.preventDefault();
      board(chosen);
    } else {
      throw unreachable(chosen);
    }
  }

  /**
   * Wire the keys, the on-screen buttons, and the mouse, wheel and fingers on the map that turn and zoom the view, and lay the towers and the stations anew whenever more terrain is drawn.
   */
  function wireControls() {
    map.on("sourcedata", (event) => {
      const isTerrain = event.sourceId === "dem";
      if (isTerrain) {
        sim.groundStale = true;
        sim.terrainMs = performance.now();
      } else if (!isTerrain) {
        // Other sources leave the towers, the stations and the markers where they stand.
      } else {
        throw unreachable(isTerrain);
      }
    });
    addEventListener(
      "keydown",
      onKey((control) => {
        press(sim, control);
      }),
    );
    addEventListener(
      "keyup",
      onKey((control) => {
        sim.held.delete(control);
      }),
    );
    addEventListener("keydown", boardByKey);
    addEventListener("keydown", speedKeys(sim, screen.speed));
    // A window that loses focus never hears the keys let go, so nothing stays held.
    addEventListener("blur", () => {
      sim.held.clear();
    });
    // The slider's stop sets the simulation speed.
    screen.speed.input.addEventListener("input", () => {
      sim.speed = itemAt(SPEEDS, Number(screen.speed.input.value));
      showSpeed(screen.speed, sim.speed);
    });
    for (const [control, button] of screen.held) {
      holdWhileDown(sim, { element: button, control });
    }
    const canvas = map.getCanvasContainer();
    canvas.addEventListener("pointerdown", (event) => {
      sim.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      sim.pinch = { spread: spreadOf(sim.pointers), zoom: sim.zoom };
    });
    canvas.addEventListener("pointermove", (event) => {
      lookByPointer(sim, event);
    });
    for (const end of ["pointerup", "pointercancel", "pointerleave"]) {
      canvas.addEventListener(end, (event) => {
        sim.pointers.delete(/** @type {PointerEvent} */ (event).pointerId);
        sim.pinch = { spread: spreadOf(sim.pointers), zoom: sim.zoom };
      });
    }
    canvas.addEventListener(
      "wheel",
      (event) => {
        const isOut = sim.frame !== null && sim.phase.kind !== "idle";
        if (isOut) {
          event.preventDefault();
          zoomTo(sim, { zoom: sim.zoom * Math.exp(event.deltaY * LOOK.wheelPerPx) });
        } else if (!isOut) {
          // The map zooms as it always does.
        } else {
          throw unreachable(isOut);
        }
      },
      { passive: false },
    );
  }

  /**
   * Build the scene's static layers and draped pistes for the design the signs belong to.
   */
  function buildScene() {
    const state = present(sim.state, "the skied state");
    const lifts = skiLifts();
    sim.ribbons = state.slopes.map((slope) => ribbonOf(slope.coords, slope.stats.width));
    sim.pylons = lifts.flatMap((lift) => pylonsOf(lift));
    sim.stations = lifts.flatMap((lift) => stationsOf(lift));
    // Every slope's drawn line, then every surface lift's track, groomed exactly as a piste is: its fill, its feathered edge, its corduroy and its lip.
    sim.lines = [
      ...state.slopes.map((slope) => drawnLine(slope)),
      ...trackLines(present(sim.signs, "the ski signs").earthwork),
    ];
    const ropes = lifts.flatMap((lift) =>
      ropesOf(lift).map((path) => ({
        path,
        diameter: lookOf(lift.type).ropeM,
      })),
    );
    // Each rope is one tube of its diameter facing the camera, so a rope seen edge-on from below never thins into dashes.
    const ropeLayer = new deck.PathLayer({
      id: "ski-ropes",
      data: ropes,
      getPath: (/** @type {Rope} */ rope) => rope.path,
      getColor: rgbOf(ROPE.hex),
      getWidth: (/** @type {Rope} */ rope) => rope.diameter,
      widthUnits: "meters",
      widthMinPixels: ROPE.minPx,
      billboard: true,
      parameters: ROPE_PARAMETERS,
    });
    sim.markers = [ropeLayer];
    sim.rooms = sim.stations.map((station) => roomOf(map, station));
    sim.groundStale = true;
    sim.plateKeys = "";
    sim.plateLayers = [];
    sim.nearAt = null;
    sim.seenPlates = [];
    sim.castsAt = null;
    const lines = sim.lines;
    // The batches are popped from the end: the first clears the pistes of the design before, and the edges follow once every line's edges are made. A rejected update reaches the crash screen as an unhandled rejection.
    sim.drapes = [
      {
        isReady: () => true,
        hand: () => {
          void geojsonSource(map, SCENE_SOURCE.edges).setData(pisteEdges(lines, 2 * PISTE.featherM));
        },
      },
      ...pisteBatches(lines, PISTE.batch)
        .map(({ batch, first }) => ({
          isReady: () => geojsonSource(map, SCENE_SOURCE.surfaces).loaded(),
          hand: () => {
            void geojsonSource(map, SCENE_SOURCE.surfaces).updateData({
              removeAll: first === 0,
              add: pisteSurfaces(batch, first).features,
            });
          },
        }))
        .toReversed(),
    ];
    sim.drapeCount = sim.drapes.length;
  }

  /**
   * Start at a node, entering the scene on the first start; every entry and every new design builds its own scene, since deck layers that were drawn and removed cannot be drawn again.
   * @param {string} node - the start node
   * @param {boolean} isNewDesign - whether the signs belong to another design than the scene's
   */
  function startAt(node, isNewDesign) {
    const isFirst = sim.frame === null;
    // The scene's terrain is graded with the design's earthwork before its hillshade layers read it.
    if (isFirst) {
      loading.update("signs", PERCENT);
      sim.layersShown = 0;
      sim.last = performance.now();
      sim.frame = requestAnimationFrame(tick);
      swapTerrain(map, { grade: gradeTerrain, ground: groundOf(present(sim.signs, "the ski signs")) });
      enterScene();
      buildScene();
    } else if (!isFirst && isNewDesign) {
      loading.update("signs", PERCENT);
      sim.layersShown = 0;
      swapTerrain(map, { grade: gradeTerrain, ground: groundOf(present(sim.signs, "the ski signs")) });
      buildScene();
    } else if (!isFirst && !isNewDesign) {
      // A start while skiing keeps what the map held on entry and the scene's static layers.
    } else {
      throw new Error("unreachable: the simulator runs or not, on its design or another");
    }
    const { lon, lat, z } = known(new Map(present(sim.state, "the skied state").nodes.map((n) => [n.id, n])), node);
    skiFrom({ at: [lon, lat, z], node, heading: map.getBearing() });
    sim.bearing = sim.skier.heading;
    sim.look = 0;
    sim.tilt = 0;
    const where = present(guest(), "the guest");
    sim.easeUntil = performance.now() + CAMERA.easeMs;
    const padding = freePadding();
    map.easeTo({
      ...skiView(where, padding),
      padding,
      duration: CAMERA.easeMs,
    });
  }

  /**
   * Enter the scene on the first start: save what the map holds, show the controls with the speed at real time, hand the mouse, wheel and fingers to the view round the guest, and swap the map's own 2D layers for the snow ground and the draped pistes under a soft sky with haze.
   */
  function enterScene() {
    const center = map.getCenter();
    sim.saved = {
      view: {
        zoom: map.getZoom(),
        bearing: map.getBearing(),
        pitch: map.getPitch(),
        padding: map.getPadding(),
      },
      center: [center.lng, center.lat],
      clamped: map.getCenterClampedToGround(),
      sky: map.getSky(),
      nodes: UNSEEN_PAINT.map((property) => ({
        property,
        value: /** @type {number | undefined} */ (map.getPaintProperty(NODES_LAYER, property)),
      })),
      // The map's own handlers of the mouse, the wheel, the fingers and the keys that are on, which the guest's view takes over.
      handlers: [
        map.dragPan,
        map.dragRotate,
        map.scrollZoom,
        map.touchZoomRotate,
        map.touchPitch,
        map.doubleClickZoom,
        map.boxZoom,
        map.keyboard,
      ].filter((handler) => handler.isEnabled()),
    };
    for (const handler of sim.saved.handlers) {
      handler.disable();
    }
    // Every entry runs at real time, whatever speed the last one was left at, its panel unfolded.
    sim.speed = SPEED.normal;
    showSpeed(screen.speed, sim.speed);
    // Every entry views the guest from the middle of the zooms, whatever zoom the last one was left at.
    zoomTo(sim, { zoom: MIDDLE_ZOOM });
    sim.isFolded = false;
    map.setMaxPitch(CAMERA.maxPitch);
    // The camera looks at the skier or its carrier at their own height, which a centre held on the ground would shift.
    map.setCenterClampedToGround(false);
    screen.controls.hidden = false;
    for (const id of HIDDEN_IN_SCENE) {
      map.setLayoutProperty(id, "visibility", "none");
    }
    for (const property of UNSEEN_PAINT) {
      map.setPaintProperty(NODES_LAYER, property, 0);
    }
    for (const id of Object.values(SCENE_SOURCE)) {
      map.addSource(id, { type: "geojson", data: EMPTY });
    }
    map.addImage(POWDER.image, powderImage());
    for (const layer of SNOW_LAYERS) {
      map.addLayer(
        /** @type {import("../vendor/maplibre-gl/maplibre-gl.mjs").LayerSpecification} */ (layer),
        itemAt(MAP_LAYER_IDS, 0),
      );
    }
    // The forests and lakes lie on the loose snow, under the pistes' feathered edges; no tree and no snow cannon stands in a lift's lane, no cannon in a lake, a station's protected box, by a signpost or on another slope's belt, and the rocks and bushes keep the planner's merge distance from what was placed before them.
    const signs = present(sim.signs, "the ski signs");
    const lifts = skiLifts();
    const lanes = lifts.map((lift) => laneOf(lift));
    const { slopes } = present(sim.state, "the skied state");
    const belts = clearingsOf(
      [],
      slopes.flatMap((slope) => beltOf(slope)),
      [],
    );
    sim.cannons = cannonsOf({
      sites: slopes.flatMap((slope) =>
        offOtherBelts(cannonSitesOf(slope, lookup(signs.markers, slope.id, "slope markers")), {
          own: clearingsOf([], beltOf(slope), []),
          belts,
        }),
      ),
      lanes,
      lakes: signs.lakes,
      taken: {
        boxes: lifts.flatMap((lift) => stationsOf(lift)).map((station) => stationBox(station)),
        signs: Object.values(signs.signs).map(({ at }) => /** @type {const} */ ([at[0], at[1]])),
      },
      merge: signs.board_m,
    });
    landscape.enter(SCENE_SOURCE.edges, { lanes, cannons: sim.cannons, merge: signs.board_m });
    map.setSky(SKY);
  }

  /**
   * Leave the scene: put back the map's own layers and handlers and what the map held on entering, and show the map where the guest was last.
   */
  function leaveScene() {
    const saved = present(sim.saved, "what the map held on entering");
    screen.controls.hidden = true;
    showBoardings([]);
    for (const handler of saved.handlers) {
      handler.enable();
    }
    landscape.leave();
    for (const layer of SNOW_LAYERS) {
      map.removeLayer(layer.id);
    }
    for (const id of Object.values(SCENE_SOURCE)) {
      map.removeSource(id);
    }
    map.removeImage(POWDER.image);
    // The hillshade layers are gone, so the mesh shows the planner's own terrain again.
    swapTerrain(map, { grade: gradeTerrain, ground: null });
    for (const id of MAP_LAYER_IDS) {
      map.setLayoutProperty(id, "visibility", "visible");
    }
    // An opacity the style leaves unset reads as undefined, which puts the style's own default back.
    for (const { property, value } of saved.nodes) {
      map.setPaintProperty(NODES_LAYER, property, value);
    }
    map.setSky(saved.sky);
    map.setCenterClampedToGround(saved.clamped);
    setLayers([], []);
    sim.revealed = 0;
    const [lon, lat] = leftAt(saved.center, sim.lastAt);
    map.easeTo({ ...saved.view, center: [lon, lat], duration: CAMERA.easeMs });
    map.once("moveend", () => {
      const isLeft = sim.saved === null;
      if (isLeft) {
        map.setMaxPitch(sim.freeMaxPitch);
      } else if (!isLeft) {
        // The guest set off again before the camera was back: the scene keeps its own pitch limit.
      } else {
        throw unreachable(isLeft);
      }
    });
    sim.saved = null;
    sim.lastAt = null;
  }

  /**
   * The chase view, the one view of the guest skiing, waiting or riding, which never moves on its own: the camera behind the guest along the camera's bearing turned by the look, swung up or down by the tilt, its distance by the zoom, above the snow under it, holding the horizon high in the free view and the guest below its middle; on skis, where a station stands between them, the camera comes nearer the guest along its sight line instead.
   * @param {Along} where - the guest
   * @param {Padding} padding - the padding of the part of the map the panels and the controls leave free, px
   * @returns {CameraOptions} the camera
   */
  function skiView(where, padding) {
    const { share, up } = orbit({
      flat: CHASE.backM,
      up: CHASE.upM,
      tilt: sim.tilt,
    });
    const [lon, lat] = sideways(
      { at: where.at, heading: sim.bearing + sim.look + QUARTER_TURN_DEG },
      CHASE.backM * share * sim.zoom,
      0,
    );
    const snow = snowAt(map, [lon, lat, where.at[2]]);
    const z = Math.max(Math.max(where.at[2], snow) + up * sim.zoom, snow + LOOK.snowM);
    /** @type {LonLatZ} */
    const subject = [where.at[0], where.at[1], where.at[2] + FIGURE.m / 2];
    // Regression: a camera inside a station's room climbed over its roof and looked straight down, and one behind a hall looked at its wall. Waiting and riding, no station moves the camera: it keeps the angle and distance the guest set.
    const hiding = sim.rooms.filter(() => sim.ride === null);
    return lookingAt(clearSight(hiding, { subject, camera: [lon, lat, z], nearest: CHASE.backM * LOOK.nearest }), {
      at: subject,
      free: freeShare(map, padding),
    });
  }

  /**
   * The chase camera from a point at its subject: the horizon high in the free view and the subject below its middle, its centre on the view's axis the look-ahead distance past the subject.
   * @param {LonLatZ} from - where the camera stands
   * @param {{at: LonLatZ, free: number}} subject - the subject, and the share of the view's height the panels and the controls leave free
   * @returns {CameraOptions} the camera
   */
  function lookingAt(from, { at, free }) {
    sim.eye = from;
    const flat = distanceBetween(from, at);
    const lowered = Math.max(-sim.tilt, 0) * RAD_PER_DEG;
    const down = lookDown(map, {
      ...CAMERA,
      below: Math.atan2(from[2] - at[2], flat),
      lowered,
      free,
    });
    const share = (flat + CAMERA.lookAheadM) / flat;
    return lookFromTo(map, from, [
      from[0] + share * (at[0] - from[0]),
      from[1] + share * (at[1] - from[1]),
      from[2] - share * flat * Math.tan(down),
    ]);
  }

  return {
    /**
     * The phase the panel shows.
     * @returns {SkiPhase} the phase
     */
    phase: () => sim.phase,
    /**
     * Whether the scene is entered, behind its loading screen or loaded.
     * @returns {boolean} true in the scene
     */
    isInScene: () => sim.frame !== null,
    /**
     * Whether the 3D view runs: the scene is entered and loaded, no longer behind its loading screen.
     * @returns {boolean} true in the 3D view
     */
    isInView: () => sim.frame !== null && !sim.isLoading,
    /**
     * Whether the panel is folded in the 3D view; every entry starts unfolded.
     * @returns {boolean} true while folded
     */
    isFolded: () => sim.isFolded,
    /**
     * Whether a flight can start or end now, so the Fly switch acts.
     * @returns {boolean} true while it can
     */
    canFly: () => canTakeFlight(sim.phase),
    /**
     * Lift the guest into a flight or end it, as the panel's Fly switch asks: the one toggle a double press of the space bar ends in.
     */
    toggleFlight() {
      takeFlight(true);
    },
    /**
     * Fold the panel in the 3D view, or unfold it, and tell the panel.
     */
    fold() {
      sim.isFolded = !sim.isFolded;
      onChange();
    },
    /**
     * The live line of the guest's speed and elevation, which the simulator updates every frame.
     * @returns {HTMLParagraphElement} the line
     */
    readout: () => readout,
    /**
     * The live line of the guest's ride countdown, to its carrier's departure and then to its arrival, which the simulator updates every frame.
     * @returns {HTMLParagraphElement} the line
     */
    countdown: () => countdown,
    /**
     * The live line of the nearest signpost ahead of the skiing guest, which the simulator updates every frame.
     * @returns {HTMLDivElement} the line
     */
    signAhead: () => signAheadLine,
    /**
     * The guest now, as the panel and the tests read it: where it is, its heading and its speed.
     * @returns {import("./ski.mjs").Skiing} the guest on its skis
     */
    skier: () => sim.skier,
    /**
     * The guest's ride as the tests read it: the simulated clock, the ride, none while skiing, where the guest stands or rides, and the camera's point, none before the first view.
     * @returns {{clock: number, ride: import("./ski.mjs").Ride | null, guest: Along | null, eye: LonLatZ | null}} the ride now
     */
    riding: () => ({
      clock: sim.clock,
      ride: sim.ride,
      guest: guest(),
      eye: sim.eye,
    }),
    /**
     * Whether the signs belong to the state of a version.
     * @param {number} version - the state's version
     * @returns {boolean} true while they are current
     */
    isCurrent: (version) => sim.state !== null && sim.state.version === version,
    /**
     * Show the loading screen for a click that enters the scene or skis another design than the scene's; a start in the running scene of its design loads nothing.
     * @param {number} version - the version of the state the click skis
     */
    load(version) {
      const isLoad = sim.frame === null || sim.state === null || sim.state.version !== version;
      if (isLoad) {
        sim.isLoading = true;
        loading.start();
      } else if (!isLoad) {
        // The scene of this design runs already.
      } else {
        throw unreachable(isLoad);
      }
    },
    /**
     * The water of the landscape under the loaded terrain, which the planner shapes into lakes: the scene's landscape downloads once per entry, before its ground is graded.
     * @returns {Promise<import("./protocol.mjs").WaterCell[]>} the water of every cell
     */
    water: async () => landscape.water(),
    wayName: (/** @type {SkiWay} */ way) => wayName(sim, way),
    /**
     * A run's name in its difficulty colour, as the panel writes it.
     * @param {SkiWay} way - the run
     * @returns {HTMLSpanElement} the name
     */
    runName: (/** @type {SkiWay} */ way) => colouredText(wayName(sim, way), runColour(sim, way.id)),
    liftType: (/** @type {SkiWay} */ way) => known(sim.lifts, way.id).type,
    /**
     * Start at a node of the state the signs were computed for; the simulator hangs every lift's carriers on the planner's densely sampled rope.
     * @param {State} state - the planner state
     * @param {SkiSigns} signs - its signs
     * @param {string} node - the start node
     */
    start(state, signs, node) {
      takeState(state, signs);
      startAt(node, true);
    },
    /**
     * Show the names of a state that only renames the objects of the skied design, on the plates, the signposts, the buttons and the panel, without starting the run again; the signs stay those of the design, whose ways and ropes the names leave as they are, and a renaming of another design is no business of the run.
     * @param {number} renamed - the version of the state the new one renames
     * @param {State} state - the planner state with the new names
     */
    rename(renamed, state) {
      const { signs } = sim;
      const isSkied = signs !== null && sim.state !== null && sim.state.version === renamed;
      if (isSkied) {
        takeState(state, signs);
      } else if (!isSkied) {
        // The simulator skis no design yet, or another one, which a start replaces.
      } else {
        throw new Error("unreachable: the simulator skis this design or not");
      }
    },
    /**
     * Start again at a node of the design the signs belong to.
     * @param {string} node - the start node
     */
    restart: (node) => {
      startAt(node, false);
    },
    /**
     * Stop the simulation, remove its layers, sources and controls, and tell the panel the guest has left; a scene that still loads ends its loading screen.
     */
    stop() {
      endLoading(sim, loading);
      const { frame } = sim;
      if (frame === null) {
        // Not running.
      } else if (typeof frame === "number") {
        cancelAnimationFrame(frame);
        sim.frame = null;
        sim.phase = { kind: "idle" };
        sim.ride = null;
        sim.held.clear();
        leaveScene();
        onChange();
      } else {
        throw unreachable(frame);
      }
    },
  };
};
