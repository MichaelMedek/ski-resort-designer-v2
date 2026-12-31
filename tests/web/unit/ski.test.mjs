// The ski simulator's geometry and motion: distances along a line, the piste poles, the skier on the snow, the lifts it may board and the carriers it rides.
import {
  CORDUROY,
  LIP,
  MOST_BOARDINGS,
  alightingOf,
  boardAt,
  boardingsNear,
  cannonSitesOf,
  carrierAt,
  carrierPlaces,
  carrierPlacesNear,
  clearSight,
  corduroyMesh,
  countdownOf,
  cumulative,
  drawnLine,
  FLY_M_S,
  KMH_PER_M_S,
  fallOn,
  flyOn,
  guestPose,
  liftOffSpeed,
  hangOf,
  hasArrived,
  housingFit,
  ropesOf,
  lipMesh,
  offersNear,
  passedThrough,
  footingPadsOf,
  plinthTopOf,
  pointAt,
  pylonsOf,
  poleOnSnow,
  polesOf,
  ribbonOf,
  ribbonTop,
  ridePlace,
  riderAt,
  runAt,
  skiLift,
  skiOn,
  stationsOf,
  turn,
  valueAt,
  wheelHeadingAt,
} from "../../../docs/js/ski.mjs";
import {
  KEY_CONTROL,
  SPEEDS,
  SPEED_KEY_STEP,
  boardLength,
  canTakeFlight,
  countdownLine,
  flapped,
  guestTilt,
  signAhead,
  isSunlit,
  poseIn,
  pylonHeadOf,
  signBoards,
  snowNormal,
  steppedSpeed,
} from "../../../docs/js/skier.mjs";
import { freeStretch } from "../../../docs/js/map.mjs";
import {
  HALL_M,
  HOOD,
  BULL_WHEEL_MESH,
  KNEE_BEND_DEG,
  LATTICE_DROP_M,
  PAD_M,
  LIFT_LOOK,
  SIGN_ROWS,
  SIGNPOST_M,
  SKIER_CARRY_MESH,
  TOW_BARS,
  carrierHalf,
  carrierMeshes,
  chairOf,
  hallOf,
  hallSaddlesOf,
  hoodOf,
  hallRoofAt,
  hallTrackOf,
  latticeBodyOf,
  latticeHeadOf,
  nameFacesOf,
  signpostMesh,
  towerClearance,
  towerHeadOf,
  TRAM_WAIT_BEHIND_M,
} from "../../../docs/js/meshes.mjs";
import { boundedHeights, gradedHeights, gradingOf } from "../../../docs/js/drape.mjs";
import { mosaicRange } from "../../../docs/js/eurodem.mjs";
import { COLOUR_HEX, LIFT_TYPES } from "../../../docs/js/planner.mjs";
import { EARTH_CIRCUMFERENCE_M, RAD_PER_DEG, metresBetween } from "../../../docs/js/state.mjs";
import { CANNON_LOOK } from "../../../docs/js/landscape.mjs";
import { itemAt, numberAt, present } from "../../../docs/js/strict.mjs";
import assert from "node:assert/strict";
import { test } from "node:test";

// One thousandth of a degree of latitude, in metres on MapLibre's sphere.
const MILLIDEGREE_M = EARTH_CIRCUMFERENCE_M / 360 / 1000;
const TOLERANCE_M = 1e-6;

/** @type {import("../../../docs/js/protocol.mjs").LonLatZ[]} */
const NORTHWARDS = [
  [10, 47, 2000],
  [10, 47.001, 1900],
  [10, 47.002, 1700],
];

await test("a line adds up its segments and is read linearly between its vertices, heading along its segment and held at its ends", () => {
  const along = cumulative(NORTHWARDS);
  assert.equal(along.length, NORTHWARDS.length);
  assert.equal(itemAt(along, 0), 0);
  assert.ok(Math.abs(itemAt(along, 1) - MILLIDEGREE_M) < TOLERANCE_M);
  assert.ok(Math.abs(itemAt(along, 2) - 2 * MILLIDEGREE_M) < TOLERANCE_M);
  const middle = pointAt(NORTHWARDS, along, 1.5 * MILLIDEGREE_M);
  assert.ok(Math.abs(itemAt(middle.at, 1) - 47.0015) < 1e-9);
  assert.ok(Math.abs(itemAt(middle.at, 2) - 1800) < 1e-6);
  assert.ok(Math.abs(middle.heading) < 1e-9);
  assert.deepEqual(pointAt(NORTHWARDS, along, -1).at, itemAt(NORTHWARDS, 0));
  assert.deepEqual(pointAt(NORTHWARDS, along, 10 * MILLIDEGREE_M).at, itemAt(NORTHWARDS, -1));
  assert.ok(Math.abs(valueAt([10, 30, 50], along, 0.5 * MILLIDEGREE_M) - 20) < 1e-9);
});

await test("a point stands on the uppermost of the piste ribbons drawn over it, and on none beside them", () => {
  // A second run beside the first, 5 m east and 50 m higher, its ribbon wide enough to cover the first run's line.
  const lonM = MILLIDEGREE_M * 1000 * Math.cos(47 * RAD_PER_DEG);
  /** @type {import("../../../docs/js/protocol.mjs").LonLatZ[]} */
  const beside = NORTHWARDS.map(([lon, lat, z]) => [lon + 5 / lonM, lat, z + 50]);
  const ribbons = [ribbonOf(NORTHWARDS, 20), ribbonOf(beside, 20)];
  const middle = pointAt(NORTHWARDS, cumulative(NORTHWARDS), 1.5 * MILLIDEGREE_M).at;
  assert.ok(Math.abs(ribbonTop(ribbons, middle) - 1850) < 1e-6);
  assert.ok(Math.abs(ribbonTop([itemAt(ribbons, 0)], middle) - 1800) < 1e-6);
  assert.equal(ribbonTop(ribbons, [10 + 100 / lonM, 47.0015, 0]), -Infinity);
});

await test("a run's corduroy runs along its line, feathers out at its edges and with distance, takes the sun across its ribs, and an overlapping run never stacks its own on it", () => {
  // A straight level run northwards 30 m wide, the guest on its line 50 m from its top, the sun low in the east or the south.
  const line = drawnLine({
    coords: NORTHWARDS,
    along: cumulative(NORTHWARDS),
    width: [30, 30, 30],
  });
  /** @type {import("../../../docs/js/protocol.mjs").LonLatZ} */
  const at = [10, 47 + 50 / (MILLIDEGREE_M * 1000), 0];
  const low = Math.SQRT1_2;
  const around = { at, snow: () => 0, sun: [low, 0, low] };
  const mesh = corduroyMesh([line], around);
  const positions = [...mesh.positions.value];
  const uv = [...mesh.texCoords.value];
  const corners = Array.from({ length: positions.length / 3 }, (_unused, k) => ({
    east: Math.round(itemAt(positions, 3 * k) * 1000),
    north: itemAt(positions, 3 * k + 1),
    across: itemAt(uv, 2 * k),
    row: itemAt(uv, 2 * k + 1),
  }));
  assert.ok(corners.length > 0);
  // Every corner the same distance across the run reads the same place of the texture, wherever it lies along the run.
  const byEast = Map.groupBy(corners, ({ east }) => east);
  assert.ok(byEast.size > 1);
  for (const group of byEast.values()) {
    assert.ok(group.every(({ across }) => Math.abs(across - itemAt(group, 0).across) < 1e-6));
  }
  // Nothing shows at the run's edges or beyond the fade distance, and its ribs show inside it.
  const halfWidth = 15;
  assert.ok(corners.every(({ east, row }) => row === 1 || Math.abs(east / 1000) < halfWidth - 1e-3));
  assert.ok(corners.every(({ east, north, row }) => row === 1 || Math.hypot(east / 1000, north) < CORDUROY.toM));
  const strongest = Math.min(...corners.map(({ row }) => row));
  assert.ok(strongest < 1);
  // The sun falling across the ribs shows them more strongly than the sun along them, which leaves the shade's share.
  const along = corduroyMesh([line], { ...around, sun: [0, low, low] });
  const alongStrongest = Math.min(...[...along.texCoords.value].filter((_value, k) => k % 2 === 1));
  assert.ok(Math.abs(1 - alongStrongest - CORDUROY.shadeKeep) < 1e-6);
  assert.ok(1 - strongest > 1 - alongStrongest);
  assert.equal(corduroyMesh([line, line], around).positions.value.length, mesh.positions.value.length);
  // The drawn line keeps the run's ends.
  assert.deepEqual(itemAt(line.coords, 0), itemAt(NORTHWARDS, 0));
  assert.deepEqual(itemAt(line.coords, -1), itemAt(NORTHWARDS, -1));
});

// Both edges of a slope free of every other slope's belt from its start to far beyond its end, m.
const WHOLE_EDGES = Object.freeze({
  left: [/** @type {[number, number]} */ ([0, 1e6])],
  right: [/** @type {[number, number]} */ ([0, 1e6])],
});

await test("a merged piste carries markers only on the stretches of its edges the planner finds on no other slope", () => {
  const slope = {
    coords: NORTHWARDS,
    along: cumulative(NORTHWARDS),
    width: [30, 30, 30],
    class: /** @type {const} */ ("red"),
    name: "Test Run",
  };
  const all = polesOf(slope, WHOLE_EDGES);
  // Another slope runs along its left edge from 40 m to 160 m, and its right edge lies on no other slope.
  const merged = polesOf(slope, {
    left: [
      [0, 40],
      [160, 1e6],
    ],
    right: [[0, 1e6]],
  });
  const along = (/** @type {import("../../../docs/js/ski.mjs").Pole} */ pole) =>
    Math.hypot(...metresBetween(itemAt(NORTHWARDS, 0), pole.from));
  const lefts = merged.filter((pole) => pole.edge === "left");
  assert.ok(lefts.length > 0);
  assert.ok(
    lefts.every((pole) => along(pole) < 45 || along(pole) > 155),
    "no marker inside the merged piste",
  );
  assert.equal(
    merged.filter((pole) => pole.edge === "right").length,
    all.filter((pole) => pole.edge === "right").length,
    "every marker of the free edge stands",
  );
  assert.ok(lefts.length < all.filter((pole) => pole.edge === "left").length);
  assert.deepEqual(polesOf(slope, { left: [], right: [] }), [], "a piste wholly inside others carries none");
});

// A run due north, 1000 m long.
/** @type {import("../../../docs/js/protocol.mjs").LonLatZ[]} */
const LONG_NORTHWARDS = [
  [10, 47, 2000],
  [10, 47 + 1000 / 111_320, 1700],
];

await test("snow cannons stand by the markers' stepping: one every cannon step on the left edge only, just beyond its markers, facing across the piste, and none where the markers leave that edge", () => {
  const slope = { coords: LONG_NORTHWARDS, along: cumulative(LONG_NORTHWARDS), width: [30, 30] };
  const cannons = cannonSitesOf(slope, WHOLE_EDGES);
  assert.equal(cannons.length, Math.floor(1000 / CANNON_LOOK.stepM) + 1);
  const poles = polesOf({ ...slope, class: "red", name: "Test Run" }, WHOLE_EDGES).filter(
    (pole) => pole.edge === "left",
  );
  for (const [k, cannon] of cannons.entries()) {
    const [west, north] = metresBetween(itemAt(LONG_NORTHWARDS, 0), [cannon.lon, cannon.lat, 0]);
    assert.ok(Math.abs(north - k * CANNON_LOOK.stepM) < 0.01, "one every cannon step along the line");
    assert.ok(Math.abs(west + 15 + CANNON_LOOK.outM) < 0.01, "on the left, just beyond the edge");
    assert.equal(cannon.heading, 90, "facing across the piste");
    // Beside its edge's marker at the same distance along, the very stepping the markers stand by.
    const pole = poles.find((p) => Math.abs(metresBetween(itemAt(LONG_NORTHWARDS, 0), p.from)[1] - north) < 0.01);
    assert.ok(pole !== undefined);
    assert.ok(Math.abs(metresBetween(pole.from, [cannon.lon, cannon.lat, 0])[0] + CANNON_LOOK.outM) < 0.01);
  }
  // Another slope's belt along the left edge to 400 m takes the cannons there; the right edge carries none.
  const merged = cannonSitesOf(slope, { left: [[400, 1e6]], right: [[0, 1e6]] });
  assert.deepEqual(merged, cannons.slice(Math.floor(400 / CANNON_LOOK.stepM) + 1));
  assert.deepEqual(cannonSitesOf(slope, { left: [], right: [[0, 1e6]] }), []);
});

// Owner design: three plain poles stand between two plates, a pole every 25 m, so a run's edges show well.
await test("every fourth pole of an edge carries its run's plate, three plain poles between two plates", () => {
  const poles = polesOf(
    { coords: LONG_NORTHWARDS, along: cumulative(LONG_NORTHWARDS), width: [30, 30], class: "red", name: "Test Run" },
    WHOLE_EDGES,
  ).filter((pole) => pole.edge === "left");
  const north = poles.map((pole) => metresBetween(itemAt(LONG_NORTHWARDS, 0), pole.from)[1]);
  assert.ok(
    north.every((m, k) => Math.abs(m - 25 * k) < 0.01),
    "a pole every 25 m",
  );
  assert.deepEqual(
    poles.map((pole) => pole.hasPlate),
    poles.map((_pole, k) => k % 4 === 0),
  );
});

await test("piste poles stand in pairs, one at each edge of the slope's width, in the slope's colour", () => {
  const slope = {
    coords: NORTHWARDS,
    along: cumulative(NORTHWARDS),
    width: [30, 30, 30],
    class: /** @type {const} */ ("red"),
    name: "Test Run",
  };
  const poles = polesOf(slope, WHOLE_EDGES);
  assert.equal(poles.length % 2, 0);
  const [left, right] = poles;
  if (left === undefined || right === undefined) {
    throw new Error("a slope has its first pair of poles");
  } else if (typeof left === "object") {
    const lonM = MILLIDEGREE_M * 1000 * Math.cos(47 * RAD_PER_DEG);
    const gap = (itemAt(right.from, 0) - itemAt(left.from, 0)) * lonM;
    assert.ok(Math.abs(gap - 30) < 1e-3);
    assert.deepEqual(left.colour, [209, 36, 47]);
  } else {
    throw new Error("unreachable: a pole is an object");
  }
});

// The planner's glide constants as ski_signs sends them.
/** @type {import("../../../docs/js/protocol.mjs").SkiGlide} */
const GLIDE = {
  gravity: 9.81,
  friction: 0.06,
  drag: 0.0066,
  tuck: 0.0035935,
  push: 3,
};
// The mean speed of skiers on alpine slopes, m/s, a start speed of the tests.
const MEAN_MS = 12.36;
// A metre north in degrees of latitude.
const NORTH_DEG = 1 / (MILLIDEGREE_M * 1000);

/**
 * Snow that falls northwards at a slope, none of it east-west.
 * @param {number} deg - the slope, degrees, 0 for level snow
 * @returns {(at: import("../../../docs/js/protocol.mjs").LonLatZ) => number} the snow's height at a point
 */
const fallingNorth = (deg) => (at) => 2000 - (at[1] - 47) * MILLIDEGREE_M * 1000 * Math.tan(deg * RAD_PER_DEG);

/**
 * A guest skiing from the test point on some snow for some time at real time with some controls held and no new press of forward.
 * @param {{heading: number, velocity: number}} start - its heading, degrees, and speed, m/s
 * @param {{steer: number, forward: boolean, brake: boolean, dt: number, deg: number}} run - the controls, the simulated seconds and the snow's fall northwards, degrees
 * @returns {import("../../../docs/js/ski.mjs").Skiing} the guest after the time
 */
const skied = ({ heading, velocity }, { steer, forward, brake, dt, deg }) =>
  skiOn(
    { at: [10, 47, 2000], heading, velocity },
    {
      asked: { steer, forward, brake, kicks: 0 },
      dt,
      steerS: dt,
      glide: GLIDE,
      snow: fallingNorth(deg),
    },
  );

await test("left and right only turn the skier's heading: standing it turns on the spot, moving it never leaves its heading", () => {
  const turned = skied({ heading: 0, velocity: 0 }, { steer: 1, forward: false, brake: false, dt: 1, deg: 0 });
  assert.ok(Math.abs(turned.heading - 90) < 1e-9);
  assert.deepEqual(turned.at.slice(0, 2), [10, 47]);
  const left = skied({ heading: 0, velocity: 0 }, { steer: -1, forward: false, brake: false, dt: 0.5, deg: 0 });
  assert.ok(Math.abs(left.heading + 45) < 1e-9);
  // A skier running straight north down the fall line turning left for a short step moves along its new heading, never sideways.
  const step = skied({ heading: 0, velocity: 10 }, { steer: -1, forward: false, brake: false, dt: 0.05, deg: 20 });
  const [east, north] = [(step.at[0] - 10) * Math.cos(47 * RAD_PER_DEG), step.at[1] - 47];
  assert.ok(Math.abs(Math.atan2(east, north) / RAD_PER_DEG - step.heading) < 1e-6);
  assert.ok(step.heading < 0);
});

// Regression: the controls steered over the simulated seconds, so at ten times real time one press turned the skier ten times as far and overshot.
await test("one press turns the skier as far at every simulation speed as at real time, standing and carving alike", () => {
  // Half a second of real time held right, at each of the simulation speeds, standing on snow too gentle to glide on and carving down a slope at the top speed where gravity balances friction and drag, so its speed, and with it the rate its edges grip at, holds.
  const realS = 0.5;
  const [sin, cos] = [Math.sin(20 * RAD_PER_DEG), Math.cos(20 * RAD_PER_DEG)];
  const top = Math.sqrt((2 * GLIDE.gravity * (sin - GLIDE.friction * cos)) / GLIDE.drag);
  for (const { velocity, deg } of [
    { velocity: 0, deg: 2 },
    { velocity: top, deg: 20 },
  ]) {
    const turns = [1, 2, 5, 10].map(
      (speed) =>
        skiOn(
          { at: [10, 47, 2000], heading: 0, velocity },
          {
            asked: { steer: 1, forward: false, brake: false, kicks: 0 },
            dt: realS * speed,
            steerS: realS,
            glide: GLIDE,
            snow: fallingNorth(deg),
          },
        ).heading,
    );
    const atRealTime = itemAt(turns, 0);
    assert.ok(atRealTime > 0);
    // Carving, the grade the turn leads off the fall line slows the skier a little over the longer simulated time, and its turn differs by that alone.
    for (const heading of turns) {
      assert.ok(Math.abs(heading - atRealTime) < 0.05 * atRealTime, `${String(heading)} against ${String(atRealTime)}`);
    }
  }
  // Standing, the turn is exactly the standing rate over the real seconds.
  const standing = skiOn(
    { at: [10, 47, 2000], heading: 0, velocity: 0 },
    {
      asked: { steer: 1, forward: false, brake: false, kicks: 0 },
      dt: 10 * realS,
      steerS: realS,
      glide: GLIDE,
      snow: fallingNorth(2),
    },
  );
  assert.ok(Math.abs(standing.heading - 45) < 1e-9);
});

await test("the skier never turns on its own: with no control it keeps its heading downhill, across the slope and uphill", () => {
  for (const heading of [0, 37, 90, 180, -120]) {
    const after = skied({ heading, velocity: 5 }, { steer: 0, forward: false, brake: false, dt: 20, deg: 25 });
    assert.equal(after.heading, heading);
  }
});

await test("gravity speeds the skier up downhill to where friction and drag balance it, a tuck runs faster, and uphill it stops rather than climbs", () => {
  const [sin, cos] = [Math.sin(25 * RAD_PER_DEG), Math.cos(25 * RAD_PER_DEG)];
  const top = Math.sqrt((2 * GLIDE.gravity * (sin - GLIDE.friction * cos)) / GLIDE.drag);
  const upright = skied({ heading: 0, velocity: 0 }, { steer: 0, forward: false, brake: false, dt: 240, deg: 25 });
  assert.ok(Math.abs(upright.velocity - top) < 0.01 * top);
  const tucked = skied({ heading: 0, velocity: 0 }, { steer: 0, forward: true, brake: false, dt: 240, deg: 25 });
  assert.ok(tucked.velocity > upright.velocity);
  const uphill = skied({ heading: 180, velocity: 8 }, { steer: 0, forward: false, brake: false, dt: 20, deg: 10 });
  assert.equal(uphill.velocity, 0);
  assert.ok(uphill.at[1] < 47);
  // Standing on snow too gentle to glide on, the skier stays where it stands.
  const standing = skied({ heading: 0, velocity: 0 }, { steer: 0, forward: false, brake: false, dt: 10, deg: 2 });
  assert.deepEqual(standing.at.slice(0, 2), [10, 47]);
});

await test("a tuck runs to the top speed where gravity balances friction and drag: about 80 km/h on a typical blue, 120 km/h on a typical red or black", () => {
  const kmhPerMS = 3.6;
  // The learned typical grades of blue and of red or black, percent, that the planner fitted the tuck's drag to.
  for (const { grade, top } of [
    { grade: 15.58, top: 80 },
    { grade: 26.1, top: 120 },
  ]) {
    const deg = Math.atan(grade / 100) / RAD_PER_DEG;
    const tucked = skied({ heading: 0, velocity: MEAN_MS }, { steer: 0, forward: true, brake: false, dt: 240, deg });
    const [sin, cos] = [Math.sin(deg * RAD_PER_DEG), Math.cos(deg * RAD_PER_DEG)];
    const balance = Math.sqrt((2 * GLIDE.gravity * (sin - GLIDE.friction * cos)) / GLIDE.tuck);
    assert.ok(Math.abs(tucked.velocity - balance) < 0.01 * balance);
    assert.ok(Math.abs(tucked.velocity * kmhPerMS - top) < 5);
    // Let go, the skier slows to where its upright drag balances gravity.
    const relaxed = skiOn(tucked, {
      asked: { steer: 0, forward: false, brake: false, kicks: 0 },
      dt: 240,
      steerS: 240,
      glide: GLIDE,
      snow: fallingNorth(deg),
    });
    const upright = Math.sqrt((2 * GLIDE.gravity * (sin - GLIDE.friction * cos)) / GLIDE.drag);
    assert.ok(Math.abs(relaxed.velocity - upright) < 0.01 * upright);
  }
});

await test("the brake stops the skier on the steepest piste and holds it there", () => {
  const stopped = skied({ heading: 0, velocity: MEAN_MS }, { steer: 0, forward: false, brake: true, dt: 6, deg: 35 });
  assert.equal(stopped.velocity, 0);
  const held = skiOn(stopped, {
    asked: { steer: 0, forward: false, brake: true, kicks: 0 },
    dt: 5,
    steerS: 5,
    glide: GLIDE,
    snow: fallingNorth(35),
  });
  assert.deepEqual(held.at, stopped.at);
});

await test("a press of forward pushes a slower skier straight to the planner's push speed and does nothing to a faster one, and holding it only tucks", () => {
  const held = skied({ heading: 0, velocity: 0 }, { steer: 0, forward: true, brake: false, dt: 30, deg: 0 });
  assert.equal(held.velocity, 0);
  const kick = (/** @type {number} */ velocity, /** @type {number} */ kicks) =>
    skiOn(
      { at: [10, 47, 2000], heading: 0, velocity },
      {
        asked: { steer: 0, forward: true, brake: false, kicks },
        dt: 0.001,
        steerS: 0.001,
        glide: GLIDE,
        snow: fallingNorth(0),
      },
    );
  // One press from rest gives the planner's push speed, less only what the snow takes over the step.
  const once = kick(0, 1);
  assert.ok(Math.abs(once.velocity - GLIDE.push) < 0.01);
  assert.ok(once.at[1] > 47);
  // Many presses in one step are one push, and a press below the push speed brings the skier straight to it.
  assert.equal(kick(0, 5).velocity, once.velocity);
  assert.equal(kick(1, 1).velocity, once.velocity);
  // A press at 10 m/s does nothing: the skier runs on as it would without it.
  assert.deepEqual(kick(10, 1), kick(10, 0));
});

// Regression: the paused speed 0 passes no simulated time, and a press of forward then still kicked the frozen guest on.
await test("where no simulated time passes, paused, the skier stays exactly as it is whatever the controls ask", () => {
  /** @type {import("../../../docs/js/ski.mjs").Skiing} */
  const skier = { at: [10, 47, 2000], heading: 30, velocity: 8 };
  const paused = skiOn(skier, {
    asked: { steer: 1, forward: true, brake: true, kicks: 3 },
    dt: 0,
    steerS: 1,
    glide: GLIDE,
    snow: fallingNorth(20),
  });
  assert.deepEqual(paused, skier);
});

// Regression: snow drawn ahead of the skier but not behind it made its grade infinite and its next point NaN, which crashed the app while the scene's tiles reloaded.
/**
 * A skier running north down snow of 20 degrees drawn only north or only south of the test point, after half a second.
 * @param {boolean} drawnNorth - whether the snow is drawn north of the point, else south of it
 * @returns {import("../../../docs/js/ski.mjs").Skiing} the skier after the time
 */
const skiedHalfDrawn = (drawnNorth) =>
  skiOn(
    { at: [10, 47, 2000], heading: 0, velocity: 10 },
    {
      asked: { steer: 0, forward: false, brake: false, kicks: 0 },
      dt: 0.5,
      steerS: 0.5,
      glide: GLIDE,
      snow: (at) => {
        // The map refuses a point that is not a number, as MapLibre's LngLat does.
        assert.ok(Number.isFinite(at[0]) && Number.isFinite(at[1]));
        const isDrawn = at[1] >= 47 === drawnNorth;
        if (isDrawn) {
          return fallingNorth(20)(at);
        } else if (!isDrawn) {
          return -Infinity;
        } else {
          throw new Error("unreachable: a point lies on the drawn side or not");
        }
      },
    },
  );

await test("a skier with snow drawn on one side of it only stops where it stands", () => {
  const ahead = skiedHalfDrawn(true);
  const behind = skiedHalfDrawn(false);
  assert.deepEqual(ahead.at, [10, 47, 2000]);
  assert.equal(ahead.velocity, 0);
  assert.deepEqual(behind.at, [10, 47, 2000]);
  assert.equal(behind.velocity, 0);
});

// Regression: with no ground loaded under the skier its grade was NaN and the map was asked for the snow at a NaN point, which crashed the app at the Silvrettabahn's valley station.
await test("a skier never moves where no snow is drawn, waiting where it stands until its ground is drawn", () => {
  const none = skiOn(
    { at: [10, 47, 2000], heading: 0, velocity: 10 },
    {
      asked: { steer: 0, forward: false, brake: false, kicks: 0 },
      dt: 1,
      steerS: 1,
      glide: GLIDE,
      snow: (at) => {
        // The map refuses a point that is not a number, as MapLibre's LngLat does.
        assert.ok(Number.isFinite(at[0]) && Number.isFinite(at[1]));
        return -Infinity;
      },
    },
  );
  assert.deepEqual(none.at, [10, 47, 2000]);
  assert.equal(none.velocity, 0);
});

await test("a pole's foot stands on the snow as drawn, its top and its plate as high above it as above the slope's line", () => {
  const pole = itemAt(
    polesOf(
      {
        coords: NORTHWARDS,
        along: cumulative(NORTHWARDS),
        width: [30, 30, 30],
        class: "red",
        name: "1",
      },
      WHOLE_EDGES,
    ),
    0,
  );
  const onSnow = poleOnSnow(pole, () => 1234);
  assert.equal(onSnow.from[2], 1234);
  assert.ok(Math.abs(onSnow.to[2] - onSnow.from[2] - (pole.to[2] - pole.from[2])) < 1e-9);
  assert.ok(Math.abs(onSnow.plate[2] - onSnow.from[2] - (pole.plate[2] - pole.from[2])) < 1e-9);
});

/**
 * A way of a test node north of the test point: a run, a ride up or a ride down.
 * @param {import("../../../docs/js/protocol.mjs").SkiWay["kind"]} kind - its kind
 * @param {string} id - its object
 * @param {number} north - metres north of the test point at its start
 * @returns {import("../../../docs/js/protocol.mjs").SkiWay} the way
 */
const wayAt = (kind, id, north) => ({
  kind,
  id,
  to: id,
  coords: [
    [10, 47 + north * NORTH_DEG, 2000],
    [10, 47 + (north + 100) * NORTH_DEG, 1950],
  ],
  width: [30, 30],
});

await test("only the rides out of the stations within the reach are offered for boarding, closest first and one per number key", () => {
  const nodes = Object.fromEntries(
    Array.from({ length: 30 }, (_unused, k) => {
      const way = wayAt(itemAt(["lift", "lift_down", "slope"], k % 3), `w${String(k)}`, 10 * (30 - k));
      return [`n${String(k)}`, { at: itemAt(way.coords, 0), ways: [way], against: [] }];
    }),
  );
  const near = (/** @type {number} */ reach) => offersNear({ nodes, tunnels: [], board_m: reach }, [10, 47, 2000]);
  const offered = near(95);
  assert.ok(offered.every((offer) => "way" in offer && offer.way.kind !== "slope" && offer.allowed));
  assert.ok(offered.every(({ distance }) => distance <= 95));
  assert.deepEqual(
    offered.map(({ distance }) => distance),
    offered.map(({ distance }) => distance).toSorted((a, b) => a - b),
  );
  assert.equal(offered.length, 6);
  assert.equal(near(1000).length, MOST_BOARDINGS);
  assert.deepEqual(near(5), []);
});

/**
 * What a numbered button offers, by the id of its lift or of its tunnel's slope.
 * @param {import("../../../docs/js/ski.mjs").Offer} offer - the offer
 * @returns {string} the id
 */
const offerId = (offer) => {
  if ("way" in offer) {
    return offer.way.id;
  } else if ("tunnel" in offer) {
    return offer.tunnel.slope;
  } else {
    throw new Error("unreachable: an offer is a lift or a tunnel");
  }
};

await test("the boardings the design allows come first and the rides down of lifts it rides up only after them, each closest first, numbered on through both up to nine", () => {
  // Owner: a guest may ride any lift down; what the design allows is listed first, highlighted, the other rides down after it.
  const ups = Array.from({ length: 4 }, (_unused, k) => wayAt("lift", `up${String(k)}`, 40 - 10 * k));
  const twoWay = wayAt("lift_down", "both", 35);
  const downs = Array.from({ length: 7 }, (_unused, k) => wayAt("lift_down", `down${String(k)}`, 3 * k));
  const nodes = {
    bottoms: { at: itemAt(itemAt(ups, 0).coords, 0), ways: [...ups, wayAt("slope", "run", 0)], against: [] },
    tops: { at: itemAt(twoWay.coords, 0), ways: [twoWay], against: downs },
  };
  const offered = offersNear({ nodes, tunnels: [], board_m: 60 }, [10, 47, 2000]);
  // The allowed ones closest first, though every plain ride down stands nearer than all of them, then the plain ones closest first, cut at nine.
  assert.deepEqual(
    offered.map((offer) => offerId(offer)),
    ["up3", "up2", "up1", "both", "up0", "down0", "down1", "down2", "down3"],
  );
  assert.deepEqual(
    offered.map((offer) => offer.allowed),
    [true, true, true, true, true, false, false, false, false],
  );
  assert.equal(offered.length, MOST_BOARDINGS);
  // Without the allowed ones the plain ones number from one.
  const only = offersNear({ nodes: { tops: { ...nodes.tops, ways: [] } }, tunnels: [], board_m: 60 }, [10, 47, 2000]);
  assert.deepEqual(
    only.map((offer) => offerId(offer)),
    downs.map((way) => way.id),
  );
});

await test("a tunnel's portal within the reach is offered as a lift is, and passing through stands the guest at the other portal facing out", () => {
  /** @type {import("../../../docs/js/protocol.mjs").SkiTunnel} */
  const tunnel = {
    slope: "s1",
    portals: [
      [10, 47 + 20 * NORTH_DEG, 2000],
      [10, 47 + 220 * NORTH_DEG, 1999],
    ],
    headings: [180, 0],
    length: 200,
  };
  const lift = wayAt("lift", "l1", 30);
  const signs = {
    nodes: { n1: { at: itemAt(lift.coords, 0), ways: [lift], against: [] } },
    tunnels: [tunnel],
    board_m: 40,
  };
  const offered = offersNear(signs, [10, 47, 2000]);
  assert.deepEqual(
    offered.map((offer) => offer.distance),
    offered.map((offer) => offer.distance).toSorted((a, b) => a - b),
  );
  assert.equal(offered.length, 2);
  const passage = itemAt(offered, 0);
  assert.ok("tunnel" in passage);
  assert.equal(passage.from, 0);
  const out = passedThrough(passage);
  assert.deepEqual(out, { at: itemAt(tunnel.portals, 1), heading: 0 });
  assert.deepEqual(offersNear(signs, [10, 47 - 100 * NORTH_DEG, 2000]), []);
});

await test("the run under the guest is the slope whose width holds it; off the pistes there is none", () => {
  const run = wayAt("slope", "s", 0);
  assert.equal(runAt([run], [10, 47 + 50 * NORTH_DEG, 0]), run);
  assert.equal(runAt([run], [10 + 10 * NORTH_DEG, 47 + 50 * NORTH_DEG, 0]), run);
  assert.equal(runAt([run], [10 + 40 * NORTH_DEG, 47 + 50 * NORTH_DEG, 0]), null);
});

// The planner's time between two carriers of the test chairlift, s.
const HEADWAY_S = 8;

/**
 * A straight chairlift northwards, its rope sampled every 2 m as the planner samples it, a carrier leaving its bottom station every headway the planner gives.
 * @param {number} lengthM - its length
 * @param {number | null} headway - the planner's time between two carriers, s, null for a shuttle
 * @returns {import("../../../docs/js/ski.mjs").SkiLift} the lift
 */
const straightLift = (lengthM, headway) => {
  const along = Array.from({ length: lengthM / 2 + 1 }, (_unused, k) => 2 * k);
  /** @type {import("../../../docs/js/protocol.mjs").LonLatZ[]} */
  const cable = along.map((s) => [10, 47 + s / (MILLIDEGREE_M * 1000), 1500 + s / 4]);
  return /** @type {import("../../../docs/js/ski.mjs").SkiLift} */ (
    /** @type {unknown} */ ({
      id: "up",
      type: "chairlift",
      cable,
      along,
      ground: along.map((s) => 1490 + s / 4),
      persons: 6,
      speed: 5,
      station_speed: 1,
      speed_change: [8.5, 16],
      headway,
      gauge: 5,
      plan: { back: 5, front: 16, half: 5, top: 8 },
      hang: 5,
      exit_towers: [],
      exit_along: [],
      pylon_holds: [],
      exit_holds: [],
      boxes: [24, 24],
    })
  );
};

/**
 * A carrier place as text, to compare sets of places.
 * @param {import("../../../docs/js/ski.mjs").CarrierPlace} place - the place
 * @returns {string} its strand and metres along the line
 */
const placeKey = (place) => `${String(place.strand)}:${place.s.toFixed(6)}`;

/**
 * Carrier places as sorted text.
 * @param {import("../../../docs/js/ski.mjs").CarrierPlace[]} places - the places
 * @returns {string[]} their keys in order
 */
const placeKeys = (places) => places.map((place) => placeKey(place)).toSorted((a, b) => a.localeCompare(b));

await test("a detachable lift's carriers run at the station speed through its housings and at the line speed between them", () => {
  const lift = straightLift(2000, HEADWAY_S);
  const speeds = carrierPlaces(lift, 100).map((place, k) => ({
    s: place.s,
    speed: Math.abs(itemAt(carrierPlaces(lift, 100.01), k).s - place.s) / 0.01,
  }));
  const inside = speeds.filter(({ s }) => s > 0.5 && s < 8);
  const between = speeds.filter(({ s }) => s > 50 && s < 1950);
  assert.ok(inside.length > 0 && inside.every(({ speed }) => Math.abs(speed - 1) < 1e-6));
  assert.ok(between.every(({ speed }) => Math.abs(speed - lift.speed) < 1e-6));
  // Regression: a rounded carrier count spread round the loop ran the carriers at another spacing than the planner's.
  // A carrier leaves the bottom station every headway, so on the line they all run exactly the line speed times it apart.
  const line = carrierPlaces(lift, 100)
    .filter(({ s, strand }) => strand === 1 && s > 50 && s < 1950)
    .map(({ s }) => s)
    .toSorted((a, b) => a - b);
  assert.ok(line.length > 40);
  const gaps = line.slice(1).map((s, k) => s - itemAt(line, k));
  assert.ok(gaps.every((gap) => Math.abs(gap - lift.speed * HEADWAY_S) < 1e-6));
});

/**
 * A carrier's speed up a lift's line where it passes each of many points, by the planner's motion: its place a moment before and after each of its times.
 * @param {import("../../../docs/js/ski.mjs").SkiLift} lift - the lift
 * @returns {{s: number, speed: number}[]} the points from the bottom station to the top, m, and its speed there, m/s
 */
const speedsUp = (lift) => {
  const ride = { lift, down: false, strand: 1, departs: 0 };
  const step = 0.002;
  return Array.from({ length: 40_000 }, (_unused, k) => k * 0.02 + step).map((t) => ({
    s: ridePlace(ride, t).s,
    speed: (ridePlace(ride, t + step).s - ridePlace(ride, t - step).s) / (2 * step),
  }));
};

await test("a detached carrier runs level at the station speed up to its hood's round pillar, then speeds up steadily to the line speed by the front and leaves at it", () => {
  // Regression (Sölden, Seiterkar): a chair sped up only once it had left its hood, and a gondola cabin crept through at a quarter of a chair's speed.
  for (const [type, change] of /** @type {const} */ ([
    ["chairlift", [8.5, 16]],
    ["gondola", [9.725, 17.6]],
  ])) {
    const lift = {
      ...straightLift(2000, HEADWAY_S),
      type,
      speed_change: /** @type {[number, number]} */ ([...change]),
    };
    const [pillar, front] = change;
    const speeds = speedsUp(lift).filter(({ s }) => s < 1000);
    const atBack = speeds.filter(({ s }) => s > 0.1 && s < pillar - 0.1);
    const changing = speeds.filter(({ s }) => s > pillar && s < front);
    const out = speeds.filter(({ s }) => s > front + 0.1);
    assert.ok(atBack.length > 0 && atBack.every(({ speed }) => Math.abs(speed - lift.station_speed) < 1e-6));
    assert.ok(out.length > 0 && out.every(({ speed }) => Math.abs(speed - lift.speed) < 1e-6));
    assert.ok(changing.length > 10);
    assert.ok(changing.every(({ speed }) => speed > lift.station_speed && speed < lift.speed + 1e-9));
    assert.ok(changing.slice(1).every(({ speed }, k) => speed >= itemAt(changing, k).speed - 1e-9));
    assert.ok(Math.abs(itemAt(changing, -1).speed - lift.speed) < 0.05);
  }
});

await test("a shuttle's two cabins stand in their stations for the dwell, then one rides up while the other comes down", () => {
  const tram = {
    ...straightLift(1000, null),
    type: /** @type {const} */ ("aerial_tram"),
    station_speed: 5,
    speed_change: /** @type {[number, number]} */ ([0, 0]),
    headway: null,
    dwell: 40,
  };
  assert.deepEqual(
    carrierPlaces(tram, 20).map(({ s }) => s),
    [0, 1000],
  );
  assert.ok(Math.abs(itemAt(carrierPlaces(tram, 50), 0).s - 50) < 1e-9);
  // A guest boarding at once rides the cabin standing there once its dwell is over, and steps off at the top.
  const ride = boardAt(tram, { down: false, clock: 20 });
  assert.equal(ride.departs, 40);
  assert.equal(ridePlace(ride, 30).s, 0);
  assert.equal(hasArrived(ride, 239), false);
  assert.equal(hasArrived(ride, 240), true);
  // Riding down, the guest rides the other cabin from the top.
  const down = boardAt(tram, { down: true, clock: 20 });
  assert.deepEqual(ridePlace(down, 60), { s: 900, strand: -1 });
});

/**
 * Check a shuttle boarding: the guest rides the next cabin to dock at its station, on whichever track, from its dock to the other station, and no cabin leaves the station before it.
 * @param {import("../../../docs/js/ski.mjs").SkiLift} tram - a 1000 m shuttle of a 40 s dwell and a 200 s ride
 * @param {{down: boolean, clock: number}} boarding - whether the guest rides down, and when it boards, simulated seconds
 */
const expectNextCabin = (tram, { down, clock }) => {
  const [dwell, up, length] = [40, 200, 1000];
  // Whether a cabin on a track stands at a station at a time.
  const docked = (/** @type {number} */ t, /** @type {number} */ strand, /** @type {number} */ station) =>
    carrierPlaces(tram, t).some((place) => place.strand === strand && Math.abs(place.s - station) < 1e-6);
  const ride = boardAt(tram, { down, clock });
  const station = Number(down) * length;
  // Each station sees a cabin leave every half round, so a guest never waits longer than that.
  assert.ok(ride.departs >= clock && ride.departs - clock <= dwell + up);
  // The guest's cabin stands at its station from when it docks, or from the boarding if it stands there already, until it leaves with the guest, who waits there on its platform.
  const docks = Math.max(ride.departs - dwell, clock);
  assert.ok([docks, (docks + ride.departs) / 2, ride.departs].every((t) => docked(t, ride.strand, station)));
  assert.ok([clock, docks, ride.departs].every((t) => ridePlace(ride, t).s === station));
  // The guest stays in its own cabin all the way and arrives at the other station with it.
  const own = (/** @type {number} */ t) => carrierPlaces(tram, t).filter((place) => place.strand === ride.strand);
  assert.ok(
    [ride.departs + 1, ride.departs + up / 2, ride.departs + up - 1].every((t) =>
      own(t).some((place) => Math.abs(place.s - ridePlace(ride, t).s) < 1e-6),
    ),
  );
  assert.ok(docked(ride.departs + up, ride.strand, length - station));
  assert.equal(hasArrived(ride, ride.departs + up), true);
  // No cabin, on either track, leaves the guest's station before the guest's own cabin does.
  const steps = Array.from({ length: 101 }, (_unused, j) => clock + ((ride.departs - clock) * j) / 100);
  const leaves = (/** @type {number} */ j, /** @type {number} */ strand) =>
    docked(itemAt(steps, j), strand, station) && !docked(itemAt(steps, j + 1), strand, station);
  assert.ok(steps.slice(0, -2).every((_t, j) => !leaves(j, 1) && !leaves(j, -1)));
};

await test("a guest boarding a shuttle at either station at any time rides the next cabin docking there, on whichever track it docks", () => {
  const tram = {
    ...straightLift(1000, null),
    type: /** @type {const} */ ("aerial_tram"),
    station_speed: 5,
    speed_change: /** @type {[number, number]} */ ([0, 0]),
    headway: null,
    dwell: 40,
  };
  // Spread over many rounds, landing on and around the instants cabins dock and leave.
  for (const k of Array.from({ length: 300 }, (_unused, j) => j)) {
    const clock = (k * 37.3) % 2000;
    expectNextCabin(tram, { down: false, clock });
    expectNextCabin(tram, { down: true, clock });
  }
});

await test("a guest boarding a chairlift rides the next chair through the bottom station up to the top", () => {
  const lift = straightLift(2000, HEADWAY_S);
  const ride = boardAt(lift, { down: false, clock: 7.3 });
  assert.ok(ride.departs >= 7.3);
  const chair = carrierPlaces(lift, ride.departs + 60).find(
    (place) => place.strand === 1 && Math.abs(place.s - ridePlace(ride, ride.departs + 60).s) < 1e-6,
  );
  assert.ok(chair !== undefined);
  assert.equal(ridePlace(ride, ride.departs - 1).s, 0);
});

/**
 * Check that a ride's countdown runs down with the clock: to its carrier's departure until it leaves, then to its arrival, which reaches nought just as the guest arrives.
 * @param {import("../../../docs/js/ski.mjs").Ride} ride - the ride
 * @param {{boarded: number, up: number}} times - when the guest boarded and its carrier's time from station to station, s
 */
const expectCountingDown = (ride, { boarded, up }) => {
  const waits = Array.from({ length: 11 }, (_unused, k) => boarded + ((ride.departs - boarded) * k) / 11);
  assert.ok(waits.every((t) => countdownOf(ride, t).to === "departure"));
  assert.ok(waits.every((t) => Math.abs(countdownOf(ride, t).seconds - (ride.departs - t)) < 1e-9));
  const rides = Array.from({ length: 11 }, (_unused, k) => ride.departs + (up * k) / 11);
  assert.ok(rides.every((t) => countdownOf(ride, t).to === "arrival"));
  assert.ok(rides.every((t) => Math.abs(countdownOf(ride, t).seconds - (ride.departs + up - t)) < 1e-6));
  // The arrival's countdown is nought just where the ride ends.
  assert.equal(hasArrived(ride, ride.departs + up - 1e-6), false);
  assert.equal(hasArrived(ride, ride.departs + up), true);
  assert.ok(Math.abs(countdownOf(ride, ride.departs + up).seconds) < 1e-6);
};

await test("a chairlift ride counts down to the next chair's departure, then to its arrival by the carrier motion over the line left", () => {
  const lift = straightLift(2000, HEADWAY_S);
  const [length, [pillar, front]] = [itemAt(lift.along, -1), lift.speed_change];
  // A chair runs at the station speed up to the pillar, changes speed uniformly up to the front, and runs at the line speed between the two fronts.
  const housing = pillar / lift.station_speed + (2 * (front - pillar)) / (lift.station_speed + lift.speed);
  const up = 2 * housing + (length - 2 * front) / lift.speed;
  const gap = HEADWAY_S;
  const boarded = 0.3;
  const ride = boardAt(lift, { down: false, clock: boarded });
  assert.ok(Math.abs(ride.departs - gap) < 1e-9);
  expectCountingDown(ride, { boarded, up });
  // Halfway up the line, the time left is the distance left to the top's front at the line speed, plus the top's housing.
  const half = ride.departs + up / 2;
  const left = (length - front - ridePlace(ride, half).s) / lift.speed + housing;
  assert.ok(Math.abs(countdownOf(ride, half).seconds - left) < 1e-6);
  // The panel shows it in whole seconds, as the lift details show a ride time.
  assert.equal(countdownLine(ride, boarded), "⏳ Departs in 0:08 min");
  assert.equal(countdownLine(ride, ride.departs), "⏳ Arrives in 6:56 min");
  // A guest who skis has no countdown.
  assert.equal(countdownLine(null, half), "");
});

await test("an aerial tram ride counts down to its cabin's departure at the end of its dwell, then to its arrival, either way", () => {
  const tram = {
    ...straightLift(1000, null),
    type: /** @type {const} */ ("aerial_tram"),
    station_speed: 5,
    speed_change: /** @type {[number, number]} */ ([0, 0]),
    headway: null,
    dwell: 40,
  };
  const up = itemAt(tram.along, -1) / tram.speed;
  // Boarding during the dwell, the guest's cabin leaves at its end; boarding just after a cabin left, the next one leaves a dwell and a ride later.
  for (const [down, boarded, departs] of /** @type {const} */ ([
    [false, 20, 40],
    [true, 20, 40],
    [false, 50, 280],
    [true, 250, 280],
  ])) {
    const ride = boardAt(tram, { down, clock: boarded });
    assert.equal(ride.departs, departs);
    expectCountingDown(ride, { boarded, up });
  }
  const ride = boardAt(tram, { down: false, clock: 50 });
  assert.equal(countdownLine(ride, 50), "⏳ Departs in 3:50 min");
  assert.equal(countdownLine(ride, 280), "⏳ Arrives in 3:20 min");
  assert.equal(countdownLine(ride, 380), "⏳ Arrives in 1:40 min");
});

/**
 * Check where the guests of both tracks alight at the station a ride arrives at: exactly at their carrier's drop point there, its point at the line's end on its strand half the gauge out from the line, on opposite sides of the line.
 * @param {import("../../../docs/js/ski.mjs").SkiLift} lift - the lift
 * @param {boolean} down - whether the ride goes down, to the bottom station
 */
const expectAlightsAtDrop = (lift, down) => {
  const station = itemAt(stationsOf(lift), 1 - Number(down));
  const angle = station.heading * RAD_PER_DEG;
  const end = Number(!down) * itemAt(lift.along, -1);
  // Each alighting point in the station's frame: across to the right of its heading and along it from its line's end, m.
  const spots = [1, -1].map((strand) => {
    const out = alightingOf({ lift, down, strand, departs: 0 });
    const drop = carrierAt(lift, { s: end, strand }).at;
    assert.ok(Math.hypot(...metresBetween(drop, out.at)) < TOLERANCE_M && Math.abs(drop[2] - out.at[2]) < TOLERANCE_M);
    const [east, north] = metresBetween(station.at, out.at);
    return {
      across: east * Math.cos(angle) - north * Math.sin(angle),
      along: east * Math.sin(angle) + north * Math.cos(angle),
    };
  });
  for (const { across, along } of spots) {
    assert.ok(Math.abs(Math.abs(across) - lift.gauge / 2) < TOLERANCE_M && Math.abs(along) < TOLERANCE_M);
  }
  assert.ok(itemAt(spots, 0).across * itemAt(spots, 1).across < 0);
};

// Regression: a guest alighting stood 1 m inside a corner of its station's platform, away from where its carrier set it down.
await test("a guest alights exactly where its carrier sets it down, at the line's end of the station it arrives at on its carrier's side, up or down", () => {
  const tram = {
    ...straightLift(1000, null),
    type: /** @type {const} */ ("aerial_tram"),
    station_speed: 5,
    speed_change: /** @type {[number, number]} */ ([0, 0]),
    headway: null,
    dwell: 40,
  };
  expectAlightsAtDrop(tram, false);
  expectAlightsAtDrop(tram, true);
  expectAlightsAtDrop(straightLift(2000, HEADWAY_S), false);
});

/**
 * A lift laid out as straightLift lays it, turned round its bottom station from northwards onto a bearing in plan, its rope's heights and distances kept.
 * @param {import("../../../docs/js/ski.mjs").SkiLift} lift - the lift northwards
 * @param {number} bearing - degrees clockwise from north
 * @returns {import("../../../docs/js/ski.mjs").SkiLift} the turned lift
 */
const turnedLift = (lift, bearing) => {
  const [east, north] = [Math.sin(bearing * RAD_PER_DEG), Math.cos(bearing * RAD_PER_DEG)];
  const lonM = MILLIDEGREE_M * 1000 * Math.cos(47 * RAD_PER_DEG);
  return {
    ...lift,
    cable: lift.along.map(
      (s, k) =>
        /** @type {import("../../../docs/js/protocol.mjs").LonLatZ} */ ([
          10 + (s * east) / lonM,
          47 + (s * north) / (MILLIDEGREE_M * 1000),
          itemAt(lift.cable, k)[2],
        ]),
    ),
  };
};

// Regression: a guest alighting faced its arrival station's own heading, back down the line after a ride up and back up it after a ride down, and a tram's guest rode facing its cabin's heading, back down the line on one track.
await test("a guest waits, rides and alights facing the way its lift carries it, up the line on a ride up and down it on a ride down, on every lift type and either track, so stepping off never turns it", () => {
  const circulating = straightLift(1000, HEADWAY_S);
  const lifts = [
    .../** @type {const} */ (["surface_lift", "chairlift", "gondola", "three_s"]).map((type) => ({
      ...circulating,
      type,
    })),
    {
      ...circulating,
      type: /** @type {const} */ ("aerial_tram"),
      station_speed: 5,
      speed_change: /** @type {[number, number]} */ ([0, 0]),
      headway: null,
      dwell: 40,
    },
  ].map((lift) => turnedLift(lift, 60));
  assert.deepEqual(
    lifts.map((lift) => lift.type),
    [...LIFT_TYPES],
  );
  for (const lift of lifts) {
    const stations = stationsOf(lift);
    for (const down of [false, true]) {
      // The bearing in plan from the station the guest boards at towards the one it arrives at.
      const [east, north] = metresBetween(itemAt(stations, Number(down)).at, itemAt(stations, 1 - Number(down)).at);
      const travel = Math.atan2(east, north) / RAD_PER_DEG;
      for (const strand of [1, -1]) {
        const ride = { lift, down, strand, departs: 0 };
        const label = `${lift.type} ${String(down)} ${String(strand)}`;
        // The ride's time from its departure to its arrival, s.
        const up = countdownOf(ride, 0).seconds;
        // The guest waiting in the station, on its way and arriving, then stepping off.
        const clocks = [-5, 0.25 * up, 0.5 * up, 0.75 * up, up];
        for (const { heading } of [...clocks.map((clock) => riderAt(ride, clock)), alightingOf(ride)]) {
          assert.ok(Math.abs(turn(travel, heading)) < 1e-2, label);
          // Up the line along the lift's bearing, down it the opposite way.
          assert.ok(Math.abs(turn(60 + Number(down) * 180, heading)) < 1e-2, label);
        }
        assert.equal(alightingOf(ride).heading, riderAt(ride, up).heading, label);
        // The guest rides where its carrier is.
        assert.deepEqual(riderAt(ride, 0.5 * up).at, carrierAt(lift, ridePlace(ride, 0.5 * up)).at, label);
      }
    }
  }
});

await test("the carriers near a point are exactly those of all the planner's carriers on the rope within reach", () => {
  const lift = straightLift(2000, HEADWAY_S);
  const clock = 123.4;
  const all = placeKeys(carrierPlaces(lift, clock));
  // A reach over the whole line places every carrier, each where carrierPlaces puts it.
  const far = { at: itemAt(lift.cable, 0), reach: 10_000 };
  assert.deepEqual(placeKeys(carrierPlacesNear(lift, clock, far)), all);
  // A reach round the middle places the carriers there and no other.
  const near = { at: itemAt(lift.cable, 500), reach: 300 };
  const placed = carrierPlacesNear(lift, clock, near);
  const inReach = carrierPlaces(lift, clock).filter((place) => Math.abs(place.s - 1000) <= 300);
  assert.ok(inReach.length > 0);
  assert.ok(inReach.every((place) => placed.some((other) => placeKey(other) === placeKey(place))));
  assert.ok(placed.every((place) => Math.abs(place.s - 1000) <= 302 && all.includes(placeKey(place))));
});

// The frames of a ride sampled at each simulation speed, the frames of a 60 Hz display, and how near the guest a carrier is drawn, m.
const RIDE_FRAMES = 40;
const FRAMES_PER_S = 60;
const DRAWN_NEAR_M = 50;

// Regression: the guest seemed out of sync with its carrier at high simulation speeds; at every frame it rides exactly where one of the carriers drawn round it is.
await test("a guest rides exactly where its carrier is drawn at every frame of every simulation speed, on every lift type, up and down", () => {
  const circulating = straightLift(1000, HEADWAY_S);
  const lifts = [
    .../** @type {const} */ (["surface_lift", "chairlift", "gondola", "three_s"]).map((type) => ({
      ...circulating,
      type,
    })),
    {
      ...circulating,
      type: /** @type {const} */ ("aerial_tram"),
      station_speed: 5,
      speed_change: /** @type {[number, number]} */ ([0, 0]),
      headway: null,
      dwell: 40,
    },
  ];
  const steps = SPEEDS.filter((speed) => speed > 0).map((speed) => speed / FRAMES_PER_S);
  for (const lift of lifts) {
    for (const down of [false, true]) {
      for (const step of steps) {
        const ride = boardAt(lift, { down, clock: 77.7 });
        const frames = Math.floor(countdownOf(ride, ride.departs).seconds / step);
        for (const j of Array.from({ length: RIDE_FRAMES }, (_unused, k) => k + 1)) {
          const clock = ride.departs + Math.ceil((j * frames) / (RIDE_FRAMES + 1)) * step;
          const guest = riderAt(ride, clock).at;
          const drawn = carrierPlacesNear(lift, clock, { at: guest, reach: DRAWN_NEAR_M }).map(
            (place) => carrierAt(lift, place).at,
          );
          const label = `${lift.type} ${String(down)} ×${String(step * FRAMES_PER_S)} at ${String(clock)}`;
          assert.ok(
            drawn.some(
              (at) => Math.hypot(...metresBetween(at, guest)) < TOLERANCE_M && Math.abs(at[2] - guest[2]) < TOLERANCE_M,
            ),
            label,
          );
        }
      }
    }
  }
});

await test("the markers stand in pairs at each step, the right one looking downhill orange-topped, and a plate shows the run's name alone", () => {
  const poles = polesOf(
    {
      coords: NORTHWARDS,
      along: cumulative(NORTHWARDS),
      width: [30, 30, 30],
      class: "blue",
      name: "7",
    },
    WHOLE_EDGES,
  );
  const plates = poles.filter((pole) => pole.hasPlate);
  assert.ok(plates.length > 2);
  assert.ok(poles.some((pole) => !pole.hasPlate));
  assert.deepEqual(
    poles.map((pole) => pole.edge),
    Array.from({ length: poles.length / 2 }, () => ["left", "right"]).flat(),
  );
  // A run named by a number shows that number alone.
  for (const plate of plates) {
    assert.deepEqual(
      Object.keys(plate).toSorted((a, b) => a.localeCompare(b)),
      ["colour", "edge", "from", "hasPlate", "key", "name", "plate", "runClass", "to"],
    );
    assert.equal(plate.name, "7");
    assert.equal(plate.key, "blue|7");
  }
});

/**
 * The points of a mesh, each [x, y, z].
 * @param {import("../../../docs/js/meshes.mjs").Mesh} mesh - the mesh
 * @returns {number[][]} its points
 */
const meshPoints = (mesh) => {
  const value = [...mesh.positions.value];
  return Array.from({ length: value.length / 3 }, (_unused, k) => [
    itemAt(value, 3 * k),
    itemAt(value, 3 * k + 1),
    itemAt(value, 3 * k + 2),
  ]);
};

/**
 * How far a lattice tower's legs stand out from its axis at a height of its body, at their outer side.
 * @param {number[][]} points - the body's points
 * @param {number} z - the height, m
 * @returns {number} metres
 */
const legsHalfAt = (points, z) =>
  Math.max(
    ...points.filter((point) => Math.abs(itemAt(point, 2) - z) < 0.2).map((point) => Math.abs(itemAt(point, 0))),
  );

await test("an aerial tram's and a 3S lift's towers are steel lattice towers, bays stretched to the planner's height under a girder at the rope, their legs splaying wide towards their foot, every other lift's round columns, and every exit tower a round column", () => {
  assert.deepEqual(Object.fromEntries(LIFT_TYPES.map((type) => [type, LIFT_LOOK[type].tower])), {
    surface_lift: "column",
    chairlift: "column",
    gondola: "column",
    three_s: "lattice",
    aerial_tram: "lattice",
  });
  // Owner rule: a 3S lift's exit tower at its station is a gondola's round column on its plinth, every other type's its own.
  assert.deepEqual(Object.fromEntries(LIFT_TYPES.map((type) => [type, LIFT_LOOK[type].exitAs])), {
    surface_lift: "surface_lift",
    chairlift: "chairlift",
    gondola: "gondola",
    three_s: "gondola",
    aerial_tram: "aerial_tram",
  });
  const heights = Array.from({ length: 39 }, (_unused, k) => 5 + 2.5 * k);
  for (const height of heights) {
    const body = latticeBodyOf(height);
    const points = meshPoints(body.mesh);
    const top = Math.max(...points.map((point) => itemAt(point, 2)));
    // The body reaches up to its girder at the planner's height, every bay keeping nearly its own proportions.
    assert.ok(Math.abs(top * body.stretch - height) < 0.2 * body.stretch);
    assert.ok(body.stretch >= 2 / 3 && body.stretch <= 3 / 2);
    // Its four legs spread out from the top down to the foot, never closing in on the way, each on its footing.
    const levels = Array.from({ length: body.bays + 1 }, (_unused, k) => legsHalfAt(points, (k * top) / body.bays));
    assert.ok(levels.slice(1).every((half, k) => half <= itemAt(levels, k) + TOLERANCE_M));
    assert.ok(itemAt(levels, 0) > itemAt(levels, -1));
    assert.ok(meshPoints(body.footings).every((point) => Math.abs(itemAt(point, 0)) <= itemAt(levels, 0) + 0.5));
  }
  // A tall tower's legs splay out to a foot at least a fifth of its height wide.
  const tall = heights.filter((height) => height >= 25);
  for (const height of tall) {
    const points = meshPoints(latticeBodyOf(height).mesh);
    assert.ok(2 * legsHalfAt(points, 0) >= height / 5, `a ${String(height)} m tower`);
  }
  // The track ropes rest on the girder's saddles at the rope, the legs reaching up into the girder, no wider than the gauge needs.
  const head = meshPoints(latticeHeadOf(10));
  const headHeights = head.map((point) => itemAt(point, 2));
  assert.ok(Math.abs(Math.max(...headHeights)) < TOLERANCE_M);
  assert.ok(Math.min(...headHeights) < -LATTICE_DROP_M && Math.max(...headHeights) > -LATTICE_DROP_M);
  assert.ok(Math.max(...head.map((point) => Math.abs(itemAt(point, 0)))) <= 10 / 2 + 0.5);
});

await test("a tram cabin hanging its station height below its track rope passes its lattice tower's legs with room to spare, down to its bottom", () => {
  // The planner's track gauge and station height of an aerial tram, m: its two ropes stand this far apart, the tower between them, and its cabins hang this far below them.
  const [tramGauge, hang] = [10, 10];
  const cabin = LIFT_LOOK.aerial_tram.carrier(150, hang).body;
  assert.ok(towerClearance("aerial_tram", cabin, tramGauge) > 1);
  // However tall the tower, its legs stand no wider than that down to the cabin's bottom; they splay out only further down.
  const across = Math.max(...meshPoints(cabin).map((point) => Math.abs(itemAt(point, 0))));
  for (const height of [20, 30, 45, 60, 80]) {
    const points = meshPoints(latticeBodyOf(height - LATTICE_DROP_M).mesh);
    const top = Math.max(...points.map((point) => itemAt(point, 2)));
    const passed = points.filter((point) => itemAt(point, 2) >= top - (hang - LATTICE_DROP_M));
    assert.ok(
      Math.max(...passed.map((point) => Math.abs(itemAt(point, 0)))) < tramGauge / 2 - across,
      `a ${String(height)} m tower`,
    );
  }
});

// The planner's shared station plan of every chairlift and gondola, m.
const HOODED_PLAN = Object.freeze({ back: 5.5, front: 17.6, half: 5.75, top: 8 });

/**
 * A lift of a type on the planner's gauge and station plan with one tower, its carriers carrying some persons, as the simulator rides it.
 * @param {{type: import("../../../docs/js/planner.mjs").LiftType, gauge: number, sizes: number[]}} lift - its type, its planner's gauge, m, and its carrier sizes, a chairlift's and a surface lift's, none on a gondola or a tram
 * @param {{persons: number, half: number}} carriers - the persons each carrier carries and its station plan's half width, m
 * @returns {import("../../../docs/js/ski.mjs").SkiLift} the lift
 */
const planLift = ({ type, gauge, sizes }, { persons, half }) =>
  skiLift(
    /** @type {import("../../../docs/js/protocol.mjs").Lift} */ (
      /** @type {unknown} */ ({
        id: "l1",
        type,
        pylons: [[10, 47, 1500, 1510]],
        stats: { gauge },
        person_sizes: sizes,
        plan: { ...HOODED_PLAN, half },
        hood: { ...HOODED_PLAN, half },
      })
    ),
    /** @type {import("../../../docs/js/protocol.mjs").SkiRope} */ (/** @type {unknown} */ ({ persons })),
  );

/**
 * A lift of a type on the planner's gauge and shared station plan with one tower, its carriers carrying some persons, as the simulator rides it.
 * @param {{type: import("../../../docs/js/planner.mjs").LiftType, gauge: number, sizes: number[]}} lift - its type, its planner's gauge, m, and its carrier sizes, a chairlift's and a surface lift's, none on a gondola or a tram
 * @param {number} persons - the persons each carrier carries
 * @returns {import("../../../docs/js/ski.mjs").SkiLift} the lift
 */
const toweredLift = (lift, persons) => planLift(lift, { persons, half: HOODED_PLAN.half });

await test("a chair hangs from its grip by one middle bar down to a bar as wide as its seat above it, whose ends come down to the seat", () => {
  for (const seats of [2, 4, 6, 8]) {
    const points = meshPoints(chairOf(seats, "raised", 3));
    const half = (seats * 0.6) / 2;
    // Above the horizontal bar only the middle bar and the grip rise, between the two ends the bar spans the seat.
    const bar = points.filter((point) => Math.abs(itemAt(point, 2) - 2.15) < 0.01);
    const above = points.filter((point) => itemAt(point, 2) > 2.25);
    assert.ok(above.length > 0 && above.every((point) => Math.abs(itemAt(point, 0)) < 0.1), `${String(seats)} seats`);
    assert.ok(Math.min(...bar.map((point) => itemAt(point, 0))) < -half + 0.1);
    assert.ok(Math.max(...bar.map((point) => itemAt(point, 0))) > half - 0.1);
    // The frame comes down both sides to the seat, and nothing reaches out beyond the seat's ends but the tubes.
    assert.ok(Math.max(...points.map((point) => Math.abs(itemAt(point, 0)))) < half + 0.1);
  }
});

// The planner's hang of a chair's point and a gondola cabin's floor below the rope, and its hood's rope height above the platform, m.
const DETACHABLE = Object.freeze({ hang: 5.15, station: 6 });
// Where a chair's yoke and a gondola cabin's roof stand above their point, the rod's foot, m.
const BODY_TOP_M = 2.15;

/**
 * How far across each point of a mesh stands from its axis, m.
 * @param {number[][]} points - the mesh's points
 * @returns {number[]} each point's x
 */
const acrossOf = (points) => points.map((point) => itemAt(point, 0));

/**
 * How high each point of a mesh stands, m.
 * @param {number[][]} points - the mesh's points
 * @returns {number[]} each point's z
 */
const heightsOf = (points) => points.map((point) => itemAt(point, 2));

await test("a chair and a gondola cabin hang from their grip by a 3 m rod above their body, so they ride above their platform", () => {
  const chair = meshPoints(chairOf(6, "raised", DETACHABLE.hang));
  const cabin = meshPoints(LIFT_LOOK.gondola.carrier(10, DETACHABLE.hang).body);
  // Owner rule: the rod is 3 m.
  assert.ok(Math.abs(DETACHABLE.hang - BODY_TOP_M - 3) < TOLERANCE_M);
  for (const points of [chair, cabin]) {
    const zs = points.map((point) => itemAt(point, 2));
    // The grip is centred on the rope, the planner's hang above the carrier's point.
    assert.ok(Math.abs(Math.max(...zs) - DETACHABLE.hang - 0.08) < 0.01);
    // Above the body only the rod and its grip rise, on the carrier's middle.
    const above = points.filter((point) => itemAt(point, 2) > BODY_TOP_M + 0.1);
    assert.ok(above.length > 0 && above.every((point) => Math.abs(itemAt(point, 0)) < 0.1));
  }
  // The hood keeps its rope height, so a carrier boards above its platform rather than on it.
  assert.ok(DETACHABLE.station - DETACHABLE.hang > 0.5);
});

await test("a surface lift's hanger is a T-bar for two and a J-bar for one, both hang no lower than the planner's stowed drop, and no other hanger is drawn", () => {
  // The planner's hang of a hanger's point below the rope and its stowed drop, which the cable's clearance holds, m.
  const [hang, stowedDrop] = [3, 1.5];
  const tbar = meshPoints(LIFT_LOOK.surface_lift.carrier(2, hang).body);
  const jbar = meshPoints(LIFT_LOOK.surface_lift.carrier(1, hang).body);
  // The T-bar's crossbar reaches out either side of its stem, the J-bar is the same hanger with a small round plate instead.
  assert.ok(Math.min(...acrossOf(tbar)) < -0.4 && Math.max(...acrossOf(tbar)) > 0.4);
  const plate = jbar.filter((point) => itemAt(point, 2) < Math.min(...heightsOf(jbar)) + 0.05);
  assert.ok(plate.every((point) => Math.hypot(itemAt(point, 0), itemAt(point, 1)) < 0.1 + TOLERANCE_M));
  assert.ok(plate.some((point) => Math.hypot(itemAt(point, 0), itemAt(point, 1)) > 0.09));
  // Above its foot a J-bar is a T-bar: the same grip, recoil box, cord and stem.
  const rodTop = (/** @type {number[][]} */ points) =>
    points
      .filter((point) => itemAt(point, 2) > Math.min(...heightsOf(points)) + 0.05)
      .map((point) => point.join(","))
      .toSorted((a, b) => a.localeCompare(b));
  assert.deepEqual(rodTop(jbar), rodTop(tbar));
  for (const points of [tbar, jbar]) {
    // Its grip is centred on the rope and, stowed, it hangs no lower below the rope than the planner's stowed drop.
    assert.ok(Math.abs(Math.max(...heightsOf(points)) - hang - 0.08) < 0.01);
    assert.ok(hang - Math.min(...heightsOf(points)) <= stowedDrop);
  }
  assert.throws(() => LIFT_LOOK.surface_lift.carrier(3, hang), /unknown hanger/u);
  // The guest's own hanger reaches down to it with the bar of every size the simulator draws.
  assert.deepEqual(
    TOW_BARS.map(({ persons }) => persons),
    [1, 2],
  );
});

await test("a surface lift's round towers are thinner than a chairlift's or a gondola's, and every one of them wears its red pad", () => {
  assert.ok(LIFT_LOOK.surface_lift.columnShare < LIFT_LOOK.chairlift.columnShare);
  assert.equal(LIFT_LOOK.chairlift.columnShare, LIFT_LOOK.gondola.columnShare);
  assert.deepEqual(
    LIFT_TYPES.map((type) => LIFT_LOOK[type].pads),
    ["every", "piste", "piste", "piste", "piste"],
  );
  // The thinner column leaves a T-bar more room on the surface lift's gauge than a chairlift's column would.
  const tbar = LIFT_LOOK.surface_lift.carrier(2, 3).body;
  assert.ok(towerClearance("surface_lift", tbar, 2) > towerClearance("chairlift", tbar, 2));
});

await test("every carrier passes its tower's column on its drawn gauge, one for every chairlift and gondola sized for the widest chair, and a chair or hanger of no carrier size is a crash", () => {
  // The regression: an 8-seat chair overlapped the column of a 5 m chairlift gauge; the planner's gauges, m, and chair sizes.
  assert.ok(towerClearance("chairlift", chairOf(8, "raised", 3), 5) < 0);
  const chairSizes = [2, 4, 6, 8];
  const lifts = [
    { type: /** @type {const} */ ("surface_lift"), gauge: 2, sizes: [1, 2], persons: [1, 2] },
    { type: /** @type {const} */ ("chairlift"), gauge: 5, sizes: chairSizes, persons: chairSizes },
    { type: /** @type {const} */ ("gondola"), gauge: 5, sizes: [], persons: [10] },
    { type: /** @type {const} */ ("aerial_tram"), gauge: 10, sizes: [], persons: [100] },
  ];
  for (const { persons: sizes, ...lift } of lifts) {
    for (const persons of sizes) {
      const drawn = toweredLift(lift, persons).gauge;
      assert.ok(drawn >= lift.gauge);
      for (const mesh of carrierMeshes(lift.type, persons)) {
        assert.ok(towerClearance(lift.type, mesh, drawn) > 0, `${lift.type} of ${String(persons)} persons`);
      }
    }
  }
  // Every chairlift and gondola is drawn with one gauge, whatever its chairs seat.
  const gauges = [
    ...chairSizes.map((seats) => toweredLift(itemAt(lifts, 1), seats).gauge),
    toweredLift(itemAt(lifts, 2), 10).gauge,
  ];
  assert.equal(new Set(gauges).size, 1);
  assert.throws(() => toweredLift({ type: "chairlift", gauge: 5, sizes: chairSizes }, 5));
  assert.throws(() => toweredLift({ type: "surface_lift", gauge: 2, sizes: [1, 2] }, 3));
});

await test("a hood is as wide along its whole length as the planner's plan, never wider, and two 8-seat chairs pass each other and its centre supports", () => {
  // Regression: the hood narrowed towards its line-side end, and an 8-seat chair passed through its concrete pillar.
  const chairlift = { type: /** @type {const} */ ("chairlift"), gauge: 5, sizes: [2, 4, 6, 8] };
  const gauge = toweredLift(chairlift, 8).gauge;
  assert.ok(gauge / 2 - carrierHalf("chairlift", 8) > HOOD.pillar.across);
  // The planner's plan holds the ropes and the 8-seat chairs outside them, clear; a narrower one is a broken contract.
  const needed = gauge / 2 + carrierHalf("chairlift", 8) + 0.05;
  assert.ok(HOODED_PLAN.half >= needed);
  assert.throws(() => planLift(chairlift, { persons: 8, half: needed - 0.1 }), /narrower than/u);
  assert.throws(() => planLift({ type: "gondola", gauge: 5, sizes: [] }, { persons: 10, half: needed - 0.1 }));
  assert.equal(planLift(chairlift, { persons: 2, half: needed }).gauge, gauge);
  const plan = HOODED_PLAN;
  const ring = meshPoints(hoodOf(plan, 1)).filter(
    (point) => Math.abs(itemAt(point, 2) - HOOD.stripeFrom) < TOLERANCE_M,
  );
  assert.ok(Math.abs(Math.max(...ring.map((point) => Math.abs(itemAt(point, 0)))) - plan.half) < TOLERANCE_M);
  // Its straight sides keep that width from behind the line's end to past the middle of its plan.
  const sides = ring
    .filter((point) => Math.abs(Math.abs(itemAt(point, 0)) - plan.half) < TOLERANCE_M)
    .map((point) => itemAt(point, 1));
  assert.ok(Math.min(...sides) < 0 && Math.max(...sides) > plan.front / 2);
});

await test("a hood stands fixed to its rope on its concrete pillar from the snow and its round pillar on its plinth, the round one where the carriers start to change speed", () => {
  // A chairlift station facing north up snow that rises 30 % northwards.
  const snow = (/** @type {import("../../../docs/js/protocol.mjs").LonLatZ} */ at) =>
    1500 + (at[1] - 47) * MILLIDEGREE_M * 1000 * 0.3;
  /** @type {import("../../../docs/js/ski.mjs").Station} */
  const station = {
    key: "l-0",
    name: "Test",
    at: [10, 47, 1500],
    heading: 0,
    type: "chairlift",
    gauge: 5,
    plan: { back: 5, front: 16, half: 5, top: 8 },
    hood: { back: 5, front: 16, half: 5, top: 8 },
    box: 24,
    hang: 5,
    rope: 1505,
    ropeSlope: 0,
    pillar: 8.5,
    speed: 6,
  };
  const { floor, height, pillar, column } = housingFit(station, snow);
  // Owner rule: inside the station the concrete pillar stands on the snow and the round one on a plinth whose top stands a fixed height above it, on every type.
  assert.ok(Math.abs(pillar.at[2] - snow(pillar.at)) < TOLERANCE_M);
  assert.ok(Math.abs(column.at[2] - snow(column.at) - HOOD.plinth) < TOLERANCE_M);
  assert.ok(Math.abs(pillar.at[2] + pillar.length - floor) < TOLERANCE_M);
  assert.ok(Math.abs(column.at[2] + column.length - floor) < TOLERANCE_M);
  assert.ok(Math.abs((column.at[1] - 47) * MILLIDEGREE_M * 1000 - station.pillar) < TOLERANCE_M);
  assert.equal(floor, station.rope - HOOD.belowRope);
  assert.equal(height, HOOD.tall);
});

/**
 * How far a point lies along a station's line from its line's end, and how far above its hood's underside.
 * @param {import("../../../docs/js/ski.mjs").Station} station - the station
 * @param {number} floor - its hood's underside, m
 * @param {import("../../../docs/js/protocol.mjs").LonLatZ} at - the point
 * @returns {{along: number, up: number}} metres
 */
const inStation = (station, floor, at) => {
  const [east, north] = metresBetween(station.at, at);
  const heading = station.heading * RAD_PER_DEG;
  return { along: east * Math.sin(heading) + north * Math.cos(heading), up: at[2] - floor };
};

await test("a hood's ropes reach straight and level into it to the line's end, inside its body, even where the planner's cable climbs through it", () => {
  // Regression (Sölden, Seiterkar): the ropes stopped short of the hood's nose, up to a rope step beyond its front.
  // The straight chairlift's cable climbs a quarter metre per metre from its stations, as a short line's straight cable does.
  const lift = straightLift(2000, HEADWAY_S);
  const stations = stationsOf(lift);
  for (const [station, end] of /** @type {const} */ ([
    [itemAt(stations, 0), 0],
    [itemAt(stations, 1), -1],
  ])) {
    const { floor, height } = housingFit(station, () => station.at[2]);
    for (const rope of ropesOf(lift)) {
      // Each rope ends at its station's line end, where its bull wheel turns it, and runs level at the rope's height through the hood.
      assert.ok(Math.abs(inStation(station, floor, itemAt(rope, end)).along) < TOLERANCE_M);
      const housed = rope
        .map((at) => inStation(station, floor, at))
        .filter(({ along }) => along <= station.plan.front + TOLERANCE_M);
      assert.ok(housed.length >= 2 && housed.some(({ along }) => along > station.plan.front - TOLERANCE_M));
      assert.ok(housed.every(({ up }) => up > 0 && up < height && Math.abs(up - HOOD.belowRope) < TOLERANCE_M));
    }
  }
  // Beyond the hoods' fronts every rope runs on the planner's cable.
  assert.ok(itemAt(ropesOf(lift), 0).length > lift.cable.length - 20);
});

await test("a hall's track ropes run on straight from the line into it, bend first over their saddles and stay under its roof", () => {
  const plan = { back: 9, front: 8, half: 9, top: 24.4 };
  const roof = hallRoofAt(plan);
  // The rope rises out of a bottom station and falls out of a top station; the line's end lies the station height over the snow.
  for (const slope of [0.45, 0.1, 0, -0.1, -0.45]) {
    const { line, arc } = hallTrackOf(plan, slope);
    const [start, touch, next] = [itemAt(line, 0), itemAt(line, 1), itemAt(line, 2)];
    assert.deepEqual(start, [0, 0]);
    assert.ok(Math.abs((touch[1] - start[1]) / (touch[0] - start[0]) - slope) < 1e-9);
    // The rope rests on the shoe where the shoe's arc runs on at the rope's slope, so it bends there less than between two of the arc's points.
    const angleOf = (/** @type {[number, number]} */ from, /** @type {[number, number]} */ to) =>
      Math.atan((to[1] - from[1]) / (to[0] - from[0]));
    const arcStep = Math.abs(angleOf(itemAt(arc, 1), itemAt(arc, 2)) - angleOf(itemAt(arc, 0), itemAt(arc, 1)));
    assert.ok(Math.abs(angleOf(touch, next) - Math.atan(slope)) < arcStep);
    assert.ok(line.every(([y, z]) => y <= 0 && y >= HALL_M.wall - plan.back && z + 10 > 0 && z + 10 < roof(y)));
  }
});

await test("the speed slider's stops are the simulation speeds only, slowest first: the pause, then real time and faster", () => {
  assert.equal(itemAt(SPEEDS, 0), 0);
  assert.equal(itemAt(SPEEDS, 1), 1);
  assert.ok(SPEEDS.slice(1).every((speed, k) => speed > itemAt(SPEEDS, k)));
});

await test("every steering control has its letter and its arrow key, the flight the space bar, and no key has two controls", () => {
  const codes = Object.keys(KEY_CONTROL);
  assert.equal(new Set(codes).size, codes.length);
  /** @type {Record<string, string[]>} */
  const expected = {
    left: ["KeyA", "ArrowLeft"],
    right: ["KeyD", "ArrowRight"],
    forward: ["KeyW", "ArrowUp"],
    brake: ["KeyS", "ArrowDown"],
    fly: ["Space"],
  };
  for (const [control, keys] of Object.entries(expected)) {
    assert.deepEqual(
      codes.filter((code) => KEY_CONTROL[code] === control),
      keys,
    );
  }
  assert.equal(codes.length, Object.values(expected).flat().length);
});

await test("minus and plus step the simulation speed one stop down and up, held at the pause and the fastest, on no key that steers or boards", () => {
  assert.equal(steppedSpeed(1, 1), itemAt(SPEEDS, 2));
  assert.equal(steppedSpeed(1, -1), 0);
  assert.equal(steppedSpeed(0, -1), 0);
  assert.equal(steppedSpeed(itemAt(SPEEDS, -1), 1), itemAt(SPEEDS, -1));
  assert.deepEqual(SPEED_KEY_STEP, { "-": -1, "+": 1, "=": 1 });
  // The characters the steering letters, the space bar, the arrows and the boarding digits type are none of them.
  const digits = Array.from({ length: MOST_BOARDINGS }, (_unused, k) => String(k + 1));
  const typed = [
    "a",
    "d",
    "w",
    "s",
    "A",
    "D",
    "W",
    "S",
    " ",
    "ArrowLeft",
    "ArrowRight",
    "ArrowUp",
    "ArrowDown",
    ...digits,
  ];
  assert.ok(typed.every((key) => !Object.hasOwn(SPEED_KEY_STEP, key)));
});

/**
 * The corners of a textured mesh that show, in metres around its origin, with their texture row.
 * @param {import("../../../docs/js/meshes.mjs").TexturedMesh} mesh - the mesh
 * @returns {{east: number, north: number, up: number, row: number}[]} the corners whose row is not the clear last one
 */
const shownCorners = (mesh) => {
  const [positions, uv] = [[...mesh.positions.value], [...mesh.texCoords.value]];
  return Array.from({ length: positions.length / 3 }, (_unused, k) => ({
    east: itemAt(positions, 3 * k),
    north: itemAt(positions, 3 * k + 1),
    up: itemAt(positions, 3 * k + 2),
    row: itemAt(uv, 2 * k + 1),
  })).filter(({ row }) => row < 1);
};

await test("a run's snow lip rises just outside both its edges near the guest and gives way inside a wider run over it", () => {
  // A straight level run northwards 30 m wide, the guest on its line 50 m from its top.
  const line = drawnLine({
    coords: NORTHWARDS,
    along: cumulative(NORTHWARDS),
    width: [30, 30, 30],
  });
  /** @type {import("../../../docs/js/protocol.mjs").LonLatZ} */
  const at = [10, 47 + 50 / (MILLIDEGREE_M * 1000), 0];
  const corners = shownCorners(lipMesh([line], { at, snow: () => 0 }));
  assert.ok(corners.length > 0);
  const outer = 15 + LIP.crestM + LIP.featherM;
  assert.ok(corners.every(({ east }) => Math.abs(east) > 15 - 1e-3 && Math.abs(east) < outer + 1e-3));
  assert.ok(corners.every(({ east, north }) => Math.hypot(east, north) < CORDUROY.toM));
  assert.ok(Math.abs(Math.max(...corners.map(({ up }) => up)) - CORDUROY.upM - LIP.riseM) < 0.02);
  // A run 60 m wide on the same line covers the narrow run's lips, which leaves only its own beyond 30 m.
  const wide = drawnLine({
    coords: NORTHWARDS,
    along: cumulative(NORTHWARDS),
    width: [60, 60, 60],
  });
  assert.ok(shownCorners(lipMesh([wide, line], { at, snow: () => 0 })).every(({ east }) => Math.abs(east) > 30 - 1e-3));
});

/**
 * A name's width at the signpost font in a test, px: the same font for every board, so a longer name needs a longer board.
 * @param {string} text - the name
 * @returns {number} px
 */
const measure = (text) => 100 * text.length;

await test("every board of a signpost is as long as its longest name needs at the one font, and never shorter than a board", () => {
  /** @type {import("../../../docs/js/skier.mjs").Board[]} */
  const boards = [
    { side: 1, row: 0, colour: "#f2c500", text: "A", ink: "#111111" },
    {
      side: -1,
      row: 0,
      colour: "#f2c500",
      text: "PARDATSCHGRATBAHN",
      ink: "#111111",
    },
  ];
  const length = boardLength(boards, measure);
  assert.ok(length > SIGNPOST_M.length);
  assert.equal(boardLength([itemAt(boards, 1)], measure), length);
  assert.equal(boardLength([itemAt(boards, 0)], measure), SIGNPOST_M.length);
});

await test("the skier's stance bends the knees by at least 30 degrees when running straight", () => {
  assert.ok(KNEE_BEND_DEG >= 30);
});

/**
 * A lift that has only a name and a type, all a board's text reads of it.
 * @param {string} name - its name
 * @param {import("../../../docs/js/planner.mjs").LiftType} type - its type
 * @returns {import("../../../docs/js/protocol.mjs").Lift} the lift
 */
const namedLift = (name, type) =>
  /** @type {import("../../../docs/js/protocol.mjs").Lift} */ (/** @type {unknown} */ ({ name, type }));

/**
 * A slope that has only a name and a class, all a board reads of it.
 * @param {string} name - its name
 * @param {string} runClass - its difficulty
 * @returns {import("../../../docs/js/protocol.mjs").Slope} the slope
 */
const namedRun = (name, runClass) =>
  /** @type {import("../../../docs/js/protocol.mjs").Slope} */ (/** @type {unknown} */ ({ name, class: runClass }));

/**
 * A sign of the Velill and Talabfahrt fork some metres north of the test point.
 * @param {number} north - how far north, m, negative south
 * @returns {import("../../../docs/js/protocol.mjs").SkiSign} the sign
 */
const velillSignAt = (north) => ({
  at: [10, 47 + north * NORTH_DEG, 2000],
  heading: 0,
  left: { lifts: ["a", "b", "c", "d"], runs: ["x"] },
  right: { lifts: [], runs: ["s"] },
});

/**
 * The Velillabfahrt's run stretch into a node.
 * @param {string} to - the node it leads into
 * @returns {import("../../../docs/js/protocol.mjs").SkiWay} the stretch
 */
const velillInto = (to) => ({ kind: "slope", id: "x", to, coords: [], width: [] });

await test("while skiing the panel shows the sign of the junction its run stretch leads into, at most three boards under each run, and none once passed, off the pistes or out of reach", () => {
  const objects = {
    slopes: new Map([
      ["s", namedRun("Talabfahrt", "red")],
      ["x", namedRun("Velillabfahrt", "blue")],
    ]),
    lifts: new Map(["a", "b", "c", "d"].map((id) => [id, namedLift(id.toUpperCase(), "chairlift")])),
  };
  // The junction 120 m north and one 320 m north carry signs; the guest stands at the test point.
  const junctions = [
    { key: "near", sign: velillSignAt(120) },
    { key: "far", sign: velillSignAt(320) },
  ];
  const at = /** @type {import("../../../docs/js/protocol.mjs").LonLatZ} */ ([10, 47, 2000]);
  const [ahead] = signAhead(objects, { junctions, way: velillInto("near"), at });
  assert.ok(ahead !== undefined && Math.abs(ahead.metres - 120) < 0.01);
  assert.deepEqual(
    ahead.sides.map((side) => side.map(({ text, colour }) => [text, colour])),
    [
      [
        ["VELILLABFAHRT", COLOUR_HEX.blue],
        ["💺 A", "#f2c500"],
        ["💺 B", "#f2c500"],
        ["💺 C", "#f2c500"],
      ],
      [["TALABFAHRT", COLOUR_HEX.red]],
    ],
  );
  // Past the junction its stretch leads into another node, off the pistes it skis none, and a sign beyond the signs' near distance shows none.
  assert.deepEqual(signAhead(objects, { junctions, way: velillInto("below"), at }), []);
  assert.deepEqual(signAhead(objects, { junctions, way: null, at }), []);
  assert.deepEqual(signAhead(objects, { junctions, way: velillInto("far"), at }), []);
});

await test("each side of a sign is topped by the board of the run it branches onto in its colour, then lists its lifts with their icons, or its other runs, both sides from the same top row down", () => {
  const objects = {
    slopes: new Map([
      ["s", namedRun("Talabfahrt", "red")],
      ["x", namedRun("Velillabfahrt", "blue")],
      ["y", namedRun("Fimbatal", "black")],
      ["z", namedRun("Idalpabfahrt", "red")],
    ]),
    lifts: new Map([
      ["a", namedLift("Idalp", "gondola")],
      ["b", namedLift("Velill", "chairlift")],
      ["c", namedLift("Palinkopf", "aerial_tram")],
    ]),
  };
  // The planner lists each side's runs left to right: the left side branches onto its last, the right side onto its first, the runs next to the post.
  const boards = signBoards(objects, {
    at: [10, 47, 2000],
    heading: 0,
    left: { lifts: ["b", "a"], runs: ["z", "x"] },
    right: { lifts: [], runs: ["s", "y"] },
  });
  assert.deepEqual(
    boards.map(({ side, row, text, colour, ink }) => [side, row, text, colour, ink]),
    [
      [-1, 0, "VELILLABFAHRT", COLOUR_HEX.blue, "#ffffff"],
      [-1, 1, "💺 VELILL", "#f2c500", COLOUR_HEX.black],
      [-1, 2, "🚡 IDALP", "#f2c500", COLOUR_HEX.black],
      [1, 0, "TALABFAHRT", COLOUR_HEX.red, "#ffffff"],
      [1, 1, "FIMBATAL", COLOUR_HEX.black, "#ffffff"],
    ],
  );
  const mesh = signpostMesh(boards, SIGNPOST_M.length);
  // Each board's back shows its own colour alone: every corner facing back that reads the boards' rows, not the post's,
  // reads the middle of a board's row at its left end, where no name enters.
  const rows = boards.length + SIGN_ROWS.edge;
  const normals = [...mesh.normals.value];
  const uvs = [...mesh.texCoords.value];
  const backs = Array.from({ length: normals.length / 3 }, (_unused, k) => k).filter(
    (k) => itemAt(normals, 3 * k + 1) === 1 && itemAt(uvs, 2 * k + 1) * rows < boards.length,
  );
  assert.equal(backs.length, 3 * 3 * boards.length, "three triangles of the back of each board");
  for (const k of backs) {
    const row = itemAt(uvs, 2 * k + 1) * rows - 0.5;
    assert.equal(itemAt(uvs, 2 * k), 0);
    assert.ok(Math.abs(row - Math.round(row)) < 1e-6);
  }
  const z = [...mesh.positions.value].filter((_value, k) => k % 3 === 2);
  assert.ok(Math.max(...z) <= SIGNPOST_M.raise + SIGNPOST_M.post + SIGNPOST_M.cap);
  // The post reaches into the snow, so it never floats on a slope.
  assert.ok(Math.min(...z) < 0);
  // The lowest of six boards a side, its run's and five lifts', stands clear of the snow by the signpost's raise.
  assert.ok(SIGNPOST_M.raise + SIGNPOST_M.top - 5 * SIGNPOST_M.row - SIGNPOST_M.halfZ >= SIGNPOST_M.raise);
});

/**
 * A ride on a lift of a type whose carrier leaves the guest's station at 10 s.
 * @param {import("../../../docs/js/planner.mjs").LiftType} type - the lift's type
 * @returns {{lift: {type: import("../../../docs/js/planner.mjs").LiftType}, departs: number}} the ride
 */
const rideOf = (type) => ({ lift: { type }, departs: 10 });

await test("a guest takes its skis off and holds them upright for a gondola, a 3S lift or a tram, from boarding to stepping off, and keeps them on for a chairlift or a surface lift", () => {
  // The guest is seen waiting at 5 s and riding at 15 s.
  assert.equal(guestPose(null, 0), "skis");
  assert.deepEqual(
    Object.fromEntries(LIFT_TYPES.map((type) => [type, [guestPose(rideOf(type), 5), guestPose(rideOf(type), 15)]])),
    {
      surface_lift: ["skis", "skis"],
      chairlift: ["skis", "seated"],
      gondola: ["carrying", "carrying"],
      three_s: ["carrying", "carrying"],
      aerial_tram: ["carrying", "carrying"],
    },
  );
  // The guest holding its skis stands on its boots, and its pair of skis stands upright beside it on their tails, tips up.
  const points = meshPoints(SKIER_CARRY_MESH);
  assert.ok(Math.abs(Math.min(...points.map((point) => itemAt(point, 2)))) < TOLERANCE_M);
  const skis = points.filter((point) => itemAt(point, 0) > 0.4 && itemAt(point, 0) < 0.6 && itemAt(point, 2) < 0.5);
  assert.ok(skis.length > 0);
  assert.ok(Math.max(...points.map((point) => itemAt(point, 2))) >= 1.65);
});

await test("a tram's hall has no floor plate: its cabin docks with its floor just above the hall's snow and the guest waits on the snow just behind it", () => {
  // The planner's tram hall, the hang of its cabin below the rope and its track gauge, m.
  const plan = { back: 9, front: 8, half: 9, top: 24.4 };
  const [hang, gauge] = [10, 10];
  const { hall, footing } = hallOf(plan);
  // The hall stands on the snow, its columns' round feet set into their plinths, and its concrete holds only its back wall and its columns' feet, none under a berth.
  assert.ok(Math.min(...meshPoints(hall).map((point) => itemAt(point, 2))) >= -HALL_M.column);
  const berths = meshPoints(footing).filter(
    (point) => Math.abs(Math.abs(itemAt(point, 0)) - gauge / 2) < 2 && Math.abs(itemAt(point, 1)) < plan.front,
  );
  assert.deepEqual(berths, []);
  // A tram's cabin hangs the planner's hang below the rope, its bottom at its carrier's point, which the planner's station height holds just above the snow.
  const tram = /** @type {import("../../../docs/js/ski.mjs").SkiLift} */ (
    /** @type {unknown} */ ({ type: "aerial_tram", hang })
  );
  assert.equal(hangOf(tram), hang);
  const cabin = meshPoints(LIFT_LOOK.aerial_tram.carrier(150, hang).body);
  assert.ok(Math.abs(Math.min(...cabin.map((point) => itemAt(point, 2)))) < TOLERANCE_M);
  assert.ok(Math.abs(Math.max(...cabin.map((point) => itemAt(point, 2))) - hang) < 0.5);
  // The guest waits just behind the cabin's back, inside the hall's back wall.
  const back = -Math.min(...cabin.map((point) => itemAt(point, 1)));
  assert.ok(TRAM_WAIT_BEHIND_M > back && TRAM_WAIT_BEHIND_M < back + 1);
  assert.ok(TRAM_WAIT_BEHIND_M < plan.back - HALL_M.wall);
});

await test("every station mesh, a hall's glass too, is a non-empty set of whole triangles with a finite normal and colour at every corner", () => {
  // The planner's tram hall and its gauge, and the shared hood of chairlifts and gondolas, m.
  const hall = { back: 9, front: 8, half: 9, top: 24.4 };
  const meshes = {
    ...hallOf(hall),
    saddles: hallSaddlesOf(hall, 10, 0.3),
    hood: hoodOf(HOODED_PLAN, 1),
    wheel: BULL_WHEEL_MESH,
  };
  for (const [name, mesh] of Object.entries(meshes)) {
    const [positions, normals, colors] = [mesh.positions.value, mesh.normals.value, mesh.colors.value];
    assert.ok(positions.length > 0 && positions.length % 9 === 0, name);
    assert.equal(normals.length, positions.length, name);
    assert.equal(colors.length, positions.length, name);
    assert.ok(
      [...positions, ...normals, ...colors].every((value) => Number.isFinite(value)),
      name,
    );
  }
});

await test("a station's name is written on both sides of a hood, on both sides and the back of a hall, and nowhere on a bull wheel", () => {
  const plan = { back: 6, front: 14, half: 2.5, top: 8 };
  assert.equal(nameFacesOf("housing", plan).length, 2);
  assert.equal(nameFacesOf("hall", plan).length, 3);
  assert.equal(nameFacesOf("wheel", plan).length, 0);
  const faces = [nameFacesOf("housing", plan), nameFacesOf("hall", plan)].flat();
  for (const face of faces) {
    assert.ok(face.width > 0 && face.width <= (plan.back + plan.front) / 2 + 1e-9);
    assert.ok(face.height > 0);
    // A reader facing the face reads to its right: up crossed with the outward normal.
    const nx = itemAt(face.normal, 0);
    const ny = itemAt(face.normal, 1);
    assert.deepEqual(face.reads, [-ny + 0, nx + 0, 0]);
  }
});

await test("a surface lift's bull wheel lies level: its rim stays within its own thickness of the hub's height", () => {
  const value = [...BULL_WHEEL_MESH.positions.value];
  const points = Array.from({ length: value.length / 3 }, (_unused, k) => [
    itemAt(value, 3 * k),
    itemAt(value, 3 * k + 1),
    itemAt(value, 3 * k + 2),
  ]);
  const radius = Math.max(...points.map(([x = 0, y = 0]) => Math.hypot(x, y)));
  const rim = points.filter(([x = 0, y = 0]) => Math.hypot(x, y) > radius - TOLERANCE_M);
  const heights = rim.map((point) => itemAt(point, 2));
  assert.ok(rim.length > 0);
  assert.ok(Math.max(...heights) - Math.min(...heights) < radius / 4);
  assert.ok(Math.abs(Math.max(...heights) + Math.min(...heights)) < TOLERANCE_M);
});

await test("each lift to board shows its distance to its own station, which may stand moved along its line from the shared node", () => {
  // Regression (Ischgl, Pardatschgrat top): both lifts of a shared node showed the guest's distance to the node, though the Pardatschgratbahn's own station stands 35 m along its line.
  const own = wayAt("lift_down", "moved", 35);
  const node = {
    at: itemAt(wayAt("lift_down", "here", 0).coords, 0),
    ways: [wayAt("lift_down", "here", 0), own],
    against: [],
  };
  const offered = boardingsNear({ n: node }, { at: [10, 47 - 18 * NORTH_DEG, 2000], reach: 40 });
  assert.deepEqual(
    offered.map(({ way }) => way.id),
    ["here", "moved"],
  );
  assert.ok(Math.abs(itemAt(offered, 0).distance - 18) < 0.01);
  assert.ok(Math.abs(itemAt(offered, 1).distance - 53) < 0.01, "the moved station's own distance");
  assert.deepEqual(itemAt(offered, 1).at, itemAt(own.coords, 0));
});

/**
 * A station's room on the test point's meridian: a box across and along its line due north, from the ground to its roof.
 * @param {number} north - metres north of the test point
 * @param {[number, number]} z - its lowest and highest height, m
 * @returns {import("../../../docs/js/ski.mjs").Room} the room
 */
const roomAt = (north, z) => ({
  at: [10, 47 + north * NORTH_DEG, 2000],
  reach: 10,
  top: z[1] - 2000,
  heading: 0,
  box: { x: [-5, 5], y: [-5, 5], z },
});

await test("a chase camera a station would hide its subject from comes nearer along its sight line, never over the station", () => {
  // Regression: a camera inside a station's room climbed over its roof and looked straight down at the snow.
  /** @type {import("../../../docs/js/protocol.mjs").LonLatZ} */
  const subject = [10, 47, 2001];
  /** @type {import("../../../docs/js/protocol.mjs").LonLatZ} */
  const camera = [10, 47 + 30 * NORTH_DEG, 2004];
  const sight = { subject, camera, nearest: 3 };
  assert.deepEqual(clearSight([], sight), camera);
  assert.deepEqual(clearSight([roomAt(60, [2000, 2010])], sight), camera, "a station behind the camera");
  const near = clearSight([roomAt(20, [2000, 2010])], sight);
  const [, north] = metresBetween(subject, near);
  // The box's near wall stands 15 m north; the camera stands half a metre short of it, on the sight line.
  assert.ok(Math.abs(north - 14.5) < 0.01, `the camera stands ${String(north)} m out`);
  assert.ok(Math.abs(itemAt(near, 2) - (2001 + (3 * north) / 30)) < 0.01, "on the sight line, no higher");
  assert.deepEqual(clearSight([roomAt(20, [1990, 1995])], sight), camera, "a station below the sight line");
  assert.deepEqual(clearSight([roomAt(0, [2000, 2010])], sight), camera, "the subject's own station");
  const pressed = clearSight([roomAt(5.5, [2000, 2010])], sight);
  const reach = Math.hypot(...metresBetween(subject, pressed), itemAt(pressed, 2) - 2001);
  assert.ok(Math.abs(reach - 3) < 0.01, "never nearer than the camera's nearest distance");
});

await test("a station's name stands in one band as tall on a hall as on a hood", () => {
  // Regression: a hall's band was 3.5 m tall, so its name stood four times as large as a hood's.
  const plan = { back: 9, front: 8, half: 9, top: 24 };
  const heights = [...nameFacesOf("housing", plan), ...nameFacesOf("hall", plan)].map((face) => face.height);
  assert.ok(heights.every((height) => Math.abs(height - (HOOD.windowFrom - HOOD.stripeTo)) < TOLERANCE_M));
});

await test("a support head holds its rope from below, a compression head from above and a combined head both ways, no wider than its gauge and a sheave, the column ending inside its crossarm", () => {
  for (const gauge of [5, 6.5]) {
    const points = (/** @type {import("../../../docs/js/protocol.mjs").TowerHold} */ hold) =>
      meshPoints(towerHeadOf(hold, gauge).mesh);
    const heights = (/** @type {import("../../../docs/js/protocol.mjs").TowerHold} */ hold) =>
      points(hold).map((point) => itemAt(point, 2));
    assert.ok(Math.abs(Math.max(...heights("support"))) <= TOLERANCE_M);
    assert.ok(Math.abs(Math.min(...heights("compression"))) <= TOLERANCE_M);
    assert.ok(Math.min(...heights("combined")) < 0 && Math.max(...heights("combined")) > 0);
    // Each rope rests on its sheaves' tops, or under their bottoms, at its own place across.
    const atRope = points("support").filter((point) => Math.abs(itemAt(point, 2)) < 0.01);
    assert.ok(atRope.length > 0 && atRope.every((point) => Math.abs(Math.abs(itemAt(point, 0)) - gauge / 2) < 0.1));
    assert.ok(Math.max(...points("combined").map((point) => Math.abs(itemAt(point, 0)))) <= gauge / 2 + 0.15);
    assert.ok(towerHeadOf("support", gauge).drop > 0, "a support column ends below the rope");
    const [compression, combined] = [towerHeadOf("compression", gauge), towerHeadOf("combined", gauge)];
    assert.ok(compression.drop < 0 && combined.drop < 0, "a compression column rises past it");
    // The column ends inside the crossarm, never flush with one of its faces.
    const crossarm = heights("support").filter((z) => z < -0.7 && z > -1.2);
    assert.ok(
      -towerHeadOf("support", gauge).drop > Math.min(...crossarm) &&
        -towerHeadOf("support", gauge).drop < Math.max(...crossarm),
    );
  }
});

await test("a tower's head turns along the rope's slope over it, the planner's cable climbing either side", () => {
  // The straight chairlift's cable climbs a quarter metre per metre; one tower stands half way up it.
  const lift = {
    ...straightLift(200, HEADWAY_S),
    pylons: [/** @type {[number, number, number, number]} */ ([10, 47 + 100 / (MILLIDEGREE_M * 1000), 1510, 1525])],
    pylon_along: [100],
    pylon_holds: [/** @type {const} */ ("support")],
  };
  assert.ok(Math.abs(itemAt(pylonsOf(lift), 0).pitch - Math.atan(1 / 4) / RAD_PER_DEG) < 1e-6);
  // A rope running level over a tower leaves its head level.
  const level = {
    ...lift,
    cable: lift.cable.map(
      ([lon, lat]) => /** @type {import("../../../docs/js/protocol.mjs").LonLatZ} */ ([lon, lat, 1525]),
    ),
  };
  assert.ok(Math.abs(itemAt(pylonsOf(level), 0).pitch) < 1e-6);
});

await test("a surface lift's bull wheel turns with its rope, its rim moving at the line speed counter-clockwise seen from above, and stands still while the clock does", () => {
  // A wheel facing 30° whose rope runs at a surface lift's line speed round its rim, m/s and m.
  const station = { heading: 30, speed: 3 };
  const rim = 2.5;
  const at = (/** @type {number} */ clock) => wheelHeadingAt(station, { rim, clock });
  assert.equal(at(0), station.heading);
  // In one second its rim travels the rope's line speed, its heading falling, so it turns counter-clockwise.
  const turned = at(10) - at(11);
  assert.ok(turned > 0);
  assert.ok(Math.abs(turned * RAD_PER_DEG * rim - station.speed) < 1e-9);
  // A paused clock leaves it as it stands.
  assert.equal(at(10), at(10));
});

await test("a carrier's grip and a tram's carriage follow the rope's slope: its pitch is the rope's climb along its heading, uphill and downhill, at the line's ends too", () => {
  // The straight chairlift's cable climbs a quarter metre per metre.
  const lift = straightLift(200, HEADWAY_S);
  const climb = Math.atan(1 / 4) / RAD_PER_DEG;
  assert.ok(Math.abs(carrierAt(lift, { s: 100, strand: 1 }).pitch - climb) < 1e-6);
  assert.ok(Math.abs(carrierAt(lift, { s: 100, strand: -1 }).pitch + climb) < 1e-6);
  assert.ok(Math.abs(carrierAt(lift, { s: 0, strand: 1 }).pitch - climb) < 1e-6);
  assert.ok(Math.abs(carrierAt(lift, { s: 200, strand: -1 }).pitch + climb) < 1e-6);
  // A tram's and a 3S lift's carriage is drawn apart, so its cabin hangs plumb while the carriage turns with the rope; owner rule: the 3S carriage runs on half the tram's wheels, as long as they need.
  /** @type {Set<string>} */
  const ridden = new Set(["three_s", "aerial_tram"]);
  const reach = (/** @type {import("../../../docs/js/planner.mjs").LiftType} */ type) =>
    Math.max(...meshPoints(present(LIFT_LOOK[type].carriage, `the ${type} carriage`)).map((point) => itemAt(point, 1)));
  assert.ok(Math.abs(reach("three_s") - reach("aerial_tram") / 2) < TOLERANCE_M);
  assert.ok(LIFT_TYPES.filter((type) => !ridden.has(type)).every((type) => LIFT_LOOK[type].carriage === null));
});

await test("a 3S lift's exit tower is a gondola's round column on its plinth under the girder every 3S tower carries", () => {
  // Owner rule: the tower at a 3S lift's station keeps the round column but carries the 3S lift's own girder and saddles.
  /** @type {import("../../../docs/js/ski.mjs").Pylon} */
  const exit = {
    foot: [10, 47, 1490],
    head: [10, 47, 1500],
    height: 10,
    heading: 0,
    pitch: 0,
    gauge: 7.25,
    type: "three_s",
    drawnAs: LIFT_LOOK.three_s.exitAs,
    hold: "support",
  };
  assert.equal(LIFT_LOOK[exit.drawnAs].tower, "column");
  assert.equal(LIFT_LOOK[exit.drawnAs].plinth, LIFT_LOOK.gondola.plinth);
  const head = pylonHeadOf(exit);
  assert.equal(head.mesh, latticeHeadOf(exit.gauge));
  assert.equal(head.drop, LATTICE_DROP_M);
  // A gondola's own tower keeps its T head, holding the rope as its bend says.
  const gondola = { ...exit, type: /** @type {const} */ ("gondola"), drawnAs: /** @type {const} */ ("gondola") };
  assert.equal(pylonHeadOf(gondola).mesh, towerHeadOf("support", exit.gauge).mesh);
});

/**
 * Snow rising 30 % northwards from 1500 m at the test point.
 * @param {import("../../../docs/js/protocol.mjs").LonLatZ} at - the point
 * @returns {number} its height, m
 */
const sloped = (at) => 1500 + (at[1] - 47) * MILLIDEGREE_M * 1000 * 0.3;

await test("a tower's steel starts on its concrete plinth, whose level top stands its type's plinth height above the snow at its middle, none for a surface lift, a lattice tower's footings above the highest snow under its legs", () => {
  // The owner's fixed design heights of the plinths, m.
  assert.deepEqual(Object.fromEntries(LIFT_TYPES.map((type) => [type, LIFT_LOOK[type].plinth])), {
    surface_lift: 0,
    chairlift: 2,
    gondola: 2,
    three_s: 5,
    aerial_tram: 5,
  });
  /** @type {import("../../../docs/js/ski.mjs").Pylon} */
  const column = {
    foot: [10, 47, 1490],
    head: [10, 47, 1520],
    height: 30,
    heading: 0,
    pitch: 0,
    gauge: 5,
    type: "chairlift",
    drawnAs: "chairlift",
    hold: "support",
  };
  assert.ok(Math.abs(plinthTopOf(column, sloped) - (1500 + 2)) < TOLERANCE_M);
  // A surface lift's column starts at the snow, and a 3S lift's exit tower stands on a gondola's plinth.
  assert.ok(
    Math.abs(plinthTopOf({ ...column, type: "surface_lift", drawnAs: "surface_lift" }, sloped) - 1500) < TOLERANCE_M,
  );
  const exit = { ...column, type: /** @type {const} */ ("three_s"), drawnAs: LIFT_LOOK.three_s.exitAs };
  assert.ok(Math.abs(plinthTopOf(exit, sloped) - (1500 + 2)) < TOLERANCE_M);
  const lattice = {
    ...column,
    type: /** @type {const} */ ("aerial_tram"),
    drawnAs: /** @type {const} */ ("aerial_tram"),
    height: 50,
  };
  assert.ok(Math.abs(plinthTopOf(lattice, () => 1500) - (1500 + 5)) < TOLERANCE_M);
  // On the slope the uphill legs' snow sets the footings' top, so no leg is buried.
  const { feet } = latticeBodyOf(lattice.height - LATTICE_DROP_M);
  assert.ok(Math.abs(plinthTopOf(lattice, sloped) - (1500 + 0.3 * feet + 5)) < 1e-3);
  // Owner rule: a pad round each of its four footings reaches from the snow under its leg up to a fixed depth below the footings' level top.
  const top = plinthTopOf(lattice, sloped);
  const pads = footingPadsOf(
    { ...lattice, foot: [lattice.foot[0], lattice.foot[1], top], planned: lattice.height },
    sloped,
  );
  assert.equal(pads.length, 4);
  for (const { at, tall } of pads) {
    assert.ok(Math.abs(at[2] - sloped(at)) < TOLERANCE_M);
    assert.ok(Math.abs(at[2] + tall - (top - PAD_M.belowTop)) < TOLERANCE_M);
  }
});

/**
 * The graded rows of a straight piece due north along x = 0 on a terrain rising north, level across, each row [east toe, east edge, west edge, west toe] with banks out to the terrain, its first and last row its end banks.
 * @param {{from: number, to: number, level: number, half: number}} piece - where it starts and ends north of the test point, its belt's height and half width, m
 * @param {(north: number) => number} terrain - the terrain's height at a distance north
 * @param {number} reach - how far its end bank at its north end runs on, m
 * @returns {[number, number, number][][]} the rows
 */
const northRows = ({ from, to, level, half }, terrain, reach) => {
  const lonM = MILLIDEGREE_M * 1000 * Math.cos(47 * RAD_PER_DEG);
  const at = (/** @type {number} */ east, /** @type {number} */ north, /** @type {number} */ z) =>
    /** @type {[number, number, number]} */ ([10 + east / lonM, 47 + north * NORTH_DEG, z]);
  const row = (/** @type {number} */ north) => {
    const side = (terrain(north) - level) / (2 / 3);
    return [
      at(half + side, north, terrain(north)),
      at(half, north, level),
      at(-half, north, level),
      at(-half - side, north, terrain(north)),
    ];
  };
  const top = level + (2 / 3) * reach;
  return [
    row(from),
    row(from),
    row(to),
    [at(half, to + reach, top), at(half, to + reach, top), at(-half, to + reach, top), at(-half, to + reach, top)],
  ];
};

await test("a station platform's cut bank only digs: it never fills the notch its rope leaves through below the terrain", () => {
  // Regression (Ischgl, Velilleckbahn bottom): the platform's front cut bank, graded against the terrain, filled the notch over the carved surface by up to 3 m, so the chairs leaving the station ran in the snow.
  const rise = 0.3;
  const terrainNorth = (/** @type {number} */ north) => 2000 + rise * north;
  const heightAt = (/** @type {number} */ _lon, /** @type {number} */ lat) => terrainNorth((lat - 47) / NORTH_DEG);
  const level = 1995;
  const reach = (terrainNorth(0) - level) / (2 / 3 - rise);
  const platform = {
    kind: "bottom_platform",
    id: "p",
    rows: northRows({ from: -10, to: 0, level, half: 5 }, terrainNorth, reach),
  };
  const notch = { kind: "notch", id: "n", rows: northRows({ from: 0, to: 40, level, half: 5 }, terrainNorth, 0) };
  const tile = {
    z: 15,
    x: Math.floor(((10 + 180) / 360) * 2 ** 15),
    y: Math.floor(((1 - Math.asinh(Math.tan(47 * RAD_PER_DEG)) / Math.PI) / 2) * 2 ** 15),
  };
  const heights = gradedHeights(
    tile,
    heightAt,
    gradingOf(/** @type {import("../../../docs/js/drape.mjs").GradedPiece[]} */ ([platform, notch]), heightAt),
  );
  const pixelAt = (/** @type {number} */ north) => {
    const scale = 256 * 2 ** 15;
    const column = Math.floor(((10 + 180) / 360) * scale) - tile.x * 256;
    const row =
      Math.floor(((1 - Math.asinh(Math.tan((47 + north * NORTH_DEG) * RAD_PER_DEG)) / Math.PI) / 2) * scale) -
      tile.y * 256;
    return row * 256 + column;
  };
  assert.ok(Math.abs(numberAt(heights, pixelAt(5)) - level) < 0.05, "the notch's floor 5 m out holds");
  assert.ok(Math.abs(numberAt(heights, pixelAt(10)) - level) < 0.05, "the notch's floor 10 m out holds");
  assert.ok(Math.abs(numberAt(heights, pixelAt(-5)) - level) < 0.05, "the platform holds");
});

await test("a coarse tile holds the lowest and the highest terrain under it, so its range bounds every finer tile", () => {
  // Regression: MapLibre bounded the tiles round a ski camera low in a valley by a coarse tile whose samples all lay above the valley's floor, and culled them, so the ground vanished two tiles from the guest.
  const tile = { z: 10, x: 540, y: 360 };
  const heights = new Float64Array(256 * 256).fill(1400);
  heights[5] = NaN;
  const bounded = boundedHeights(tile, heights, {
    low: { at: [10, 47], height: 1340 },
    high: { at: [10, 47], height: 2900 },
  });
  const finite = [...bounded].filter((height) => Number.isFinite(height));
  assert.equal(Math.min(...finite), 1340);
  assert.equal(Math.max(...finite), 2900);
  // Every other sample keeps its height, and a tile under no terrain keeps all.
  assert.equal(finite.filter((height) => height === 1400).length, finite.length - 2);
  const none = boundedHeights(tile, heights, {
    low: { at: [10, 47], height: Infinity },
    high: { at: [10, 47], height: -Infinity },
  });
  assert.deepEqual([...none], [...heights]);
});

await test("the mosaic's range under a box is the lowest and the highest cell its elevation is read from there", () => {
  const rect = /** @type {import("../../../docs/js/eurodem.mjs").MosaicRect} */ (
    /** @type {unknown} */ ({
      meta: { row0: 1000, col0: 2000, rows: 3, cols: 3 },
      values: Float32Array.from([1500, 1510, 1520, 1490, NaN, 1530, 1480, 1600, 1540]),
    })
  );
  const { low, high } = mosaicRange([rect], { west: -90, south: -60, east: 90, north: 80 });
  assert.equal(low.height, 1480);
  assert.equal(high.height, 1600);
  const outside = mosaicRange([rect], { west: 179, south: 80, east: 179.5, north: 80.5 });
  assert.equal(outside.low.height, Infinity);
  assert.equal(outside.high.height, -Infinity);
});

/**
 * Whether a normal is the expected one, a signed zero equal to zero.
 * @param {number[]} normal - the normal
 * @param {number[]} expected - the expected normal
 * @returns {boolean} true where every component agrees
 */
const isNormal = (normal, expected) => normal.every((value, k) => Math.abs(value - itemAt(expected, k)) < 1e-9);

await test("a silhouette lies on the plane of the snow its caster stands on, never on a step beside it, and only where the sun's rays meet that plane from above", () => {
  // Regression: a portal at its platform's back edge laid its silhouette on the near-upright plane across the step, a translucent pane hanging in the air.
  const level = snowNormal({ at: 3233, east: [3233, 3243], north: [3233, 3233] }, 1);
  assert.ok(isNormal(level, [0, 0, 1]), "a step beside the point leaves the snow's plane level");
  const ridge = snowNormal({ at: 3233, east: [3232, 3232], north: [3232.5, 3233.5] }, 1);
  assert.ok(isNormal(ridge, [0, -0.5, 1]), "a crest across one axis is level along it, an even slope keeps its fall");
  assert.ok(isSunlit(level), "level snow takes a silhouette");
  // The sun stands in the south-south-east: a slope falling north turns away from it.
  const gentleNorth = snowNormal({ at: 0, east: [0, 0], north: [0.3, -0.3] }, 1);
  const cliffNorth = snowNormal({ at: 0, east: [0, 0], north: [2, -2] }, 1);
  const grazed = snowNormal({ at: 0, east: [0, 0], north: [0.68, -0.68] }, 1);
  assert.ok(isSunlit(gentleNorth), "a gentle slope turned from the sun still takes a silhouette");
  assert.ok(!isSunlit(cliffNorth), "a face the sun's rays never reach takes none");
  assert.ok(
    !isSunlit(grazed),
    "a face the sun's rays graze takes none, which would stretch the silhouette without bound",
  );
});

await test("a guest set down in the air falls straight to the snow under it, as fast as gravity and the upright air's drag let it, and lands at rest", () => {
  const level = fallingNorth(0);
  const terminal = Math.sqrt((2 * GLIDE.gravity) / GLIDE.drag);
  // A second after it lets go, it falls nearly as fast as a free fall does, and it never falls faster than the air lets it.
  const second = fallOn({ at: [10, 47, 3000], heading: 30, velocity: 0 }, { dt: 1, glide: GLIDE, snow: level });
  assert.ok(second.velocity > 0.95 * GLIDE.gravity && second.velocity < GLIDE.gravity);
  assert.deepEqual(second.at.slice(0, 2), [10, 47]);
  assert.equal(second.heading, 30);
  const long = fallOn({ at: [10, 47, 5000], heading: 30, velocity: 0 }, { dt: 40, glide: GLIDE, snow: level });
  assert.ok(Math.abs(long.velocity - terminal) < 0.01 * terminal);
  assert.ok(long.at[2] > 2000);
  // Once it reaches the snow it stands on it at rest, where it let go.
  const landed = fallOn({ at: [10, 47, 2030], heading: 30, velocity: 0 }, { dt: 10, glide: GLIDE, snow: level });
  assert.deepEqual(landed, { at: [10, 47, 2000], heading: 30, velocity: 0 });
  // Where no snow is drawn under it, it hangs where it is.
  const unseen = fallOn(
    { at: [10, 47, 2030], heading: 30, velocity: 0 },
    { dt: 1, glide: GLIDE, snow: () => -Infinity },
  );
  assert.deepEqual(unseen.at, [10, 47, 2030]);
});

/**
 * A flight from the test point 100 m above level snow for some time with some controls held.
 * @param {{steer: number, forward: boolean, brake: boolean, dt: number, climb: number}} flight - the controls, the seconds and the climb, degrees
 * @returns {import("../../../docs/js/ski.mjs").Skiing} the flight after the time
 */
const flown = ({ steer, forward, brake, dt, climb }) =>
  flyOn(
    { at: [10, 47, 2100], heading: 0, velocity: 0 },
    { asked: { steer, forward, brake, kicks: 0 }, rises: false, glide: GLIDE, dt, climb, snow: fallingNorth(0) },
  );

await test("a flight flies forward or back along its heading at the flight speed, climbing as the view looks up, turns only its heading, hovers with neither held and never sinks below the snow", () => {
  const level = flown({ steer: 0, forward: true, brake: false, dt: 2, climb: 0 });
  assert.ok(Math.abs((level.at[1] - 47) / NORTH_DEG - 2 * FLY_M_S) < 1e-6);
  assert.ok(Math.abs(level.at[0] - 10) < 1e-12);
  assert.ok(Math.abs(level.at[2] - 2100) < 1e-9);
  assert.equal(level.velocity, 0);
  const back = flown({ steer: 0, forward: false, brake: true, dt: 2, climb: 0 });
  assert.ok(Math.abs((back.at[1] - 47) / NORTH_DEG + 2 * FLY_M_S) < 1e-6);
  const climbing = flown({ steer: 0, forward: true, brake: false, dt: 1, climb: 30 });
  assert.ok(Math.abs(climbing.at[2] - 2100 - FLY_M_S / 2) < 1e-6);
  // Diving into the snow, it flies on along the snow and never under it.
  const dived = flown({ steer: 0, forward: true, brake: false, dt: 10, climb: -60 });
  assert.equal(dived.at[2], 2000);
  assert.ok(dived.at[1] > 47);
  // Left and right turn it on the spot, and with neither forward nor backward held it hovers.
  const turned = flown({ steer: 1, forward: false, brake: false, dt: 1, climb: 0 });
  assert.ok(turned.heading > 0);
  assert.deepEqual(turned.at, [10, 47, 2100]);
  assert.equal(turned.velocity, 0);
  // Where no snow is drawn ahead it stops where it is.
  const edge = flyOn(
    { at: [10, 47, 2100], heading: 0, velocity: 0 },
    {
      asked: { steer: 0, forward: true, brake: false, kicks: 0 },
      rises: false,
      glide: GLIDE,
      dt: 1,
      climb: 0,
      snow: () => -Infinity,
    },
  );
  assert.deepEqual(edge.at, [10, 47, 2100]);
});

await test("holding the space bar climbs a flight straight up at the flight speed, and a flying guest leans forward, head down", () => {
  const rising = flyOn(
    { at: [10, 47, 2100], heading: 0, velocity: 0 },
    {
      asked: { steer: 0, forward: false, brake: false, kicks: 0 },
      rises: true,
      glide: GLIDE,
      dt: 2,
      climb: 0,
      snow: fallingNorth(0),
    },
  );
  assert.ok(Math.abs(rising.at[2] - 2100 - 2 * FLY_M_S) < 1e-6);
  assert.deepEqual(rising.at.slice(0, 2), [10, 47]);
  // The owner's flight speed, 200 km/h.
  assert.ok(Math.abs(FLY_M_S * KMH_PER_M_S - 200) < 1e-9);
  assert.equal(guestTilt({ kind: "flying" }, 0), -45);
  assert.equal(guestTilt({ kind: "skiing", way: null }, 12), 12);
  assert.equal(guestTilt({ kind: "falling" }, -7), -7);
});

await test("two presses of the fly control close together lift the view into a flight or end it, one alone or two far apart do not", () => {
  const first = flapped({ flaps: 1, flapAt: -Infinity }, 1000);
  assert.deepEqual(first, { flies: false, flapAt: 1000 });
  assert.deepEqual(flapped({ flaps: 1, flapAt: first.flapAt }, 1200), { flies: true, flapAt: -Infinity });
  assert.deepEqual(flapped({ flaps: 1, flapAt: first.flapAt }, 2000), { flies: false, flapAt: 2000 });
  assert.deepEqual(flapped({ flaps: 2, flapAt: -Infinity }, 1000), { flies: true, flapAt: -Infinity });
  assert.deepEqual(flapped({ flaps: 0, flapAt: 1000 }, 1100), { flies: false, flapAt: 1000 });
});

await test("the space bar pressed twice and the Fly switch start or end a flight in every phase once the guest has started, and in none before", () => {
  assert.equal(canTakeFlight({ kind: "idle" }), false);
  for (const phase of /** @type {const} */ ([{ kind: "skiing", way: null }, { kind: "flying" }, { kind: "falling" }])) {
    assert.equal(canTakeFlight(phase), true);
  }
});

await test("an upright phone frames the view in the tallest stretch the menu, a card under it or at the bottom and the arrows leave free", () => {
  // Regression: the card stacked under the menu padded the bottom from its top, so the view's middle lay behind the card and the guest behind the arrows.
  assert.deepEqual(
    freeStretch(800, [
      { top: 12, bottom: 72 },
      { top: 80, bottom: 230 },
      { top: 630, bottom: 788 },
    ]),
    { top: 230, bottom: 170 },
  );
  assert.deepEqual(
    freeStretch(800, [
      { top: 500, bottom: 764 },
      { top: 12, bottom: 300 },
    ]),
    { top: 300, bottom: 300 },
  );
  assert.deepEqual(freeStretch(800, [{ top: 12, bottom: 72 }]), { top: 72, bottom: 0 });
  assert.deepEqual(freeStretch(800, []), { top: 0, bottom: 0 });
});

await test("a flying guest holds its skis upright beside it as it does in a gondola, and a falling or skiing one stands on its skis", () => {
  assert.equal(poseIn({ kind: "flying" }, { ride: null, clock: 0 }), "carrying");
  assert.equal(poseIn({ kind: "falling" }, { ride: null, clock: 0 }), "skis");
  assert.equal(poseIn({ kind: "skiing", way: null }, { ride: null, clock: 0 }), "skis");
});

await test("a guest lifting off into a flight holds its skis at once and rises smoothly from where it stood, never sinking, to rest the lift height up, as a fall mirrored", () => {
  assert.equal(poseIn({ kind: "flying" }, { ride: null, clock: 0 }), "carrying");
  const height = 30;
  // Frame after frame from the snow, as the simulator flies it, with no control held.
  /** @type {import("../../../docs/js/ski.mjs").Skiing[]} */
  const frames = [{ at: [10, 47, 2000], heading: 0, velocity: liftOffSpeed(height, GLIDE) }];
  for (let frame = 0; frame < 300; frame += 1) {
    frames.push(
      flyOn(itemAt(frames, -1), {
        asked: { steer: 0, forward: false, brake: false, kicks: 0 },
        rises: false,
        glide: GLIDE,
        dt: 1 / 60,
        climb: 0,
        snow: fallingNorth(0),
      }),
    );
  }
  const heights = frames.map((frame) => frame.at[2]);
  assert.ok(heights.every((z, k) => k === 0 || z >= itemAt(heights, k - 1)));
  // The first frame moves it only a little, so it never jumps out of its camera's view.
  assert.ok(itemAt(heights, 1) - 2000 < 1);
  const top = itemAt(frames, -1);
  assert.ok(Math.abs(top.at[2] - 2000 - height) < 0.1);
  assert.equal(top.velocity, 0);
  assert.deepEqual(top.at.slice(0, 2), [10, 47]);
});
