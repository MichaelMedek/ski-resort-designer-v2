/*
The ski simulator's geometry and motion: points along a line, piste poles, carriers on a cable, the skier skiing the terrain and the lifts it may board.
It only reads what the planner returned (the state's lines and widths, and the ways, ropes and glide constants of ski_signs with each lift's line speed, carrier count and dwell); it plans nothing.
*/
import { COLOUR_HEX, lookup } from "./planner.mjs";
import {
  DEGREES_PER_HALF_TURN,
  METRES_PER_DEGREE,
  RAD_PER_DEG,
  distanceBetween,
  metresBetween,
  metresPerLonAt,
  nearestShare,
  pxPerMetreZ0,
  ramp,
  rgbOf,
  segmentGap,
} from "./state.mjs";
import {
  HOOD,
  LATTICE_DROP_M,
  LIFT_LOOK,
  PAD_M,
  UP,
  carrierHalf,
  hoodScale,
  housedHalf,
  towerGauge,
  cross,
  dot,
  fanTriangles,
  latticeBodyOf,
  plus,
  texturedOf,
  unit,
} from "./meshes.mjs";
import { itemAt, memo, present, unreachable } from "./strict.mjs";
import { CANNON_LOOK } from "./landscape.mjs";

/**
 * @typedef {import("./protocol.mjs").LonLatZ} LonLatZ
 * @typedef {import("./protocol.mjs").Slope} Slope
 * @typedef {import("./protocol.mjs").Lift} Lift
 * @typedef {import("./protocol.mjs").SkiWay} SkiWay
 * @typedef {import("./protocol.mjs").SkiTunnel} SkiTunnel
 * @typedef {import("./state.mjs").Rgb} Rgb
 * @typedef {import("./meshes.mjs").TexturedMesh} TexturedMesh
 * @typedef {import("./meshes.mjs").UvCorner} UvCorner
 */
/**
 * A point along a line and the compass direction of travel there.
 * @typedef {{at: LonLatZ, heading: number}} Along
 */
/**
 * A piste pole: its foot and head, where its plate hangs, its run's colour and class, the edge it stands on looking downhill, whether it carries a plate, the run's name in capitals, which its plate shows alone, and the plate's key, one per run's class and name.
 * @typedef {{from: LonLatZ, to: LonLatZ, plate: LonLatZ, colour: Rgb, runClass: string, edge: "left" | "right", hasPlate: boolean, name: string, key: string}} Pole
 */
/**
 * Where a carrier is: metres along the line from the bottom station, and across from the uphill strand (1) to the downhill strand (-1).
 * @typedef {{s: number, strand: number}} CarrierPlace
 */
/**
 * A carrier: the 3D point its mesh stands on, the compass heading it travels in, how steeply its rope climbs along that heading over it, degrees, which its grip follows, its lift's type, which with the persons it carries draws it as a chair of its seats, a cabin, a T-bar or a J-bar, and how far below the rope it hangs, m.
 * @typedef {{at: LonLatZ, heading: number, pitch: number, type: import("./planner.mjs").LiftType, persons: number, hang: number}} Carrier
 */
/**
 * A lift as the simulator rides it: the state's lift on the planner's densely sampled rope, with the persons each of its carriers carries, its line speed, the time between its carriers and the gauge it is drawn with, m.
 * @typedef {Lift & import("./protocol.mjs").SkiRope & {gauge: number}} SkiLift
 */

// CHOICE rendering: a run's drawn surface follows its line resampled this often, m, and rounded off by this many corner-cutting passes that each cut this share off both ends of every segment, each pass doubling its points, so its points lie a quarter of the step apart; its edges are mitred to at most this many half widths.
const SURFACE = Object.freeze({ stepM: 8, passes: 2, cut: 0.25, mitre: 2 });
// CHOICE rendering: the groomer's corduroy near the guest repeats across the run every this many metres, centred on its line, drawn in cells at most this wide, feathered out over its outer cells and its first and last row, shown fully up to the first distance and fading out by the second, this far above the snow, its overlaps found in squares this wide, m; its ribs keep this share of their contrast in shade.
export const CORDUROY = Object.freeze({
  repeatM: 9,
  cellM: 4,
  fromM: 30,
  toM: 55,
  upM: 0.05,
  indexM: 10,
  shadeKeep: 0.3,
});
// CHOICE rendering: along each piste edge near the guest the ungroomed powder lies this much higher than the piste, a few inches, rising to it in a lip this far out and fading into the loose snow this much further out, m.
export const LIP = Object.freeze({ riseM: 0.2, crestM: 0.5, featherM: 3 });
// The lip's three rows across, from the piste's edge over the crest to its outer foot: how far out each lies, m, how much of the lip's rise it carries and its texture column.
const LIP_ROWS = Object.freeze([
  { out: 0, rise: 0, u: 0 },
  { out: LIP.crestM, rise: 1, u: 0 },
  { out: LIP.crestM + LIP.featherM, rise: 1, u: 1 },
]);
// CHOICE rendering: jalons stand every this many metres along each side of a slope, this tall, and every this many of them carries a plate at this height, by the owner's design three plain jalons between two plates so a run's edges show well, its face this far uphill of its pole's axis so the pole stands behind it, m.
const POLES = Object.freeze({
  stepM: 25,
  m: 2,
  plateEvery: 4,
  plateM: 1.4,
  faceM: 0.12,
});
// A quarter and a whole turn.
export const QUARTER_TURN_DEG = DEGREES_PER_HALF_TURN / 2;
const FULL_TURN_DEG = 2 * DEGREES_PER_HALF_TURN;

/**
 * The shortest turn from one compass heading to another.
 * @param {number} from - degrees
 * @param {number} to - degrees
 * @returns {number} degrees in [-180, 180)
 */
export function turn(from, to) {
  return (
    ((((to - from + DEGREES_PER_HALF_TURN) % FULL_TURN_DEG) + FULL_TURN_DEG) % FULL_TURN_DEG) - DEGREES_PER_HALF_TURN
  );
}

/**
 * The horizontal distance of each vertex of a line from its start.
 * @param {readonly LonLatZ[]} coords - the line
 * @returns {number[]} metres, the first 0
 */
export const cumulative = (coords) => {
  let total = 0;
  return coords.map((point, index) => {
    const before = coords[index - 1];
    if (before === undefined) {
      return 0;
    } else if (Array.isArray(before)) {
      total += distanceBetween(before, point);
      return total;
    } else {
      throw unreachable(before);
    }
  });
};

/**
 * How many of a line's cumulative distances lie at or before a distance, by bisection, so a point on a densely sampled rope costs no walk along all of it.
 * @param {readonly number[]} along - the line's cumulative distances, never decreasing
 * @param {number} distance - metres from its start
 * @returns {number} the count
 */
const passedCount = (along, distance) => {
  let low = 0;
  let high = along.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    const isPassed = itemAt(along, middle) <= distance;
    if (isPassed) {
      low = middle + 1;
    } else if (!isPassed) {
      high = middle;
    } else {
      throw unreachable(isPassed);
    }
  }
  return low;
};

/**
 * The segment of a line that holds a distance, and how far along it the distance lies; a distance beyond the line's ends lies at the end, as a skier waiting below a lift's bottom or a sign at a way's end reads it.
 * @param {readonly number[]} along - the line's cumulative distances, two or more
 * @param {number} distance - metres from its start
 * @returns {{segment: number, t: number}} the segment's end vertex and the share of it, in [0, 1]
 */
const segmentAt = (along, distance) => {
  const passed = passedCount(along, distance);
  const segment = Math.min(Math.max(passed, 1), along.length - 1);
  const s0 = itemAt(along, segment - 1);
  const length = itemAt(along, segment) - s0;
  if (length === 0) {
    return { segment, t: 0 };
  } else if (length > 0) {
    return { segment, t: ramp(distance, s0, s0 + length) };
  } else {
    throw new Error("unreachable: a segment has a length or none");
  }
};

/**
 * The point at a distance along a line and the compass heading of its segment there; a distance beyond the line lies at its ends.
 * @param {readonly LonLatZ[]} coords - the line, two or more points
 * @param {readonly number[]} along - its cumulative distances
 * @param {number} distance - metres from its start
 * @returns {Along} the point and the heading in degrees clockwise from north
 */
export const pointAt = (coords, along, distance) => {
  const { segment, t } = segmentAt(along, distance);
  const start = itemAt(coords, segment - 1);
  const end = itemAt(coords, segment);
  const [east, north] = metresBetween(start, end);
  const at = /** @type {LonLatZ} */ (start.map((value, axis) => value + t * (itemAt(end, axis) - value)));
  return { at, heading: Math.atan2(east, north) / RAD_PER_DEG };
};

/**
 * A value given at each vertex of a line, read between its vertices.
 * @param {readonly number[]} values - one per vertex
 * @param {readonly number[]} along - the line's cumulative distances
 * @param {number} distance - metres from its start
 * @returns {number} the value there
 */
export const valueAt = (values, along, distance) => {
  const { segment, t } = segmentAt(along, distance);
  const before = itemAt(values, segment - 1);
  return before + t * (itemAt(values, segment) - before);
};

/**
 * A point moved east, north and up.
 * @param {LonLatZ} at - the point
 * @param {{east: number, north: number, up: number}} by - metres east, north and up
 * @returns {LonLatZ} the moved point
 */
export const moved = ([lon, lat, z], { east, north, up }) => [
  lon + east / metresPerLonAt(lat),
  lat + north / METRES_PER_DEGREE,
  z + up,
];

/**
 * A point moved sideways, to the right of its heading for a positive offset, and up.
 * @param {Along} where - the point and heading
 * @param {number} offset - metres to the right
 * @param {number} up - metres up
 * @returns {LonLatZ} the moved point
 */
export function sideways({ at, heading }, offset, up) {
  const right = (heading + QUARTER_TURN_DEG) * RAD_PER_DEG;
  return moved(at, {
    east: offset * Math.sin(right),
    north: offset * Math.cos(right),
    up,
  });
}

/**
 * The compass heading of a line's segment into a vertex, the first segment's at the first vertex and the last's beyond the last.
 * @param {readonly LonLatZ[]} coords - the line, two or more points
 * @param {number} vertex - the vertex
 * @returns {number} degrees
 */
const segmentHeading = (coords, vertex) => {
  const segment = Math.min(Math.max(vertex, 1), coords.length - 1);
  const [east, north] = metresBetween(itemAt(coords, segment - 1), itemAt(coords, segment));
  return Math.atan2(east, north) / RAD_PER_DEG;
};

/**
 * Whether a distance along a slope lies on one of the stretches of an edge.
 * @param {readonly (readonly [number, number])[]} stretches - the stretches, each [from, to], m
 * @param {number} distance - the distance, m
 * @returns {boolean} true on a stretch
 */
const isOnStretch = (stretches, distance) => stretches.some(([from, to]) => distance >= from && distance <= to);

// The side of a slope's line each of its edges lies on, looking downhill: right positive.
const EDGE_SIDE = Object.freeze({ left: -1, right: 1 });

/**
 * The places along a slope's edges at every step of its line from its start, by which its piste markers and its snow cannons stand: at each multiple of the step along the line, on each edge whose stretches hold that distance, this far beyond the edge, out from the line.
 * @param {Pick<Slope, "coords" | "along" | "width">} slope - the slope
 * @param {{stepM: number, outM: number, edges: ReadonlyArray<readonly ["left" | "right", readonly (readonly [number, number])[]]>}} steps - the step along the line and how far beyond the edge, m, and each edge with the stretches where something stands on it
 * @returns {{k: number, edge: "left" | "right", where: Along, offset: number}[]} each place's step, its edge, the point and heading on the line there and how far to the right of the line it stands, m
 */
export const edgeSteps = (slope, { stepM, outM, edges }) => {
  const count = Math.floor(itemAt(slope.along, -1) / stepM) + 1;
  return Array.from({ length: count }, (_unused, k) => k * stepM).flatMap((distance, k) => {
    const where = pointAt(slope.coords, slope.along, distance);
    const out = valueAt(slope.width, slope.along, distance) / 2 + outM;
    return edges
      .filter(([, stretches]) => isOnStretch(stretches, distance))
      .map(([edge]) => ({ k, edge, where, offset: lookup(EDGE_SIDE, edge, "slope edge") * out }));
  });
};

/**
 * The piste markers of a slope, French style: a jalon in its colour at each edge of its width every pole step, the right one looking downhill with an orange top, only where the planner finds that edge on no other slope's belt, so a merged piste carries markers at its outer edges only; every plate step the pole carries a round plate in its colour with the run's name alone, since many runs are named by numbers.
 * @param {Pick<Slope, "coords" | "along" | "width" | "class" | "name">} slope - the slope
 * @param {import("./protocol.mjs").SkiMarkers} markers - the stretches of its edges where its markers stand
 * @returns {Pole[]} its poles
 */
export const polesOf = (slope, markers) => {
  const colour = rgbOf(lookup(COLOUR_HEX, slope.class, "run class"));
  const name = slope.name.toUpperCase();
  return edgeSteps(slope, {
    stepM: POLES.stepM,
    outM: 0,
    edges: [
      ["left", markers.left],
      ["right", markers.right],
    ],
  }).map(({ k, edge, where, offset }) => ({
    from: sideways(where, offset, 0),
    to: sideways(where, offset, POLES.m),
    plate: sideways(
      {
        at: sideways(where, offset, POLES.plateM),
        heading: where.heading + QUARTER_TURN_DEG,
      },
      POLES.faceM,
      0,
    ),
    colour,
    runClass: slope.class,
    edge,
    hasPlate: k % POLES.plateEvery === 0,
    name,
    key: `${slope.class}|${name}`,
  }));
};

/**
 * The snow cannons along a slope, placed by the very stepping its piste markers stand by (edgeSteps): one every cannon step on its left edge looking downhill, where its markers stand, just beyond the marker line, facing across the piste towards its line.
 * @param {Pick<Slope, "coords" | "along" | "width">} slope - the slope
 * @param {import("./protocol.mjs").SkiMarkers} markers - the stretches of its edges where its markers stand
 * @returns {import("./landscape.mjs").Cannon[]} its cannons
 */
export const cannonSitesOf = (slope, markers) =>
  edgeSteps(slope, { stepM: CANNON_LOOK.stepM, outM: CANNON_LOOK.outM, edges: [["left", markers.left]] }).map(
    ({ where, offset }) => {
      const [lon, lat] = sideways(where, offset, 0);
      return { lon, lat, heading: where.heading + QUARTER_TURN_DEG };
    },
  );

/**
 * A pole stood on the snow as drawn under its foot, its top and its plate as high above the snow as above the slope's line.
 * @param {Pole} pole - the pole on the slope's line
 * @param {(at: LonLatZ) => number} snow - the snow's height as drawn at a point
 * @returns {Pole} the pole on the snow
 */
export const poleOnSnow = (pole, snow) => {
  const rise = snow(pole.from) - pole.from[2];
  return {
    ...pole,
    from: [pole.from[0], pole.from[1], pole.from[2] + rise],
    to: [pole.to[0], pole.to[1], pole.to[2] + rise],
    plate: [pole.plate[0], pole.plate[1], pole.plate[2] + rise],
  };
};

/**
 * A pylon as the scene draws it: its foot and head, its height, the line's heading there and how steeply the rope climbs along it over the tower, degrees, its lift's gauge and type, and how its head holds the rope.
 * @typedef {{foot: LonLatZ, head: LonLatZ, height: number, heading: number, pitch: number, gauge: number, type: import("./planner.mjs").LiftType, drawnAs: import("./planner.mjs").LiftType, hold: import("./protocol.mjs").TowerHold}} Pylon
 */
// CHOICE rendering: a tower's head turns along the rope's slope over it, the planner's cable this far either side of the tower, m.
const HEAD_SLOPE_M = 1;

/**
 * One tower of a lift as its scene draws it.
 * @param {SkiLift} lift - the lift
 * @param {[number, number, number, number]} row - its lon, lat, foot and head height
 * @param {{s: number, hold: import("./protocol.mjs").TowerHold, drawnAs: import("./planner.mjs").LiftType}} tower - its distance along the line, m, how it holds the rope and the lift type whose tower it is drawn as
 * @returns {Pylon} the tower
 */
const towerOf = (lift, [lon, lat, foot, head], { s, hold, drawnAs }) => {
  const rise =
    pointAt(lift.cable, lift.along, s + HEAD_SLOPE_M).at[2] - pointAt(lift.cable, lift.along, s - HEAD_SLOPE_M).at[2];
  return {
    foot: /** @type {LonLatZ} */ ([lon, lat, foot]),
    head: /** @type {LonLatZ} */ ([lon, lat, head]),
    height: head - foot,
    heading: pointAt(lift.cable, lift.along, s).heading,
    pitch: Math.atan2(rise, 2 * HEAD_SLOPE_M) / RAD_PER_DEG,
    gauge: lift.gauge,
    type: lift.type,
    drawnAs,
    hold,
  };
};

/**
 * The pylons of a lift as its scene draws them, its exit towers beyond its stations among them, each holding the rope as the planner's bend of the rope over it says, a line pylon drawn as its lift type's tower and an exit tower as the tower its type's look names.
 * @param {SkiLift} lift - the lift
 * @returns {Pylon[]} its pylons
 */
export const pylonsOf = (lift) => [
  ...lift.pylons.map(([lon, lat, foot, head], k) =>
    towerOf(lift, [lon, lat, foot, head], {
      s: itemAt(lift.pylon_along, k),
      hold: itemAt(lift.pylon_holds, k),
      drawnAs: lift.type,
    }),
  ),
  ...lift.exit_towers.map((row, k) =>
    towerOf(lift, row, {
      s: itemAt(lift.exit_along, k),
      hold: itemAt(lift.exit_holds, k),
      drawnAs: lookup(LIFT_LOOK, lift.type, "lift type").exitAs,
    }),
  ),
];

/**
 * Whether a lift type's stations are hoods its line runs into, a 3S lift's under its hall.
 * @param {import("./planner.mjs").LiftType} type - the lift type
 * @returns {boolean} whether they are
 */
export const isHoodedType = (type) => {
  const { station } = lookup(LIFT_LOOK, type, "lift type");
  switch (station) {
    case "housing":
    case "hall_hood": {
      return true;
    }
    case "wheel":
    case "hall": {
      return false;
    }
    default: {
      throw unreachable(station);
    }
  }
};

/**
 * How far a lift's carriers hang below its rope, from their grip down to the point they are drawn from, as the planner hangs them: a chair and a gondola's cabin on their rod a little less far than their station holds the rope above its platform, so they swing round under the hood just above the snow, a tram's cabin as far above its hall's snow, and a hanger by its grip.
 * @param {SkiLift} lift - the lift
 * @returns {number} metres
 */
export const hangOf = (lift) => lift.hang;

/**
 * A lift's rope along its line: into a hood straight and level at its station's rope height, fixed to the station, from its front to the line's end, where its bull wheel turns it inside the hood, and on the planner's cable between the hoods' fronts; on the planner's cable all the way to a bull wheel or into a hall, whose saddles take its track ropes on.
 * @param {SkiLift} lift - the lift
 * @returns {LonLatZ[]} the rope's points from the bottom station's line end to the top's
 */
const ropeLine = (lift) => {
  const isHoused = isHoodedType(lift.type);
  if (isHoused) {
    const length = itemAt(lift.along, -1);
    const front = Math.min(lift.plan.front, length / 2);
    const fixed = (/** @type {number} */ s, /** @type {number} */ end) => {
      const [lon, lat] = pointAt(lift.cable, lift.along, s).at;
      return /** @type {LonLatZ} */ ([lon, lat, itemAt(lift.cable, -end)[2]]);
    };
    const between = lift.cable.filter((_point, k) => Math.abs(itemAt(lift.along, k) - length / 2) < length / 2 - front);
    return [fixed(0, 0), fixed(front, 0), ...between, fixed(length - front, 1), fixed(length, 1)];
  } else if (!isHoused) {
    return lift.cable;
  } else {
    throw unreachable(isHoused);
  }
};

/**
 * The two ropes of a lift, half its gauge either side of its line, each reaching straight into its stations to the line's ends: the uphill one on the right as seen from the bottom station, the downhill one on the left, each over the sheaves at every pylon as the planner's line runs.
 * @param {SkiLift} lift - the lift
 * @returns {LonLatZ[][]} the ropes
 */
export const ropesOf = (lift) => {
  const line = ropeLine(lift);
  return [1, -1].map((strand) => offsetLine(line, (strand * lift.gauge) / 2, 0));
};

/**
 * A line moved sideways at each vertex across the heading of its segment there, to the right for a positive offset, and up.
 * @param {readonly LonLatZ[]} coords - the line, two or more points
 * @param {number} offset - metres to the right
 * @param {number} up - metres up
 * @returns {LonLatZ[]} the moved line
 */
export function offsetLine(coords, offset, up) {
  return coords.map((point, k) => sideways({ at: point, heading: segmentHeading(coords, k) }, offset, up));
}

/**
 * A run's drawn line: its points and its width at each.
 * @typedef {{coords: LonLatZ[], width: number[]}} DrawnLine
 */
/**
 * A point of a drawn line as it is rounded off: where it is and how wide the run is there.
 * @typedef {{at: number[], width: number}} DrawnPoint
 */

/**
 * One corner-cutting pass over a line: each segment keeps its middle between its cut shares, the ends stay.
 * @param {readonly DrawnPoint[]} points - the line
 * @returns {DrawnPoint[]} the rounder line
 */
const cutCorners = (points) => {
  const cut = points.slice(1).flatMap((point, k) => {
    const before = itemAt(points, k);
    const mix = (/** @type {number} */ share) => ({
      at: before.at.map((value, axis) => value + share * (itemAt(point.at, axis) - value)),
      width: before.width + share * (point.width - before.width),
    });
    return [mix(SURFACE.cut), mix(1 - SURFACE.cut)];
  });
  return [itemAt(points, 0), ...cut.slice(1, -1), itemAt(points, -1)];
};

/**
 * A slope's line as the scene draws its surface: resampled at the surface step with its width read between the planner's vertices, then rounded off by cutting each corner, so its edges never step.
 * @param {Pick<Slope, "coords" | "along" | "width">} slope - the slope
 * @returns {DrawnLine} the drawn line
 */
export const drawnLine = (slope) => {
  const length = itemAt(slope.along, -1);
  const count = Math.max(Math.ceil(length / SURFACE.stepM), 1);
  const samples = Array.from({ length: count + 1 }, (_unused, k) => (k * length) / count);
  const rounded = Array.from({ length: SURFACE.passes }).reduce(
    (/** @type {DrawnPoint[]} */ points) => cutCorners(points),
    samples.map((s) => ({
      at: [...pointAt(slope.coords, slope.along, s).at],
      width: valueAt(slope.width, slope.along, s),
    })),
  );
  return {
    coords: rounded.map(({ at }) => /** @type {LonLatZ} */ (at)),
    width: rounded.map(({ width }) => width),
  };
};

/**
 * Every surface lift's track as the scene draws it, by the very code that draws a slope: the middle of its belt and the belt's width at each of the planner's graded rows, its end banks left out.
 * @param {readonly import("./drape.mjs").GradedPiece[]} earthwork - the planner's earthwork
 * @returns {DrawnLine[]} the tracks
 */
export const trackLines = (earthwork) =>
  earthwork
    .filter((piece) => piece.kind === "track")
    .map(({ rows }) => {
      const belts = rows.slice(1, -1).map((row) => ({ left: itemAt(row, 1), right: itemAt(row, 2) }));
      const coords = belts.map(
        ({ left, right }) =>
          /** @type {LonLatZ} */ ([0, 1, 2].map((axis) => (itemAt(left, axis) + itemAt(right, axis)) / 2)),
      );
      const width = belts.map(({ left, right }) => distanceBetween(left, right));
      return drawnLine({ coords, along: cumulative(coords), width });
    });

/**
 * The heading across which a line's offsets at a vertex are taken: between its segments in and out, so neighbouring segments meet.
 * @param {readonly LonLatZ[]} coords - the line
 * @param {number} vertex - the vertex
 * @returns {number} degrees
 */
function bisector(coords, vertex) {
  const inward = segmentHeading(coords, vertex) * RAD_PER_DEG;
  const outward = segmentHeading(coords, vertex + 1) * RAD_PER_DEG;
  return Math.atan2(Math.sin(inward) + Math.sin(outward), Math.cos(inward) + Math.cos(outward)) / RAD_PER_DEG;
}

/**
 * The left and right edge points of a drawn line at a vertex, mitred along the bisector of its segments up to the mitre limit.
 * @param {DrawnLine} line - the drawn line
 * @param {number} vertex - the vertex
 * @returns {[LonLatZ, LonLatZ]} the left and the right edge point
 */
const edgesAt = (line, vertex) => {
  const heading = bisector(line.coords, vertex);
  const bend = turn(segmentHeading(line.coords, vertex), heading) * RAD_PER_DEG;
  // A hairpin's mitre grows without bound, so it is cut at the mitre limit.
  const mitre = Math.min(1 / Math.max(Math.cos(bend), Number.EPSILON), SURFACE.mitre);
  const reach = (itemAt(line.width, vertex) / 2) * mitre;
  const where = { at: itemAt(line.coords, vertex), heading };
  return [sideways(where, -reach, 0), sideways(where, reach, 0)];
};

// The edge points of each drawn line, made once, as both the surfaces and the feathered edges read them.
/** @type {WeakMap<DrawnLine, [LonLatZ, LonLatZ][]>} */
const EDGES = new WeakMap();

/**
 * The left and right edge points of a drawn line at every vertex.
 * @param {DrawnLine} line - the drawn line
 * @returns {[LonLatZ, LonLatZ][]} the edge points
 */
const edgesOf = (line) => memo(EDGES, line, () => line.coords.map((_point, k) => edgesAt(line, k)));

/**
 * The pistes as the map drapes them on the terrain: one quadrilateral per segment of each drawn line, mitred so neighbours share their edges, so every run is one colour and overlapping runs merge; the quadrilaterals are numbered on from a first id, so batches of lines handed to the map one after another keep their ids apart.
 * @param {readonly DrawnLine[]} lines - the drawn lines
 * @param {number} first - the id of the first quadrilateral
 * @returns {import("./state.mjs").Collection<import("./state.mjs").Feature<Record<string, never>, {type: "Polygon", coordinates: number[][][]}> & {id: number}>} the quadrilaterals
 */
export const pisteSurfaces = (lines, first) => ({
  type: "FeatureCollection",
  features: lines
    .flatMap((line) => {
      const edges = edgesOf(line);
      return edges.slice(1).map(([left, right], k) => {
        const [leftBefore, rightBefore] = itemAt(edges, k);
        return {
          type: /** @type {const} */ ("Feature"),
          properties: {},
          geometry: {
            type: /** @type {const} */ ("Polygon"),
            coordinates: [[leftBefore, rightBefore, right, left, leftBefore].map((point) => point.slice(0, 2))],
          },
        };
      });
    })
    .map((quad, k) => ({ ...quad, id: first + k })),
});

/**
 * The edges of the pistes, along which the map feathers them into the snow: each drawn line's left and right edge, with the feather's width in pixels at zoom 0.
 * @param {readonly DrawnLine[]} lines - the drawn lines
 * @param {number} feather - the feather's width, m
 * @returns {import("./state.mjs").Collection<import("./state.mjs").Feature<{k: number}, {type: "LineString", coordinates: number[][]}>>} the edges
 */
export const pisteEdges = (lines, feather) => ({
  type: "FeatureCollection",
  features: lines.flatMap((line) => {
    const edges = edgesOf(line);
    const k = feather * pxPerMetreZ0(itemAt(line.coords, 0)[1]);
    return [0, 1].map((side) => ({
      type: /** @type {const} */ ("Feature"),
      properties: { k },
      geometry: {
        type: /** @type {const} */ ("LineString"),
        coordinates: edges.map((pair) => itemAt(pair, side).slice(0, 2)),
      },
    }));
  }),
});

/**
 * A corner of a corduroy row: its point, its place in metres around the guest, where across the texture it lies and how strongly the corduroy shows there before the sun's light, 0 to 1.
 * @typedef {{point: LonLatZ, xyz: number[], across: number, weight: number}} CordCorner
 */
/**
 * A segment of a run's surface near the guest in metres around it, its half width and the place of its run in the list.
 * @typedef {{x0: number, y0: number, x1: number, y1: number, half: number, order: number}} Strip
 */
/**
 * The runs' surface segments near the guest, filed by the square of the index grid each reaches into.
 * @typedef {Map<string, Strip[]>} StripIndex
 */

/**
 * The key of the index square that holds a point.
 * @param {number} x - metres east
 * @param {number} y - metres north
 * @returns {string} the key
 */
const squareKey = (x, y) => `${String(Math.floor(x / CORDUROY.indexM))},${String(Math.floor(y / CORDUROY.indexM))}`;

/**
 * File every surface segment of the runs near the guest under each index square its band reaches into.
 * @param {readonly DrawnLine[]} bands - the runs' stretches near the guest, in their order
 * @param {LonLatZ} at - the guest
 * @returns {StripIndex} the index
 */
const stripIndex = (bands, at) => {
  /** @type {StripIndex} */
  const index = new Map();
  const strips = bands.flatMap((band, order) => {
    const xy = band.coords.map((point) => metresBetween(at, point));
    return xy.slice(1).map(([x1, y1], k) => {
      const [x0, y0] = itemAt(xy, k);
      return {
        x0,
        y0,
        x1,
        y1,
        half: Math.max(itemAt(band.width, k), itemAt(band.width, k + 1)) / 2,
        order,
      };
    });
  });
  for (const strip of strips) {
    const squares = (/** @type {number} */ from, /** @type {number} */ to) => {
      const [low, high] = [
        Math.floor((Math.min(from, to) - strip.half - CORDUROY.cellM) / CORDUROY.indexM),
        Math.floor((Math.max(from, to) + strip.half + CORDUROY.cellM) / CORDUROY.indexM),
      ];
      return Array.from({ length: high - low + 1 }, (_unused, k) => (low + k) * CORDUROY.indexM);
    };
    for (const x of squares(strip.x0, strip.x1)) {
      for (const y of squares(strip.y0, strip.y1)) {
        memo(index, squareKey(x, y), () => []).push(strip);
      }
    }
  }
  return index;
};

/**
 * The strips filed under an index square, none where none reaches into it.
 * @param {StripIndex} index - the index
 * @param {string} key - the square's key
 * @returns {Strip[]} the strips
 */
const stripsAt = (index, key) => {
  const strips = index.get(key);
  if (strips === undefined) {
    return [];
  } else if (Array.isArray(strips)) {
    return strips;
  } else {
    throw unreachable(strips);
  }
};

/**
 * How fully some runs cover a point near the guest: fully inside a run's band, none a cell beyond its edge, fading in between.
 * @param {StripIndex} index - the runs' surface segments near the guest
 * @param {{x: number, y: number, by: (order: number) => boolean}} point - metres east and north of the guest, and which places in the list cover it
 * @returns {number} the share covered, 0 to 1
 */
const coverBy = (index, { x, y, by }) =>
  Math.max(
    0,
    ...stripsAt(index, squareKey(x, y))
      .filter((strip) => by(strip.order))
      .map((strip) => {
        const [x0, y0, dx, dy] = [strip.x0 - x, strip.y0 - y, strip.x1 - strip.x0, strip.y1 - strip.y0];
        return ramp(strip.half + CORDUROY.cellM - segmentGap({ x0, y0, dx, dy }), 0, CORDUROY.cellM);
      }),
  );

/**
 * How strongly a corner of a run's corduroy or lip that shows at all shows: by the guest's nearness, fading inside any other run.
 * @param {[number, number]} offset - the corner's east and north from the guest, m
 * @param {number} covered - how far other runs cover the corner, 0 to 1
 * @returns {number} the strength, 0 to 1
 */
const shownWeight = ([east, north], covered) =>
  (1 - ramp(Math.hypot(east, north), CORDUROY.fromM, CORDUROY.toM)) * (1 - covered);

/**
 * Whether a vertex is one of its line's ends, where a run's corduroy and lips feather to nothing.
 * @param {DrawnLine} line - the drawn line
 * @param {number} vertex - the vertex
 * @returns {boolean} true at either end
 */
const isEndOf = (line, vertex) => vertex === 0 || vertex === line.coords.length - 1;

/**
 * The corners of a drawn line's corduroy across one of its vertices: where across the run's texture each lies, centred on its line, and how strongly it shows: fading out with the distance from the guest, feathered to nothing at the run's edges and its line's ends, and giving way where a run before it in the list covers the corner, so overlapping runs never stack their patterns.
 * @param {DrawnLine} line - the drawn line
 * @param {number} vertex - the vertex
 * @param {{at: LonLatZ, columns: number, order: number, index: StripIndex, snow: (point: LonLatZ) => number}} around - the guest on the snow, the corners across, the stretch's place in the list, the runs' surface segments near the guest and the height of the snow as drawn at a point
 * @returns {CordCorner[]} the corners, left to right
 */
const cordRow = (line, vertex, { at, columns, order, index, snow }) => {
  const [left, right] = edgesAt(line, vertex);
  const half = itemAt(line.width, vertex) / 2;
  const isEnd = isEndOf(line, vertex);
  return Array.from({ length: columns }, (_unused, j) => {
    const share = j / (columns - 1);
    const point = /** @type {LonLatZ} */ (left.map((value, axis) => value + share * (itemAt(right, axis) - value)));
    const [east, north] = metresBetween(at, point);
    const corner = {
      point,
      xyz: [east, north, snow(point) + CORDUROY.upM - at[2]],
      across: ((2 * share - 1) * half) / CORDUROY.repeatM,
    };
    const isInside = j > 0 && j < columns - 1 && !isEnd;
    if (isInside) {
      const covered = coverBy(index, {
        x: east,
        y: north,
        by: (other) => other < order,
      });
      return { ...corner, weight: shownWeight([east, north], covered) };
    } else if (!isInside) {
      return { ...corner, weight: 0 };
    } else {
      throw unreachable(isInside);
    }
  });
};

/**
 * How strongly the sun shows the ribs at a corner of the corduroy: by how squarely it falls across them onto the snow's slope there, keeping a share in shade.
 * @param {{normal: ReadonlyArray<number>, across: ReadonlyArray<number>, sun: ReadonlyArray<number>}} light - the snow's unit normal, the unit direction across the run and the unit direction towards the sun, east, north and up
 * @returns {number} the contrast, the shade's share to 1
 */
const ribLight = ({ normal, across, sun }) => {
  const lit = ramp(dot(normal, sun) / itemAt(sun, 2), 0, 1);
  const flat = Math.hypot(itemAt(sun, 0), itemAt(sun, 1));
  const square = Math.abs(itemAt(across, 0) * itemAt(sun, 0) + itemAt(across, 1) * itemAt(sun, 1)) / flat;
  return CORDUROY.shadeKeep + (1 - CORDUROY.shadeKeep) * lit * square;
};

/**
 * A corner of a corduroy grid as a textured vertex, its texture coordinate across and down its strength's row, 0 at full strength: its strength under the sun, from the snow's slope between its neighbours across and along the grid.
 * @param {readonly CordCorner[][]} grid - the rows of corners
 * @param {{r: number, j: number, sun: ReadonlyArray<number>}} at - the corner's row and column, and the unit direction towards the sun
 * @returns {UvCorner} the vertex
 */
const cordVertex = (grid, { r, j, sun }) => {
  const row = itemAt(grid, r);
  const corner = itemAt(row, j);
  const [before, after] = [itemAt(grid, Math.max(r - 1, 0)), itemAt(grid, Math.min(r + 1, grid.length - 1))];
  const across = plus(itemAt(row, -1).xyz, itemAt(row, 0).xyz, -1);
  const along = plus(itemAt(after, j).xyz, itemAt(before, j).xyz, -1);
  // Across the run to its right, then along its line: the snow's normal points up.
  const strength =
    corner.weight *
    ribLight({
      normal: unit(cross(across, along)),
      across: unit([...across.slice(0, 2), 0]),
      sun,
    });
  return { point: corner.xyz, normal: UP, uv: [corner.across, 1 - strength] };
};

/**
 * The cells of a drawn line's corduroy between consecutive rows near the guest, as quadrilaterals of vertices; a cell faded out at every corner is left out.
 * @param {DrawnLine} line - the drawn line
 * @param {readonly number[]} rows - its consecutive vertices near the guest
 * @param {{at: LonLatZ, order: number, index: StripIndex, snow: (point: LonLatZ) => number, sun: ReadonlyArray<number>}} around - the guest on the snow, the stretch's place in the list, the runs' surface segments near the guest, the height of the snow as drawn and the unit direction towards the sun
 * @returns {UvCorner[][]} the cells
 */
const cordCells = (line, rows, { at, order, index, snow, sun }) => {
  const columns = Math.ceil(Math.max(...line.width) / CORDUROY.cellM) + 1;
  const corners = rows.map((k) => cordRow(line, k, { at, columns, order, index, snow }));
  const grid = corners.map((row, r) => row.map((_corner, j) => cordVertex(corners, { r, j, sun })));
  return grid
    .slice(1)
    .flatMap((after, r) => {
      const before = itemAt(grid, r);
      return Array.from({ length: columns - 1 }, (_unused, j) => [
        itemAt(before, j),
        itemAt(before, j + 1),
        itemAt(after, j + 1),
        itemAt(after, j),
      ]);
    })
    .filter((cell) => cell.some(({ uv }) => itemAt(uv, 1) < 1));
};

// The boxes of longitudes and latitudes of the lines measured so far, west, south, east and north.
/** @type {WeakMap<ReadonlyArray<LonLatZ>, [number, number, number, number]>} */
const LINE_BOXES = new WeakMap();

/**
 * The box of longitudes and latitudes round a line, measured once per line.
 * @param {ReadonlyArray<LonLatZ>} coords - the line
 * @returns {[number, number, number, number]} west, south, east and north
 */
const lineBox = (coords) =>
  memo(LINE_BOXES, coords, () => {
    const [lons, lats] = [coords.map((point) => point[0]), coords.map((point) => point[1])];
    /** @type {[number, number, number, number]} */
    const box = [Math.min(...lons), Math.min(...lats), Math.max(...lons), Math.max(...lats)];
    return box;
  });

/**
 * Whether a point lies within a reach of a line's box, so some vertex of the line may lie within the reach.
 * @param {ReadonlyArray<LonLatZ>} coords - the line
 * @param {LonLatZ} at - the point
 * @param {number} reach - metres
 * @returns {boolean} true where the box comes within the reach
 */
const boxReaches = (coords, at, reach) => {
  const [west, south, east, north] = lineBox(coords);
  const lat = reach / METRES_PER_DEGREE;
  const lon = reach / metresPerLonAt(at[1]);
  return at[0] >= west - lon && at[0] <= east + lon && at[1] >= south - lat && at[1] <= north + lat;
};

/**
 * The runs of consecutive vertices that are near.
 * @param {readonly boolean[]} isNear - whether each vertex is near
 * @returns {number[][]} each run's vertices
 */
const runsOf = (isNear) => {
  /** @type {number[][]} */
  const stretches = [];
  for (const [k, near] of isNear.entries()) {
    const goesOn = near && k > 0 && itemAt(isNear, k - 1);
    if (goesOn) {
      itemAt(stretches, -1).push(k);
    } else if (near) {
      stretches.push([k]);
    } else if (!near) {
      // A vertex beyond the reach ends any run.
    } else {
      throw new Error("unreachable: a vertex is near or not");
    }
  }
  return stretches;
};

/**
 * The runs of consecutive vertices of a line within a reach of a point.
 * @param {readonly LonLatZ[]} coords - the line
 * @param {LonLatZ} at - the point
 * @param {number} reach - metres
 * @returns {number[][]} each run's vertices
 */
const runsNear = (coords, at, reach) => {
  // A line whose box lies beyond the reach has no vertex within it, which spares measuring each of its many vertices.
  const reaches = boxReaches(coords, at, reach);
  if (!reaches) {
    return [];
  } else if (reaches) {
    return runsOf(coords.map((point) => distanceBetween(at, point) <= reach));
  } else {
    throw new Error("unreachable: the box of a line comes within the reach or not");
  }
};

/**
 * The stretches of a drawn line within the fade distance of the guest, each a run of two or more consecutive vertices.
 * @param {DrawnLine} line - the drawn line
 * @param {LonLatZ} at - the guest
 * @returns {number[][]} the stretches' vertices
 */
const stretchesNear = (line, at) => runsNear(line.coords, at, CORDUROY.toM).filter((rows) => rows.length > 1);

/**
 * The stretches of the drawn lines near the guest, each with its line and vertices, and the index of their surface segments.
 * @param {readonly DrawnLine[]} lines - the drawn lines, the guest's own first
 * @param {LonLatZ} at - the guest
 * @returns {{near: {line: DrawnLine, rows: number[]}[], index: StripIndex}} the stretches and the index
 */
const bandsNear = (lines, at) => {
  const near = lines.flatMap((line) => stretchesNear(line, at).map((rows) => ({ line, rows })));
  const bands = near.map(({ line, rows }) => ({
    coords: rows.map((k) => itemAt(line.coords, k)),
    width: rows.map((k) => itemAt(line.width, k)),
  }));
  return { near, index: stripIndex(bands, at) };
};

/**
 * The corners of the snow lip on one side of a drawn line at a vertex, from the piste's edge over the crest to its outer foot: the texture across it from opaque to clear, and down it the lip's strength, fading with the distance from the guest, at the line's ends and inside any other run.
 * @param {DrawnLine} line - the drawn line
 * @param {number} vertex - the vertex
 * @param {{at: LonLatZ, side: -1 | 1, order: number, index: StripIndex, snow: (point: LonLatZ) => number}} around - the guest on the snow, left or right, the stretch's place in the list, the runs' surface segments near the guest and the height of the snow as drawn
 * @returns {{xyz: number[], uv: number[]}[]} the edge, the crest and the outer foot
 */
const lipRow = (line, vertex, { at, side, order, index, snow }) => {
  const edge = itemAt(edgesAt(line, vertex), (side + 1) / 2);
  const heading = bisector(line.coords, vertex);
  const isEnd = isEndOf(line, vertex);
  return LIP_ROWS.map(({ out, rise, u }) => {
    const point = sideways({ at: edge, heading }, side * out, 0);
    const [east, north] = metresBetween(at, point);
    const lip = (/** @type {number} */ weight) => ({
      xyz: [east, north, snow(point) + CORDUROY.upM + weight * rise * LIP.riseM - at[2]],
      uv: [u, 1 - weight],
    });
    if (isEnd) {
      return lip(0);
    } else if (!isEnd) {
      const covered = coverBy(index, {
        x: east,
        y: north,
        by: (other) => other !== order,
      });
      return lip(shownWeight([east, north], covered));
    } else {
      throw unreachable(isEnd);
    }
  });
};

/**
 * The snow lips along both edges of every drawn line near the guest, in metres around it, each facet lit by its own upward normal; a facet faded out at every corner is left out.
 * @param {readonly DrawnLine[]} lines - the drawn lines
 * @param {{at: LonLatZ, snow: (point: LonLatZ) => number}} around - the guest on the snow and the height of the snow as drawn at a point
 * @returns {TexturedMesh} the mesh
 */
export const lipMesh = (lines, { at, snow }) => {
  const { near, index } = bandsNear(lines, at);
  const sides = /** @type {const} */ ([-1, 1]);
  const quads = near.flatMap(({ line, rows }, order) =>
    sides.flatMap((side) => {
      const grid = rows.map((k) => lipRow(line, k, { at, side, order, index, snow }));
      return grid
        .slice(1)
        .flatMap((after, r) =>
          [0, 1].map((j) => [
            itemAt(itemAt(grid, r), j),
            itemAt(itemAt(grid, r), j + 1),
            itemAt(after, j + 1),
            itemAt(after, j),
          ]),
        );
    }),
  );
  return texturedOf(
    quads
      .filter((quad) => quad.some(({ uv }) => itemAt(uv, 1) < 1))
      .flatMap((quad) => {
        const normal = unit(
          cross(
            plus(itemAt(quad, 1).xyz, itemAt(quad, 0).xyz, -1),
            plus(itemAt(quad, -1).xyz, itemAt(quad, 0).xyz, -1),
          ),
        );
        const up = plus([0, 0, 0], normal, Math.sign(itemAt(normal, 2)));
        const corners = quad.map(({ xyz, uv }) => ({
          point: xyz,
          normal: up,
          uv,
        }));
        return fanTriangles(corners);
      }),
  );
};

/**
 * The corduroy near the guest: every drawn line within the fade distance as a grid of cells on the snow as drawn, in metres around the guest, its texture's row its strength under the sun; where runs overlap the one earlier in the list shows its pattern, so the guest's own run goes first.
 * @param {readonly DrawnLine[]} lines - the drawn lines, the guest's own first
 * @param {{at: LonLatZ, snow: (point: LonLatZ) => number, sun: ReadonlyArray<number>}} around - the guest on the snow, the height of the snow as drawn at a point and the unit direction towards the sun, east, north and up
 * @returns {TexturedMesh} the mesh
 */
export const corduroyMesh = (lines, { at, snow, sun }) => {
  const { near, index } = bandsNear(lines, at);
  return texturedOf(
    near.flatMap(({ line, rows }, order) =>
      cordCells(line, rows, { at, order, index, snow, sun }).flatMap((cell) => fanTriangles(cell)),
    ),
  );
};

/**
 * A piste ribbon as the scene draws it, flat across at its line's height: its line, half its drawn width and its box of longitudes and latitudes grown by that half width.
 * @typedef {{coords: ReadonlyArray<LonLatZ>, half: number, box: [number, number, number, number]}} Ribbon
 */

/**
 * The ribbon of a slope's line drawn at a width.
 * @param {readonly LonLatZ[]} coords - the line, two or more points
 * @param {number} width - the drawn width, m
 * @returns {Ribbon} the ribbon
 */
export const ribbonOf = (coords, width) => {
  const half = width / 2;
  const lons = coords.map(([lon]) => lon);
  const lats = coords.map(([, lat]) => lat);
  const north = Math.max(...lats);
  const dLat = half / METRES_PER_DEGREE;
  const dLon = half / metresPerLonAt(Math.max(Math.abs(north), Math.abs(Math.min(...lats))));
  return {
    coords,
    half,
    box: [Math.min(...lons) - dLon, Math.min(...lats) - dLat, Math.max(...lons) + dLon, north + dLat],
  };
};

/**
 * The height a ribbon is drawn at over a point inside its box: its segment's height where a segment's band holds the point, else its nearest vertex's where a round joint or cap holds it.
 * @param {Ribbon} ribbon - the ribbon
 * @param {readonly number[]} at - [lon, lat, …]
 * @returns {number[]} the heights, none where the ribbon leaves the point bare
 */
const heightsOver = ({ coords, half }, at) => {
  const offsets = coords.map((point) => metresBetween(at, point));
  const onSegments = offsets.slice(1).flatMap(([x1, y1], k) => {
    const [x0, y0] = itemAt(offsets, k);
    const [dx, dy] = [x1 - x0, y1 - y0];
    const t = nearestShare({ x0, y0, dx, dy });
    const z0 = itemAt(coords, k)[2];
    const isOn = t >= 0 && t <= 1 && Math.hypot(x0 + t * dx, y0 + t * dy) <= half;
    return [z0 + t * (itemAt(coords, k + 1)[2] - z0)].filter(() => isOn);
  });
  if (onSegments.length > 0) {
    return onSegments;
  } else if (onSegments.length === 0) {
    return offsets
      .map(([x, y], k) => ({
        distance: Math.hypot(x, y),
        z: itemAt(coords, k)[2],
      }))
      .filter(({ distance }) => distance <= half)
      .toSorted((first, second) => first.distance - second.distance)
      .slice(0, 1)
      .map(({ z }) => z);
  } else {
    throw new Error("unreachable: a segment's band holds the point or none does");
  }
};

/**
 * The highest line height of the ribbons drawn over a point, so whatever stands there stands on the uppermost of overlapping runs.
 * @param {readonly Ribbon[]} ribbons - the ribbons
 * @param {readonly number[]} at - [lon, lat, …]
 * @returns {number} metres, -Infinity where no ribbon covers the point
 */
export const ribbonTop = (ribbons, at) => {
  const [lon, lat] = [itemAt(at, 0), itemAt(at, 1)];
  const near = ribbons.filter(({ box }) => {
    const [west, south, east, north] = box;
    return lon >= west && lon <= east && lat >= south && lat <= north;
  });
  return Math.max(...near.flatMap((ribbon) => heightsOver(ribbon, at)));
};

/**
 * The room a station takes, which a camera keeps out of: its point on the ground, how far it reaches across the ground from it and how high its roof stands above it, m, and the box its station fills: its heading, and its extent across to the right of and along its line from its point, m, and from its lowest to its highest height, m above sea level.
 * @typedef {{at: LonLatZ, reach: number, top: number, heading: number, box: {x: [number, number], y: [number, number], z: [number, number]}}} Room
 */

// CHOICE the chase camera: one a station would hide its subject from stands this far short of the station's box on its sight line, m.
const SIGHT_WALL_M = 0.5;

/**
 * The span of a sight line's share inside one slab of a box, along one axis: empty for a line running along the slab outside it, the whole line inside it.
 * @param {number} start - the line's start along the axis
 * @param {number} step - how far the line moves along it from its start to its end
 * @param {readonly [number, number]} slab - the slab's lowest and highest value
 * @returns {[number, number]} the shares where the line enters and leaves the slab
 */
const slabSpan = (start, step, [low, high]) => {
  const moves = step !== 0;
  const inside = start >= low && start <= high;
  if (moves) {
    const [a, b] = [(low - start) / step, (high - start) / step];
    return [Math.min(a, b), Math.max(a, b)];
  } else if (!moves && inside) {
    return [-Infinity, Infinity];
  } else if (!moves && !inside) {
    return [Infinity, -Infinity];
  } else {
    throw new Error("unreachable: a line moves along an axis, or runs inside or outside its slab");
  }
};

/**
 * Where a sight line from a subject first enters a station's box, as a share of the way to its end; never for a line that misses it or starts inside it.
 * @param {Room} room - the station's room
 * @param {{subject: LonLatZ, camera: LonLatZ}} sight - the line's start and end
 * @returns {number} the share, Infinity where the line never enters the box
 */
const entryShare = ({ at, heading, box }, { subject, camera }) => {
  const angle = heading * RAD_PER_DEG;
  const local = (/** @type {LonLatZ} */ point) => {
    const [east, north] = metresBetween(at, point);
    return [
      east * Math.cos(angle) - north * Math.sin(angle),
      east * Math.sin(angle) + north * Math.cos(angle),
      point[2],
    ];
  };
  const [from, to] = [local(subject), local(camera)];
  const spans = [box.x, box.y, box.z].map((slab, axis) =>
    slabSpan(itemAt(from, axis), itemAt(to, axis) - itemAt(from, axis), slab),
  );
  const enters = Math.max(...spans.map(([enter]) => enter));
  const leaves = Math.min(...spans.map(([, leave]) => leave));
  const isHit = enters > 0 && enters < leaves;
  if (isHit) {
    return enters;
  } else if (!isHit) {
    return Infinity;
  } else {
    throw unreachable(isHit);
  }
};

/**
 * Where a chase camera stands so that no station hides its subject: on the sight line from the subject to the camera, just short of the first station's box the line enters, never nearer the subject than the camera comes by its zoom; a station the subject stands in hides nothing.
 * @param {readonly Room[]} rooms - the stations' rooms
 * @param {{subject: LonLatZ, camera: LonLatZ, nearest: number}} sight - the subject, the camera's place without a station in the way and the camera's nearest distance, m
 * @returns {LonLatZ} the camera's place
 */
export const clearSight = (rooms, { subject, camera, nearest }) => {
  const length = Math.hypot(...metresBetween(subject, camera), camera[2] - subject[2]);
  const share = Math.max(
    Math.min(1, ...rooms.map((room) => entryShare(room, { subject, camera }) - SIGHT_WALL_M / length)),
    Math.min(1, nearest / length),
  );
  return [
    subject[0] + share * (camera[0] - subject[0]),
    subject[1] + share * (camera[1] - subject[1]),
    subject[2] + share * (camera[2] - subject[2]),
  ];
};

/**
 * A lift's station: its key, its lift's name, its point on the ground at the line's end, its heading along the line, its lift's type and gauge, its plan and its hood's plan, none without a hood, how far its protected box reaches, how far its carriers hang below the rope, the rope's height there and its rise per metre along the line out of the station over the plan, how far along the line its hood's round pillar stands, where the planner's carriers start to change speed, m, and its rope's line speed, m/s.
 * @typedef {{key: string, name: string, at: LonLatZ, heading: number, type: import("./planner.mjs").LiftType, gauge: number, plan: import("./protocol.mjs").StationPlan, hood: import("./protocol.mjs").StationPlan | null, box: number, hang: number, rope: number, ropeSlope: number, pillar: number, speed: number}} Station
 */

/**
 * A point of a station's plan: across to the right of its line and along it from its rope's end, on the ground at the station.
 * @param {{at: LonLatZ, heading: number}} station - the station's point and heading
 * @param {{x: number, y: number}} plan - metres across and along
 * @returns {LonLatZ} the point
 */
export const stationPoint = ({ at, heading }, { x, y }) =>
  sideways(
    {
      at: sideways({ at, heading: heading - QUARTER_TURN_DEG }, y, 0),
      heading,
    },
    x,
    0,
  );

/**
 * The feet of a lattice tower's four legs, where its footings stand, splayed out as far as its body as tall as the planner's tower splays them.
 * @param {{foot: LonLatZ, heading: number}} tower - its foot and heading
 * @param {number} height - the planner's height of the tower, m
 * @returns {LonLatZ[]} the feet
 */
export const latticeFeetOf = ({ foot, heading }, height) => {
  const { feet } = latticeBodyOf(height - LATTICE_DROP_M);
  return [-1, 1].flatMap((x) => [-1, 1].map((y) => stationPoint({ at: foot, heading }, { x: x * feet, y: y * feet })));
};

/**
 * The pads round a lattice tower's four footings, owner rule: each from the snow under its leg up to a fixed depth below the footings' level top.
 * @param {{foot: LonLatZ, heading: number, planned: number}} tower - the drawn tower, its foot at its footings' level top, and the planner's height of it, m
 * @param {(at: LonLatZ) => number} snow - the snow's height as drawn at a point
 * @returns {{at: LonLatZ, tall: number}[]} each pad's foot on the snow and its height, m
 */
export const footingPadsOf = (tower, snow) =>
  latticeFeetOf(tower, tower.planned).map((at) => {
    const ground = snow(at);
    return { at: /** @type {LonLatZ} */ ([at[0], at[1], ground]), tall: tower.foot[2] - PAD_M.belowTop - ground };
  });

/**
 * The level top of a tower's concrete, where its steel starts and which the snow never moves: its type's plinth height above the snow under the tower's middle, level with the snow where its type shows no plinth, or, under a lattice tower's four footings, above the highest snow under its legs' feet, so every leg stands clear of the snow; the planner's head keeps its height.
 * @param {Pylon} pylon - the tower, its foot at the planner's ground
 * @param {(at: LonLatZ) => number} snow - the snow's height as drawn at a point
 * @returns {number} the top's height, m
 */
export const plinthTopOf = (pylon, snow) => {
  const { tower, plinth } = lookup(LIFT_LOOK, pylon.drawnAs, "lift type");
  switch (tower) {
    case "column": {
      return snow(pylon.foot) + plinth;
    }
    case "lattice": {
      return Math.max(...latticeFeetOf(pylon, pylon.height).map((at) => snow(at))) + plinth;
    }
    default: {
      throw unreachable(tower);
    }
  }
};

/**
 * A lift's rope as its carriers run it, with its pylons' distances along it; the planner's line already ends at its stations moved clear of every other.
 * @param {Lift} lift - the state's lift
 * @param {import("./protocol.mjs").SkiRope} rope - its rope
 * @returns {import("./protocol.mjs").SkiRope & {pylon_along: number[]}} the rope, with its pylons' distances along it
 */
const dockedRope = (lift, rope) => ({ ...rope, pylon_along: lift.pylon_along });

/**
 * A lift on its rope as the simulator rides it, drawn with its type's gauge, widened on a lift with towers until its type's widest carrier passes their columns clear; a chairlift's chairs and a surface lift's hangers carry one of the carrier sizes the state names for it, anything else is a broken contract.
 * @param {Lift} lift - the state's lift
 * @param {import("./protocol.mjs").SkiRope} rope - its rope
 * @returns {SkiLift} the lift
 */
const sizedLift = (lift, rope) => {
  const isSized = lift.person_sizes.length === 0 || lift.person_sizes.includes(rope.persons);
  const towered = lift.pylons.length > 0;
  if (isSized && towered) {
    return {
      ...lift,
      ...dockedRope(lift, rope),
      gauge: towerGauge(lift.type, lift.stats.gauge),
    };
  } else if (isSized && !towered) {
    return { ...lift, ...dockedRope(lift, rope), gauge: lift.stats.gauge };
  } else if (!isSized) {
    throw new Error(
      `the ${lift.type} ${lift.id} carries ${String(rope.persons)} per carrier, no carrier size of ${lift.person_sizes.join(", ")}`,
    );
  } else {
    throw new Error("unreachable: a lift carries one of its carrier sizes or not, with towers or none");
  }
};

/**
 * A lift on its rope as the simulator rides it, by sizedLift, whose hooded stations hold its ropes and carriers: a hood's plan must reach its type's widest carrier outside each rope, a chairlift's or gondola's the 8-seat chair, and its clearance beyond, else the planner's plan breaks the contract.
 * @param {Lift} lift - the state's lift
 * @param {import("./protocol.mjs").SkiRope} rope - its rope
 * @returns {SkiLift} the lift
 */
export const skiLift = (lift, rope) => {
  const ridden = sizedLift(lift, rope);
  const isHooded = isHoodedType(ridden.type);
  if (!isHooded) {
    return ridden;
  } else if (isHooded) {
    const { half } = present(ridden.hood, "a hooded lift's hood");
    const needs = housedHalf(ridden.type, ridden.gauge);
    const holds = half >= needs;
    if (holds) {
      return ridden;
    } else if (!holds) {
      throw new Error(
        `the ${ridden.type} ${ridden.id}'s hood plan is ${String(half)} m wide either side of its line, narrower than the ${String(needs)} m its ropes and widest carriers need`,
      );
    } else {
      throw unreachable(holds);
    }
  } else {
    throw new Error("unreachable: a lift's stations are hoods that hold its carriers or not");
  }
};

/**
 * A lift's lane, where no tree stands: the strip along its straight line from station to station as wide as its carriers, half its gauge and a carrier's half width either side of the line, and the planner's clearance of its type beyond them either side, so no carrier or rope passes through a crown.
 * @param {SkiLift} lift - the lift as the simulator rides it
 * @returns {import("./landscape.mjs").Lane} its lane
 */
export const laneOf = (lift) => ({
  line: [itemAt(lift.cable, 0), itemAt(lift.cable, -1)].map(([lon, lat]) => /** @type {const} */ ([lon, lat])),
  half: lift.gauge / 2 + carrierHalf(lift.type, lift.persons) + lift.clearance,
});

/**
 * A slope's belt as strips along its line, each segment's strip half the wider of its two ends' widths either side of it, so the strips hold the piste's whole width.
 * @param {Pick<Slope, "coords" | "width">} slope - the slope
 * @returns {import("./landscape.mjs").Lane[]} its belt's strips
 */
export const beltOf = (slope) =>
  slope.coords.slice(0, -1).map(([lon0, lat0], k) => {
    const [lon1, lat1] = itemAt(slope.coords, k + 1);
    return {
      line: [/** @type {const} */ ([lon0, lat0]), /** @type {const} */ ([lon1, lat1])],
      half: Math.max(itemAt(slope.width, k), itemAt(slope.width, k + 1)) / 2,
    };
  });

/**
 * One stage of a carrier's way up a lift's line, its speed changing uniformly in time from its start to its end: where it starts, m from the bottom station, when a carrier reaches it, s after it left the bottom, its length, m, how long it takes, s, and its speeds at its start and its end, m/s.
 * @typedef {{s0: number, t0: number, length: number, time: number, from: number, to: number}} Stage
 */
/**
 * A lift's carrier motion up its line: its stages, bottom first, and the time from the bottom station to the top, s.
 * @typedef {{stages: Stage[], up: number}} Motion
 */

// The motion of each lift the simulator rides, made on its first carrier.
/** @type {WeakMap<SkiLift, Motion>} */
const MOTIONS = new WeakMap();

/**
 * The planner's carrier motion up a lift's line: at its station speed from the bottom station's line end to where its speed change starts, changing uniformly to the line speed up to where that ends, at the line speed up the line and the same back down into the top station; a stage of no length, as on a lift whose carriers never detach, is none.
 * @param {SkiLift} lift - the lift
 * @returns {Motion} its motion
 */
const motionOf = (lift) =>
  memo(MOTIONS, lift, () => {
    const length = itemAt(lift.along, -1);
    const [from, to] = lift.speed_change;
    const knots = [
      { s: 0, v: lift.station_speed },
      { s: from, v: lift.station_speed },
      { s: to, v: lift.speed },
      { s: length - to, v: lift.speed },
      { s: length - from, v: lift.station_speed },
      { s: length, v: lift.station_speed },
    ];
    const pieces = knots
      .slice(1)
      .map((knot, k) => {
        const start = itemAt(knots, k);
        const stretch = knot.s - start.s;
        return {
          s0: start.s,
          length: stretch,
          time: (2 * stretch) / (start.v + knot.v),
          from: start.v,
          to: knot.v,
        };
      })
      .filter((piece) => piece.length > 0);
    const starts = pieces.reduce(
      (/** @type {number[]} */ times, piece) => [...times, itemAt(times, -1) + piece.time],
      [0],
    );
    return {
      stages: pieces.map((piece, k) => ({ ...piece, t0: itemAt(starts, k) })),
      up: itemAt(starts, -1),
    };
  });

/**
 * How long a carrier takes from the bottom station to the top.
 * @param {SkiLift} lift - the lift
 * @returns {number} seconds
 */
const upTime = (lift) => motionOf(lift).up;

/**
 * How far up the line a carrier is a time after it left the bottom station, by the planner's motion; held at the stations before and after.
 * @param {SkiLift} lift - the lift
 * @param {number} t - seconds since it left the bottom
 * @returns {number} metres from the bottom station
 */
const alongUp = (lift, t) => {
  const { stages, up } = motionOf(lift);
  const clamped = Math.min(Math.max(t, 0), up);
  const stage = itemAt(
    stages.filter((candidate) => candidate.t0 <= clamped),
    -1,
  );
  const tau = clamped - stage.t0;
  return stage.s0 + stage.from * tau + ((stage.to - stage.from) * tau * tau) / (2 * stage.time);
};

/**
 * How long a carrier takes from the bottom station to a point of the line, the inverse of alongUp.
 * @param {SkiLift} lift - the lift
 * @param {number} s - metres from the bottom station
 * @returns {number} seconds
 */
const timeUp = (lift, s) => {
  const stage = itemAt(
    motionOf(lift).stages.filter((candidate) => candidate.s0 <= s),
    -1,
  );
  const into = Math.min(s - stage.s0, stage.length);
  const gain = (stage.to - stage.from) / stage.time;
  return stage.t0 + (2 * into) / (stage.from + Math.sqrt(Math.max(stage.from ** 2 + 2 * gain * into, 0)));
};

/**
 * The circulating carriers of a lift as a loop: up the line on one rope and down it on the other, one carrier leaving the bottom station every headway the planner gives, so on the line they run exactly its carrier spacing apart and those slowed in a housing bunch there.
 * @param {SkiLift} lift - the lift
 * @param {number} headway - the planner's time between two carriers, s
 * @returns {{period: number, gap: number, up: number}} the loop's period, the time between two carriers and the time up the line, s
 */
const loopOf = (lift, headway) => {
  const up = upTime(lift);
  return { period: 2 * up, gap: headway, up };
};

/**
 * The carriers on a loop at a time whose times into the loop lie within a window: carrier j leaves the bottom station at j gaps and is on its loop from then until it is back there, the clock less j gaps into it.
 * @param {{period: number, gap: number}} loop - the loop
 * @param {number} clock - simulated seconds
 * @param {{first: number, last: number}} window - the least and the most time into the loop, s
 * @returns {number[]} the carriers' numbers j
 */
const onLoop = (loop, clock, { first, last }) => {
  const low = Math.max(Math.ceil((clock - last) / loop.gap), Math.floor((clock - loop.period) / loop.gap) + 1);
  const high = Math.min(Math.floor((clock - first) / loop.gap), Math.floor(clock / loop.gap));
  return Array.from({ length: Math.max(high - low + 1, 0) }, (_unused, k) => low + k);
};

/**
 * Where a circulating carrier is at a time of its loop: along the line and on which strand, right of the line uphill; it comes down the line as it went up, since it slows alike at both ends.
 * @param {SkiLift} lift - the lift
 * @param {{up: number, period: number}} loop - its loop
 * @param {number} tau - seconds into the loop
 * @returns {CarrierPlace} the place
 */
const placeOnLoop = (lift, { up, period }, tau) => {
  if (tau < up) {
    return { s: alongUp(lift, tau), strand: 1 };
  } else if (tau >= up) {
    return { s: alongUp(lift, period - tau), strand: -1 };
  } else {
    throw new Error("unreachable: a carrier is on its uphill or its downhill rope");
  }
};

/**
 * The time a shuttle's cabin stands in each station; a shuttle without one is a broken contract.
 * @param {SkiLift} lift - the shuttle
 * @returns {number} seconds
 */
const dwellOf = (lift) => present(lift.dwell, "a shuttle's dwell");

/**
 * Where a shuttle's first cabin is at a time of its round, from the bottom station: standing there for the dwell, up the line, standing in the top station for the dwell and down again; the other cabin is where this one is not.
 * @param {SkiLift} lift - the shuttle
 * @param {number} clock - simulated seconds
 * @returns {number} metres from the bottom station
 */
const shuttleAt = (lift, clock) => {
  const [dwell, up] = [dwellOf(lift), upTime(lift)];
  const tau = clock % (2 * (dwell + up));
  return alongUp(lift, Math.min(Math.max(tau - dwell, 0), up) - Math.max(tau - (2 * dwell + up), 0));
};

/**
 * Where every carrier of a lift is at a time: circulating carriers on their loop, or the two cabins of a shuttle, one up while the other comes down, each standing in its station for the dwell.
 * @param {SkiLift} lift - the lift
 * @param {number} clock - simulated seconds
 * @returns {CarrierPlace[]} the places
 */
export const carrierPlaces = (lift, clock) => {
  const { headway } = lift;
  if (headway === null) {
    const s = shuttleAt(lift, clock);
    return [
      { s, strand: 1 },
      { s: itemAt(lift.along, -1) - s, strand: -1 },
    ];
  } else if (typeof headway === "number") {
    const loop = loopOf(lift, headway);
    return onLoop(loop, clock, { first: 0, last: loop.period }).map((j) =>
      placeOnLoop(lift, loop, clock - j * loop.gap),
    );
  } else {
    throw unreachable(headway);
  }
};

/**
 * The stretches of a lift's rope within a reach of a point, each from and to metres along it: every run of rope points within the reach, with the segments either side of it.
 * @param {SkiLift} lift - the lift
 * @param {LonLatZ} at - the point
 * @param {number} reach - metres
 * @returns {{from: number, to: number}[]} the stretches
 */
const ropeNear = (lift, at, reach) =>
  runsNear(lift.cable, at, reach).map((rows) => ({
    from: itemAt(lift.along, Math.max(itemAt(rows, 0) - 1, 0)),
    to: itemAt(lift.along, Math.min(itemAt(rows, -1) + 1, lift.along.length - 1)),
  }));

/**
 * Where the carriers of a lift near a point are at a time: of circulating carriers only those on the stretches of rope within the reach, each where carrierPlaces puts it, so the work is that of the carriers in reach, never of all of them; both cabins of a shuttle.
 * @param {SkiLift} lift - the lift
 * @param {number} clock - simulated seconds
 * @param {{at: LonLatZ, reach: number}} near - the point and the reach, m
 * @returns {CarrierPlace[]} the places
 */
export const carrierPlacesNear = (lift, clock, { at, reach }) => {
  const { headway } = lift;
  if (headway === null) {
    return carrierPlaces(lift, clock);
  } else if (typeof headway === "number") {
    const loop = loopOf(lift, headway);
    // A carrier passes a stretch uphill within one window of its loop and downhill within another.
    const windows = ropeNear(lift, at, reach).flatMap(({ from, to }) => [
      { first: timeUp(lift, from), last: timeUp(lift, to) },
      {
        first: loop.period - timeUp(lift, to),
        last: loop.period - timeUp(lift, from),
      },
    ]);
    const numbers = new Set(windows.flatMap((window) => onLoop(loop, clock, window)));
    return [...numbers].map((j) => placeOnLoop(lift, loop, clock - j * loop.gap));
  } else {
    throw unreachable(headway);
  }
};

/**
 * How steeply a lift's rope climbs along its line at a distance, degrees: over the planner's cable a head's slope span either side, within the line.
 * @param {SkiLift} lift - the lift
 * @param {number} s - metres from the bottom station
 * @returns {number} degrees, negative where it falls
 */
const ropeClimbAt = (lift, s) => {
  const length = itemAt(lift.along, -1);
  const [a, b] = [Math.max(s - HEAD_SLOPE_M, 0), Math.min(s + HEAD_SLOPE_M, length)];
  const rise = pointAt(lift.cable, lift.along, b).at[2] - pointAt(lift.cable, lift.along, a).at[2];
  return Math.atan2(rise, b - a) / RAD_PER_DEG;
};

/**
 * A carrier's 3D point and heading on its strand, and how steeply its rope climbs along its heading there, which its grip follows: a chair, cabin or T-bar hanging below its rope; uphill it travels along the line, downhill against it.
 * @param {SkiLift} lift - the lift
 * @param {CarrierPlace} place - where the carrier is
 * @returns {Carrier} the carrier
 */
export const carrierAt = (lift, { s, strand }) => {
  const where = pointAt(lift.cable, lift.along, s);
  return {
    at: sideways(where, (strand * lift.gauge) / 2, -hangOf(lift)),
    heading: where.heading + ((1 - strand) / 2) * DEGREES_PER_HALF_TURN,
    pitch: strand * ropeClimbAt(lift, s),
    type: lift.type,
    persons: lift.persons,
    hang: hangOf(lift),
  };
};

/**
 * The two stations of a lift on the ground at its ends, facing along its line.
 * @param {SkiLift} lift - the lift
 * @returns {Station[]} its bottom and top station
 */
export const stationsOf = (lift) =>
  [0, itemAt(lift.along, -1)].map((s, end) => {
    const where = pointAt(lift.cable, lift.along, s);
    // The top station faces back down the line; the planner's line ends where each station stands clear of every other.
    const heading = where.heading + end * DEGREES_PER_HALF_TURN;
    const [lon, lat] = where.at;
    const rope = itemAt(lift.cable, -end)[2];
    // The rope's slope out of the station, read across its plan along the line.
    const run = Math.min(lift.plan.front, itemAt(lift.along, -1) / 2);
    const out = pointAt(lift.cable, lift.along, s + (1 - 2 * end) * run).at[2];
    return {
      key: `${lift.id}-${String(end)}`,
      name: lift.name,
      at: /** @type {LonLatZ} */ ([lon, lat, itemAt(lift.ground, -end)]),
      heading,
      type: lift.type,
      gauge: lift.gauge,
      plan: lift.plan,
      hood: lift.hood,
      box: itemAt(lift.boxes, end),
      hang: hangOf(lift),
      rope,
      ropeSlope: (out - rope) / run,
      pillar: lift.speed_change[0],
      speed: lift.speed,
    };
  });

/**
 * A station's protected box in plan, where nothing else stands: its plan from its back behind the line's end to the farther of its front and the reach of its box along the line, as wide as its plan, its corners round it, lon and lat.
 * @param {Pick<Station, "at" | "heading" | "plan" | "box">} station - the station
 * @returns {[number, number][]} the corners
 */
export const stationBox = ({ at, heading, plan, box }) =>
  [
    [-plan.back, -plan.half],
    [-plan.back, plan.half],
    [Math.max(plan.front, box), plan.half],
    [Math.max(plan.front, box), -plan.half],
  ].map(([along, across]) => {
    // Along the line is a quarter turn left of the right of its heading.
    const ahead = sideways({ at, heading: heading - QUARTER_TURN_DEG }, Number(along), 0);
    const [lon, lat] = sideways({ at: ahead, heading }, Number(across), 0);
    return /** @type {[number, number]} */ ([lon, lat]);
  });

/**
 * Which way a bull wheel faces at a time: it turns with its rope, its rim at a radius moving at the line speed, counter-clockwise seen from above, so the uphill rope, on the right seen from the bottom station, leaves the bottom up the line and arrives at the top; it stands still while the simulation is paused, as the clock does.
 * @param {{heading: number, speed: number}} station - the station's heading and its rope's line speed, m/s
 * @param {{rim: number, clock: number}} turn - the wheel's drawn rim radius, m, and the time, simulated seconds
 * @returns {number} the wheel's heading, degrees
 */
export const wheelHeadingAt = ({ heading, speed }, { rim, clock }) => heading - ((speed / rim) * clock) / RAD_PER_DEG;

/**
 * How a raised hood stands over the snow at its scale: its underside just under the rope's level run through the station, fixed to the rope, so the rope runs inside it and the carriers hang below; its concrete pillar under its body from the snow, and its round pillar at its exit side from its plinth's top, each up to its underside.
 * @param {Station} station - the station
 * @param {(at: LonLatZ) => number} snow - the snow's height at a point
 * @returns {{scale: number, floor: number, height: number, pillar: {at: LonLatZ, length: number}, column: {at: LonLatZ, length: number}}} its scale, its underside and height, m, and each pillar's foot and length
 */
export const housingFit = (station, snow) => {
  const onSnow = (/** @type {{x: number, y: number}} */ { x, y }) => {
    const [lon, lat] = stationPoint(station, { x, y });
    return /** @type {LonLatZ} */ ([lon, lat, snow([lon, lat, station.at[2]])]);
  };
  const scale = hoodScale(lookup(LIFT_LOOK, station.type, "lift type").station);
  const floor = station.rope - scale * HOOD.belowRope;
  // The concrete pillar stands under the body just ahead of the line's end, the round one where the planner's carriers start to change speed, on its plinth's level top a fixed height above the snow inside the station (owner rule).
  const pillar = onSnow({ x: 0, y: scale * HOOD.pillar.ahead });
  const [lon, lat, ground] = onSnow({ x: 0, y: station.pillar });
  const column = /** @type {LonLatZ} */ ([lon, lat, ground + HOOD.plinth]);
  return {
    scale,
    floor,
    height: scale * HOOD.tall,
    pillar: { at: pillar, length: floor - pillar[2] },
    column: { at: column, length: floor - column[2] },
  };
};

/**
 * A guest's ride: its lift, whether it rides down, the strand its carrier travels on, and when that carrier leaves the station it boards at, simulated seconds.
 * @typedef {{lift: SkiLift, down: boolean, strand: number, departs: number}} Ride
 */
/**
 * How the guest stands: on its skis, seated on its chair, or on its boots holding its skis upright beside it.
 * @typedef {"skis" | "seated" | "carrying"} GuestPose
 */

/**
 * How the guest stands at a time: on its skis while it skis, rides a surface lift or waits for its chair, seated once its chair has left, and on its boots holding its skis upright beside it from boarding a gondola or a tram, waiting in its station and riding in its cabin, until it steps off and skis again.
 * @param {{lift: {type: import("./planner.mjs").LiftType}, departs: number} | null} ride - the guest's ride, its lift's type and when its carrier leaves, null while it skis
 * @param {number} clock - the time, simulated seconds
 * @returns {GuestPose} the pose
 */
export const guestPose = (ride, clock) => {
  if (ride === null) {
    return "skis";
  } else if (ride !== null) {
    const { skis } = lookup(LIFT_LOOK, ride.lift.type, "lift type");
    switch (skis) {
      case "carried": {
        return "carrying";
      }
      case "worn": {
        const isSeated = clock >= ride.departs && ride.lift.type === "chairlift";
        if (isSeated) {
          return "seated";
        } else if (!isSeated) {
          return "skis";
        } else {
          throw unreachable(isSeated);
        }
      }
      default: {
        throw unreachable(skis);
      }
    }
  } else {
    throw unreachable(ride);
  }
};

/**
 * The ride of a guest boarding a lift at a time, travelling one way: the next carrier to leave its boarding station, the next circulating carrier through it or the shuttle's cabin standing there or docking next, on whichever track it docks, which leaves once its dwell is over.
 * @param {SkiLift} lift - the lift
 * @param {{down: boolean, clock: number, way: number, share: number}} boarding - whether the guest rides down, when it boards, simulated seconds, its strand, 1 up and -1 down, and its boarding station's share of the way round from the bottom
 * @returns {Ride} the ride
 */
const departure = (lift, { down, clock, way, share }) => {
  const { headway } = lift;
  if (headway === null) {
    // A cabin leaves each station at the end of every dwell, half a round apart: in the first half the first cabin leaves the bottom on the uphill track while the other leaves the top on the downhill one, in the second half they swap.
    const half = dwellOf(lift) + upTime(lift);
    const departs = clock + ((((dwellOf(lift) - clock) % half) + half) % half);
    return {
      lift,
      down,
      strand: way * (-1) ** Math.round((departs - dwellOf(lift)) / half),
      departs,
    };
  } else if (typeof headway === "number") {
    // A carrier passes the bottom at every multiple of the gap and the top half a loop later.
    const { gap, up } = loopOf(lift, headway);
    const offset = share * up;
    return {
      lift,
      down,
      strand: way,
      departs: clock + ((((offset - clock) % gap) + gap) % gap),
    };
  } else {
    throw unreachable(headway);
  }
};

/**
 * Board a lift at a time: the guest's carrier is the next to leave the station, on the uphill rope from the bottom or the downhill rope from the top, the whole way round from the bottom.
 * @param {SkiLift} lift - the lift
 * @param {{down: boolean, clock: number}} boarding - whether the guest rides down, and when it boards, simulated seconds
 * @returns {Ride} the ride
 */
export const boardAt = (lift, { down, clock }) => {
  if (down) {
    return departure(lift, { down, clock, way: -1, share: 1 });
  } else if (!down) {
    return departure(lift, { down, clock, way: 1, share: 0 });
  } else {
    throw unreachable(down);
  }
};

/**
 * Where a guest's carrier is at a time: standing in its station until it leaves, then along the line up or down on its strand.
 * @param {Ride} ride - the ride
 * @param {number} clock - simulated seconds
 * @returns {CarrierPlace} the place
 */
export const ridePlace = ({ lift, down, strand, departs }, clock) => {
  const up = alongUp(lift, clock - departs);
  if (down) {
    return { s: itemAt(lift.along, -1) - up, strand };
  } else if (!down) {
    return { s: up, strand };
  } else {
    throw unreachable(down);
  }
};

/**
 * Whether a guest's carrier has reached the station it rides to.
 * @param {Ride} ride - the ride
 * @param {number} clock - simulated seconds
 * @returns {boolean} true once it is there
 */
export const hasArrived = ({ lift, departs }, clock) => clock - departs >= upTime(lift);

/**
 * What a guest's ride counts down to and how long until it, simulated seconds: its carrier's departure while it waits, then its arrival at the other station.
 * @typedef {{to: "departure" | "arrival", seconds: number}} Countdown
 */

/**
 * The countdown of a ride at a time, by the carrier motion the carriers move by: until its carrier leaves the station, the next one through it or its tram cabin at the end of its dwell, then until it reaches the other station over the line left.
 * @param {Ride} ride - the ride
 * @param {number} clock - simulated seconds
 * @returns {Countdown} the countdown
 */
export const countdownOf = ({ lift, departs }, clock) => {
  const hasLeft = clock >= departs;
  if (hasLeft) {
    return { to: "arrival", seconds: departs + upTime(lift) - clock };
  } else if (!hasLeft) {
    return { to: "departure", seconds: departs - clock };
  } else {
    throw unreachable(hasLeft);
  }
};

/**
 * Where a guest's carrier holds it at a time and the way its ride carries it: the carrier's point and the line's bearing there, up the line on a ride up and down it on a ride down, whatever its type and whichever track its carrier runs on, a tram cabin's on either.
 * @param {Ride} ride - the ride
 * @param {number} clock - simulated seconds
 * @returns {Along} the carrier's point and the heading of travel
 */
export const riderAt = (ride, clock) => {
  const place = ridePlace(ride, clock);
  // Regression: a tram's guest faced its cabin's heading, back down the line on one track, and an alighting guest its arrival station's, back the way it came; the line's bearing points up the line, so a ride down turns it half round.
  return {
    at: carrierAt(ride.lift, place).at,
    heading: pointAt(ride.lift.cable, ride.lift.along, place.s).heading + Number(ride.down) * DEGREES_PER_HALF_TURN,
  };
};

/**
 * Where a guest alights from its ride: exactly where its carrier sets it down, the carrier's point as it arrives at its line's end in the station it rides to and lets the guest go, which the guest stands on the ground under, facing the way it rode, so stepping off never turns it.
 * @param {Ride} ride - the ride
 * @returns {Along} the drop point and the heading of travel
 */
export const alightingOf = (ride) => riderAt(ride, ride.departs + upTime(ride.lift));

/**
 * The compass heading a way sets off in.
 * @param {SkiWay} way - the way
 * @returns {number} degrees
 */
export const headingOf = (way) => pointAt(way.coords, cumulative(way.coords), 0).heading;

/**
 * A lift a guest may board near it: its way out of the station, whether the design allows that ride, the lift's own station and how far the guest is from it on the map, m.
 * @typedef {{way: SkiWay, allowed: boolean, at: LonLatZ, distance: number}} Boarding
 */

// CHOICE controls: at most this many lifts to board are offered at once, one per number key 1 to 9.
export const MOST_BOARDINGS = 9;

/**
 * The lifts a guest at a point may board: every ride up or down the design allows out of a station node, and the ride down of every lift it rides up only out of its top, whose node or own station lies within the reach, each at its own lift's station, where its line starts, which may stand moved along its line clear of the node's other stations.
 * @param {Readonly<Record<string, import("./protocol.mjs").SkiNode>>} nodes - the signs' nodes
 * @param {{at: LonLatZ, reach: number}} near - the guest and the planner's reach of a station, m
 * @returns {Boarding[]} the lifts
 */
export const boardingsNear = (nodes, { at, reach }) =>
  Object.values(nodes).flatMap((node) => {
    const toNode = distanceBetween(at, node.at);
    return (
      [
        ...node.ways.filter((way) => way.kind !== "slope").map((way) => ({ way, allowed: true })),
        ...node.against.map((way) => ({ way, allowed: false })),
      ]
        .map(({ way, allowed }) => {
          // Regression: every lift of a shared node showed the distance to the node, not to its own moved station.
          const station = itemAt(way.coords, 0);
          return {
            way,
            allowed,
            at: station,
            distance: distanceBetween(at, station),
          };
        })
        // A guest at a station moved along its line beyond the reach of the shared node still stands at its station.
        .filter(({ distance }) => Math.min(toNode, distance) <= reach)
    );
  });

/**
 * A tunnel a guest near one of its portals may pass through, which the design always allows: the tunnel, the portal the guest stands at, 0 the entry and 1 the exit, that portal and how far the guest is from it on the map, m.
 * @typedef {{tunnel: SkiTunnel, from: number, allowed: true, at: LonLatZ, distance: number}} Passage
 */
/**
 * What one numbered button offers a guest: a lift to board or a tunnel to pass through.
 * @typedef {Boarding | Passage} Offer
 */

/**
 * Offers closest first.
 * @param {readonly Offer[]} offers - the offers
 * @returns {Offer[]} the same offers, closest first
 */
const closestFirst = (offers) => offers.toSorted((first, second) => first.distance - second.distance);

/**
 * Everything a guest at a point may board or pass through, as a lift is boarded, at most one per number key: first what the design allows, every lift by boardingsNear and every tunnel whose portal lies within the reach, then the rides down of the lifts it rides up only, each group closest first.
 * @param {Pick<import("./protocol.mjs").SkiSigns, "nodes" | "tunnels" | "board_m">} signs - the signs' nodes, tunnels and the planner's reach of a station, m
 * @param {LonLatZ} at - the guest
 * @returns {Offer[]} the offers in the order of their numbers
 */
export const offersNear = (signs, at) => {
  /** @type {Offer[]} */
  const near = [
    ...boardingsNear(signs.nodes, { at, reach: signs.board_m }),
    ...signs.tunnels
      .flatMap((tunnel) =>
        tunnel.portals.map((portal, from) => ({
          tunnel,
          from,
          allowed: /** @type {const} */ (true),
          at: portal,
          distance: distanceBetween(at, portal),
        })),
      )
      .filter(({ distance }) => distance <= signs.board_m),
  ];
  return [
    ...closestFirst(near.filter((offer) => offer.allowed)),
    ...closestFirst(near.filter((offer) => !offer.allowed)),
  ].slice(0, MOST_BOARDINGS);
};

/**
 * Where a guest passing through a tunnel comes out: on the other portal, facing out of it along the run.
 * @param {Passage} passage - the tunnel and the portal the guest stands at
 * @returns {Along} the other portal and the heading out of it
 */
export const passedThrough = ({ tunnel, from }) => {
  const out = 1 - from;
  return {
    at: itemAt(tunnel.portals, out),
    heading: itemAt(tunnel.headings, out),
  };
};

// The half width of the widest run of each list of slope ways measured so far, m.
/** @type {WeakMap<ReadonlyArray<SkiWay>, number>} */
const HALF_WIDEST = new WeakMap();

/**
 * The run a guest skis now: the slope way whose line passes nearest the guest within its half width, the one it is on kept among equals; none off the pistes.
 * @param {readonly SkiWay[]} ways - every slope way
 * @param {LonLatZ} at - the guest
 * @returns {SkiWay | null} the way, null off the pistes
 */
export const runAt = (ways, at) => {
  const reach = memo(HALF_WIDEST, ways, () => Math.max(0, ...ways.map((way) => Math.max(...way.width) / 2)));
  const scored = ways
    .filter((way) => boxReaches(way.coords, at, reach))
    .map((way) => {
      const offsets = way.coords.map((point) => metresBetween(at, point));
      const gaps = offsets.slice(1).map(([x1, y1], k) => {
        const [x0, y0] = itemAt(offsets, k);
        const [dx, dy] = [x1 - x0, y1 - y0];
        const t = ramp(nearestShare({ x0, y0, dx, dy }), 0, 1);
        const half = (itemAt(way.width, k) + t * (itemAt(way.width, k + 1) - itemAt(way.width, k))) / 2;
        return Math.hypot(x0 + t * dx, y0 + t * dy) - half;
      });
      return { way, gap: Math.min(...gaps) };
    })
    .filter(({ gap }) => gap <= 0)
    .toSorted((first, second) => first.gap - second.gap);
  const isOnPiste = scored.length > 0;
  if (isOnPiste) {
    return itemAt(scored, 0).way;
  } else if (!isOnPiste) {
    return null;
  } else {
    throw unreachable(isOnPiste);
  }
};

/**
 * How the guest skis: its point on the snow, its compass heading, degrees, and its speed along it, m/s.
 * @typedef {{at: LonLatZ, heading: number, velocity: number}} Skiing
 */
/**
 * What the controls ask of a skiing guest now: the steer to the left (-1) or the right (1), whether it tucks or brakes, and how many new presses of forward came since the last step, any number of them one skating push.
 * @typedef {{steer: number, forward: boolean, brake: boolean, kicks: number}} Asked
 */

// CHOICE controls, after how skiers and ski games turn: standing or slow, a skier steps round at this rate, degrees per second; faster, it carves, its turn rate the grip of its edges, this lateral acceleration, over its speed, m/s², so a fast skier turns wide; a skidded stop brakes it at this deceleration, more than gravity pulls on the steepest piste, m/s²; the snow's grade is read this far ahead and behind, m, and a step of the simulation lasts at most this long, s.
const SKIING = Object.freeze({
  stepDegS: 90,
  gripMS2: 16,
  brakeMS2: 16,
  gradeM: 1,
  stepS: 0.05,
});

/**
 * The air drag decay β = ρ cDA / m of a guest under the controls: the planner's tucked one while forward is held.
 * @param {Asked} asked - what the controls ask of the guest
 * @param {import("./protocol.mjs").SkiGlide} glide - the planner's glide constants
 * @returns {number} the decay, 1/m
 */
const dragOf = (asked, glide) => {
  if (asked.forward) {
    return glide.tuck;
  } else if (!asked.forward) {
    return glide.drag;
  } else {
    throw unreachable(asked.forward);
  }
};

/**
 * The braking of a guest under the controls: a skidded stop while backward is held, none while it glides.
 * @param {Asked} asked - what the controls ask of the guest
 * @returns {number} the deceleration, m/s²
 */
const brakeOf = (asked) => {
  if (asked.brake) {
    return SKIING.brakeMS2;
  } else if (!asked.brake) {
    return 0;
  } else {
    throw unreachable(asked.brake);
  }
};

/**
 * How fast a guest's speed along its way changes: gravity along the way's climb, the snow's friction where the snow carries it, the air's drag, tucked while forward is held, and its brake.
 * @param {number} velocity - its speed, m/s
 * @param {{asked: Asked, glide: import("./protocol.mjs").SkiGlide, sin: number, cos: number}} way - the controls, the planner's glide constants, the sine of the way's climb and its cosine, with which the snow carries the guest, none in the air
 * @returns {number} m/s²
 */
const accelOf = (velocity, { asked, glide, sin, cos }) =>
  // The head's drag decay β per metre is β v² / 2 per second.
  -glide.gravity * (sin + glide.friction * cos) - (dragOf(asked, glide) * velocity * velocity) / 2 - brakeOf(asked);

/**
 * A guest after some time in steps short enough that a fast one follows the snow, unchanged where no time passes.
 * @param {Skiing} start - the guest now
 * @param {{dt: number, once: (now: Skiing, dt: number) => Skiing}} time - the seconds and one short step of them
 * @returns {Skiing} the guest after the time
 */
const inSteps = (start, { dt, once }) => {
  const steps = Math.ceil(dt / SKIING.stepS);
  return Array.from({ length: steps }).reduce((/** @type {Skiing} */ now) => once(now, dt / steps), start);
};

/**
 * A skiing guest gliding one short step along its turned heading over snow drawn ahead of and behind it: gravity, the snow's friction, the air's drag, tucked while forward is held, and its brake change its speed along that heading; it stops where it is where the snow it would reach is not drawn.
 * @param {{at: LonLatZ, velocity: number}} skiing - where the guest is and its speed
 * @param {{asked: Asked, dt: number, glide: import("./protocol.mjs").SkiGlide, snow: (at: LonLatZ) => number, turned: number, rise: number}} step - the controls, the simulated seconds, the planner's glide constants, the snow's height as drawn, -Infinity where none is, the turned heading and the snow's rise along it, m per m
 * @returns {Skiing} the guest after the step
 */
const glideOnce = ({ at, velocity }, { asked, dt, glide, snow, turned, rise }) => {
  const [cos, sin] = [1 / Math.hypot(1, rise), rise / Math.hypot(1, rise)];
  const speed = Math.max(velocity + accelOf(velocity, { asked, glide, sin, cos }) * dt, 0);
  const next = sideways({ at, heading: turned - QUARTER_TURN_DEG }, speed * cos * dt, 0);
  const z = snow(next);
  const isOnSnow = z > -Infinity;
  if (isOnSnow) {
    return { at: [next[0], next[1], z], heading: turned, velocity: speed };
  } else if (!isOnSnow) {
    return { at, heading: turned, velocity: 0 };
  } else {
    throw unreachable(isOnSnow);
  }
};

/**
 * One short step of a skiing guest over the snow: the controls turn its heading at the rate its speed allows over the step's real seconds, and it glides along that heading over its simulated ones; it never turns on its own, never moves across its heading and stops rather than climbs. Where the snow ahead or behind is not drawn, so its grade is unknown, the guest stops where it is.
 * @param {Skiing} skiing - the guest now
 * @param {{asked: Asked, dt: number, steerS: number, glide: import("./protocol.mjs").SkiGlide, snow: (at: LonLatZ) => number}} step - the controls, the simulated seconds, the real seconds they steer over, the planner's glide constants and the snow's height as drawn, -Infinity where none is
 * @returns {Skiing} the guest after the step
 */
const skiOnce = ({ at, heading, velocity }, { asked, dt, steerS, glide, snow }) => {
  const rate = Math.min(SKIING.stepDegS, SKIING.gripMS2 / Math.max(velocity, Number.EPSILON) / RAD_PER_DEG);
  const turned = heading + asked.steer * rate * steerS;
  const toward = (/** @type {number} */ metres) =>
    snow(sideways({ at, heading: turned - QUARTER_TURN_DEG }, metres, 0));
  const [ahead, behind] = [toward(SKIING.gradeM), toward(-SKIING.gradeM)];
  // Regression: snow drawn on one side only made the grade infinite and the step NaN, which crashed the app.
  const isGraded = ahead > -Infinity && behind > -Infinity;
  if (isGraded) {
    return glideOnce(
      { at, velocity },
      {
        asked,
        dt,
        glide,
        snow,
        turned,
        rise: (ahead - behind) / (2 * SKIING.gradeM),
      },
    );
  } else if (!isGraded) {
    return { at, heading: turned, velocity: 0 };
  } else {
    throw unreachable(isGraded);
  }
};

/**
 * A skiing guest after some simulated time, in steps short enough that a fast skier follows the snow; a new press of forward first gives one skating push that brings a guest slower than the planner's push speed straight to it and does nothing to a faster one, so one press pushes it along level ground and out of a hollow but never speeds it up as gravity does. The controls steer over the real seconds, shared out over the steps as the simulated ones are, so a press turns the guest as far at every simulation speed as at real time, as a flight's do. Where no simulated time passes, paused or while the camera flies to the guest, it stays as it is and a press pushes and turns nothing.
 * @param {Skiing} skiing - the guest now
 * @param {{asked: Asked, dt: number, steerS: number, glide: import("./protocol.mjs").SkiGlide, snow: (at: LonLatZ) => number}} step - the controls, the simulated seconds, the real seconds they steer over, the planner's glide constants and the snow's height as drawn, -Infinity where none is
 * @returns {Skiing} the guest after the time
 */
export const skiOn = (skiing, { asked, dt, steerS, glide, snow }) => {
  const passes = dt > 0;
  if (passes) {
    // Any number of new presses is one push, none is no push.
    const kicked = Math.min(asked.kicks, 1) * glide.push;
    // Regression: the controls steered over the simulated seconds, so at ten times real time one press turned the guest ten times as far and overshot.
    const steerShare = steerS / dt;
    return inSteps(
      { ...skiing, velocity: Math.max(skiing.velocity, kicked) },
      {
        dt,
        once: (now, step) => skiOnce(now, { asked, dt: step, steerS: step * steerShare, glide, snow }),
      },
    );
  } else if (!passes) {
    return skiing;
  } else {
    throw unreachable(passes);
  }
};

// What no control asks, as of a guest on a ride or falling through the air: it neither steers, tucks nor brakes.
/** @type {Asked} */
export const UNASKED = Object.freeze({
  steer: 0,
  forward: false,
  brake: false,
  kicks: 0,
});

/**
 * One short step straight up or down through the air, as along a vertical way with no snow to carry the guest: gravity and the upright air's drag change its speed along the way, which comes to rest rather than turns, and how far it moves along it.
 * @param {number} velocity - its speed along the way, m/s
 * @param {{glide: import("./protocol.mjs").SkiGlide, dt: number, up: -1 | 1}} way - the planner's glide constants, the seconds and whether the way leads up (1) or down (-1)
 * @returns {{speed: number, along: number}} its speed after the step, m/s, and how far it moved along the way, m
 */
const vertically = (velocity, { glide, dt, up }) => {
  const speed = Math.max(velocity + accelOf(velocity, { asked: UNASKED, glide, sin: up, cos: 0 }) * dt, 0);
  return { speed, along: ((velocity + speed) / 2) * dt };
};

/**
 * One short step of a guest falling straight down, vertically down: it lands at rest on the snow it reaches and hangs where no snow is drawn under it.
 * @param {Skiing} falling - where the guest is, its heading and its speed down
 * @param {{dt: number, glide: import("./protocol.mjs").SkiGlide, snow: (at: LonLatZ) => number}} step - the simulated seconds, the planner's glide constants and the snow's height as drawn, -Infinity where none is
 * @returns {Skiing} the guest after the step
 */
const fallOnce = ({ at, heading, velocity }, { dt, glide, snow }) => {
  const ground = snow(at);
  const { speed, along } = vertically(velocity, { glide, dt, up: -1 });
  const z = at[2] - along;
  if (ground === -Infinity) {
    return { at, heading, velocity: 0 };
  } else if (z <= ground) {
    return { at: [at[0], at[1], ground], heading, velocity: 0 };
  } else if (z > ground) {
    return { at: [at[0], at[1], z], heading, velocity: speed };
  } else {
    throw new Error("unreachable: snow is drawn under the guest and it reaches it or not");
  }
};

/**
 * A guest falling straight down after some simulated time, landing at rest on the snow as drawn under it.
 * @param {Skiing} falling - where the guest is, its heading and its speed down
 * @param {{dt: number, glide: import("./protocol.mjs").SkiGlide, snow: (at: LonLatZ) => number}} time - the simulated seconds, the planner's glide constants and the snow's height as drawn, -Infinity where none is
 * @returns {Skiing} the guest after the time
 */
export const fallOn = (falling, { dt, glide, snow }) =>
  inSteps(falling, {
    dt,
    once: (now, step) => fallOnce(now, { dt: step, glide, snow }),
  });

// The km/h of one m/s.
export const KMH_PER_M_S = 3.6;
// Owner design: a flight moves at this speed while forward or backward is held, km/h, and turns at the standing skier's rate.
const FLY_KMH = 200;
export const FLY_M_S = FLY_KMH / KMH_PER_M_S;

/**
 * The speed straight up that carries a guest lifting off into a flight to rest a height above where it lifts off, against gravity and the upright air's drag, the fall mirrored: from dv/dt = -g - β v² / 2 the height is ln(1 + β v² / 2g) / β.
 * @param {number} height - the height to rise, m
 * @param {import("./protocol.mjs").SkiGlide} glide - the planner's glide constants
 * @returns {number} m/s
 */
export const liftOffSpeed = (height, glide) =>
  Math.sqrt(((2 * glide.gravity) / glide.drag) * Math.expm1(glide.drag * height));

/**
 * Which way two opposite held controls ask, left and right or backward and forward: the one way (1) or the other (-1) where one alone is held, neither (0) where both or none are.
 * @param {{less: boolean, more: boolean}} held - whether the control of each way, less and more, is held
 * @returns {-1 | 0 | 1} the way
 */
export const twoWay = ({ less, more }) => {
  if (more && !less) {
    return 1;
  } else if (less && !more) {
    return -1;
  } else if (less === more) {
    return 0;
  } else {
    throw new Error("unreachable: one of two opposite controls is held alone, both or neither");
  }
};

/**
 * One short step of a flight: its lift-off carries it on straight up, slowed by gravity and the upright air's drag as a fall is sped up by them, to rest, and the controls turn its heading at the standing skier's rate and fly it forward or back along it at the flight speed, climbing at the climb, and straight up at the flight speed while it rises; it never sinks below the snow drawn under it and stops where no snow is drawn there.
 * @param {Skiing} flying - where the flight is, its heading and the speed straight up its lift-off still carries it at, none once at rest
 * @param {{asked: Asked, rises: boolean, glide: import("./protocol.mjs").SkiGlide, dt: number, climb: number, snow: (at: LonLatZ) => number}} step - the controls, whether the space bar is held, the planner's glide constants, the seconds, the climb, degrees, negative diving, and the snow's height as drawn, -Infinity where none is
 * @returns {Skiing} the flight after the step
 */
const flyOnce = ({ at, heading, velocity }, { asked, rises, glide, dt, climb, snow }) => {
  const turned = heading + asked.steer * SKIING.stepDegS * dt;
  const ahead = twoWay({ less: asked.brake, more: asked.forward }) * FLY_M_S * dt;
  const lift = vertically(velocity, { glide, dt, up: 1 });
  const next = sideways(
    { at, heading: turned - QUARTER_TURN_DEG },
    ahead * Math.cos(climb * RAD_PER_DEG),
    ahead * Math.sin(climb * RAD_PER_DEG) + lift.along + Number(rises) * FLY_M_S * dt,
  );
  const ground = snow(next);
  const isOverSnow = ground > -Infinity;
  if (isOverSnow) {
    return {
      at: [next[0], next[1], Math.max(next[2], ground)],
      heading: turned,
      velocity: lift.speed,
    };
  } else if (!isOverSnow) {
    return { at, heading: turned, velocity: 0 };
  } else {
    throw unreachable(isOverSnow);
  }
};

/**
 * A flight after some seconds, its lift-off carrying it up to rest and the controls turning it and flying it forward or back at the climb, and straight up while the space bar is held, a keyboard's control alone, only above the snow as drawn.
 * @param {Skiing} flying - where the flight is, its heading and the speed straight up its lift-off still carries it at, none once at rest
 * @param {{asked: Asked, rises: boolean, glide: import("./protocol.mjs").SkiGlide, dt: number, climb: number, snow: (at: LonLatZ) => number}} time - the controls, whether the space bar is held, the planner's glide constants, the seconds, the climb, degrees, negative diving, and the snow's height as drawn, -Infinity where none is
 * @returns {Skiing} the flight after the time
 */
export const flyOn = (flying, { asked, rises, glide, dt, climb, snow }) =>
  inSteps(flying, {
    dt,
    once: (now, step) => flyOnce(now, { asked, rises, glide, dt: step, climb, snow }),
  });

/**
 * How steeply the snow climbs along a heading at a point, degrees, negative downhill.
 * @param {LonLatZ} at - the point
 * @param {{heading: number, snow: (at: LonLatZ) => number}} along - the heading and the snow's height as drawn
 * @returns {number} degrees
 */
export const gradeAt = (at, { heading, snow }) => {
  const toward = (/** @type {number} */ metres) =>
    snow(sideways({ at, heading: heading - QUARTER_TURN_DEG }, metres, 0));
  return Math.atan2(toward(SKIING.gradeM) - toward(-SKIING.gradeM), 2 * SKIING.gradeM) / RAD_PER_DEG;
};
