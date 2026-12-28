/*
SVG elevation profiles of the right panel: a slope coloured by local steepness, a lift with terrain, cable and pylons.
Geometry, including the ground under a lift, comes from the worker; nothing is planned.
*/
import { METRES_PER_KM, extremaOf } from "../state.mjs";
import { itemAt } from "../strict.mjs";

const NS = "http://www.w3.org/2000/svg";
const W = 320;
const H = 140;
const PAD = { left: 40, right: 8, top: 8, bottom: 22 };
// The profile's gentlest and steepest segment.
const FLAT_RGB = { red: 207, green: 232, blue: 220 };
const STEEP_RGB = { red: 18, green: 56, blue: 41 };
/** @type {readonly ("red" | "green" | "blue")[]} */
const CHANNELS = ["red", "green", "blue"];
// Label offsets in pixels: the gap left of the axis, the top label's baseline and the distance label's lift.
const LABEL_GAP = 4;
const TOP_BASELINE = 8;
const DISTANCE_LIFT = 6;

/**
 * An SVG element with attributes.
 * @param {string} name - the tag
 * @param {Readonly<Record<string, string | number>>} attrs - its attributes
 * @returns {SVGElement} the element
 */
const el = (name, attrs) => {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  return node;
};

/**
 * The axes and labels of a profile, with its distance and height scales.
 * @param {number} dMax - the profile's length
 * @param {number} zMin - its lowest height
 * @param {number} zMax - its highest height
 * @returns {{svg: SVGElement, x: (d: number) => number, y: (z: number) => number}} the frame
 */
const frame = (dMax, zMin, zMax) => {
  const span = Math.max(zMax - zMin, 1);
  /**
   * The horizontal position of a distance.
   * @param {number} d - the distance
   */
  const x = (d) => PAD.left + ((W - PAD.left - PAD.right) * d) / Math.max(dMax, 1);
  /**
   * The vertical position of a height.
   * @param {number} z - the height
   */
  const y = (z) => H - PAD.bottom - ((H - PAD.top - PAD.bottom) * (z - zMin)) / span;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "profile", role: "img" });
  svg.append(
    el("line", { x1: PAD.left, y1: H - PAD.bottom, x2: W - PAD.right, y2: H - PAD.bottom, class: "axis" }),
    el("line", { x1: PAD.left, y1: PAD.top, x2: PAD.left, y2: H - PAD.bottom, class: "axis" }),
  );
  /**
   * Add a text label.
   * @param {string} text - the text
   * @param {Readonly<Record<string, string | number>>} attrs - its attributes
   */
  const label = (text, attrs) => {
    const t = el("text", attrs);
    t.textContent = text;
    svg.append(t);
  };
  label(`${Math.round(zMax)} m`, { x: PAD.left - LABEL_GAP, y: PAD.top + TOP_BASELINE, "text-anchor": "end" });
  label(`${Math.round(zMin)} m`, { x: PAD.left - LABEL_GAP, y: H - PAD.bottom, "text-anchor": "end" });
  label(`${(dMax / METRES_PER_KM).toFixed(2)} km`, { x: W - PAD.right, y: H - DISTANCE_LIFT, "text-anchor": "end" });
  return { svg, x, y };
};

/**
 * Steepness relative to the profile's own steepest segment, so the ramp needs no grade thresholds.
 * @param {number} t - 0 for the gentlest, 1 for the steepest
 */
const rampColour = (t) => {
  const c = CHANNELS.map((channel) => Math.round(FLAT_RGB[channel] + (STEEP_RGB[channel] - FLAT_RGB[channel]) * t));
  return `rgb(${c.join(",")})`;
};

/**
 * A segment's grade as a share of the steepest one, 0 on a slope without any grade.
 * @param {number} grade - the segment's grade
 * @param {number} steepest - the steepest grade
 * @returns {number} the share, from 0 to 1
 */
const steepnessShare = (grade, steepest) => {
  const isSloped = steepest > 0;
  const isFlat = !isSloped;
  if (isSloped) {
    return grade / steepest;
  } else if (isFlat) {
    return 0;
  } else {
    throw new Error("unreachable: a slope has a grade or not");
  }
};

/**
 * The profile of a slope: slope.along, slope.heights and slope.grade are the planner's distance and height as skied of each vertex, a tunnel's floor inside one, and grade of each segment.
 * @param {import("../protocol.mjs").Slope} slope - the slope
 * @returns {SVGElement} the profile
 */
export const slopeProfile = (slope) => {
  const d = slope.along;
  const z = slope.heights;
  const height = extremaOf(z);
  const { svg, x, y } = frame(itemAt(d, -1), height.min, height.max);
  const grades = slope.grade.map((grade) => Math.abs(grade));
  const steepest = extremaOf(grades).max;
  for (const [i, g] of grades.entries()) {
    const stroke = rampColour(steepnessShare(g, steepest));
    svg.append(
      el("line", {
        x1: x(itemAt(d, i)),
        y1: y(itemAt(z, i)),
        x2: x(itemAt(d, i + 1)),
        y2: y(itemAt(z, i + 1)),
        stroke,
        class: "seg",
      }),
    );
  }
  return svg;
};

/**
 * The profile of a lift: lift.along, lift.ground and lift.pylon_along are the planner's distances and terrain heights of the cable vertices.
 * @param {import("../protocol.mjs").Lift} lift - the lift
 * @returns {SVGElement} the profile
 */
export const liftProfile = (lift) => {
  const cableD = lift.along;
  const zs = [...lift.cable.map((c) => c[2]), ...lift.ground];
  const height = extremaOf(zs);
  const { svg, x, y } = frame(itemAt(cableD, -1), height.min, height.max);
  /**
   * A polyline's points attribute.
   * @param {readonly number[]} ds - the distances
   * @param {readonly number[]} hs - the heights
   */
  const pts = (ds, hs) => ds.map((d, i) => `${x(d).toFixed(1)},${y(itemAt(hs, i)).toFixed(1)}`).join(" ");
  svg.append(
    el("polyline", { points: pts(cableD, lift.ground), class: "ground" }),
    el("polyline", {
      points: pts(
        cableD,
        lift.cable.map((c) => c[2]),
      ),
      class: "cable",
    }),
  );
  for (const [k, p] of lift.pylons.entries()) {
    const dp = itemAt(lift.pylon_along, k);
    svg.append(el("line", { x1: x(dp), y1: y(p[2]), x2: x(dp), y2: y(p[3]), class: "pylon" }));
  }
  return svg;
};
