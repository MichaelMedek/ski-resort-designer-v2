/*
Low-poly meshes of the ski simulator, built in code: the skier, the carriers, the towers, the stations, the signposts and the shadows.
Positions are metres with x to the right, y forward (the direction of travel) and z up; each vertex carries its colour, which a layer's colour multiplies.
*/
import { CHANNEL_MAX, RAD_PER_DEG, XYZ, lerp, rgbOf } from "./state.mjs";
import { LIFT_TYPES, lookup } from "./planner.mjs";
import { itemAt, memo, unreachable } from "./strict.mjs";

/**
 * A box of a mesh: its lower and upper corner in metres and its colour.
 * @typedef {{x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, colour: string}} Box3
 */
/**
 * A prism of a mesh: a convex polygon, counter-clockwise in the plane of two axes, extruded between two values of the third.
 * @typedef {{points: ReadonlyArray<readonly [number, number]>, u: 0 | 1 | 2, v: 0 | 1 | 2, w: 0 | 1 | 2, w0: number, w1: number, colour: string}} Prism
 */
/**
 * A limb of a figure: a round tube from one point to another, tapering from one radius to the other, m.
 * @typedef {{ax: number, ay: number, az: number, bx: number, by: number, bz: number, r0: number, r1: number, colour: string}} Limb
 */
/**
 * A ball of a figure: its centre and its radii along x, y and z, m.
 * @typedef {{x: number, y: number, z: number, rx: number, ry: number, rz: number, colour: string}} Ball
 */
/**
 * A closed convex outline in the ground plane, counter-clockwise, with the outward unit normal at each point, so a round part shades smooth.
 * @typedef {{points: [number, number][], normals: [number, number][]}} Outline
 */
/**
 * One ring of a loft: an outline at a height, its normals tilted up by an angle in radians, in one colour.
 * @typedef {{outline: Outline, z: number, tilt: number, colour: string}} Ring
 */
/**
 * A mesh as deck's SimpleMeshLayer takes it: non-indexed triangles with a normal and a colour per vertex.
 * @typedef {{positions: MeshAttribute, normals: MeshAttribute, colors: MeshAttribute}} Mesh
 */
/**
 * The shape of a mesh, coloured or textured: its triangles' positions and normals.
 * @typedef {{positions: MeshAttribute, normals: MeshAttribute}} Shape
 */
/**
 * A mesh with a texture: non-indexed triangles with a normal and a texture coordinate per vertex.
 * @typedef {{positions: MeshAttribute, normals: MeshAttribute, texCoords: MeshAttribute}} TexturedMesh
 */
/**
 * One corner of a textured triangle.
 * @typedef {{point: number[], normal: ReadonlyArray<number>, uv: number[]}} UvCorner
 */
/**
 * One attribute of a mesh: its values, three per vertex, or two per texture coordinate.
 * @typedef {{value: Float32Array, size: number}} MeshAttribute
 */
/**
 * The parts of a mesh: boxes, prisms, limbs, balls, lofts of rings, caps of outlines and upright strips along open stretches of an outline.
 * @typedef {{boxes: ReadonlyArray<Box3>, prisms: ReadonlyArray<Prism>, limbs: ReadonlyArray<Limb>, balls: ReadonlyArray<Ball>, lofts: ReadonlyArray<ReadonlyArray<Ring>>, caps: ReadonlyArray<Cap>, strips: ReadonlyArray<Strip>}} Parts
 */
/**
 * An upright strip along an open stretch of an outline, between two heights, its colour fading from the bottom's to the top's.
 * @typedef {{stretch: Outline, z0: number, z1: number, bottom: string, top: string}} Strip
 */
/**
 * A flat cap closing an outline at a height, facing up or down.
 * @typedef {{outline: Outline, z: number, facing: keyof typeof CAP_NORMAL, colour: string}} Cap
 */
/**
 * A corner of a triangle as it is built: its point, its normal and its colour.
 * @typedef {{point: number[], normal: ReadonlyArray<number>, rgb: number[]}} Corner
 */

const UV = 2;
// The unit vectors east and straight up.
const EAST = Object.freeze([1, 0, 0]);
export const UP = Object.freeze([0, 0, 1]);
// CHOICE rendering: a limb or a ball is drawn with this many sides around and a ball with this many bands; an axis this close to upright takes x as its reference across.
const LIMB_SIDES = 12;
const BALL_BANDS = 8;
const UPRIGHT_SHARE = 0.9;
const QUARTER_TURN = Math.PI / 2;
// Half of a whole.
const HALF = 0.5;
// CHOICE rendering: a round outline has this many sides.
const ROUND_SIDES = 20;

/**
 * The vertices of a mesh as it is built: positions, normals and colours, three numbers each.
 * @typedef {{positions: number[], normals: number[], colors: number[]}} Vertices
 */

/**
 * A colour as three channels of 0 to 1.
 * @param {string} hex - #rrggbb
 * @returns {number[]} the channels
 */
const channels = (hex) => rgbOf(hex).map((channel) => channel / CHANNEL_MAX);

/**
 * A point of three coordinates from its values in the plane of two axes and along the axis across it.
 * @param {{u: number, v: number, w: number}} axes - the axes
 * @param {readonly [number, number]} inPlane - its values along u and v
 * @param {number} c - along w
 * @returns {number[]} the point
 */
const placeOn = ({ u, v, w }, [a, b], c) => {
  const point = [0, 0, 0];
  point[u] = a;
  point[v] = b;
  point[w] = c;
  return point;
};

/**
 * Add one triangle, each corner with its own normal and colour.
 * @param {Vertices} out - the vertices so far, which this extends
 * @param {Corner[]} corners - its three corners
 */
const pushTriangle = (out, corners) => {
  for (const { point, normal, rgb } of corners) {
    out.positions.push(...point);
    out.normals.push(...normal);
    out.colors.push(...rgb);
  }
};

/**
 * The sum of two vectors, the second scaled.
 * @param {readonly number[]} a - the first
 * @param {readonly number[]} b - the second
 * @param {number} k - the scale of the second
 * @returns {number[]} a + k b
 */
export const plus = (a, b, k) => a.map((value, axis) => value + k * itemAt(b, axis));

/**
 * The dot product of two vectors.
 * @param {readonly number[]} a - the first
 * @param {readonly number[]} b - the second
 * @returns {number} a · b
 */
export const dot = (a, b) => a.reduce((sum, value, k) => sum + value * itemAt(b, k), 0);

/**
 * A vector of unit length in its direction.
 * @param {readonly number[]} a - the vector, not zero
 * @returns {number[]} the unit vector
 */
export const unit = (a) => {
  const length = Math.hypot(...a);
  return a.map((value) => value / length);
};

/**
 * The cross product of two vectors.
 * @param {readonly number[]} a - the first
 * @param {readonly number[]} b - the second
 * @returns {number[]} a × b
 */
export const cross = (a, b) => [
  itemAt(a, 1) * itemAt(b, 2) - itemAt(a, 2) * itemAt(b, 1),
  itemAt(a, 2) * itemAt(b, 0) - itemAt(a, 0) * itemAt(b, 2),
  itemAt(a, 0) * itemAt(b, 1) - itemAt(a, 1) * itemAt(b, 0),
];

/**
 * The reference a round part's cross section around an axis is built from: east for an axis close to upright, else up, so it never lies along the axis.
 * @param {readonly number[]} axis - the unit direction
 * @returns {readonly number[]} the unit reference
 */
const referenceOf = (axis) => {
  const upright = Math.abs(itemAt(axis, 2));
  if (upright > UPRIGHT_SHARE) {
    return EAST;
  } else if (upright <= UPRIGHT_SHARE) {
    return UP;
  } else {
    throw new Error("unreachable: an axis lies close to upright or not");
  }
};

/**
 * Two unit vectors across a direction, so a round part around it can be built.
 * @param {readonly number[]} axis - the unit direction
 * @returns {[number[], number[]]} the two vectors across it
 */
const across = (axis) => {
  const first = unit(cross(axis, referenceOf(axis)));
  return [first, cross(axis, first)];
};

/**
 * Add a quad as two triangles, its corners in order around it.
 * @param {Vertices} out - the vertices so far, which this extends
 * @param {Corner[]} quad - its four corners
 */
const pushQuad = (out, quad) => {
  for (let k = 1; k < quad.length - 1; k += 1) {
    pushTriangle(out, [itemAt(quad, 0), itemAt(quad, k), itemAt(quad, k + 1)]);
  }
};

/**
 * Add a limb: a tapered round tube from one point to another, its ends closed.
 * @param {Vertices} out - the vertices so far, which this extends
 * @param {Limb} limb - the limb
 */
const addLimb = (out, { ax, ay, az, bx, by, bz, r0, r1, colour }) => {
  const rgb = channels(colour);
  const [a, b] = [
    [ax, ay, az],
    [bx, by, bz],
  ];
  const axis = unit([bx - ax, by - ay, bz - az]);
  const back = axis.map((value) => -value);
  const [u, v] = across(axis);
  const around = Array.from({ length: LIMB_SIDES }, (_unused, k) => {
    const angle = (2 * Math.PI * k) / LIMB_SIDES;
    return plus(plus([0, 0, 0], u, Math.cos(angle)), v, Math.sin(angle));
  });
  for (const [k, n0] of around.entries()) {
    const n1 = itemAt(around, (k + 1) % LIMB_SIDES);
    pushQuad(out, [
      { point: plus(a, n0, r0), normal: n0, rgb },
      { point: plus(a, n1, r0), normal: n1, rgb },
      { point: plus(b, n1, r1), normal: n1, rgb },
      { point: plus(b, n0, r1), normal: n0, rgb },
    ]);
    pushTriangle(out, [
      { point: a, normal: back, rgb },
      { point: plus(a, n1, r0), normal: back, rgb },
      { point: plus(a, n0, r0), normal: back, rgb },
    ]);
    pushTriangle(out, [
      { point: b, normal: axis, rgb },
      { point: plus(b, n0, r1), normal: axis, rgb },
      { point: plus(b, n1, r1), normal: axis, rgb },
    ]);
  }
};

/**
 * The unit direction from a ball's centre at a latitude and longitude step.
 * @param {number} i - the latitude step, 0 at the bottom
 * @param {number} j - the longitude step
 * @returns {number[]} the direction
 */
const ballDirection = (i, j) => {
  const lat = Math.PI * (i / BALL_BANDS - 1 / 2);
  const lon = (2 * Math.PI * j) / LIMB_SIDES;
  return [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
};

/**
 * Add a ball: a round body of latitude bands around its centre, smooth from its normals.
 * @param {Vertices} out - the vertices so far, which this extends
 * @param {Ball} ball - the ball
 */
const addBall = (out, { x, y, z, rx, ry, rz, colour }) => {
  const rgb = channels(colour);
  const corner = (/** @type {number} */ i, /** @type {number} */ j) => {
    const normal = ballDirection(i, j);
    return {
      point: [x + rx * itemAt(normal, 0), y + ry * itemAt(normal, 1), z + rz * itemAt(normal, 2)],
      normal: unit([itemAt(normal, 0) / rx, itemAt(normal, 1) / ry, itemAt(normal, 2) / rz]),
      rgb,
    };
  };
  for (let i = 0; i < BALL_BANDS; i += 1) {
    for (let j = 0; j < LIMB_SIDES; j += 1) {
      pushQuad(out, [corner(i, j), corner(i, j + 1), corner(i + 1, j + 1), corner(i + 1, j)]);
    }
  }
};

/**
 * Add the triangles of a prism: its two caps fanned from the first point, and a flat quad per side.
 * @param {Vertices} out - the vertices so far, which this extends
 * @param {Prism} prism - the prism
 */
const addPrism = (out, prism) => {
  const { points, w0, w1, colour } = prism;
  const rgb = channels(colour);
  /**
   * Add one flat triangle of the prism.
   * @param {number[][]} corners - three points
   * @param {number[]} normal - the normal
   */
  const triangle = (corners, normal) => {
    pushTriangle(
      out,
      corners.map((corner) => ({ point: corner, normal, rgb })),
    );
  };
  const first = itemAt(points, 0);
  for (let k = 1; k < points.length - 1; k += 1) {
    const [b, c] = [itemAt(points, k), itemAt(points, k + 1)];
    triangle([placeOn(prism, first, w1), placeOn(prism, b, w1), placeOn(prism, c, w1)], placeOn(prism, [0, 0], 1));
    triangle([placeOn(prism, first, w0), placeOn(prism, c, w0), placeOn(prism, b, w0)], placeOn(prism, [0, 0], -1));
  }
  for (const [k, a] of points.entries()) {
    const b = itemAt(points, (k + 1) % points.length);
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const normal = placeOn(prism, [(b[1] - a[1]) / length, (a[0] - b[0]) / length], 0);
    const [p0, p1, p2, p3] = [
      placeOn(prism, a, w0),
      placeOn(prism, b, w0),
      placeOn(prism, b, w1),
      placeOn(prism, a, w1),
    ];
    triangle([p0, p1, p2], normal);
    triangle([p0, p2, p3], normal);
  }
};

/**
 * The 3D corners of a ring, its normals tilted up from the outline's normals.
 * @param {Ring} ring - the ring
 * @returns {Corner[]} its corners
 */
const ringCorners = ({ outline, z, tilt, colour }) => {
  const rgb = channels(colour);
  return outline.points.map(([x, y], k) => {
    const [nx, ny] = itemAt(outline.normals, k);
    return {
      point: [x, y, z],
      normal: [nx * Math.cos(tilt), ny * Math.cos(tilt), Math.sin(tilt)],
      rgb,
    };
  });
};

/**
 * Add a loft: a smooth surface through rings of the same number of points, each joined to the next.
 * @param {Vertices} out - the vertices so far, which this extends
 * @param {ReadonlyArray<Ring>} rings - the rings, bottom first
 */
const addLoft = (out, rings) => {
  const corners = rings.map((ring) => ringCorners(ring));
  for (const [r, lower] of corners.slice(0, -1).entries()) {
    const upper = itemAt(corners, r + 1);
    for (const [k, a] of lower.entries()) {
      const next = (k + 1) % lower.length;
      pushQuad(out, [a, itemAt(lower, next), itemAt(upper, next), itemAt(upper, k)]);
    }
  }
};

// The unit normal of a horizontal cap by the way it faces.
const CAP_NORMAL = Object.freeze({
  up: UP,
  down: Object.freeze(UP.map((value) => -value)),
});

/**
 * Add a flat cap over a convex outline, fanned from its middle.
 * @param {Vertices} out - the vertices so far, which this extends
 * @param {Cap} cap - the cap
 */
const addCap = (out, { outline, z, facing, colour }) => {
  const rgb = channels(colour);
  const { points } = outline;
  const middle = [
    points.reduce((sum, [x]) => sum + x, 0) / points.length,
    points.reduce((sum, [, y]) => sum + y, 0) / points.length,
    z,
  ];
  const normal = lookup(CAP_NORMAL, facing, "cap facing");
  for (const [k, [x0, y0]] of points.entries()) {
    const [x1, y1] = itemAt(points, (k + 1) % points.length);
    // deck draws both faces of a triangle, so its winding never hides a cap.
    pushTriangle(out, [
      { point: middle, normal, rgb },
      { point: [x0, y0, z], normal, rgb },
      { point: [x1, y1, z], normal, rgb },
    ]);
  }
};

/**
 * Add an upright strip: a quad between each point of its stretch and the next, smooth from the outline's normals.
 * @param {Vertices} out - the vertices so far, which this extends
 * @param {Strip} strip - the strip
 */
const addStrip = (out, { stretch, z0, z1, bottom, top }) => {
  const lower = ringCorners({
    outline: stretch,
    z: z0,
    tilt: 0,
    colour: bottom,
  });
  const upper = ringCorners({ outline: stretch, z: z1, tilt: 0, colour: top });
  for (const [k, a] of lower.slice(0, -1).entries()) {
    pushQuad(out, [a, itemAt(lower, k + 1), itemAt(upper, k + 1), itemAt(upper, k)]);
  }
};

/**
 * The prism of a box, as the box's footprint in x and y extruded over its height.
 * @param {Box3} box - the box
 * @returns {Prism} the prism
 */
const boxPrism = ({ x0, y0, z0, x1, y1, z1, colour }) => ({
  points: [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ],
  u: 0,
  v: 1,
  w: 2,
  w0: z0,
  w1: z1,
  colour,
});

/**
 * The vertices of some parts.
 * @param {Parts} parts - the parts
 * @returns {Vertices} the vertices
 */
const verticesOf = ({ boxes, prisms, limbs, balls, lofts, caps, strips }) => {
  /** @type {Vertices} */
  const out = { positions: [], normals: [], colors: [] };
  for (const box of boxes) {
    addPrism(out, boxPrism(box));
  }
  for (const prism of prisms) {
    addPrism(out, prism);
  }
  for (const limb of limbs) {
    addLimb(out, limb);
  }
  for (const ball of balls) {
    addBall(out, ball);
  }
  for (const loft of lofts) {
    addLoft(out, loft);
  }
  for (const cap of caps) {
    addCap(out, cap);
  }
  for (const strip of strips) {
    addStrip(out, strip);
  }
  return out;
};

// Parts of no kind, which a group's own kinds fill.
const NO_PARTS = Object.freeze({ boxes: [], prisms: [], limbs: [], balls: [], lofts: [], caps: [], strips: [] });

/**
 * The parts of several groups joined, each kind in the groups' order.
 * @param {ReadonlyArray<Partial<Parts>>} groups - the groups
 * @returns {Parts} the joined parts
 */
const parts = (groups) => {
  /** @type {Parts[]} */
  const full = groups.map((group) => ({ ...NO_PARTS, ...group }));
  return {
    boxes: full.flatMap((g) => g.boxes),
    prisms: full.flatMap((g) => g.prisms),
    limbs: full.flatMap((g) => g.limbs),
    balls: full.flatMap((g) => g.balls),
    lofts: full.flatMap((g) => g.lofts),
    caps: full.flatMap((g) => g.caps),
    strips: full.flatMap((g) => g.strips),
  };
};

/**
 * A convex polygon's triangles fanned from its first point: that point with each pair of neighbouring points after it.
 * @template T
 * @param {readonly T[]} points - the polygon's points, at least three
 * @returns {T[][]} the triangles, three corners each
 */
export const fanTriangles = (points) =>
  points.slice(1, -1).map((point, k) => [itemAt(points, 0), point, itemAt(points, k + 2)]);

/**
 * The mesh of coloured triangle corners, three per triangle, as deck's mesh layer takes it.
 * @param {ReadonlyArray<{point: ReadonlyArray<number>, normal: ReadonlyArray<number>, rgb: ReadonlyArray<number>}>} corners - the corners
 * @returns {Mesh} the mesh
 */
export const cornersMesh = (corners) => ({
  positions: { value: new Float32Array(corners.flatMap(({ point }) => point)), size: XYZ },
  normals: { value: new Float32Array(corners.flatMap(({ normal }) => normal)), size: XYZ },
  colors: { value: new Float32Array(corners.flatMap(({ rgb }) => rgb)), size: XYZ },
});

/**
 * The mesh of some parts.
 * @param {Partial<Parts>} some - the parts
 * @returns {Mesh} the mesh
 */
const meshOf = (some) => {
  const { positions, normals, colors } = verticesOf(parts([some]));
  return {
    positions: { value: new Float32Array(positions), size: XYZ },
    normals: { value: new Float32Array(normals), size: XYZ },
    colors: { value: new Float32Array(colors), size: XYZ },
  };
};

/**
 * A mesh's points and normals each moved by its own map, its colours kept.
 * @param {Mesh} mesh - the mesh
 * @param {{point: (v: number[]) => number[], normal: (v: number[]) => number[]}} move - the maps of a point and of a normal
 * @returns {Mesh} the moved mesh
 */
const movedMesh = (mesh, move) => {
  const each = (/** @type {Float32Array} */ value, /** @type {(v: number[]) => number[]} */ map) => {
    const list = [...value];
    return new Float32Array(
      Array.from({ length: list.length / XYZ }, (_unused, k) => map(list.slice(k * XYZ, (k + 1) * XYZ))).flat(),
    );
  };
  return {
    positions: { value: each(mesh.positions.value, move.point), size: XYZ },
    normals: { value: each(mesh.normals.value, move.normal), size: XYZ },
    colors: mesh.colors,
  };
};

/**
 * A mesh turned about an upright axis through a point across by an angle, its points and its normals alike.
 * @param {Mesh} mesh - the mesh
 * @param {{x: number, angle: number}} turn - where the axis stands across, m, and the angle, radians, its front to the right for a positive angle
 * @returns {Mesh} the turned mesh
 */
const yawedMesh = (mesh, { x: axis, angle }) => {
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  const yaw = (/** @type {number[]} */ v) => [
    itemAt(v, 0) * cos + itemAt(v, 1) * sin,
    itemAt(v, 1) * cos - itemAt(v, 0) * sin,
    itemAt(v, 2),
  ];
  const centre = [axis, 0, 0];
  return movedMesh(mesh, {
    point: (v) => plus(centre, yaw(plus(v, centre, -1)), 1),
    normal: yaw,
  });
};

/**
 * One mesh of several.
 * @param {readonly Mesh[]} meshes - the meshes
 * @returns {Mesh} the joined mesh
 */
const joinedMesh = (meshes) => {
  const join = (/** @type {"positions" | "normals" | "colors"} */ key) => ({
    value: new Float32Array(meshes.flatMap((mesh) => [...mesh[key].value])),
    size: XYZ,
  });
  return {
    positions: join("positions"),
    normals: join("normals"),
    colors: join("colors"),
  };
};

/**
 * A box from its lower to its upper corner.
 * @param {[number, number, number]} from - its lower corner
 * @param {[number, number, number]} to - its upper corner
 * @param {string} colour - its colour
 * @returns {Box3} the box
 */
const box = ([x0, y0, z0], [x1, y1, z1], colour) => ({ x0, y0, z0, x1, y1, z1, colour });

/**
 * A box centred on the upright axis: its half sizes across and along, between two heights.
 * @param {{x: number, y: number, z0: number, z1: number}} size - its half sizes and heights
 * @param {string} colour - its colour
 * @returns {Box3} the box
 */
const centredBox = ({ x, y, z0, z1 }, colour) => box([-x, -y, z0], [x, y, z1], colour);

/**
 * An ellipse outline around a centre.
 * @param {number} rx - its radius along x
 * @param {number} ry - its radius along y
 * @param {{x: number, y: number}} centre - its centre
 * @returns {Outline} the outline
 */
const ellipse = (rx, ry, { x, y }) => {
  const angles = Array.from({ length: ROUND_SIDES }, (_unused, k) => (2 * Math.PI * k) / ROUND_SIDES);
  return {
    points: angles.map((a) => [x + rx * Math.cos(a), y + ry * Math.sin(a)]),
    normals: angles.map((a) => /** @type {[number, number]} */ (unit([Math.cos(a) / rx, Math.sin(a) / ry]))),
  };
};

/**
 * A circle outline around a centre.
 * @param {number} radius - its radius
 * @param {{x: number, y: number}} centre - its centre
 * @returns {Outline} the outline
 */
const circle = (radius, centre) => ellipse(radius, radius, centre);

// The middle of a mesh's plan.
const ORIGIN = Object.freeze({ x: 0, y: 0 });

/**
 * A rounded rectangle outline around the origin: straight sides and a quarter circle at each corner.
 * @param {{x: number, y: number, r: number, sides: number}} shape - its half sizes, its corner radius and the sides of each corner
 * @returns {Outline} the outline
 */
const roundedRect = ({ x, y, r, sides }) => {
  const corners = [
    { cx: x - r, cy: y - r },
    { cx: r - x, cy: y - r },
    { cx: r - x, cy: r - y },
    { cx: x - r, cy: r - y },
  ];
  const turns = corners.flatMap(({ cx, cy }, c) =>
    Array.from({ length: sides + 1 }, (_unused, k) => ({
      cx,
      cy,
      a: c * QUARTER_TURN + (QUARTER_TURN * k) / sides,
    })),
  );
  return {
    points: turns.map(({ cx, cy, a }) => [cx + r * Math.cos(a), cy + r * Math.sin(a)]),
    normals: turns.map(({ a }) => [Math.cos(a), Math.sin(a)]),
  };
};

/**
 * An outline grown outwards along its normals.
 * @param {Outline} outline - the outline
 * @param {number} by - metres out, negative in
 * @returns {Outline} the grown outline
 */
const grown = (outline, by) => ({
  points: outline.points.map(([x, y], k) => {
    const [nx, ny] = itemAt(outline.normals, k);
    return [x + by * nx, y + by * ny];
  }),
  normals: outline.normals,
});

/**
 * An outline moved across and along.
 * @param {Outline} outline - the outline
 * @param {number} dx - metres across
 * @param {number} dy - metres along
 * @returns {Outline} the moved outline
 */
const movedOutline = (outline, dx, dy) => ({
  points: outline.points.map(([x, y]) => /** @type {[number, number]} */ ([x + dx, y + dy])),
  normals: outline.normals,
});

/**
 * A smooth upright wall of an outline between two heights, its colour fading from the bottom's to the top's.
 * @param {Outline} outline - the outline
 * @param {[number, number]} heights - its bottom and top, m
 * @param {[string, string]} colours - its colour at the bottom and at the top
 * @returns {Ring[]} its two rings
 */
const wall = (outline, [z0, z1], [bottom, top]) => [
  { outline, z: z0, tilt: 0, colour: bottom },
  { outline, z: z1, tilt: 0, colour: top },
];

/**
 * A round upright column around a point, tapering between two heights, closed at its top or open.
 * @param {{x: number, r0: number, r1: number, z0: number, z1: number, capped: boolean}} column - where it stands across, its radii and heights at its foot and top, and whether its top is closed
 * @param {string} colour - its colour
 * @returns {Partial<Parts>} its parts
 */
const columnParts = ({ x, r0, r1, z0, z1, capped }, colour) => {
  const top = circle(r1, { x, y: 0 });
  /** @type {Cap} */
  const cap = { outline: top, z: z1, facing: "up", colour };
  return {
    lofts: [
      [
        { outline: circle(r0, { x, y: 0 }), z: z0, tilt: 0, colour },
        { outline: top, z: z1, tilt: 0, colour },
      ],
    ],
    caps: [cap].filter(() => capped),
  };
};

/**
 * A wheel standing in the plane along y and up: a disc of a radius at a centre, this thick across x.
 * @param {{x: number, y: number, z: number, r: number, thick: number, colour: string}} wheel - the wheel
 * @returns {Prism} its prism
 */
const wheel = ({ x, y, z, r, thick, colour }) => ({
  points: circle(r, { x: y, y: z }).points,
  u: 1,
  v: 2,
  w: 0,
  w0: x - thick / 2,
  w1: x + thick / 2,
  colour,
});

/**
 * A limb between two points.
 * @param {readonly number[]} a - its start
 * @param {readonly number[]} b - its end
 * @param {{r0: number, r1: number, colour: string}} look - its radii and colour
 * @returns {Limb} the limb
 */
const limbOf = (a, b, { r0, r1, colour }) => ({
  ax: itemAt(a, 0),
  ay: itemAt(a, 1),
  az: itemAt(a, 2),
  bx: itemAt(b, 0),
  by: itemAt(b, 1),
  bz: itemAt(b, 2),
  r0,
  r1,
  colour,
});

/**
 * A straight rod of one radius between two points.
 * @param {readonly number[]} a - its start
 * @param {readonly number[]} b - its end
 * @param {{r: number, colour: string}} look - its radius and colour
 * @returns {Limb} the rod
 */
const rod = (a, b, { r, colour }) => limbOf(a, b, { r0: r, r1: r, colour });

/**
 * A ball of one radius at a point.
 * @param {readonly number[]} at - its centre
 * @param {{r: number, colour: string}} look - its radius and colour
 * @returns {Ball} the ball
 */
const ballAt = (at, { r, colour }) => ({
  x: itemAt(at, 0),
  y: itemAt(at, 1),
  z: itemAt(at, 2),
  rx: r,
  ry: r,
  rz: r,
  colour,
});

/**
 * Limbs along a polyline with a ball at every joint, so it bends smoothly.
 * @param {ReadonlyArray<readonly number[]>} points - the polyline
 * @param {{r: number, colour: string}} look - its radius and colour
 * @returns {{limbs: Limb[], balls: Ball[]}} its parts
 */
const bentTube = (points, look) => ({
  limbs: points.slice(1).map((b, k) => rod(itemAt(points, k), b, look)),
  balls: points.slice(1, -1).map((p) => ballAt(p, look)),
});

// --- colours ----------------------------------------------------------------------------------------------------

const COLOUR = Object.freeze({
  jacket: "#e63a2e",
  trousers: "#1f2a4d",
  skin: "#f5cca8",
  helmet: "#1f4fd1",
  ski: "#1d2a3a",
  boot: "#2a2d33",
  goggle: "#111111",
  collar: "#111111",
  lens: "#ff8a00",
  glove: "#1b1b1b",
  pole: "#b8bec4",
  poleGrip: "#1c1c1c",
  frame: "#8f989f",
  metal: "#4a5560",
  chair: "#2f5fa8",
  grip: "#2a2f35",
  cabin: "#f2c500",
  threeS: "#ef7b10",
  glass: "#2a3644",
  glassTop: "#9db3c9",
  tram: "#c8102e",
  column: "#9aa3a8",
  crossarm: "#7f888e",
  sheave: "#3b3f44",
  hub: "#c9cfd4",
  plinth: "#8c8c88",
  pad: "#d0202a",
  concrete: "#a7adb3",
  window: "#24313c",
  shell: "#e4e8eb",
  skirt: "#2f5fa8",
  bullWheel: "#4a5058",
  roof: "#c4cbd1",
  soffit: "#c08a52",
  steel: "#7d8a95",
  carriage: "#30353b",
  rope: "#3d434a",
  plateWhite: "#ffffff",
  plateOrange: "#ff6a00",
  plateCap: "#ffd400",
});
// Every rope's colour, which the scene's ropes are drawn in too.
export const ROPE_HEX = COLOUR.rope;

// --- the guest ----------------------------------------------------------------------------------------------------

// The skis stand this far either side of the guest's line, 0.25 m apart centre to centre, m.
const SKI_SIDE_M = 0.125;
// CHOICE rendering: a plain ski 1.65 m long, 8.5 cm wide and 2 cm thick, its tail turning up 3 cm behind the tail turn and its tip 8 cm over its last 18 cm, m.
const SKI_M = Object.freeze({
  half: 0.0425,
  tail: -0.75,
  tailTurn: -0.64,
  shovel: 0.72,
  tip: 0.9,
  tailRise: 0.03,
  tipRise: 0.08,
  thick: 0.02,
});
// CHOICE rendering: a boot 0.32 m long, 0.12 m wide and 0.22 m tall above the ski, its shell up to this height and its cuff tapering to 0.10 m round the shin, its rounded corners of this many sides, m.
const BOOT_M = Object.freeze({
  halfX: 0.06,
  halfY: 0.16,
  centreY: 0.03,
  r: 0.03,
  shell: 0.09,
  cuffHalfX: 0.05,
  cuffHalfY: 0.06,
  cuffY: -0.03,
  top: 0.22,
  cornerSides: 3,
});

/**
 * One section of a ski's side profile, from one point along it to the next, as a prism across its width.
 * @param {{x: number, y0: number, z0: number, y1: number, z1: number}} section - its middle across and its ends along and up
 * @returns {Prism} the prism
 */
const skiSection = ({ x, y0, z0, y1, z1 }) => ({
  points: [
    [y0, z0],
    [y1, z1],
    [y1, z1 + SKI_M.thick],
    [y0, z0 + SKI_M.thick],
  ],
  u: 1,
  v: 2,
  w: 0,
  w0: x - SKI_M.half,
  w1: x + SKI_M.half,
  colour: COLOUR.ski,
});

/**
 * A ski with turned-up tip and tail, from its sole.
 * @param {number} x - its middle across, m
 * @param {number} up - how far its sole stands above the mesh's origin, m
 * @returns {Partial<Parts>} the parts
 */
const skiBoardParts = (x, up) => {
  const profile = [
    { y: SKI_M.tail, z: up + SKI_M.tailRise },
    { y: SKI_M.tailTurn, z: up },
    { y: SKI_M.shovel, z: up },
    { y: SKI_M.tip, z: up + SKI_M.tipRise },
  ];
  return {
    prisms: profile.slice(1).map((end, k) => {
      const start = itemAt(profile, k);
      return skiSection({ x, y0: start.y, z0: start.z, y1: end.y, z1: end.z });
    }),
  };
};

/**
 * A boot on a side, from its sole, tapering to its cuff.
 * @param {number} x - its middle across, m
 * @param {number} foot - how far its sole stands above the mesh's origin, m
 * @returns {Partial<Parts>} the parts
 */
const bootParts = (x, foot) => {
  const outline = (/** @type {number} */ halfX, /** @type {number} */ y, /** @type {number} */ dy) =>
    movedOutline(roundedRect({ x: halfX, y, r: BOOT_M.r, sides: BOOT_M.cornerSides }), 0, dy);
  const sole = outline(BOOT_M.halfX, BOOT_M.halfY, BOOT_M.centreY);
  const cuff = outline(BOOT_M.cuffHalfX, BOOT_M.cuffHalfY, BOOT_M.cuffY);
  const shift = (/** @type {Outline} */ shape) => movedOutline(shape, x, 0);
  return {
    lofts: [
      [
        { outline: shift(sole), z: foot, tilt: 0, colour: COLOUR.boot },
        {
          outline: shift(sole),
          z: foot + BOOT_M.shell,
          tilt: 0,
          colour: COLOUR.boot,
        },
        {
          outline: shift(cuff),
          z: foot + BOOT_M.top,
          tilt: 0,
          colour: COLOUR.boot,
        },
      ],
    ],
    caps: [
      {
        outline: shift(cuff),
        z: foot + BOOT_M.top,
        facing: "up",
        colour: COLOUR.boot,
      },
    ],
  };
};

/**
 * A ski and the boot on it on a side, from its sole.
 * @param {number} side - -1 for the left, 1 for the right
 * @param {number} up - how far the sole stands above the mesh's origin, m
 * @returns {Partial<Parts>} the parts
 */
const skiParts = (side, up) =>
  parts([skiBoardParts(side * SKI_SIDE_M, up), bootParts(side * SKI_SIDE_M, up + SKI_M.thick)]);

/**
 * The skis and boots on them, from the skis' soles: two parallel skis, each with its boot.
 * @param {number} up - how far the soles stand above the mesh's origin, m
 * @returns {Parts} the parts
 */
const skisParts = (up) => parts([-1, 1].map((side) => skiParts(side, up)));

// CHOICE rendering: a standing guest's skis splay their tips apart by this much each about the boot, degrees, so seen from behind they read as skis.
const SKI_SPLAY_DEG = 2.5;
// A guest's skis and boots, which follow the snow's slope under the figure.
export const SKIS_MESH = joinedMesh(
  [-1, 1].map((side) =>
    yawedMesh(meshOf(skiParts(side, 0)), {
      x: side * SKI_SIDE_M,
      angle: side * SKI_SPLAY_DEG * RAD_PER_DEG,
    }),
  ),
);
// CHOICE rendering: braking, the guest pushes its boots this far further apart, m, and turns each ski's tip in by this much, degrees, so the tips nearly meet and the tails stand apart in a wedge.
const WEDGE = Object.freeze({ spreadM: 0.2, tipInDeg: 15 });
// A braking guest's skis in the wedge.
export const SKIS_WEDGE_MESH = joinedMesh(
  [-1, 1].map((side) =>
    yawedMesh(
      movedMesh(meshOf(skiParts(side, 0)), {
        point: (v) => plus(v, [side * WEDGE.spreadM, 0, 0], 1),
        normal: (v) => v,
      }),
      {
        x: side * (SKI_SIDE_M + WEDGE.spreadM),
        angle: -side * WEDGE.tipInDeg * RAD_PER_DEG,
      },
    ),
  ),
);

// CHOICE rendering: the athletic stance, held on every run and through every junction, built up from the boots in the skis' frame: the shins 20° forward and the knees bent 45°, so the thighs lean 25° back and the hips sit just behind the boots' middle, the hips bent 45° so the torso leans 20° forward, the pelvis about 0.86 m above the snow; the hands 0.35 m before the hips at 1 m and 0.3 m out, the pole tips 0.3 m behind the boots; carving shifts the pelvis and the body above it this far into the turn, m.
const POSE = Object.freeze({
  ankleZ: 0.14,
  ankleY: 0,
  shinM: 0.39,
  thighM: 0.39,
  shinDeg: 20,
  thighDeg: 25,
  torsoDeg: 20,
  hipX: 0.1,
  torsoM: 0.55,
  waistM: 0.2,
  neckM: 0.17,
  shoulderX: 0.2,
  shoulderDown: 0.04,
  handAhead: 0.35,
  handX: 0.3,
  handZ: 1,
  elbowX: 0.31,
  elbowBack: 0.06,
  poleBack: 0.3,
  poleOut: 0.06,
  poleTipZ: 0.02,
  carve: 0.2,
});
const SHIN = [0, Math.sin(POSE.shinDeg * RAD_PER_DEG), Math.cos(POSE.shinDeg * RAD_PER_DEG)];
const THIGH = [0, -Math.sin(POSE.thighDeg * RAD_PER_DEG), Math.cos(POSE.thighDeg * RAD_PER_DEG)];
// How far the stance bends the knees, the shins' lean forward and the thighs' back together, degrees.
export const KNEE_BEND_DEG = POSE.shinDeg + POSE.thighDeg;
const TORSO = [0, Math.sin(POSE.torsoDeg * RAD_PER_DEG), Math.cos(POSE.torsoDeg * RAD_PER_DEG)];
const KNEE = plus([SKI_SIDE_M, POSE.ankleY, POSE.ankleZ], SHIN, POSE.shinM);
const HIP_Y = itemAt(KNEE, 1) + POSE.thighM * itemAt(THIGH, 1);
const HIP_Z = itemAt(KNEE, 2) + POSE.thighM * itemAt(THIGH, 2);
// The radii of the body's round parts, m: the torso tapered at the waist, the limbs, the gloves, the head and the helmet.
const BODY_R = Object.freeze({
  pelvis: 0.15,
  hips: 0.135,
  waist: 0.12,
  chest: 0.19,
  shoulders: 0.14,
  thigh: 0.085,
  knee: 0.068,
  ankle: 0.055,
  upperArm: 0.055,
  forearm: 0.048,
  gloveX: 0.045,
  gloveY: 0.06,
  gloveZ: 0.05,
  head: 0.1,
  collar: 0.075,
  helmetX: 0.13,
  helmetY: 0.15,
  helmetZ: 0.12,
  helmetUp: 0.06,
  pole: 0.012,
  grip: 0.022,
});
// CHOICE rendering: the goggles: a black frame at the front inside the helmet's width round an orange lens, m.
const GOGGLE_M = Object.freeze({
  frameHalfX: 0.105,
  frameBack: 0.06,
  frameFront: 0.02,
  frameHalfZ: 0.032,
  lensHalfX: 0.085,
  lensFront: 0.03,
  lensHalfZ: 0.024,
});
// A pole's grip is 12 cm long, m.
const POLE_M = Object.freeze({ grip: 0.12 });

/**
 * One arm from its shoulder through its bent elbow to its glove.
 * @param {{shoulder: ReadonlyArray<number>, elbow: ReadonlyArray<number>, hand: ReadonlyArray<number>}} arm - its joints
 * @returns {Partial<Parts>} the parts
 */
const armParts = ({ shoulder, elbow, hand }) => {
  const sleeve = { r: BODY_R.upperArm, colour: COLOUR.jacket };
  return {
    limbs: [
      rod(shoulder, elbow, sleeve),
      limbOf(elbow, hand, { r0: BODY_R.upperArm, r1: BODY_R.forearm, colour: COLOUR.jacket }),
    ],
    balls: [
      ballAt(shoulder, sleeve),
      ballAt(elbow, sleeve),
      {
        x: itemAt(hand, 0),
        y: itemAt(hand, 1),
        z: itemAt(hand, 2),
        rx: BODY_R.gloveX,
        ry: BODY_R.gloveY,
        rz: BODY_R.gloveZ,
        colour: COLOUR.glove,
      },
    ],
  };
};

/**
 * The head: the face under a helmet, and the goggles' frame and orange lens at its front.
 * @param {readonly number[]} at - the head's centre
 * @returns {Partial<Parts>} the parts
 */
const headParts = (at) => {
  const [x, y, z] = [itemAt(at, 0), itemAt(at, 1), itemAt(at, 2)];
  return {
    balls: [
      ballAt(at, { r: BODY_R.head, colour: COLOUR.skin }),
      {
        x,
        y,
        z: z + BODY_R.helmetUp,
        rx: BODY_R.helmetX,
        ry: BODY_R.helmetY,
        rz: BODY_R.helmetZ,
        colour: COLOUR.helmet,
      },
    ],
    boxes: [
      box(
        [x - GOGGLE_M.frameHalfX, y + GOGGLE_M.frameBack, z - GOGGLE_M.frameHalfZ],
        [x + GOGGLE_M.frameHalfX, y + BODY_R.head + GOGGLE_M.frameFront, z + GOGGLE_M.frameHalfZ],
        COLOUR.goggle,
      ),
      box(
        [x - GOGGLE_M.lensHalfX, y + BODY_R.head, z - GOGGLE_M.lensHalfZ],
        [x + GOGGLE_M.lensHalfX, y + BODY_R.head + GOGGLE_M.lensFront, z + GOGGLE_M.lensHalfZ],
        COLOUR.lens,
      ),
    ],
  };
};

/**
 * A leg from the ankle in the boot through the bent knee to the hip.
 * @param {{ankle: ReadonlyArray<number>, knee: ReadonlyArray<number>, hip: ReadonlyArray<number>}} joints - its joints
 * @returns {Partial<Parts>} the parts
 */
const legParts = ({ ankle, knee, hip }) => ({
  limbs: [
    limbOf(ankle, knee, {
      r0: BODY_R.ankle,
      r1: BODY_R.knee,
      colour: COLOUR.trousers,
    }),
    limbOf(knee, hip, {
      r0: BODY_R.knee,
      r1: BODY_R.thigh,
      colour: COLOUR.trousers,
    }),
  ],
  balls: [ballAt(knee, { r: BODY_R.knee, colour: COLOUR.trousers })],
});

/**
 * The torso from the pelvis leaning one way up to the shoulders, the dark collar round the neck up into the helmet, and the head; and where the chest is, which the arms hang from.
 * @param {ReadonlyArray<number>} pelvis - the pelvis's middle
 * @param {ReadonlyArray<number>} lean - the unit direction the torso leans up along
 * @returns {{chest: number[], body: Partial<Parts>}} the chest and the parts
 */
const torsoParts = (pelvis, lean) => {
  const waist = plus(pelvis, lean, POSE.waistM);
  const chest = plus(pelvis, lean, POSE.torsoM);
  const neck = plus(chest, lean, BODY_R.waist / 2);
  return {
    chest,
    body: parts([
      {
        limbs: [
          limbOf(pelvis, waist, {
            r0: BODY_R.pelvis,
            r1: BODY_R.waist,
            colour: COLOUR.jacket,
          }),
          limbOf(waist, chest, {
            r0: BODY_R.waist,
            r1: BODY_R.chest,
            colour: COLOUR.jacket,
          }),
          limbOf(chest, neck, {
            r0: BODY_R.chest,
            r1: BODY_R.shoulders,
            colour: COLOUR.jacket,
          }),
          rod(neck, plus(chest, lean, POSE.neckM), {
            r: BODY_R.collar,
            colour: COLOUR.collar,
          }),
        ],
        balls: [ballAt(pelvis, { r: BODY_R.hips, colour: COLOUR.trousers })],
      },
      headParts(plus(chest, lean, POSE.neckM)),
    ]),
  };
};

/**
 * One arm and its pole on a side: upper arm, bent elbow, forearm, glove, grip and the pole slanting back to behind the boots.
 * @param {-1 | 1} side - left or right
 * @param {{shoulder: ReadonlyArray<number>, shift: number, spread: number}} body - the shoulder's middle, how far the pelvis is shifted into a turn and how far the boots stand further apart, m
 * @returns {Partial<Parts>} the parts
 */
const armAndPole = (side, { shoulder: chest, shift, spread }) => {
  const shoulder = [side * POSE.shoulderX + shift, itemAt(chest, 1), itemAt(chest, 2) - POSE.shoulderDown];
  const hand = [side * POSE.handX + shift, HIP_Y + POSE.handAhead, POSE.handZ];
  const elbow = [
    side * POSE.elbowX + shift,
    (itemAt(shoulder, 1) + itemAt(hand, 1)) / 2 - POSE.elbowBack,
    (itemAt(shoulder, 2) + POSE.handZ) / 2,
  ];
  const tip = [side * (SKI_SIDE_M + spread + POSE.poleOut), POSE.ankleY - POSE.poleBack, POSE.poleTipZ];
  const down = unit(plus(tip, hand, -1));
  return parts([
    armParts({ shoulder, elbow, hand }),
    {
      limbs: [
        rod(plus(hand, down, -POLE_M.grip / 2), plus(hand, down, POLE_M.grip / 2), {
          r: BODY_R.grip,
          colour: COLOUR.poleGrip,
        }),
        rod(hand, tip, { r: BODY_R.pole, colour: COLOUR.pole }),
      ],
    },
  ]);
};

/**
 * A leg on a side, from the ankle in the boot through the bent knee to the hip, the knee and hip following a shifted pelvis and the knee half way out to boots set apart.
 * @param {-1 | 1} side - left or right
 * @param {{shift: number, spread: number}} body - how far the pelvis is shifted into a turn and how far the boots stand further apart, m
 * @returns {Partial<Parts>} the parts
 */
const leg = (side, { shift, spread }) =>
  legParts({
    ankle: [side * (SKI_SIDE_M + spread), POSE.ankleY, POSE.ankleZ],
    knee: [side * (itemAt(KNEE, 0) + spread / 2) + shift / 2, itemAt(KNEE, 1), itemAt(KNEE, 2)],
    hip: [side * POSE.hipX + shift, HIP_Y, HIP_Z],
  });

/**
 * The guest on its skis in the athletic stance, facing forward along y, its pelvis and the body above it shifted to the right by a distance and its boots set further apart by another; the skis are their own mesh.
 * @param {{shift: number, spread: number}} body - metres to the right, and metres further apart
 * @returns {Mesh} the figure
 */
const skierMesh = ({ shift, spread }) => {
  const { chest, body } = torsoParts([shift, HIP_Y, HIP_Z], TORSO);
  return meshOf(
    parts([
      leg(-1, { shift, spread }),
      leg(1, { shift, spread }),
      body,
      armAndPole(-1, { shoulder: chest, shift, spread }),
      armAndPole(1, { shoulder: chest, shift, spread }),
    ]),
  );
};
// The guest running straight, carving a right turn with its pelvis shifted into it, a left turn drawn mirrored, and braking in a wedge with its boots apart.
export const SKIER_MESH = skierMesh({ shift: 0, spread: 0 });
export const SKIER_CARVE_MESH = skierMesh({ shift: POSE.carve, spread: 0 });
export const SKIER_WEDGE_MESH = skierMesh({ shift: 0, spread: WEDGE.spreadM });

// CHOICE rendering: the seated guest, its origin on the seat: thighs level forward, shins down to the footrest, the skis under it, the hands on the bar, m.
const SEATED = Object.freeze({
  hipX: 0.13,
  hipZ: 0.08,
  knee: 0.45,
  footY: 0.55,
  footZ: -0.42,
  skisZ: -0.47,
  torsoTop: 0.82,
  head: 0.95,
  handY: 0.3,
  handZ: 0.3,
});
// The same guest seated on a chair.
export const SEATED_MESH = meshOf(
  parts([
    skisParts(SEATED.skisZ),
    {
      limbs: [-1, 1].flatMap((side) => [
        limbOf([side * SEATED.hipX, 0, SEATED.hipZ], [side * SEATED.hipX, SEATED.knee, SEATED.hipZ], {
          r0: BODY_R.thigh,
          r1: BODY_R.knee,
          colour: COLOUR.trousers,
        }),
        limbOf([side * SEATED.hipX, SEATED.knee, SEATED.hipZ], [side * SKI_SIDE_M, SEATED.footY, SEATED.footZ], {
          r0: BODY_R.knee,
          r1: BODY_R.ankle,
          colour: COLOUR.trousers,
        }),
        limbOf(
          [side * POSE.shoulderX, 0, SEATED.torsoTop - POSE.shoulderDown],
          [side * POSE.handX, SEATED.handY, SEATED.handZ],
          { r0: BODY_R.upperArm, r1: BODY_R.forearm, colour: COLOUR.jacket },
        ),
      ]),
    },
    {
      limbs: [
        limbOf([0, 0, SEATED.hipZ], [0, 0, SEATED.hipZ + POSE.waistM], {
          r0: BODY_R.pelvis,
          r1: BODY_R.waist,
          colour: COLOUR.jacket,
        }),
        limbOf([0, 0, SEATED.hipZ + POSE.waistM], [0, 0, SEATED.torsoTop], {
          r0: BODY_R.waist,
          r1: BODY_R.chest,
          colour: COLOUR.jacket,
        }),
      ],
    },
    headParts([0, 0, SEATED.head]),
  ]),
);

// CHOICE rendering: the guest in a gondola's or a tram's station and cabin, its skis off, from its boots' soles: standing upright, its legs nearly straight and its torso upright, its left hand hanging at its side and its right hand on its skis, which stand upright beside it base to base with its poles, their tails on the floor and their tips up, this far to its right and ahead, m.
const CARRY = Object.freeze({
  ankleZ: 0.12,
  kneeX: 0.12,
  kneeY: 0.03,
  kneeZ: 0.5,
  hipZ: 0.88,
  skisX: 0.5,
  skisY: 0.04,
  elbow: { x: 0.32, y: -0.04, z: 1.12 },
  hand: { x: 0.45, y: 0.04, z: 1.3 },
  restElbow: { x: -0.25, y: -0.02, z: 1.12 },
  restHand: { x: -0.27, y: 0.05, z: 0.86 },
  poleX: 0.08,
  poleTop: 1.2,
});

/**
 * A ski standing upright on its tail, its base on the plane across through a point and its top facing back or ahead, its tip curling the way its top faces.
 * @param {-1 | 1} facing - its top faces back (-1) or ahead (1)
 * @returns {Mesh} the ski
 */
const uprightSki = (facing) =>
  movedMesh(meshOf(skiBoardParts(0, 0)), {
    point: ([x = 0, y = 0, z = 0]) => [CARRY.skisX - facing * x, CARRY.skisY + facing * z, y - SKI_M.tail],
    normal: ([x = 0, y = 0, z = 0]) => [-facing * x, facing * z, y],
  });

// The guest standing on its boots with its skis held upright beside it.
const CARRY_TORSO = torsoParts([0, 0, CARRY.hipZ], UP);
export const SKIER_CARRY_MESH = joinedMesh([
  meshOf(
    parts([
      ...[-1, 1].flatMap((side) => [
        bootParts(side * SKI_SIDE_M, 0),
        legParts({
          ankle: [side * SKI_SIDE_M, 0, CARRY.ankleZ],
          knee: [side * CARRY.kneeX, CARRY.kneeY, CARRY.kneeZ],
          hip: [side * POSE.hipX, 0, CARRY.hipZ],
        }),
      ]),
      CARRY_TORSO.body,
      // The poles stand beside the skis, their grips up at the hand.
      {
        limbs: [-1, 1].flatMap((side) => {
          const [x, y] = [CARRY.skisX + CARRY.poleX, CARRY.skisY + side * BODY_R.grip];
          return [
            rod([x, y, 0], [x, y, CARRY.poleTop], { r: BODY_R.pole, colour: COLOUR.pole }),
            rod([x, y, CARRY.poleTop - POLE_M.grip], [x, y, CARRY.poleTop], {
              r: BODY_R.grip,
              colour: COLOUR.poleGrip,
            }),
          ];
        }),
      },
      ...[
        { side: 1, elbow: CARRY.elbow, hand: CARRY.hand },
        { side: -1, elbow: CARRY.restElbow, hand: CARRY.restHand },
      ].map(({ side, elbow, hand }) =>
        armParts({
          shoulder: [side * POSE.shoulderX, 0, itemAt(CARRY_TORSO.chest, 2) - POSE.shoulderDown],
          elbow: [elbow.x, elbow.y, elbow.z],
          hand: [hand.x, hand.y, hand.z],
        }),
      ),
    ]),
  ),
  uprightSki(-1),
  uprightSki(1),
]);

// --- chairs, cabins, T-bars and J-bars -------------------------------------------------------------------------

// The hang below its rope at which a lift type's look measures its carrier across and frames it for the ride camera, m; on its line every carrier hangs the planner's hang of its type below the rope.
export const HANG_M = 3;
// A skier on a chair sits on its seat, this far above the chair's point, m.
export const SEAT_M = 0.5;
// CHOICE rendering: a chair 0.6 m wide per seat: one seat box 0.45 m deep and 8 cm thick, one back box 0.45 m tall behind it, an armrest bar of 6 cm tube on each side this high above the seat, its frame of 8 cm tube, a horizontal bar, its yoke, this high above its point and as wide as its seat behind its back, from whose two ends the frame comes down on both sides to the seat's back corners, one middle hanger bar of 10 cm tube from that bar's middle up to the grip, the rod the planner's hang leaves above the yoke, and a safety bar that is one tube loop on pivots at the back's top, m.
const CHAIR_M = Object.freeze({
  seat: 0.6,
  tube: 0.03,
  padBack: -0.25,
  padFront: 0.2,
  padZ0: 0.4,
  padZ1: 0.48,
  backY0: -0.33,
  backY1: -0.25,
  backTall: 0.45,
  arm: 0.25,
  barAbove: 0.3,
  frame: 0.04,
  yoke: 2.15,
  hanger: 0.05,
});
const CHAIR_BACK_Z1 = CHAIR_M.padZ1 + CHAIR_M.backTall;
// CHOICE rendering: a carrier's grip on the haul rope is one dark cube this wide centred on the rope, on every lift type, m.
const GRIP_M = 0.16;
/**
 * A carrier's grip: the dark cube centred on the rope at a height, along the rope at a distance.
 * @param {number} rope - the rope's height, m
 * @param {number} y - how far along the rope, m
 * @returns {Box3} the grip
 */
const gripBox = (rope, y) =>
  box([-GRIP_M / 2, y - GRIP_M / 2, rope - GRIP_M / 2], [GRIP_M / 2, y + GRIP_M / 2, rope + GRIP_M / 2], COLOUR.grip);
/**
 * A carrier's hanger: a straight vertical post from a point of its body up to its grip on the rope.
 * @param {{y: number, z: number, rope: number, r: number}} post - where along it stands, its foot's height, the rope's height and its radius, m
 * @returns {Partial<Parts>} the hanger
 */
const hangerParts = ({ y, z, rope, r }) => ({
  limbs: [rod([0, y, z], [0, y, rope], { r, colour: COLOUR.frame })],
  boxes: [gripBox(rope, y)],
});
// The safety bar raised 0.4 m over the seated guest's head, or lowered level 0.3 m above the seat's front: where the bar runs, along y and up.
const SAFETY_BAR = Object.freeze({
  raised: { barY: 0.1, barZ: 1.9 },
  lowered: { barY: 0.3, barZ: CHAIR_M.padZ1 + CHAIR_M.barAbove },
});

/**
 * A chair of some seats with its safety bar raised or lowered, hanging from its grip on the rope a height above it.
 * @param {number} seats - its seats
 * @param {{barY: number, barZ: number}} bar - where the bar runs
 * @param {number} hang - how far below the rope it hangs, m
 * @returns {Mesh} the chair
 */
const chairMesh = (seats, { barY, barZ }, hang) => {
  const half = (seats * CHAIR_M.seat) / 2;
  const tube = (/** @type {number[][]} */ points) => bentTube(points, { r: CHAIR_M.tube, colour: COLOUR.frame });
  const armZ = CHAIR_M.padZ1 + CHAIR_M.arm;
  const frameY = CHAIR_M.backY0 - CHAIR_M.hanger;
  return meshOf(
    parts([
      {
        boxes: [
          box([-half, CHAIR_M.padBack, CHAIR_M.padZ0], [half, CHAIR_M.padFront, CHAIR_M.padZ1], COLOUR.chair),
          box([-half, CHAIR_M.backY0, CHAIR_M.padZ1], [half, CHAIR_M.backY1, CHAIR_BACK_Z1], COLOUR.chair),
        ],
      },
      // One middle bar from the grip down to the horizontal bar above the seat, whose ends come down to the seat.
      hangerParts({ y: frameY, z: CHAIR_M.yoke, rope: hang, r: CHAIR_M.hanger }),
      bentTube(
        [
          [-half, CHAIR_M.padBack, CHAIR_M.padZ0],
          [-half, frameY, CHAIR_M.padZ1],
          [-half, frameY, CHAIR_M.yoke],
          [half, frameY, CHAIR_M.yoke],
          [half, frameY, CHAIR_M.padZ1],
          [half, CHAIR_M.padBack, CHAIR_M.padZ0],
        ],
        { r: CHAIR_M.frame, colour: COLOUR.frame },
      ),
      ...[-1, 1].map((side) =>
        tube([
          [side * half, CHAIR_M.backY1, armZ],
          [side * half, CHAIR_M.padFront, armZ],
          [side * half, CHAIR_M.padFront, CHAIR_M.padZ1],
        ]),
      ),
      tube([
        [-half, CHAIR_M.backY1, CHAIR_BACK_Z1],
        [-half, barY, barZ],
        [half, barY, barZ],
        [half, CHAIR_M.backY1, CHAIR_BACK_Z1],
      ]),
    ]),
  );
};
// The chairs built so far by their seats and their bar raised or lowered, as each lift's chairs are first drawn.
/** @type {Map<string, Mesh>} */
const CHAIRS = new Map();

/**
 * The chair of a chairlift of some seats, its bar raised, or the guest's own chair with its bar lowered, hanging from its grip on the rope a height above it; the seats are one of the chair sizes the state names, checked as the lift is ridden.
 * @param {number} seats - its seats
 * @param {keyof typeof SAFETY_BAR} bar - its safety bar, raised or lowered
 * @param {number} hang - how far below the rope it hangs, m
 * @returns {Mesh} the chair
 */
export const chairOf = (seats, bar, hang) =>
  memo(CHAIRS, `${String(seats)}:${bar}:${String(hang)}`, () =>
    chairMesh(seats, lookup(SAFETY_BAR, bar, "safety bar"), hang),
  );

// CHOICE rendering: a gondola cabin 2.0 m across, 1.6 m along and 2.15 m tall, a yellow box with its vertical edges rounded to 0.4 m and its floor and roof edges rounded in, one band of tinted glass round it from the waist up, hanging from a straight post, the rod the planner's hang leaves above its roof, to its grip, m.
const GONDOLA_M = Object.freeze({
  x: 1,
  y: 0.8,
  r: 0.4,
  cornerSides: 6,
  foot: 0.1,
  footIn: 0.1,
  body: 0.8,
  glassTop: 1.98,
  eave: 2.06,
  eaveIn: 0.08,
  roof: 2.15,
  roofIn: 0.3,
  hanger: 0.035,
});
const GONDOLA_OUTLINE = roundedRect({
  x: GONDOLA_M.x,
  y: GONDOLA_M.y,
  r: GONDOLA_M.r,
  sides: GONDOLA_M.cornerSides,
});
// CHOICE rendering: a cabin's rounded edges tilt their normals this far down at the floor, up at the eave and up at the roof, degrees.
const EDGE_TILT_DEG = Object.freeze({ down: -60, up: 45, roof: 80 });
const EDGE_TILT = Object.freeze({
  down: EDGE_TILT_DEG.down * RAD_PER_DEG,
  up: EDGE_TILT_DEG.up * RAD_PER_DEG,
  roof: EDGE_TILT_DEG.roof * RAD_PER_DEG,
});

/**
 * A plain cabin of one colour over an outline: its floor edge rounded in, its walls up to the glass, and its roof from the glass top with its eave rounded in to a flat top.
 * @param {Outline} outline - the cabin's outline
 * @param {{foot: number, footIn: number, body: number, glassTop: number, eave: number, eaveIn: number, roof: number, roofIn: number}} size - its heights and insets, m
 * @param {string} colour - its colour
 * @returns {Partial<Parts>} the parts
 */
const cabinParts = (outline, { foot, footIn, body, glassTop, eave, eaveIn, roof, roofIn }, colour) => ({
  lofts: [
    [
      { outline: grown(outline, -footIn), z: 0, tilt: EDGE_TILT.down, colour },
      { outline, z: foot, tilt: 0, colour },
      { outline, z: body, tilt: 0, colour },
    ],
    [
      { outline, z: glassTop, tilt: 0, colour },
      { outline: grown(outline, -eaveIn), z: eave, tilt: EDGE_TILT.up, colour },
      {
        outline: grown(outline, -roofIn),
        z: roof,
        tilt: EDGE_TILT.roof,
        colour,
      },
    ],
  ],
  caps: [
    { outline: grown(outline, -footIn), z: 0, facing: "down", colour },
    { outline: grown(outline, -roofIn), z: roof, facing: "up", colour },
  ],
});

// CHOICE rendering, owner request: a 3S lift is a gondola grown for its thirty persons, between a gondola and an aerial tram: its cabin with its hanger and grip, and the hood of its stations, are a gondola's scaled up this many times, its cabin in its own colour.
export const THREE_S_SCALE = 1.45;
// The cabins drawn as a gondola's: each kind's scale of the gondola's cabin and its body's colour.
const CABIN_KINDS = Object.freeze({
  gondola: { scale: 1, colour: COLOUR.cabin },
  three_s: { scale: THREE_S_SCALE, colour: COLOUR.threeS },
});

/**
 * A mesh scaled about its origin, its normals kept.
 * @param {Mesh} mesh - the mesh
 * @param {number} scale - its scale
 * @returns {Mesh} the scaled mesh
 */
const scaledMesh = (mesh, scale) =>
  movedMesh(mesh, { point: (v) => v.map((value) => value * scale), normal: (n) => n });

// The cabins built so far by their kind and how far below the rope they hang, and each kind's glass band.
/** @type {Map<string, Mesh>} */
const CABINS = new Map();
/** @type {Map<string, Mesh>} */
const CABIN_GLASSES = new Map();

/**
 * A cabin's body and its hanger post up to its grip on the rope a height above its floor: a gondola's, scaled to its kind.
 * @param {keyof typeof CABIN_KINDS} kind - its kind
 * @param {number} hang - how far below the rope it hangs, m
 * @returns {Mesh} the cabin
 */
export const cabinOf = (kind, hang) =>
  memo(CABINS, `${kind}|${String(hang)}`, () => {
    const { scale, colour } = lookup(CABIN_KINDS, kind, "cabin kind");
    return scaledMesh(
      meshOf(
        parts([
          cabinParts(GONDOLA_OUTLINE, GONDOLA_M, colour),
          hangerParts({ y: 0, z: GONDOLA_M.roof, rope: hang / scale, r: GONDOLA_M.hanger }),
        ]),
      ),
      scale,
    );
  });

/**
 * A cabin's tinted glass band, darker below and paler towards its top like a reflection of the sky: a gondola's, scaled to its kind.
 * @param {keyof typeof CABIN_KINDS} kind - its kind
 * @returns {Mesh} the glass
 */
export const cabinGlassOf = (kind) =>
  memo(CABIN_GLASSES, kind, () =>
    scaledMesh(
      meshOf({
        lofts: [wall(GONDOLA_OUTLINE, [GONDOLA_M.body, GONDOLA_M.glassTop], [COLOUR.glass, COLOUR.glassTop])],
      }),
      lookup(CABIN_KINDS, kind, "cabin kind").scale,
    ),
  );

// CHOICE rendering: an aerial tram's cabin 4.4 m tall: a red body with rounded corners, a white stripe at its waist under one tall band of tinted glass round it up to near its roof, so the guests inside stand in view, and a pale deck on its flat roof, the guest standing this far above its floor, from its own bottom, m.
const TRAM_M = Object.freeze({
  r: 0.9,
  cornerSides: 3,
  foot: 0.3,
  footIn: 0.2,
  stripe: 1.05,
  stripeOut: 0.01,
  body: 1.25,
  glassTop: 3.95,
  eave: 4.15,
  eaveIn: 0.1,
  roof: 4.4,
  roofIn: 0.3,
  deck: 0.35,
  deckIn: 0.5,
  floor: 0.3,
});
// CHOICE rendering, owner request: the one cabin of every aerial tram, drawn for its hundred persons about twice as large as they would fill it, longer along its line than across: its half plan and its corners' radius, m.
const TRAM_PLAN = Object.freeze({ x: 2.8, y: 4.5, r: 1.1 });
// CHOICE rendering: a tram cabin hangs plumb from its carriage on its track rope by two steel struts this thick, from its roof deck this far either side of its middle up to their one joint in the carriage on the rope, braced across this share of the way up; its carriage is a dark beam this long, deep below the rope and high above it, and wide, the rope running through it, with this many wheels this large and thick on the rope either side of it, which its layer turns along the rope's slope about the joint, m.
const TRAM_HANGER_M = Object.freeze({
  strut: 0.12,
  foot: 1.4,
  brace: 0.4,
  length: 5,
  deep: 0.7,
  above: 0.15,
  wide: 0.3,
  wheels: 4,
  wheelR: 0.28,
  wheelThick: 0.1,
});
// CHOICE rendering: a guest waits for its tram's cabin this far behind the back of the cabin docking on its track, m.
const TRAM_WAIT_M = 0.6;

// How far behind the point its cabin docks at a guest waits for a tram's cabin, just behind the cabin's back, m.
export const TRAM_WAIT_BEHIND_M = TRAM_PLAN.y + TRAM_WAIT_M;
// The tram cabin's outline.
const TRAM_OUTLINE = roundedRect({ ...TRAM_PLAN, sides: TRAM_M.cornerSides });

/**
 * The body and glass band of the tram's cabin from its bottom.
 * @returns {{body: Partial<Parts>, glass: Partial<Parts>}} its parts
 */
const tramParts = () => {
  const outline = TRAM_OUTLINE;
  const deck = grown(outline, -TRAM_M.roofIn - TRAM_M.deckIn);
  return {
    body: parts([
      cabinParts(outline, TRAM_M, COLOUR.tram),
      {
        lofts: [
          wall(grown(outline, TRAM_M.stripeOut), [TRAM_M.stripe, TRAM_M.body], [COLOUR.shell, COLOUR.shell]),
          wall(deck, [TRAM_M.roof, TRAM_M.roof + TRAM_M.deck], [COLOUR.roof, COLOUR.roof]),
        ],
        caps: [{ outline: deck, z: TRAM_M.roof + TRAM_M.deck, facing: "up", colour: COLOUR.roof }],
      },
    ]),
    glass: {
      lofts: [wall(outline, [TRAM_M.body, TRAM_M.glassTop], [COLOUR.glass, COLOUR.glassTop])],
    },
  };
};

/**
 * A tram cabin's hanger from its roof deck up to its joint in the carriage on the track rope a height above the cabin's bottom: two struts meeting there, braced across.
 * @param {number} hang - how far above the cabin's bottom its track rope runs, m
 * @returns {Partial<Parts>} the parts
 */
const tramHangerParts = (hang) => {
  const { strut, foot, brace } = TRAM_HANGER_M;
  const low = TRAM_M.roof + TRAM_M.deck;
  const look = { r: strut, colour: COLOUR.frame };
  const at = (/** @type {number} */ side, /** @type {number} */ share) => [
    0,
    lerp(side * foot, 0, share),
    lerp(low, hang, share),
  ];
  return {
    limbs: [...[-1, 1].map((side) => rod(at(side, 0), at(side, 1), look)), rod(at(-1, brace), at(1, brace), look)],
  };
};
/**
 * A cabin's carriage from its joint on the track rope: the dark beam the rope runs through and its wheels either side of the rope, the beam as long as the tram's per wheel, which its layer turns along the rope's slope there, so it follows the rope as a gondola's grip does while the cabin hangs plumb below.
 * @param {number} wheels - its wheels either side of the rope
 * @returns {Mesh} the carriage
 */
const carriageOf = (wheels) => {
  const length = (wheels * TRAM_HANGER_M.length) / TRAM_HANGER_M.wheels;
  return meshOf({
    boxes: [
      centredBox(
        { x: TRAM_HANGER_M.wide / 2, y: length / 2, z0: -TRAM_HANGER_M.deep, z1: TRAM_HANGER_M.above },
        COLOUR.carriage,
      ),
    ],
    prisms: Array.from({ length: wheels }, (_unused, k) => -length / 2 + ((k + HALF) * length) / wheels).flatMap((y) =>
      [-1, 1].map((side) =>
        wheel({
          x: side * (TRAM_HANGER_M.wide + TRAM_HANGER_M.wheelThick) * HALF,
          y,
          z: 0,
          r: TRAM_HANGER_M.wheelR,
          thick: TRAM_HANGER_M.wheelThick,
          colour: COLOUR.sheave,
        }),
      ),
    ),
  });
};
// CHOICE rendering, owner request: a tram's carriage runs on its four wheels either side of the rope, a 3S lift's, between a gondola's grip and a tram's carriage, on two.
const TRAM_CARRIAGE_MESH = carriageOf(TRAM_HANGER_M.wheels);
const THREE_S_CARRIAGE_MESH = carriageOf(2);
// The tram cabins built so far by their hang, as each lift's cabins are first drawn.
/** @type {Map<number, {body: Mesh, glass: Mesh}>} */
const TRAM_CABINS = new Map();

/**
 * The tram's cabin hanging from its carriage on its track rope.
 * @param {number} hang - how far below the rope its bottom hangs, m
 * @returns {{body: Mesh, glass: Mesh}} its body and glass
 */
const tramCabinOf = (hang) =>
  memo(TRAM_CABINS, hang, () => {
    const { body, glass } = tramParts();
    return { body: meshOf(parts([body, tramHangerParts(hang)])), glass: meshOf(glass) };
  });
// The tram cabin's body alone, which the ride camera frames, its hanger reaching up to the rope however far it hangs.
const TRAM_FRAMED = meshOf(tramParts().body);

// CHOICE rendering: a surface lift's hanger hangs from its grip on the rope: a recoil box this wide and tall under the grip, its cord drawn in this far, and a stem this long, at whose foot a T-bar carries its crossbar this wide either side and a J-bar, the very same hanger, a small round plate this large instead, which its one skier takes between the legs; every bar and plate this thick and this high above the snow while it tows a skier, m.
const HANGER_M = Object.freeze({
  box: 0.18,
  boxTall: 0.45,
  cord: 0.4,
  cordR: 0.012,
  half: 0.5,
  thick: 0.03,
  stem: 0.3,
  plate: 0.1,
  hip: 0.7,
});
// How far below the rope a hanger's recoil box ends, where its cord comes out, m.
export const HANGER_BOX_BELOW_M = GRIP_M / 2 + HANGER_M.boxTall;
/**
 * A hanger's foot under its stem by the persons it tows, its top at a height: a J-bar's small round plate for one, a T-bar's crossbar either side for two.
 * @type {Readonly<Record<string, (bottom: number) => Partial<Parts>>>}
 */
const HANGER_FEET = Object.freeze({
  1: (bottom) =>
    columnParts(
      { x: 0, r0: HANGER_M.plate, r1: HANGER_M.plate, z0: bottom - HANGER_M.thick, z1: bottom, capped: true },
      COLOUR.metal,
    ),
  2: (bottom) => ({
    boxes: [centredBox({ x: HANGER_M.half, y: HANGER_M.thick, z0: bottom - HANGER_M.thick, z1: bottom }, COLOUR.metal)],
  }),
});
// The persons a surface lift's hanger tows, one per hanger the simulator draws, which the planner's carrier sizes name.
export const HANGER_SIZES = Object.freeze(Object.keys(HANGER_FEET).map(Number));
/**
 * A hanger's stem and its foot by the persons it tows, the stem's top at a height.
 * @param {number} persons - the persons it tows, one on a J-bar, two on a T-bar
 * @param {number} top - the stem's top, m
 * @returns {Partial<Parts>} the stem and its foot
 */
const towBarParts = (persons, top) =>
  parts([
    { boxes: [centredBox({ x: HANGER_M.thick, y: HANGER_M.thick, z0: top - HANGER_M.stem, z1: top }, COLOUR.metal)] },
    lookup(HANGER_FEET, String(persons), "hanger")(top - HANGER_M.stem),
  ]);
/**
 * A hanger's grip on the rope at a height and its recoil box under it.
 * @param {number} rope - the rope's height above the hanger's point, m
 * @returns {Partial<Parts>} the head
 */
const towHeadParts = (rope) => ({
  boxes: [
    gripBox(rope, 0),
    centredBox(
      { x: HANGER_M.box / 2, y: HANGER_M.box / 2, z0: rope - HANGER_BOX_BELOW_M, z1: rope - GRIP_M / 2 },
      COLOUR.metal,
    ),
  ],
});
// The waiting hangers built so far by the persons they tow and their hang, as each lift's hangers are first drawn.
/** @type {Map<string, Mesh>} */
const HANGERS = new Map();

/**
 * A surface lift's hanger waiting for a skier, hanging from its grip on the rope a height above its point: its head with its T-bar or J-bar close under the box on its drawn-in cord; the persons are one of the hanger sizes the state names, checked as the lift is ridden.
 * @param {number} persons - the persons it tows
 * @param {number} hang - how far below the rope its point hangs, m
 * @returns {Mesh} the hanger
 */
export const hangerOf = (persons, hang) =>
  memo(HANGERS, `${String(persons)}:${String(hang)}`, () => {
    const stowed = hang - HANGER_BOX_BELOW_M - HANGER_M.cord;
    const cord = rod([0, 0, hang - HANGER_BOX_BELOW_M], [0, 0, stowed], { r: HANGER_M.cordR, colour: COLOUR.frame });
    return meshOf(parts([towHeadParts(hang), { limbs: [cord] }, towBarParts(persons, stowed)]));
  });
// The guest's own hanger: its head from the grip on the rope, placed at the rope, and its T-bar or J-bar at the guest's hips on the snow by the persons it tows, its cord drawn out between them.
export const TOW_HEAD_MESH = meshOf(towHeadParts(0));
export const TOW_BARS = Object.freeze(
  HANGER_SIZES.map((persons) => ({ persons, mesh: meshOf(towBarParts(persons, HANGER_M.hip + HANGER_M.stem)) })),
);
export const TOW_CORD = Object.freeze({
  r: HANGER_M.cordR,
  hex: COLOUR.frame,
  end: HANGER_M.hip + HANGER_M.stem,
});

// --- towers ---------------------------------------------------------------------------------------------------------

// CHOICE rendering: a tower's round column tapering from 0.9 m at its foot to 0.6 m at its top, of 1 m, which its layer stretches up to its crossarm and draws at its type's share of this thickness, and every carrier passing a tower, column or lattice, at least this far clear, m.
const COLUMN_M = Object.freeze({ foot: 0.45, top: 0.3, clear: 0.05 });
export const COLUMN_MESH = meshOf(
  columnParts({ x: 0, r0: COLUMN_M.foot, r1: COLUMN_M.top, z0: 0, z1: 1, capped: true }, COLOUR.column),
);
// CHOICE rendering: a tower's concrete plinth 1.2 m square whose level top stands its type's plinth height above the snow drawn under the tower, its steel starting on it, and the red wrap pad 2.4 m tall round the plinth of a tower within the merge distance of a piste and of every surface lift's tower, from the snow up, drawn at its tower's share of this thickness, m; owner rule: a lattice tower so near a piste wears one as thick round each of its footings, from the snow under its leg up to this far below the footing's level top, m; owner rule: the plinth reaches 50 m into the ground, so a tower on a slope or one drawn before the graded terrain under it never floats, and it never changes the terrain.
const PLINTH_M = Object.freeze({ half: 0.6, sink: 50 });
export const PAD_M = Object.freeze({ r: 0.95, tall: 2.4, belowTop: 1 });

// A tower's plinth from its level top, where its layer places it, down into the ground.
export const PLINTH_MESH = meshOf({
  boxes: [centredBox({ x: PLINTH_M.half, y: PLINTH_M.half, z0: -PLINTH_M.sink, z1: 0 }, COLOUR.plinth)],
});
// A tower's pad round its plinth from the snow up, placed at the snow under the tower.
export const PAD_MESH = meshOf(
  columnParts({ x: 0, r0: PAD_M.r, r1: PAD_M.r, z0: 0, z1: PAD_M.tall, capped: true }, COLOUR.pad),
);
// CHOICE rendering: the head of a tower, the rope at its height, one simple style on every lift, its layer turning it along the rope's slope there: a box-beam crossarm between the two ropes, reaching this far beyond each, on a collar on its column, and under each rope a short dark rocker along the rope carrying two sheaves, their tops at the rope, so the rope rests on them; a compression head is the same mirrored over the rope, the sheaves' bottoms at the rope and its column rising past the rope to its crossarm, and a combined head carries both; the column ends inside the crossarm, m.
const HEAD_M = Object.freeze({
  armOut: 0.14,
  armY: 0.22,
  armZ0: -1.15,
  armZ1: -0.75,
  collar: 0.35,
  collarZ0: -1.35,
  rocker: 0.9,
  rockerThick: 0.1,
  rockerZ0: -0.8,
  rockerZ1: -0.45,
  sheaveR: 0.3,
  sheaveThick: 0.14,
});
// The middle of a head's crossarm below the rope, where its column ends, m.
const ARM_MIDDLE_M = (HEAD_M.armZ0 + HEAD_M.armZ1) / 2;

/**
 * A tower head's crossarm, collar and, under each rope, its rocker with two sheaves, on one side of the rope: below it, the sheaves' tops at the rope, or mirrored above it, their bottoms at the rope.
 * @param {1 | -1} side - 1 above the rope, -1 below it
 * @param {number} gauge - the lift's gauge, its ropes this far apart, m
 * @returns {Partial<Parts>} the parts
 */
const towerHeadParts = (side, gauge) => {
  const span = (/** @type {number} */ a, /** @type {number} */ b) => ({
    z0: Math.min(-side * a, -side * b),
    z1: Math.max(-side * a, -side * b),
  });
  const ends = [-1, 1].map((end) => (end * gauge) / 2);
  return {
    boxes: [
      centredBox(
        { x: gauge / 2 + HEAD_M.armOut, y: HEAD_M.armY, ...span(HEAD_M.armZ0, HEAD_M.armZ1) },
        COLOUR.crossarm,
      ),
      centredBox({ x: HEAD_M.collar, y: HEAD_M.collar, ...span(HEAD_M.collarZ0, HEAD_M.armZ0) }, COLOUR.column),
      ...ends.map((x) => {
        const { z0, z1 } = span(HEAD_M.rockerZ0, HEAD_M.rockerZ1);
        return box(
          [x - HEAD_M.rockerThick / 2, -HEAD_M.rocker, z0],
          [x + HEAD_M.rockerThick / 2, HEAD_M.rocker, z1],
          COLOUR.sheave,
        );
      }),
    ],
    prisms: ends.flatMap((x) =>
      [-1, 1].map((along) =>
        wheel({
          x,
          y: (along * HEAD_M.rocker) / 2,
          z: side * HEAD_M.sheaveR,
          r: HEAD_M.sheaveR,
          thick: HEAD_M.sheaveThick,
          colour: COLOUR.sheave,
        }),
      ),
    ),
  };
};

/**
 * Which sides of the rope a tower's head holds it from: a support head from below, a compression head from above, a combined head both ways.
 * @type {Readonly<Record<import("./protocol.mjs").TowerHold, ReadonlyArray<1 | -1>>>}
 */
const HOLD_SIDES = Object.freeze({ support: [-1], compression: [1], combined: [-1, 1] });
// The heads built so far by how they hold the rope and their lift's gauge.
/** @type {Map<string, {mesh: Mesh, drop: number}>} */
const HEADS = new Map();

/**
 * The head of a column tower by how it holds the rope and its lift's gauge, and how far below the rope its column ends, m, negative above it.
 * @param {import("./protocol.mjs").TowerHold} hold - how it holds the rope
 * @param {number} gauge - the lift's gauge, m
 * @returns {{mesh: Mesh, drop: number}} the head
 */
export const towerHeadOf = (hold, gauge) =>
  memo(HEADS, `${hold}|${String(gauge)}`, () => {
    const sides = lookup(HOLD_SIDES, hold, "tower hold");
    return {
      mesh: meshOf(parts(sides.map((side) => towerHeadParts(side, gauge)))),
      drop: -Math.max(...sides) * Math.abs(ARM_MIDDLE_M),
    };
  });
// CHOICE rendering: an aerial tram's tower is a steel lattice tower (Fachwerkstütze, as the towers of the Zermatt Matterhorn trams) of four round legs 24 cm thick: from a square 1.5 m wide under its head they taper out gently by this much per metre down to its knee this far below its head, where the carriers pass beside them, and below the knee they splay out ever wider to a foot this share of the tower's height wide; each leg stands on a concrete footing 0.8 m square as deep in the ground as a column's plinth, all four with one level top a plinth's height above the highest snow under the feet, so every leg stands clear of the snow, and in each of its bays about 5 m tall a strut across each face at its top and two diagonals crossing in each face, 10 cm thick, m.
const LATTICE_M = Object.freeze({
  top: 0.75,
  taper: 0.02,
  knee: 14,
  footShare: 0.22,
  leg: 0.12,
  brace: 0.05,
  bay: 5,
  footing: 0.4,
});
// CHOICE rendering: a lattice tower's head, the rope at its height, its layer turning it along the rope's slope there: a box girder across between the two ropes, reaching this far beyond each, as deep along as the tower's top, this far below the rope, and under each rope the track rope's dark saddle, a shoe this long either side along the rope and this thick whose top curves down this far from the rope to its ends, standing in the girder, m.
const LATTICE_HEAD_M = Object.freeze({
  armOut: 0.3,
  armZ0: -1.5,
  armZ1: -0.7,
  saddleSag: 0.3,
  saddleHalf: 1.5,
  saddleThick: 0.16,
  saddleSteps: 6,
});
// A lattice tower's legs reach up into the middle of its girder, this far below the rope, m.
export const LATTICE_DROP_M = -(LATTICE_HEAD_M.armZ0 + LATTICE_HEAD_M.armZ1) / 2;

/**
 * How far a lattice tower's legs stand out from its axis at a depth below its top: tapering gently down to its knee, then splaying out ever wider to its foot, m.
 * @param {number} depth - metres below its top
 * @param {number} height - the tower's height, m
 * @returns {number} the half spread of its legs' axes
 */
const latticeHalf = (depth, height) => {
  const shaft = (/** @type {number} */ d) => LATTICE_M.top + LATTICE_M.taper * d;
  // Below the knee the legs splay out on a parabola to the foot's spread, a tower no taller than its knee not at all.
  const splay = Math.max(LATTICE_M.footShare * HALF * height - shaft(height), 0);
  const share = Math.max(depth - LATTICE_M.knee, 0) / Math.max(height - LATTICE_M.knee, LATTICE_M.bay);
  return shaft(depth) + splay * share * share;
};

/**
 * The four corners of a lattice tower's square plan at a height, the legs' points there.
 * @param {number} half - the half spread of its legs there, m
 * @param {number} z - the height, m
 * @returns {number[][]} the corners, counter-clockwise from the front right
 */
const latticeCorners = (half, z) => [
  [half, half, z],
  [-half, half, z],
  [-half, -half, z],
  [half, -half, z],
];

// The lattice bodies built so far by their bays, each with the footings under its legs.
/** @type {Map<string, {mesh: Mesh, footings: Mesh}>} */
const LATTICES = new Map();

/**
 * A lattice tower's body of whole bays, each a bay tall, its foot at the origin: its four legs splaying out down to their foot, and in each bay a strut across each face at its top and two diagonals crossing in each face; and its footings, one under each leg's foot, sunk as deep as a column's plinth, so a tower on drawn terrain lower than the planner's never floats.
 * @param {number} bays - its bays
 * @returns {{mesh: Mesh, footings: Mesh}} the body and its footings
 */
const latticeMesh = (bays) =>
  memo(LATTICES, String(bays), () => {
    const height = bays * LATTICE_M.bay;
    const levels = Array.from({ length: bays + 1 }, (_unused, k) => {
      const z = k * LATTICE_M.bay;
      return latticeCorners(latticeHalf(height - z, height), z);
    });
    const legLook = { r: LATTICE_M.leg, colour: COLOUR.column };
    const braceLook = { r: LATTICE_M.brace, colour: COLOUR.column };
    const foot = itemAt(levels, 0);
    // Each face of the plan between a corner and the next one round.
    const faces = foot.map((_corner, a) => ({ a, b: (a + 1) % foot.length }));
    return {
      mesh: meshOf({
        limbs: levels.slice(1).flatMap((level, k) => {
          const below = itemAt(levels, k);
          return [
            ...level.map((corner, c) => rod(itemAt(below, c), corner, legLook)),
            ...faces.flatMap(({ a, b }) => [
              rod(itemAt(level, a), itemAt(level, b), braceLook),
              rod(itemAt(below, a), itemAt(level, b), braceLook),
              rod(itemAt(below, b), itemAt(level, a), braceLook),
            ]),
          ];
        }),
      }),
      footings: meshOf({
        boxes: foot.map(([x = 0, y = 0]) =>
          box(
            [x - LATTICE_M.footing, y - LATTICE_M.footing, -PLINTH_M.sink],
            [x + LATTICE_M.footing, y + LATTICE_M.footing, 0],
            COLOUR.plinth,
          ),
        ),
      }),
    };
  });

/**
 * The lattice body of a tower this tall from its foot up to its girder: its mesh of whole bays about a bay tall each, at least one, the footings under its legs from their level top down, how far its legs' feet stand out from its axis, m, and how much its layer stretches it up to the height, so every bay keeps nearly its own proportions.
 * @param {number} height - metres
 * @returns {{bays: number, mesh: Mesh, footings: Mesh, feet: number, stretch: number}} the body
 */
export const latticeBodyOf = (height) => {
  const bays = Math.max(1, Math.round(height / LATTICE_M.bay));
  return {
    bays,
    ...latticeMesh(bays),
    feet: latticeHalf(bays * LATTICE_M.bay, bays * LATTICE_M.bay),
    stretch: height / (bays * LATTICE_M.bay),
  };
};
// The saddle's shoe in the plane along the rope and up: its top curving down from the rope to its ends, closed by its chord in the girder.
const SADDLE_SHOE = [
  ...Array.from({ length: LATTICE_HEAD_M.saddleSteps + 1 }, (_unused, k) => {
    const y = LATTICE_HEAD_M.saddleHalf * (1 - (2 * k) / LATTICE_HEAD_M.saddleSteps);
    return /** @type {[number, number]} */ ([y, -LATTICE_HEAD_M.saddleSag * (y / LATTICE_HEAD_M.saddleHalf) ** 2]);
  }),
  /** @type {[number, number]} */ ([-LATTICE_HEAD_M.saddleHalf, -LATTICE_DROP_M]),
  /** @type {[number, number]} */ ([LATTICE_HEAD_M.saddleHalf, -LATTICE_DROP_M]),
];
// The lattice heads built so far by their lift's gauge.
/** @type {Map<number, Mesh>} */
const LATTICE_HEADS = new Map();

/**
 * A lattice tower's head for its lift's gauge: its girder and the track ropes' saddles on it.
 * @param {number} gauge - the lift's gauge, its ropes this far apart, m
 * @returns {Mesh} the head
 */
export const latticeHeadOf = (gauge) =>
  memo(LATTICE_HEADS, gauge, () =>
    meshOf({
      boxes: [
        centredBox(
          {
            x: gauge / 2 + LATTICE_HEAD_M.armOut,
            y: LATTICE_M.top + LATTICE_M.leg,
            z0: LATTICE_HEAD_M.armZ0,
            z1: LATTICE_HEAD_M.armZ1,
          },
          COLOUR.crossarm,
        ),
      ],
      prisms: [-1, 1].map((side) => ({
        points: SADDLE_SHOE,
        u: /** @type {const} */ (1),
        v: /** @type {const} */ (2),
        w: /** @type {const} */ (0),
        w0: (side * gauge) / 2 - LATTICE_HEAD_M.saddleThick / 2,
        w1: (side * gauge) / 2 + LATTICE_HEAD_M.saddleThick / 2,
        colour: COLOUR.sheave,
      })),
    }),
  );

// --- stations -------------------------------------------------------------------------------------------------------

// A station is built for this gauge, m, and stretched across and along to each lift's own.
export const TERMINAL_GAUGE_M = 5;
/**
 * A station's plan as the planner sends it: how far it reaches behind the line's end and along the line, and its half width, m.
 * @typedef {import("./protocol.mjs").StationPlan} StationPlan
 */

// CHOICE rendering: the one raised hood of every chairlift and gondola station, and scaled up of every 3S station, after the Leitner hood on its single column: owner rule, a rounded rectangle over the planner's plan, as wide along its whole length as the plan, never narrowing in plan and never wider than the station's platform, its corners rounded by this share of the smaller of its half width and half length in this many sides; from its underside up a pale shell rounded in by this much, one coloured stripe from this height to this one, a dark window band near its top from this height to this one, and a roof rounded in by this much at this height; its underside lies this far below the rope's level run through it, fixed to the rope, so the rope enters it at its end and runs inside its body to the line's end and the carriers swing round under it at boarding height, m. Owner rule: it rests on a rectangular concrete pillar under its body, this far ahead of the line's end and this wide across and along, and on one round pillar at its exit side, this share of a tower's column across, where the planner's carriers start to change speed, on a concrete plinth whose level top stands this far above the snow, m.
export const HOOD = Object.freeze({
  round: 0.9,
  sides: 6,
  footIn: 0.35,
  stripeFrom: 0.5,
  stripeTo: 0.9,
  windowFrom: 1.7,
  windowTo: 2.2,
  roofIn: 1.2,
  tall: 2.8,
  belowRope: 0.8,
  column: 0.7,
  pillar: Object.freeze({ ahead: 2.5, across: 0.7, along: 1.1 }),
  plinth: 0.5,
});
// The hood's concrete pillar, its foot at the snow, which its layer stretches up to the hood's underside.
export const HOOD_PILLAR_MESH = meshOf({
  boxes: [centredBox({ x: HOOD.pillar.across, y: HOOD.pillar.along, z0: 0, z1: 1 }, COLOUR.concrete)],
});

// How far a hood's supports on its centre line, its concrete pillar and its round pillar, reach across from the line, m, which every carrier swings round beside.
const HOOD_CORE_M = Math.max(HOOD.pillar.across, HOOD.column * COLUMN_M.foot);

/**
 * The radius of a hood's corners: a share of the smaller of its plan's half width and half length, so the corners never meet, m.
 * @param {StationPlan} plan - the planner's plan, whose half width the hood takes, never wider than the station's platform
 * @returns {number} metres
 */
const hoodCorner = ({ back, front, half }) => HOOD.round * Math.min(half, (front + back) / 2);

/**
 * The outline of a hood's plan: a rounded rectangle of the plan's one width from behind the line's end to along the line.
 * @param {StationPlan} plan - the planner's plan
 * @returns {Outline} the outline
 */
const hoodOutline = (plan) =>
  movedOutline(
    roundedRect({ x: plan.half, y: (plan.front + plan.back) / 2, r: hoodCorner(plan), sides: HOOD.sides }),
    0,
    (plan.front - plan.back) / 2,
  );

// The hoods built so far by their plans and scales.
/** @type {Map<string, Mesh>} */
const HOODS = new Map();

/**
 * The raised hood over its plan, its origin at the line's end on its underside: the one hood scaled up to its plan, its heights and insets as much, a 3S lift's larger than a chairlift's or a gondola's.
 * @param {StationPlan} plan - the planner's plan of the hood
 * @param {number} scale - its scale of the one hood
 * @returns {Mesh} the hood
 */
export const hoodOf = (plan, scale) =>
  memo(HOODS, `${String(plan.back)}|${String(plan.front)}|${String(plan.half)}|${String(scale)}`, () => {
    const outline = hoodOutline({
      ...plan,
      back: plan.back / scale,
      front: plan.front / scale,
      half: plan.half / scale,
    });
    const band = (/** @type {[number, number]} */ heights, /** @type {string} */ colour) =>
      wall(outline, heights, [colour, colour]);
    const hood = meshOf({
      lofts: [
        [
          { outline: grown(outline, -HOOD.footIn), z: 0, tilt: EDGE_TILT.down, colour: COLOUR.shell },
          { outline, z: HOOD.footIn, tilt: 0, colour: COLOUR.shell },
          { outline, z: HOOD.stripeFrom, tilt: 0, colour: COLOUR.shell },
        ],
        band([HOOD.stripeFrom, HOOD.stripeTo], COLOUR.skirt),
        band([HOOD.stripeTo, HOOD.windowFrom], COLOUR.shell),
        band([HOOD.windowFrom, HOOD.windowTo], COLOUR.window),
        [
          { outline, z: HOOD.windowTo, tilt: 0, colour: COLOUR.shell },
          { outline: grown(outline, -HOOD.roofIn), z: HOOD.tall, tilt: EDGE_TILT.roof, colour: COLOUR.shell },
        ],
      ],
      caps: [
        { outline: grown(outline, -HOOD.footIn), z: 0, facing: "down", colour: COLOUR.shell },
        { outline: grown(outline, -HOOD.roofIn), z: HOOD.tall, facing: "up", colour: COLOUR.shell },
      ],
    });
    return scaledMesh(hood, scale);
  });

/**
 * The scale a station kind's hood is drawn at: the one hood of a chairlift and a gondola, a 3S lift's in its hall scaled up as its cabin.
 * @param {LiftLook["station"]} kind - a station kind with a hood
 * @returns {number} the scale
 */
export const hoodScale = (kind) => {
  switch (kind) {
    case "housing": {
      return 1;
    }
    case "hall_hood": {
      return THREE_S_SCALE;
    }
    case "wheel":
    case "hall": {
      throw new Error(`unreachable: a ${kind} station has no hood`);
    }
    default: {
      throw unreachable(kind);
    }
  }
};
// CHOICE rendering: a surface lift's bull wheel lies open at rope height on its column, as wide as the gauge: a dark rim ring this wide and tall, and a pale hub this wide on eight pale spokes this thick, m; it always lies level (owner rule), whatever its line's slope.
const BULL_M = Object.freeze({
  rim: 0.25,
  halfZ: 0.125,
  hub: 0.4,
  spoke: 0.06,
  spokes: 8,
});
const BULL_R = TERMINAL_GAUGE_M / 2;
const BULL_RINGS = [circle(BULL_R, ORIGIN), circle(BULL_R - BULL_M.rim, ORIGIN)];
export const BULL_WHEEL_MESH = meshOf({
  lofts: [
    ...BULL_RINGS.map((ring) => wall(ring, [-BULL_M.halfZ, BULL_M.halfZ], [COLOUR.bullWheel, COLOUR.bullWheel])),
    ...[-1, 1].map((side) =>
      BULL_RINGS.toReversed().map((outline) => ({
        outline,
        z: side * BULL_M.halfZ,
        tilt: side * QUARTER_TURN,
        colour: COLOUR.bullWheel,
      })),
    ),
  ],
  limbs: [
    ...Array.from({ length: BULL_M.spokes }, (_unused, k) => {
      const angle = (2 * Math.PI * k) / BULL_M.spokes;
      const r = BULL_R - BULL_M.rim;
      return rod([0, 0, 0], [r * Math.cos(angle), r * Math.sin(angle), 0], { r: BULL_M.spoke, colour: COLOUR.hub });
    }),
    rod([0, 0, -BULL_M.halfZ * 2], [0, 0, BULL_M.halfZ * 2], { r: BULL_M.hub, colour: COLOUR.hub }),
  ],
});
// CHOICE rendering: a ski tunnel's portal, drawn comic style as an arch in the rock: a rounded boulder this far across either side, this tall and this deep into the hill, by the owner's design deep enough that the portal comes out of the mountain even where the ground behind it is flat, a dark opening this far across either side whose round arch springs at this height, framed by a ring of stones of this radius, and its curves of this many sides, m; its opening faces along its heading, out of the tunnel.
const PORTAL_M = Object.freeze({ rockHalf: 7, rockTall: 9, rockDeep: 20, half: 3, spring: 2, stone: 0.6, sides: 12 });
const PORTAL_COLOUR = Object.freeze({ rock: "#8a8176", hole: "#111417", stone: "#bdb5a8" });

/**
 * An arch's outline across and up: its two feet on the ground and a half ellipse over them springing at a height.
 * @param {{half: number, spring: number, rise: number}} arch - its half width, where its curve springs and how far the curve rises, m
 * @returns {[number, number][]} the outline, counterclockwise from its right foot
 */
const archOutline = ({ half, spring, rise }) => [
  [half, 0],
  ...Array.from({ length: PORTAL_M.sides + 1 }, (_unused, k) => {
    const angle = (Math.PI * k) / PORTAL_M.sides;
    return /** @type {[number, number]} */ ([half * Math.cos(angle), spring + rise * Math.sin(angle)]);
  }),
  [-half, 0],
];
const PORTAL_OPENING = archOutline({ half: PORTAL_M.half, spring: PORTAL_M.spring, rise: PORTAL_M.half });
export const PORTAL_MESH = meshOf({
  prisms: [
    {
      points: archOutline({ half: PORTAL_M.rockHalf, spring: 0, rise: PORTAL_M.rockTall }),
      u: 0,
      v: 2,
      w: 1,
      w0: -PORTAL_M.rockDeep,
      w1: -PORTAL_M.stone,
      colour: PORTAL_COLOUR.rock,
    },
    {
      points: PORTAL_OPENING,
      u: 0,
      v: 2,
      w: 1,
      w0: -PORTAL_M.rockDeep,
      w1: -PORTAL_M.stone / 2,
      colour: PORTAL_COLOUR.hole,
    },
  ],
  ...bentTube(
    PORTAL_OPENING.map(([x, z]) => [x, 0, z]),
    { r: PORTAL_M.stone, colour: PORTAL_COLOUR.stone },
  ),
});
// CHOICE rendering: a station's name in black capitals on its walls, 2 cm proud of them, in one band as tall on every station, a hood's pale band between its stripe and its windows: on both sides of a hood along half its length in the middle of its straight sides; on a hall's pale bands along both its sides along half its length in the middle, and across its back wall between its columns, the band's middle this high up, above its carriages, m.
const STATION_NAME_M = Object.freeze({
  proud: 0.02,
  band: HOOD.windowFrom - HOOD.stripeTo,
  hallMiddle: 12.4,
});
// CHOICE rendering: the station of an aerial tram, an open hall over the planner's plan, its origin at the line's end on the snow, which is its floor, its front towards the line open, drawn with few parts and no two faces in one plane, so nothing flickers: a roof this thick, pale metal over a warm wooden soffit this thick, overhanging the front by this much and rising from this height over its back towards its exit; under it a back wall this thick of glass on a concrete base this deep, deeper than the wall so the ropes' anchors sit in it, and this high, and this many steel V columns along each side this far in from it, each a pair of legs tapering from this thick at the roof to this thick at their one foot on a concrete plinth as high as the base and this wide; along each side and across the back a pale metal band this thick and this far taller than its name band, glass this thick above the side bands up to the roof, and the sides open below them; glass and legs reach into the roof, the bands and the plinths, m.
export const HALL_M = Object.freeze({
  wall: 0.5,
  baseDeep: 0.8,
  base: 3,
  top: 14,
  roof: 0.6,
  soffit: 0.12,
  overhang: 3,
  columns: 3,
  inset: 0.5,
  columnTop: 0.4,
  column: 0.22,
  spread: 2,
  plinth: 0.7,
  bandThick: 0.3,
  bandPad: 0.4,
  glass: 0.06,
});
// CHOICE rendering: a hall's track ropes, drawn this thick, run level from the line's end into the hall to their saddles this far ahead of the back wall: dark shoes this thick whose tops curve the rope down on an arc this large through this angle, and a little ahead of it, in this many steps, this deep under the arc's end, each on a steel bracket from the back wall of two cheeks this thick either side of the rope and this deep under the shoe; from its shoe each rope runs down to its anchor, a concrete drum this large and wide on a console this deep on the back wall, its middle this far below the rope, m and degrees.
const HALL_ROPE_M = Object.freeze({
  r: 0.04,
  saddleAhead: 5,
  shoeThick: 0.35,
  saddleR: 3,
  saddleDeg: 60,
  saddleLeadDeg: 10,
  saddleSteps: 8,
  shoeDeep: 0.3,
  cheek: 0.12,
  bracket: 0.5,
  drumR: 0.8,
  drumWide: 0.9,
  console: 0.6,
  drumDown: 6,
});
// The halls built so far by their plans, and their track ropes' saddles by their plans and gauges.
/** @type {Map<string, {hall: Mesh, glass: Mesh, footing: Mesh}>} */
const HALLS = new Map();
/** @type {Map<string, Mesh>} */
const SADDLES = new Map();

/**
 * The height of a hall's roof underside along its plan, rising from its back towards its exit, its top at the front the planner's top, so the roof rises at the planner's station rope angle.
 * @param {StationPlan} plan - the planner's plan
 * @returns {(y: number) => number} the underside's height at a distance along the line from its end, m
 */
export const hallRoofAt = ({ back, front, top }) => {
  const slope = (top - HALL_M.top - HALL_M.roof) / (back + front);
  return (/** @type {number} */ y) => HALL_M.top + (y + back) * slope;
};

/**
 * A prism in the plane along the line and up between two heights at each end, across between two values.
 * @param {{y0: number, y1: number, z0: [number, number], z1: [number, number], w0: number, w1: number}} span - its ends along, its bottom and top at each end and its sides across, m
 * @param {string} colour - its colour
 * @returns {Prism} the prism
 */
const alongPrism = ({ y0, y1, z0, z1, w0, w1 }, colour) => ({
  points: [
    /** @type {[number, number]} */ ([y0, z0[0]]),
    /** @type {[number, number]} */ ([y1, z0[1]]),
    /** @type {[number, number]} */ ([y1, z1[1]]),
    /** @type {[number, number]} */ ([y0, z1[0]]),
  ],
  u: 1,
  v: 2,
  w: 0,
  w0,
  w1,
  colour,
});

/**
 * Where a hall's V columns stand along its sides, from just ahead of its back wall to its front, m.
 * @param {StationPlan} plan - the planner's plan
 * @returns {number[]} each column's foot along the line from its end
 */
const hallColumnsAlong = ({ back, front }) => {
  const [first, last] = [HALL_M.wall + HALL_M.spread - back, front];
  return Array.from({ length: HALL_M.columns }, (_unused, k) => lerp(first, last, k / (HALL_M.columns - 1)));
};

/**
 * The open hall over a station's plan, its glass, and its concrete from its back wall's base and its columns' plinths down into the ground, which casts no shadow.
 * @param {StationPlan} plan - the planner's plan
 * @returns {{hall: Mesh, glass: Mesh, footing: Mesh}} the meshes
 */
export const hallOf = (plan) =>
  memo(HALLS, `${String(plan.back)}|${String(plan.front)}|${String(plan.half)}|${String(plan.top)}`, () => {
    const [back, front, half] = [-plan.back, plan.front, plan.half];
    // The roof rises from the back towards the exit to the planner's top, its underside at this height along.
    const under = hallRoofAt(plan);
    const eaves = front + HALL_M.overhang;
    const band = [
      STATION_NAME_M.hallMiddle - STATION_NAME_M.band / 2 - HALL_M.bandPad,
      STATION_NAME_M.hallMiddle + STATION_NAME_M.band / 2 + HALL_M.bandPad,
    ];
    const [low, high] = [itemAt(band, 0), itemAt(band, 1)];
    const inner = back + HALL_M.wall;
    const column = half - HALL_M.inset;
    const sides = [-1, 1];
    const roof = (/** @type {number} */ z0, /** @type {number} */ z1, /** @type {string} */ colour) =>
      alongPrism(
        {
          y0: back,
          y1: eaves,
          z0: [under(back) + z0, under(eaves) + z0],
          z1: [under(back) + z1, under(eaves) + z1],
          w0: -half,
          w1: half,
        },
        colour,
      );
    // The side bands run on from the back band's inner face, so the bands meet but share no face.
    const hall = meshOf({
      boxes: [
        box([-half, back, low], [half, inner, high], COLOUR.shell),
        ...sides.map((side) =>
          box(
            [Math.min(side * half, side * (half - HALL_M.bandThick)), inner, low],
            [Math.max(side * half, side * (half - HALL_M.bandThick)), front, high],
            COLOUR.shell,
          ),
        ),
      ],
      prisms: [roof(0, HALL_M.soffit, COLOUR.soffit), roof(HALL_M.soffit, HALL_M.roof, COLOUR.roof)],
      limbs: sides.flatMap((side) =>
        hallColumnsAlong(plan).flatMap((y) =>
          [-1, 1].map((way) => {
            const top = y + way * HALL_M.spread;
            return limbOf(
              [side * column, y, HALL_M.base - HALL_M.soffit],
              [side * column, top, under(top) + HALL_M.soffit / 2],
              { r0: HALL_M.column, r1: HALL_M.columnTop, colour: COLOUR.steel },
            );
          }),
        ),
      ),
    });
    const pane = half - HALL_M.bandThick / 2;
    const into = HALL_M.roof / 2;
    return {
      hall,
      glass: meshOf({
        prisms: sides.map((side) =>
          alongPrism(
            {
              y0: inner,
              y1: front - HALL_M.glass,
              z0: [high - HALL_M.bandPad / 2, high - HALL_M.bandPad / 2],
              z1: [under(inner) + into, under(front) + into],
              w0: side * pane - HALL_M.glass / 2,
              w1: side * pane + HALL_M.glass / 2,
            },
            COLOUR.glassTop,
          ),
        ),
        boxes: [
          box(
            [HALL_M.glass - half, back + (HALL_M.wall - HALL_M.glass) / 2, HALL_M.base - HALL_M.bandPad],
            [half - HALL_M.glass, back + (HALL_M.wall + HALL_M.glass) / 2, under(back) + into],
            COLOUR.glassTop,
          ),
        ],
      }),
      footing: meshOf({
        boxes: [
          box([-half, back, -PLINTH_M.sink], [half, back + HALL_M.baseDeep, HALL_M.base], COLOUR.concrete),
          ...sides.flatMap((side) =>
            hallColumnsAlong(plan).map((y) =>
              box(
                [side * column - HALL_M.plinth / 2, y - HALL_M.plinth / 2, -PLINTH_M.sink],
                [side * column + HALL_M.plinth / 2, y + HALL_M.plinth / 2, HALL_M.base],
                COLOUR.concrete,
              ),
            ),
          ),
        ],
      }),
    };
  });

/**
 * A hall's track rope in the plane along the line and up from the line's end at the rope's height: it runs on straight from the line into the hall, at the line's slope there, until it rests on its saddle's shoe where the shoe's arc runs at that slope, so it bends nowhere before the shoe, then over the shoe and down to its anchor drum on the back wall; with the shoe's arc, a little ahead of where the rope touches it too, and the drum's middle.
 * @param {StationPlan} plan - the planner's plan
 * @param {number} slope - the rope's rise per metre along the line out of the hall at the line's end
 * @returns {{line: [number, number][], arc: [number, number][], drum: {y: number, z: number}}} the rope's points, the shoe's arc and the drum's middle, each along and up, m
 */
export const hallTrackOf = (plan, slope) => {
  const { saddleAhead, saddleR, saddleDeg, saddleLeadDeg, saddleSteps, drumR, drumDown } = HALL_ROPE_M;
  const front = HALL_M.wall - plan.back + saddleAhead;
  // The straight rope z = slope y touches the arc where the arc runs at its slope, so the shoe's top stands that much
  // below the straight rope over the shoe's front.
  const touchDeg = Math.atan(slope) / RAD_PER_DEG;
  const top = slope * front + saddleR * (1 - Math.hypot(1, slope));
  const arcAt = (/** @type {number} */ deg) => {
    const angle = deg * RAD_PER_DEG;
    return /** @type {[number, number]} */ ([front - saddleR * Math.sin(angle), top - saddleR * (1 - Math.cos(angle))]);
  };
  const firstDeg = touchDeg - saddleLeadDeg;
  const arc = Array.from({ length: saddleSteps + 1 }, (_unused, k) =>
    arcAt(lerp(firstDeg, saddleDeg, k / saddleSteps)),
  );
  const touch = arcAt(touchDeg);
  const drum = { y: HALL_M.wall - plan.back + drumR, z: -drumDown };
  return {
    line: [[0, 0], touch, ...arc.filter(([y]) => y < touch[0]), [drum.y + drumR, drum.z]],
    arc,
    drum,
  };
};

/**
 * A hall's two track ropes from the line's end at the rope's height, its origin, each on its track's line, over its saddle's shoe on its bracket from the back wall, and down to its anchor drum on its console on the back wall.
 * @param {StationPlan} plan - the planner's plan
 * @param {number} gauge - the lift's gauge, its ropes this far apart, m
 * @param {number} slope - the rope's rise per metre along the line out of the hall at the line's end
 * @returns {Mesh} the ropes, saddles and anchors
 */
export const hallSaddlesOf = (plan, gauge, slope) =>
  memo(SADDLES, `${String(plan.back)}|${String(gauge)}|${String(slope)}`, () => {
    const { r, shoeThick, shoeDeep, bracket } = HALL_ROPE_M;
    const inside = HALL_M.wall - plan.back;
    const { line, arc, drum } = hallTrackOf(plan, slope);
    const [lead, end] = [itemAt(arc, 0), itemAt(arc, -1)];
    const bottom = end[1] - shoeDeep;
    const rope = { r, colour: COLOUR.rope };
    return meshOf(
      parts(
        [-1, 1].map((side) => {
          const x = (side * gauge) / 2;
          return {
            ...bentTube(
              line.map(([y, z]) => [x, y, z]),
              rope,
            ),
            prisms: [
              {
                points: [
                  ...arc,
                  /** @type {[number, number]} */ ([end[0], bottom]),
                  /** @type {[number, number]} */ ([lead[0], bottom]),
                ],
                u: /** @type {const} */ (1),
                v: /** @type {const} */ (2),
                w: /** @type {const} */ (0),
                w0: x - shoeThick / 2,
                w1: x + shoeThick / 2,
                colour: COLOUR.sheave,
              },
              wheel({
                x,
                y: drum.y,
                z: drum.z,
                r: HALL_ROPE_M.drumR,
                thick: HALL_ROPE_M.drumWide,
                colour: COLOUR.concrete,
              }),
            ],
            boxes: [
              // The bracket's two cheeks either side of the rope, which runs down between them.
              ...[-1, 1].map((cheek) => {
                const [near, far] = [x + (cheek * shoeThick) / 2, x + cheek * (shoeThick / 2 + HALL_ROPE_M.cheek)];
                return box(
                  [Math.min(near, far), inside, bottom - bracket],
                  [Math.max(near, far), lead[0], bottom + shoeDeep],
                  COLOUR.steel,
                );
              }),
              box(
                [x - HALL_ROPE_M.drumWide, inside, drum.z - HALL_ROPE_M.drumR - HALL_ROPE_M.console],
                [x + HALL_ROPE_M.drumWide, drum.y + HALL_ROPE_M.drumR, drum.z - HALL_ROPE_M.drumR],
                COLOUR.concrete,
              ),
            ],
          };
        }),
      ),
    );
  });

// --- signs, plates and shadows ------------------------------------------------------------------------------------

// CHOICE rendering: a junction's signpost: a round post 14 cm across and 3.4 m tall under a cap 12 cm tall and 18 cm across, and fat boards at least 1.6 m long, 0.5 m tall and 3 cm thick with pale edges, each fixed by its square end to the post's side and pointed at its other end; each side's top board's middle at 3.1 m and each next one 0.56 m below; the whole signpost raised by 1 m over that (owner request), so the six boards of a side, its run's and five lifts', stand clear of the snow, and its post reaching 0.3 m into the snow, so it never floats on a slope, m.
export const SIGNPOST_M = Object.freeze({
  postR: 0.07,
  post: 3.4,
  cap: 0.12,
  capR: 0.09,
  length: 1.6,
  halfZ: 0.25,
  point: 0.2,
  thick: 0.03,
  top: 3.1,
  row: 0.56,
  raise: 1,
  sink: 0.3,
});
// A signpost's atlas holds a row per board, top down, then a row in the post's colour and a row in the boards' edges' colour.
export const SIGN_ROWS = Object.freeze({ post: 1, edge: 2 });

/**
 * The mesh of textured triangles.
 * @param {readonly UvCorner[][]} triangles - the triangles
 * @returns {TexturedMesh} the mesh
 */
export const texturedOf = (triangles) => {
  const corners = triangles.flat();
  return {
    positions: {
      value: new Float32Array(corners.flatMap(({ point }) => point)),
      size: XYZ,
    },
    normals: {
      value: new Float32Array(corners.flatMap(({ normal }) => normal)),
      size: XYZ,
    },
    texCoords: {
      value: new Float32Array(corners.flatMap(({ uv }) => uv)),
      size: UV,
    },
  };
};

/**
 * The triangles of a flat polygon fanned from its first point, every corner with one normal and its own texture coordinate.
 * @param {readonly number[][]} points - the polygon's points
 * @param {{normal: number[], uv: (point: readonly number[]) => number[]}} face - its normal and the texture coordinate of a point
 * @returns {UvCorner[][]} the triangles
 */
const fan = (points, { normal, uv }) =>
  fanTriangles(points).map((triangle) =>
    triangle.map((corner) => ({
      point: [...corner],
      normal,
      uv: uv(corner),
    })),
  );

/**
 * The triangles of an upright round tube between two heights with a flat top, every corner at one texture coordinate.
 * @param {{r: number, z0: number, z1: number, uv: number[]}} tube - its radius, its heights and its texture coordinate
 * @returns {UvCorner[][]} the triangles
 */
const tubeOf = ({ r, z0, z1, uv }) => {
  const ring = circle(r, ORIGIN);
  const corner = (/** @type {number[]} */ at, /** @type {readonly number[]} */ normal) => ({ point: at, normal, uv });
  return ring.points.flatMap(([x0, y0], k) => {
    const next = (k + 1) % ring.points.length;
    const [x1, y1] = itemAt(ring.points, next);
    const [n0, n1] = [itemAt(ring.normals, k), itemAt(ring.normals, next)];
    return [
      [corner([x0, y0, z0], [...n0, 0]), corner([x1, y1, z0], [...n1, 0]), corner([x1, y1, z1], [...n1, 0])],
      [corner([x0, y0, z0], [...n0, 0]), corner([x1, y1, z1], [...n1, 0]), corner([x0, y0, z1], [...n0, 0])],
      [corner([0, 0, z1], UP), corner([x0, y0, z1], UP), corner([x1, y1, z1], UP)],
    ];
  });
};

/**
 * The triangles of a junction's signpost in its atlas: each board's face showing its row of the atlas, its back the colour at its row's corner, its edges the atlas's edge row, and the post and its cap the atlas's post row; each side's boards hang from the same top height down, one row each.
 * @param {ReadonlyArray<{side: -1 | 1, row: number}>} places - each board's side, left or right, and its row on that side from the top, in the atlas's order
 * @param {number} length - every board's length, m, which its longest name sets
 * @returns {TexturedMesh} the signpost
 */
export const signpostMesh = (places, length) => {
  const { postR, post, cap, capR, halfZ, point, thick, top, row, raise, sink } = SIGNPOST_M;
  const rows = places.length + SIGN_ROWS.edge;
  const rowUv = (/** @type {number} */ k) => [HALF, (k + HALF) / rows];
  const postUv = rowUv(places.length + SIGN_ROWS.post - 1);
  const edgeUv = () => rowUv(places.length + SIGN_ROWS.edge - 1);
  const boards = places.flatMap(({ side, row: onSide }, k) => {
    const z = raise + top - onSide * row;
    const near = side * postR;
    const far = side * (postR + length);
    const shaft = side * (postR + length - point);
    /** @type {[number, number][]} */
    const outline = [
      [near, z - halfZ],
      [shaft, z - halfZ],
      [far, z],
      [shaft, z + halfZ],
      [near, z + halfZ],
    ];
    const v0 = k / rows;
    const u = (/** @type {readonly number[]} */ p) => [
      (itemAt(p, 0) - Math.min(near, far)) / length,
      v0 + (1 - (itemAt(p, 1) - (z - halfZ)) / (2 * halfZ)) / rows,
    ];
    // Regression: the back read its row's top edge, a blend of two boards' colours; it reads its own row's middle at
    // the row's left end, its square end or its point, where no name enters, so it shows its board's colour alone.
    const backUv = () => [0, v0 + HALF / rows];
    const front = outline.map(([x, pz]) => [x, -thick / 2, pz]);
    const back = outline.map(([x, pz]) => [x, thick / 2, pz]);
    return [
      ...fan(front, {
        normal: [0, -1, 0],
        uv: (p) => u([itemAt(p, 0), itemAt(p, 2)]),
      }),
      ...fan(back, { normal: [0, 1, 0], uv: backUv }),
      ...outline.flatMap((_point, j) => {
        const next = (j + 1) % outline.length;
        const quad = [itemAt(front, j), itemAt(front, next), itemAt(back, next), itemAt(back, j)];
        const [first, second, last] = [itemAt(quad, 0), itemAt(quad, 1), itemAt(quad, -1)];
        const normal = unit(cross(plus(second, first, -1), plus(last, first, -1)));
        return fan(quad, { normal, uv: edgeUv });
      }),
    ];
  });
  return texturedOf([
    ...tubeOf({ r: postR, z0: -sink, z1: raise + post, uv: postUv }),
    ...tubeOf({
      r: capR,
      z0: raise + post,
      z1: raise + post + cap,
      uv: postUv,
    }),
    ...boards,
  ]);
};

/**
 * One face a station's name is written on, in the station's own frame: its middle, the unit direction its text reads along, its outward unit normal, its width and height and the colour of the wall under it, m.
 * @typedef {{middle: number[], reads: number[], normal: number[], width: number, height: number, wall: string}} NameFace
 */

/**
 * The faces a station's name is written on: both sides of a hood, or both sides and the back of a hall, a 3S lift's hall over its hood too; none on a bull wheel.
 * @param {LiftLook["station"]} kind - the station's kind
 * @param {StationPlan} plan - its plan
 * @returns {NameFace[]} the faces
 */
export const nameFacesOf = (kind, plan) => {
  const { back, front, half } = plan;
  const sides = (/** @type {{y0: number, y1: number, z0: number, z1: number, x: number, wall: string}} */ span) =>
    [-1, 1].map((side) => ({
      middle: [side * (span.x + STATION_NAME_M.proud), (span.y0 + span.y1) / 2, (span.z0 + span.z1) / 2],
      // A reader facing the wall reads towards the line on the right side and away from it on the left.
      reads: [0, side, 0],
      normal: [side, 0, 0],
      width: Math.min((front + back) / 2, span.y1 - span.y0),
      height: span.z1 - span.z0,
      wall: span.wall,
    }));
  switch (kind) {
    case "housing": {
      // The hood's sides run straight between its rounded corners.
      return sides({
        y0: hoodCorner(plan) - back,
        y1: front - hoodCorner(plan),
        z0: HOOD.stripeTo,
        z1: HOOD.windowFrom,
        x: half,
        wall: COLOUR.shell,
      });
    }
    case "hall":
    case "hall_hood": {
      // Regression: the hall's band was 3.5 m tall, so its name stood in letters four times a hood's.
      const [z0, z1] = [
        STATION_NAME_M.hallMiddle - STATION_NAME_M.band / 2,
        STATION_NAME_M.hallMiddle + STATION_NAME_M.band / 2,
      ];
      return [
        ...sides({ y0: -back, y1: front, z0, z1, x: half, wall: COLOUR.shell }),
        {
          middle: [0, -back - STATION_NAME_M.proud, (z0 + z1) / 2],
          reads: [1, 0, 0],
          normal: [0, -1, 0],
          width: 2 * (half - HALL_M.inset),
          height: z1 - z0,
          wall: COLOUR.shell,
        },
      ];
    }
    case "wheel": {
      return [];
    }
    default: {
      throw unreachable(kind);
    }
  }
};

/**
 * The textured quads of a station's name, one per face, each showing its own row of the name's atlas, top down.
 * @param {readonly NameFace[]} faces - the faces
 * @returns {TexturedMesh} the mesh
 */
export const nameMesh = (faces) =>
  texturedOf(
    faces.flatMap(({ middle, reads, normal, width, height }, k) => {
      const corner = (/** @type {number} */ u, /** @type {number} */ v) => ({
        point: plus(plus(middle, reads, (u - HALF) * width), [0, 0, 1], (HALF - v) * height),
        normal,
        uv: [u * (width / Math.max(...faces.map((face) => face.width))), (k + v) / faces.length],
      });
      const [a, b, c, d] = [corner(0, 1), corner(1, 1), corner(1, 0), corner(0, 0)];
      return fanTriangles([a, b, c, d]);
    }),
  );

// CHOICE rendering: a plate's pole, 2 m tall and continuous through its plate: white below, an orange band near its top and a yellow cap, m.
const PLATE_POLE_M = Object.freeze({
  r: 0.025,
  orange: 1.65,
  top: 1.92,
  cap: 2,
});
const PLATE_POLE_RING = circle(PLATE_POLE_M.r, ORIGIN);
export const PLATE_POLE_MESH = meshOf({
  lofts: [
    [
      { z0: 0, z1: PLATE_POLE_M.orange, colour: COLOUR.plateWhite },
      { z0: PLATE_POLE_M.orange, z1: PLATE_POLE_M.top, colour: COLOUR.plateOrange },
      { z0: PLATE_POLE_M.top, z1: PLATE_POLE_M.cap, colour: COLOUR.plateCap },
    ].flatMap(({ z0, z1, colour }) => wall(PLATE_POLE_RING, [z0, z1], [colour, colour])),
  ],
  caps: [{ outline: PLATE_POLE_RING, z: PLATE_POLE_M.cap, facing: "up", colour: COLOUR.plateCap }],
});

// The silhouettes made so far of the meshes that cast them.
/** @type {WeakMap<Shape, Mesh>} */
const SILHOUETTES = new WeakMap();

/**
 * A mesh's silhouette: its triangles all in white, which its layer's colour turns into a shadow.
 * @param {Shape} mesh - the mesh, coloured or textured
 * @returns {Mesh} the silhouette
 */
export const silhouetteOf = (mesh) =>
  memo(SILHOUETTES, mesh, () => ({
    positions: mesh.positions,
    normals: mesh.normals,
    colors: {
      value: new Float32Array(mesh.positions.value.length).fill(1),
      size: XYZ,
    },
  }));

/**
 * The values of a mesh along one axis.
 * @param {Mesh} mesh - the mesh
 * @param {number} axis - 0 for x, 1 for y, 2 for z
 * @returns {number[]} the values
 */
const valuesAlong = (mesh, axis) => [...mesh.positions.value.filter((_value, k) => k % XYZ === axis)];

/**
 * The height of a mesh, from its lowest to its highest point, and the height of its middle, m: the size a camera frames it by.
 * @param {Mesh} mesh - the mesh
 * @returns {{height: number, middle: number}} its height and the height of its middle above its origin
 */
const meshHeight = (mesh) => {
  const heights = valuesAlong(mesh, 2);
  const [low, high] = [Math.min(...heights), Math.max(...heights)];
  return { height: high - low, middle: (low + high) / 2 };
};

/**
 * A mesh's room: how far it reaches across the ground from its origin and how high it stands above it, and the box it fills, from its least to its greatest value across, along and up, m.
 * @typedef {{reach: number, top: number, box: {x: [number, number], y: [number, number], z: [number, number]}}} MeshRoom
 */
// The rooms made so far of the meshes a camera keeps clear of, one per mesh however many stations share it.
/** @type {WeakMap<Mesh, MeshRoom>} */
const ROOMS = new WeakMap();

/**
 * The least and the greatest of some values.
 * @param {readonly number[]} values - the values
 * @returns {[number, number]} the span
 */
const spanOf = (values) => [Math.min(...values), Math.max(...values)];

/**
 * The room a mesh takes, which a camera keeps clear of and never looks through at its subject.
 * @param {Mesh} mesh - the mesh
 * @returns {MeshRoom} its reach, its top and its box
 */
export const meshRoom = (mesh) =>
  memo(ROOMS, mesh, () => {
    const [xs, ys, zs] = [valuesAlong(mesh, 0), valuesAlong(mesh, 1), valuesAlong(mesh, 2)];
    return {
      reach: Math.max(...xs.map((x, k) => Math.hypot(x, itemAt(ys, k)))),
      top: Math.max(...zs),
      box: { x: spanOf(xs), y: spanOf(ys), z: spanOf(zs) },
    };
  });

// --- the snow cannon ------------------------------------------------------------------------------------------------

// CHOICE rendering: a fan-gun snow cannon of the ski scene in metres, a comic model facing along its own y axis: a round yellow drum of this radius and this half length, pivoted on its axis at this height and tilted up towards its open front by this angle, degrees, a silver grill ring this wide round its front standing this far proud of the drum, and its dark mouth opening inside the ring at this share of the drum's radius and narrowing to this share of it this deep inside, where a still silver propeller stands this far behind the front: a hub of this radius reaching this far ahead of its blades, and this many blades each this half wide and this thick, out to this share of the drum's radius and pitched by this angle, degrees; under the drum a round yellow post of this radius from as deep in the ground as a tower's plinth, so a cannon on a slope never floats, up into a black yoke: a crossbar this thick and this half long along the line, this far below the drum, a plate this thick and this half long along either side of the drum, rising this far above its pivot, and a black pin of this radius through the plates on the drum's pivot, standing this far out of them.
const CANNON = Object.freeze({
  drumR: 0.6,
  halfLong: 0.85,
  pivot: 3.7,
  tiltDeg: 18,
  ringWide: 0.14,
  ringProud: 0.06,
  mouthShare: 0.86,
  floorShare: 0.76,
  mouthDeep: 0.45,
  fanBehind: 0.28,
  hubR: 0.1,
  hubAhead: 0.06,
  blades: 3,
  bladeHalf: 0.13,
  bladeThick: 0.025,
  bladeShare: 0.74,
  pitchDeg: 30,
  postR: 0.12,
  yokeThick: 0.12,
  yokeHalf: 0.16,
  gap: 0.04,
  plate: 0.08,
  plateHalf: 0.12,
  plateAbove: 0.12,
  pinR: 0.06,
  pinOut: 0.04,
  hex: Object.freeze({
    post: "#e0a019",
    drum: "#f3c516",
    ring: "#aab2b9",
    mouth: "#1b1f22",
    fan: "#e6eaed",
    yoke: "#22262a",
  }),
});

// The drum's tilt, radians, the places along its axis of its back, its grill ring, its mouth's floor and its propeller, and the radii of its ring, its mouth and its mouth's floor, m.
const CANNON_TILT = CANNON.tiltDeg * RAD_PER_DEG;
const DRUM_AT = Object.freeze({
  back: -CANNON.halfLong,
  ring: CANNON.halfLong - CANNON.ringWide,
  floor: CANNON.halfLong - CANNON.mouthDeep,
  fan: CANNON.halfLong - CANNON.fanBehind,
});
const DRUM_R = Object.freeze({
  ring: CANNON.drumR + CANNON.ringProud,
  mouth: CANNON.drumR * CANNON.mouthShare,
  floor: CANNON.drumR * CANNON.floorShare,
});
// The top of the yoke's crossbar, the gap below the tilted drum's underside over the crossbar's length along, and the inner face of its plates across, m.
const YOKE_TOP =
  CANNON.pivot - CANNON.drumR / Math.cos(CANNON_TILT) - CANNON.yokeHalf * Math.tan(CANNON_TILT) - CANNON.gap;
const PLATE_IN = CANNON.drumR + CANNON.gap;

/**
 * The cannon's drum turned from its own frame, its axis upright through its pivot and its front up, into the cannon's: its axis tilted up from the line ahead by the drum's tilt and its pivot at the pivot's height.
 * @param {Mesh} mesh - the drum in its own frame
 * @returns {Mesh} the drum in the cannon's frame
 */
const tiltedDrum = (mesh) => {
  const [cos, sin] = [Math.cos(CANNON_TILT), Math.sin(CANNON_TILT)];
  const turn = (/** @type {number[]} */ [x = 0, y = 0, z = 0]) => [x, y * sin + z * cos, z * sin - y * cos];
  return movedMesh(mesh, { point: (v) => plus(turn(v), UP, CANNON.pivot), normal: turn });
};

/**
 * One blade of the cannon's propeller in the drum's own frame: a thin slab out from inside its hub along y, its chord pitched out of the plane across the drum's axis.
 * @returns {Prism} the blade
 */
const cannonBlade = () => {
  const pitch = CANNON.pitchDeg * RAD_PER_DEG;
  const corner = (/** @type {number} */ chord, /** @type {number} */ thick) =>
    /** @type {[number, number]} */ ([
      chord * CANNON.bladeHalf * Math.cos(pitch) - (thick * CANNON.bladeThick * Math.sin(pitch)) / 2,
      DRUM_AT.fan + chord * CANNON.bladeHalf * Math.sin(pitch) + (thick * CANNON.bladeThick * Math.cos(pitch)) / 2,
    ]);
  return {
    points: [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)],
    u: 0,
    v: 2,
    w: 1,
    w0: CANNON.hubR / 2,
    w1: CANNON.drumR * CANNON.bladeShare,
    colour: CANNON.hex.fan,
  };
};

/**
 * The cannon's drum in its own frame: its yellow shell closed at its back, the silver grill ring round and across its front, its dark mouth narrowing to its floor, and in it the still propeller, one blade pointing up.
 * @returns {Mesh} the drum
 */
const cannonDrum = () => {
  const { drum, ring, mouth } = CANNON.hex;
  const [shell, lip] = [circle(CANNON.drumR, ORIGIN), circle(DRUM_R.ring, ORIGIN)];
  const [opening, floor] = [circle(DRUM_R.mouth, ORIGIN), circle(DRUM_R.floor, ORIGIN)];
  const ringFrom = DRUM_AT.ring - CANNON.ringProud;
  // The mouth's inner face looks in towards the axis and out of the front.
  const inward = Math.atan2(DRUM_R.mouth - DRUM_R.floor, -CANNON.mouthDeep);
  const body = meshOf({
    lofts: [
      wall(shell, [DRUM_AT.back, ringFrom], [drum, drum]),
      [
        { outline: shell, z: ringFrom, tilt: 0, colour: ring },
        { outline: lip, z: DRUM_AT.ring, tilt: 0, colour: ring },
        { outline: lip, z: CANNON.halfLong, tilt: 0, colour: ring },
        { outline: opening, z: CANNON.halfLong, tilt: QUARTER_TURN, colour: ring },
      ],
      [
        { outline: floor, z: DRUM_AT.floor, tilt: inward, colour: mouth },
        { outline: opening, z: CANNON.halfLong, tilt: inward, colour: mouth },
      ],
    ],
    caps: [
      { outline: shell, z: DRUM_AT.back, facing: "down", colour: drum },
      { outline: floor, z: DRUM_AT.floor, facing: "up", colour: mouth },
    ],
    limbs: [rod([0, 0, 0], [0, 0, DRUM_AT.fan + CANNON.hubAhead], { r: CANNON.hubR, colour: CANNON.hex.fan })],
  });
  const blade = meshOf({ prisms: [cannonBlade()] });
  return joinedMesh([
    body,
    ...Array.from({ length: CANNON.blades }, (_unused, k) =>
      yawedMesh(blade, { x: 0, angle: Math.PI * (1 + (2 * k) / CANNON.blades) }),
    ),
  ]);
};

/**
 * The cannon's round yellow post and the black yoke on it that holds the drum by its pivot.
 * @returns {Partial<Parts>} the parts
 */
const cannonStand = () => {
  const plateOut = PLATE_IN + CANNON.plate;
  const crossbar = {
    x: PLATE_IN + CANNON.plate / 2,
    y: CANNON.yokeHalf,
    z0: YOKE_TOP - CANNON.yokeThick,
    z1: YOKE_TOP,
  };
  const pin = plateOut + CANNON.pinOut;
  return parts([
    columnParts(
      {
        x: 0,
        r0: CANNON.postR,
        r1: CANNON.postR,
        z0: -PLINTH_M.sink,
        z1: YOKE_TOP - CANNON.yokeThick / 2,
        capped: true,
      },
      CANNON.hex.post,
    ),
    {
      boxes: [
        centredBox(crossbar, CANNON.hex.yoke),
        ...[-1, 1].map((side) =>
          box(
            [Math.min(side * PLATE_IN, side * plateOut), -CANNON.plateHalf, YOKE_TOP - CANNON.yokeThick / 2],
            [Math.max(side * PLATE_IN, side * plateOut), CANNON.plateHalf, CANNON.pivot + CANNON.plateAbove],
            CANNON.hex.yoke,
          ),
        ),
      ],
      limbs: [rod([-pin, 0, CANNON.pivot], [pin, 0, CANNON.pivot], { r: CANNON.pinR, colour: CANNON.hex.yoke })],
    },
  ]);
};

/**
 * A snow cannon, on the parts every tower and carrier is built of: its round yellow drum tilted up towards its open front, with its silver grill ring and its still propeller, held in a black yoke on a round yellow post.
 */
export const CANNON_MESH = joinedMesh([meshOf(cannonStand()), tiltedDrum(cannonDrum())]);

// --- each lift type's look ------------------------------------------------------------------------------------------

/**
 * How a lift type looks.
 * @typedef {object} LiftLook
 * @property {(persons: number, hang: number) => {body: Mesh, glass: Mesh | null}} carrier - its carrier's body and glass for the persons it carries and how far below the rope it hangs, no glass for an open carrier
 * @property {number} floor - how far above the carrier's point the guest stands or sits, m
 * @property {{height: number, middle: number}} frame - the height of its carrier and of its middle, which the ride camera frames
 * @property {boolean} towed - whether its guest stands on the snow, towed by its carrier
 * @property {"worn" | "carried"} skis - whether its guest keeps its skis on or takes them off and holds them upright beside it in the station and the carrier
 * @property {"wheel" | "housing" | "hall" | "hall_hood"} station - its stations: an open bull wheel on a column, the closed housing of a detachable lift, a hall its cabin drives into, or a 3S lift's housing scaled up under an open hall with a level roof
 * @property {"column" | "lattice"} tower - its towers: a round steel column under a T head, or a steel lattice tower under a girder
 * @property {import("./planner.mjs").LiftType} exitAs - the lift type whose tower its exit towers beyond its stations are drawn as: its own, a 3S lift's a gondola's round column on its plinth
 * @property {number} columnShare - the share of the full column and of its red pad its round towers are drawn at, a surface lift's thinner than a chairlift's or a gondola's, whole on a type of lattice towers, which have neither
 * @property {"every" | "piste"} pads - which of its round towers wear the red pad round their foot: every one, as a surface lift's groomed track is skied like a slope, or each one on a piste
 * @property {number} plinth - how high its towers' concrete plinths stand above the snow under them, where their steel starts, none for a lift whose towers show none, m
 * @property {Mesh | null} carriage - its carrier's carriage on the rope, drawn apart and turned along the rope's slope over it while the carrier hangs plumb, none where the carrier's grip is part of it
 * @property {number} ropeM - its rope's diameter, m
 */

/**
 * The look of a carrier: its body and glass by the persons it carries, the guest's floor in it and the frame its body sets, which its persons leave as it is.
 * @param {(persons: number, hang: number) => {body: Mesh, glass: Mesh | null}} carrier - its body and glass by its persons and its hang
 * @param {number} floor - the guest's floor above its point, m
 * @param {Mesh} framed - the carrier as the ride camera frames it
 * @returns {Pick<LiftLook, "carrier" | "floor" | "frame">} the look
 */
const carrierLook = (carrier, floor, framed) => ({
  carrier,
  floor,
  frame: meshHeight(framed),
});

// CHOICE rendering: each lift type's carrier, stations, towers and rope diameter: a T-bar's and a gondola's haul rope, a chairlift's, and an aerial tram's and a 3S lift's track ropes, m, and a surface lift's round towers half as thick as a chairlift's or a gondola's; owner rule: the fixed design height of its towers' plinths above the snow, none for a surface lift, whose column starts at the snow, m, and a surface lift's every tower padded; a 3S lift's cabin a gondola's scaled up on a tram's carriage, under the tram's lattice towers and their plinths.
/** @type {Readonly<Record<import("./planner.mjs").LiftType, LiftLook>>} */
export const LIFT_LOOK = Object.freeze({
  surface_lift: {
    ...carrierLook(
      (persons, hang) => ({ body: hangerOf(persons, hang), glass: null }),
      0,
      hangerOf(Math.max(...HANGER_SIZES), HANG_M),
    ),
    towed: true,
    skis: "worn",
    station: "wheel",
    tower: "column",
    exitAs: "surface_lift",
    columnShare: 0.5,
    pads: "every",
    plinth: 0,
    carriage: null,
    ropeM: 0.04,
  },
  chairlift: {
    ...carrierLook(
      (persons, hang) => ({ body: chairOf(persons, "raised", hang), glass: null }),
      SEAT_M,
      chairOf(1, "raised", HANG_M),
    ),
    towed: false,
    skis: "worn",
    station: "housing",
    tower: "column",
    exitAs: "chairlift",
    columnShare: 1,
    pads: "piste",
    plinth: 2,
    carriage: null,
    ropeM: 0.045,
  },
  gondola: {
    ...carrierLook(
      (_persons, hang) => ({ body: cabinOf("gondola", hang), glass: cabinGlassOf("gondola") }),
      0,
      cabinOf("gondola", HANG_M),
    ),
    towed: false,
    skis: "carried",
    station: "housing",
    tower: "column",
    exitAs: "gondola",
    columnShare: 1,
    pads: "piste",
    plinth: 2,
    carriage: null,
    ropeM: 0.04,
  },
  three_s: {
    ...carrierLook(
      (_persons, hang) => ({ body: cabinOf("three_s", hang), glass: cabinGlassOf("three_s") }),
      0,
      cabinOf("three_s", THREE_S_SCALE * HANG_M),
    ),
    towed: false,
    skis: "carried",
    station: "hall_hood",
    tower: "lattice",
    exitAs: "gondola",
    columnShare: 1,
    pads: "piste",
    plinth: 5,
    carriage: THREE_S_CARRIAGE_MESH,
    ropeM: 0.05,
  },
  aerial_tram: {
    ...carrierLook((_persons, hang) => tramCabinOf(hang), TRAM_M.floor, TRAM_FRAMED),
    towed: false,
    skis: "carried",
    station: "hall",
    tower: "lattice",
    exitAs: "aerial_tram",
    columnShare: 1,
    pads: "piste",
    plinth: 5,
    carriage: TRAM_CARRIAGE_MESH,
    ropeM: 0.05,
  },
});
const looksAgree = Object.keys(LIFT_LOOK).join(",") === LIFT_TYPES.join(",");
if (!looksAgree) {
  throw new Error("the ski simulator's lift looks disagree with the lift types");
} else if (looksAgree) {
  // The table names exactly the lift types.
} else {
  throw new Error("unreachable: the lift looks agree or not");
}

/**
 * How far a mesh reaches across from its axis, m.
 * @param {Mesh} mesh - the mesh, across along x
 * @returns {number} metres
 */
const halfAcross = (mesh) => Math.max(...valuesAlong(mesh, 0).map((x) => Math.abs(x)));

/**
 * How far a lift type's towers reach across from their axis where its carriers pass them: a column's radius at its foot as thick as its type draws it, or a lattice tower's legs' outer side at its knee, down to which its carriers hang, m.
 * @param {import("./planner.mjs").LiftType} type - the lift's type
 * @returns {number} metres
 */
const towerHalf = (type) => {
  const { tower, columnShare } = lookup(LIFT_LOOK, type, "lift type");
  switch (tower) {
    case "column": {
      return columnShare * COLUMN_M.foot;
    }
    case "lattice": {
      return latticeHalf(LATTICE_M.knee, LATTICE_M.knee) + LATTICE_M.leg;
    }
    default: {
      throw unreachable(tower);
    }
  }
};

/**
 * How far a carrier hanging under one rope of a lift of a type and gauge passes clear of the tower between the ropes: half the gauge less the carrier's half width across and the tower's half width at its foot, m.
 * @param {import("./planner.mjs").LiftType} type - the lift's type
 * @param {Mesh} carrier - the carrier's mesh, across along x
 * @param {number} gauge - the lift's gauge, m
 * @returns {number} metres, negative where the carrier would strike the tower
 */
export const towerClearance = (type, carrier, gauge) => gauge / 2 - halfAcross(carrier) - towerHalf(type);

/**
 * Every mesh of a lift's carrier that passes its towers: a chair of its seats with its bar raised and lowered, or its type's body and glass for the persons it carries.
 * @param {import("./planner.mjs").LiftType} type - the lift's type
 * @param {number} persons - the persons each carrier carries
 * @returns {Mesh[]} the meshes
 */
export const carrierMeshes = (type, persons) => {
  const isChair = type === "chairlift";
  if (isChair) {
    return [chairOf(persons, "raised", HANG_M), chairOf(persons, "lowered", HANG_M)];
  } else if (!isChair) {
    const { body, glass } = lookup(LIFT_LOOK, type, "lift type").carrier(persons, HANG_M);
    return [body, glass].filter((mesh) => mesh !== null);
  } else {
    throw unreachable(isChair);
  }
};

/**
 * How far a lift's carrier reaches across from the rope it hangs under at its widest, m.
 * @param {import("./planner.mjs").LiftType} type - the lift's type
 * @param {number} persons - the persons each carrier carries
 * @returns {number} metres
 */
export const carrierHalf = (type, persons) => Math.max(...carrierMeshes(type, persons).map((mesh) => halfAcross(mesh)));

// The widest chair a chairlift seats, the planner's largest chair size, which with a gondola's cabin sets the one gauge of every chairlift and gondola.
const WIDEST_CHAIR_SEATS = 8;

/**
 * How far a lift type's widest carrier reaches across from its rope: for a chairlift and a gondola, which share one gauge, the wider of the widest chair and the cabin; for a surface lift the wider of its T-bar and its J-bar; for a 3S lift and an aerial tram its one cabin.
 * @param {import("./planner.mjs").LiftType} type - the lift's type
 * @returns {number} metres
 */
const widestHalf = (type) => {
  const { station } = lookup(LIFT_LOOK, type, "lift type");
  switch (station) {
    case "housing": {
      return Math.max(carrierHalf("chairlift", WIDEST_CHAIR_SEATS), carrierHalf("gondola", 1));
    }
    case "wheel": {
      return Math.max(...HANGER_SIZES.map((persons) => carrierHalf(type, persons)));
    }
    case "hall":
    case "hall_hood": {
      return carrierHalf(type, 1);
    }
    default: {
      throw unreachable(station);
    }
  }
};
/**
 * How far the supports on a lift type's line reach across from it where its carriers pass them: its towers' and, for a type with a hood, the supports under its hood too, m.
 * @param {import("./planner.mjs").LiftType} type - the lift's type
 * @returns {number} metres
 */
const coreHalf = (type) => {
  const { station } = lookup(LIFT_LOOK, type, "lift type");
  switch (station) {
    case "housing":
    case "hall_hood": {
      return Math.max(towerHalf(type), hoodScale(station) * HOOD_CORE_M);
    }
    case "wheel":
    case "hall": {
      return towerHalf(type);
    }
    default: {
      throw unreachable(station);
    }
  }
};
// The least gauge each lift type with towers is drawn with, so two of its widest carriers, the full width of an 8-seat chair with its frame and bar ends on a chairlift and a gondola, pass each other on the up and down ropes and pass its towers' columns and its hood's centre supports clear on both sides, m.
const CLEAR_GAUGE_M = Object.freeze(
  Object.fromEntries(LIFT_TYPES.map((type) => [type, 2 * (widestHalf(type) + coreHalf(type) + COLUMN_M.clear)])),
);

/**
 * The gauge a lift with towers is drawn with: its type's, widened where its type's widest carrier would pass a tower closer than the clearance, so every lift of a type has one gauge whatever its carriers seat.
 * @param {import("./planner.mjs").LiftType} type - the lift's type
 * @param {number} gauge - its type's gauge, m
 * @returns {number} metres between its two ropes
 */
export const towerGauge = (type, gauge) => Math.max(gauge, lookup(CLEAR_GAUGE_M, type, "lift type"));

/**
 * How far from its line a hood's plan must reach to hold a lift's ropes and carriers: half the gauge out to each rope, its type's widest carrier outside it, a chairlift's or gondola's the 8-seat chair, and a carrier's clearance beyond, m.
 * @param {import("./planner.mjs").LiftType} type - the lift's type, one with a hood
 * @param {number} gauge - the lift's gauge, m
 * @returns {number} metres
 */
export const housedHalf = (type, gauge) => gauge / 2 + widestHalf(type) + COLUMN_M.clear;
