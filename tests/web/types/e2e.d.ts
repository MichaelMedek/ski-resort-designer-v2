// The page globals the end-to-end harness installs, and the parts of the planner state the browser tests read.

/**
 * A point on the screen in CSS pixels.
 */
interface ScreenPoint {
  x: number;
  y: number;
}

/**
 * A planner coordinate: longitude, latitude and, where the planner has it, elevation.
 */
type PlannerCoord = [number, number, ...number[]];

/**
 * A node of the planner state.
 */
interface PlannerNode {
  id: string;
  lon: number;
  lat: number;
  z: number;
  is_station: boolean;
  degree: number;
}

/**
 * A slope of the planner state.
 */
interface PlannerSlope {
  id: string;
  name: string;
  class: string;
  coords: PlannerCoord[];
  width: number[];
  chain: [string, number][];
  stats: { length: number; tunnel: number | null };
  earthwork: { height: number; length: number } | null;
}

/**
 * A lift of the planner state.
 */
interface PlannerLift {
  id: string;
  name: string;
  type: string;
  top: string;
  bottom: string;
  source_id: string | null;
  rides_down: boolean;
  capacity_range: { least: number; greatest: number; step: number } | null;
  person_sizes: number[];
  cable: PlannerCoord[];
  pylons: unknown[];
  stats: { length: number; capacity: number; persons: number; carrier_spacing: number | null; line_speed: number };
}

/**
 * An open proposal of the automatic extension.
 */
interface PlannerProposal {
  id: string;
  depends_on: string[];
  slopes: PlannerSlope[];
  lifts: PlannerLift[];
  ridden_down: boolean;
}

/**
 * The planner state the app keeps after each action.
 */
interface PlannerState {
  version: number;
  resort_ids: string[];
  nodes: PlannerNode[];
  slopes: PlannerSlope[];
  lifts: PlannerLift[];
  proposals: PlannerProposal[];
  undo_depth: number;
  dem_window: { rects: PlannerRect[] } | null;
  summary: PlannerSummary | null;
}

/**
 * The counts and lengths of some slopes and lifts in the resort summary.
 */
interface PlannerCounts {
  n_slopes: number;
  n_lifts: number;
  total_slope_length: number;
  total_lift_length: number;
}

/**
 * One list of the unconnected objects nearest a connected resort: their counts and every object's kind, id and name.
 */
interface PlannerLooseList extends PlannerCounts {
  objects: { kind: "slope" | "lift"; id: string; name: string }[];
}

/**
 * One connected resort of the summary: its own counts and those of the unconnected objects nearest it.
 */
interface PlannerCore {
  id: string;
  name: string;
  slopes: string[];
  lifts: string[];
  figures: PlannerCounts;
  loose: PlannerCounts & { disconnected: PlannerLooseList; dead_ends: PlannerLooseList };
}

/**
 * The resort summary: the whole design and every connected resort, the largest first.
 */
interface PlannerSummary {
  whole: PlannerCounts;
  cores: PlannerCore[];
}

/**
 * A rectangle of the terrain mosaic in DEM cells.
 */
interface PlannerRect {
  row0: number;
  col0: number;
  rows: number;
  cols: number;
}

/**
 * One step of a planned route: a slope, a lift ride (up, or down as "lift_down") or a walk.
 */
interface PlannerRouteStep {
  kind: string;
  id: string;
}

/**
 * One planned route.
 */
interface PlannerRoute {
  coords: PlannerCoord[];
  steps: PlannerRouteStep[];
  n_lifts: number;
  slope_length: number;
  criteria: string[];
}

/**
 * The route planner's answer: the best route, or none, per difficulty cap and criterion.
 */
type PlannerRoutes = Record<string, Record<string, PlannerRoute | null>>;

/**
 * The app's read-only handle as the tests see it.
 */
interface HarnessApp {
  busy: boolean;
  drawing: number;
  building: readonly unknown[];
  selectedId: string | null;
  proposal: number;
  selectedNodes: Set<string>;
  mode: string | null;
  state: PlannerState;
  routes: PlannerRoutes | null;
  routeCap: string;
  routeCriterion: number;
  view: { map: import("maplibre-gl").Map; hit: (point: ScreenPoint, layers: string[]) => unknown[] };
  skier: {
    phase: () => { kind: "idle" | "skiing" | "riding" | "flying" | "falling" };
    skier: () => { at: [number, number, number]; heading: number; velocity: number };
    riding: () => {
      clock: number;
      ride: import("../../../docs/js/ski.mjs").Ride | null;
      guest: import("../../../docs/js/ski.mjs").Along | null;
      eye: [number, number, number] | null;
    };
  };
}

/**
 * One main-thread long task.
 */
interface LongTask {
  start: number;
  duration: number;
}

/**
 * A recorded progress-bar value, or the end of one progress run.
 */
type ProgressValue = number | "end";

/**
 * The globals the harness installs in the page; page callbacks reach them through `globalThis`.
 */
interface HarnessGlobals {
  harnessApp: HarnessApp;
  harnessLongTasks: LongTask[];
  harnessDialogs: LongTask[];
  harnessProgress: { loading: ProgressValue[]; work: ProgressValue[] };
  // Installed only by a test that holds planner requests back (holdablePlanner): holds every request of one method, or
  // every request for null, until the release sends the held ones on in their order.
  harnessHold: (only: string | null) => void;
  harnessRelease: () => void;
}
