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
  is_station: boolean;
  degree: number;
}

/**
 * A slope of the planner state.
 */
interface PlannerSlope {
  id: string;
  name: string;
  coords: PlannerCoord[];
  stats: { length: number };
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
  capacity_basis: "set" | "carriers" | "type";
  cable: PlannerCoord[];
  stats: { length: number; capacity: number };
}

/**
 * An open proposal of the automatic extension.
 */
interface PlannerProposal {
  id: string;
  slopes: PlannerSlope[];
  lifts: PlannerLift[];
}

/**
 * The planner state the app keeps after each action.
 */
interface PlannerState {
  version: number;
  nodes: PlannerNode[];
  slopes: PlannerSlope[];
  lifts: PlannerLift[];
  proposals: PlannerProposal[];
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
  drawing: boolean;
  selectedId: string | null;
  state: PlannerState;
  routes: PlannerRoutes | null;
  proposalTool: "connect" | "extend";
  view: { map: import("maplibre-gl").Map };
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
  harnessProgress: { loading: ProgressValue[]; work: ProgressValue[] };
}
