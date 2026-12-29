/*
The worker protocol: which requests carry a terrain buffer, which answer without a state, and the shapes of every reply.
Requests {id, method, args, buf} answer {id, result} or {id, error}; progress is {progress, pct} with pct = -1 fatal.
*/

// Requests whose terrain buffer the planner keeps as its window, so route workers receive the same window.
export const WITH_BUFFER = new Set(["load_areas", "set_dem", "load_project"]);
// Requests that read the design without changing it answer without a state.
export const READ_ONLY_METHODS = new Set(["save", "design_summary", "route_plan", "ski_signs"]);

/**
 * A geographic bounding box in degrees.
 * @typedef {object} Box
 * @property {number} west - western edge
 * @property {number} south - southern edge
 * @property {number} east - eastern edge
 * @property {number} north - northern edge
 */
/**
 * A point as [lon, lat].
 * @typedef {[number, number]} LonLat
 */
/**
 * A point as [lon, lat, z] with z in metres.
 * @typedef {[number, number, number]} LonLatZ
 */
/**
 * A pylon as [lon, lat, foot z, head z].
 * @typedef {[number, number, number, number]} Pylon
 */

/**
 * A node of the network.
 * @typedef {object} PlanNode
 * @property {string} id - node id
 * @property {number} lon - longitude
 * @property {number} lat - latitude
 * @property {number} z - elevation in metres
 * @property {number} degree - number of slope and lift ends at the node
 * @property {boolean} is_station - whether a lift ends here
 */
/**
 * The statistics of a slope.
 * @typedef {object} SlopeStats
 * @property {number} top_z - top elevation
 * @property {number} bottom_z - bottom elevation
 * @property {number} length - horizontal length
 * @property {number} drop - vertical drop
 * @property {number} mean_grade - average gradient in percent
 * @property {number} steep300 - steepest 300 m section in percent
 * @property {number} cross_slope - median cross-slope in percent
 * @property {number} width - median width
 * @property {number | null} tunnel - the length of the tunnels its line passes through, null for a slope on the surface
 */
/**
 * A slope of the design.
 * @typedef {object} Slope
 * @property {string} id - object id
 * @property {string} name - display name
 * @property {string | null} source_id - alpinfans id of a real slope
 * @property {import("./planner.mjs").RunClass} class - difficulty
 * @property {boolean} class_set - whether the difficulty is published or set
 * @property {LonLatZ[]} coords - the line
 * @property {number[]} along - distance of each vertex
 * @property {number[]} heights - the height of each vertex as skied: the terrain's, a tunnel's floor inside one
 * @property {number[]} grade - grade of each segment
 * @property {number[]} width - width at each vertex
 * @property {LonLatZ[]} sketch - the sketch polyline
 * @property {SlopeStats} stats - statistics
 * @property {Reach | null} reach - how it stands to the core areas, null while no core exists
 * @property {number | null} push - metres of head a skier pushes on a slope that is not real, null where it glides
 * @property {SideCut | null} earthwork - the side cut of a slope off its mapped line that needs heavy earthwork, null where none
 * @property {SlopeSegment[]} segments - one per pair of consecutive chain nodes, top first
 */
/**
 * One segment of a slope between consecutive chain nodes, with its own figures and warnings.
 * @typedef {object} SlopeSegment
 * @property {number} length - its length, m
 * @property {number} drop - its drop, m
 * @property {number} mean_grade - its mean grade, %
 * @property {number} steep100 - its steepest 100 m grade, %
 * @property {string} class - the run class its own terrain gives
 * @property {number | null} push - metres of head a skier pushes on it, null where it glides
 * @property {SideCut | null} earthwork - the side cut it needs where its earthwork is heavy, null where none
 */
/**
 * The vertical side cut a slope's heavy earthwork needs.
 * @typedef {object} SideCut
 * @property {number} height - the deepest edge cut where the earthwork is heavy, m
 * @property {number} length - the length of the slope where it is, m
 */
/**
 * A comparison of a lift with real lifts of its type.
 * @typedef {object} LiftNote
 * @property {string} field - the compared quantity
 * @property {string} band - high or low, or the pylon fallback
 */
/**
 * The statistics of a lift.
 * @typedef {object} LiftStats
 * @property {number} bottom_z - bottom station elevation
 * @property {number} top_z - top station elevation
 * @property {number} length - horizontal length
 * @property {number} inclined_length - inclined length
 * @property {number} rise - vertical rise
 * @property {number} inclination - average inclination in percent
 * @property {number} n_pylons - number of pylons
 * @property {number} ride_time - ride time in seconds
 * @property {number} capacity - persons per hour, exactly what its carriers deliver
 * @property {number} persons - persons per chair, cabin or hanger
 * @property {number} gauge - the track gauge of its type, the least distance the simulator draws between its uphill and downhill rope, m
 * @property {number | null} carrier_spacing - whole metres between carriers along the rope, exactly as they run in 🏂 Ski, null for an aerial tram, which shuttles two cabins
 * @property {number} line_speed - the line speed of its type along the rope, m/s
 */
/**
 * The capacities ✏️ Edit may set on a circulating lift: its type's design range in whole steps, persons per hour.
 * @typedef {object} CapacityRange
 * @property {number} least - the least
 * @property {number} greatest - the greatest
 * @property {number} step - the step between two capacities
 */
/**
 * A lift of the design.
 * @typedef {object} Lift
 * @property {string} id - object id
 * @property {string} name - display name
 * @property {string | null} source_id - alpinfans id of a real lift
 * @property {import("./planner.mjs").LiftType} type - lift type
 * @property {boolean} rides_down - whether riders also ride it down: up only unless the import's or a lasso tool's way-back check or ✏️ Edit set it to ride down
 * @property {CapacityRange | null} capacity_range - the capacities ✏️ Edit may set, null for an aerial tram, whose capacity follows from its length
 * @property {number[]} person_sizes - the persons per carrier ✏️ Edit may set, a chairlift's seats per chair or a surface lift's persons per hanger, none on a gondola or an aerial tram, whose carriers always carry its type's persons
 * @property {string} bottom - bottom station node id
 * @property {string} top - top station node id
 * @property {LonLatZ[]} cable - the cable line
 * @property {number[]} along - distance of each cable vertex
 * @property {number[]} ground - terrain height under each cable vertex
 * @property {number[]} pylon_along - distance of each pylon
 * @property {Pylon[]} pylons - the pylons
 * @property {LiftStats} stats - statistics
 * @property {LiftNote[]} notes - typical-band comparisons
 * @property {LiftNote[]} warnings - extreme-band comparisons and pylon fallbacks
 * @property {boolean} strict - whether the pylons meet the full clearance
 * @property {Reach | null} reach - how it stands to the core areas, null while no core exists
 */
/**
 * A slope of an extension proposal.
 * @typedef {object} ProposalSlope
 * @property {string} id - proposal object id
 * @property {import("./planner.mjs").RunClass} class - difficulty
 * @property {LonLatZ[]} coords - the line
 * @property {number[]} width - width at each vertex
 * @property {{length: number, drop: number, steep300: number}} stats - statistics
 */
/**
 * A lift of an extension proposal.
 * @typedef {object} ProposalLift
 * @property {string} id - proposal object id
 * @property {import("./planner.mjs").LiftType} type - lift type
 * @property {LonLatZ[]} cable - the cable line, straight between its stations until the proposal is accepted
 * @property {{length: number, rise: number}} stats - statistics
 * @property {LiftNote[]} notes - typical-band comparisons
 * @property {LiftNote[]} warnings - extreme-band comparisons
 */
/**
 * An extension proposal.
 * @typedef {object} Proposal
 * @property {string} id - proposal id
 * @property {string[]} depends_on - every proposal it builds on, also through others, which its accept takes with it
 * @property {ProposalSlope[]} slopes - its slopes
 * @property {ProposalLift[]} lifts - its lifts
 * @property {boolean} ridden_down - whether skiers also ride one of its lifts down: the way-back check finds no blue or red way from its top back to its bottom, as in Connect's join where no lift with its own slope fits
 */
/**
 * A walk connection between two network points.
 * @typedef {object} HubLink
 * @property {string} a - first node id
 * @property {string} b - second node id
 * @property {LonLat} a_lonlat - first end
 * @property {LonLat} b_lonlat - second end
 * @property {boolean} both_ways - whether it is walkable both ways
 */
/**
 * The figures of some slopes and lifts.
 * @typedef {object} Figures
 * @property {number} n_slopes - number of slopes
 * @property {number} n_lifts - number of lifts
 * @property {number | null} z_min - lowest node, null without objects
 * @property {number | null} z_max - highest node, null without objects
 * @property {Readonly<Record<string, number>>} km_by_class - slope km per run class
 * @property {number} total_drop - summed drop
 * @property {number} total_slope_length - summed slope length
 * @property {Readonly<Record<string, number>>} lifts_by_type - number of lifts per type
 * @property {number} total_lift_length - summed lift length
 * @property {number} total_rise - summed rise
 */
/**
 * How an object stands to the core areas: inside one, a dead end a skier reaches from one but cannot leave back into one, or disconnected, which no way from a core reaches.
 * @typedef {"core" | "dead_end" | "disconnected"} Reach
 */
/**
 * How many of some objects are disconnected, and how many are dead ends.
 * @typedef {object} Flags
 * @property {number} n_disconnected - objects no way from a core reaches
 * @property {number} n_dead_end - objects reached from a core with no way back into one
 */
/**
 * A loose object of a core area: disconnected or a dead end, and no nearer to another core.
 * @typedef {object} LooseObject
 * @property {"slope" | "lift"} kind - its kind
 * @property {string} id - its id
 * @property {string} name - its name
 * @property {string | null} lift_type - a lift's type, none for a slope
 */
/**
 * The loose objects of a core area of one kind of reach: their figures and list.
 * @typedef {Figures & {objects: LooseObject[]}} LooseList
 */
/**
 * One core area of the summary: its own figures, and the loose objects nearest it.
 * @typedef {object} CoreSummary
 * @property {string} id - its id, kept while its lowest lift stays in it
 * @property {string} name - its unique name
 * @property {Figures} figures - the figures of its own objects
 * @property {Figures & Flags & {disconnected: LooseList, dead_ends: LooseList}} loose - the figures of its loose objects, and its disconnected objects and dead ends
 */
/**
 * The resort summary: the whole design, and every core area, the largest by lift length first.
 * @typedef {object} Summary
 * @property {Figures & Flags} whole - the figures of the whole design
 * @property {CoreSummary[]} cores - the core areas, none while the design holds no lift circuit
 */
/**
 * The planner's state of the design.
 * @typedef {object} State
 * @property {number} version - bumped by every change
 * @property {string[]} resort_ids - the loaded resorts
 * @property {PlanNode[]} nodes - nodes
 * @property {Slope[]} slopes - slopes
 * @property {Lift[]} lifts - lifts
 * @property {HubLink[]} hub_links - walk connections
 * @property {Proposal[]} proposals - open extension proposals
 * @property {Summary | null} summary - resort summary, null before any terrain
 * @property {{rects: import("./eurodem.mjs").WindowMeta[]} | null} dem_window - the rectangles of the planner's terrain mosaic, null without terrain
 * @property {number} undo_depth - number of undoable steps
 * @property {string[]} area_ids - every loaded resort area
 * @property {Readonly<Record<string, number>>} station_heights - each lift type's station height over the terrain, m, which a proposal's straight lift line keeps
 */

/**
 * The reason the planner refused an action.
 * @typedef {object} Refusal
 * @property {string} reason - the refusal reason
 * @property {Readonly<Record<string, number | string>>} detail - its numbers and words
 */
/**
 * One step of a planned route.
 * @typedef {object} RouteStep
 * @property {"slope" | "lift" | "lift_down" | "walk"} kind - what the step rides; lift_down is a gondola or tram ridden downhill
 * @property {string} id - the slope or lift id, empty for a walk
 * @property {LonLatZ[]} [coords] - the walked line, only on a walk step; the route's own line already holds it
 */
/**
 * One part of a ski leg: a slope, or a walk, which has no id.
 * @typedef {object} RoutePart
 * @property {"slope" | "walk"} kind - what the part is
 * @property {string} id - the slope id, empty for a walk
 */
/**
 * One leg of a planned route as the skier reads it: a lift ride, or the slopes and walks between two rides.
 * @typedef {{kind: "lift" | "lift_down", id: string} | {kind: "ski", parts: RoutePart[]}} RouteLeg
 */
/**
 * A route criterion.
 * @typedef {"fewest_lifts" | "shortest_slope"} Criterion
 */
/**
 * A planned route.
 * @typedef {object} Route
 * @property {LonLatZ[]} coords - the ridden line
 * @property {RouteStep[]} steps - its steps
 * @property {RouteLeg[]} legs - its legs: each lift ride, and each run of slopes and walks between two rides
 * @property {Criterion[]} criteria - every criterion of its cap it wins, in criterion order, at least one
 * @property {number} n_lifts - lift rides
 * @property {number} slope_length - distance skied
 */
/**
 * The routes per difficulty cap and criterion, null where none exists.
 * @typedef {Readonly<Record<string, Readonly<Record<string, Route | null>>>>} Routes
 */

/**
 * A reply that carries the new state.
 * @typedef {{state: State}} StateReply
 */
/**
 * The reply of a node move: the new state and the slopes detached from the node.
 * @typedef {{state: State, detached: string[]}} MoveReply
 */
/**
 * The reply of the route planner.
 * @typedef {{routes: Routes}} RoutesReply
 */
/**
 * One way a guest leaves a node: a run stretch, a lift ride up or a lift ride down.
 * @typedef {object} SkiWay
 * @property {"slope" | "lift" | "lift_down"} kind - what the way is: a run, a ride up, or a ride down
 * @property {string} id - the slope or lift id
 * @property {string} to - the node it arrives at
 * @property {LonLatZ[]} coords - its line in the direction of travel
 * @property {number[]} width - the piste width at each point of its line, 0 on a ride
 */
/**
 * One side of a junction's sign: the nearest distinct lifts its runs lead to without riding a lift, nearest first, and its runs, left to right.
 * @typedef {{lifts: string[], runs: string[]}} SkiSide
 */
/**
 * A junction's sign where its slopes part: its foot in the fork, the heading of the skier reading it, degrees, and its left and right side.
 * @typedef {{at: LonLatZ, heading: number, left: SkiSide, right: SkiSide}} SkiSign
 */
/**
 * How a tower's head holds its rope by the rope's bend over it: under it where the rope bends down, over it, as a compression tower, where it bends up, and both ways where it runs straight on.
 * @typedef {"support" | "compression" | "combined"} TowerHold
 */
/**
 * A lift's line as the simulator draws its ropes and hangs its carriers: sampled densely on the curve of its cable, with each point's distance from the bottom station and the terrain under it; the persons each of its carriers carries; its horizontal line speed and the speed its carriers pass through a station at, a detached carrier's or the line speed, m/s, and where along the line from each station's line end they change uniformly between the two, from a hood's round pillar to its front, m; the time between two circulating carriers, which leave its bottom station that often and so run exactly its carrier spacing apart along the rope, s (null for a shuttle); how long a shuttle's cabin stands in each station (null for circulating carriers), s; its stations' plan; how far its carriers hang below the rope, from their grip down to the point they are drawn from, m; its exit towers as [lon, lat, foot, head] with their distances along the line, m; how each of its line pylons, in the state's order, and each exit tower holds the rope;, how far its bottom's and its top's protected box reach along the line, m, and its type's clearance, the drop of its carriers below the rope and the ground margin under them, which its lane keeps clear of trees beyond its carriers either side, m.
 * @typedef {{cable: LonLatZ[], along: number[], ground: number[], persons: number, speed: number, station_speed: number, speed_change: [number, number], headway: number | null, dwell: number | null, plan: StationPlan, hang: number, exit_towers: [number, number, number, number][], exit_along: number[], pylon_holds: TowerHold[], exit_holds: TowerHold[], boxes: [number, number], clearance: number}} SkiRope
 */
/**
 * The plan of a lift's stations, which the simulator draws each station over and the planner's earthwork levels: how far it reaches behind the line's end and along the line, its half width and its roof's height above its platform, m.
 * @typedef {{back: number, front: number, half: number, top: number}} StationPlan
 */
/**
 * The constants the guest skis the terrain by: gravity, m/s², the ski–snow friction, the air drag's decay of the energy head per metre, upright and in a tuck, 1/m, the cruising speed skiers brake to and the speed the guest poles up to on the flat, m/s.
 * @typedef {{gravity: number, friction: number, drag: number, tuck: number, push: number}} SkiGlide
 */
/**
 * Where a slope's piste markers stand: per edge, looking downhill, the stretches along its line, each [from, to] in metres from its start as its vertices' distances measure them, that lie on no other slope's belt.
 * @typedef {{left: [number, number][], right: [number, number][]}} SkiMarkers
 */
/**
 * A tunnel a slope passes through: the slope, its entry and its exit portal at the level of the platform each stands on, the heading out of each portal along its platform, degrees, and its length, m.
 * @typedef {{slope: string, portals: [LonLatZ, LonLatZ], headings: [number, number], length: number}} SkiTunnel
 */
/**
 * A lake whose shore the loaded terrain holds whole: its level at its lowest shore, m, its water as fans of triangles from their first point and its shore's polylines with the water on their left, each a flat list of lon and lat, both off every slope's belt and every portal's and station's platform.
 * @typedef {{level: number, water: number[][], edge: number[][]}} SkiLake
 */
/**
 * The cell of the landscape under the loaded terrain whose water mask the planner shapes into lakes, exactly as its file holds it: its name, its box and its mask's deflated base64 text.
 * @typedef {{cell: string, bbox: number[], water: string}} WaterCell
 */
/**
 * A node a guest leaves: its position, the ways the design allows out of it, and the rides down of the lifts the design rides up only whose top it is, which a guest may ride all the same.
 * @typedef {{at: LonLatZ, ways: SkiWay[], against: SkiWay[]}} SkiNode
 */
/**
 * The reply of ski_signs: every node a guest leaves, with its position and ways, the sign of every junction where slopes part, and every lift's densely sampled rope, the constants the guest skis by, how near a station in plan the guest boards there, m,, the graded rows of every slope, tunnel portal's and station's platform and notch under a rope leaving a station, every lake, per slope the stretches of its left and right edge, looking downhill, that lie on no other slope's belt and outside its tunnels, where its piste markers stand, and every tunnel a slope passes through.
 * @typedef {{nodes: Readonly<Record<string, SkiNode>>, signs: Readonly<Record<string, SkiSign>>, ropes: Readonly<Record<string, SkiRope>>, glide: SkiGlide, board_m: number, earthwork: import("./drape.mjs").GradedPiece[], lakes: SkiLake[], markers: Readonly<Record<string, SkiMarkers>>, tunnels: SkiTunnel[]}} SkiSigns
 */
/**
 * The ground the ski scene's terrain is graded with: the planner's earthwork and its lakes, whose basins the drawn terrain sinks under first, and the zoom of its deepest tiles, chosen on entry by the device's memory budget.
 * @typedef {{earthwork: import("./drape.mjs").GradedPiece[], lakes: SkiLake[], zoom: number}} SceneGround
 */
/**
 * The reply of a save.
 * @typedef {{project_json: string}} SaveReply
 */
/**
 * The reply of a design summary: what the app needs of a design file, which the planner checks in full, before any of its terrain loads.
 * @typedef {object} DesignSummary
 * @property {string[]} resort_ids - the resorts it was designed on
 * @property {LonLat[][]} lines - every node as a line of one point, every slope's line and sketch, every lift's current line from bottom to top, and the imported line of every real or deleted object
 */
/**
 * The reply of a refused action: the state is unchanged.
 * @typedef {{refused: Refusal}} RefusedReply
 */
/**
 * The reply of an edit applied in part: the new name is set and the state carries it, the capacity is refused.
 * @typedef {{state: State, refused: Refusal}} PartReply
 */
/**
 * The reply of a discard: the new state and how many proposals that built on the discarded ones went with them.
 * @typedef {{state: State, dependants: number}} DiscardReply
 */
/**
 * The successful reply of each planner method.
 * @typedef {object} Replies
 * @property {StateReply} boot - boot
 * @property {StateReply} load_areas - load resorts
 * @property {StateReply} set_dem - grow the terrain mosaic
 * @property {StateReply} load_project - load a design file
 * @property {StateReply} route_slope - build a slope
 * @property {StateReply} place_lift - build a lift
 * @property {StateReply} change_lift_type - change a lift's type
 * @property {StateReply} edit - edit an object's properties
 * @property {StateReply} delete_object - delete a slope or lift
 * @property {MoveReply} move_node - move a node
 * @property {StateReply} merge_nodes - merge nodes
 * @property {StateReply} delete_nodes - delete nodes
 * @property {StateReply} cut_connection - cut a connection
 * @property {StateReply} insert_node - insert a node
 * @property {StateReply} extend - automatic extension
 * @property {StateReply} connect - resort connection
 * @property {StateReply} accept - accept proposals
 * @property {StateReply} name_objects - rename every object holding a placeholder after its place
 * @property {DiscardReply} discard_proposals - discard proposals
 * @property {StateReply} close_proposals - discard every open proposal as the user leaves their lasso tool
 * @property {RoutesReply} route_plan - plan a route
 * @property {SkiSigns} ski_signs - the guest's ways out of every node and the lifts each leads to next
 * @property {StateReply} undo - undo
 * @property {SaveReply} save - save the design
 * @property {DesignSummary} design_summary - the resorts and stored lines of a design file
 */
/**
 * A planner method name.
 * @typedef {keyof Replies} Method
 */
