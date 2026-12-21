/*
The worker protocol: which requests carry a terrain buffer, which answer without a state, and the shapes of every reply.
Requests {id, method, args, buf} answer {id, result} or {id, error}; progress is {progress, pct} with pct = -1 fatal.
*/

// Requests whose terrain buffer the planner keeps as its window, so route workers receive the same window.
export const WITH_BUFFER = new Set(["load_areas", "set_dem", "load_project"]);
// Requests that read the design without changing it answer without a state.
export const READ_ONLY_METHODS = new Set(["save", "route_plan"]);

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
 * @property {number[]} grade - grade of each segment
 * @property {number[]} width - width at each vertex
 * @property {LonLatZ[]} sketch - the sketch polyline
 * @property {SlopeStats} stats - statistics
 * @property {boolean | null} in_core - core membership, null while no core exists
 * @property {boolean | null} one_way - whether no way leads back, null while no core exists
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
 * @property {number} capacity - persons per hour
 * @property {number | null} cabin - persons per cabin, null for a type without cabins
 */
/**
 * A lift of the design.
 * @typedef {object} Lift
 * @property {string} id - object id
 * @property {string} name - display name
 * @property {string | null} source_id - alpinfans id of a real lift
 * @property {import("./planner.mjs").LiftType} type - lift type
 * @property {"set" | "carriers" | "type"} capacity_basis - where its capacity comes from: set (published or edited), estimated from its carriers, or its type's median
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
 * @property {boolean | null} in_core - core membership, null while no core exists
 * @property {boolean | null} one_way - whether no way leads back, null while no core exists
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
 * @property {LonLatZ[]} cable - the cable line
 * @property {Pylon[]} pylons - the pylons
 * @property {{length: number, rise: number, n_pylons: number, capacity: number, cabin: number | null}} stats - statistics
 * @property {LiftNote[]} notes - typical-band comparisons
 * @property {LiftNote[]} warnings - extreme-band comparisons and pylon fallbacks
 */
/**
 * An extension proposal.
 * @typedef {object} Proposal
 * @property {string} id - proposal id
 * @property {string[]} depends_on - the proposals it builds on
 * @property {ProposalSlope[]} slopes - its slopes
 * @property {ProposalLift[]} lifts - its lifts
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
 * The resort summary.
 * @typedef {object} Summary
 * @property {number} n_slopes - number of slopes
 * @property {number} n_lifts - number of lifts
 * @property {number} n_disconnected - objects outside the core
 * @property {number} n_one_way - one-way objects
 * @property {number | null} z_min - lowest node, null without nodes
 * @property {number | null} z_max - highest node, null without nodes
 * @property {Readonly<Record<string, number>>} km_by_class - slope km per run class
 * @property {number} total_drop - summed drop
 * @property {number} total_slope_length - summed slope length
 * @property {number} greatest_descent - largest single drop
 * @property {Readonly<Record<string, number>>} lifts_by_type - number of lifts per type
 * @property {number} total_lift_length - summed lift length
 * @property {number} total_rise - summed rise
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
 * @property {Box | null} dem_window - the planner's terrain window
 * @property {number} undo_depth - number of undoable steps
 * @property {string[]} area_ids - every loaded area and unassigned cell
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
 * A planned route.
 * @typedef {object} Route
 * @property {LonLatZ[]} coords - the ridden line
 * @property {RouteStep[]} steps - its steps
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
 * The reply of a save.
 * @typedef {{project_json: string}} SaveReply
 */
/**
 * The reply of a refused action: the state is unchanged.
 * @typedef {{refused: Refusal}} RefusedReply
 */
/**
 * The reply of a request that needs terrain beyond the loaded window.
 * @typedef {{needs_window: Box}} WindowReply
 */
/**
 * The successful reply of each planner method.
 * @typedef {object} Replies
 * @property {StateReply} boot - boot
 * @property {StateReply} load_areas - load resorts
 * @property {StateReply} set_dem - replace the terrain window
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
 * @property {StateReply} discard_proposals - discard proposals
 * @property {RoutesReply} route_plan - plan a route
 * @property {StateReply} undo - undo
 * @property {SaveReply} save - save the design
 */
/**
 * A planner method name.
 * @typedef {keyof Replies} Method
 */
