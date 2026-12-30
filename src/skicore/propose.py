# Copyright (c) 2026 Michael Medek
"""Automatic extension inside a lasso: candidate stations, gated runs, the lifts that serve them and the build loop.

Candidates come from the run fields. Everything generated lies strictly inside the lasso; a proposed lift holds no
capacity, so it takes its type's once accepted, and capacity never decides which system is proposed.
"""

import itertools
import math
from collections.abc import Callable, Generator, Iterator, Mapping
from dataclasses import dataclass, replace
from operator import itemgetter
from typing import Final, Protocol, TypeAliasType, TypeVar, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.stats import binom

from skicore import state
from skicore.classify import classify
from skicore.commonness import log_low, log_type_posterior, log_upper, types_by_posterior
from skicore.constants import COORD_STEP_M, M2_PER_KM2, PERCENT, RESAMPLE_SKETCH_POINTS, STEEP_SHORT_M
from skicore.derive import DeriveCache, measure_slope
from skicore.earthwork import graded_share
from skicore.edits import nearest_node, snapped_measure
from skicore.errors import ContractError
from skicore.fields import (
    PlanGrid,
    RunField,
    Searches,
    bounded_slopelines,
    cell_km2,
    cells_near,
    in_strip,
    local_maxima,
    run_field,
    skiable_cells,
)
from skicore.geo import (
    F64,
    LocalFrame,
    common_stretch_separation,
    compass_sector,
    content_key,
    crossing_pairs,
    line_segments,
    line_shares,
    memoized,
    points_in_polygon,
    polyline_inside_polygon,
    project_onto_segments,
    segment_inside_polygon,
    segments_cross_many,
)
from skicore.glide import AT_REST, CRUISE_HEAD_M, NO_JOINS, can_glide, entry_heads, glide, node_head, push_head
from skicore.graph import EdgeKind, SkiGraph, build_graph, core_labels, reached, scc_labels, star_walks, walks_from
from skicore.junctions import ranks, slope_arc, starts
from skicore.kinds import (
    COMPASS_ORDER,
    GENERATABLE,
    RUN_CLASS_ORDER,
    LiftMeasure,
    LiftOrigin,
    LiftType,
    Outcome,
    Pattern,
    RunClass,
    Stage,
    StationRole,
    profile_key,
)
from skicore.landing import landing_vertex, line_through, nearest_slope
from skicore.lifts import (
    LiftGeometry,
    LiftLine,
    Lines,
    crest_top,
    extreme_mask,
    measure_lines,
    range_notes,
    straight,
)
from skicore.loading import landed_on_lines
from skicore.model import Builder, Lift, Model, Node, Slope, frozen_map
from skicore.patterns import (
    Adjacency,
    edge_adjacency,
    ground_known,
    is_black,
    is_summit,
    is_valley,
    no_way_back,
    non_black_edges,
    purposes,
    ski_edges,
)
from skicore.pistes import (
    BeltBoxes,
    Braid,
    FrameGround,
    PisteGauge,
    belt_boxes,
    design_belts,
    in_reach,
    in_reach_of,
    run_belts,
    run_half,
    shared_with,
)
from skicore.polyline import (
    LineMeasure,
    cumulative_length,
    mean_deviation,
    points_at,
    points_to_polyline,
    resample_n,
    segment_lengths,
)
from skicore.progress import Progress
from skicore.router import RoutedRun, class_path, finish_line, generated_admitted, routed_run
from skicore.rules import Rules, generated_share
from skicore.sites import PLACE_M, Sites, site_feasible, site_log_commonness, site_measures
from skicore.terrain import DemWindow, elevation
from skicore.walks import PairEnd, Walks
from skicore.width import run_widths

T = TypeVar("T")


# A router sketch needs a start and an end cell; a slopeline of fewer cells has no run.
_MIN_SKETCH_CELLS = 2
_CROSSING = b"crossing"  # the key prefix of a crossing's route job, apart from every slopeline's

# The id prefix of a station a system creates, until admission renames it into its proposal.
_NEW_PREFIX = "new"
_MERGE_PREFIX: Final = f"{_NEW_PREFIX}:m"  # a system's nodes where a run meets a run it braids with
_BRAID_CROSSINGS: Final = 2  # a line crossed a second time is crossed again: the least braid

# A lift leads somewhere when its top offers a second way beside the slope it brings skiers to (owner rule).
LEADS_SOMEWHERE = 2

# Owner rule: a generated lift is never a surface lift, and no generatable type is preferred over another.
assert LiftType.SURFACE_LIFT not in GENERATABLE


@dataclass(frozen=True, eq=False)
class GenRun:
    """A generated run between two nodes: `lonlat` is its one final line and `run` measures exactly that line.

    Only `snapped_run` makes one from a routed run, so no measure ever describes a line before its ends were snapped.
    """

    start: str  # a model node id or a proposal-local node id (which contains ':')
    end: str
    lonlat: F64
    run: RoutedRun


@dataclass(frozen=True, eq=False)
class GenLift:
    """A generated lift between two nodes, straight between its stations."""

    bottom: str
    top: str
    geo: LiftGeometry
    rides_down: bool  # up only until the way-back check on the design with its proposal finds no way back without it


@dataclass(frozen=True, eq=False)
class Proposal:
    """One admitted system under its proposal id, with the proposals it builds on."""

    id: str
    depends_on: tuple[str, ...]
    nodes: dict[str, Node]  # proposal-local nodes
    runs: tuple[GenRun, ...]
    lifts: tuple[GenLift, ...]
    score: float

    @property
    def ridden_down(self) -> bool:
        """Whether skiers ride a lift of it down: one of its lifts rides down by the way-back check."""
        return any(x.rides_down for x in self.lifts)


@dataclass(frozen=True, eq=False)
class RouteJob:
    """One slopeline to route: the router's sketch along it and the class it is routed as."""

    key: tuple[RunClass, bytes]
    sketch_xy: F64
    run_class: RunClass


@dataclass(frozen=True, eq=False)
class RouteBatch:
    """Route jobs that may run in any order or in parallel; `tick(done)` reports that `done` of them are complete."""

    frame: LocalFrame
    jobs: tuple[RouteJob, ...]
    tick: Callable[[int], None]


class Report(Protocol):
    """A progress callback: `done` of `total` units of a stage are complete."""

    def __call__(self, *, done: int, total: int) -> None:
        """Report the progress."""


# A planning step that hands out route batches and receives each batch's paths, in job order.
Routing = Generator[RouteBatch, list[F64 | None], None]
# One settling of slopelines: at most one batch of route jobs, returning how many batches it handed out.
Settling = Generator[RouteBatch, list[F64 | None], int]

# A slopeline: its plan cells in skiing order, and the class it is routed as.
Trace = tuple[NDArray[np.intp], RunClass]
Pistes = list[tuple[F64, F64]]  # every piste of any class: its line and its half-widths
# A snapped run: its line's content digest, class and deviation, its ends' lon and lat, and its entry head.
_SnapKey = tuple[bytes, RunClass, float, float, float, float, float, float]


@dataclass(frozen=True, eq=False)
class Candidate:
    """A candidate fresh station: a field peak of typicality for one pattern and class."""

    pattern: Pattern
    run_class: RunClass
    cell: int


@dataclass
class Ctx:
    """The state of one extension: the design, the lasso, the planning grid and what has been admitted so far."""

    model: Model
    window: DemWindow
    rules: Rules
    frame: LocalFrame
    lasso_xy: F64
    pg: PlanGrid
    cache: DeriveCache
    proposals: list[Proposal]
    n_generated: dict[LiftType, int]
    routed: dict[tuple[RunClass, bytes], RoutedRun | None]  # memo: slopelines recur across rounds
    searches: Searches  # memo: the bounded slopeline searches per class and start cell
    lifts: dict[tuple[bytes, LiftType], LiftGeometry | None]  # memo: each station pair's lift of a type
    snapped: "dict[_SnapKey, tuple[F64, RoutedRun] | None]"  # memo: a run's line between nodes, by content and entry
    types: dict[bytes, dict[LiftType, float]]  # memo: each station pair's preferred types, best first, and ln(pi f)
    gates: "dict[_GateKey, _Gate]"  # memo: drafts and dependency searches check the same proposal sets again
    entries: "dict[tuple[int, ...], _Entries]"  # memo: each node's entry head per admitted proposal set
    grown: "dict[_GateKey, _Grown]"  # memo: the latest grown design, so a round's network and heads share one graph
    connectors: "dict[_ConnectorKey, GenRun | None]"  # memo: a connecting slope between two nodes, by entry head
    pistes: dict[bytes, Braid | None]  # memo: whether two belts are one piste, by their content; recurs across rounds
    braids: dict[bytes, Braid | None]  # memo: how a line braids with one run, by their content; recurs across rounds
    served_before: NDArray[np.bool_]  # per active cell: served by a run of the design before the extension
    anchors: frozenset[str]  # the nodes of every network with a node in the lasso when the extension started
    networks: tuple[frozenset[str], ...]  # every network of the design when the extension started, never joined
    black: frozenset[str]  # the design's black runs when the extension started


# --- the grown network -------------------------------------------------------------------------------------------


def slope_id(*, proposal_id: str, k: int) -> str:
    """The id of a proposal's k-th run in the grown model and in the app.

    Args:
        proposal_id: The proposal id.
        k: The run's index in the proposal.
    """
    return f"{proposal_id}:s{k}"


def lift_id(*, proposal_id: str, k: int) -> str:
    """The id of a proposal's k-th lift in the grown model and in the app.

    Args:
        proposal_id: The proposal id.
        k: The lift's index in the proposal.
    """
    return f"{proposal_id}:l{k}"


def gen_slope(*, sid: str, run: GenRun, start: str, end: str) -> Slope:
    """A generated run as a slope of the design: its one final line, drawn as its own sketch.

    Args:
        sid: The slope id.
        run: The generated run.
        start: The node id it starts at.
        end: The node id it ends at.
    """
    return Slope(
        id=sid,
        name=None,
        placeholder=False,
        sources=(),
        nodes=(start, end),
        breaks=(0, len(run.lonlat) - 1),
        coords=np.column_stack((run.lonlat, run.run.m.z)),
        sketch=run.lonlat,
        difficulty=None,
    )


def gen_lift(*, lid: str, lift: GenLift, bottom: str, top: str) -> Lift:
    """A generated lift as a placed lift of the design, with no capacity of its own, so it takes its type's.

    Args:
        lid: The lift id.
        lift: The generated lift.
        bottom: The bottom station's node id.
        top: The top station's node id.
    """
    return Lift(
        id=lid,
        name=None,
        placeholder=False,
        sources=(),
        lift_type=lift.geo.lift_type,
        bottom=bottom,
        top=top,
        capacity=None,
        persons=None,
        rides_down=lift.rides_down,
    )


def working_model(*, base: Model, proposals: list[Proposal]) -> Model:
    """The model with the admitted proposals applied under their proposal-local ids.

    Args:
        base: The design.
        proposals: The admitted proposals.
    """
    b = Builder.of(model=base)
    for p in proposals:
        b.nodes.update(p.nodes)
        for k, r in enumerate(p.runs):
            sid = slope_id(proposal_id=p.id, k=k)
            b.slopes[sid] = gen_slope(sid=sid, run=r, start=r.start, end=r.end)
        for k, lift in enumerate(p.lifts):
            lid = lift_id(proposal_id=p.id, k=k)
            b.lifts[lid] = gen_lift(lid=lid, lift=lift, bottom=lift.bottom, top=lift.top)
    return b.done()


@dataclass(frozen=True, eq=False)
class Network:
    """The grown networks on the planning grid."""

    dist_core: F64  # per active cell: distance to the core
    stations_xy: F64
    station_nodes: tuple[Node, ...]  # every lift station of the grown design, each lift's bottom then its top
    lift_segments: tuple[F64, F64]
    fields: dict[tuple[RunClass, Pattern], RunField]  # per admitted class and pattern, from the sources
    served: NDArray[np.bool_]  # per active cell: within the learned serving radius of a run of the design
    skiable: NDArray[np.bool_]  # per active cell: reached by a run field of the networks, either way
    node_cells: NDArray[np.intp]  # the planning cells of the grown networks' nodes
    graph: SkiGraph  # the grown design's graph, on which a system's purposes are measured
    to_bottom: NDArray[np.bool_]  # per graph node: whether skiing from it reaches a lift's bottom
    back: Adjacency  # the runs and walks reversed: which nodes reach a place on skis
    reach_to: dict[str, NDArray[np.bool_]]  # memo: per node id, the graph nodes skiing from which reaches it
    standing: "dict[tuple[str, float, float, float], Node | None]"  # memo: per station, where it stands on a run
    segs: "RunSegments"  # every run of the grown design as segments
    stops: "RunStops"  # where a new station on a run meets the graph
    pistes: Pistes  # every slope of the grown design as its piste, whatever its class
    piste_boxes: BeltBoxes  # the boxes of the pistes, which every system of the round is compared with


def design_networks(*, model: Model, window: DemWindow, rules: Rules) -> tuple[frozenset[str], ...]:
    """The networks of the design: every strongly connected component holding a whole lift, by its smallest node id.

    Args:
        model: The design.
        window: The loaded DEM window.
        rules: The planner parameters.
    """
    graph = build_graph(model=model, window=window, rules=rules)
    if graph.n_nodes == 0:
        return ()
    elif graph.n_nodes != 0:
        labels, cores = core_labels(graph=graph, model=model)
        ids = graph.node_ids[: graph.n_model]
        nets = [frozenset(n for i, n in enumerate(ids) if labels.item(i) == lab) for lab in cores]
        return tuple(sorted(nets, key=min))
    else:
        msg = "unreachable: a design graph has nodes or not"
        raise ValueError(msg)


def lasso_networks(
    *, model: Model, networks: tuple[frozenset[str], ...], frame: LocalFrame, lasso_xy: F64
) -> frozenset[str]:
    """The nodes of every network the lasso touches: each network with at least one node inside the drawn polygon.

    Args:
        model: The design.
        networks: The design's networks.
        frame: The extension's local frame.
        lasso_xy: The drawn lasso polygon in the frame.
    """
    ids = sorted(model.nodes)
    inside = points_in_polygon(
        points_xy=frame.xy_of(lonlat=model.lonlats(ids=ids)), polygon_xy=lasso_xy
    )  # the drawn polygon itself
    in_lasso = {n for i, n in enumerate(ids) if inside.item(i)}
    return frozenset(n for net in networks if net & in_lasso for n in net)


def grown_labels(*, ctx: Ctx, graph: SkiGraph, labels: NDArray[np.int32]) -> set[int]:
    """The SCC labels of the grown networks: every component that holds a node of a starting network.

    Args:
        ctx: The extension state.
        graph: The graph the labels belong to.
        labels: The component label of each graph node.
    """
    return {labels.item(graph.index(node_id=n)) for n in ctx.anchors}


def lift_segments(*, ctx: Ctx, model: Model) -> tuple[F64, F64]:
    """Every lift of the model as a plane segment.

    Args:
        ctx: The extension state.
        model: The model whose lifts are taken.

    Returns:
        The (bottoms, tops) in the frame.
    """
    pairs: list[list[F64]] = [[model.nodes[x.bottom].lonlat, model.nodes[x.top].lonlat] for x in model.lifts.values()]
    ll: F64 = np.asarray(pairs, dtype=np.float64)
    ll = ll.reshape(-1, 2, 2)
    return ctx.frame.xy_of(lonlat=ll[:, 0]).reshape(-1, 2), ctx.frame.xy_of(lonlat=ll[:, 1]).reshape(-1, 2)


def _distances_to(*, pts: F64, act: F64) -> F64:
    """The distance of each active cell centre to its nearest point; infinite when there are no points.

    Args:
        pts: The points, (k, 2).
        act: The active cell centres, (n, 2).

    Returns:
        The (n,) distances.
    """
    if not len(pts):
        far: F64 = np.full(len(act), np.inf)
        return far
    elif len(pts):
        centres: np.ndarray[tuple[int, int], np.dtype[np.float64]] = act.reshape(-1, 2)
        query: tuple[F64, NDArray[np.intp]] = cKDTree(pts).query(centres)
        return np.asarray(query[0])
    else:
        msg = "unreachable: there are points or not"
        raise ValueError(msg)


def _fields(*, ctx: Ctx, sources: NDArray[np.intp], report: Report) -> dict[tuple[RunClass, Pattern], RunField]:
    """The run fields of every admitted class from the sources, towards a new top and towards a new valley station.

    Args:
        ctx: The extension state.
        sources: The networks' source cells, at least one.
        report: Called with the fields computed so far and their number.
    """
    keys = [(c, p) for c in RUN_CLASS_ORDER for p in (Pattern.NEW_TOP, Pattern.NEW_VALLEY)]
    fields: dict[tuple[RunClass, Pattern], RunField] = {}
    for i, (cls, pat) in enumerate(keys):
        fields[cls, pat] = run_field(pg=ctx.pg, sources=sources, run_class=cls, reverse=pat == Pattern.NEW_TOP)
        report(done=i + 1, total=len(keys))
    return fields


def with_ways_back(*, ctx: Ctx, prop: Proposal, on: list[Proposal]) -> Proposal:
    """A proposal whose lifts ride down where the way-back check finds no way back on the design with it (owner rule).

    Args:
        ctx: The extension state.
        prop: The proposal.
        on: The proposals it builds on, applied before it.
    """
    model = working_model(base=ctx.model, proposals=[*on, prop])
    graph = build_graph(model=model, window=ctx.window, rules=ctx.rules)
    ids = [lift_id(proposal_id=prop.id, k=k) for k in range(len(prop.lifts))]
    black = black_runs(ctx=ctx, proposals=[*on, prop])
    down = no_way_back(graph=graph, black=black, lifts=[model.lifts[i] for i in ids])
    return replace(prop, lifts=tuple(replace(x, rides_down=i in down) for i, x in zip(ids, prop.lifts, strict=True)))


def ways_back(*, ctx: Ctx, proposals: list[Proposal]) -> list[Proposal]:
    """Every proposal, its lifts set to ride down by the way-back check on the design, what it builds on and itself.

    A proposal is accepted only with what it builds on, its dependencies closed already, so the check holds for every
    set accepted with it.

    Args:
        ctx: The extension state.
        proposals: The proposals of the lasso tool, each after every proposal it builds on.
    """
    return [with_ways_back(ctx=ctx, prop=p, on=[q for q in proposals if q.id in p.depends_on]) for p in proposals]


def black_runs(*, ctx: Ctx, proposals: list[Proposal]) -> frozenset[str]:
    """The black runs of the design with the proposals applied, by slope id.

    Args:
        ctx: The extension state, holding the design's black runs.
        proposals: The proposals applied.
    """
    made = {
        slope_id(proposal_id=p.id, k=k)
        for p in proposals
        for k, r in enumerate(p.runs)
        if is_black(run_class=r.run.label)
    }
    return ctx.black | made


def non_black_reach(*, ctx: Ctx, graph: SkiGraph, black: frozenset[str]) -> NDArray[np.bool_]:
    """Per graph node: whether a skier reaches it from the starting networks riding lifts, walking and skiing no black.

    Args:
        ctx: The extension state.
        graph: The grown design's graph.
        black: The grown design's black runs.
    """
    adj = edge_adjacency(graph=graph, edges=non_black_edges(graph=graph, black=black), reverse=False)
    return reached(adj=adj, sources=np.asarray([graph.index(node_id=n) for n in sorted(ctx.anchors)], dtype=np.intp))


def _clean_places(*, graph: SkiGraph, slope: Slope, pts: F64, black: frozenset[str], clean: NDArray[np.bool_]) -> F64:
    """The places of a run a skier reaches without a black run.

    All of a run that is not black and starts at such a place, else only its chain nodes that are such places.

    Args:
        graph: The grown design's graph.
        slope: The run.
        pts: Its vertices in the frame.
        black: The grown design's black runs.
        clean: Per graph node whether it is reached without a black run.

    Returns:
        The places, (k, 2).
    """
    whole = slope.id not in black and clean.item(graph.index(node_id=slope.nodes[0]))
    if whole:
        return pts
    elif not whole:
        at = [b for n, b in zip(slope.nodes, slope.breaks, strict=True) if clean.item(graph.index(node_id=n))]
        return pts[np.asarray(at, dtype=np.intp)].reshape(-1, 2)
    else:
        assert_never(whole)


def runs_serve(*, pg: PlanGrid, frame: LocalFrame, model: Model, rules: Rules) -> NDArray[np.bool_]:
    """The active cells within the learned serving radius of a run of the model.

    Args:
        pg: The planning grid.
        frame: The extension's local frame.
        model: The design.
        rules: The planner parameters.
    """
    runs: list[F64] = [frame.xy_of(lonlat=s.coords[:, :2]) for s in model.slopes.values()]
    return cells_near(pg=pg, xy=np.vstack([np.zeros((0, 2)), *runs]), radius=rules.commonness.serve_radius_m)


def network(*, ctx: Ctx, design: "_Grown", report: Report) -> Network | None:
    """The grown networks on the planning grid (the strict gate: generated things join one of them).

    Args:
        ctx: The extension state.
        design: The grown design with its graph.
        report: Called with the fields computed so far and their number.

    Returns:
        The networks' sources, distances, stations, lift lines, run fields and reach, or None when they hold no
        source cell.
    """
    model, graph, labels = design.model, design.graph, design.labels
    grown = grown_labels(ctx=ctx, graph=graph, labels=labels)
    in_core = frozenset(n for i, n in enumerate(graph.node_ids[: graph.n_model]) if labels.item(i) in grown)
    places = _places(ctx=ctx, model=model, graph=graph, in_core=in_core)
    core_xy: F64 = np.vstack([np.zeros((0, 2)), *places.core])  # the empty block keeps a network without a core 2D
    cells: NDArray[np.intp] = ctx.pg.cells_of(xy=np.vstack([np.zeros((0, 2)), *places.clean]))
    act = ctx.pg.xy(cells=np.arange(ctx.pg.n))
    sources: NDArray[np.intp] = np.unique(cells[cells >= 0])
    if sources.size == 0:
        return None
    elif sources.size != 0:
        fields = _fields(ctx=ctx, sources=sources, report=report)
        node_cells = ctx.pg.cells_of(xy=ctx.frame.xy_of(lonlat=model.lonlats(ids=sorted(in_core))))
        back = edge_adjacency(graph=graph, edges=ski_edges(graph=graph), reverse=True)
        pistes = design_belts(model=model, window=ctx.window, rules=ctx.rules, cache=ctx.cache, frame=ctx.frame)
        return Network(
            dist_core=_distances_to(pts=core_xy, act=act),
            stations_xy=np.asarray(places.stations, dtype=np.float64).reshape(-1, 2),
            station_nodes=tuple(model.nodes[n] for x in model.lifts.values() for n in (x.bottom, x.top)),
            lift_segments=lift_segments(ctx=ctx, model=model),
            fields=fields,
            served=runs_serve(pg=ctx.pg, frame=ctx.frame, model=model, rules=ctx.rules),
            skiable=skiable_cells(pg=ctx.pg, fields=fields.values()),
            node_cells=np.unique(node_cells[node_cells >= 0]),
            graph=graph,
            to_bottom=reached(
                adj=back,
                sources=np.asarray([graph.index(node_id=x.bottom) for x in model.lifts.values()], dtype=np.intp),
            ),
            back=back,
            reach_to={},
            standing={},
            segs=run_segments(ctx=ctx, model=model),
            stops=run_stops(model=model, graph=graph),
            pistes=pistes,
            piste_boxes=belt_boxes(belts=pistes),
        )
    else:
        msg = "unreachable: the network has sources or not"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class _Places:
    """The core's lines in the frame, the core's places without black, and every lift station of the grown design."""

    core: list[F64]
    clean: list[F64]
    stations: list[F64]


def _places(*, ctx: Ctx, model: Model, graph: SkiGraph, in_core: frozenset[str]) -> _Places:
    """The core's runs and lift lines in the frame, the core's places without black, and every lift station.

    Args:
        ctx: The extension state.
        model: The grown model.
        graph: Its graph.
        in_core: The nodes of the grown networks.
    """
    out = _Places(core=[], clean=[], stations=[])
    black = black_runs(ctx=ctx, proposals=ctx.proposals)
    clean = non_black_reach(ctx=ctx, graph=graph, black=black)
    for s in (s for s in model.slopes.values() if s.nodes[0] in in_core and s.nodes[-1] in in_core):
        pts = ctx.frame.xy_of(lonlat=s.coords[:, :2])
        out.core.append(pts)
        out.clean.append(_clean_places(graph=graph, slope=s, pts=pts, black=black, clean=clean))
    for lift in model.lifts.values():
        a, b = (ctx.frame.xy_of(lonlat=model.nodes[n].lonlat[None, :])[0, :] for n in (lift.bottom, lift.top))
        out.stations.extend((a, b))
    for lift in (x for x in model.lifts.values() if x.bottom in in_core and x.top in in_core):
        a, b = (ctx.frame.xy_of(lonlat=model.nodes[n].lonlat[None, :])[0, :] for n in (lift.bottom, lift.top))
        out.core.append(np.vstack((a, b)))
        out.clean.extend(
            xy[None, :] for n, xy in ((lift.bottom, a), (lift.top, b)) if clean.item(graph.index(node_id=n))
        )
    return out


@dataclass(frozen=True, eq=False)
class RunSegments:
    """Every run of a design as plane segments, each with the run it belongs to."""

    a: F64  # (S, 2) segment starts in the frame
    b: F64  # (S, 2) segment ends
    run: NDArray[np.intp]  # (S,) the run of each segment
    lo: F64  # (S, 2) the lower corner of each segment's bounding box
    hi: F64  # (S, 2) the upper corner
    centres: cKDTree  # the boxes' centres: a station looks up only the segments around it
    reach: float  # the largest half side of a box, m
    beside: "dict[tuple[float, float, float], Beside]"  # memo: the runs beside a station, by its place

    def around(self, *, xy: F64, radius: float) -> NDArray[np.intp]:
        """The segments whose bounding box lies within a distance of a point on each axis, in order.

        Every such box has its centre within radius + reach on each axis; twice that radius is a superset whatever the
        rounding, and the exact box test decides.
        """
        near = self.centres.query_ball_point(xy, r=2.0 * (radius + self.reach), p=np.inf)
        cand = np.sort(np.asarray(near, dtype=np.intp))
        return cand[np.all((self.lo[cand] - radius <= xy) & (xy <= self.hi[cand] + radius), axis=1)]


def run_segments(*, ctx: Ctx, model: Model) -> RunSegments:
    """The runs of a design as plane segments in the extension's frame.

    Args:
        ctx: The extension state.
        model: The design.
    """
    return segments_of(lines=[ctx.frame.xy_of(lonlat=s.coords[:, :2]) for s in model.slopes.values()])


def segments_of(*, lines: list[F64]) -> RunSegments:
    """Runs given by their lines in the frame as plane segments.

    Args:
        lines: Each run's vertices, (n, 2).
    """
    a, b, run = line_segments(lines=lines)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    reach = float(np.max(hi - lo, initial=0.0)) / 2.0
    return RunSegments(a=a, b=b, run=run, lo=lo, hi=hi, centres=cKDTree((lo + hi) / 2.0), reach=reach, beside={})


@dataclass(frozen=True, eq=False)
class RunStops:
    """The grown design's runs as the graph splits them, so a new station on a run meets the graph where it would.

    Per segment of the runs' `RunSegments`, the arc length of its two ends along its run as the graph measures it, and
    the graph's sub-edges of every run sorted by run and position along it.
    """

    arc0: F64  # (S,) arc length at each segment's start
    arc1: F64  # (S,) at its end
    start: NDArray[np.intp]  # (R + 1,) run r holds the sub-edges start[r] to start[r + 1]
    s1: F64  # where each sub-edge ends along its run
    upper: NDArray[np.int64]  # each sub-edge's upper graph node
    lower: NDArray[np.int64]  # its lower graph node


def run_stops(*, model: Model, graph: SkiGraph) -> RunStops:
    """The sub-edges of the grown design's runs in the graph, per run in order along it.

    Args:
        model: The grown model, whose runs `run_segments` cuts in the same order.
        graph: Its graph.
    """
    slopes = list(model.slopes.values())
    arcs = [slope_arc(slope=s) for s in slopes]
    run_of = {s.id: k for k, s in enumerate(slopes)}
    sub = np.flatnonzero(graph.of_kind(kinds=(EdgeKind.SLOPE,)))
    run = np.asarray([run_of[graph.edge_entity[e]] for e in sub.tolist()], dtype=np.intp)
    order = np.lexsort((graph.edge_s0[sub], run))
    sub, run = sub[order], run[order]
    return RunStops(
        arc0=np.concatenate([np.zeros(0), *(a[:-1] for a in arcs)]),
        arc1=np.concatenate([np.zeros(0), *(a[1:] for a in arcs)]),
        start=np.concatenate(([0], np.cumsum(np.bincount(run, minlength=len(slopes))))).astype(np.intp),
        s1=graph.edge_s1[sub],
        upper=graph.edge_u[sub],
        lower=graph.edge_v[sub],
    )


def _nearest_on_runs(*, segs: RunSegments, xy: F64, radius: float) -> tuple[NDArray[np.intp], F64, F64]:
    """Each run's nearest segment to a point within a radius, the distance and the share along it of the nearest place.

    A segment within the radius has its bounding box within it, so only those segments are projected.

    Args:
        segs: The runs.
        xy: The point in the frame.
        radius: The distance, m.

    Returns:
        The segments, one per run within the radius in run order, their distances and the shares.
    """
    keep = segs.around(xy=xy, radius=radius)
    d, share = project_onto_segments(points_xy=xy[None, :], a=segs.a[keep], b=segs.b[keep])
    on = d <= radius
    keep, d, share = keep[on], d[on], share[on]
    order = np.lexsort((d, segs.run[keep]))
    run = segs.run[keep][order]
    first = order[np.flatnonzero(np.r_[True, run[1:] != run[:-1]][: run.size])]
    return keep[first], d[first], share[first]


def station_stops(*, ctx: Ctx, net: "Network", node: Node) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The sub-edges a new station is a stop of: of every run within the merge distance, the one at its nearest place.

    The resort graph makes a node within the merge distance of a run a stop of it, so a skier at the station skis on to
    the sub-edge's lower node and every skier on the sub-edge passes the station.

    Args:
        ctx: The extension state.
        net: The grown networks.
        node: The new station.
    """
    at, _ = stop_places(ctx=ctx, net=net, node=node)
    return net.stops.upper[at], net.stops.lower[at]


def stop_places(*, ctx: Ctx, net: "Network", node: Node) -> tuple[NDArray[np.intp], F64]:
    """Where a new station stops the runs within the merge distance: each sub-edge and the arc along its run.

    Args:
        ctx: The extension state.
        net: The grown networks.
        node: The new station.

    Returns:
        The index of each sub-edge in the run stops and the station's arc length along that sub-edge's run, m.
    """
    st = net.stops
    xy = ctx.frame.xy_of(lonlat=node.lonlat[None, :])[0, :]
    seg, _, share = _nearest_on_runs(segs=net.segs, xy=xy, radius=ctx.rules.hubs.merge_m)
    arc = st.arc0[seg] + share * (st.arc1[seg] - st.arc0[seg])
    run = net.segs.run[seg]
    lo, hi = st.start[run], st.start[run + 1]
    # A run's sub-edges lie sorted along it, so the one holding the place is the first that ends at or beyond it.
    at = np.asarray(
        [
            k + int(np.searchsorted(st.s1[k:m], a))
            for k, m, a in zip(lo.tolist(), hi.tolist(), arc.tolist(), strict=True)
        ],
        dtype=np.intp,
    )
    return np.minimum(at, hi - 1), arc


# --- candidates --------------------------------------------------------------------------------------------------


def aspect_weight(*, bearing: F64, rules: Rules) -> F64:
    """The learned aspect weight of each fall-line bearing, by its compass octant.

    Args:
        bearing: Compass bearings in degrees.
        rules: The planner parameters.
    """
    per_octant: list[float] = [rules.aspect_weight[c] for c in COMPASS_ORDER]
    weights: F64 = np.asarray(per_octant)[compass_sector(bearing=bearing)]
    return np.asarray(weights)


def realism_of(*, drop: F64, cost: F64, run_class: RunClass, rules: Rules) -> F64:
    """The ratio rho = the cost of the drop at the class target grade over the actual field cost.

    Args:
        drop: The drop of each slopeline in metres.
        cost: The field cost of each slopeline.
        run_class: The class the field was computed for.
        rules: The planner parameters.

    Returns:
        The realism of each slopeline, zero where the cost is not positive.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        rho: F64 = np.where(cost > 0, (PERCENT * drop / rules.runs[run_class].target) / cost, 0.0)
        return np.asarray(rho)


def _top_cells(*, fld: RunField, pattern: Pattern, cells: NDArray[np.intp]) -> NDArray[np.intp]:
    """The cell of each slopeline's lift top: the fresh cell of a new top, the network source of a new valley."""
    if pattern == Pattern.NEW_TOP:
        return cells
    elif pattern == Pattern.NEW_VALLEY:
        return np.asarray(fld.source[cells], dtype=np.intp)
    else:
        assert_never(pattern)


def _station_commonness(*, ctx: Ctx, tops: NDArray[np.intp]) -> F64:
    """The log of how common each candidate's lift top is as a station; it ranks and never gates.

    Its top's slope and elevation for the type it is most common for. How far the top lies from the network is the
    length of its lift, which the lift's own commonness ranks, so it enters no second time here.

    Args:
        ctx: The extension state.
        tops: The slopelines' lift tops' cells.
    """
    pg, tables = ctx.pg, ctx.rules.commonness
    steep = pg.terrain.steepness[pg.cy[tops], pg.cx[tops]]
    z = pg.z(cells=tops)
    per_type = [
        log_upper(x=steep, q=tables.lifts[t][LiftMeasure.TOP_SLOPE])
        + log_upper(x=z, q=tables.lifts[t][LiftMeasure.TOP_ELEV])
        for t in GENERATABLE
    ]
    return np.asarray(np.maximum.reduce(per_type), dtype=np.float64)


def _peaks(*, ctx: Ctx, cells: NDArray[np.intp], typ: F64, ok: NDArray[np.bool_]) -> NDArray[np.intp]:
    """The admissible cells that are local typicality maxima within the suppression radius, one per plateau, best first.

    Args:
        ctx: The extension state.
        cells: The slopeline cells.
        typ: The typicality of each slopeline.
        ok: Whether each slopeline is admissible.

    Returns:
        Indices into `cells` of every peak, the most typical first; the suppression radius bounds their number.
    """
    cal, pg = ctx.rules.calibration, ctx.pg
    grid_typ: F64 = np.full(pg.terrain.shape, -np.inf)
    grid_typ[pg.cy[cells[ok]], pg.cx[cells[ok]]] = typ[ok]
    peak = local_maxima(grid=grid_typ, radius=max(1, round(cal.ext_nms_m / pg.terrain.step)))
    idx: NDArray[np.intp] = np.nonzero(peak[pg.cy[cells], pg.cx[cells]] & ok)[0]
    order: NDArray[np.intp] = np.argsort(-typ[idx], kind="stable")
    best: NDArray[np.intp] = idx[order]
    return best


def candidates(*, ctx: Ctx, fld: RunField, pattern: Pattern, net: Network) -> list[Candidate]:
    """The candidate fresh stations of one field: typicality peaks among the admissible slopelines.

    Args:
        ctx: The extension state.
        fld: The run field.
        pattern: Whether the fresh station is a new top or a new valley station.
        net: The grown networks.

    Returns:
        The candidates, best first.
    """
    pg = ctx.pg
    cells: NDArray[np.intp] = np.nonzero(np.isfinite(fld.dist) & (fld.source >= 0))[0]
    if cells.size == 0:
        return []
    elif cells.size != 0:
        dz = pg.z(cells=cells) - pg.z(cells=fld.source[cells])
        if pattern == Pattern.NEW_VALLEY:
            dz = -dz
        elif pattern == Pattern.NEW_TOP:
            pass  # a new top rises above its source
        else:
            assert_never(pattern)
        rho = realism_of(drop=dz, cost=fld.dist[cells], run_class=fld.run_class, rules=ctx.rules)
        station = _station_commonness(ctx=ctx, tops=_top_cells(fld=fld, pattern=pattern, cells=cells))
        # A small drop ranks as rare as a real lift's vertical that small, of the type it is most common for; it is
        # never cut off, and no type is preferred over another.
        tables = ctx.rules.commonness.lifts
        drop = np.maximum.reduce([log_low(x=dz, q=tables[t][LiftMeasure.VERTICAL]) for t in GENERATABLE])
        # Typicality: the vertical a slopeline opens, never capped, where real runs face, times min(rho, 1); the
        # networks enter through the drop and the station commonness alone.
        alpha = aspect_weight(bearing=pg.terrain.fall_bearing[pg.cy[cells], pg.cx[cells]], rules=ctx.rules)
        typ = dz * alpha * np.minimum(rho, 1.0) * np.exp(station + drop)
        # A station stands as far from the network as a generated lift of any generatable type reaches, descending;
        # nearness otherwise ranks through its lift's length, never by a learned median.
        shortest = min(ctx.rules.lifts[t].extreme.length[0] for t in GENERATABLE)
        ok = (net.dist_core[cells] >= shortest) & (dz > 0) & (rho > 0)
        idx = _peaks(ctx=ctx, cells=cells, typ=typ, ok=ok)
        return _sited(ctx=ctx, pattern=pattern, run_class=fld.run_class, cells=cells[idx], typ=typ[idx])
    else:
        msg = "unreachable: a field reaches cells or not"
        raise ValueError(msg)


def _sited(*, ctx: Ctx, pattern: Pattern, run_class: RunClass, cells: NDArray[np.intp], typ: F64) -> list[Candidate]:
    """The peaks whose fresh station stands on buildable ground, ranked again by how common real stations' sites are.

    Args:
        ctx: The extension state.
        pattern: Whether the fresh station is a new top or a new valley station.
        run_class: The field's class.
        cells: The peaks' fresh cells, best first.
        typ: Their typicality.

    Returns:
        The candidates, best first.
    """
    any_peak = bool(cells.size)
    if any_peak:
        role = _fresh_role(pattern=pattern)
        lonlat = ctx.frame.lonlat_of(xy=ctx.pg.xy(cells=cells))
        sites = sites_of(ctx=ctx, lonlat=lonlat, z=ctx.pg.z(cells=cells))
        ok = site_feasible(sites=sites, role=role, rules=ctx.rules)
        ranked = typ * np.exp(np.where(ok, site_log_commonness(sites=sites, role=role, rules=ctx.rules), 0.0))
        order = [k for k in np.argsort(-ranked, kind="stable").tolist() if ok.item(k)]
        return [Candidate(pattern=pattern, run_class=run_class, cell=cells.item(k)) for k in order]
    elif not any_peak:
        return []
    else:
        assert_never(any_peak)


def _fresh_role(*, pattern: Pattern) -> StationRole:
    """The role of a candidate's fresh station: the top of a new top, the bottom of a new valley station."""
    if pattern == Pattern.NEW_TOP:
        return StationRole.TOP
    elif pattern == Pattern.NEW_VALLEY:
        return StationRole.BOTTOM
    else:
        assert_never(pattern)


# --- runs and systems ----------------------------------------------------------------------------------------------


def gate_run(*, ctx: Ctx, run: RoutedRun, entry_head: float) -> bool:
    """The router's admission of the line itself and the lasso; nothing learned gates it.

    The admission (descent, steep300 cap of its routed class, glide rule) is rechecked on this line, so moved ends meet
    the router's contract; length, terrain band and cross-slope never gate it.

    Args:
        ctx: The extension state.
        run: The routed run.
        entry_head: The head a skier enters the run with: its start node's, or the cruising head before it has one.
    """
    return generated_admitted(
        m=run.m, run_class=run.routed_as, rules=ctx.rules, entry_head=entry_head
    ) and polyline_inside_polygon(line_xy=run.m.xy, polygon_xy=ctx.lasso_xy)


def snapped_run(*, ctx: Ctx, run: RoutedRun, start: Node, end: Node, entry_head: float) -> GenRun | None:
    """The one emitter of a generated run: its ends snapped onto its nodes, then measured and gated on that line.

    Args:
        ctx: The extension state.
        run: The routed run, its ends near the nodes.
        start: The node the run starts at.
        end: The node the run ends at.
        entry_head: The head a skier enters it with in the design the run is built into: at rest at the top of its
            system's own lift, which the start becomes even where runs arrive there now.

    Returns:
        The run on its final line, or None when that line meets unknown terrain or fails a run gate.
    """
    # Keyed by what the line is made of, the run's line, class and deviation: equal runs of other rounds share it.
    key = (
        content_key(arrays=(run.xy,)),
        run.routed_as,
        run.deviation,
        start.lon,
        start.lat,
        end.lon,
        end.lat,
        entry_head,
    )
    line = memoized(
        table=ctx.snapped,
        key=key,
        make=lambda: _snapped_line(ctx=ctx, run=run, ends=(start, end), entry_head=entry_head),
    )
    if line is None:
        return None
    elif isinstance(line, tuple):
        return GenRun(start=start.id, end=end.id, lonlat=line[0].copy(), run=line[1])
    else:
        assert_never(line)


def start_head(*, ctx: Ctx, start: str, lift_top: str) -> float:
    """The head a skier enters a system's run with: at rest at the top of its lift, else the head of its start node.

    Args:
        ctx: The extension state.
        start: The node the run starts at.
        lift_top: The top station of the system's lift.

    Returns:
        The entry head, m.
    """
    at_top = start == lift_top
    if at_top:
        return AT_REST
    elif not at_top:
        return node_entry(ctx=ctx, node_id=start)
    else:
        assert_never(at_top)


def node_entry(*, ctx: Ctx, node_id: str) -> float:
    """The head a skier carries into a node of the design grown by the admitted proposals; at rest at a fresh node.

    The heads are walked once per admitted proposal set; a lift top and a node no run reaches are at rest.

    Args:
        ctx: The extension state.
        node_id: The node.

    Returns:
        The entry head, m.
    """
    # Keyed by the proposals themselves, which the entry holds alive: backtracking reuses a proposal id for another
    # design, whose heads differ.
    entries = memoized(table=ctx.entries, key=tuple(id(p) for p in ctx.proposals), make=lambda: _entries_of(ctx=ctx))
    return node_head(heads=entries.heads, node=node_id)


def _entries_of(*, ctx: Ctx) -> "_Entries":
    """The entry heads of the design grown by the admitted proposals."""
    grown = grown_design(ctx=ctx, proposals=ctx.proposals)
    model = grown.model
    measures = {
        s.id: measure_slope(slope=s, window=ctx.window, rules=ctx.rules, cache=ctx.cache) for s in model.slopes.values()
    }
    heads = entry_heads(model=model, graph=grown.graph, measures=measures, memo=ctx.cache.glides)
    return _Entries(held=tuple(ctx.proposals), heads=heads)


@dataclass(frozen=True, eq=False)
class _Entries:
    """The entry heads of the design grown by a set of proposals, holding them so no identity is reused."""

    held: tuple[Proposal, ...]
    heads: dict[str, float]


def _snapped_line(
    *, ctx: Ctx, run: RoutedRun, ends: tuple[Node, Node], entry_head: float
) -> tuple[F64, RoutedRun] | None:
    """A run's line with its ends on two nodes, measured and gated there: what only their positions decide.

    Args:
        ctx: The extension state.
        run: The routed run, its ends near the nodes.
        ends: The node the run starts at and the node it ends at.
        entry_head: The head a skier enters it with.

    Returns:
        The line's lon/lat and the run on it, or None when the line meets unknown terrain or fails a run gate.
    """
    frame = ctx.frame
    start, end = ends
    lonlat = frame.lonlat_of(xy=run.xy)
    lonlat[0, :], lonlat[-1, :] = start.lonlat, end.lonlat
    m = snapped_measure(window=ctx.window, frame=frame, xy=frame.xy_of(lonlat=lonlat), rules=ctx.rules)
    if m is None:
        return None
    elif isinstance(m, LineMeasure):
        # The deviation compares the router's line with its sketch; it chose the class and is no measure of this line.
        final = RoutedRun(
            routed_as=run.routed_as,
            label=classify(steep300=m.steep300, rules=ctx.rules),
            xy=m.xy,
            m=m,
            deviation=run.deviation,
        )
        return _gated(ok=gate_run(ctx=ctx, run=final, entry_head=entry_head), run=(lonlat, final))
    else:
        assert_never(m)


def _job(*, ctx: Ctx, cells: NDArray[np.intp], run_class: RunClass) -> RouteJob | None:
    """The route job of a slopeline, or None when it is settled already.

    A slopeline of one cell settles as None, and so does one whose ends no gliding run joins (`_sketch_job`).

    Args:
        ctx: The extension state.
        cells: The slopeline's plan cells.
        run_class: The class it is routed as.
    """
    key = (run_class, cells.tobytes())
    if key in ctx.routed:
        return None
    elif key not in ctx.routed:
        xy = ctx.pg.xy(cells=cells)
        long = len(xy) >= _MIN_SKETCH_CELLS
        if not long:
            ctx.routed[key] = None
            return None
        elif long:
            return _sketch_job(ctx=ctx, key=key, sketch=(xy, ctx.pg.z(cells=cells[[0, -1]])), run_class=run_class)
        else:
            assert_never(long)
    else:
        msg = "unreachable: the job is routed or not"
        raise ValueError(msg)


def _sketch_job(
    *, ctx: Ctx, key: tuple[RunClass, bytes], sketch: tuple[F64, F64], run_class: RunClass
) -> RouteJob | None:
    """The route job of a sketch not settled yet, or None when no gliding run joins its ends, which settles it.

    The energy bound of the glide rule: friction alone takes more head over their straight distance than they drop.
    """
    xy, z = sketch
    chord = np.hypot(*(xy[-1, :] - xy[0, :]))
    glides = bool(can_glide(drop=z[:1] - z[1:], horizontal=np.asarray([chord]), rules=ctx.rules).item(0))
    if not glides:
        ctx.routed[key] = None
        return None
    elif glides:
        return RouteJob(key=key, sketch_xy=resample_n(xy=xy, n=RESAMPLE_SKETCH_POINTS), run_class=run_class)
    else:
        assert_never(glides)


def crossing(*, ctx: Ctx, state: "Merging", ends: tuple[F64, F64], run_class: RunClass) -> F64 | None:
    """The line of a crossing between two points of the frame, from the upper to the lower, if it is routed yet.

    Ends closer than one routing step cross straight; one not routed yet is noted in the missing jobs and is None for
    now, and the caller routes the missing jobs and examines the runs again.

    Args:
        ctx: The extension state.
        state: The merging; collects the crossings not routed yet.
        ends: The crossing's upper and lower point.
        run_class: The class it is routed as, its run's.

    Returns:
        The crossing's line, (n, 2) in the frame, or None where it has no route or is not routed yet.
    """
    xy: F64 = np.vstack(ends)
    short = float(np.hypot(*(xy[1, :] - xy[0, :]))) < ctx.rules.calibration.grid_route_m
    if short:
        return xy
    elif not short:
        routed = _routed_crossing(ctx=ctx, state=state, xy=xy, run_class=run_class)
        if routed is None:
            return None
        elif isinstance(routed, RoutedRun):
            return routed.xy
        else:
            assert_never(routed)
    else:
        assert_never(short)


def _routed_crossing(*, ctx: Ctx, state: "Merging", xy: F64, run_class: RunClass) -> RoutedRun | None:
    """The routed run of a crossing's straight sketch, or None where it has none or is not routed yet (then noted).

    A skier enters a crossing moving, off a run, so no energy bound from rest settles it before it is routed: the
    router holds it to the cruising head, and the piece it joins is gated on its own entry head.
    """
    key = (run_class, _CROSSING + xy.tobytes())
    if key in ctx.routed:
        return ctx.routed[key]
    elif key not in ctx.routed:
        state.missing.append(
            RouteJob(key=key, sketch_xy=resample_n(xy=xy, n=RESAMPLE_SKETCH_POINTS), run_class=run_class)
        )
        return None
    else:
        msg = "unreachable: the crossing is routed or not"
        raise ValueError(msg)


def _settle(*, ctx: Ctx, job: RouteJob, path: F64 | None) -> None:
    """The routed run of a job's path, kept when it passes the run gates.

    Args:
        ctx: The extension state.
        job: The route job.
        path: The router's path, or None when the router found none.
    """
    ctx.routed[job.key] = _settled_run(ctx=ctx, job=job, path=path)


def _settled_run(*, ctx: Ctx, job: RouteJob, path: F64 | None) -> RoutedRun | None:
    """The routed run of a job's path when it passes the run gates.

    Raises:
        ContractError: The path no longer finishes on the terrain it was routed on.
    """
    if path is None:
        return None
    elif isinstance(path, np.ndarray):
        m = finish_line(window=ctx.window, frame=ctx.frame, path_xy=path, rules=ctx.rules)
        if m is None:
            msg = "a routed path no longer finishes on the same terrain"
            raise ContractError(msg)
        elif isinstance(m, LineMeasure):
            run = routed_run(m=m, run_class=job.run_class, sketch_xy=job.sketch_xy, rules=ctx.rules)
            return _gated(ok=gate_run(ctx=ctx, run=run, entry_head=CRUISE_HEAD_M), run=run)
        else:
            assert_never(m)
    else:
        assert_never(path)


def route_trace(*, ctx: Ctx, cells: NDArray[np.intp], run_class: RunClass) -> RoutedRun | None:
    """The slopeline re-routed with the router on the routing grid (memoised).

    Args:
        ctx: The extension state.
        cells: The slopeline's plan cells.
        run_class: The class it is routed as.

    Returns:
        The routed run, or None if a gate fails.
    """
    job = _job(ctx=ctx, cells=cells, run_class=run_class)
    if job is not None:
        path = class_path(
            window=ctx.window, frame=ctx.frame, sketch_xy=job.sketch_xy, run_class=run_class, rules=ctx.rules
        )
        _settle(ctx=ctx, job=job, path=path)
    elif job is None:
        pass  # the other case leaves everything as it is
    else:
        assert_never(job)
    return ctx.routed[run_class, cells.tobytes()]


def route_all(*, ctx: Ctx, traces: list[Trace], report: Report) -> Settling:
    """Settle every slopeline in one batch of distinct jobs, so they can be routed in parallel.

    Args:
        ctx: The extension state.
        traces: The slopelines with the class each is routed as.
        report: The progress callback.

    Returns:
        The route batches handed out: 1, or 0 when every slopeline was settled already.

    Yields:
        The one batch of route jobs, answered with their paths in job order.
    """
    found = (_job(ctx=ctx, cells=cells, run_class=cls) for cells, cls in traces)
    return (yield from route_jobs(ctx=ctx, jobs=[job for job in found if job is not None], report=report))


def route_jobs(*, ctx: Ctx, jobs: list[RouteJob], report: Report) -> Settling:
    """Settle route jobs in one batch of the distinct ones; `report(done, total)` follows the completed jobs.

    A batch with nothing to route is complete at once.

    Args:
        ctx: The extension state.
        jobs: The jobs, not settled yet.
        report: The progress callback.

    Returns:
        The route batches handed out: 1, or 0 when there was no job.

    Yields:
        The one batch of route jobs, answered with their paths in job order.

    Raises:
        ContractError: The answer does not hold one path per job.
    """
    # A job found twice is the same job: its key fixes its sketch and class.
    distinct = list({job.key: job for job in jobs}.values())
    if not distinct:
        report(done=1, total=1)
        return 0
    elif distinct:

        def tick(done: int) -> None:
            report(done=done, total=len(distinct))

        paths = yield RouteBatch(frame=ctx.frame, jobs=tuple(distinct), tick=tick)
        if len(paths) != len(distinct):
            msg = f"{len(paths)} paths answer {len(distinct)} route jobs"
            raise ContractError(msg)
        elif len(paths) == len(distinct):
            for job, path in zip(distinct, paths, strict=True):
                _settle(ctx=ctx, job=job, path=path)
            return 1
        else:
            msg = "unreachable: every job has a path or not"
            raise ValueError(msg)
    else:
        msg = "unreachable: there are route jobs or not"
        raise ValueError(msg)


def with_crossings(
    *, ctx: Ctx, make: "Callable[[list[RouteJob]], T]", report: Report
) -> "Generator[RouteBatch, list[F64 | None], tuple[T, int]]":
    """What `make` gives once every crossing its runs need is routed: it runs again after each batch of missing ones.

    `make` notes the crossings not routed yet in the list it is given; each batch settles them, so the loop ends.

    Args:
        ctx: The extension state.
        make: The step that merges runs into one piste per run, given the list of missing crossings to fill.
        report: The progress callback.

    Returns:
        What `make` gives with every crossing routed, and the route batches handed out.
    """
    batches = 0
    while True:
        missing: list[RouteJob] = []
        out = make(missing)
        if not missing:
            return out, batches
        elif missing:
            batches += yield from route_jobs(ctx=ctx, jobs=missing, report=_batch_share(report=report, k=batches))
        else:
            msg = "unreachable: crossings are missing or not"
            raise ValueError(msg)


def _batch_share(*, report: Report, k: int) -> Report:
    """A report over batch k of a run of batches of unknown length: each fills half of what remains of the bar."""

    def out(*, done: int, total: int) -> None:
        report(done=round_tick(k=k, done=done, total=total), total=ROUND_TICKS)

    return out


def _min_distance(*, points_xy: F64, xy: F64) -> float:
    """The distance from a point to the nearest of many points.

    Args:
        points_xy: The points, (n, 2), n > 0.
        xy: The point (x, y).
    """
    diff = points_xy - xy
    return float(np.min(np.hypot(diff[:, 0], diff[:, 1])))


def horizon(*, rules: Rules) -> float:
    """The longest line a generated lift may take.

    Beyond the largest p1-p99 length of the generatable types every type would carry a p99 warning, so none serves it.

    Args:
        rules: The planner parameters.

    Returns:
        The length, m.
    """
    return max(rules.lifts[t].extreme.length[1] for t in GENERATABLE)


def held_masks(*, lines: Lines, rules: Rules) -> dict[LiftType, NDArray[np.bool_]]:
    """Per generatable type, the lines inside its own p1-p99 length, inclination and vertical, none preferred.

    Args:
        lines: The measured lines.
        rules: The planner parameters.
    """
    return {t: extreme_mask(lines=lines, lift_type=t, rules=rules) for t in GENERATABLE}


def preferred_masks(*, lines: Lines, rules: Rules) -> dict[LiftType, NDArray[np.bool_]]:
    """Per generatable type, the lines whose one type it is: the owner's type rule only.

    Of the types whose own extreme range holds a line, the one of highest posterior is the line's one type, of equal
    ones the earlier generatable type; every other learned measure only ranks.

    Args:
        lines: The measured lines.
        rules: The planner parameters.
    """
    held = held_masks(lines=lines, rules=rules)
    contested = np.sum([held[t] for t in GENERATABLE], axis=0) > 1
    post = np.full((len(GENERATABLE), lines.length.size), -np.inf)
    for k, t in enumerate(GENERATABLE):
        post[k, held[t]] = 0.0
        ask = held[t] & contested
        post[k, ask] = log_type_posterior(lift_type=t, length=lines.length[ask], vertical=lines.rise[ask], rules=rules)
    best = np.where(np.isfinite(np.max(post, axis=0, initial=-np.inf)), np.argmax(post, axis=0), -1)
    return {t: np.asarray(best == k, dtype=np.bool_) for k, t in enumerate(GENERATABLE)}


def _pair_key(*, bottom_ll: F64, top_ll: F64) -> bytes:
    """The exact key of a station pair: both positions' bytes, so only the very same pair shares a memo entry."""
    return np.concatenate((bottom_ll[:2], top_ll[:2])).astype(np.float64).tobytes()


def preferred_types(*, ctx: Ctx, bottom_ll: F64, top_ll: F64) -> tuple[LiftType, ...]:
    """The one type a generated lift on one line is, none where no type holds it: a check before its line is built.

    Of the types whose extreme range holds the line, the one of highest posterior (learned share times the joint density
    of length and vertical among real lifts of the type), as `preferred_masks` decides it; memoised per station pair.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
    """
    return tuple(_type_posteriors(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll))[:1]


def held_types(*, ctx: Ctx, bottom_ll: F64, top_ll: F64) -> tuple[LiftType, ...]:
    """Every type whose extreme range holds a line, best first by posterior: the first is the line's one type.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
    """
    return tuple(_type_posteriors(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll))


def _type_posteriors(*, ctx: Ctx, bottom_ll: F64, top_ll: F64) -> dict[LiftType, float]:
    """The types whose extreme range holds a line, best first, with their log posteriors, memoised per station pair."""
    return memoized(
        table=ctx.types,
        key=_pair_key(bottom_ll=bottom_ll, top_ll=top_ll),
        make=lambda: _posteriors_of(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll),
    )


def _posteriors_of(*, ctx: Ctx, bottom_ll: F64, top_ll: F64) -> dict[LiftType, float]:
    """The types whose extreme range holds a line, best first, with their log posteriors."""
    lines = measure_lines(
        window=ctx.window, frame=ctx.frame, bottom_ll=bottom_ll[None, :], top_ll=top_ll[None, :], rules=ctx.rules
    )
    masks = held_masks(lines=lines, rules=ctx.rules)
    ok = [t for t in GENERATABLE if bool(masks[t].item(0))]
    return types_by_posterior(types=ok, length=lines.length, vertical=lines.rise, rules=ctx.rules)


def log_mix(*, rules: Rules, lift_type: LiftType, counts: dict[LiftType, int]) -> float:
    """Ln of how common the generated type mix is with one more lift of a type: a rank, never a cap.

    The type's count X among n lifts is binomial in its learned share; the mix ranks min(1, 2 P(X >= c + 1)), rare only
    where large, so a type at most at its share ranks 1 and one further above it ever lower.

    Args:
        rules: The planner parameters.
        lift_type: A generatable type.
        counts: The generated lifts so far, per type.

    Returns:
        The log commonness, at most 0.
    """
    n = sum(counts.values()) + 1
    tail = float(binom.logsf(counts[lift_type], n, generated_share(rules=rules, lift_type=lift_type)))
    return min(0.0, math.log(2.0) + tail)


def ranked_types(
    *, ctx: Ctx, ends: tuple[F64, F64], types: list[LiftType], extra: dict[LiftType, int]
) -> list[LiftType]:
    """Types of a line best first: by the type posterior of the line times the commonness of the mix with it.

    Args:
        ctx: The extension state.
        ends: The bottom and top station (lon, lat).
        types: Preferred types of the line, in their order.
        extra: The lifts already chosen in the same step, per type, counted in the mix with the generated ones.

    Returns:
        The types, best first; of equal ranks the earlier of `types` first.
    """
    post = _type_posteriors(ctx=ctx, bottom_ll=ends[0], top_ll=ends[1])
    counts = {t: ctx.n_generated[t] + extra[t] for t in GENERATABLE}
    return sorted(types, key=lambda t: -(post[t] + log_mix(rules=ctx.rules, lift_type=t, counts=counts)))


def generated_lift(*, ctx: Ctx, bottom_ll: F64, top_ll: F64, lift_type: LiftType) -> LiftGeometry | None:
    """One generated lift of a type, a straight cable between its stations.

    Owner rule: a proposal computes no pylons; they are laid out once it is accepted, as for a lift the user places.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
        lift_type: The lift type.

    Returns:
        The lift, or None when the type's line checks refuse the line.
    """
    return memoized(
        table=ctx.lifts,
        key=(_pair_key(bottom_ll=bottom_ll, top_ll=top_ll), lift_type),
        make=lambda: straight_lift(
            ctx=ctx, line=LiftLine(a=bottom_ll, b=top_ll, lift_type=lift_type, origin=LiftOrigin.GENERATED)
        ),
    )


def straight_lift(*, ctx: Ctx, line: LiftLine) -> LiftGeometry | None:
    """The straight lift on a line, or None when the line is refused: off the terrain, too short or not climbing."""
    geo = straight(line=line, window=ctx.window, rules=ctx.rules)
    if geo.kind == Outcome.REFUSED:
        return None
    elif geo.kind == Outcome.DONE:
        return geo.value
    else:
        assert_never(geo)


def first_admitted(*, ctx: Ctx, bottom_ll: F64, top_ll: F64, types: list[LiftType]) -> LiftGeometry | None:
    """The generated lift of the first of the types, in order, whose line checks admit the line.

    The checks are the type's own (its learned climb and its shortest line), so a later type may hold a line the first
    refuses.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
        types: The types to try, best first.

    Returns:
        The lift, or None when every one of them refuses the line.
    """
    lifts = (generated_lift(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll, lift_type=t) for t in types)
    return next((geo for geo in lifts if geo is not None), None)


def ranked_lift(*, ctx: Ctx, bottom_ll: F64, top_ll: F64, extra: dict[LiftType, int]) -> LiftGeometry | None:
    """A generated lift: of the preferred types of its line, the best ranked whose line checks admit it.

    The types rank by the line's type posterior times the commonness of the mix with them; `extra` counts the lifts
    already chosen in the same step, so the hops of one chain count each other in the mix.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
        extra: The lifts already chosen in the same step, per type.

    Returns:
        The lift, or None when every preferred type refuses the line.
    """
    fit = list(preferred_types(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll))
    order = ranked_types(ctx=ctx, ends=(bottom_ll, top_ll), types=fit, extra=extra)
    return first_admitted(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll, types=order)


def lift_conflicts(*, ctx: Ctx, bottom: F64, top: F64, segs: tuple[F64, F64]) -> bool:
    """A new lift line crosses one of the lifts, or runs beside one closer than real lifts do.

    Beside means a common stretch: the part of each line whose perpendicular foot falls inside the other. The mean
    separation over it is held to the learned gap of the direction the other lift runs in; no angle enters.

    Args:
        ctx: The extension state.
        bottom: The new line's bottom (x, y).
        top: The new line's top (x, y).
        segs: The existing lifts as (bottoms, tops).
    """
    if not len(segs[0]):
        return False
    elif crossed := bool(segments_cross_many(a0=bottom[None, :], a1=top[None, :], b0=segs[0], b1=segs[1]).any()):
        return True
    elif not crossed:
        cal = ctx.rules.calibration
        sep, same = common_stretch_separation(a0=bottom, a1=top, b0=segs[0], b1=segs[1])
        gap = np.where(same, cal.ext_parallel_gap_m, cal.ext_opposite_gap_m)
        return bool((sep < gap).any())
    else:
        assert_never(crossed)


@dataclass(frozen=True, eq=False)
class System:
    """A lift with the generated runs it serves, scored, before admission."""

    nodes: dict[str, Node]
    runs: tuple[GenRun, ...]
    own: int  # its leading runs that are its lift's own way down: the own run's pieces and the runs they ride
    lift: GenLift
    score: float
    weight: float  # the learned weight of its purposes
    fitting: tuple[LiftType, ...]  # every lift type that fits this line, best first, for the type mix
    opens: int  # skiable planning cells it newly serves
    near: NDArray[np.bool_]  # per active cell: whether its runs serve the cell


def node_of(*, nodes: dict[str, Node], model: Model, ref: str) -> Node:
    """A node of a system or proposal itself, else of the model it builds on.

    Args:
        nodes: The system's or proposal's own nodes.
        model: The model it builds on.
        ref: The node id.
    """
    own = ref in nodes
    if own:
        return nodes[ref]
    elif not own:
        return model.nodes[ref]
    else:
        assert_never(own)


def _node(*, nodes: dict[str, Node], model: Model, ctx: Ctx, xy: F64, z: float) -> str:
    """The node a station snaps onto within the merge distance, or a new system-local node where accept lands it.

    Args:
        nodes: The system's own nodes, extended in place.
        model: The grown model.
        ctx: The extension state: its local frame and the learned merge distance.
        xy: The station (x, y).
        z: The station's terrain height.
    """
    ll = ctx.frame.lonlat_of(xy=xy[None, :])[0, :]
    # The system's own nodes are nodes too: two places within the merge distance are one node, so one slope ends there.
    known = replace(model, nodes={**model.nodes, **nodes})
    ref = nearest_node(model=known, lonlat=ll, within=ctx.rules.hubs.merge_m, besides=frozenset())
    if ref is not None:
        return ref
    elif ref is None:
        # A station that landed on a node of the design is no node of the system, so the count alone may name one twice.
        nid = next(n for n in (f"{_NEW_PREFIX}:n{k}" for k in itertools.count(len(nodes))) if n not in nodes)
        fresh = Node(id=nid, lon=ll.item(0), lat=ll.item(1), z=z)
        landed = landing_place(ctx=ctx, model=model, at=fresh, own=nodes)
        held = landed.id in model.nodes
        if held:
            return landed.id
        elif not held:
            nodes[landed.id] = landed
            return landed.id
        else:
            assert_never(held)
    else:
        assert_never(ref)


def landing_place(*, ctx: Ctx, model: Model, at: Node, own: Mapping[str, Node]) -> Node:
    """A new node where accept lands it (*Graph edits*), so accepting a proposal moves none of its nodes.

    Within the merge distance of a slope line it lands as landing does: on the line's chain node within the merge
    distance along it, which it then is, else at its foot on the terrain; elsewhere it stays where it was placed. The
    system's own nodes on that line land before it, as accept lands them, so they are chain nodes of the line too.

    Args:
        ctx: The extension state: the terrain and the learned merge distance.
        model: The grown model.
        at: The new node where it was placed.
        own: The system's own nodes placed before it.
    """
    merge = ctx.rules.hubs.merge_m
    on = nearest_slope(model=model, lonlat=at.lonlat, within=merge, besides=frozenset())
    if on is None:
        return at
    elif isinstance(on, str):
        held = _own_on_line(ctx=ctx, model=model, slope_id=on, nodes=own)
        # Where accept would split the line: only the place matters here, so no design is built around it.
        landed = landing_vertex(model=held, slope_id=on, at=at.lonlat, merge_m=merge, window=ctx.window)
        if isinstance(landed, str):
            return held.nodes[landed]
        elif isinstance(landed, tuple):
            line, k = landed
            return Node(
                id=at.id, lon=float(line.coords[k, 0]), lat=float(line.coords[k, 1]), z=float(line.coords[k, 2])
            )
        else:
            assert_never(landed)
    else:
        assert_never(on)


def _own_on_line(*, ctx: Ctx, model: Model, slope_id: str, nodes: Mapping[str, Node]) -> Model:
    """The model with every one of the system's own nodes that stands on a slope's line made a chain node of it."""
    line = model.slopes[slope_id].coords[:, :2]
    on = [n for n in nodes.values() if n.id not in model.nodes]
    xy = ctx.frame.xy_of(lonlat=np.asarray([n.lonlat for n in on], dtype=np.float64).reshape(-1, 2))
    d, _ = points_to_polyline(points_xy=xy, line_xy=ctx.frame.xy_of(lonlat=line))
    out = model
    for n in (n for n, gap in zip(on, d.tolist(), strict=True) if gap <= COORD_STEP_M):
        out = line_through(
            model=replace(out, nodes={**out.nodes, n.id: n}), slope_id=slope_id, node_id=n.id, window=ctx.window
        )
    return out


def _facing(*, fall_bearing: F64) -> float:
    """The circular mean of a run's fall-line bearings: bearings of 350 and 10 degrees face north.

    Args:
        fall_bearing: The fall-line bearing of each vertex in degrees.

    Returns:
        The bearing the run faces, in [0, 360).
    """
    rad = np.radians(fall_bearing)
    mean_sin = np.mean(np.sin(rad), dtype=np.float64)
    mean_cos = np.mean(np.cos(rad), dtype=np.float64)
    return float(np.degrees(np.arctan2(mean_sin, mean_cos)) % 360.0)


def score(*, ctx: Ctx, runs: list[GenRun], geo: LiftGeometry, opens: int, weight: float) -> float:
    """What the system opens per metre of the room it uses: the new terrain it serves per metre of lift, times rise.

    Weighted by the commonness of its main run's aspect and purposes, by glide exp(-push / noise) (*Glide rule*) and by
    its normal-grading share L / (L + L_e) (*Earthwork*); tail probabilities rank elsewhere.

    Args:
        ctx: The extension state.
        runs: The system's runs, the main run first.
        geo: The system's lift.
        opens: The skiable cells its runs newly serve.
        weight: The learned weight of the system's purposes.
    """
    facing: list[float] = [_facing(fall_bearing=runs[0].run.m.fall_bearing)]
    alpha = aspect_weight(bearing=np.asarray(facing, dtype=np.float64), rules=ctx.rules).item(0)
    push = float(np.mean([push_head(m=r.run.m, entry_head=AT_REST) for r in runs]))
    glide = math.exp(-push / ctx.rules.hubs.level_eps_m)
    graded = graded_share(runs=[(r.run.m, r.run.routed_as) for r in runs], rules=ctx.rules)
    return float(opens * cell_km2(pg=ctx.pg) * M2_PER_KM2 * _per_lift(geo=geo) * alpha * weight * glide * graded)


def _per_lift(*, geo: LiftGeometry) -> float:
    """The lift's share of a system's score: its rise per metre of its length, the factor a retyped lift changes."""
    return geo.rise / geo.length


def served_by(*, ctx: Ctx, net: Network, runs: list[GenRun]) -> NDArray[np.bool_]:
    """The skiable planning cells beside a system's runs, within the serving radius, not beyond their ends, as real.

    Args:
        ctx: The extension state.
        net: The grown networks.
        runs: The system's runs.
    """
    runs_xy = [ctx.frame.xy_of(lonlat=r.lonlat[:, :2]) for r in runs]
    radius = ctx.rules.commonness.serve_radius_m
    cells = np.flatnonzero(cells_near(pg=ctx.pg, xy=np.vstack(runs_xy), radius=radius) & net.skiable)
    out = np.zeros(ctx.pg.n, dtype=np.bool_)
    out[cells[in_strip(cells_xy=ctx.pg.xy(cells=cells), runs_xy=runs_xy, radius=radius)]] = True
    return out


def _ends(*, run: RoutedRun, pattern: Pattern) -> tuple[tuple[F64, float], tuple[F64, float]]:
    """The run's fresh and network ends: a new top starts the run, a new valley station ends it.

    Args:
        run: The routed run.
        pattern: Whether the fresh station is a new top or a new valley station.

    Returns:
        ((fresh xy, fresh z), (network xy, network z)).
    """
    first, last = (run.xy[0, :], run.m.z.item(0)), (run.xy[-1, :], run.m.z.item(-1))
    if pattern == Pattern.NEW_TOP:
        return first, last
    elif pattern == Pattern.NEW_VALLEY:
        return last, first
    else:
        assert_never(pattern)


def bottom_top(*, pattern: Pattern, fresh: T, near: T) -> tuple[T, T]:
    """The (bottom, top) of a lift from its fresh and network stations: a new top is the top, a new valley the bottom.

    Args:
        pattern: Whether the fresh station is a new top or a new valley station.
        fresh: The fresh station.
        near: The station at the network.
    """
    if pattern == Pattern.NEW_TOP:
        return near, fresh
    elif pattern == Pattern.NEW_VALLEY:
        return fresh, near
    else:
        assert_never(pattern)


def _line_ok(*, ctx: Ctx, net: Network, ends: tuple[F64, F64], new: tuple[bool, bool], pattern: Pattern) -> bool:
    """Inside the lasso, crossing no lift, and every new station a place of its own.

    Within the merge distance two stations are one node, so a new one lies farther from all; an end snapped onto a node
    is not new, and the network end is new where it splits a run. Real station spacing ranks, never gates.

    Args:
        ctx: The extension state.
        net: The grown networks.
        ends: The (fresh, network) stations (x, y).
        new: Whether the fresh and the network station are new nodes.
        pattern: Whether the fresh station is a new top or a new valley station.
    """
    fresh_xy, net_xy = ends
    merge = ctx.rules.hubs.merge_m
    bottom, top = bottom_top(pattern=pattern, fresh=fresh_xy, near=net_xy)
    crowded = any(
        is_new and len(net.stations_xy) > 0 and _min_distance(points_xy=net.stations_xy, xy=xy) <= merge
        for xy, is_new in zip(ends, new, strict=True)
    )
    return (
        segment_inside_polygon(a=fresh_xy, b=net_xy, polygon_xy=ctx.lasso_xy)
        and not lift_conflicts(ctx=ctx, bottom=bottom, top=top, segs=net.lift_segments)
        and not crowded
    )


@dataclass(frozen=True, eq=False)
class SystemStations:
    """The two stations of a system's lift: the fresh one and the one at the network."""

    pattern: Pattern
    fresh: str
    near: str


def further_runs(
    *, ctx: Ctx, model: Model, nodes: dict[str, Node], runs_in: list[RoutedRun], stations: SystemStations
) -> list[GenRun]:
    """The further runs on their final lines: each shares the fresh station and ends where it meets a node.

    Args:
        ctx: The extension state.
        model: The grown model.
        nodes: The system's own nodes, extended in place.
        runs_in: The further routed runs.
        stations: The lift's stations.

    Returns:
        The runs that hold on their final lines, skipping those that start and end at one node and those shorter than
        the short window, which are no piste of their own.
    """
    made: list[GenRun | None] = []
    _, lift_top = bottom_top(pattern=stations.pattern, fresh=stations.fresh, near=stations.near)
    for r in runs_in:
        _, (far_xy, far_z) = _ends(run=r, pattern=stations.pattern)
        placed = dict(nodes)
        far = _node(nodes=placed, model=model, ctx=ctx, xy=far_xy, z=far_z)
        bottom, top = bottom_top(pattern=stations.pattern, fresh=stations.fresh, near=far)
        # Owner rule: a run ends on a node it shares, so one whose far end would stand alone is never made.
        loose = not shared_node(ctx=ctx, model=model, nodes=(nodes, placed), ref=far)
        if top == bottom or loose:
            continue
        elif top != bottom and not loose:
            nodes.update(placed)
            made.append(
                snapped_run(
                    ctx=ctx,
                    run=r,
                    start=node_of(nodes=nodes, model=model, ref=top),
                    end=node_of(nodes=nodes, model=model, ref=bottom),
                    entry_head=start_head(ctx=ctx, start=top, lift_top=lift_top),
                )
            )
        else:
            msg = "unreachable: a run joins two stations or one"
            raise ValueError(msg)
    return [g for g in made if isinstance(g, GenRun) and g.run.m.length >= STEEP_SHORT_M]


def shared_node(*, ctx: Ctx, model: Model, nodes: tuple[Mapping[str, Node], Mapping[str, Node]], ref: str) -> bool:
    """Whether a run's end is a node it shares: of the design, of its system already, or one splitting a slope's line.

    A new node splits a line where it lands on it (`landing_place`), by the very test landing decides that with; one
    that lands on none stands alone, and a run ending there ends on nothing.

    Args:
        ctx: The extension state: the learned merge distance.
        model: The grown model.
        nodes: The system's own nodes before the end was placed, and with it.
        ref: The end's node id.
    """
    before, placed = nodes
    known = ref in model.nodes or ref in before
    if known:
        return True
    elif not known:
        at = placed[ref].lonlat
        return nearest_slope(model=model, lonlat=at, within=ctx.rules.hubs.merge_m, besides=frozenset()) is not None
    else:
        assert_never(known)


def _refused_types(*, ctx: Ctx, bottom_ll: F64, top_ll: F64) -> list[LiftType]:
    """The types the type rule admits on a line whose own build refuses it there.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
    """
    fit = preferred_types(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll)
    return [t for t in fit if generated_lift(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll, lift_type=t) is None]


def _stands_as(*, ctx: Ctx, bottom_ll: F64, top_ll: F64, lift_type: LiftType) -> bool:
    """Whether the type rule admits a type on the line and its build holds there.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
        lift_type: The type.
    """
    return lift_type in preferred_types(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll) and isinstance(
        generated_lift(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll, lift_type=lift_type), LiftGeometry
    )


def _on_crest(*, ctx: Ctx, model: Model, at: tuple[dict[str, Node], SystemStations]) -> Node | None:
    """A new top moved back along its line onto the line's highest ground, when only there a type it admits stands.

    Real tops are the highest ground of their line (each type's learned overshoot), so a top a step beyond a crest
    refuses a type that a top on the crest admits, whichever of the generatable types it is; the counter-descent stays
    a gate of the moved line's build.

    Args:
        ctx: The extension state.
        model: The grown model.
        at: The system's own nodes and its lift's stations.

    Returns:
        The top on the crest, or None when the fresh station is no new top, every type the line admits stands where
        it is, the top is the crest, or none of the types refused there stands on the moved line.
    """
    nodes, stations = at
    if stations.pattern != Pattern.NEW_TOP or stations.fresh not in nodes:
        return None
    elif stations.fresh in nodes:
        top, bottom_ll = nodes[stations.fresh], node_of(nodes=nodes, model=model, ref=stations.near).lonlat
        refused = _refused_types(ctx=ctx, bottom_ll=bottom_ll, top_ll=top.lonlat)
        if not refused:
            return None
        elif refused:
            ll = crest_top(window=ctx.window, bottom_ll=bottom_ll, top_ll=top.lonlat, rules=ctx.rules)
            stands = any(_stands_as(ctx=ctx, bottom_ll=bottom_ll, top_ll=ll, lift_type=x) for x in refused)
            stays = bool(np.array_equal(ll, top.lonlat) or not stands)
            if stays:
                return None
            elif not stays:
                z = _height(ctx=ctx, lonlat=ll)
                return Node(id=top.id, lon=ll.item(0), lat=ll.item(1), z=z)
            else:
                assert_never(stays)
        else:
            msg = "unreachable: some admitted type is refused there or none"
            raise ValueError(msg)
    else:
        msg = "unreachable: the fresh station is a new top or not"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class Placed:
    """A system's lift and own run on their final stations, before its further runs are attached."""

    nodes: dict[str, Node]  # the system's own nodes after its own run
    stations: SystemStations
    fitting: tuple[LiftType, ...]
    geo: LiftGeometry
    own: GenRun
    joins: tuple[GenRun, ...]  # the connecting slopes its stations and own run need to the runs and stations beside


def placed_system(*, ctx: Ctx, model: Model, net: Network, run: RoutedRun, pattern: Pattern) -> Placed | None:
    """The stations, lift and own run of the system a routed run gives; its further runs never change them.

    A new top whose line admits a chairlift only on the line's highest ground is placed there first, at its own place
    when the system fails there.

    Args:
        ctx: The extension state.
        model: The grown model.
        net: The grown networks.
        run: The system's own routed run.
        pattern: Whether the fresh station is a new top or a new valley station.

    Returns:
        The placed system, or None when its line, lift or own run fails.
    """
    nodes: dict[str, Node] = {}
    fresh, near = (_node(nodes=nodes, model=model, ctx=ctx, xy=xy, z=z) for xy, z in _ends(run=run, pattern=pattern))
    if fresh == near:
        return None
    elif fresh != near:
        stations = SystemStations(pattern=pattern, fresh=fresh, near=near)
        moved = _on_crest(ctx=ctx, model=model, at=(nodes, stations))
        tries = [nodes]
        if isinstance(moved, Node):
            tries.insert(0, dict(nodes) | {fresh: moved})
        elif not isinstance(moved, Node):
            pass  # the other case leaves everything as it is
        else:
            assert_never(moved)
        placings = (
            _placed_at(ctx=ctx, model=model, net=net, run=run, at=joined)
            for at in tries
            for joined in _joined(ctx=ctx, grown=(model, net), nodes=at, stations=stations)
        )
        return next((placed for placed in placings if isinstance(placed, Placed)), None)
    else:
        msg = "unreachable: the run ends at two stations or one"
        raise ValueError(msg)


def _joined(
    *, ctx: Ctx, grown: tuple[Model, Network], nodes: dict[str, Node], stations: SystemStations
) -> list[tuple[dict[str, Node], SystemStations]]:
    """The system's new stations moved onto the runs beside them that skiers cannot reach them from.

    Owner rule: a station near a slope snaps to it and is reachable there (onto_run); a station left beside a run no
    connecting slope joins breaks that rule, so it places no system. Each new station stands where accept lands it,
    a node of the grown design where it lands on one.

    Args:
        ctx: The extension state.
        grown: The grown model and its networks.
        nodes: The system's own nodes.
        stations: The lift's stations.

    Returns:
        The nodes with the stations placed and the stations they are, or none when a station stays beside a run it is
        not joined to or both stations land on one node.
    """
    model, net = grown
    bottom, top = bottom_top(pattern=stations.pattern, fresh=stations.fresh, near=stations.near)
    ends = [ref for ref in (bottom, top) if ref in nodes]
    moved = {ref: m for ref in ends if isinstance(m := onto_run(ctx=ctx, net=net, node=nodes[ref]), Node)}
    others = {k: v for k, v in nodes.items() if k not in ends}
    landed = {ref: landing_place(ctx=ctx, model=model, at=(nodes | moved)[ref], own=others) for ref in ends}
    rename = {ref: ref for ref in (stations.fresh, stations.near)} | {ref: n.id for ref, n in landed.items()}
    kept = {k: v for k, v in nodes.items() if k not in landed}
    placed = kept | {n.id: n for n in landed.values() if n.id not in model.nodes}
    at = replace(stations, fresh=rename[stations.fresh], near=rename[stations.near])
    linked = at.fresh == at.near or any(
        beside_runs(ctx=ctx, segs=net.segs, node=node_of(nodes=placed, model=model, ref=rename[ref])).linked
        for ref in ends
    )
    if linked:
        return []
    elif not linked:
        return [(placed, at)]
    else:
        assert_never(linked)


def onto_run(*, ctx: Ctx, net: Network, node: Node) -> Node | None:
    """The station on the nearest run it stands on, if any.

    Within the merge distance a station is a stop of the run; as no walk joins a station to a passing run, it stands on
    one within the link distance, or the longest walk where a connecting slope would be one piste with it.

    Args:
        ctx: The extension state.
        net: The grown networks: their runs and pistes.
        node: The station.

    Returns:
        The station moved onto that run, or None when it stands on none.
    """
    # A station is placed again for every system that holds it, each time beside the same runs.
    key = (node.id, node.lon, node.lat, node.z)
    return memoized(table=net.standing, key=key, make=lambda: _onto_run(ctx=ctx, net=net, node=node))


def _onto_run(*, ctx: Ctx, net: Network, node: Node) -> Node | None:
    """The station on the nearest run it stands on, if any, measured."""
    hubs = ctx.rules.hubs
    xy = ctx.frame.xy_of(lonlat=node.lonlat[None, :])[0, :]
    places = _places_beside(segs=net.segs, xy=xy, near=hubs.merge_m, far=hubs.walk_m)
    place_ll = ctx.frame.lonlat_of(xy=places)
    place_z = elevation(window=ctx.window, lon=place_ll[:, 0], lat=place_ll[:, 1])
    near = (np.hypot(places[:, 0] - xy[0], places[:, 1] - xy[1]) <= hubs.link_m).tolist()
    at = (
        Node(id=f"{node.id}:on", lon=float(ll[0]), lat=float(ll[1]), z=float(z))
        for ll, z in zip(place_ll, place_z, strict=True)
    )
    return next(
        (
            replace(p, id=node.id)
            for p, close in zip(at, near, strict=True)
            if close or _one_piste_join(ctx=ctx, net=net, station=node, place=p)
        ),
        None,
    )


def _one_piste_join(*, ctx: Ctx, net: Network, station: Node, place: Node) -> bool:
    """Whether the connecting slope between a station and a place on a run would be one piste with a run."""
    a, b = _downhill(upper=place, lower=station, flip=place.z < station.z)
    run = connector_run(ctx=ctx, start=a, end=b)
    if run is None:
        return False
    elif isinstance(run, GenRun):
        return shares_a_piste(ctx=ctx, run=run, others=net.pistes)
    else:
        assert_never(run)


@dataclass(frozen=True, eq=False)
class Beside:
    """The runs beside a station that no walk joins to it (the resort graph walks no station onto a run passing by).

    Within the link distance a run no connecting slope can join to the station; within the longest walk the places a
    skier skis down from to the station, or down to from it, without a cliff or a climb beyond the noise.
    """

    linked: bool
    down_from: F64  # (k, 2) lon/lat of places on runs above the station
    down_to: F64  # (k, 2) lon/lat of places on runs below it


def beside_runs(*, ctx: Ctx, segs: RunSegments, node: Node) -> Beside:
    """The runs beside a station that no walk joins to it (owner rule: a station near a slope is joined).

    Args:
        ctx: The extension state.
        segs: The runs.
        node: The station.

    Returns:
        The runs it is not joined to.
    """
    # A station is placed again for every system that holds it, each time beside the same runs.
    key = (node.lon, node.lat, node.z)
    return memoized(table=segs.beside, key=key, make=lambda: _beside_runs(ctx=ctx, segs=segs, node=node))


def _beside_runs(*, ctx: Ctx, segs: RunSegments, node: Node) -> Beside:
    """The runs beside a station that no walk joins to it, measured."""
    hubs = ctx.rules.hubs
    xy = ctx.frame.xy_of(lonlat=node.lonlat[None, :])[0, :]
    places = _places_beside(segs=segs, xy=xy, near=hubs.merge_m, far=hubs.walk_m)
    held = bool(places.size)
    if held:
        place_ll = ctx.frame.lonlat_of(xy=places)
        place_z = elevation(window=ctx.window, lon=place_ll[:, 0], lat=place_ll[:, 1])
        walks = _place_walks(ctx=ctx, node=node, places=(place_ll, place_z))
        linked = np.hypot(places[:, 0] - xy[0], places[:, 1] - xy[1]) <= hubs.link_m
        # The graph walks no lift station onto a run passing by, so a skier gets between it and a run beside it only
        # on a connecting slope.
        skied = walks.ski_ij | walks.ski_ji
        # Extend builds only inside the lasso, so a station or a run place beyond it asks no connecting slope.
        inside = points_in_polygon(points_xy=np.vstack((places, xy[None, :])), polygon_xy=ctx.lasso_xy)
        inside = inside[:-1] & inside[-1]
        return Beside(
            linked=bool(np.any(linked & ~skied)),
            down_from=place_ll[walks.ski_ij & inside],
            down_to=place_ll[walks.ski_ji & inside],
        )
    elif not held:
        return Beside(linked=False, down_from=np.zeros((0, 2)), down_to=np.zeros((0, 2)))
    else:
        assert_never(held)


def connector_run(*, ctx: Ctx, start: Node, end: Node) -> GenRun | None:
    """A short slope from a node down to another: the straight line, finished, measured and gated as a generated run.

    Args:
        ctx: The extension state.
        start: The upper node.
        end: The lower node.

    Returns:
        The run at the class its grade gives, or None when its line meets unknown terrain or fails a run gate.
    """
    # The same station joins the same run place for every system that holds it: the slope is built once per entry.
    entry = node_entry(ctx=ctx, node_id=start.id)
    key = (start.id, start.lon, start.lat, end.id, end.lon, end.lat, entry)
    run = memoized(
        table=ctx.connectors, key=key, make=lambda: _connector(ctx=ctx, start=start, end=end, entry_head=entry)
    )
    if run is None:
        return None
    elif isinstance(run, GenRun):
        return replace(run, lonlat=run.lonlat.copy())
    else:
        assert_never(run)


# A connecting slope's memo key: its start node id and (lon, lat), its end node id and (lon, lat), and the entry head.
_ConnectorKey = tuple[str, float, float, str, float, float, float]


def _connector(*, ctx: Ctx, start: Node, end: Node, entry_head: float) -> GenRun | None:
    """The connecting slope between two nodes, finished and gated at the head a skier enters it with."""
    frame = ctx.frame
    m = finish_line(
        window=ctx.window,
        frame=frame,
        path_xy=frame.xy_of(lonlat=np.vstack((start.lonlat, end.lonlat))),
        rules=ctx.rules,
    )
    if isinstance(m, LineMeasure):
        label = classify(steep300=m.steep300, rules=ctx.rules)
        run = RoutedRun(routed_as=label, label=label, xy=m.xy, m=m, deviation=0.0)
        ok = gate_run(ctx=ctx, run=run, entry_head=entry_head)
        return _gated(ok=ok, run=GenRun(start=start.id, end=end.id, lonlat=frame.lonlat_of(xy=m.xy), run=run))
    elif m is None:
        return None
    else:
        assert_never(m)


def _gated(*, ok: bool, run: T) -> T | None:
    """The run when it passed its gates."""
    if ok:
        return run
    elif not ok:
        return None
    else:
        assert_never(ok)


def joins_of(
    *, ctx: Ctx, grown: tuple[Model, Pistes], nodes: dict[str, Node], station: Node, near: Beside
) -> list[GenRun] | None:
    """The connecting slopes that join a station to the runs beside it (owner rule: no unjoined dead end beside it).

    Each place a skier skis down from gets a slope down to the station, each place below one from it, the place becoming
    a node of its run; a slope one piste with a run is none, as the station stands on that run.

    Args:
        ctx: The extension state.
        grown: The grown model and its pistes.
        nodes: The system's own nodes, extended in place.
        station: The station.
        near: The runs beside it it is not joined to.

    Returns:
        The slopes, or None when a run within the link distance stays unjoined or a slope fails.
    """
    model, pistes = grown
    # Runs that meet at a node have their nearest place there: the place is that one node, joined by one slope.
    ends: dict[tuple[str, str], tuple[Node, Node]] = {}
    for ll, from_run in [(p, True) for p in near.down_from] + [(p, False) for p in near.down_to]:
        xy = ctx.frame.xy_of(lonlat=ll[None, :])[0, :]
        place = node_of(
            nodes=nodes, model=model, ref=_node(nodes=nodes, model=model, ctx=ctx, xy=xy, z=_height(ctx=ctx, lonlat=ll))
        )
        a, b = _downhill(upper=place, lower=station, flip=not from_run)
        ends[a.id, b.id] = (a, b)
    runs = [connector_run(ctx=ctx, start=a, end=b) for a, b in ends.values()]
    whole = not near.linked and all(
        isinstance(r, GenRun) and not shares_a_piste(ctx=ctx, run=r, others=pistes) for r in runs
    )
    if whole:
        return [r for r in runs if isinstance(r, GenRun)]
    elif not whole:
        return None
    else:
        assert_never(whole)


def _height(*, ctx: Ctx, lonlat: F64) -> float:
    """The terrain height at a point, m."""
    return elevation(window=ctx.window, lon=lonlat[:1], lat=lonlat[1:]).item(0)


def _downhill(*, upper: Node, lower: Node, flip: bool) -> tuple[Node, Node]:
    """The (start, end) of a slope between two nodes: from the upper to the lower, or the other way when flipped."""
    if flip:
        return lower, upper
    elif not flip:
        return upper, lower
    else:
        assert_never(flip)


def run_joins(
    *, ctx: Ctx, grown: tuple[Model, Network], nodes: dict[str, Node], stations: list[Node], run: GenRun
) -> list[GenRun] | None:
    """The connecting slopes that join a new run to every station it passes unjoined: the owner rule seen from the run.

    Args:
        ctx: The extension state.
        grown: The grown model and its networks.
        nodes: The system's own nodes, extended in place.
        stations: The stations.
        run: The new run.

    Returns:
        The slopes, or None when a station beside the run stays unjoined.
    """
    line_xy = ctx.frame.xy_of(lonlat=run.lonlat)
    segs = segments_of(lines=[line_xy])
    model, net = grown
    passed = _passed(ctx=ctx, run=(run, line_xy), nodes=nodes, stations=stations, model=model)
    near = [node for node, ok in zip(stations, passed, strict=True) if ok]
    # The run it joins is a piste too: a connecting slope beside it would be one piste with it.
    pistes = [*net.pistes, *run_belts(runs=[run], rules=ctx.rules, frame=ctx.frame)]
    parts = [
        joins_of(
            ctx=ctx,
            grown=(model, pistes),
            nodes=nodes,
            station=node,
            near=beside_runs(ctx=ctx, segs=segs, node=node),
        )
        for node in near
    ]
    return _all_joined(parts=parts)


def _passed(
    *, ctx: Ctx, run: tuple[GenRun, F64], nodes: dict[str, Node], stations: list[Node], model: Model
) -> list[bool]:
    """Per station whether a new run passes it within the longest walk, away from the nodes that join it themselves.

    A station nearest the run at one of its ends lies beside that end's node, whose own joins hold it: the run passes
    it only where every other run of that node does, so its connecting slope is built once, by the node. A run's own
    new end that is no station has no joins of its own, and no walk leads from it into a station riders do not board
    (*Walks*), so the run passes such a station beside that end.

    Args:
        ctx: The extension state.
        run: The new run and its line in the frame.
        nodes: The system's own nodes.
        stations: The stations.
        model: The grown model, whose lifts tell where riders board.
    """
    gen, line_xy = run
    walk, merge, length = ctx.rules.hubs.walk_m, ctx.rules.hubs.merge_m, gen.run.m.length
    # Every station projected at once: one projection per station was the hot path of every system's admission.
    at = ctx.frame.xy_of(lonlat=np.asarray([(n.lon, n.lat) for n in stations], dtype=np.float64).reshape(-1, 2))
    boxed = np.all((line_xy.min(axis=0) - walk <= at) & (at <= line_xy.max(axis=0) + walk), axis=1)
    _, along = points_to_polyline(points_xy=at, line_xy=line_xy)
    ids = [n.id for n in stations]
    board = {x.bottom for x in model.lifts.values()} | {x.top for x in model.lifts.values() if x.rides_down}
    open_end = gen.end in nodes and gen.end not in ids and not gen.end.startswith(_MERGE_PREFIX)
    unboarded = np.asarray([open_end and n not in board for n in ids], dtype=np.bool_)
    other = np.asarray([n not in {gen.start, gen.end} for n in ids], dtype=np.bool_)
    passes: list[bool] = (boxed & other & (along > merge) & ((along < length - merge) | unboarded)).tolist()
    return passes


def _places_beside(*, segs: RunSegments, xy: F64, near: float, far: float) -> F64:
    """Each run's nearest place to a point whose distance lies in (near, far], nearest first.

    Args:
        segs: The runs.
        xy: The point in the frame.
        near: The distance a run's nearest place must exceed.
        far: The distance it may not exceed.

    Returns:
        The places, (k, 2) in the frame.
    """
    seg, d, share = _nearest_on_runs(segs=segs, xy=xy, radius=far)
    beside = np.flatnonzero(d > near)
    beside = beside[np.argsort(d[beside], kind="stable")]
    a, b = segs.a[seg[beside]], segs.b[seg[beside]]
    return np.asarray(a + share[beside, None] * (b - a), dtype=np.float64)


def _place_walks(*, ctx: Ctx, node: Node, places: tuple[F64, F64]) -> Walks:
    """The walks between places on runs and a station, each place i and the station j.

    Args:
        ctx: The extension state.
        node: The station.
        places: The places' (lon, lat) and heights.
    """
    place_ll, place_z = places
    _, _, walks = star_walks(
        station=(np.asarray([node.lon, node.lat, node.z], dtype=np.float64), PairEnd.SECOND),
        nodes=np.column_stack((place_ll, place_z)),
        transfer=np.zeros(len(place_z), dtype=np.bool_),
        radius=math.inf,  # the places are those beside the station already
        on=(ctx.window, ctx.rules),
    )
    return walks


def _placed_at(
    *, ctx: Ctx, model: Model, net: Network, run: RoutedRun, at: tuple[dict[str, Node], SystemStations]
) -> Placed | None:
    """The system of a run whose stations are placed: its line checked, its lift built and its own run attached.

    Its lift is built as the fitting type the posterior times the mix ranks first, the one score of a type that
    admission ranks by too, with the round's admissions counted in the mix.

    Args:
        ctx: The extension state.
        model: The grown model.
        net: The grown networks.
        run: The system's own routed run.
        at: The system's own nodes and its lift's stations.

    Returns:
        The placed system, or None when its line, lift or own run fails.
    """
    nodes, stations = dict(at[0]), at[1]
    pattern, fresh, near = stations.pattern, stations.fresh, stations.near

    def lonlat(*, ref: str) -> F64:
        return node_of(nodes=nodes, model=model, ref=ref).lonlat

    # The stations are the nodes the run ends snap onto: every later check reads their final place.
    fresh_xy, net_xy = (ctx.frame.xy_of(lonlat=lonlat(ref=ref)[None, :])[0, :] for ref in (fresh, near))
    bottom, top = bottom_top(pattern=pattern, fresh=fresh, near=near)
    line_ok = _line_ok(ctx=ctx, net=net, ends=(fresh_xy, net_xy), new=(fresh in nodes, near in nodes), pattern=pattern)
    # A station's purposes read the ground within one place of it, so its whole disk must be known terrain.
    ready = (
        line_ok
        and all(ground_known(window=ctx.window, lonlat=lonlat(ref=ref), radius=PLACE_M) for ref in (bottom, top))
        and sites_buildable(ctx=ctx, nodes=nodes, lift=(bottom, top))
    )
    if not ready:
        return None
    elif ready:
        fit = preferred_types(ctx=ctx, bottom_ll=lonlat(ref=bottom), top_ll=lonlat(ref=top))
        geo = ranked_lift(
            ctx=ctx, bottom_ll=lonlat(ref=bottom), top_ll=lonlat(ref=top), extra=dict.fromkeys(GENERATABLE, 0)
        )
        if geo is None:
            return None
        elif isinstance(geo, LiftGeometry):
            own = snapped_run(
                ctx=ctx,
                run=run,
                start=node_of(nodes=nodes, model=model, ref=top),
                end=node_of(nodes=nodes, model=model, ref=bottom),
                entry_head=AT_REST,  # its lift's top, where a skier leaves the lift at rest
            )
            if own is None:
                return None
            elif isinstance(own, GenRun):
                joins = _station_joins(ctx=ctx, grown=(model, net), nodes=nodes, lift=(bottom, top), own=own)
                if joins is None:
                    return None
                elif isinstance(joins, list):
                    return Placed(nodes=nodes, stations=stations, fitting=fit, geo=geo, own=own, joins=tuple(joins))
                else:
                    assert_never(joins)
            else:
                assert_never(own)
        else:
            assert_never(geo)
    else:
        assert_never(ready)


def _station_joins(
    *, ctx: Ctx, grown: tuple[Model, Network], nodes: dict[str, Node], lift: tuple[str, str], own: GenRun
) -> list[GenRun] | None:
    """The connecting slopes of a system's new stations to the runs beside them, and of its own run to the stations.

    Args:
        ctx: The extension state.
        grown: The grown model and its networks.
        nodes: The system's own nodes, extended in place.
        lift: Its lift's (bottom, top).
        own: Its own run.

    Returns:
        The slopes, or None when a station or the own run stays unjoined.
    """
    model, net = grown
    at_stations = [
        joins_of(
            ctx=ctx,
            grown=(model, net.pistes),
            nodes=nodes,
            station=nodes[ref],
            near=beside_runs(ctx=ctx, segs=net.segs, node=nodes[ref]),
        )
        for ref in lift
        if ref in nodes
    ]
    of_own = run_joins(
        ctx=ctx, grown=(model, net), nodes=nodes, stations=stations_beside(net=net, nodes=nodes, lift=lift), run=own
    )
    return _all_joined(parts=[*at_stations, of_own])


def _all_joined(*, parts: list[list[GenRun] | None]) -> list[GenRun] | None:
    """Every part's connecting slopes in order, or None when some part stays unjoined."""
    whole = all(isinstance(x, list) for x in parts)
    if whole:
        return [r for x in parts if isinstance(x, list) for r in x]
    elif not whole:
        return None
    else:
        assert_never(whole)


def sites_buildable(*, ctx: Ctx, nodes: dict[str, Node], lift: tuple[str, str]) -> bool:
    """Whether every new station of a lift stands on ground some real station of its role stands on (*Station sites*).

    A station already in the design keeps its place; a proposed one beyond the learned support, or on ground not
    loaded, is not buildable.

    Args:
        ctx: The extension state.
        nodes: The system's own nodes, its new stations among them.
        lift: The lift's (bottom, top).
    """
    return all(
        bool(_site_ok(ctx=ctx, lonlat=nodes[ref].lonlat[None, :], z=np.asarray([nodes[ref].z]), role=role).item(0))
        for ref, role in zip(lift, (StationRole.BOTTOM, StationRole.TOP), strict=True)
        if ref in nodes
    )


def sites_of(*, ctx: Ctx, lonlat: F64, z: F64) -> Sites:
    """The sites of stations on the extension's terrain, each within one place of its station as learned."""
    return site_measures(window=ctx.window, lonlat=lonlat, z=z, radius=PLACE_M, rock_grade=ctx.rules.sites.rock_grade)


def _site_ok(*, ctx: Ctx, lonlat: F64, z: F64, role: StationRole) -> NDArray[np.bool_]:
    """Per station whether its site lies within the learned support of its role."""
    return site_feasible(sites=sites_of(ctx=ctx, lonlat=lonlat, z=z), role=role, rules=ctx.rules)


def stations_beside(*, net: Network, nodes: dict[str, Node], lift: tuple[str, str]) -> list[Node]:
    """Every station a system's runs pass: the grown design's and the system's new ones.

    Args:
        net: The grown networks.
        nodes: The system's own nodes.
        lift: Its lift's (bottom, top).
    """
    return [*net.station_nodes, *(nodes[ref] for ref in lift if ref in nodes)]


def system_of(
    *, ctx: Ctx, model: Model, net: Network, placed: Placed, further: tuple[list[RoutedRun], list[RouteJob]]
) -> System | None:
    """The placed system with the further runs that hold on their final lines, one run per piste, scored.

    Args:
        ctx: The extension state.
        model: The grown model.
        net: The grown networks.
        placed: The system's lift and own run.
        further: The further routed runs at its fresh station, and the list that collects the crossings its runs need
            that are not routed yet.

    Returns:
        The system, or None when its own run is one piste with a line it cannot ride or rides the design wholly, or
        when accepting it would move one of its nodes.
    """
    nodes = dict(placed.nodes)
    stations = placed.stations
    bottom, top = bottom_top(pattern=stations.pattern, fresh=stations.fresh, near=stations.near)
    around = stations_beside(net=net, nodes=nodes, lift=(bottom, top))
    joined = [
        (r, run_joins(ctx=ctx, grown=(model, net), nodes=nodes, stations=around, run=r))
        for r in further_runs(ctx=ctx, model=model, nodes=nodes, runs_in=further[0], stations=stations)
    ]
    # A further run that leaves a station beside it unjoined is not proposed; the others bring their connecting slopes.
    runs = [placed.own, *placed.joins, *(x for r, j in joined if isinstance(j, list) for x in (r, *j))]
    merged = one_piste(ctx=ctx, model=model, net=net, nodes=nodes, runs=(runs, further[1]))
    if merged is None:
        return None
    elif isinstance(merged, OnePiste):
        drafted = System(
            nodes=merged.nodes,
            runs=(),
            own=len(merged.own),
            lift=GenLift(
                bottom=bottom,
                top=top,
                geo=placed.geo,
                rides_down=False,
            ),
            score=0.0,
            weight=0.0,
            fitting=placed.fitting,
            opens=0,
            near=np.zeros(ctx.pg.n, dtype=np.bool_),
        )
        sys = with_runs(ctx=ctx, net=net, sys=drafted, runs=(*merged.own, *merged.rest))
        held = lands_in_place(ctx=ctx, model=model, sys=sys)
        if held:
            return sys
        elif not held:
            return None
        else:
            assert_never(held)
    else:
        assert_never(merged)


def lands_in_place(*, ctx: Ctx, model: Model, sys: System) -> bool:
    """Whether accepting a system moves no node, judged by accept's own landing (*Graph edits*).

    The system's nodes with a slope line other than their own within the merge distance, and the earlier proposals'
    nodes within it of the system's runs, are landed, in the order accept lands them, on the grown model holding the
    system; a node that then stands elsewhere, or is merged into another, gives a topology the extension never
    judged, so the system is refused like any other.

    Args:
        ctx: The extension state.
        model: The grown model.
        sys: The system.
    """
    draft = Proposal(id=_NEW_PREFIX, depends_on=(), nodes=sys.nodes, runs=sys.runs, lifts=(sys.lift,), score=0.0)
    grown = working_model(base=model, proposals=[draft])
    merge = ctx.rules.hubs.merge_m
    beside = [
        n
        for n in sorted(sys.nodes)
        if nearest_slope(model=grown, lonlat=sys.nodes[n].lonlat, within=merge, besides=frozenset({n})) is not None
    ]
    moved = sorted({*beside, *_earlier_beside(ctx=ctx, model=model, sys=sys)})
    some = bool(moved)
    if not some:
        return True
    elif some:
        landed = landed_on_lines(model=grown, nodes=moved, window=ctx.window, rules=ctx.rules)
        at = grown.lonlats(ids=moved)
        frame = ctx.frame
        gap = cKDTree(frame.xy_of(lonlat=landed.lonlats(ids=sorted(landed.nodes)))).query(frame.xy_of(lonlat=at))[0]
        # A line led through a node beside it moves too: every slope landing changed must keep its line.
        changed = [k for k, x in landed.slopes.items() if k in grown.slopes and x is not grown.slopes[k]]
        kept = all(_keeps_line(ctx=ctx, now=landed.slopes[k].coords, was=grown.slopes[k].coords) for k in changed)
        return bool(np.all(np.asarray(gap, dtype=np.float64) <= COORD_STEP_M)) and kept
    else:
        assert_never(some)


def _keeps_line(*, ctx: Ctx, now: F64, was: F64) -> bool:
    """Whether a slope's line after landing still lies on its line before: split at feet, never led elsewhere."""
    d, _ = points_to_polyline(points_xy=ctx.frame.xy_of(lonlat=now[:, :2]), line_xy=ctx.frame.xy_of(lonlat=was[:, :2]))
    return bool(np.all(d <= COORD_STEP_M))


def _earlier_beside(*, ctx: Ctx, model: Model, sys: System) -> list[str]:
    """The earlier proposals' nodes accept may land together with a system's, which the system does not hold.

    Those within the merge distance of its runs land on them; those within twice of its nodes may merge with a node
    one of them becomes on a line, as a node within the merge distance along a line of a chain node is that node.
    """
    merge = ctx.rules.hubs.merge_m
    used = {n for r in sys.runs for n in (r.start, r.end)} | {sys.lift.bottom, sys.lift.top}
    earlier = [n for n in sorted(model.nodes) if n not in ctx.model.nodes and n not in used]
    xy = ctx.frame.xy_of(lonlat=model.lonlats(ids=earlier))
    own = ctx.frame.xy_of(lonlat=np.asarray([n.lonlat for n in sys.nodes.values()], dtype=np.float64).reshape(-1, 2))
    near = np.asarray(cKDTree(own).query(xy, distance_upper_bound=2.0 * merge)[0], dtype=np.float64) <= 2.0 * merge
    for r in sys.runs:
        d, _ = points_to_polyline(points_xy=xy, line_xy=ctx.frame.xy_of(lonlat=r.lonlat[:, :2]))
        near |= d <= merge
    return [n for n, k in zip(earlier, near.tolist(), strict=True) if k]


@dataclass(frozen=True, eq=False)
class OnePiste:
    """A system's runs as one run per piste: its own way down first, then the others, and every node they end at."""

    nodes: dict[str, Node]
    own: tuple[GenRun, ...]  # the own run's pieces and the runs they ride between them
    rest: tuple[GenRun, ...]


def piste_order(*, run: GenRun, first: frozenset[int]) -> tuple[int, bool, float]:
    """The order runs claim a piste in: easier classes first, then the runs given first, then longer runs first.

    Owner rule, one piste per run: runs of any classes whose belts are one piste are one piste of the easier class, so
    the easier run keeps the shared stretch and the harder one rides it between its pieces.

    Args:
        run: The run.
        first: The identities of the runs that claim their piste before the others of their class.
    """
    return RUN_CLASS_ORDER.index(run.run.label), id(run) not in first, -run.run.m.length


@dataclass(frozen=True, eq=False)
class Merged:
    """Runs merged into one run per piste: the merging, each run's pieces by its identity, and the runs left out."""

    state: "Merging"
    pieces: dict[int, tuple[GenRun, ...]]
    lost: frozenset[int]


def merged_runs(*, ctx: Ctx, fresh: "Callable[[], Merging]", runs: list[GenRun]) -> "Iterator[Merged]":
    """The runs merged in piste order, then, where some are left out, again with those first within their class.

    A run that braids with a line kept before it rides that line, and one with a refused piece is left out whole; where
    a kept run causes that refusal, the second order exchanges the roles of the two runs.

    Args:
        ctx: The extension context.
        fresh: The merging before any run of these, made anew for each order.
        runs: The runs.
    """
    once = _merged_once(ctx=ctx, state=fresh(), runs=runs, first=frozenset())
    yield once
    again = bool(once.lost)
    if again:
        yield _merged_once(ctx=ctx, state=fresh(), runs=runs, first=once.lost)
    elif not again:
        pass  # every run kept: there is no other order to try
    else:
        assert_never(again)


def _merged_once(*, ctx: Ctx, state: "Merging", runs: list[GenRun], first: frozenset[int]) -> Merged:
    """The runs merged in one piste order, each left out whole, its belts and merge nodes gone, where refused."""
    pieces: dict[int, tuple[GenRun, ...]] = {}
    lost: set[int] = set()
    for r in sorted(runs, key=lambda r: piste_order(run=r, first=first)):
        mark = (len(state.refused), len(state.belts), dict(state.merges))
        made = unbraided(ctx=ctx, state=state, run=r)
        refused = len(state.refused) > mark[0]
        if refused:
            del state.belts[mark[1] :]
            state.merges.clear()
            state.merges.update(mark[2])
            lost.add(id(r))
            pieces[id(r)] = ()
        elif not refused:
            pieces[id(r)] = made
        else:
            assert_never(refused)
    return Merged(state=state, pieces=pieces, lost=frozenset(lost))


def one_piste(
    *, ctx: Ctx, model: Model, net: Network, nodes: dict[str, Node], runs: tuple[list[GenRun], list[RouteJob]]
) -> OnePiste | None:
    """A system's runs merged into one run per piste, as Connect merges a join's: braids and doubles ride one piste.

    Each run, in piste order, braids with or lies beside the design's pistes and the runs kept before it or stands
    alone; a braiding run rides the other between its pieces, and one with a refused piece is left out.

    Args:
        ctx: The extension state.
        model: The grown model.
        net: The grown networks, holding the design's pistes.
        nodes: The system's own nodes.
        runs: The system's runs, its own run first, and the list that collects the crossings not routed yet.

    Returns:
        The runs, or None when the own run is left out or only pistes of the design carry it.
    """
    listed, missing = runs
    # Only a piste within reach of the system's runs can braid with or lie beside one of them.
    xy = np.vstack([r.run.xy for r in listed])
    near = in_reach_of(
        a=(xy, np.concatenate([run_half(run=r, rules=ctx.rules) for r in listed])), boxes=net.piste_boxes
    )
    belts = [b for b, ok in zip(net.pistes, near.tolist(), strict=True) if ok]

    def fresh() -> Merging:
        return Merging(
            model=model,
            nodes=nodes,
            merges={},
            belts=list(belts),
            gauge=piste_gauge(ctx=ctx),
            prefix=_MERGE_PREFIX,
            refused=[],
            missing=missing,
        )

    orders = merged_runs(ctx=ctx, fresh=fresh, runs=listed)
    # The system's own run must hold: the first order that keeps it is the system's.
    merged = next((m for m in orders if id(listed[0]) not in m.lost), None)
    if merged is None:
        return None
    elif isinstance(merged, Merged):
        kept = [p for r in listed for p in merged.pieces[id(r)]]
        state = merged.state
        own = _own_way(ctx=ctx, run=listed[0], pieces=merged.pieces[id(listed[0])], kept=kept, merges=state.merges)
        # An own run that rides a piste of the design from its top to its bottom leaves the lift no slope of its own.
        lost = not own
        if lost:
            return None
        elif not lost:
            mine = {id(r) for r in own}
            rest = tuple(r for r in kept if id(r) not in mine)
            return OnePiste(nodes={**nodes, **state.merges}, own=own, rest=rest)
        else:
            assert_never(lost)
    else:
        assert_never(merged)


def _own_way(
    *, ctx: Ctx, run: GenRun, pieces: tuple[GenRun, ...], kept: list[GenRun], merges: dict[str, Node]
) -> tuple[GenRun, ...]:
    """The own run's pieces and every kept run they ride: one that passes where a piece meets it, and so on.

    An own run left in no piece rides another line from its start to its end: the kept runs passing both its ends.

    Args:
        ctx: The extension state.
        run: The own run.
        pieces: Its pieces.
        kept: Every run of the system kept, the own run's pieces among them.
        merges: The merge nodes the runs meet at.

    Returns:
        The own way down, empty where only pistes of the design carry it.
    """
    seen = {n for p in pieces for n in (p.start, p.end) if n in merges}
    way = list(pieces)
    todo = [*(merges[n].lonlat for n in seen), *_ends_ridden(run=run, pieces=pieces)]
    while todo:
        at = ctx.frame.xy_of(lonlat=todo.pop()[None, :])
        ridden = [
            r
            for r in kept
            if all(r is not w for w in way)
            and points_to_polyline(points_xy=at, line_xy=r.run.xy)[0].item(0) <= ctx.rules.hubs.merge_m
        ]
        way += ridden
        more = {n for r in ridden for n in (r.start, r.end) if n in merges} - seen
        seen |= more
        todo += [merges[n].lonlat for n in more]
    return tuple(way)


def _ends_ridden(*, run: GenRun, pieces: tuple[GenRun, ...]) -> list[F64]:
    """The own run's two ends where it is left in no piece, riding another line between them; else none."""
    if not pieces:
        return [run.lonlat[0, :2], run.lonlat[-1, :2]]
    elif pieces:
        return []
    else:
        msg = "unreachable: an own run is left in pieces or none"
        raise ValueError(msg)


def shares_a_piste(*, ctx: Ctx, run: GenRun, others: list[tuple[F64, F64]]) -> bool:
    """Whether a generated run lies beside one of the other pistes as one piste with it (*One piste per run*).

    Args:
        ctx: The extension state.
        run: The run.
        others: The other pistes, each its line in the frame and its built half-width per vertex.
    """
    half = run_half(run=run, rules=ctx.rules)
    return _beside(ctx=ctx, line=run.run.xy, half=half, belts=others, gauge=piste_gauge(ctx=ctx)) is not None


def piste_gauge(*, ctx: Ctx) -> PisteGauge:
    """What tells one piste from two on the terrain of an extension or a join."""
    ground = FrameGround(window=ctx.window, frame=ctx.frame)
    return PisteGauge(merge=ctx.rules.hubs.merge_m, eps=ctx.rules.hubs.level_eps_m, ground=ground)


def with_runs(*, ctx: Ctx, net: Network, sys: System, runs: tuple[GenRun, ...]) -> System:
    """The system holding exactly these of its runs, with the nodes they use, the cells they serve and its score.

    Args:
        ctx: The extension state.
        net: The grown networks.
        sys: The system.
        runs: The runs it holds, its own way down first.
    """
    used = {r.start for r in runs} | {r.end for r in runs} | {sys.lift.bottom, sys.lift.top}
    serves = served_by(ctx=ctx, net=net, runs=list(runs))
    opens = int(np.count_nonzero(serves & ~net.served))
    nodes = {n: v for n, v in sys.nodes.items() if n in used}
    weight = purpose_weight(ctx=ctx, net=net, nodes=nodes, lift=sys.lift, runs=runs)
    return replace(
        sys,
        nodes=nodes,
        runs=runs,
        score=score(ctx=ctx, runs=list(runs), geo=sys.lift.geo, opens=opens, weight=weight),
        weight=weight,
        opens=opens,
        near=serves,
    )


def _stops(*, ctx: Ctx, net: Network, nodes: dict[str, Node], ref: str, side: int) -> NDArray[np.int64]:
    """A station's graph nodes: itself, or for a new station its stops on the runs it is on, above (0) or below (1).

    A skier at the station skis on from the stops below it; the skiers who pass it come from the stops above it.
    """
    known = ref in net.graph.positions
    if known:
        return np.asarray([net.graph.index(node_id=ref)], dtype=np.int64)
    elif not known:
        return station_stops(ctx=ctx, net=net, node=nodes[ref])[side]
    else:
        assert_never(known)


def reaches_on_skis(*, ctx: Ctx, net: Network, nodes: dict[str, Node], start: str, end: str) -> bool:
    """Whether skiing from one node reaches another on the grown networks, a new station a stop of the runs it is on.

    A new station on no run reaches none and is reached from none.

    Args:
        ctx: The extension state.
        net: The grown networks.
        nodes: The system's own nodes, holding every new station.
        start: The node skied from.
        end: The node to reach.
    """
    if start == end:
        return True
    elif start != end:
        froms = _stops(ctx=ctx, net=net, nodes=nodes, ref=start, side=1)
        return _down_one_sub_edge(ctx=ctx, net=net, nodes=nodes, start=start, end=end) or any(
            bool(_reach_to(net=net, e=e)[froms].any())
            for e in _stops(ctx=ctx, net=net, nodes=nodes, ref=end, side=0).tolist()
        )
    else:
        msg = "unreachable: the run starts at its end or not"
        raise ValueError(msg)


def _down_one_sub_edge(*, ctx: Ctx, net: Network, nodes: dict[str, Node], start: str, end: str) -> bool:
    """Whether two new stations stop one sub-edge of a run, the start above the end along it.

    The graph holds neither, so their stops alone would send the skier from the start on to the sub-edge's lower node
    and look for the end above its upper node: on one sub-edge the order along the run decides.
    """
    both_new = start not in net.graph.positions and end not in net.graph.positions
    if not both_new:
        return False
    elif both_new:
        a_at, a_arc = stop_places(ctx=ctx, net=net, node=nodes[start])
        b_at, b_arc = stop_places(ctx=ctx, net=net, node=nodes[end])
        return bool(np.any((a_at[:, None] == b_at[None, :]) & (a_arc[:, None] <= b_arc[None, :])))
    else:
        assert_never(both_new)


def _reach_to(*, net: Network, e: int) -> NDArray[np.bool_]:
    """The graph nodes skiing from which reaches graph node e, memoised per node id."""
    return memoized(
        table=net.reach_to,
        key=net.graph.node_ids[e],
        make=lambda: reached(adj=net.back, sources=np.asarray([e], dtype=np.intp)),
    )


def skis_to_a_bottom(*, ctx: Ctx, net: Network, nodes: dict[str, Node], ref: str) -> bool:
    """Whether skiing from a node reaches a lift's bottom on the grown networks, a new station from the runs it stops.

    Args:
        ctx: The extension state.
        net: The grown networks.
        nodes: The system's own nodes, holding every new station.
        ref: The node skied from.
    """
    return bool(net.to_bottom[_stops(ctx=ctx, net=net, nodes=nodes, ref=ref, side=1)].any())


def purpose_weight(*, ctx: Ctx, net: Network, nodes: dict[str, Node], lift: GenLift, runs: tuple[GenRun, ...]) -> float:
    """The learned weight of the purposes a system's lift serves on the grown networks with its runs added.

    Its top's runs back to its bottom give the classes it repeats; skiing from its top to a lift's bottom connects it;
    its stations' ground decides summit and valley. A new station on a run is a stop of it, as the grown graph makes it.

    Args:
        ctx: The extension state.
        net: The grown networks.
        nodes: The system's own nodes.
        lift: The system's lift.
        runs: The system's runs.

    Returns:
        The weight of its purpose profile, in (0, 1].
    """
    from_top = [r for r in runs if r.start == lift.top]
    back = frozenset(
        r.run.label for r in from_top if reaches_on_skis(ctx=ctx, net=net, nodes=nodes, start=r.end, end=lift.bottom)
    )
    ends = (lift.top, *(r.end for r in from_top))
    connect = any(skis_to_a_bottom(ctx=ctx, net=net, nodes=nodes, ref=ref) for ref in ends)
    top, bottom = (_node_at(ctx=ctx, nodes=nodes, ref=ref) for ref in (lift.top, lift.bottom))
    held = purposes(
        back=back,
        connect=connect,
        summit=is_summit(window=ctx.window, lonlat=top.lonlat),
        valley=is_valley(window=ctx.window, lonlat=bottom.lonlat),
    )
    return ctx.rules.commonness.purpose[profile_key(purposes=held)]


def _node_at(*, ctx: Ctx, nodes: dict[str, Node], ref: str) -> Node:
    """A node of the system itself, of an admitted proposal, or of the design.

    Args:
        ctx: The extension state.
        nodes: The system's own nodes.
        ref: The node id.
    """
    if ref in nodes:
        return nodes[ref]
    elif (held := next((p.nodes[ref] for p in ctx.proposals if ref in p.nodes), None)) is not None:
        return held
    elif held is None:
        return ctx.model.nodes[ref]
    else:
        assert_never(held)


# Each system built as each type, at most once per round.
Typings = TypeAliasType("Typings", dict[tuple[System, LiftType], System | None])


def _as_type(*, ctx: Ctx, sys: System, lift_type: LiftType, memo: Typings) -> System | None:
    """The system built as one type and scored for it (the system itself for its own type), memoised.

    Args:
        ctx: The extension state.
        sys: The system.
        lift_type: The type to build.
        memo: The systems already built, extended in place.

    Returns:
        The system of that type, or None when the type refuses its line.
    """
    return memoized(table=memo, key=(sys, lift_type), make=lambda: _built_as(ctx=ctx, sys=sys, lift_type=lift_type))


def _built_as(*, ctx: Ctx, sys: System, lift_type: LiftType) -> System | None:
    """The system built as one type and scored for it, or None when the type refuses its line."""
    if lift_type == sys.lift.geo.lift_type:
        return sys
    elif lift_type != sys.lift.geo.lift_type:
        ends = [_node_at(ctx=ctx, nodes=sys.nodes, ref=r).lonlat for r in (sys.lift.bottom, sys.lift.top)]
        geo = generated_lift(ctx=ctx, bottom_ll=ends[0], top_ll=ends[1], lift_type=lift_type)
        if geo is None:
            return None
        elif isinstance(geo, LiftGeometry):
            lift = GenLift(
                bottom=sys.lift.bottom,
                top=sys.lift.top,
                geo=geo,
                rides_down=False,
            )
            return replace(
                sys, lift=lift, score=score(ctx=ctx, runs=list(sys.runs), geo=geo, opens=sys.opens, weight=sys.weight)
            )
        else:
            assert_never(geo)
    else:
        msg = "unreachable: a type is the system's own or not"
        raise ValueError(msg)


def retyped(*, ctx: Ctx, sys: System, extra: dict[LiftType, int], memo: Typings) -> System | None:
    """The system as its best-ranked fitting type, its lift built and scored now.

    A fitting type is admitted by the type rule and its line checks; types rank by posterior times mix commonness,
    never refused for the mix. The score omits the mix, which would rank short chairlift lines over longer gondola ones.

    Args:
        ctx: The extension state.
        sys: The system.
        extra: The lifts already admitted in this round, per type.
        memo: The systems already built per type this round, extended in place.

    Returns:
        The system, or None when every fitting type refuses its line.
    """
    ends = (
        _node_at(ctx=ctx, nodes=sys.nodes, ref=sys.lift.bottom).lonlat,
        _node_at(ctx=ctx, nodes=sys.nodes, ref=sys.lift.top).lonlat,
    )
    # A fitting type the type rule no longer admits on the system's line is refused, as every type it never admitted.
    admitted = _type_posteriors(ctx=ctx, bottom_ll=ends[0], top_ll=ends[1])
    built = {t: _as_type(ctx=ctx, sys=sys, lift_type=t, memo=memo) for t in sys.fitting if t in admitted}
    buildable = [t for t, x in built.items() if x is not None]
    if not buildable:
        return None
    elif buildable:
        best = ranked_types(ctx=ctx, ends=ends, types=buildable, extra=extra)[0]
        return built[best]
    else:
        msg = "unreachable: a type is buildable or none is"
        raise ValueError(msg)


def _traces(*, fields: dict[tuple[RunClass, Pattern], RunField], cands: list[Candidate]) -> list[list[Trace]]:
    """Per candidate its own slopeline first, then those of the other classes from or to the same station.

    Each field walks back the slopelines of every candidate that takes one of it at once.

    Args:
        fields: The run fields per class and pattern.
        cands: The candidates.
    """
    cells = np.asarray([c.cell for c in cands], dtype=np.intp)
    reached = {key: (np.isfinite(f.dist[cells]) & (f.source[cells] >= 0)).tolist() for key, f in fields.items()}
    # Per candidate the classes it takes a slopeline of: its own, then every other one whose field reaches its cell.
    takes = [
        [c.run_class, *(cls for cls in RUN_CLASS_ORDER if cls != c.run_class and reached[cls, c.pattern][k])]
        for k, c in enumerate(cands)
    ]
    walked = {
        key: iter(
            f.traces(
                cells=np.asarray(
                    [c.cell for c, t in zip(cands, takes, strict=True) for cls in t if (cls, c.pattern) == key],
                    dtype=np.intp,
                )
            )
        )
        for key, f in fields.items()
    }
    return [[(next(walked[cls, c.pattern]), cls) for cls in t] for c, t in zip(cands, takes, strict=True)]


def _trace_lengths(*, pg: PlanGrid, paths: list[NDArray[np.intp]]) -> list[float]:
    """The plane length of each slopeline, m, summed step after step from its start as for one line.

    The steps of every line fill one row each, padded with zeros after its end, which add nothing to a sum.
    """
    if not paths:
        return []
    elif paths:
        sizes = np.asarray([p.size for p in paths], dtype=np.intp)
        xy = pg.xy(cells=np.concatenate(paths))
        step = segment_lengths(xy=xy)
        first = starts(counts=sizes)  # where each line starts in the concatenation
        row = np.repeat(np.arange(sizes.size), sizes - 1)
        col = ranks(counts=sizes - 1)
        padded = np.zeros((sizes.size, int(np.max(sizes)) - 1))
        padded[row, col] = step[first[row] + col]
        return [float(x) for x in np.cumsum(padded, axis=1)[:, -1]]
    else:
        msg = "unreachable: there are paths or not"
        raise ValueError(msg)


def _further_traces(
    *, ctx: Ctx, nodes: NDArray[np.intp], cand: Candidate, before: list[Trace], own: list[RoutedRun]
) -> list[Trace]:
    """From a new top, per class the slopelines to every node of the grown networks below it.

    The top opens more than its own runs; a line is kept beyond the learned run gap from those kept before, shortest
    first until the top's runs reach the learned run length per lift length, as real resorts hold short runs too.

    Args:
        ctx: The extension state.
        nodes: The planning cells of the grown networks' nodes; a run to any other node never reaches the network.
        cand: A new-top candidate.
        before: Its own slopeline first, then those of the other classes from the same station.
        own: Its own routed run first, then the distinct routed runs of the other classes, as the system holds them.
    """
    pg = ctx.pg
    end = before[0][0].item(-1)
    lower = nodes[(pg.z(cells=nodes) < pg.z(cells=np.asarray([cand.cell], dtype=np.intp)).item(0))]
    targets = np.unique(lower[lower != end])
    traces = slopelines_below(ctx=ctx, source=cand.cell, targets=targets, classes=RUN_CLASS_ORDER)
    lengths = _trace_lengths(pg=pg, paths=[path for path, _ in traces])
    found = list(zip(lengths, traces, strict=True))
    ends = pg.xy(cells=np.asarray([cand.cell, end], dtype=np.intp))
    budget = ctx.rules.commonness.run_per_lift_m * float(np.hypot(*(ends[1, :] - ends[0, :])))
    return distinct_within(
        ctx=ctx,
        kept=[r.xy for r in own],
        held=sum(r.m.length for r in own),
        offered=lacking_first(
            offered=sorted(found, key=itemgetter(0)),
            held={r.label for r in own},
            classes=ctx.rules.commonness.top_classes,
        ),
        budget=budget,
    )


def slopelines_below(*, ctx: Ctx, source: int, targets: NDArray[np.intp], classes: tuple[RunClass, ...]) -> list[Trace]:
    """Per class the slopelines from a top cell down to every target cell a run of that class reaches.

    Args:
        ctx: The extension state.
        source: The top's planning cell.
        targets: The planning cells below it.
        classes: The classes searched, in order.

    Returns:
        The slopelines with the class each is routed as, class after class.
    """
    return [
        (path, cls)
        for cls in classes
        for path in bounded_slopelines(pg=ctx.pg, run_class=cls, source=source, targets=targets, searches=ctx.searches)
        if path is not None and path.size >= _MIN_SKETCH_CELLS
    ]


def lacking_first(
    *, offered: list[tuple[float, Trace]], held: set[RunClass], classes: float
) -> list[tuple[float, Trace]]:
    """The offered slopelines with the shortest one of each class the top lacks first, as many as real tops serve.

    Real tops serve a learned median number of run classes, so the classes a top lacks come before more of its own.

    Args:
        offered: (plane length, slopeline) of the further slopelines, shortest first.
        held: The classes the top's own runs hold.
        classes: The median number of run classes a real top serves.

    Returns:
        The same slopelines, those of the lacking classes first, shortest first within each part.
    """
    lacking = math.ceil(classes) - len(held)
    # Assigned latest first, so each class keeps its earliest index.
    firsts = {cls: i for i, (_, (_, cls)) in reversed(list(enumerate(offered))) if cls not in held}
    ahead = sorted(firsts.values())[: max(lacking, 0)]
    return [offered[i] for i in ahead] + [x for i, x in enumerate(offered) if i not in set(ahead)]


def distinct_within(
    *, ctx: Ctx, kept: list[F64], held: float, offered: list[tuple[float, Trace]], budget: float
) -> list[Trace]:
    """The further slopelines kept, in order, each distinct from the runs and slopelines kept before, within the budget.

    A line several classes find is one offer, routed as all of them once kept; one within the least real run gap of a
    kept line adds nothing, and one overshooting the budget by more than still lacks is passed over. Own runs count.

    Args:
        ctx: The extension state.
        kept: The station's own routed runs, (x, y) each.
        held: Their length, m.
        offered: (plane length, slopeline) of the further slopelines, in the order they are considered.
        budget: The run length the station holds, m.

    Returns:
        The further slopelines kept, every class of each kept line in its offered order.
    """
    gap = ctx.rules.calibration.ext_run_gap_m
    groups: dict[bytes, tuple[float, NDArray[np.intp], list[RunClass]]] = {}
    for length, (path, cls) in offered:
        groups.setdefault(path.tobytes(), (length, path, []))[2].append(cls)
    lines = list(kept)
    out: list[Trace] = []
    for length, path, classes in groups.values():
        if held >= budget:
            break
        elif held + length - budget > budget - held:  # it would overshoot by more than the station lacks
            continue
        elif not held + length - budget > budget - held:
            xy = ctx.pg.xy(cells=path)
            distinct = all(mean_deviation(line_xy=xy, ref_xy=k) > gap for k in lines)
            if distinct:
                lines.append(xy)
                held += length
                out += [(path, cls) for cls in classes]
            elif not distinct:
                pass  # one within the run gap of a kept line adds nothing
            else:
                assert_never(distinct)
        else:
            msg = "unreachable: a line overshoots the budget or not"
            raise ValueError(msg)
    return out


def _more_traces(
    *, ctx: Ctx, nodes: NDArray[np.intp], cand: Candidate, before: list[Trace], own: list[RoutedRun]
) -> list[Trace]:
    """Further slopelines of a candidate: a new top's slopes to the nodes below it, none for a new valley station."""
    if cand.pattern == Pattern.NEW_TOP:
        return _further_traces(ctx=ctx, nodes=nodes, cand=cand, before=before, own=own)
    elif cand.pattern == Pattern.NEW_VALLEY:
        return []
    else:
        assert_never(cand.pattern)


def extra_runs(*, ctx: Ctx, traces: list[Trace], run: RoutedRun) -> list[RoutedRun]:
    """Runs of the other classes from or to the same fresh station, kept when distinct and admitted.

    Args:
        ctx: The extension state.
        traces: The candidate's slopelines, its own first.
        run: The candidate's own routed run.
    """
    out: list[RoutedRun] = []
    routed = (route_trace(ctx=ctx, cells=cells, run_class=cls) for cells, cls in traces[1:])
    for r in (r for r in routed if r is not None):
        kept = [run, *out]
        distinct = all(mean_deviation(line_xy=r.xy, ref_xy=o.xy) > ctx.rules.calibration.ext_run_gap_m for o in kept)
        # Owner rule: a station holds a run that is not black wherever one routes from it.
        first_clean = not is_black(run_class=r.label) and all(is_black(run_class=o.label) for o in kept)
        kept_too = distinct or first_clean
        if kept_too:
            out.append(r)
        elif not kept_too:
            pass  # a run neither distinct nor the first clean one gives way
        else:
            assert_never(kept_too)
    return out


# --- one piste per run: a run that braids with or lies beside a kept run rides it ------------------------------


@dataclass(eq=False)
class Merging:
    """The lines a join's runs are compared with so far, the nodes they end at, and the merge nodes made."""

    model: Model
    nodes: dict[str, Node]
    merges: dict[str, Node]
    belts: list[tuple[F64, F64]]  # the design's runs and the join's kept so far: line and built half-width, m
    gauge: PisteGauge
    prefix: str  # the id prefix of the merge nodes, local to the join or the system that makes them
    refused: list[GenRun]  # the runs one piste with a kept line of which the run gates refuse a piece
    missing: list[RouteJob]  # the crossings not routed yet, which the caller routes before it merges again


def braid_of(*, ctx: Ctx, state: Merging, run: GenRun) -> tuple[F64, Braid | None]:
    """A run's built half-width per vertex, and how it braids with or lies beside a line kept before, if it does.

    Args:
        ctx: The extension context.
        state: The lines and belts kept so far.
        run: The run.
    """
    return _braid_of(ctx=ctx, state=state, run=run, joins=())


def _braid_of(*, ctx: Ctx, state: Merging, run: GenRun, joins: tuple[F64, ...]) -> tuple[F64, Braid | None]:
    """A run's built half-width and how it braids with a line kept before, other than the pistes it joins at a node.

    A piece of a braiding run ends on a node of the piste it braided with: that junction is no braid of its own.
    """
    half = run_half(run=run, rules=ctx.rules)
    belts = [b for b in state.belts if not any(b[0] is j for j in joins)]
    crossed = _braid(ctx=ctx, line=run.run.xy, others=belts)
    if crossed is None:
        return half, _beside(ctx=ctx, line=run.run.xy, half=half, belts=belts, gauge=state.gauge)
    elif isinstance(crossed, Braid):
        other = (crossed.other, crossed.other_half)
        shared = _one_piste_with(ctx=ctx, run=(run.run.xy, half), other=other, gauge=state.gauge)
        return half, _with_shared(crossed=crossed, shared=shared)
    else:
        assert_never(crossed)


def _with_shared(*, crossed: Braid, shared: Braid | None) -> Braid:
    """A braid of crossings widened by the stretch around them on which the two runs are one piste.

    Owner rule, a run's approach to its own junction included: a run beside the other before its first crossing or
    after its last is one piste there too, so it meets the other where that stretch begins and parts where it ends.
    """
    if shared is None:
        return crossed
    elif isinstance(shared, Braid):
        around = shared.first[0] <= crossed.last[0] and shared.last[0] >= crossed.first[0]
        if not around:
            return crossed
        elif around:
            first, meets = min((crossed.first, crossed.meets), (shared.first, shared.meets), key=lambda x: x[0][0])
            last, parts = max((crossed.last, crossed.parts), (shared.last, shared.parts), key=lambda x: x[0][0])
            return replace(crossed, first=first, meets=meets, last=last, parts=parts)
        else:
            assert_never(around)
    else:
        assert_never(shared)


def unbraided(*, ctx: Ctx, state: Merging, run: GenRun) -> tuple[GenRun, ...]:
    """A run as the pieces that braid with no line kept before, each piece examined again, and kept for the next.

    Args:
        ctx: The extension context.
        state: The lines and nodes so far; receives the kept pieces and the new merge nodes.
        run: The run.

    Returns:
        Its pieces, the run itself where it braids with nothing or a piece fails the run gates; such a run is one
        piste with the line it braids with and is refused, kept whole only where its join needs it.
    """
    return _unbraided(ctx=ctx, state=state, run=run, joins=())


def _unbraided(*, ctx: Ctx, state: Merging, run: GenRun, joins: tuple[F64, ...]) -> tuple[GenRun, ...]:
    """A run as its pieces, examined against every kept line but the pistes its pieces join at a node."""
    half, braid = _braid_of(ctx=ctx, state=state, run=run, joins=joins)
    if braid is None:
        return _kept(state=state, run=run, half=half)
    elif isinstance(braid, Braid):
        # The pistes its pieces join at a node are no braid of theirs, yet no piece may be one piste with them.
        partners = [b for b in state.belts if any(b[0] is j for j in joins)]
        spec, pieces = _braided_pieces(ctx=ctx, state=state, run=run, braids=(braid, partners))
        whole = [p for p in pieces if p is not None]
        if len(whole) < len(pieces):
            _note_refused(state=state, run=run, refused=True)
            return _kept(state=state, run=run, half=half)
        elif len(whole) >= len(pieces):
            state.merges.update({n.id: n for a, b, _, _ in spec for n in (a, b) if n.id.startswith(state.prefix)})
            joined = (*joins, braid.other)
            return tuple(q for p in whole for q in _unbraided(ctx=ctx, state=state, run=p, joins=joined))
        else:
            msg = "unreachable: a run braids into whole pieces or not"
            raise ValueError(msg)
    else:
        assert_never(braid)


def _braided_pieces(
    *, ctx: Ctx, state: Merging, run: GenRun, braids: tuple[Braid, Pistes]
) -> tuple[list[tuple[Node, Node, tuple[float, F64], tuple[float, F64]]], list[GenRun | None]]:
    """The pieces of a run that braids, each snapped between its nodes; None where the run gates refuse one.

    A last branch the gates refuse, or one shorter than the short window, is left out and the run noted as refused;
    `braids` holds how the run braids and the pistes its pieces joined before.
    """
    braid, partners = braids
    known = state.nodes | state.merges
    ends = (
        node_of(nodes=known, model=state.model, ref=run.start),
        node_of(nodes=known, model=state.model, ref=run.end),
    )
    k = _free_merge_number(state=state, count=int(not braid.leaves) + int(not braid.rejoins))
    # A run that does not leave the other line starts with its own stretch down to where it meets it, and one that
    # does not rejoin it ends with its own stretch from where it leaves it on.
    built = [
        *(
            _branch(ctx=ctx, state=state, run=run, braid=braid, at=(ends[0], k, partners))
            for _ in range(int(not braid.leaves))
        ),
        *(
            _branch(ctx=ctx, state=state, run=run, braid=braid, at=(ends[1], k + int(not braid.leaves), partners))
            for _ in range(int(not braid.rejoins))
        ),
    ]
    spec = [s for s, _ in built]
    pieces = [p for _, p in built]
    trimmed = _without_short_branch(braid=braid, spec=spec, pieces=pieces)
    _note_refused(state=state, run=run, refused=len(trimmed[1]) < len(pieces) and pieces[-1] is None)
    return trimmed


def _free_merge_number(*, state: Merging, count: int) -> int:
    """The first number from the count of merge nodes on whose next `count` numbers name no merge node yet.

    A braid names its new merge nodes k, k + 1 and on. Counting alone would reuse a kept node's name once a join drops
    the merge nodes no run uses any more, and a run would then start or end at another place's node.
    """
    taken = set(state.merges)
    return next(
        k
        for k in itertools.count(len(state.merges))
        if all(f"{state.prefix}{k + j}" not in taken for j in range(count))
    )


def _note_refused(*, state: Merging, run: GenRun, refused: bool) -> None:
    """Note a run of which the run gates refuse a piece."""
    if refused:
        state.refused.append(run)
    elif not refused:
        pass  # every piece of it passes
    else:
        assert_never(refused)


def _kept(*, state: Merging, run: GenRun, half: F64) -> tuple[GenRun, ...]:
    """A run kept whole: the later runs are compared with its belt."""
    state.belts.append((run.run.xy, half))
    return (run,)


def _without_short_branch(
    *,
    braid: Braid,
    spec: list[tuple[Node, Node, tuple[float, F64], tuple[float, F64]]],
    pieces: list[GenRun | None],
) -> tuple[list[tuple[Node, Node, tuple[float, F64], tuple[float, F64]]], list[GenRun | None]]:
    """The pieces without a last branch that is no piste: the run then ends where it meets the other line.

    A branch back to the run's end that cannot be built, or that is too short to be a piste of its own, leaves the
    skier on the other line, as a run that rejoins it.
    """
    refused = not braid.rejoins and bool(pieces) and _no_branch(piece=pieces[-1])
    if refused:
        return spec[:-1], pieces[:-1]
    elif not refused:
        return spec, pieces
    else:
        assert_never(refused)


def _no_branch(*, piece: GenRun | None) -> bool:
    """Whether a last branch is no piste: the run gates refuse it, or it is shorter than the short window."""
    if piece is None:
        return True
    elif isinstance(piece, GenRun):
        return piece.run.m.length < STEEP_SHORT_M
    else:
        assert_never(piece)


_Spec = tuple[Node, Node, tuple[float, F64], tuple[float, F64]]


def _branch(
    *, ctx: Ctx, state: Merging, run: GenRun, braid: Braid, at: tuple[Node, int, Pistes]
) -> tuple[_Spec, GenRun | None]:
    """A braiding run's own stretch between one of its ends and the kept piste, ending on a node of that piste.

    Owner rules: slopes join only by a shared node and no braid stays; where the routed piece to the kept piste fails,
    the point steps along it one merge distance at a time within the short window until a piece holds.

    Args:
        ctx: The extension context.
        state: The merging: the merge nodes' id prefix, and the crossings not routed yet.
        run: The run.
        braid: How it braids with the kept piste.
        at: The run's start node for the stretch above, its end node for the one below, the merge node's number,
            and the pistes the run's pieces joined before, none of which the stretch may be one piste with either.

    Returns:
        The piece's nodes and ends along the run, and the piece, or None when no point of the shared stretch holds
        one, or a closer point's crossing is not routed yet.
    """
    end, k, partners = at
    meet = end.id == run.start
    heads = _entry_heads(ctx=ctx, braid=braid, meet=meet, start=run.start)
    if heads is None:
        # No entry head is assumed: a branch whose kept piste cannot be measured is refused, as on unknown terrain.
        closest = _steps(ctx=ctx, braid=braid, meet=meet)[0]
        return _merged_spec(ctx=ctx, state=state, run=run, braid=braid, at=(end, k, closest))[0], None
    elif isinstance(heads, tuple):
        return _held_branch(ctx=ctx, state=state, run=run, braid=braid, at=(end, k, partners, heads))
    else:
        assert_never(heads)


def _held_branch(
    *, ctx: Ctx, state: Merging, run: GenRun, braid: Braid, at: tuple[Node, int, Pistes, tuple[F64, F64]]
) -> tuple[_Spec, GenRun | None]:
    """The branch at the closest point of the shared stretch whose piece holds, `at` adding the entry heads."""
    end, k, partners, heads = at
    meet = end.id == run.start
    tries = (
        _stretch(ctx=ctx, state=state, run=run, braid=braid, at=(end, k, s, float(np.interp(s, *heads))))
        for s in _steps(ctx=ctx, braid=braid, meet=meet)
    )
    first = next(tries)
    gauge = piste_gauge(ctx=ctx)
    before = len(state.missing)
    held = next(
        (
            x
            for x in itertools.chain((first,), tries)
            if _holds(ctx=ctx, piece=x[1], meet=meet, kept=(braid, gauge, partners), merges=state.merges)
        ),
        (first[0], None),
    )
    # Closest first: a piece farther along than a crossing not routed yet waits for it, refused for this round.
    settled = len(state.missing) == before
    if settled:
        return held
    elif not settled:
        return first[0], None
    else:
        assert_never(settled)


def _steps(*, ctx: Ctx, braid: Braid, meet: bool) -> list[float]:
    """The arcs along the kept piste a branch may join it at, closest to the contact's foot first.

    One merge distance at a time out to the short window from the foot: both ways for a meet, and only downstream for
    a part, which never lies above where the two belts really part, so no station split follows a part up the piste.
    """
    merge = ctx.rules.hubs.merge_m
    reach: F64 = np.arange(merge, STEEP_SHORT_M + merge, merge).clip(max=STEEP_SHORT_M)
    offsets = [0.0, *(x for d in reach.tolist() for x in _ways(d=d, meet=meet))]
    length = float(cumulative_length(xy=braid.other)[-1])
    foot = _contact_on(braid=braid, meet=meet)
    return [x for x in (foot + d for d in offsets) if 0.0 <= x <= length]


def _ways(*, d: float, meet: bool) -> tuple[float, ...]:
    """The offsets along the kept piste at a distance: down and up for a meet, down only for a part."""
    if meet:
        return d, -d
    elif not meet:
        return (d,)
    else:
        assert_never(meet)


def _contact_on(*, braid: Braid, meet: bool) -> float:
    """The arc along the kept piste of the foot of a braiding run's first contact, for a meet, or last, for a part."""
    if meet:
        return braid.meets
    elif not meet:
        return braid.parts
    else:
        assert_never(meet)


def _entry_heads(*, ctx: Ctx, braid: Braid, meet: bool, start: str) -> tuple[F64, F64] | None:
    """The head a stretch is entered with, by the arc along the kept piste of its node: (arcs, heads) to interpolate.

    A stretch above is entered with its start node's head, a branch below with the head carried down the kept piste from
    rest, None where that piste cannot be measured, so no head is assumed.
    """
    if meet:
        return np.zeros(1), np.asarray([node_entry(ctx=ctx, node_id=start)])
    elif not meet:
        m = snapped_measure(window=ctx.window, frame=ctx.frame, xy=braid.other, rules=ctx.rules)
        if m is None:
            return None
        elif isinstance(m, LineMeasure):
            return m.s, glide(m=m, entry_head=AT_REST, joins=NO_JOINS).heads
        else:
            assert_never(m)
    else:
        assert_never(meet)


def _stretch(
    *, ctx: Ctx, state: Merging, run: GenRun, braid: Braid, at: tuple[Node, int, float, float]
) -> tuple[_Spec, GenRun | None]:
    """The run's own stretch between an end and the node of the kept piste at an arc along it, snapped and gated.

    The run's own line to where it leaves it, then the routed crossing; None where the crossing has no route or is not
    routed yet. `at` holds the end, the merge node's number, the arc and the entry head.
    """
    end, k, s, entry = at
    spec, on = _merged_spec(ctx=ctx, state=state, run=run, braid=braid, at=(end, k, s))
    return spec, _crossed(ctx=ctx, state=state, run=run, spec=spec, at=(end.id == run.start, on, entry))


def _merged_spec(
    *, ctx: Ctx, state: Merging, run: GenRun, braid: Braid, at: tuple[Node, int, float]
) -> tuple[_Spec, F64]:
    """A stretch's nodes and ends to the merge node at an arc along the kept piste, and that node's point in the frame.

    `at` holds the run's end, the merge node's number and the arc.
    """
    end, k, s = at
    node = _merge_node(ctx=ctx, state=state, on=(braid.other, s), k=k)
    on = ctx.frame.xy_of(lonlat=node.lonlat[None, :])[0, :]
    return _spec(run=run, braid=braid, end=end, node=(node, on)), on


def _crossed(*, ctx: Ctx, state: Merging, run: GenRun, spec: _Spec, at: tuple[bool, F64, float]) -> GenRun | None:
    """A stretch on its nodes: the run's own line and the crossing, snapped and gated.

    None where its two nodes are one or the crossing has no route or is not routed yet. `at` holds whether it is a meet,
    the node's point in the frame and the entry head.
    """
    a, b, lo, hi = spec
    meet, on, entry = at
    one = a.id == b.id
    if one:
        return None
    elif not one:
        own = piece(xy=run.run.xy, lo=lo, hi=hi)
        across = crossing(ctx=ctx, state=state, ends=_across(meet=meet, own=own, on=on), run_class=run.run.routed_as)
        if across is None:
            return None
        elif isinstance(across, np.ndarray):
            line = _joined_line(meet=meet, own=own, across=across)
            return snapped_run(ctx=ctx, run=replace(run.run, xy=line), start=a, end=b, entry_head=entry)
        else:
            assert_never(across)
    else:
        assert_never(one)


def _across(*, meet: bool, own: F64, on: F64) -> tuple[F64, F64]:
    """A crossing's upper and lower point: from where the run leaves its line to the node, or from the node to it."""
    if meet:
        return own[-1, :], on
    elif not meet:
        return on, own[0, :]
    else:
        assert_never(meet)


def _joined_line(*, meet: bool, own: F64, across: F64) -> F64:
    """A stretch's line: the run's own line then the routed crossing, or the crossing then the run's own line.

    The crossing's end at the run's line gives way to the run's own point there, its end at the node to the node.
    """
    if meet:
        return np.vstack((own, across[1:]))
    elif not meet:
        return np.vstack((across[:-1], own))
    else:
        assert_never(meet)


def _spec(*, run: GenRun, braid: Braid, end: Node, node: tuple[Node, F64]) -> _Spec:
    """A stretch's nodes and its ends along the run: its own line to where it leaves it, then across to the node.

    The run leaves its own line at its point nearest the node within the window `_window` gives, so the crossing runs
    as straight across to the kept piste as the run allows.
    """
    xy = run.run.xy
    meet = end.id == run.start
    ends = ((0.0, xy[0, :]), (run.run.m.length, xy[-1, :]))
    cut = _cut(run=run, contact=_window(braid=braid, meet=meet, length=run.run.m.length), at=node[1])
    return _oriented(meet=meet, end=end, node=node[0], contact=cut, ends=ends)


def _window(*, braid: Braid, meet: bool, length: float) -> tuple[float, float]:
    """The arcs along the run a crossing may leave it at: the short window around its first, after its last contact.

    A meet may leave the run's line within the shared stretch, as long as the piece is no piste with the kept one;
    a part leaves it only below the last contact, so it never parts above where the two belts really part.
    """
    if meet:
        return max(braid.first[0] - STEEP_SHORT_M, 0.0), min(braid.first[0] + STEEP_SHORT_M, braid.last[0])
    elif not meet:
        return braid.last[0], min(braid.last[0] + STEEP_SHORT_M, length)
    else:
        assert_never(meet)


def _cut(*, run: GenRun, contact: tuple[float, float], at: F64) -> tuple[float, F64]:
    """The run's point nearest a point among its arcs in a window, as its arc length and position."""
    xy = run.run.xy
    arc = cumulative_length(xy=xy)
    lo, hi = contact
    sub = piece(
        xy=xy,
        lo=(lo, points_at(xy=xy, arc=arc, at=np.asarray([lo]))[0, :]),
        hi=(hi, points_at(xy=xy, arc=arc, at=np.asarray([hi]))[0, :]),
    )
    _, t = points_to_polyline(points_xy=at[None, :], line_xy=sub)
    s = lo + t.item(0)
    return s, points_at(xy=xy, arc=arc, at=np.asarray([s]))[0, :]


def _oriented(
    *, meet: bool, end: Node, node: Node, contact: tuple[float, F64], ends: tuple[tuple[float, F64], tuple[float, F64]]
) -> _Spec:
    """A stretch's nodes and ends along the run: from the start down to the node above, from the node down below."""
    if meet:
        return end, node, ends[0], contact
    elif not meet:
        return node, end, contact, ends[1]
    else:
        assert_never(meet)


def _holds(
    *, ctx: Ctx, piece: GenRun | None, meet: bool, kept: tuple[Braid, PisteGauge, Pistes], merges: Mapping[str, Node]
) -> bool:
    """Whether a stretch holds: it passes its gates, is long enough, and is never one piste with the kept piste.

    It crosses to the kept piste steeply enough to part from it within the short window, also at its own junction,
    and is no piste with the pistes the run's pieces joined before either; `merges` holds the merging's nodes.
    """
    braid, gauge, partners = kept
    if piece is None:
        return False
    elif isinstance(piece, GenRun):
        belt = (piece.run.xy, run_half(run=piece, rules=ctx.rules))
        others = [(braid.other, braid.other_half), *partners]
        apart = all(_one_piste_with(ctx=ctx, run=belt, other=o, gauge=gauge) is None for o in others)
        # Long enough: a branch, a stretch to the run's end or one above from where the run left another line, between
        # two pistes, is a piste of its own; a stretch above from a run's own start is long enough at any length.
        branch = not meet or piece.start in merges
        return apart and (not branch or not _no_branch(piece=piece))
    else:
        assert_never(piece)


def _merge_node(*, ctx: Ctx, state: Merging, on: tuple[F64, float], k: int) -> Node:
    """The node where a run meets a run it braids with, at an arc along the kept piste's line.

    Within the merge distance of an end of the kept piste it is the node at that end (*Graph edits*), so a run meeting
    another at its end shares its node; elsewhere it is a new node on the line.
    """
    line, s = on
    arc = cumulative_length(xy=line)
    merge = ctx.rules.hubs.merge_m
    ends = [xy for xy, near in ((line[0, :], s <= merge), (line[-1, :], s >= arc.item(-1) - merge)) if near]
    found = next((n for n in (_node_near(ctx=ctx, state=state, xy=xy) for xy in ends) if n is not None), None)
    if found is None:
        ll = ctx.frame.lonlat_of(xy=points_at(xy=line, arc=arc, at=np.asarray([s])))[0, :]
        return Node(id=f"{state.prefix}{k}", lon=ll.item(0), lat=ll.item(1), z=_height(ctx=ctx, lonlat=ll))
    elif isinstance(found, Node):
        return found
    else:
        assert_never(found)


def _node_near(*, ctx: Ctx, state: Merging, xy: F64) -> Node | None:
    """The node of the design, the join or its merges nearest a point of the frame within the merge distance."""
    known = {**state.model.nodes, **state.nodes, **state.merges}
    ll = ctx.frame.lonlat_of(xy=xy[None, :])[0, :]
    ref = nearest_node(
        model=replace(state.model, nodes=known), lonlat=ll, within=ctx.rules.hubs.merge_m, besides=frozenset()
    )
    if ref is None:
        return None
    elif isinstance(ref, str):
        return known[ref]
    else:
        assert_never(ref)


def piece(*, xy: F64, lo: tuple[float, F64], hi: tuple[float, F64]) -> F64:
    """The stretch of a line between two of its points, each given by its arc length and position."""
    arc = cumulative_length(xy=xy)
    return np.vstack((lo[1][None, :], xy[(arc > lo[0]) & (arc < hi[0])], hi[1][None, :]))


def _crossings(*, a: F64, b: F64) -> tuple[F64, F64, F64]:
    """Where line a properly crosses line b: the arc length along each and the point, in order along a.

    Args:
        a: The first line, (n, 2).
        b: The second line, (m, 2).

    Returns:
        The arcs along a, the arcs along b and the points, (k, 2).
    """
    i, j = crossing_pairs(a0=a[:-1], a1=a[1:], b0=b[:-1], b1=b[1:])  # in bounded blocks: no (n, m) matrix at once
    r = a[i + 1] - a[i]
    t, u = line_shares(p=a[i], r=r, q=b[j], w=b[j + 1] - b[j])  # properly crossing segments are never parallel
    sa, sb = cumulative_length(xy=a), cumulative_length(xy=b)
    arc_a = sa[i] + t * (sa[i + 1] - sa[i])
    order = np.argsort(arc_a, kind="stable")
    arc_b = sb[j] + u * (sb[j + 1] - sb[j])
    return arc_a[order], arc_b[order], np.asarray((a[i] + t[:, None] * r)[order], dtype=np.float64)


def _braid(*, ctx: Ctx, line: F64, others: list[tuple[F64, F64]]) -> Braid | None:
    """How a line braids with the first line it braids with along it, if any.

    It braids with a line it crosses twice or more beyond the merge distance from its start, each crossing farther
    down both lines.

    Args:
        ctx: The extension context: the merge distance and the memo of braids.
        line: The run's line, (n, 2) in the frame.
        others: The runs it is compared with, each its line and its built half-width per vertex.

    Returns:
        The braid whose first crossing comes first along the line, or None.
    """
    lo, hi = np.min(line, axis=0), np.max(line, axis=0)
    best: Braid | None = None
    boxed = (o for o in others if not (np.any(np.max(o[0], axis=0) < lo) or np.any(np.min(o[0], axis=0) > hi)))
    for other in boxed:
        braid = _braid_with(ctx=ctx, line=line, other=other)
        sooner = braid is not None and (best is None or braid.first[0] < best.first[0])
        if sooner:
            best = braid
        elif not sooner:
            pass  # a braid that starts no sooner than the best one so far, or none, leaves it the best
        else:
            assert_never(sooner)
    return best


def _rebound(*, braid: Braid | None, other: tuple[F64, F64]) -> Braid | None:
    """A remembered braid on the given other line itself: the callers know a kept line by identity, not content."""
    if braid is None:
        return None
    elif isinstance(braid, Braid):
        return replace(braid, other=other[0], other_half=other[1])
    else:
        assert_never(braid)


def _one_piste_with(*, ctx: Ctx, run: tuple[F64, F64], other: tuple[F64, F64], gauge: PisteGauge) -> Braid | None:
    """`shared_with` on the lasso's gauge, remembered by the belts' content: the same runs meet the same pistes anew."""
    found = memoized(
        table=ctx.pistes,
        key=content_key(arrays=(*run, *other)),
        make=lambda: shared_with(run=run, other=other, gauge=gauge),
    )
    return _rebound(braid=found, other=other)


def _braid_with(*, ctx: Ctx, line: F64, other: tuple[F64, F64]) -> Braid | None:
    """How a line braids with one other run, remembered by the lines' content: candidates recur round after round."""
    found = memoized(
        table=ctx.braids,
        key=content_key(arrays=(line, other[0])),
        make=lambda: _braid_found(line=line, other=other, merge=ctx.rules.hubs.merge_m),
    )
    return _rebound(braid=found, other=other)


def _braid_found(*, line: F64, other: tuple[F64, F64], merge: float) -> Braid | None:
    """How a line braids with one other run: two or more crossings beyond the merge distance, farther down both."""
    arc_a, arc_b, points = _crossings(a=line, b=other[0])
    beyond = np.flatnonzero(arc_a > merge)
    braids = beyond.size >= _BRAID_CROSSINGS and not arc_b.item(beyond.item(-1)) <= arc_b.item(beyond.item(0))
    if not braids:
        return None
    elif braids:
        i, j = beyond.item(0), beyond.item(-1)
        d, s = points_to_polyline(points_xy=line[[0, -1], :], line_xy=other[0])
        leaves = bool(d.item(0) <= merge and s.item(0) < arc_b.item(i))
        rejoins = bool(d.item(1) <= merge and s.item(1) > arc_b.item(j))
        return Braid(
            first=(arc_a.item(i), points[i]),
            last=(arc_a.item(j), points[j]),
            other=other[0],
            other_half=other[1],
            meets=arc_b.item(i),
            parts=arc_b.item(j),
            leaves=leaves,
            rejoins=rejoins,
        )
    else:
        assert_never(braids)


def _beside(*, ctx: Ctx, line: F64, half: F64, belts: list[tuple[F64, F64]], gauge: PisteGauge) -> Braid | None:
    """The first stretch along a run on which it lies beside another run as one piste, if any.

    A run that does ends where it meets the other one and leaves it again where they part, a branch of it, so the
    shared part exists once: one piste that splits into branches, never two pistes side by side.

    Args:
        ctx: The extension context, which remembers which belts are one piste.
        line: The run's line, (n, 2) in the frame.
        half: Its built half-width per vertex, m.
        belts: The design's runs and the join's runs kept so far, longer ones first, each line and its half-widths.
        gauge: What tells one piste from two.

    Returns:
        The shared stretch as a braid from where the run meets the other one to where it parts from it, or None.
    """
    near = in_reach(a=(line, half), belts=belts).tolist()
    found = [
        _one_piste_with(ctx=ctx, run=(line, half), other=other, gauge=gauge)
        for other, ok in zip(belts, near, strict=True)
        if ok
    ]
    shared = [f for f in found if f is not None]
    return min(shared, key=lambda f: (f.first[0], -f.last[0]), default=None)


# --- admission -----------------------------------------------------------------------------------------------------


def networks_kept(*, graph: SkiGraph, labels: NDArray[np.int32], networks: tuple[frozenset[str], ...]) -> bool:
    """Every network of the design lies whole in one component of the grown design, and no two share one.

    Adding objects can also remove a connection (a walk link a nearer piste replaces), so every member counts, not
    one node standing for its network.

    Args:
        graph: The grown design's graph.
        labels: The component label of each graph node.
        networks: The design's networks when the extension started.
    """
    members = np.asarray([graph.index(node_id=n) for net in networks for n in net], dtype=np.intp)
    owner = np.repeat(np.arange(len(networks), dtype=np.intp), [len(net) for net in networks])
    pairs = np.unique(np.column_stack((owner, labels[members])), axis=0)
    return pairs.shape[0] == len(networks) and np.unique(pairs[:, 1]).size == len(networks)


@dataclass(frozen=True, eq=False)
class _Grown:
    """The design with proposals applied, its graph and the component label of each graph node."""

    held: tuple[object, ...]  # the design, the terrain and the proposals, alive as long as the entry
    model: Model
    graph: SkiGraph
    labels: NDArray[np.int32]


def split_on_lines(*, model: Model, nodes: list[str], window: DemWindow) -> Model:
    """The design with every slope line a proposal's new node stands on split there by it: one build, judged and kept.

    Owner rule (any number of resorts): a run of a proposal ends on a node it shares, a node on a slope's line being
    one the proposal itself splits that line at; its admission judges the design this builds, and its accept builds it.

    Args:
        model: The design with the proposals applied.
        nodes: The proposals' new nodes.
        window: The loaded DEM window a new vertex stands on.
    """
    out = model
    for nid in nodes:
        out = _split_by_node(model=out, nid=nid, window=window)
    return out


def _split_by_node(*, model: Model, nid: str, window: DemWindow) -> Model:
    """The design with every slope line a node stands on led through it, but where a chain node of the line stands.

    A chain node there is that place already, so the line keeps it and no two nodes merge.
    """
    out, apart = model, frozenset[str]()
    on = nearest_slope(model=out, lonlat=out.nodes[nid].lonlat, within=COORD_STEP_M, besides=frozenset({nid}))
    while isinstance(on, str):
        at = landing_vertex(model=out, slope_id=on, at=out.nodes[nid].lonlat, merge_m=COORD_STEP_M, window=window)
        if isinstance(at, str):
            apart |= {on}
        elif isinstance(at, tuple):
            out = line_through(model=out, slope_id=on, node_id=nid, window=window)
        else:
            assert_never(at)
        view = replace(out, slopes=frozen_map(d={k: x for k, x in out.slopes.items() if k not in apart}))
        on = nearest_slope(model=view, lonlat=out.nodes[nid].lonlat, within=COORD_STEP_M, besides=frozenset({nid}))
    return out


def grown_with(*, ctx: Ctx, prop: Proposal) -> _Grown:
    """The design with the earlier proposals and one more."""
    return grown_design(ctx=ctx, proposals=[*ctx.proposals, prop])


def grown_design(*, ctx: Ctx, proposals: list[Proposal]) -> _Grown:
    """The design with the proposals applied, with its graph and components, the latest one built once.

    A round builds its network, the entry heads of its runs and the gate on the admitted proposals from one graph;
    only the latest design is held, as a graph is large.

    Args:
        ctx: The extension state.
        proposals: The proposals to apply.
    """
    held: tuple[object, ...] = (ctx.model, ctx.window, *proposals)
    # By content: a proposal copied with its dependencies set applies the same nodes, runs and lifts.
    key: _GateKey = (id(ctx.model), id(ctx.window), *((p.id, id(p.nodes), id(p.runs), id(p.lifts)) for p in proposals))
    if key not in ctx.grown:
        applied = working_model(base=ctx.model, proposals=proposals)
        # Judged as accept builds it: the very split of every line a new node of the design stands on.
        own = sorted(set(applied.nodes) - set(ctx.model.nodes))
        model = split_on_lines(model=applied, nodes=own, window=ctx.window)
        graph = build_graph(model=model, window=ctx.window, rules=ctx.rules)
        ctx.grown.clear()
        ctx.grown[key] = _Grown(held=held, model=model, graph=graph, labels=scc_labels(graph=graph))
    elif not (key not in ctx.grown):
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)
    return ctx.grown[key]


def _reached(*, ctx: Ctx, grown: _Grown, proposals: list[Proposal]) -> bool:
    """Every run and lift of the proposals has both ends in one component holding a starting network.

    Args:
        ctx: The extension state.
        grown: The design with the proposals applied.
        proposals: The proposals.
    """
    graph, labels, model = grown.graph, grown.labels, grown.model
    held = grown_labels(ctx=ctx, graph=graph, labels=labels)

    def inside(*, n: str) -> bool:
        return labels.item(graph.index(node_id=n)) in held

    def same(*, u: str, v: str) -> bool:
        return labels.item(graph.index(node_id=u)) == labels.item(graph.index(node_id=v))

    return all(
        all(
            inside(n=s.nodes[0]) and same(u=s.nodes[0], v=s.nodes[-1])
            for s in (model.slopes[slope_id(proposal_id=p.id, k=k)] for k in range(len(p.runs)))
        )
        and all(
            inside(n=lift.bottom) and same(u=lift.bottom, v=lift.top)
            for lift in (model.lifts[lift_id(proposal_id=p.id, k=k)] for k in range(len(p.lifts)))
        )
        for p in proposals
    )


_GateKey = tuple[object, ...]  # the identities of the design, the terrain and every proposal, then the networks


@dataclass(frozen=True, eq=False)
class _Gate:
    """What the design with a set of proposals decides, holding what it was decided on so no identity is reused."""

    held: tuple[object, ...]  # the design, the terrain and the proposals, alive as long as the entry
    kept: bool  # every network of the design keeps a component of its own
    reached: bool  # every run and lift of the proposals reaches a starting network
    clean: bool  # every lift of the proposals has its top reached from the starting networks without a black run


def _gate(*, ctx: Ctx, proposals: list[Proposal]) -> _Gate:
    """Both decisions on the design with the proposals applied, built once per design, terrain, networks and set.

    Args:
        ctx: The extension state.
        proposals: The proposals to apply together.
    """
    held: tuple[object, ...] = (ctx.model, ctx.window, *proposals)
    key: _GateKey = (*(id(x) for x in held), ctx.networks, ctx.anchors)
    return memoized(table=ctx.gates, key=key, make=lambda: _decided(ctx=ctx, held=held, proposals=proposals))


def _decided(*, ctx: Ctx, held: tuple[object, ...], proposals: list[Proposal]) -> _Gate:
    """The decisions on the design with the proposals applied, holding what they were decided on."""
    grown = grown_design(ctx=ctx, proposals=proposals)
    return _Gate(
        held=held,
        kept=networks_kept(graph=grown.graph, labels=grown.labels, networks=ctx.networks),
        reached=_reached(ctx=ctx, grown=grown, proposals=proposals),
        clean=_clean(ctx=ctx, grown=grown, proposals=proposals),
    )


def scc_gate(*, ctx: Ctx, proposals: list[Proposal]) -> bool:
    """Every generated entity has both ends in one strongly connected component holding a starting network.

    Extend neither joins nor splits networks: each stays whole in one component of the grown design and no component
    holds two, however they would meet (a shared station, a piste intersection or a hub link).

    Args:
        ctx: The extension state.
        proposals: The proposals to check together.
    """
    gate = _gate(ctx=ctx, proposals=proposals)
    return gate.kept and gate.reached and gate.clean


def _clean(*, ctx: Ctx, grown: _Grown, proposals: list[Proposal]) -> bool:
    """Every lift of the proposals has its top reached from the starting networks without skiing a black run.

    Owner rule: no connection between lifts is black only. A skier rides lifts up, walks and skis the runs that are
    not black from anywhere on the starting networks; a lift whose top only a black run leads to fails.

    Args:
        ctx: The extension state.
        grown: The design with the proposals applied.
        proposals: The proposals.
    """
    at = non_black_reach(ctx=ctx, graph=grown.graph, black=black_runs(ctx=ctx, proposals=proposals))
    graph = grown.graph
    tops = [grown.model.lifts[lift_id(proposal_id=p.id, k=k)].top for p in proposals for k in range(len(p.lifts))]
    return all(at.item(graph.index(node_id=n)) for n in tops)


def reaches_network(*, ctx: Ctx, proposals: list[Proposal]) -> bool:
    """Every run and lift of the proposals, applied together, has both ends in one component of a starting network.

    Args:
        ctx: The extension state.
        proposals: The proposals to apply together.
    """
    return _gate(ctx=ctx, proposals=proposals).reached


def on_their_nodes(*, model: Model, proposals: list[Proposal]) -> list[Proposal]:
    """The proposals a lasso tool hands out, every run's line starting exactly at its start node and ending at its end.

    Args:
        model: The design the proposals were planned on.
        proposals: The proposals.

    Raises:
        ContractError: A run's line starts or ends elsewhere than its node, which accepting would build as a slope
            whose first or last vertex lies away from its node.
    """
    nodes = {**model.nodes, **{k: v for p in proposals for k, v in p.nodes.items()}}
    for p in proposals:
        for r in p.runs:
            ends = np.asarray([nodes[r.start].lonlat, nodes[r.end].lonlat], dtype=np.float64)
            on = bool(np.array_equal(r.lonlat[[0, -1], :2], ends))
            if not on:
                msg = f"proposal {p.id}: a run from {r.start} to {r.end} does not start and end at its nodes"
                raise ContractError(msg)
            elif on:
                pass  # the run lies on its nodes
            else:
                assert_never(on)
    return proposals


def next_proposal_id(*, ctx: Ctx) -> str:
    """The id of the next proposal of the extension."""
    return f"p{len(ctx.proposals) + 1}"


def proposal_ref(*, pid: str, ref: str) -> str:
    """A local node id moved into a proposal: the proposal id replaces the id's prefix."""
    return f"{pid}:{ref.split(':', 1)[1]}"


def rename_system(*, sys: System, pid: str) -> tuple[dict[str, Node], tuple[GenRun, ...], GenLift]:
    """The system's nodes, runs and lift with its new nodes renamed into a proposal.

    Args:
        sys: The system.
        pid: The proposal id.
    """

    def m(*, ref: str) -> str:
        new = ref.startswith(f"{_NEW_PREFIX}:")
        if new:
            return proposal_ref(pid=pid, ref=ref)
        elif not new:
            return ref
        else:
            assert_never(new)

    nodes = {m(ref=k): Node(id=m(ref=k), lon=v.lon, lat=v.lat, z=v.z) for k, v in sys.nodes.items()}
    runs = tuple(GenRun(start=m(ref=r.start), end=m(ref=r.end), lonlat=r.lonlat, run=r.run) for r in sys.runs)
    lift = replace(sys.lift, bottom=m(ref=sys.lift.bottom), top=m(ref=sys.lift.top))
    return nodes, runs, lift


def with_dependencies(*, proposals: list[Proposal], ids: set[str]) -> set[str]:
    """The given proposals and every proposal they build on, also through others: what is accepted with them.

    Args:
        proposals: The proposals.
        ids: The ids of some of them.
    """
    need = set(ids)
    grew = True
    while grew:
        more = {d for p in proposals if p.id in need for d in p.depends_on} - need
        grew = bool(more)
        need |= more
    return need


def with_dependants(*, proposals: list[Proposal], ids: set[str]) -> set[str]:
    """The given proposals and every proposal built on one of them, also through others: what goes with them.

    Args:
        proposals: The proposals.
        ids: The ids of some of them.
    """
    gone = set(ids)
    grew = True
    while grew:
        more = {p.id for p in proposals if p.id not in gone and gone & set(p.depends_on)}
        grew = bool(more)
        gone |= more
    return gone


def depends(*, ctx: Ctx, prop: Proposal) -> tuple[str, ...]:
    """The earlier proposals a proposal needs: those whose stations it uses, and those it reaches the network through.

    Beyond the station owners and their dependencies, others are dropped in groups, latest first, while it still
    reaches the network; a needed group is halved and retried, so graph builds grow with what is needed, not size.

    Args:
        ctx: The extension state.
        prop: The proposal, which reaches the network on every earlier proposal.

    Returns:
        The ids of the proposals it depends on, in admission order.
    """
    refs = node_refs(prop=prop)
    need = with_dependencies(proposals=ctx.proposals, ids={p.id for p in ctx.proposals if refs & set(p.nodes)})
    used = [p for p in ctx.proposals if p.id in need]
    alone = reaches_network(ctx=ctx, proposals=[*used, prop])
    if alone:
        return tuple(p.id for p in used)
    elif not alone:
        kept = list(ctx.proposals)
        groups = [[p.id for p in reversed(ctx.proposals) if p not in used]]  # a stack; its top is tried first
        while groups:
            left = {p.id for p in kept}
            group = [i for i in groups.pop() if i in left]
            kept = _dropped(ctx=ctx, prop=prop, used=used, kept=kept, at=(group, groups))
        return tuple(p.id for p in kept)
    else:
        assert_never(alone)


def _dropped(
    *, ctx: Ctx, prop: Proposal, used: list[Proposal], kept: list[Proposal], at: tuple[list[str], list[list[str]]]
) -> list[Proposal]:
    """The kept proposals after trying to drop one group: dropped where the proposal still reaches the network.

    A needed group of several is halved onto the stack, its later half on top; a needed single proposal stays.

    Args:
        ctx: The extension state.
        prop: The proposal whose dependencies are sought.
        used: The proposals it needs for their stations.
        kept: The proposals kept so far.
        at: The group tried, and the stack of groups still to try.
    """
    group, groups = at
    if not group:
        return kept
    elif group:
        gone = with_dependants(proposals=ctx.proposals, ids=set(group))
        trial = [p for p in kept if p.id not in gone]
        fits = all(u in trial for u in used) and reaches_network(ctx=ctx, proposals=[*trial, prop])
        if fits:
            return trial
        elif len(group) > 1:
            half = len(group) // 2
            groups += [group[half:], group[:half]]
            return kept
        elif len(group) == 1:
            return kept
        else:
            msg = "unreachable: a needed group holds one proposal or more"
            raise ValueError(msg)
    else:
        msg = "unreachable: a group holds proposals or none"
        raise ValueError(msg)


def _drafted(*, ctx: Ctx, sys: System) -> Proposal:
    """The system, of its final type, renamed into the next proposal, its dependencies not yet found."""
    pid = next_proposal_id(ctx=ctx)
    nodes, runs, lift = rename_system(sys=sys, pid=pid)
    return Proposal(id=pid, depends_on=(), nodes=nodes, runs=runs, lifts=(lift,), score=sys.score)


def leads(*, ctx: Ctx, sys: System) -> bool:
    """Whether the system's top leads somewhere on the proposals admitted before it (owner rule)."""
    prop = _drafted(ctx=ctx, sys=sys)
    model = working_model(base=ctx.model, proposals=[*ctx.proposals, prop])
    return ways_on(ctx=ctx, model=model, lift=model.lifts[lift_id(proposal_id=prop.id, k=0)]) >= LEADS_SOMEWHERE


def _passes(*, ctx: Ctx, sys: System) -> bool:
    """Whether the system passes the SCC gate on the proposals admitted before it."""
    return scc_gate(ctx=ctx, proposals=[*ctx.proposals, _drafted(ctx=ctx, sys=sys)])


def _proposal_of(*, ctx: Ctx, sys: System) -> Proposal:
    """The system, of its final type and through the SCC gate, renamed into the next proposal with its dependencies."""
    prop = _drafted(ctx=ctx, sys=sys)
    return replace(prop, depends_on=depends(ctx=ctx, prop=prop))


def gated(*, ctx: Ctx, net: Network, sys: System) -> System | None:
    """The system with the runs the SCC gate admits: all, else its own way down and each further one it admits.

    A further run that would join two networks or end off them is left out, as one whose line fails is: a system
    fails on its own run, its line or its lift whatever further runs it holds.

    Args:
        ctx: The extension state.
        net: The grown networks.
        sys: The system.

    Returns:
        The system itself when the gate admits it whole, else the system with the runs it admits, or None when it
        refuses its own way down.
    """
    kept = sys.runs[: sys.own]
    if _passes(ctx=ctx, sys=sys):
        return sys
    elif not (own_ok := _passes(ctx=ctx, sys=with_runs(ctx=ctx, net=net, sys=sys, runs=kept))):
        return None
    elif own_ok:
        return _with_passing(ctx=ctx, net=net, sys=sys, kept=kept)
    else:
        assert_never(own_ok)


def _with_passing(*, ctx: Ctx, net: Network, sys: System, kept: tuple[GenRun, ...]) -> System:
    """The system with its own way down and every further run the gate admits beside the ones kept before it."""
    for r in sys.runs[sys.own :]:
        passes = _passes(ctx=ctx, sys=with_runs(ctx=ctx, net=net, sys=sys, runs=(*kept, r)))
        if passes:
            kept = (*kept, r)
        elif not passes:
            pass  # a further run the gate refuses is left out
        else:
            assert_never(passes)
    return with_runs(ctx=ctx, net=net, sys=sys, runs=kept)


@dataclass(frozen=True, eq=False)
class _Admitting:
    """A round's admission: its networks, the cells its systems may newly serve and the typings."""

    net: Network  # the grown networks the round's systems were built on
    unserved: NDArray[np.bool_]  # per active cell: skiable and served by no run of the design
    memo: Typings  # the systems already built per type this round, extended in place


def room(*, ctx: Ctx) -> float:
    """The number of lifts real domains hold on the lasso's terrain that no run of the design served before.

    Real domains hold a learned number of lifts per area of their hull, every cell skiable or not, so the extension
    holds that many on the lasso's terrain it is to serve, measured alike, whatever the design already serves.

    Args:
        ctx: The extension state.

    Returns:
        The room, lifts.
    """
    fresh = int(np.count_nonzero(~ctx.served_before))
    return ctx.rules.commonness.lifts_per_km2 * fresh * cell_km2(pg=ctx.pg)


def in_room(*, ctx: Ctx, room_lifts: float) -> bool:
    """Whether one more generated lift brings the extension's lift count nearer the room than it is without it."""
    generated = sum(len(p.lifts) for p in ctx.proposals)
    return generated + 0.5 < room_lifts


def _ranked(*, ctx: Ctx, pending: list[System], adm: _Admitting) -> tuple[list[tuple[System, System]], list[System]]:
    """The round's systems that newly serve terrain, best first, each typed under the mix and rescored on it.

    Scores are linear in new terrain, so each is rescaled to the cells it newly serves; no lift type ranks before
    another. Equal keys keep their order (a stable sort).

    Args:
        ctx: The extension state.
        pending: The round's systems not yet admitted.
        adm: The round's admission.

    Returns:
        (system as pending, system as typed and rescored) best first, and every pending system that serves terrain.
    """
    extra = dict.fromkeys(GENERATABLE, 0)  # the round admits one system, so the mix counts the generated lifts alone
    counted = [(s, int(np.count_nonzero(s.near & adm.unserved))) for s in pending]
    serving = [(s, opens) for s, opens in counted if opens > 0]
    typed = [(s, opens, retyped(ctx=ctx, sys=s, extra=extra, memo=adm.memo)) for s, opens in serving]
    ranked = [
        (t.score * opens / t.opens, s, replace(t, score=t.score * opens / t.opens, opens=opens))
        for s, opens, t in typed
        if t is not None
    ]
    order = sorted(ranked, key=lambda x: -x[0])
    return [(origin, sys) for _, origin, sys in order], [s for s, _ in serving]


def _leading_first(*, ctx: Ctx, ranked: list[tuple[System, System]]) -> Iterator[tuple[System, System]]:
    """The ranked systems, those whose top leads somewhere first, each part in rank order.

    Lazy: a round admits its first system that passes, so whether a top leads is found only up to that one.

    Args:
        ctx: The extension state.
        ranked: (system as pending, system as typed and rescored), best first.
    """
    later: list[tuple[System, System]] = []
    for x in ranked:
        first = leads(ctx=ctx, sys=x[1])
        if first:
            yield x
        elif not first:
            later.append(x)
        else:
            assert_never(first)
    yield from later


def _best(*, ctx: Ctx, pending: list[System], adm: _Admitting) -> Proposal | None:
    """The best-scored system of the round that newly serves skiable cells and passes the SCC gate.

    A system whose top leads somewhere comes first (prune_dead_ends); one whose own run the SCC gate refuses waits for
    the next round, and one admitted only without some further runs is ranked again without them.

    Args:
        ctx: The extension state.
        pending: The round's systems not yet admitted.
        adm: The round's admission.

    Returns:
        The proposal of the system picked, or None when no system of the round passes.
    """
    ranked, left = _ranked(ctx=ctx, pending=pending, adm=adm)  # one no type admits waits for later
    for origin, sys in _leading_first(ctx=ctx, ranked=ranked):
        left.remove(origin)
        held = gated(ctx=ctx, net=adm.net, sys=sys)
        if held is None:
            continue
        elif held is sys:
            return _proposal_of(ctx=ctx, sys=sys)
        elif isinstance(held, System):
            return _best(ctx=ctx, pending=[*left, held], adm=adm)
        else:
            assert_never(held)
    return None


def admit(*, ctx: Ctx, net: Network, systems: list[System]) -> int:
    """Admit the round's best system, ranked by the score of the type it is built as; the room holds another lift.

    A round admits one system and the next plans on the networks it grows, so every admission is planned on all the
    earlier ones; the extension stops once the room is filled or a round admits none. Equal scores keep their order.

    Args:
        ctx: The extension state.
        net: The grown networks the systems were scored on.
        systems: The round's systems.

    Returns:
        The number of systems admitted, one or none.
    """
    adm = _Admitting(net=net, unserved=net.skiable & ~net.served, memo={})
    pick = _best(ctx=ctx, pending=list(systems), adm=adm)
    if pick is None:
        return 0
    elif isinstance(pick, Proposal):
        ctx.proposals.append(pick)
        ctx.n_generated[pick.lifts[0].geo.lift_type] += 1
        return 1
    else:
        assert_never(pick)


ROUND_TICKS = 1 << 20  # resolution of the rounds bar: round k spans [1 - 2^-k, 1 - 2^-(k+1)) of it
_ROUND_STEPS: Final = 3  # a round routes its own slopelines, then the further ones, then the crossings it merges


def round_tick(*, k: int, done: int, total: int) -> int:
    """The rounds bar position of candidate `done` of `total` in round k (k = 0 for the second round).

    Every round fills half of what remains, so the bar only moves forward and reaches its end when the loop stops.

    Args:
        k: The round, counted from the second one.
        done: The candidates evaluated so far.
        total: The round's candidates, positive.
    """
    lo = 1.0 - 0.5**k
    return min(int(ROUND_TICKS * (lo + (0.5 ** (k + 1)) * done / total)), ROUND_TICKS - 1)


@dataclass(frozen=True, eq=False)
class _Round:
    """One round's plan before routing: the grown network, its candidates and their slopelines."""

    model: Model
    net: Network
    cands: list[Candidate]
    traces: list[list[Trace]]
    placed: "tuple[Placed | None, ...]"  # per candidate, its system's placement once its own slopeline is routed
    report: Report


def _plan_round(*, ctx: Ctx, progress: Progress, first: bool, later: int) -> _Round | None:
    """Fields and candidates on the grown network.

    Args:
        ctx: The extension state.
        progress: The progress reporter.
        first: Whether this is the first round, which drives the fields and candidates bars.
        later: The round counted from the second one, for the rounds bar.

    Returns:
        The round's plan, or None when the grown network has no source cell or the room holds no further lift, so
        nothing of a round that cannot admit is routed.
    """
    design = grown_design(ctx=ctx, proposals=ctx.proposals)
    model = design.model

    def fields_done(*, done: int, total: int) -> None:
        if first:
            progress.advance(stage=Stage.FIELDS, done=done, total=total)
        elif not first:
            pass  # the other case leaves everything as it is
        else:
            assert_never(first)

    net = network(ctx=ctx, design=design, report=fields_done)
    if net is None or not in_room(ctx=ctx, room_lifts=room(ctx=ctx)):
        return None
    elif isinstance(net, Network):
        fields = net.fields
        cands = [c for (cls, pat), fld in fields.items() for c in candidates(ctx=ctx, fld=fld, pattern=pat, net=net)]
        traces = _traces(fields=fields, cands=cands)

        def report(*, done: int, total: int) -> None:
            if first:
                progress.advance(stage=Stage.CANDIDATES, done=done, total=total)
            elif not first:
                progress.advance(
                    stage=Stage.ROUNDS, done=round_tick(k=later, done=done, total=total), total=ROUND_TICKS
                )
            else:
                assert_never(first)

        return _Round(model=model, net=net, cands=cands, traces=traces, placed=(), report=report)
    else:
        assert_never(net)


def _with_further(*, ctx: Ctx, plan: _Round) -> _Round:
    """The round's slopelines with the further ones of every candidate a system can come of.

    A system fails on its own run, its line or its lift whatever further runs it would hold, so a candidate
    whose own routed run gives no system is offered none and no further slopeline is routed for it.

    Args:
        ctx: The extension state.
        plan: The round's plan, its own slopelines routed.
    """
    nodes = plan.net.node_cells
    traces: list[list[Trace]] = []
    placed: list[Placed | None] = []
    for cand, ts in zip(plan.cands, plan.traces, strict=True):
        run = route_trace(ctx=ctx, cells=ts[0][0], run_class=cand.run_class)
        at: Placed | None = None
        if run is not None:
            at = placed_system(ctx=ctx, model=plan.model, net=plan.net, run=run, pattern=cand.pattern)
        elif run is None:
            pass  # the other case leaves everything as it is
        else:
            assert_never(run)
        placed.append(at)
        if run is not None and at is not None:
            own = [run, *extra_runs(ctx=ctx, traces=ts, run=run)]
            traces.append([*ts, *_more_traces(ctx=ctx, nodes=nodes, cand=cand, before=ts, own=own)])
        elif run is None or at is None:
            traces.append(ts)
        else:
            msg = "unreachable: the candidate is placed with a run or not"
            raise ValueError(msg)
    return replace(plan, traces=traces, placed=tuple(placed))


def _third(*, report: Report, k: int) -> Report:
    """A report over the k-th of a round's three steps (own slopelines, further ones, crossings), a third of its bar."""

    def out(*, done: int, total: int) -> None:
        report(done=done + total * k, total=_ROUND_STEPS * total)

    return out


def _round_systems(*, ctx: Ctx, plan: _Round, missing: list[RouteJob]) -> list[System]:
    """The systems of the routed slopelines of every candidate, one run per piste.

    Args:
        ctx: The extension state.
        plan: The round's plan, its slopelines routed.
        missing: Collects the crossings the systems' runs need that are not routed yet.
    """
    routed = (
        (route_trace(ctx=ctx, cells=ts[0][0], run_class=cand.run_class), ts, at)
        for cand, ts, at in zip(plan.cands, plan.traces, plan.placed, strict=True)
    )
    built = (
        system_of(
            ctx=ctx,
            model=plan.model,
            net=plan.net,
            placed=at,
            further=(extra_runs(ctx=ctx, traces=ts, run=run), missing),
        )
        for run, ts, at in routed
        if run is not None and at is not None
    )
    return [s for s in built if s is not None]


def _admit_round(*, ctx: Ctx, plan: _Round) -> Generator[RouteBatch, list[F64 | None], int]:
    """Systems from the routed slopelines of every candidate, their crossings routed, then admission.

    Args:
        ctx: The extension state.
        plan: The round's plan, its slopelines routed.

    Returns:
        The number of systems admitted, one or none.
    """
    systems, _ = yield from with_crossings(
        ctx=ctx,
        make=lambda missing: _round_systems(ctx=ctx, plan=plan, missing=missing),
        report=_third(report=plan.report, k=2),
    )
    return admit(ctx=ctx, net=plan.net, systems=systems)


def ways_on(*, ctx: Ctx, model: Model, lift: Lift) -> int:
    """The ways a skier has from a lift's top.

    The top being a node of the design, every slope starting at a node the top is walked to and every station of
    another lift it is walked to, by the resort graph's walk rule; the lift's own slope counts.

    Args:
        ctx: The extension state.
        model: The grown model.
        lift: A lift of it.
    """
    top = model.nodes[lift.top]
    at_design = lift.top in ctx.model.nodes
    starts = [model.nodes[s.nodes[0]] for s in model.slopes.values()]
    stations = [model.nodes[n] for x in model.lifts.values() if x.id != lift.id for n in (x.bottom, x.top)]
    nodes: F64 = np.asarray([(n.lon, n.lat, n.z) for n in (*starts, *stations)], dtype=np.float64).reshape(-1, 3)
    walked = walks_from(
        station=np.asarray([top.lon, top.lat, top.z], dtype=np.float64),
        nodes=nodes,
        transfer=np.arange(len(starts) + len(stations)) >= len(starts),
        window=ctx.window,
        rules=ctx.rules,
    )
    return int(at_design) + int(np.count_nonzero(walked))


def node_refs(*, prop: Proposal) -> set[str]:
    """Every node a proposal's runs and lifts end at."""
    return {e for r in prop.runs for e in (r.start, r.end)} | {e for x in prop.lifts for e in (x.bottom, x.top)}


def _sizes(*, proposals: list[Proposal]) -> dict[str, tuple[int, int]]:
    """Each proposal's number of lifts and runs: removing lifts and runs is the only change a proposal undergoes."""
    return {p.id: (len(p.lifts), len(p.runs)) for p in proposals}


def _survivors(*, ctx: Ctx, before: dict[str, tuple[int, int]]) -> list[Proposal]:
    """The proposals left once lifts and runs went, their dependencies found anew where they may have changed.

    In admission order, each whose nodes remain and that passes the SCC gate on the survivors before it; one that goes
    hands on nodes later ones use. One intact with intact dependencies keeps its dependencies.

    Args:
        ctx: The extension state; its proposals become the survivors.
        before: Each proposal's number of lifts and runs before the removal.
    """
    candidates = list(ctx.proposals)
    ctx.proposals[:] = []
    known = set(ctx.model.nodes)
    whole: set[str] = set()  # the survivors that kept every lift and run
    for i in range(len(candidates)):
        p = candidates[i]  # by index: an earlier proposal that went may have handed it nodes
        held = node_refs(prop=p) <= known | set(p.nodes) and scc_gate(ctx=ctx, proposals=[*ctx.proposals, p])
        if not held:
            _hand_on(proposals=candidates, i=i)
            continue
        elif held:
            kept = before[p.id] == (len(p.lifts), len(p.runs))
            reuse = kept and set(p.depends_on) <= whole
            if reuse:
                ctx.proposals.append(p)
            elif not reuse:
                ctx.proposals.append(replace(p, depends_on=depends(ctx=ctx, prop=p)))
            else:
                assert_never(reuse)
            if kept:
                whole.add(p.id)
            elif not kept:
                pass  # the other case leaves everything as it is
            else:
                assert_never(kept)
            known |= set(p.nodes)
        else:
            assert_never(held)
    return ctx.proposals


def _hand_on(*, proposals: list[Proposal], i: int) -> None:
    """Hand the nodes of proposal i that later proposals use to the first of them that uses each.

    Args:
        proposals: The proposals in admission order, the later ones updated in place.
        i: The proposal that goes.
    """
    left = dict(proposals[i].nodes)
    for j in range(i + 1, len(proposals)):
        used = {n: v for n, v in left.items() if n in node_refs(prop=proposals[j])}
        proposals[j] = replace(proposals[j], nodes={**proposals[j].nodes, **used})
        left = {n: v for n, v in left.items() if n not in used}


def _without_lifts(*, proposals: list[Proposal], dead: dict[str, set[int]]) -> list[Proposal]:
    """The proposals with the dead lifts gone, and with them every run that starts at a dead lift's top.

    A proposal left with neither a lift nor a run hands the nodes later proposals use to the first of them, so a
    station another system was built on stays.

    Args:
        proposals: The proposals, in admission order.
        dead: Per proposal id, the indices of its dead lifts.

    Returns:
        The proposals, the emptied ones gone.
    """
    out: list[Proposal] = []
    for p in proposals:
        gone = {k for k in range(len(p.lifts)) if p.id in dead and k in dead[p.id]}
        tops = {p.lifts[k].top for k in gone}
        lifts = tuple(g for k, g in enumerate(p.lifts) if k not in gone)
        out.append(replace(p, lifts=lifts, runs=tuple(r for r in p.runs if r.start not in tops)))
    kept: list[Proposal] = []
    for i in range(len(out)):
        p = out[i]  # by index: an earlier emptied proposal may have handed it nodes
        if p.lifts or p.runs:
            kept.append(p)
        elif not (p.lifts or p.runs):
            _hand_on(proposals=out, i=i)
        else:
            msg = "unreachable: a proposal keeps lifts or runs or not"
            raise ValueError(msg)
    return kept


def prune_dead_ends(*, ctx: Ctx) -> bool:
    """Remove, until none is left, every generated lift whose top leads nowhere, with the runs from that top.

    A top leads somewhere with two ways on, or when a later system reaches the network through it. A station another
    system uses stays; a proposal that loses a node it uses or no longer reaches the network goes too.

    Args:
        ctx: The extension state; its proposals shrink.
    """
    removed = False
    while True:
        model = working_model(base=ctx.model, proposals=ctx.proposals)
        needed = {d for p in ctx.proposals for d in p.depends_on}
        # A system later systems reach the network through has a top that leads to them.
        lifts = [(p.id, k) for p in ctx.proposals if p.id not in needed for k in range(len(p.lifts))]
        ends = [
            (pid, k)
            for pid, k in lifts
            if ways_on(ctx=ctx, model=model, lift=model.lifts[lift_id(proposal_id=pid, k=k)]) < LEADS_SOMEWHERE
        ]
        dead = {pid: {k for q, k in ends if q == pid} for pid, _ in ends}
        if not dead:
            return removed
        elif dead:
            removed = True
            before = _sizes(proposals=ctx.proposals)
            ctx.proposals[:] = _without_lifts(proposals=ctx.proposals, dead=dead)
            _survivors(ctx=ctx, before=before)
        else:
            msg = "unreachable: a lift is dead or none is"
            raise ValueError(msg)


def build_loop(*, ctx: Ctx, progress: Progress) -> Routing:
    """Rounds re-plan on the grown network until no system serves as much new terrain per length as real lifts serve.

    The first round drives the fields and candidates bars, every later one moves the rounds bar (which jumps to its
    end on stopping). The slopelines of every candidate of a round are routed in one batch first.

    Args:
        ctx: The extension state.
        progress: The progress reporter.

    Yields:
        One batch of route jobs per round, answered with their paths in job order.
    """
    plan = _plan_round(ctx=ctx, progress=progress, first=True, later=0)
    later = 0
    while plan is not None:
        yield from route_all(
            ctx=ctx, traces=[t for ts in plan.traces for t in ts], report=_third(report=plan.report, k=0)
        )
        plan = _with_further(ctx=ctx, plan=plan)
        yield from route_all(
            ctx=ctx, traces=[t for ts in plan.traces for t in ts], report=_third(report=plan.report, k=1)
        )
        admitted = yield from _admit_round(ctx=ctx, plan=plan)
        if not admitted:
            break
        elif admitted:
            plan = _plan_round(ctx=ctx, progress=progress, first=False, later=later)
            later += 1
        else:
            msg = "unreachable: the round admitted systems or none"
            raise ValueError(msg)
    prune_dead_ends(ctx=ctx)
    progress.advance(stage=Stage.ROUNDS, done=ROUND_TICKS, total=ROUND_TICKS)


# --- accept and render ---------------------------------------------------------------------------------------------


def resolve(*, ref: str, mapping: dict[str, str]) -> str:
    """The design node id of a proposal-local or design node id.

    Args:
        ref: The node id.
        mapping: Proposal-local node ids to design node ids.
    """
    local = ":" in ref
    if local:
        return mapping[ref]
    elif not local:
        return ref
    else:
        assert_never(local)


def accept(
    *, model: Model, proposals: list[Proposal], ids: set[str], accepted: dict[str, str], window: DemWindow
) -> tuple[Model, dict[str, str]]:
    """Turn proposals into normal objects in admission order, each after every proposal it builds on.

    Every slope line a new node stands on is split there by it, as its admission judged it (`split_on_lines`).

    Args:
        model: The design.
        proposals: Every open proposal, each after the proposals it builds on.
        ids: The ids of the proposals to accept, with every open proposal they build on (`with_dependencies`).
        accepted: The mapping of earlier accepts.
        window: The loaded DEM window a new vertex stands on.

    Returns:
        The design with the proposals and the extended mapping.
    """
    done = {k.split(":", 1)[0] for k in accepted}
    mapping = dict(accepted)
    b = Builder.of(model=model)
    before = set(model.nodes)
    for p in (p for p in proposals if p.id in ids):
        on = set(p.depends_on) <= done
        if on:
            _build_proposal(b=b, p=p, mapping=mapping)
            done.add(p.id)
        elif not on:
            msg = f"unreachable: proposal {p.id} is built before {sorted(set(p.depends_on) - done)} it builds on"
            raise ValueError(msg)
        else:
            assert_never(on)
    built = b.done()
    return split_on_lines(model=built, nodes=sorted(set(built.nodes) - before), window=window), mapping


def _build_proposal(*, b: Builder, p: Proposal, mapping: dict[str, str]) -> None:
    """Add a proposal's nodes, runs and lifts to the design, mapping each of its ids to the design's."""
    for nid, n in p.nodes.items():
        mapping[nid] = b.new_node(lon=n.lon, lat=n.lat, z=n.z)
    for r in p.runs:
        sid = b.new_slope_id()
        start, end = resolve(ref=r.start, mapping=mapping), resolve(ref=r.end, mapping=mapping)
        b.slopes[sid] = gen_slope(sid=sid, run=r, start=start, end=end)
    for lift in p.lifts:
        lid = b.new_lift_id()
        bottom, top = resolve(ref=lift.bottom, mapping=mapping), resolve(ref=lift.top, mapping=mapping)
        b.lifts[lid] = gen_lift(lid=lid, lift=lift, bottom=bottom, top=top)
    mapping[f"{p.id}:accepted"] = p.id


def proposal_json(*, p: Proposal, builds_on: list[str], rules: Rules) -> dict[str, object]:
    """A proposal for the app: its slopes with class, geometry and width, and its lifts with type and line.

    Each lift is a straight cable between its stations: its pylons are laid out once it is accepted (owner rule).

    Args:
        p: The proposal.
        builds_on: Every open proposal it builds on, also through others: what its accept takes with it.
        rules: The planner parameters.
    """
    slopes = []
    for k, gr in enumerate(p.runs):
        m = gr.run.m
        w = run_widths(cross={"w": m.cross}, classes={"w": gr.run.label}, runs=rules.runs)["w"]
        slopes.append(
            {
                "id": slope_id(proposal_id=p.id, k=k),
                "class": gr.run.label.value,
                "coords": state.ll(a=np.column_stack((gr.lonlat, m.z))),
                "width": state.rounded(a=w, nd=1),
                "stats": {
                    "length": state.r(x=m.length, nd=0),
                    "drop": state.r(x=m.drop, nd=0),
                    "steep300": state.r(x=m.steep300, nd=1),
                },
            }
        )
    lifts = []
    for k, gl in enumerate(p.lifts):
        g = gl.geo
        notes, warnings = range_notes(geo=g, rules=rules)
        lifts.append(
            {
                "id": lift_id(proposal_id=p.id, k=k),
                "type": g.lift_type.value,
                "cable": state.ll(a=g.cable),
                "stats": {
                    "length": state.r(x=g.length, nd=0),
                    "rise": state.r(x=g.rise, nd=0),
                },
                "notes": notes,
                # A proposal lays out no pylons before it is accepted, so the missing-layout warning is not its own.
                "warnings": warnings,
            }
        )
    return {
        "id": p.id,
        "depends_on": builds_on,
        "slopes": slopes,
        "lifts": lifts,
        "ridden_down": p.ridden_down,
    }
