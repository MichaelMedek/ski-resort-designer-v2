# Copyright (c) 2026 Michael Medek
"""Automatic extension inside a lasso: candidate stations, gated runs, the lifts that serve them and the build loop.

Candidates come from the run fields. Everything generated lies strictly inside the lasso; a lift's capacity is
estimated from its type's carriers and never decides which system is proposed.
"""

from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from typing import TypeAliasType, TypeVar, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from skicore import state
from skicore.capacity import LiftCapacity, lift_capacity
from skicore.classify import classify
from skicore.constants import OPPOSITE_ANGLE_DEG, RESAMPLE_SKETCH_POINTS, SNAP_M
from skicore.derive import DeriveCache
from skicore.edits import snapped_measure
from skicore.errors import ContractError, Refusal
from skicore.fields import PlanGrid, RunField, run_field
from skicore.geo import (
    F64,
    LocalFrame,
    compass_sector,
    points_in_polygon,
    polyline_inside_polygon,
    segment_distances,
    segment_inside_polygon,
    segments_cross_many,
    side_by_side_opposite,
)
from skicore.graph import SkiGraph, build_graph, scc_labels
from skicore.kinds import (
    COMPASS_ORDER,
    EXTENSION_CLASSES,
    GENERATABLE,
    LiftOrigin,
    LiftType,
    Pattern,
    RefusalReason,
    RunClass,
    Stage,
)
from skicore.lifts import LiftGeometry, LiftLine, Lines, build, measure_lines, range_notes, typical_mask
from skicore.model import Builder, Lift, Model, Node, Slope
from skicore.polyline import mean_deviation, resample_n
from skicore.progress import Progress
from skicore.router import RoutedRun, admitted, class_path, finish_line, routed_run
from skicore.rules import Rules, count, generated_share
from skicore.terrain import DemWindow
from skicore.width import run_widths

T = TypeVar("T")

# Generated runs are blue, red or black: the terrain decides, and black includes expert terrain.
ADMITTED_LABELS = frozenset({RunClass.EASY, RunClass.INTERMEDIATE, RunClass.ADVANCED, RunClass.EXPERT})

# A router sketch needs a start and an end cell; a slopeline of fewer cells has no run.
_MIN_SKETCH_CELLS = 2

# The id prefix of a station a system creates, until admission renames it into its proposal.
_NEW_PREFIX = "new"

# Generated lifts are chairlifts and gondolas; an aerial tram serves only a line beyond both their extremes.
PREFERRED_TYPES: tuple[LiftType, ...] = (LiftType.CHAIRLIFT, LiftType.GONDOLA)
LAST_RESORT_TYPE = LiftType.AERIAL_TRAM
assert {*PREFERRED_TYPES, LAST_RESORT_TYPE} == set(GENERATABLE)
assert len(PREFERRED_TYPES) + 1 == len(GENERATABLE)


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
    """A generated lift between two nodes, with its layout and its capacity."""

    bottom: str
    top: str
    geo: LiftGeometry
    capacity: LiftCapacity


@dataclass(frozen=True, eq=False)
class Proposal:
    """One admitted system under its proposal id, with the proposals it builds on."""

    id: str
    depends_on: tuple[str, ...]
    nodes: dict[str, Node]  # proposal-local nodes
    runs: tuple[GenRun, ...]
    lifts: tuple[GenLift, ...]
    score: float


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


# A planning step that hands out route batches and receives each batch's paths, in job order.
Routing = Generator[RouteBatch, list[F64 | None], None]

# A slopeline: its plan cells in skiing order, and the class it is routed as.
Trace = tuple[NDArray[np.intp], RunClass]


@dataclass(frozen=True, eq=False)
class Candidate:
    """A candidate fresh station: a field peak of typicality for one pattern and class."""

    pattern: Pattern
    run_class: RunClass
    cell: int
    typicality: float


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
    anchors: frozenset[str]  # the nodes of every network with a node in the lasso when the extension started
    networks: tuple[frozenset[str], ...]  # every network of the design when the extension started, never joined


# --- the grown network -------------------------------------------------------------------------------------------


def slope_id(*, proposal_id: str, k: int) -> str:
    """The id of a proposal's k-th run in the grown model and in the app.

    Args:
        proposal_id: The proposal id.
        k: The run's index in the proposal.

    Returns:
        The slope id.
    """
    return f"{proposal_id}:s{k}"


def lift_id(*, proposal_id: str, k: int) -> str:
    """The id of a proposal's k-th lift in the grown model and in the app.

    Args:
        proposal_id: The proposal id.
        k: The lift's index in the proposal.

    Returns:
        The lift id.
    """
    return f"{proposal_id}:l{k}"


def gen_slope(*, sid: str, run: GenRun, start: str, end: str) -> Slope:
    """A generated run as a slope of the design: its one final line, drawn as its own sketch.

    Args:
        sid: The slope id.
        run: The generated run.
        start: The node id it starts at.
        end: The node id it ends at.

    Returns:
        The slope.
    """
    return Slope(
        id=sid,
        name=None,
        source=None,
        nodes=(start, end),
        breaks=(0, len(run.lonlat) - 1),
        coords=np.column_stack((run.lonlat, run.run.m.z)),
        sketch=run.lonlat,
        difficulty=None,
    )


def gen_lift(*, lid: str, lift: GenLift, bottom: str, top: str) -> Lift:
    """A generated lift as a placed lift of the design, its capacity derived from its type.

    Args:
        lid: The lift id.
        lift: The generated lift.
        bottom: The bottom station's node id.
        top: The top station's node id.

    Returns:
        The lift.
    """
    return Lift(
        id=lid,
        name=None,
        source=None,
        lift_type=lift.geo.lift_type,
        origin=LiftOrigin.PLACED,
        bottom=bottom,
        top=top,
        capacity=None,
        occupancy=None,
    )


def working_model(*, base: Model, proposals: list[Proposal]) -> Model:
    """The model with the admitted proposals applied under their proposal-local ids.

    Args:
        base: The design.
        proposals: The admitted proposals.

    Returns:
        The grown model.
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

    sources: NDArray[np.intp]  # active plan cells of the core's runs and lift stations
    dist_core: F64  # per active cell: distance to the core
    dist_infra: F64  # per active cell: distance to any infrastructure
    stations_xy: F64
    lift_segments: tuple[F64, F64]
    core_nodes: frozenset[str]


def design_networks(*, model: Model, window: DemWindow, rules: Rules) -> tuple[frozenset[str], ...]:
    """The networks of the design: every strongly connected component holding a whole lift, by its smallest node id.

    Args:
        model: The design.
        window: The loaded DEM window.
        rules: The planner parameters.

    Returns:
        The node ids of each network.
    """
    graph = build_graph(model=model, window=window, rules=rules)
    if graph.n_nodes == 0:
        return ()
    labels = scc_labels(graph=graph)
    ids = graph.node_ids[: graph.n_model]
    with_lift = {
        labels.item(graph.index(node_id=x.bottom))
        for x in model.lifts.values()
        if labels.item(graph.index(node_id=x.bottom)) == labels.item(graph.index(node_id=x.top))
    }
    nets = [frozenset(n for i, n in enumerate(ids) if labels.item(i) == lab) for lab in with_lift]
    return tuple(sorted(nets, key=min))


def lasso_networks(
    *, model: Model, networks: tuple[frozenset[str], ...], frame: LocalFrame, lasso_xy: F64
) -> frozenset[str]:
    """The nodes of every network the lasso touches: each network with at least one node inside the drawn polygon.

    Args:
        model: The design.
        networks: The design's networks.
        frame: The extension's local frame.
        lasso_xy: The drawn lasso polygon in the frame.

    Returns:
        The node ids of the touched networks.
    """
    ids = sorted(model.nodes)
    lonlats: list[F64] = [model.nodes[n].lonlat for n in ids]
    ll: F64 = np.asarray(lonlats, dtype=np.float64).reshape(-1, 2)
    inside = points_in_polygon(points_xy=frame.xy_of(lonlat=ll), polygon_xy=lasso_xy)  # the drawn polygon itself
    in_lasso = {n for i, n in enumerate(ids) if inside.item(i)}
    return frozenset(n for net in networks if net & in_lasso for n in net)


def grown_labels(*, ctx: Ctx, graph: SkiGraph, labels: NDArray[np.int32]) -> set[int]:
    """The SCC labels of the grown networks: every component that holds a node of a starting network.

    Args:
        ctx: The extension state.
        graph: The graph the labels belong to.
        labels: The component label of each graph node.

    Returns:
        The labels of the grown networks.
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
    centres: np.ndarray[tuple[int, int], np.dtype[np.float64]] = act.reshape(-1, 2)
    query: tuple[F64, NDArray[np.intp]] = cKDTree(pts).query(centres)
    return np.asarray(query[0])


def network(*, ctx: Ctx, model: Model) -> Network:
    """The grown networks on the planning grid (the strict gate: generated things join one of them).

    Args:
        ctx: The extension state.
        model: The grown model.

    Returns:
        The networks' sources, distances, stations and lift lines.
    """
    graph = build_graph(model=model, window=ctx.window, rules=ctx.rules)
    labels = scc_labels(graph=graph)
    grown = grown_labels(ctx=ctx, graph=graph, labels=labels)
    in_core = frozenset(n for i, n in enumerate(graph.node_ids[: graph.n_model]) if labels.item(i) in grown)
    core_pts: list[F64] = []
    infra: list[F64] = []
    for s in model.slopes.values():
        pts = ctx.frame.xy_of(lonlat=s.coords[:, :2])
        infra.append(pts)
        if s.nodes[0] in in_core and s.nodes[-1] in in_core:
            core_pts.append(pts)
    stations: list[F64] = []
    for lift in model.lifts.values():
        a, b = (ctx.frame.xy_of(lonlat=model.nodes[n].lonlat[None, :])[0, :] for n in (lift.bottom, lift.top))
        stations += [a, b]
        infra.append(np.vstack((a, b)))
        if lift.bottom in in_core and lift.top in in_core:
            core_pts.append(np.vstack((a, b)))
    core_xy: F64 = np.vstack([np.zeros((0, 2)), *core_pts])  # the empty block keeps a network without a core 2D
    cells: NDArray[np.intp] = ctx.pg.cells_of(xy=core_xy)
    act = ctx.pg.xy(cells=np.arange(ctx.pg.n))
    sources: NDArray[np.intp] = np.unique(cells[cells >= 0])
    stations_xy: F64 = np.asarray(stations, dtype=np.float64).reshape(-1, 2)
    return Network(
        sources=sources,
        dist_core=_distances_to(pts=core_xy, act=act),
        dist_infra=_distances_to(pts=np.vstack([np.zeros((0, 2)), *infra]), act=act),
        stations_xy=stations_xy,
        lift_segments=lift_segments(ctx=ctx, model=model),
        core_nodes=in_core,
    )


# --- candidates --------------------------------------------------------------------------------------------------


def aspect_weight(*, bearing: F64, rules: Rules) -> F64:
    """The learned aspect weight of each fall-line bearing, by its compass octant.

    Args:
        bearing: Compass bearings in degrees.
        rules: The planner parameters.

    Returns:
        The weight of each bearing.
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
        rho: F64 = np.where(cost > 0, (100.0 * drop / rules.runs[run_class].target) / cost, 0.0)
        return np.asarray(rho)


@dataclass(frozen=True, eq=False)
class _Slopelines:
    """The cells of a field whose slopeline reaches a source, with each slopeline's drop and realism."""

    cells: NDArray[np.intp]
    dz: F64
    rho: F64


def _typicality(*, ctx: Ctx, net: Network, lines: _Slopelines) -> F64:
    """min(drop, v_cap) * aspect * novelty term * min(rho, 1) of each slopeline.

    Args:
        ctx: The extension state.
        net: The grown networks.
        lines: The slopelines.

    Returns:
        The typicality of each slopeline.
    """
    cal, pg, rules = ctx.rules.calibration, ctx.pg, ctx.rules
    v_cap = rules.lifts[LiftType.CHAIRLIFT].vertical[1]
    nu: F64 = np.minimum(net.dist_infra[lines.cells], cal.ext_novelty_m)
    alpha = aspect_weight(bearing=pg.terrain.fall_bearing[pg.cy[lines.cells], pg.cx[lines.cells]], rules=rules)
    drop: F64 = np.minimum(lines.dz, v_cap)
    realism: F64 = np.minimum(lines.rho, 1.0)
    return drop * alpha * (cal.ext_typ_w0 + cal.ext_typ_w1 * nu / cal.ext_novelty_m) * realism


def _admissible(*, ctx: Ctx, fld: RunField, pattern: Pattern, net: Network, lines: _Slopelines) -> NDArray[np.bool_]:
    """The slopelines in the ring around the core with enough drop and realism and a buildable top station.

    Args:
        ctx: The extension state.
        fld: The run field.
        pattern: Whether the fresh station is a new top or a new valley station.
        net: The grown networks.
        lines: The slopelines.

    Returns:
        Whether each slopeline is admissible.
    """
    cal, pg, rules = ctx.rules.calibration, ctx.pg, ctx.rules
    cells = lines.cells
    if pattern == Pattern.NEW_TOP:
        top_cells: NDArray[np.intp] = cells
    elif pattern == Pattern.NEW_VALLEY:
        top_cells = fld.source[cells]
    else:
        assert_never(pattern)
    steep = pg.terrain.steepness[pg.cy[top_cells], pg.cx[top_cells]]
    slope_ok = steep <= max(rules.lifts[t].top_slope_max for t in GENERATABLE)
    elev_ok = pg.z(cells=top_cells) <= max(rules.lifts[t].top_elev_max for t in GENERATABLE)
    ring = (net.dist_core[cells] >= cal.ext_ring_min_m) & (net.dist_core[cells] <= cal.ext_ring_max_m)
    ok: NDArray[np.bool_] = (
        ring & (lines.dz >= cal.ext_drop_min_m) & (lines.rho >= cal.ext_realism_min) & slope_ok & elev_ok
    )
    return ok


def _peaks(*, ctx: Ctx, cells: NDArray[np.intp], typ: F64, ok: NDArray[np.bool_]) -> NDArray[np.intp]:
    """The admissible cells that are local typicality maxima within the suppression radius, best first.

    Args:
        ctx: The extension state.
        cells: The slopeline cells.
        typ: The typicality of each slopeline.
        ok: Whether each slopeline is admissible.

    Returns:
        Indices into `cells` of at most the learned number of peaks.
    """
    cal, pg = ctx.rules.calibration, ctx.pg
    grid_typ: F64 = np.full(pg.terrain.shape, -np.inf)
    grid_typ[pg.cy[cells[ok]], pg.cx[cells[ok]]] = typ[ok]
    rad = round(cal.ext_nms_m / pg.terrain.step)
    offsets: NDArray[np.intp] = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    yy, xx = offsets[0, :, :], offsets[1, :, :]
    r2: NDArray[np.intp] = xx**2 + yy**2
    footprint: NDArray[np.bool_] = r2 <= rad * rad
    local_max: F64 = maximum_filter(grid_typ, footprint=footprint)
    peak = (grid_typ == local_max) & np.isfinite(grid_typ)
    idx: NDArray[np.intp] = np.nonzero(peak[pg.cy[cells], pg.cx[cells]] & ok)[0]
    order: NDArray[np.intp] = np.argsort(-typ[idx], kind="stable")
    best: NDArray[np.intp] = idx[order]
    return best[: count(value=cal.ext_peaks)]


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
    dz = pg.z(cells=cells) - pg.z(cells=fld.source[cells])
    if pattern == Pattern.NEW_VALLEY:
        dz = -dz
    rho = realism_of(drop=dz, cost=fld.dist[cells], run_class=fld.run_class, rules=ctx.rules)
    lines = _Slopelines(cells=cells, dz=dz, rho=rho)
    typ = _typicality(ctx=ctx, net=net, lines=lines)
    ok = _admissible(ctx=ctx, fld=fld, pattern=pattern, net=net, lines=lines)
    idx = _peaks(ctx=ctx, cells=cells, typ=typ, ok=ok)
    return [
        Candidate(pattern=pattern, run_class=fld.run_class, cell=cells.item(i), typicality=typ.item(i))
        for i in (idx.item(j) for j in range(len(idx)))
    ]


# --- runs and systems ----------------------------------------------------------------------------------------------


def _band_share(*, steepness: F64, band: tuple[float, float]) -> float:
    """The share of a run's vertices whose steepness lies inside the class terrain band.

    Args:
        steepness: The steepness of each vertex.
        band: The (lowest, highest) steepness of the band.

    Returns:
        The share in [0, 1].
    """
    lo, hi = band
    return float(np.mean((steepness >= lo) & (steepness <= hi), dtype=np.float64))


def gate_run(*, ctx: Ctx, run: RoutedRun) -> bool:
    """The router's admission of the line itself, then length, sinuosity, terrain band, cross-slope, label and lasso.

    The admission (descent, uphill limit and steep300 cap of the class it was routed as) is checked on this very line,
    so a line whose ends moved after routing is held to the same contract as the router's own.

    Args:
        ctx: The extension state.
        run: The routed run.

    Returns:
        Whether the run passes every gate.
    """
    rr = ctx.rules.runs[run.routed_as]
    m = run.m
    on_band = _band_share(steepness=m.steepness, band=rr.terrain_band)
    return (
        admitted(m=m, run_class=run.routed_as, rules=ctx.rules)
        and run.label in ADMITTED_LABELS
        and m.length >= rr.min_length
        and m.sinuosity <= rr.max_sinuosity
        and on_band >= ctx.rules.calibration.ext_band_share
        and float(np.median(m.cross)) <= rr.cross_max  # no run that grades a steep traverse all along
        and polyline_inside_polygon(line_xy=m.xy, polygon_xy=ctx.lasso_xy)
    )


def snapped_run(*, ctx: Ctx, run: RoutedRun, start: Node, end: Node) -> GenRun | None:
    """The one emitter of a generated run: its ends snapped onto its nodes, then measured and gated on that line.

    Args:
        ctx: The extension state.
        run: The routed run, its ends near the nodes.
        start: The node the run starts at.
        end: The node the run ends at.

    Returns:
        The run on its final line, or None when that line meets unknown terrain or fails a run gate.
    """
    frame = ctx.frame
    lonlat = frame.lonlat_of(xy=run.xy)
    lonlat[0, :], lonlat[-1, :] = start.lonlat, end.lonlat
    m = snapped_measure(window=ctx.window, frame=frame, xy=frame.xy_of(lonlat=lonlat), rules=ctx.rules)
    if m is None:
        return None
    # The deviation compares the router's line with its sketch; it chose the class and is no measure of this line.
    final = RoutedRun(
        routed_as=run.routed_as,
        label=classify(steep300=m.steep300, rules=ctx.rules),
        xy=m.xy,
        m=m,
        deviation=run.deviation,
    )
    if not gate_run(ctx=ctx, run=final):
        return None
    return GenRun(start=start.id, end=end.id, lonlat=lonlat, run=final)


def _job(*, ctx: Ctx, cells: NDArray[np.intp], run_class: RunClass) -> RouteJob | None:
    """The route job of a slopeline, or None when it is settled already (a slopeline of one cell settles as None).

    Args:
        ctx: The extension state.
        cells: The slopeline's plan cells.
        run_class: The class it is routed as.

    Returns:
        The job, or None.
    """
    key = (run_class, cells.tobytes())
    if key in ctx.routed:
        return None
    xy = ctx.pg.xy(cells=cells)
    if len(xy) < _MIN_SKETCH_CELLS:
        ctx.routed[key] = None
        return None
    return RouteJob(key=key, sketch_xy=resample_n(xy=xy, n=RESAMPLE_SKETCH_POINTS), run_class=run_class)


def _settle(*, ctx: Ctx, job: RouteJob, path: F64 | None) -> None:
    """The routed run of a job's path, kept when it passes the run gates.

    Args:
        ctx: The extension state.
        job: The route job.
        path: The router's path, or None when the router found none.

    Raises:
        ContractError: The path no longer finishes on the terrain it was routed on.
    """
    run = None
    if path is not None:
        m = finish_line(window=ctx.window, frame=ctx.frame, path_xy=path, rules=ctx.rules)
        if m is None:
            msg = "a routed path no longer finishes on the same terrain"
            raise ContractError(msg)
        run = routed_run(m=m, run_class=job.run_class, sketch_xy=job.sketch_xy, rules=ctx.rules)
        if not gate_run(ctx=ctx, run=run):
            run = None
    ctx.routed[job.key] = run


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
    return ctx.routed[run_class, cells.tobytes()]


def route_all(*, ctx: Ctx, traces: list[Trace], report: Callable[[int, int], None]) -> Routing:
    """Settle every slopeline in one batch of distinct jobs, so they can be routed in parallel.

    `report(done, total)` follows the completed jobs; a batch with nothing to route is complete at once.

    Args:
        ctx: The extension state.
        traces: The slopelines with the class each is routed as.
        report: The progress callback.

    Yields:
        The one batch of route jobs, answered with their paths in job order.

    Raises:
        ContractError: The answer does not hold one path per job.
    """
    jobs: list[RouteJob] = []
    seen: set[tuple[RunClass, bytes]] = set()
    for cells, cls in traces:
        job = _job(ctx=ctx, cells=cells, run_class=cls)
        if job is not None and job.key not in seen:
            seen.add(job.key)
            jobs.append(job)
    if not jobs:
        report(1, 1)
        return

    def tick(done: int) -> None:
        report(done, len(jobs))

    paths = yield RouteBatch(frame=ctx.frame, jobs=tuple(jobs), tick=tick)
    if len(paths) != len(jobs):
        msg = f"{len(paths)} paths answer {len(jobs)} route jobs"
        raise ContractError(msg)
    for job, path in zip(jobs, paths, strict=True):
        _settle(ctx=ctx, job=job, path=path)


def _distances(*, points_xy: F64, xy: F64) -> F64:
    """The distance from a point to each of many points.

    Args:
        points_xy: The points, (n, 2).
        xy: The point (x, y).

    Returns:
        The (n,) distances.
    """
    diff = points_xy - xy
    d: F64 = np.hypot(diff[:, 0], diff[:, 1])
    return d


def _min_distance(*, points_xy: F64, xy: F64) -> float:
    """The distance from a point to the nearest of many points.

    Args:
        points_xy: The points, (n, 2), n > 0.
        xy: The point (x, y).

    Returns:
        The smallest distance.
    """
    return float(np.min(_distances(points_xy=points_xy, xy=xy)))


def _extreme_rules(*, rules: Rules) -> Rules:
    """The rules with every lift type's typical ranges widened to its extreme ones, station limits unchanged.

    Args:
        rules: The planner parameters.

    Returns:
        Rules whose typical mask is the extreme mask: one test of a type's ranges and station limits for both.
    """
    wide = {
        t: replace(lr, length=lr.extreme.length, inclination=lr.extreme.inclination, vertical=lr.extreme.vertical)
        for t, lr in rules.lifts.items()
    }
    return replace(rules, lifts=wide)


def preferred_masks(*, lines: Lines, rules: Rules) -> dict[LiftType, NDArray[np.bool_]]:
    """Per generatable type, which lines a generated lift of that type may serve.

    A chairlift or gondola may serve a line inside its extreme range whose stations keep its limits; an aerial tram
    only a line inside its typical range that neither a chairlift nor a gondola may serve.

    Args:
        lines: The measured lines.
        rules: The planner parameters.

    Returns:
        A boolean per line for each generatable type.
    """
    wide = _extreme_rules(rules=rules)
    out = {t: typical_mask(lines=lines, lift_type=t, rules=wide) for t in PREFERRED_TYPES}
    served: NDArray[np.bool_] = np.logical_or.reduce(tuple(out.values()))
    out[LAST_RESORT_TYPE] = typical_mask(lines=lines, lift_type=LAST_RESORT_TYPE, rules=rules) & ~served
    return {t: out[t] for t in GENERATABLE}


def preferred_types(*, ctx: Ctx, bottom_ll: F64, top_ll: F64) -> tuple[LiftType, ...]:
    """The types a generated lift on one line may be, best first: a cheap check, no pylon layout yet.

    The types of `preferred_masks`, those whose typical range holds the line first, each group in the order of
    GENERATABLE; the type mix and the score decide among them.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).

    Returns:
        The types, best first.
    """
    lines = measure_lines(
        window=ctx.window, frame=ctx.frame, bottom_ll=bottom_ll[None, :], top_ll=top_ll[None, :], rules=ctx.rules
    )
    masks = preferred_masks(lines=lines, rules=ctx.rules)
    ok = [t for t in GENERATABLE if bool(masks[t].item(0))]
    typical = {t: bool(typical_mask(lines=lines, lift_type=t, rules=ctx.rules).item(0)) for t in ok}
    return tuple(sorted(ok, key=lambda t: (not typical[t], GENERATABLE.index(t))))


def generated_lift(*, ctx: Ctx, bottom_ll: F64, top_ll: F64, lift_type: LiftType) -> LiftGeometry | None:
    """One generated lift of a type with its strict pylon layout.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
        lift_type: The lift type.

    Returns:
        The lift, or None when the line has no layout.
    """
    geo = build(
        line=LiftLine(a=bottom_ll, b=top_ll, lift_type=lift_type, origin=LiftOrigin.GENERATED),
        window=ctx.window,
        rules=ctx.rules,
    )
    if isinstance(geo, Refusal):
        return None
    elif isinstance(geo, LiftGeometry):
        return geo
    else:
        assert_never(geo)


def first_layout(*, ctx: Ctx, bottom_ll: F64, top_ll: F64, types: list[LiftType]) -> LiftGeometry | None:
    """The generated lift of the first of the types, in order, that has a strict pylon layout on the line.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
        types: The types to try, best first.

    Returns:
        The lift, or None when none of them has a layout.
    """
    for t in types:
        geo = generated_lift(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll, lift_type=t)
        if geo is not None:
            return geo
    return None


def joining_lift(*, ctx: Ctx, bottom_ll: F64, top_ll: F64, extra: dict[LiftType, int]) -> LiftGeometry | None:
    """A lift that joins two networks: of the preferred types of its line, the one admitted first.

    The type mix admits one first, else the first preferred type is taken, with a strict layout; `extra` counts the
    lifts already chosen in the same join, so the hops of one chain count each other in the mix.

    Args:
        ctx: The extension state.
        bottom_ll: The bottom station (lon, lat).
        top_ll: The top station (lon, lat).
        extra: The lifts already chosen in the same join, per type.

    Returns:
        The lift, or None when no preferred type has a layout.
    """
    fit = preferred_types(ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll)
    admitted = [t for t in fit if quota_ok(ctx=ctx, lift_type=t, fitting=fit, extra=extra)]
    return first_layout(
        ctx=ctx, bottom_ll=bottom_ll, top_ll=top_ll, types=[*admitted, *(t for t in fit if t not in admitted)]
    )


def lift_conflicts(*, ctx: Ctx, bottom: F64, top: F64, segs: tuple[F64, F64]) -> bool:
    """A new lift line crosses one of the lifts, or runs side by side with one closer than real lifts ever do.

    The side-by-side limit is the learned opposite-lift gap for a lift running against the line and the learned
    parallel-lift gap for one running the same way.

    Args:
        ctx: The extension state.
        bottom: The new line's bottom (x, y).
        top: The new line's top (x, y).
        segs: The existing lifts as (bottoms, tops).

    Returns:
        Whether the line conflicts.
    """
    if not len(segs[0]):
        return False
    if segments_cross_many(a0=bottom[None, :], a1=top[None, :], b0=segs[0], b1=segs[1]).any():
        return True
    cal = ctx.rules.calibration
    against = side_by_side_opposite(a0=bottom, a1=top, b0=segs[0], b1=segs[1], max_angle_deg=OPPOSITE_ANGLE_DEG)
    # A lift reversed runs against the line exactly when it runs with it; the distance ignores direction.
    along = side_by_side_opposite(a0=bottom, a1=top, b0=segs[1], b1=segs[0], max_angle_deg=OPPOSITE_ANGLE_DEG)
    dist = segment_distances(a0=bottom, a1=top, b0=segs[0], b1=segs[1])
    return bool(((against & (dist < cal.ext_opposite_gap_m)) | (along & (dist < cal.ext_parallel_gap_m))).any())


def nearest_ref(*, model: Model, frame: LocalFrame, xy: F64) -> str | None:
    """The node a station snaps onto.

    Args:
        model: The model whose nodes are searched.
        frame: The extension's local frame.
        xy: The station (x, y).

    Returns:
        The nearest node within the snap distance, or None.
    """
    if not model.nodes:
        return None
    ids = sorted(model.nodes)
    lonlats: list[F64] = [model.nodes[n].lonlat for n in ids]
    pts = frame.xy_of(lonlat=np.asarray(lonlats, dtype=np.float64))
    d = _distances(points_xy=pts, xy=xy)
    k = int(np.argmin(d))
    near = d.item(k) <= SNAP_M
    if near:
        return ids[k]
    elif not near:
        return None
    else:
        assert_never(near)


@dataclass(frozen=True, eq=False)
class System:
    """A lift with the generated runs it serves, scored, before admission."""

    fresh_xy: F64
    network_xy: F64
    nodes: dict[str, Node]
    runs: tuple[GenRun, ...]
    lift: GenLift
    score: float
    fitting: tuple[LiftType, ...]  # every lift type that fits this line, for the quota's fallback


def node_of(*, nodes: dict[str, Node], model: Model, ref: str) -> Node:
    """A node of a system or proposal itself, else of the model it builds on.

    Args:
        nodes: The system's or proposal's own nodes.
        model: The model it builds on.
        ref: The node id.

    Returns:
        The node.
    """
    own = ref in nodes
    if own:
        return nodes[ref]
    elif not own:
        return model.nodes[ref]
    else:
        assert_never(own)


def _node(*, nodes: dict[str, Node], model: Model, frame: LocalFrame, xy: F64, z: float) -> str:
    """The node a station snaps onto, or a new system-local node there.

    Args:
        nodes: The system's own nodes, extended in place.
        model: The grown model.
        frame: The extension's local frame.
        xy: The station (x, y).
        z: The station's terrain height.

    Returns:
        The node id.
    """
    ref = nearest_ref(model=model, frame=frame, xy=xy)
    if ref is not None:
        return ref
    nid = f"{_NEW_PREFIX}:n{len(nodes)}"
    ll = frame.lonlat_of(xy=xy[None, :])[0, :]
    nodes[nid] = Node(id=nid, lon=ll.item(0), lat=ll.item(1), z=z)
    return nid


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


def score(*, ctx: Ctx, net: Network, runs: list[GenRun], geo: LiftGeometry, fresh_xy: F64) -> float:
    """min(drop, v_cap) * skiable share * aspect * novelty term * type prior * blue bonus * runs / pylons.

    Args:
        ctx: The extension state.
        net: The grown networks.
        runs: The system's runs, the main run first.
        geo: The system's lift.
        fresh_xy: The fresh station (x, y).

    Returns:
        The system's score.
    """
    cal, rules = ctx.rules.calibration, ctx.rules
    main = runs[0].run
    m = main.m
    skiable = _band_share(steepness=m.steepness, band=rules.runs[main.routed_as].terrain_band)
    cell = ctx.pg.cells_of(xy=fresh_xy[None, :]).item(0)
    if cell >= 0:
        nu = float(min(net.dist_infra.item(cell), cal.ext_novelty_m))
    elif cell < 0:  # a station off the planning grid lies beyond the novelty cap of every infrastructure
        nu = cal.ext_novelty_m
    else:
        msg = f"unreachable: plan cell {cell}"
        raise ValueError(msg)
    aspect: list[float] = [_facing(fall_bearing=m.fall_bearing)]
    alpha = aspect_weight(bearing=np.asarray(aspect, dtype=np.float64), rules=rules).item(0)
    share = generated_share(rules=rules, lift_type=geo.lift_type)
    has_easy = any(r.run.label == RunClass.EASY for r in runs)
    if has_easy:
        blue = cal.ext_blue_bonus
    elif not has_easy:
        blue = 1.0
    else:
        assert_never(has_easy)
    v_cap = rules.lifts[geo.lift_type].vertical[1]  # the type's own typical vertical
    return float(
        min(abs(m.drop), v_cap)
        * skiable
        * alpha
        * (cal.ext_typ_w0 + cal.ext_typ_w1 * nu / cal.ext_novelty_m)
        * share
        * blue
        * (1.0 + cal.ext_score_runs * (len(runs) - 1))
        / (1.0 + cal.ext_score_pylons * geo.n_pylons)
    )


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

    Returns:
        (bottom, top).
    """
    if pattern == Pattern.NEW_TOP:
        return near, fresh
    elif pattern == Pattern.NEW_VALLEY:
        return fresh, near
    else:
        assert_never(pattern)


def _line_ok(*, ctx: Ctx, net: Network, ends: tuple[F64, F64], fresh_is_new: bool, pattern: Pattern) -> bool:
    """Inside the lasso, crossing no lift, and a new station far enough from every other station.

    A fresh end that snaps onto an existing node (a joining run arriving at the other resort) is no new station.

    Args:
        ctx: The extension state.
        net: The grown networks.
        ends: The (fresh, network) stations (x, y).
        fresh_is_new: Whether the fresh station is a new node.
        pattern: Whether the fresh station is a new top or a new valley station.

    Returns:
        Whether the lift line may be built.
    """
    fresh_xy, net_xy = ends
    sep = ctx.rules.calibration.ext_station_sep_m
    bottom, top = bottom_top(pattern=pattern, fresh=fresh_xy, near=net_xy)
    return (
        segment_inside_polygon(a=fresh_xy, b=net_xy, polygon_xy=ctx.lasso_xy)
        and not lift_conflicts(ctx=ctx, bottom=bottom, top=top, segs=net.lift_segments)
        and not (
            fresh_is_new and len(net.stations_xy) > 0 and _min_distance(points_xy=net.stations_xy, xy=fresh_xy) < sep
        )
    )


@dataclass(frozen=True, eq=False)
class _Stations:
    """The two stations of a system's lift: the fresh one and the one at the network."""

    pattern: Pattern
    fresh: str
    near: str


def _attach_runs(
    *, ctx: Ctx, model: Model, nodes: dict[str, Node], runs_in: list[RoutedRun], stations: _Stations
) -> list[GenRun] | None:
    """The main run joins the fresh and the network station; extra runs share the fresh one.

    Args:
        ctx: The extension state.
        model: The grown model.
        nodes: The system's own nodes, extended in place.
        runs_in: The routed runs, the main run first.
        stations: The lift's stations.

    Returns:
        The runs on their final lines, skipping extra runs that start and end at one node or fail on their final
        line; None when the main run fails on its final line.
    """
    frame = ctx.frame
    out: list[GenRun] = []
    for k, r in enumerate(runs_in):
        if k == 0:
            far = stations.near
        elif k > 0:
            _, (far_xy, far_z) = _ends(run=r, pattern=stations.pattern)
            far = _node(nodes=nodes, model=model, frame=frame, xy=far_xy, z=far_z)
        else:
            msg = f"unreachable: run index {k}"
            raise ValueError(msg)
        bottom, top = bottom_top(pattern=stations.pattern, fresh=stations.fresh, near=far)
        if top == bottom:
            continue
        gen = snapped_run(
            ctx=ctx,
            run=r,
            start=node_of(nodes=nodes, model=model, ref=top),
            end=node_of(nodes=nodes, model=model, ref=bottom),
        )
        if gen is not None:
            out.append(gen)
        elif k == 0:
            return None
    return out


def gen_widths(*, runs: tuple[GenRun, ...] | list[GenRun]) -> list[F64]:
    """Each generated run's per-vertex width, by the one width rule every slope of the design follows.

    Args:
        runs: The generated runs.

    Returns:
        The width per vertex of each run, in order.
    """
    keys = [str(k) for k in range(len(runs))]
    widths = run_widths(
        cross={key: r.run.m.cross for key, r in zip(keys, runs, strict=True)},
        classes={key: r.run.label for key, r in zip(keys, runs, strict=True)},
    )
    return [widths[key] for key in keys]


def generated_capacity(*, geo: LiftGeometry, rules: Rules) -> LiftCapacity:
    """A placed or generated lift's capacity: its type's median carrier in its type's carrier model.

    Args:
        geo: The lift's layout.
        rules: The planner parameters.

    Returns:
        The capacity it is shown with and keeps once accepted.
    """
    return lift_capacity(lift_type=geo.lift_type, capacity=None, occupancy=None, ride=geo.ride_time, rules=rules)


def systems_from_run(*, ctx: Ctx, model: Model, net: Network, runs: list[RoutedRun], pattern: Pattern) -> list[System]:
    """The gated run plus distinct runs at the same fresh station, with the lift that serves them.

    The layout of the first preferred type is built for the score; admission builds another fitting type only if the
    quota needs one.

    Args:
        ctx: The extension state.
        model: The grown model.
        net: The grown networks.
        runs: The main run first, then the extra runs at its fresh station.
        pattern: Whether the fresh station is a new top or a new valley station.

    Returns:
        The one system, or none when its line, lift or geometry fails.
    """
    nodes: dict[str, Node] = {}
    fresh, near = (
        _node(nodes=nodes, model=model, frame=ctx.frame, xy=xy, z=z) for xy, z in _ends(run=runs[0], pattern=pattern)
    )

    def lonlat(ref: str) -> F64:
        return node_of(nodes=nodes, model=model, ref=ref).lonlat

    # The stations are the nodes the run ends snap onto: every later check reads their final place.
    fresh_xy, net_xy = (ctx.frame.xy_of(lonlat=lonlat(ref)[None, :])[0, :] for ref in (fresh, near))
    if fresh == near or not _line_ok(
        ctx=ctx, net=net, ends=(fresh_xy, net_xy), fresh_is_new=fresh in nodes, pattern=pattern
    ):
        return []
    bottom, top = bottom_top(pattern=pattern, fresh=fresh, near=near)
    fit = preferred_types(ctx=ctx, bottom_ll=lonlat(bottom), top_ll=lonlat(top))
    geo = first_layout(ctx=ctx, bottom_ll=lonlat(bottom), top_ll=lonlat(top), types=list(fit))
    if geo is None:
        return []
    gen_runs = _attach_runs(
        ctx=ctx, model=model, nodes=nodes, runs_in=runs, stations=_Stations(pattern=pattern, fresh=fresh, near=near)
    )
    if gen_runs is None:
        return []
    return [
        System(
            fresh_xy=fresh_xy,
            network_xy=net_xy,
            nodes=nodes,
            runs=tuple(gen_runs),
            lift=GenLift(bottom=bottom, top=top, geo=geo, capacity=generated_capacity(geo=geo, rules=ctx.rules)),
            score=score(ctx=ctx, net=net, runs=gen_runs, geo=geo, fresh_xy=fresh_xy),
            fitting=fit,
        )
    ]


def _node_lonlat(*, ctx: Ctx, nodes: dict[str, Node], ref: str) -> F64:
    """A node of the system itself, of an admitted proposal, or of the design.

    Args:
        ctx: The extension state.
        nodes: The system's own nodes.
        ref: The node id.

    Returns:
        The node's (lon, lat).
    """
    if ref in nodes:
        return nodes[ref].lonlat
    for p in ctx.proposals:
        if ref in p.nodes:
            return p.nodes[ref].lonlat
    return ctx.model.nodes[ref].lonlat


# Each system built as each type, at most once per round.
Typings = TypeAliasType("Typings", dict[tuple[System, LiftType], System | None])


def _as_type(*, ctx: Ctx, net: Network, sys: System, lift_type: LiftType, memo: Typings) -> System | None:
    """The system built as one type and scored for it (the system itself for its own type), memoised.

    Args:
        ctx: The extension state.
        net: The grown networks the system was scored on.
        sys: The system.
        lift_type: The type to build.
        memo: The systems already built, extended in place.

    Returns:
        The system of that type, or None when the type has no layout on its line.
    """
    key = (sys, lift_type)
    if key in memo:
        return memo[key]
    out: System | None = sys
    if lift_type != sys.lift.geo.lift_type:
        ends = [_node_lonlat(ctx=ctx, nodes=sys.nodes, ref=r) for r in (sys.lift.bottom, sys.lift.top)]
        geo = generated_lift(ctx=ctx, bottom_ll=ends[0], top_ll=ends[1], lift_type=lift_type)
        out = None
        if geo is not None:
            out = replace(
                sys,
                lift=GenLift(
                    bottom=sys.lift.bottom,
                    top=sys.lift.top,
                    geo=geo,
                    capacity=generated_capacity(geo=geo, rules=ctx.rules),
                ),
                score=score(ctx=ctx, net=net, runs=list(sys.runs), geo=geo, fresh_xy=sys.fresh_xy),
            )
    memo[key] = out
    return out


def retyped(*, ctx: Ctx, net: Network, sys: System, extra: dict[LiftType, int], memo: Typings) -> System | None:
    """The system with the first fitting type the quota admits, its layout built and scored now.

    The score reads the type's prior, its typical vertical and its pylon count, so a new type is scored anew.

    Args:
        ctx: The extension state.
        net: The grown networks the system was scored on.
        sys: The system.
        extra: The lifts already admitted in this round, per type.
        memo: The systems already built per type this round, extended in place.

    Returns:
        The system, or None when no type is admitted or none has a layout.
    """
    for t in sys.fitting:
        if not quota_ok(ctx=ctx, lift_type=t, fitting=sys.fitting, extra=extra):
            continue
        typed = _as_type(ctx=ctx, net=net, sys=sys, lift_type=t, memo=memo)
        if typed is not None:
            return typed
    return None


def _traces(*, fields: dict[tuple[RunClass, Pattern], RunField], cand: Candidate) -> list[Trace]:
    """The candidate's own slopeline first, then those of the other classes from or to the same station.

    Args:
        fields: The run fields per class and pattern.
        cand: The candidate.

    Returns:
        The slopelines with the class each is routed as.
    """
    own = fields[cand.run_class, cand.pattern]
    out: list[Trace] = [(own.trace(cell=cand.cell), cand.run_class)]
    for cls in EXTENSION_CLASSES:
        fld = fields[cls, cand.pattern]
        if cls != cand.run_class and np.isfinite(fld.dist.item(cand.cell)) and fld.source.item(cand.cell) >= 0:
            out.append((fld.trace(cell=cand.cell), cls))
    return out


def extra_runs(*, ctx: Ctx, traces: list[Trace], run: RoutedRun) -> list[RoutedRun]:
    """Runs of the other classes from or to the same fresh station, kept when distinct and admitted.

    Args:
        ctx: The extension state.
        traces: The candidate's slopelines, its own first.
        run: The candidate's own routed run.

    Returns:
        The extra runs.
    """
    out: list[RoutedRun] = []
    for cells, cls in traces[1:]:
        r = route_trace(ctx=ctx, cells=cells, run_class=cls)
        if r is not None and all(
            mean_deviation(line_xy=r.xy, ref_xy=o.xy) > ctx.rules.calibration.ext_run_gap_m for o in [run, *out]
        ):
            out.append(r)
    return out


# --- admission -----------------------------------------------------------------------------------------------------


def quota_ok(*, ctx: Ctx, lift_type: LiftType, fitting: tuple[LiftType, ...], extra: dict[LiftType, int]) -> bool:
    """Whether the type mix admits the next generated lift as this type.

    The next of n generated lifts may be of a fitting type whose count then stays within half a lift of its learned
    share (rounding to the nearest lift); when no fitting type may, the most under-represented fitting one may while
    it stays within one lift, so the mix never strays beyond one lift of the learned shares.

    Args:
        ctx: The extension state.
        lift_type: The type asked for.
        fitting: Every type that fits the line.
        extra: The lifts already chosen in the same step, per type.

    Returns:
        Whether the type is admitted.
    """
    counts = {t: ctx.n_generated[t] + extra[t] for t in GENERATABLE}
    n = sum(counts.values()) + 1
    expected = {t: generated_share(rules=ctx.rules, lift_type=t) * n for t in GENERATABLE}
    within = {t for t in fitting if counts[t] + 1 <= expected[t] + 0.5}
    if within:
        return lift_type in within

    def deficit(t: LiftType) -> tuple[float, int]:
        return expected[t] - counts[t], -GENERATABLE.index(t)

    fallback = max(fitting, key=deficit)
    return lift_type == fallback and counts[lift_type] + 1 <= expected[lift_type] + 1.0  # never beyond one lift


def networks_kept(*, graph: SkiGraph, labels: NDArray[np.int32], networks: tuple[frozenset[str], ...]) -> bool:
    """Every network of the design lies whole in one component of the grown design, and no two share one.

    Adding objects can also remove a connection (a walk link a nearer piste replaces), so every member counts, not
    one node standing for its network.

    Args:
        graph: The grown design's graph.
        labels: The component label of each graph node.
        networks: The design's networks when the extension started.

    Returns:
        Whether each network keeps a component of its own.
    """
    members = np.asarray([graph.index(node_id=n) for net in networks for n in net], dtype=np.intp)
    owner = np.repeat(np.arange(len(networks), dtype=np.intp), [len(net) for net in networks])
    pairs = np.unique(np.column_stack((owner, labels[members])), axis=0)
    return pairs.shape[0] == len(networks) and np.unique(pairs[:, 1]).size == len(networks)


@dataclass(frozen=True, eq=False)
class _Grown:
    """The design with proposals applied, its graph and the component label of each graph node."""

    model: Model
    graph: SkiGraph
    labels: NDArray[np.int32]


def _grown(*, ctx: Ctx, proposals: list[Proposal]) -> _Grown:
    """The design with the proposals applied, with its graph and components.

    Args:
        ctx: The extension state.
        proposals: The proposals to apply.

    Returns:
        The grown design.
    """
    model = working_model(base=ctx.model, proposals=proposals)
    graph = build_graph(model=model, window=ctx.window, rules=ctx.rules)
    return _Grown(model=model, graph=graph, labels=scc_labels(graph=graph))


def _reached(*, ctx: Ctx, grown: _Grown, proposals: list[Proposal]) -> bool:
    """Every run and lift of the proposals has both ends in one component holding a starting network.

    Args:
        ctx: The extension state.
        grown: The design with the proposals applied.
        proposals: The proposals.

    Returns:
        Whether every one of them reaches the network.
    """
    graph, labels, model = grown.graph, grown.labels, grown.model
    held = grown_labels(ctx=ctx, graph=graph, labels=labels)

    def inside(n: str) -> bool:
        return labels.item(graph.index(node_id=n)) in held

    def same(u: str, v: str) -> bool:
        return labels.item(graph.index(node_id=u)) == labels.item(graph.index(node_id=v))

    for p in proposals:
        for k in range(len(p.runs)):
            s = model.slopes[slope_id(proposal_id=p.id, k=k)]
            if not (inside(s.nodes[0]) and same(s.nodes[0], s.nodes[-1])):
                return False
        for k in range(len(p.lifts)):
            lift = model.lifts[lift_id(proposal_id=p.id, k=k)]
            if not (inside(lift.bottom) and same(lift.bottom, lift.top)):
                return False
    return True


def scc_gate(*, ctx: Ctx, proposals: list[Proposal]) -> bool:
    """Every generated entity has both ends in one strongly connected component holding a starting network.

    Extend neither joins nor splits networks: each network of the design stays whole inside one component of the
    grown design and no component holds two of them, however they would meet (a shared station, a piste intersection
    or a hub link).

    Args:
        ctx: The extension state.
        proposals: The proposals to check together.

    Returns:
        Whether the gate holds.
    """
    grown = _grown(ctx=ctx, proposals=proposals)
    return networks_kept(graph=grown.graph, labels=grown.labels, networks=ctx.networks) and _reached(
        ctx=ctx, grown=grown, proposals=proposals
    )


def reaches_network(*, ctx: Ctx, proposals: list[Proposal]) -> bool:
    """Every run and lift of the proposals, applied together, has both ends in one component of a starting network.

    Args:
        ctx: The extension state.
        proposals: The proposals to apply together.

    Returns:
        Whether they all reach the network.
    """
    return _reached(ctx=ctx, grown=_grown(ctx=ctx, proposals=proposals), proposals=proposals)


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

    Returns:
        The renamed nodes, runs and lift.
    """

    def m(ref: str) -> str:
        new = ref.startswith(f"{_NEW_PREFIX}:")
        if new:
            return proposal_ref(pid=pid, ref=ref)
        elif not new:
            return ref
        else:
            assert_never(new)

    nodes = {m(k): Node(id=m(k), lon=v.lon, lat=v.lat, z=v.z) for k, v in sys.nodes.items()}
    runs = tuple(GenRun(start=m(r.start), end=m(r.end), lonlat=r.lonlat, run=r.run) for r in sys.runs)
    lift = GenLift(bottom=m(sys.lift.bottom), top=m(sys.lift.top), geo=sys.lift.geo, capacity=sys.lift.capacity)
    return nodes, runs, lift


def _closure(*, ctx: Ctx, ids: set[str]) -> list[Proposal]:
    """The earlier proposals of `ids` with every proposal they depend on, in admission order.

    Args:
        ctx: The extension state.
        ids: Ids of earlier proposals.

    Returns:
        The proposals accepted before any of them can be, and they themselves.
    """
    need = set(ids)
    for p in reversed(ctx.proposals):  # a proposal depends on earlier ones only
        if p.id in need:
            need |= set(p.depends_on)
    return [p for p in ctx.proposals if p.id in need]


def _without(*, ctx: Ctx, kept: list[Proposal], drop: str) -> list[Proposal]:
    """The kept proposals but `drop` and every proposal that depends on it.

    Args:
        ctx: The extension state.
        kept: Earlier proposals, closed under their dependencies.
        drop: The id of the proposal to leave out.

    Returns:
        The rest, closed under their dependencies again.
    """
    gone = {drop}
    for p in ctx.proposals:  # in admission order, so a dependency is decided before the proposals built on it
        if gone & set(p.depends_on):
            gone.add(p.id)
    return [p for p in kept if p.id not in gone]


def depends(*, ctx: Ctx, prop: Proposal) -> tuple[str, ...]:
    """The earlier proposals a proposal needs: those whose stations it uses, and those it reaches the network through.

    The proposals whose stations it uses, with their own dependencies, are needed; when it reaches the network on them
    alone, nothing else is. Otherwise further proposals are left out latest first while it still reaches the network,
    so each one kept is needed beside the others; how close another proposal's piste runs never matters.

    Args:
        ctx: The extension state.
        prop: The proposal, which reaches the network on every earlier proposal.

    Returns:
        The ids of the proposals it depends on, in admission order.
    """
    refs = {r.start for r in prop.runs} | {r.end for r in prop.runs}
    refs |= {x.bottom for x in prop.lifts} | {x.top for x in prop.lifts}
    used = _closure(ctx=ctx, ids={p.id for p in ctx.proposals if refs & set(p.nodes)})
    if reaches_network(ctx=ctx, proposals=[*used, prop]):
        return tuple(p.id for p in used)
    kept = list(ctx.proposals)
    for p in reversed(ctx.proposals):
        if p in used or p not in kept:
            continue
        trial = _without(ctx=ctx, kept=kept, drop=p.id)
        if all(u in trial for u in used) and reaches_network(ctx=ctx, proposals=[*trial, prop]):
            kept = trial
    return tuple(p.id for p in kept)


def _lift_xy(*, ctx: Ctx, systems: list[System]) -> tuple[F64, F64]:
    """The plane bottoms and tops of the systems' lifts.

    Args:
        ctx: The extension state.
        systems: The systems.

    Returns:
        The (bottoms, tops) in the frame.
    """
    bottom_ll: list[F64] = [s.lift.geo.bottom[:2] for s in systems]
    top_ll: list[F64] = [s.lift.geo.top[:2] for s in systems]
    bottoms: F64 = np.asarray(bottom_ll, dtype=np.float64).reshape(-1, 2)
    tops: F64 = np.asarray(top_ll, dtype=np.float64).reshape(-1, 2)
    return ctx.frame.xy_of(lonlat=bottoms), ctx.frame.xy_of(lonlat=tops)


def _clear_of(*, ctx: Ctx, sys: System, taken: list[System]) -> bool:
    """Whether the system keeps its spacing to, and its lift clear of, the systems already admitted this round.

    Args:
        ctx: The extension state.
        sys: The system.
        taken: The systems already admitted this round.

    Returns:
        Whether it may join this round.
    """
    cal = ctx.rules.calibration
    for t in taken:
        d = sys.fresh_xy - t.fresh_xy
        if float(np.hypot(d.item(0), d.item(1))) < cal.ext_system_spacing_m:
            return False
    bottoms, tops = _lift_xy(ctx=ctx, systems=[sys])
    return not lift_conflicts(ctx=ctx, bottom=bottoms[0, :], top=tops[0, :], segs=_lift_xy(ctx=ctx, systems=taken))


def _proposal_of(*, ctx: Ctx, sys: System) -> Proposal | None:
    """The system, of its final type, renamed into the next proposal.

    Args:
        ctx: The extension state.
        sys: The system.

    Returns:
        The proposal, or None when the SCC gate excludes it.
    """
    pid = next_proposal_id(ctx=ctx)
    nodes, runs, lift = rename_system(sys=sys, pid=pid)
    prop = Proposal(id=pid, depends_on=(), nodes=nodes, runs=runs, lifts=(lift,), score=sys.score)
    if not scc_gate(ctx=ctx, proposals=[*ctx.proposals, prop]):
        return None
    return replace(prop, depends_on=depends(ctx=ctx, prop=prop))


def _best(*, pending: list[System]) -> System:
    """The pending system of the highest score; of exactly equal scores the first one.

    Args:
        pending: The systems not yet decided, at least one.

    Returns:
        The system to decide next.
    """
    return max(pending, key=lambda s: s.score)


def admit(*, ctx: Ctx, net: Network, systems: list[System]) -> int:
    """Admit up to the round limit in score order, every system ranked by the score of the type it is built as.

    Each admission changes the type mix, so before every pick each pending system is typed and scored anew under the
    current quota; a system no type is admitted for waits, as a later admission may admit one. Of systems of exactly
    equal score the first one goes first.

    Args:
        ctx: The extension state.
        net: The grown networks the systems were scored on.
        systems: The round's systems.

    Returns:
        How many were admitted.
    """
    cal = ctx.rules.calibration
    memo: Typings = {}
    pending = list(systems)
    taken: list[System] = []
    extra = dict.fromkeys(GENERATABLE, 0)
    while len(taken) < count(value=cal.ext_per_round):
        typed = {s: retyped(ctx=ctx, net=net, sys=s, extra=extra, memo=memo) for s in pending}
        eligible = {t: s for s, t in typed.items() if t is not None}
        if not eligible:
            break
        best = _best(pending=list(eligible))
        pending.remove(eligible[best])
        if not _clear_of(ctx=ctx, sys=best, taken=taken):
            continue
        prop = _proposal_of(ctx=ctx, sys=best)
        if prop is None:
            continue
        ctx.proposals.append(prop)
        taken.append(best)
        extra[best.lift.geo.lift_type] += 1
    for t, k in extra.items():
        ctx.n_generated[t] += k
    return len(taken)


ROUND_TICKS = 1 << 20  # resolution of the rounds bar: round k spans [1 - 2^-k, 1 - 2^-(k+1)) of it


def round_tick(*, k: int, done: int, total: int) -> int:
    """The rounds bar position of candidate `done` of `total` in round k (k = 0 for the second round).

    Every round fills half of what remains, so the bar only moves forward and reaches its end when the loop stops.

    Args:
        k: The round, counted from the second one.
        done: The candidates evaluated so far.
        total: The round's candidates, positive.

    Returns:
        The bar position in ticks.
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
    report: Callable[[int, int], None]


def _plan_round(*, ctx: Ctx, progress: Progress, first: bool, later: int) -> _Round | None:
    """Fields and candidates on the grown network.

    Args:
        ctx: The extension state.
        progress: The progress reporter.
        first: Whether this is the first round, which drives the fields and candidates bars.
        later: The round counted from the second one, for the rounds bar.

    Returns:
        The round's plan, or None when the grown network has no source cell.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    net = network(ctx=ctx, model=model)
    if net.sources.size == 0:
        return None
    keys = [(c, p) for c in EXTENSION_CLASSES for p in (Pattern.NEW_TOP, Pattern.NEW_VALLEY)]
    fields: dict[tuple[RunClass, Pattern], RunField] = {}
    for i, (cls, pat) in enumerate(keys):
        fields[cls, pat] = run_field(pg=ctx.pg, sources=net.sources, run_class=cls, reverse=pat == Pattern.NEW_TOP)
        if first:
            progress.advance(stage=Stage.FIELDS, done=i + 1, total=len(keys))
    cands = [c for (cls, pat), fld in fields.items() for c in candidates(ctx=ctx, fld=fld, pattern=pat, net=net)]
    traces = [_traces(fields=fields, cand=c) for c in cands]

    def report(done: int, total: int) -> None:
        if first:
            progress.advance(stage=Stage.CANDIDATES, done=done, total=total)
        elif not first:
            progress.advance(stage=Stage.ROUNDS, done=round_tick(k=later, done=done, total=total), total=ROUND_TICKS)
        else:
            assert_never(first)

    return _Round(model=model, net=net, cands=cands, traces=traces, report=report)


def _admit_round(*, ctx: Ctx, plan: _Round) -> int:
    """Systems from the routed slopelines of every candidate, then admission.

    Args:
        ctx: The extension state.
        plan: The round's plan, its slopelines routed.

    Returns:
        How many systems were admitted.
    """
    systems: list[System] = []
    for cand, ts in zip(plan.cands, plan.traces, strict=True):
        run = route_trace(ctx=ctx, cells=ts[0][0], run_class=cand.run_class)
        if run is not None:
            more = extra_runs(ctx=ctx, traces=ts, run=run)
            systems += systems_from_run(
                ctx=ctx, model=plan.model, net=plan.net, runs=[run, *more], pattern=cand.pattern
            )
    return admit(ctx=ctx, net=plan.net, systems=systems)


def build_loop(*, ctx: Ctx, progress: Progress) -> Routing:
    """Rounds re-plan on the grown network until a round admits no system.

    The first round drives the fields and candidates bars, every later one moves the rounds bar (which jumps to its
    end on stopping). The slopelines of every candidate of a round are routed in one batch first.

    Args:
        ctx: The extension state.
        progress: The progress reporter.

    Yields:
        One batch of route jobs per round, answered with their paths in job order.
    """
    first, later = True, 0
    while True:
        plan = _plan_round(ctx=ctx, progress=progress, first=first, later=later)
        admitted = 0
        if plan is not None:
            yield from route_all(ctx=ctx, traces=[t for ts in plan.traces for t in ts], report=plan.report)
            admitted = _admit_round(ctx=ctx, plan=plan)
        if not admitted:
            break
        if not first:
            later += 1
        first = False
    progress.advance(stage=Stage.ROUNDS, done=ROUND_TICKS, total=ROUND_TICKS)


# --- accept and render ---------------------------------------------------------------------------------------------


def resolve(*, ref: str, mapping: dict[str, str]) -> str:
    """The design node id of a proposal-local or design node id.

    Args:
        ref: The node id.
        mapping: Proposal-local node ids to design node ids.

    Returns:
        The design node id.
    """
    local = ":" in ref
    if local:
        return mapping[ref]
    elif not local:
        return ref
    else:
        assert_never(local)


def accept(
    *, model: Model, proposals: list[Proposal], ids: list[str], accepted: dict[str, str]
) -> tuple[Model, dict[str, str]] | Refusal:
    """Turn proposals into normal objects; a proposal can only follow the proposals it depends on.

    Args:
        model: The design.
        proposals: Every current proposal.
        ids: The ids of the proposals to accept.
        accepted: The mapping of earlier accepts.

    Returns:
        The design with the proposals and the extended mapping, or a refusal when a dependency is missing.

    Raises:
        ContractError: An id names no proposal.
    """
    by_id = {p.id: p for p in proposals}
    unknown = set(ids) - set(by_id)
    if unknown:
        msg = f"unknown proposal ids {sorted(unknown)}"
        raise ContractError(msg)
    done = {k.split(":", 1)[0] for k in accepted}
    mapping = dict(accepted)
    b = Builder.of(model=model)
    order = [p.id for p in proposals if p.id in ids]
    for k, pid in enumerate(order):
        p = by_id[pid]
        if not set(p.depends_on) <= done | set(order[:k]):
            return Refusal(reason=RefusalReason.PROPOSAL_DEPENDS, detail={"proposal": pid})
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
        mapping[f"{pid}:accepted"] = pid
    return b.done(), mapping


def _pylons_json(*, pylons: F64) -> list[list[float]]:
    """A lift's pylons for JSON; a lift without pylons holds no rows to round.

    Args:
        pylons: The pylons, one row each.

    Returns:
        The rounded rows.
    """
    some = len(pylons) > 0
    if some:
        return state.ll(a=pylons)
    elif not some:
        return []
    else:
        assert_never(some)


def proposal_json(*, p: Proposal, rules: Rules) -> dict[str, object]:
    """A proposal for the app: its slopes with class, geometry and width, and its lifts with layout and capacity.

    Args:
        p: The proposal.
        rules: The planner parameters.

    Returns:
        The JSON-ready proposal.
    """
    slopes = []
    for k, gr in enumerate(p.runs):
        m = gr.run.m
        w = gen_widths(runs=(gr,))[0]
        slopes.append(
            {
                "id": slope_id(proposal_id=p.id, k=k),
                "class": gr.run.label.value,
                "coords": state.ll(a=np.column_stack((gr.lonlat, m.z))),
                "width": [state.r(x=w.item(i), nd=1) for i in range(len(w))],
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
                "pylons": _pylons_json(pylons=g.pylons),
                "stats": {
                    "length": state.r(x=g.length, nd=0),
                    "rise": state.r(x=g.rise, nd=0),
                    "n_pylons": g.n_pylons,
                    "capacity": state.r(x=gl.capacity.capacity, nd=0),
                    "cabin": gl.capacity.cabin,
                },
                "notes": notes,
                "warnings": warnings,
            }
        )
    return {"id": p.id, "depends_on": list(p.depends_on), "slopes": slopes, "lifts": lifts}
