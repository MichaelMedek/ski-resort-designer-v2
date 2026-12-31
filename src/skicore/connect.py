# Copyright (c) 2026 Michael Medek
"""Joining the networks inside the lasso into one by slopes.

A join is systems (a lift with its own run down) and runs alone that a skier crosses both ways, on a lattice of the
learned station separation, peaks and network nodes; the cheapest is built, a failing piece leaves the search, rerun.
"""

import heapq
import math
from collections.abc import Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, count, pairwise
from typing import Final, Protocol, TypeVar, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from skicore.commonness import line_log_commonness, log_type_posterior, types_by_posterior
from skicore.constants import (
    CONNECT_CHAIN_BATCHES,
    CONNECT_PAIRS_MAX,
    CONNECT_VERIFY_BATCHES,
    COORD_STEP_M,
    PLAN_ARRAY_BYTES,
    STEEP_LONG_M,
    STEEP_SHORT_M,
)
from skicore.derive import measure_slope, slope_class
from skicore.earthwork import graded_share
from skicore.errors import ContractError
from skicore.fields import PLAN_VALUES, RunField, bounded_slopelines, cells_near, local_maxima, run_field
from skicore.geo import (
    F64,
    Arr,
    bearing_of,
    compass_sector,
    memoized,
    pair_distance,
    points_in_polygon,
    polyline_inside_polygon,
)
from skicore.glide import AT_REST, can_glide, push_head
from skicore.graph import (
    EdgeKind,
    SkiGraph,
    adjacency,
    build_graph,
    scc_labels,
    skiable_labels,
    skiable_within,
)
from skicore.kinds import (
    COMPASS_ORDER,
    GENERATABLE,
    PLANNED_AS,
    RUN_CLASS_ORDER,
    TWO_WAY_JOIN,
    LiftOrigin,
    LiftType,
    Pattern,
    RunClass,
    Stage,
    StationRole,
)
from skicore.lifts import (
    LiftGeometry,
    LiftLine,
    Lines,
    Profiles,
    bottom_first,
    crest_top,
    line_measures,
    line_profiles,
    measure_lines,
    min_length,
    profile_steps,
)
from skicore.model import Model, Node
from skicore.patterns import is_black
from skicore.pistes import FrameGround, design_belts, run_belts, run_half, shared_pistes
from skicore.polyline import (
    cumulative_length,
    mean_deviation,
    points_at,
    points_to_polyline,
    resample,
    steepest_window,
)
from skicore.progress import Progress
from skicore.propose import (
    PREFERRED_TYPES,
    ROUND_TICKS,
    Ctx,
    GenLift,
    GenRun,
    Merging,
    Proposal,
    Report,
    RouteBatch,
    RouteJob,
    Routing,
    System,
    SystemStations,
    Trace,
    braid_of,
    depends,
    first_admitted,
    further_runs,
    grown_labels,
    grown_with,
    horizon,
    lift_conflicts,
    lift_segments,
    merged_runs,
    next_proposal_id,
    node_entry,
    node_of,
    node_refs,
    piste_gauge,
    preferred_masks,
    preferred_types,
    proposal_ref,
    ranked_lift,
    rename_system,
    round_tick,
    route_all,
    route_trace,
    sites_of,
    slopelines_below,
    snapped_run,
    straight_lift,
    typed_last,
    with_crossings,
    with_ways_back,
    working_model,
)
from skicore.route_plan import usable_at
from skicore.router import RoutedRun
from skicore.rules import Rules
from skicore.sites import site_feasible, site_log_commonness
from skicore.terrain import elevation
from skicore.walks import ground_climbs
from skicore.width import belt_half

_NONE = dict.fromkeys(GENERATABLE, 0)  # no lifts pending in the current step
MIN_NETWORKS: Final = 2  # a join needs two networks
_MIN_PATHS: Final = 2  # runs part at a station only where two ways leave it
_MERGE_PREFIX: Final = "chain:m"  # the join-local nodes where a run meets a run it braids with
_SECTORS = len(COMPASS_ORDER)  # the compass sectors around a station
_Design = tuple[Model, SkiGraph]  # a design grown with a join: its model and its resort graph


def components(*, ctx: Ctx, model: Model) -> list[set[str]]:
    """The networks to join, largest first.

    A network is a part a skier gets around by skiing and riding lifts up (never down) that holds a whole lift and a
    node inside the lasso; a part reachable only by riding a lift down is not one.

    Args:
        ctx: The extension context.
        model: The working model.

    Returns:
        The node sets of the networks, largest first.
    """
    graph = build_graph(model=model, window=ctx.window, rules=ctx.rules)
    labels = skiable_labels(graph=graph)
    grown = grown_labels(ctx=ctx, graph=graph, labels=labels)
    grown &= {
        int(labels.item(graph.index(node_id=x.bottom)))
        for x in model.lifts.values()
        if labels.item(graph.index(node_id=x.bottom)) == labels.item(graph.index(node_id=x.top))
    }
    ids = graph.node_ids[: graph.n_model]
    inside: Arr = points_in_polygon(points_xy=ctx.frame.xy_of(lonlat=model.lonlats(ids=ids)), polygon_xy=ctx.lasso_xy)
    in_lasso: list[int] = np.flatnonzero(inside).tolist()
    grown &= {int(labels.item(i)) for i in in_lasso}
    comps = [{n for i, n in enumerate(ids) if int(labels.item(i)) == lab} for lab in grown]
    return sorted(comps, key=lambda c: (-len(c), min(c)))


def _merged(*, graph: SkiGraph, labels: NDArray[np.int32], a: set[str], b: set[str]) -> bool:
    """Whether two node sets share a component of the given labels, the skiable ones or those within a class cap."""
    return bool(
        {int(labels.item(graph.index(node_id=n))) for n in a} & {int(labels.item(graph.index(node_id=n))) for n in b}
    )


def _to_proposal(*, ctx: Ctx, plan: "_Plan", built: "_Built") -> Proposal:
    """The systems of one join as one proposal, its lifts up only until the way-back check.

    The chain's stations keep one id across its systems and stay known as stations to the later joins; every other
    proposal-local node is renamed per system. Its dependencies are set where it is kept, as trials only test it.

    Args:
        ctx: The extension context.
        plan: The station graph; learns the chain's stations under their proposal ids.
        built: The chain's systems, bottom first, and its stations.
    """
    pid = next_proposal_id(ctx=ctx)
    systems, shared = built.systems, built.shared

    def keep(*, ref: str) -> str:
        local = ref in shared or ref in built.merges
        if local:
            return proposal_ref(pid=pid, ref=ref)
        elif not local:
            return ref
        else:
            assert_never(local)

    plan.stations.of.update({keep(ref=k): station for k, (station, _) in shared.items()})
    nodes = {keep(ref=k): Node(id=keep(ref=k), lon=v.lon, lat=v.lat, z=v.z) for k, v in _own_nodes(built=built).items()}
    runs: list[GenRun] = []
    lifts: list[GenLift] = []
    for k, sys in enumerate(systems):
        sys_nodes, sys_runs, sys_lift = rename_system(sys=sys, pid=f"{pid}:{k}")
        nodes.update(sys_nodes)
        runs += [GenRun(start=keep(ref=r.start), end=keep(ref=r.end), lonlat=r.lonlat, run=r.run) for r in sys_runs]
        final = typed_last(ctx=ctx, lift=sys_lift)
        lifts.append(replace(final, bottom=keep(ref=final.bottom), top=keep(ref=final.top)))
    runs += [GenRun(start=keep(ref=r.start), end=keep(ref=r.end), lonlat=r.lonlat, run=r.run) for r in built.slopes]
    return _used_nodes(
        prop=Proposal(id=pid, depends_on=(), nodes=nodes, runs=tuple(runs), lifts=tuple(lifts), score=0.0)
    )


def _own_nodes(*, built: "_Built") -> dict[str, Node]:
    """A join's new stations and merge nodes by id."""
    return {k: v for k, (_, v) in built.shared.items()} | built.merges


def _used_nodes(*, prop: Proposal) -> Proposal:
    """A join's proposal holding only the nodes its runs and lifts use: a node nothing reaches is no part of it."""
    used = node_refs(prop=prop)
    return replace(prop, nodes={k: v for k, v in prop.nodes.items() if k in used})


def ride_design_pistes(*, ctx: Ctx, proposals: list[Proposal]) -> list[Proposal]:
    """The chosen joins with every run that ends on or leaves a piste of the design beside it riding that piste there.

    Owner rule (one piste per run): a run of a join that, next to where it ends on a piste of the design or leaves it,
    stays within the distinct-run gap of it, the same way down, for longer than the short window, is no piste of its
    own there: it meets the piste where it first comes that close and leaves it where they part, riding it in between.
    The joins are chosen before, so this never changes which join wins; a piece the run gates refuse, or whose node on
    the piste lies beyond the lasso, leaves its run as it was.

    Args:
        ctx: The extension context: the design, the lasso, the terrain and the learned gap between distinct runs.
        proposals: The chosen joins.
    """
    # The pistes' lines as the merge met them, so a run's end on one lies exactly on its line.
    belts = design_belts(model=ctx.model, window=ctx.window, rules=ctx.rules, cache=ctx.cache, frame=ctx.frame)
    lines = [line for line, _ in belts]
    known = {**ctx.model.nodes, **{k: v for p in proposals for k, v in p.nodes.items()}}
    return [_riding(ctx=ctx, prop=p, at=(lines, known)) for p in proposals]


def _riding(*, ctx: Ctx, prop: Proposal, at: tuple[list[F64], dict[str, Node]]) -> Proposal:
    """One join with each of its runs cut where it comes beside a piste of the design it ends on or leaves."""
    lines, known = at
    nodes = dict(prop.nodes)
    runs = []
    for run in prop.runs:
        ended = _cut_beside(ctx=ctx, run=run, on=(lines, {**known, **nodes}), pid=prop.id, leaving=False)
        nodes.update(ended[1])
        left = _cut_beside(ctx=ctx, run=ended[0], on=(lines, {**known, **nodes}), pid=prop.id, leaving=True)
        nodes.update(left[1])
        runs.append(left[0])
    return replace(prop, nodes=nodes, runs=tuple(runs))


def _cut_beside(
    *, ctx: Ctx, run: GenRun, on: tuple[list[F64], dict[str, Node]], pid: str, leaving: bool
) -> tuple[GenRun, dict[str, Node]]:
    """A run cut where it comes beside a piste of the design it ends on, or where it parts from one it leaves.

    The cut lies at the first vertex of that stretch whose piece across to the piste the run gates admit, so the run
    meets the piste as soon as a skiable line allows.

    Args:
        ctx: The extension context.
        run: The run.
        on: The design's piste lines in the frame, and every node a run may end at.
        pid: The join's proposal id, which names the new node on the piste.
        leaving: Whether the run leaves the piste at its start, else joins it at its end.

    Returns:
        The run, cut where a piece holds, and the new node it starts or ends at there, if any.
    """
    lines, known = on
    xy = _along(xy=run.run.xy, back=leaving)  # the junction with the piste last
    found = _beside_stretch(ctx=ctx, xy=xy, lines=lines, back=leaving)
    if found is None:
        return run, {}
    elif isinstance(found, tuple):
        k, line = found
        ref = proposal_ref(pid=pid, ref=f"x:c{len(known)}")
        arc = cumulative_length(xy=xy)
        tried = (
            _cut_at(ctx=ctx, run=run, at=(j, line, ref), ends=known, leaving=leaving)
            for j in range(k, len(xy) - 1)
            if arc.item(-1) - arc.item(j) > STEEP_SHORT_M
        )
        return next((cut for cut in tried if cut is not None), (run, {}))
    else:
        assert_never(found)


def _along(*, xy: F64, back: bool) -> F64:
    """A line in skiing order, or from its end back to its start."""
    if back:
        return xy[::-1]
    elif not back:
        return xy
    else:
        assert_never(back)


def _beside_stretch(*, ctx: Ctx, xy: F64, lines: list[F64], back: bool) -> tuple[int, F64] | None:
    """Where a line ending on the interior of a piste first comes within the distinct-run gap of it before its end.

    Args:
        ctx: The extension context: the merge distance and the learned gap between distinct runs.
        xy: The line, ending where it meets the piste.
        lines: The design's piste lines in skiing order.
        back: Whether the line runs back up from a run's start, so the pistes are read back up too.

    Returns:
        The vertex of the stretch's first place along the line as given, and the piste's line read the same way; or
        None.
    """
    gap, merge = ctx.rules.calibration.ext_run_gap_m, ctx.rules.hubs.merge_m
    arc = cumulative_length(xy=xy)
    best: tuple[int, F64] | None = None
    for line in (_along(xy=x, back=back) for x in lines):
        d, s = points_to_polyline(points_xy=xy, line_xy=line)
        interior = merge < s.item(-1) < cumulative_length(xy=line).item(-1) - merge
        k = len(xy) - _close_tail(close=d <= gap)  # the first vertex of the trailing stretch within the gap
        first = min(k, len(xy) - 1)
        holds = bool(d.item(-1) <= COORD_STEP_M) and interior and k >= 1
        holds = holds and arc.item(-1) - arc.item(first) > STEEP_SHORT_M and s.item(-1) > s.item(first)
        sooner = holds and (best is None or k < best[0])  # the longest stretch beside any piste it ends on
        if sooner:
            best = (k, line)
        elif not sooner:
            pass  # no stretch beside this piste, or a shorter one than found
        else:
            assert_never(sooner)
    return best


def _close_tail(*, close: Arr) -> int:
    """How many vertices at the line's end lie within the gap."""
    apart = np.flatnonzero(~close[::-1])
    some = bool(apart.size)
    if some:
        return int(apart.item(0))
    elif not some:
        return len(close)
    else:
        assert_never(some)


def _foot_node(*, ctx: Ctx, xy: F64, ref: str) -> Node | None:
    """A new node of a join on a piste of the design, at a place in the frame; None beyond the lasso or the terrain."""
    ll = ctx.frame.lonlat_of(xy=xy[None, :])
    z = elevation(window=ctx.window, lon=ll[:, 0], lat=ll[:, 1])
    inside = bool(points_in_polygon(points_xy=xy[None, :], polygon_xy=ctx.lasso_xy).item(0))
    placed = inside and bool(np.isfinite(z).all())
    if placed:
        return Node(id=ref, lon=ll.item(0), lat=ll.item(1), z=z.item(0))
    elif not placed:
        return None
    else:
        assert_never(placed)


def _cut_at(
    *, ctx: Ctx, run: GenRun, at: tuple[int, F64, str], ends: dict[str, Node], leaving: bool
) -> tuple[GenRun, dict[str, Node]] | None:
    """A run cut at a vertex and led across to a new node at that vertex's foot on a piste, gated; else None.

    Args:
        ctx: The extension context.
        run: The run.
        at: The vertex, counted along the run read with its junction last, the piste's line read the same way, and
            the new node's id.
        ends: Every node the run may start or end at.
        leaving: Whether the piece starts at the node, else ends there.
    """
    j, line, ref = at
    xy = _along(xy=run.run.xy, back=leaving)
    _, s = points_to_polyline(points_xy=xy[j : j + 1], line_xy=line)
    foot = points_at(xy=line, arc=cumulative_length(xy=line), at=s)[0]
    node = _foot_node(ctx=ctx, xy=foot, ref=ref)
    if node is None:
        return None
    elif isinstance(node, Node):
        piece = _piece(
            ctx=ctx,
            run=run,
            line=_along(xy=np.vstack((xy[: j + 1], foot[None, :])), back=leaving),
            cut=(node, ends, leaving),
        )
        if piece is None:
            return None
        elif isinstance(piece, GenRun):
            return piece, {node.id: node}
        else:
            assert_never(piece)
    else:
        assert_never(node)


def _piece(*, ctx: Ctx, run: GenRun, line: F64, cut: tuple[Node, dict[str, Node], bool]) -> GenRun | None:
    """A run's piece on a line in skiing order, from or to the new node on a piste, gated as every generated run."""
    node, known, leaving = cut
    head = node_entry(ctx=ctx, node_id=run.start)
    if leaving:
        start, end = node, known[run.end]
    elif not leaving:
        start, end = known[run.start], node
    else:
        assert_never(leaving)
    return snapped_run(ctx=ctx, run=replace(run.run, xy=line), start=start, end=end, entry_head=head)


def _network_stations(*, model: Model, nodes: set[str]) -> set[str]:
    """A network's nodes and every lift bottom its slopes lead into, the places a join's lift may leave it from.

    Owner rule: a new lift of a join may start at a bottom station the network's slopes lead into even where nothing
    leads on from it, since its own ride carries the skier on.

    Args:
        model: The working model.
        nodes: The network's nodes.
    """
    reached = set(nodes)
    grown = True
    while grown:
        more = {n for x in model.slopes.values() for k, n in enumerate(x.nodes) if reached & set(x.nodes[:k])}
        grown = not more <= reached
        reached |= more
    return set(nodes) | (reached & {x.bottom for x in model.lifts.values()})


def _inside_nodes(*, ctx: Ctx, model: Model, nodes: set[str]) -> list[str]:
    """The node ids of a network inside the lasso polygon and on its planning cells, sorted."""
    ids = sorted(nodes)
    xy = ctx.frame.xy_of(lonlat=model.lonlats(ids=ids))
    cells: NDArray[np.intp] = ctx.pg.cells_of(xy=xy)
    kept: list[bool] = (points_in_polygon(points_xy=xy, polygon_xy=ctx.lasso_xy) & (cells >= 0)).tolist()
    return [n for n, k in zip(ids, kept, strict=True) if k]


@dataclass(frozen=True, eq=False)
class SystemEdges:
    """Candidate systems between stations: lift bottoms and tops (station indices) and the lifts that may serve them.

    `liftable` tells whether a generated lift of some type may serve a system at all; a system no lift serves still
    offers its run down. `preferred` tells whether a chairlift or a gondola may serve it; else only an aerial tram may.
    """

    low: NDArray[np.intp]
    high: NDArray[np.intp]
    liftable: NDArray[np.bool_]
    preferred: NDArray[np.bool_]
    rarity: F64  # -ln C of the type of highest posterior: how unusual a real lift of that type the line would be


# No systems at all: the leading part every set of systems is concatenated onto, so a lasso whose planning grid holds no
# station, too large to plan or thinner than one cell, has none rather than nothing to concatenate.
_NO_SYSTEMS: Final = SystemEdges(
    low=np.zeros(0, dtype=np.intp),
    high=np.zeros(0, dtype=np.intp),
    liftable=np.zeros(0, dtype=np.bool_),
    preferred=np.zeros(0, dtype=np.bool_),
    rarity=np.zeros(0, dtype=np.float64),
)


def _uphill_pairs(
    *, tree: cKDTree, xy: F64, z: F64, r: float
) -> Generator[tuple[NDArray[np.intp], NDArray[np.intp]], None, None]:
    """Every pair of stations within `r` of each other, from the lower to the higher one, in chunks.

    Each chunk is the pairs of a run of consecutive stations whose neighbour counts, with the plane coordinates of
    both stations of each pair, fit one planning array of the memory budget, so a lasso of any size is planned.

    Args:
        tree: The stations' plane coordinates.
        xy: The same coordinates, (n, 2).
        z: Station elevations, (n,).
        r: The largest pair distance.
    """
    per_pair = 2 * xy.shape[1]
    counts: NDArray[np.intp] = np.asarray(tree.query_ball_point(xy, r=r, return_length=True), dtype=np.intp)
    chunk = (np.cumsum(counts) * per_pair - 1) // PLAN_VALUES
    for c in np.unique(chunk).tolist():
        rows = np.flatnonzero(chunk == c)
        near = cKDTree(xy[rows]).sparse_distance_matrix(tree, max_distance=r, output_type="ndarray")
        a, b = rows[near["i"]], near["j"].astype(np.intp)
        later = b > a  # each pair once
        a, b = a[later], b[later]
        up, down = z[b] > z[a], z[a] > z[b]
        yield np.concatenate((a[up], b[down])), np.concatenate((b[up], a[down]))


def _profiles(*, ctx: Ctx, bottom_ll: F64, top_ll: F64) -> Profiles:
    """The profiles of every line, in chunks whose sampled profiles fit the memory budget.

    Args:
        ctx: The extension context.
        bottom_ll: Bottom stations (lon, lat), (m, 2).
        top_ll: Top stations (lon, lat), (m, 2).

    Returns:
        The overshoot, counter-descent and sag of each line.
    """
    samples = int(np.max(profile_steps(a=bottom_ll, b=top_ll, rules=ctx.rules), initial=0)) + 1
    per_chunk = max(PLAN_VALUES // samples, 1)
    chunks = np.array_split(np.arange(len(bottom_ll)), max(-(-len(bottom_ll) // per_chunk), 1))
    out = [line_profiles(window=ctx.window, bottom_ll=bottom_ll[c], top_ll=top_ll[c], rules=ctx.rules) for c in chunks]
    return Profiles(
        overshoot=np.concatenate([o.overshoot for o in out]),
        counter=np.concatenate([o.counter for o in out]),
        sag=np.concatenate([o.sag for o in out]),
    )


def _system_edges(*, ctx: Ctx, ll: F64, pairs: "MeasuredPairs", gliding: bool) -> SystemEdges:
    """Every station pair close enough for a lift whose run down could glide, which lift type may take its line.

    A pair's run needs only the glide rule's energy bound and is the lift's own run; lift lines are measured by the lift
    builder's own checks. Pairs whose run cannot glide serve only a two-way lift ridden down, kept apart.

    Args:
        ctx: The extension context.
        ll: Station positions (lon, lat).
        pairs: The lower and the higher station of every pair close enough for a lift, with their measured lines.
        gliding: Whether the pairs kept are those whose run could glide, or those whose run cannot.
    """
    lo, hi, lines = pairs
    glide = can_glide(drop=lines.rise, horizontal=lines.length, rules=ctx.rules) == gliding
    lo, hi = lo[glide], hi[glide]
    lines = _subset(lines=lines, mask=glide)
    liftable, preferred, rarity = _lift_fit(ctx=ctx, ll=ll, pairs=(lo, hi), lines=lines)
    return SystemEdges(low=lo, high=hi, liftable=liftable, preferred=preferred, rarity=rarity)


def _lift_fit(
    *, ctx: Ctx, ll: F64, pairs: tuple[NDArray[np.intp], NDArray[np.intp]], lines: Lines
) -> tuple[Arr, Arr, F64]:
    """Which pairs a generated lift may serve, whether a chairlift or gondola may, and the rarity of the line.

    The type rule (chairlift or gondola within p1-p99, an aerial tram only where both carry a p99 warning) and ground
    climbing as under real lifts decide the lift; other learned measures rank it by rarity, -ln C of its likeliest type.

    Args:
        ctx: The extension context.
        ll: Station positions (lon, lat).
        pairs: The lower and the higher station of every pair.
        lines: The pairs' measured lines.

    Returns:
        Per pair whether a lift may serve it, whether a preferred type may, and its rarity.
    """
    rules = ctx.rules
    lo, hi = pairs
    allowed = preferred_masks(lines=lines, rules=rules)
    some: Arr = np.logical_or.reduce(tuple(allowed.values()))
    prof = _profiles(ctx=ctx, bottom_ll=ll[lo[some]], top_ll=ll[hi[some]])
    serves = {
        t: allowed[t][some]
        & (prof.overshoot <= rules.lifts[t].overshoot_max)
        & (prof.counter <= rules.lifts[t].counter_max)
        for t in GENERATABLE
    }
    fit: Arr = np.logical_or.reduce(tuple(serves.values()))
    kept = _subset(lines=lines, mask=some)
    common = _fit_commonness(lines=kept, serves=serves, sag=prof.sag, fit=fit, rules=rules)
    at = np.flatnonzero(some)[fit]
    liftable = np.zeros(lo.size, dtype=np.bool_)
    liftable[at] = True
    preferred = np.zeros(lo.size, dtype=np.bool_)
    preferred[at] = np.logical_or.reduce(tuple(serves[t] for t in PREFERRED_TYPES))[fit]
    rarity = np.zeros(lo.size, dtype=np.float64)
    rarity[at] = -common
    return liftable, preferred, rarity


def _fit_commonness(*, lines: Lines, serves: dict[LiftType, Arr], sag: F64, fit: Arr, rules: Rules) -> F64:
    """The log commonness of each line a lift may serve, of its type of the highest posterior.

    Args:
        lines: The measured lines some type may serve.
        serves: Per type, which of them it serves under ground climbing.
        sag: Their profile sags.
        fit: Which of them a lift may serve.
        rules: The planner parameters.
    """
    best = _best_types(lines=lines, serves=serves, rules=rules)[fit]
    measures = line_measures(lines=_subset(lines=lines, mask=fit), sag=sag[fit])
    common = np.zeros(best.size, dtype=np.float64)
    for k, lift_type in enumerate(GENERATABLE):
        of = best == k
        common[of] = line_log_commonness(
            lift_type=lift_type, measures={m: v[of] for m, v in measures.items()}, rules=rules
        )
    return common


def _best_types(*, lines: Lines, serves: dict[LiftType, Arr], rules: Rules) -> NDArray[np.intp]:
    """Per line, the index in GENERATABLE of its type of the highest posterior among the types that serve it.

    The joint density is evaluated only where two or more types serve a line; a type that serves alone is its best.

    Args:
        lines: The measured lines.
        serves: Per type, which lines it serves.
        rules: The planner parameters.
    """
    contested = np.sum([serves[t] for t in GENERATABLE], axis=0) > 1
    post = np.full((len(GENERATABLE), lines.length.size), -np.inf)
    for k, t in enumerate(GENERATABLE):
        post[k, serves[t]] = 0.0
        ask = serves[t] & contested
        post[k, ask] = log_type_posterior(lift_type=t, length=lines.length[ask], vertical=lines.rise[ask], rules=rules)
    return np.asarray(np.argmax(post, axis=0), dtype=np.intp)


def _subset(*, lines: Lines, mask: Arr) -> Lines:
    """The measured lines a mask keeps."""
    return Lines(
        length=lines.length[mask],
        rise=lines.rise[mask],
        top_z=lines.top_z[mask],
        bottom_slope=lines.bottom_slope[mask],
        top_slope=lines.top_slope[mask],
    )


def _site_terms(*, ctx: Ctx, st: "Stations", role: StationRole) -> tuple[NDArray[np.bool_], F64]:
    """Per station whether a lift may end there in a role, and ln of how common its site is among real stations.

    A node of the networks always may and costs nothing; a new station only on ground real stations of that role stand
    on (*Station sites*), ranked by the same learned site commonness Extend ranks its stations by.

    Args:
        ctx: The extension context.
        st: The stations.
        role: The lift end.

    Returns:
        The mask and the log commonness, 0 at a node of the networks.
    """
    ok = np.ones(st.z.size, dtype=np.bool_)
    log_c = np.zeros(st.z.size, dtype=np.float64)
    new = np.setdiff1d(np.arange(st.z.size), np.asarray(sorted(st.of.values()), dtype=np.intp))
    sites = sites_of(ctx=ctx, lonlat=st.ll[new], z=st.z[new])
    feasible = site_feasible(sites=sites, role=role, rules=ctx.rules)
    ok[new] = feasible
    # Only a feasible site is wholly loaded, so its commonness is read there alone; elsewhere no lift ends.
    log_c[new[feasible]] = site_log_commonness(sites=sites.at(keep=feasible), role=role, rules=ctx.rules)
    return ok, log_c


# The lower and the higher station of each pair of a chunk, with the pair's measured line.
MeasuredPairs = tuple[NDArray[np.intp], NDArray[np.intp], Lines]


def measured_pairs(*, ctx: Ctx, st: "Stations", r: float) -> list[MeasuredPairs]:
    """Every chunk of station pairs within `r`, from the lower to the higher station, its lines measured once.

    Args:
        ctx: The extension context.
        st: The stations.
        r: The longest line a lift may serve.
    """
    return [
        (
            lo,
            hi,
            measure_lines(window=ctx.window, frame=ctx.frame, bottom_ll=st.ll[lo], top_ll=st.ll[hi], rules=ctx.rules),
        )
        for lo, hi in _uphill_pairs(tree=cKDTree(st.xy), xy=st.xy, z=st.z, r=r)
    ]


def _drifting(*, ctx: Ctx, measured: list[MeasuredPairs]) -> list[MeasuredPairs]:
    """Of measured pairs those whose run cannot glide, kept for the two-way lifts of the last resort."""
    out: list[MeasuredPairs] = []
    for lo, hi, lines in measured:
        drift = ~can_glide(drop=lines.rise, horizontal=lines.length, rules=ctx.rules)
        out.append((lo[drift], hi[drift], _subset(lines=lines, mask=drift)))
    return out


def systems_of(*, ctx: Ctx, st: "Stations", measured: list[MeasuredPairs], gliding: bool) -> SystemEdges:
    """The candidate systems of measured station pairs, in one set.

    Args:
        ctx: The extension context.
        st: The stations.
        measured: The pairs within the longest lift line, chunk by chunk, with their lines.
        gliding: Whether the systems are those whose run could glide, or the lines only a two-way lift may serve.
    """
    parts = [_NO_SYSTEMS, *(_system_edges(ctx=ctx, ll=st.ll, pairs=pairs, gliding=gliding) for pairs in measured)]
    low = np.concatenate([p.low for p in parts])
    high = np.concatenate([p.high for p in parts])
    (bottom_ok, bottom_c), (top_ok, top_c) = (
        _site_terms(ctx=ctx, st=st, role=role) for role in (StationRole.BOTTOM, StationRole.TOP)
    )
    return SystemEdges(
        low=low,
        high=high,
        liftable=np.concatenate([p.liftable for p in parts]) & bottom_ok[low] & top_ok[high],
        preferred=np.concatenate([p.preferred for p in parts]) & bottom_ok[low] & top_ok[high],
        # The line's rarity and its stations' sites, -ln C each: an unusual station site ranks a system down.
        rarity=np.concatenate([p.rarity for p in parts]) - bottom_c[low] - top_c[high],
    )


def _rarity_share(*, rarity: F64) -> F64:
    """Each system's rarity over the largest, in [0, 1]: the unit a search scales its rarity terms by.

    A rarity is -ln of a commonness, never negative, so the largest is 0 only where every system is as common as a
    system can be, and then no rarity term ranks any.
    """
    top = float(np.max(rarity, initial=0.0))
    if top > 0.0:
        return np.asarray(rarity / top, dtype=np.float64)
    elif top <= 0.0:  # never negative, so 0
        return np.zeros_like(rarity)
    else:
        msg = "unreachable: a rarity is -ln of a commonness, a number"
        raise ValueError(msg)


def _lift_arc_cost(*, share: F64, deficit: F64, arcs: float) -> F64:
    """A lift arc's cost: 1 per lift, its rarity share and run deficit within 1/(2 arcs^2) (*Connecting resorts*).

    Args:
        share: The rarity share of each lift's system.
        deficit: The deficit of each system's run, 0 for a two-way lift, which has no run of its own.
        arcs: 2n + 1 for n stations, more than the arcs of any join.
    """
    return np.asarray(1.0 + (share + deficit) / (2.0 * arcs**2), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class _Ranking:
    """Systems grouped by one of their stations and the compass sector between their stations, each group best first."""

    order: NDArray[np.intp]  # the systems, group after group, best first within a group
    key: NDArray[np.intp]  # the group of each entry of `order`


def _rankings(*, xy: F64, z: F64, edges: SystemEdges) -> tuple[_Ranking, _Ranking]:
    """Per top station and sector the systems from the lowest bottom up, per bottom station from the highest top down.

    Runs end as low and lifts reach as high as possible, but chairlift or gondola systems come before tram-only ones,
    and those before liftless ones, whose run alone stands in where no lift's does; ties keep the systems' order.

    Args:
        xy: Station plane coordinates.
        z: Station elevations.
        edges: The systems.
    """
    low, high = edges.low, edges.high
    d = xy[low] - xy[high]
    sector = compass_sector(bearing=bearing_of(dx=d[:, 0], dy=d[:, 1]))
    tram_only = ~edges.preferred
    no_lift = ~edges.liftable
    out: list[_Ranking] = []
    for station, height in ((high, z[low]), (low, -z[high])):
        order = np.lexsort((height, tram_only, no_lift, sector, station))
        out.append(_Ranking(order=order, key=station[order] * _SECTORS + sector[order]))
    return out[0], out[1]


def _view_ranks(*, rankings: tuple[_Ranking, _Ranking], gone: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Per system its best rank within its groups among the systems still in the search; a system out of it has none.

    In view at a depth are the first `depth` + 1 systems still in the search of every group: a system out of it
    exposes the next of its groups, so a shorter line stands in for an extreme one whose run or lift fails.

    Args:
        rankings: The groups, best first.
        gone: The systems out of the search.
    """
    rank = np.full(gone.size, np.iinfo(np.intp).max, dtype=np.intp)
    for r in rankings:
        alive = ~gone[r.order]
        key = r.key[alive]
        pos = np.arange(key.size)
        first = np.maximum.accumulate(np.where(np.diff(key, prepend=-1) != 0, pos, 0))
        at = r.order[alive]
        rank[at] = np.minimum(rank[at], pos - first)
    return rank


@dataclass(frozen=True, eq=False)
class _ByTop:
    """The systems of each top station, in system order."""

    order: NDArray[np.intp]  # the systems by their top, each top's in system order
    starts: NDArray[np.intp]  # where each station's systems start in `order`, one more entry than stations

    @classmethod
    def of(cls, *, high: NDArray[np.intp], stations: int) -> "_ByTop":
        """The systems of each top station of the given systems.

        Args:
            high: Each system's top station.
            stations: The station count.
        """
        order = np.argsort(high, kind="stable")
        return cls(order=order, starts=np.searchsorted(high[order], np.arange(stations + 1)))

    def systems(self, *, top: int) -> NDArray[np.intp]:
        """The systems the station is the top of, in system order."""
        return self.order[self.starts.item(top) : self.starts.item(top + 1)]


@dataclass(eq=False)
class _Plan:
    """The station graph of one lasso, built once and searched for every pair of networks.

    Distinct stations may share a routing cell: a network node is its own station wherever it lies. A system's run back
    down is routed when a searched chain first needs it, and kept.
    """

    edges: SystemEdges  # every candidate system
    visible: NDArray[np.bool_]  # the systems in view of the chain the current search found
    by_top: "_ByTop"  # the systems of each top station
    drifts: list[MeasuredPairs]  # the measured pairs whose run cannot glide, for the two-way lifts of the last resort
    segs: tuple[F64, F64]  # the design's lifts when the tool started, (bottoms, tops)
    traces: dict[tuple[int, RunClass], NDArray[np.intp] | None]  # (edge, class) -> slopeline, None when unskiable
    runs: dict[int, RoutedRun | None]  # verified edges: the run, or None when no admitted class passes the gates
    lift_checked: set[int]  # systems whose lift line went through the cheap checks
    liftless: set[int]  # of those, the ones whose lift fails them: their run alone may still serve
    rounds: int  # verifying rounds so far, for the progress bar
    batches: int  # route batches the slope-chain search handed out so far, within the search budget
    orders: dict[int, "SystemOrder"]  # the systems' order by system count; the transport lines extend it once
    two_way: bool  # whether a pair no chain of systems joins may be joined by two-way lifts, the last resort
    stations: "Stations"  # the stations the systems join; learns the chains' stations under their proposal ids
    transport: frozenset[int]  # the systems whose run cannot glide, added for the two-way lifts alone


def _lattice(*, ctx: Ctx) -> NDArray[np.intp]:
    """The lattice stations: every point of the lasso lies within half the station separation of one.

    Where the lattice holds more station pairs within the longest lift line than the hard time limit allows, the spacing
    is the station separation itself, so every point lies within it over the square root of two.

    Args:
        ctx: The extension context.
    """
    sep = ctx.rules.calibration.ext_station_sep_m
    fine = _strided(ctx=ctx, spacing=sep / float(np.sqrt(2.0)))
    tree = cKDTree(ctx.pg.xy(cells=fine))
    pairs = (int(tree.count_neighbors(tree, r=horizon(rules=ctx.rules))) - fine.size) // 2
    fits = pairs <= CONNECT_PAIRS_MAX
    if fits:
        return fine
    elif not fits:
        return _strided(ctx=ctx, spacing=sep)
    else:
        assert_never(fits)


def _strided(*, ctx: Ctx, spacing: float) -> NDArray[np.intp]:
    """The active planning cells of a square lattice of about the given spacing, m."""
    pg = ctx.pg
    stride = max(1, round(spacing / pg.terrain.step))
    cy: NDArray[np.intp] = pg.cy
    cx: NDArray[np.intp] = pg.cx
    return np.flatnonzero((cy % stride == 0) & (cx % stride == 0))


@dataclass(frozen=True, eq=False)
class Stations:
    """The stations of a lasso: lattice cells first, then every network node inside it, each its own station."""

    cells: NDArray[np.intp]  # each station's routing cell
    ll: F64  # positions (lon, lat)
    xy: F64  # plane positions
    z: F64  # elevations
    of: dict[str, int]  # network node -> its station


def _peaks(*, ctx: Ctx) -> NDArray[np.intp]:
    """The terrain's local maxima in the lasso: cells highest within the suppression radius, one per plateau.

    A peak is where a lift top climbs from every side and slopes leave in every direction.

    Args:
        ctx: The extension context.
    """
    pg = ctx.pg
    z: F64 = np.full(pg.terrain.shape, -np.inf)
    z[pg.cy, pg.cx] = pg.z(cells=np.arange(pg.n))
    rad = max(1, round(ctx.rules.calibration.ext_nms_m / pg.terrain.step))
    top = local_maxima(grid=z, radius=rad)
    return np.flatnonzero(top[pg.cy, pg.cx])


def stations(*, ctx: Ctx, model: Model, nets: list[set[str]]) -> Stations:
    """Every network node inside the lasso as its own station, and every lattice cell and peak no node lies on.

    Args:
        ctx: The extension context.
        model: The working model.
        nets: The networks to join.
    """
    pg = ctx.pg
    ids: list[str] = []
    for n in nets:
        ids += _inside_nodes(ctx=ctx, model=model, nodes=_network_stations(model=model, nodes=n))
    node_ll: F64 = model.lonlats(ids=ids)
    node_xy = ctx.frame.xy_of(lonlat=node_ll)
    node_cells = pg.cells_of(xy=node_xy)
    lattice = np.setdiff1d(np.union1d(_lattice(ctx=ctx), _peaks(ctx=ctx)), node_cells)
    lattice_xy = pg.xy(cells=lattice)
    return Stations(
        cells=np.concatenate((lattice, node_cells)),
        ll=np.vstack((ctx.frame.lonlat_of(xy=lattice_xy), node_ll)),
        xy=np.vstack((lattice_xy, node_xy)),
        z=np.concatenate((pg.z(cells=lattice), np.asarray([model.nodes[n].z for n in ids], dtype=np.float64))),
        of={n: lattice.size + k for k, n in enumerate(ids)},
    )


def _plan(*, ctx: Ctx, model: Model, nets: list[set[str]]) -> _Plan:
    """Stations and the systems a lift may serve between them, the strongest per direction in view.

    Args:
        ctx: The extension context.
        model: The working model.
        nets: The networks to join.
    """
    st = stations(ctx=ctx, model=model, nets=nets)
    measured = measured_pairs(ctx=ctx, st=st, r=horizon(rules=ctx.rules))
    edges = systems_of(ctx=ctx, st=st, measured=measured, gliding=True)
    no_lift: set[int] = set(np.flatnonzero(~edges.liftable).tolist())
    return _Plan(
        edges=edges,
        visible=np.zeros(edges.low.size, dtype=np.bool_),
        by_top=_ByTop.of(high=edges.high, stations=st.z.size),
        drifts=_drifting(ctx=ctx, measured=measured),
        segs=lift_segments(ctx=ctx, model=model),
        traces={},
        runs={},
        lift_checked=set(no_lift),
        liftless=no_lift,
        rounds=0,
        batches=0,
        orders={},
        two_way=False,
        stations=st,
        transport=frozenset(),
    )


def _trace_top(*, ctx: Ctx, plan: _Plan, edge: int, cls: RunClass) -> NDArray[np.intp] | None:
    """The cheapest slopelines of a class from a system's top down to its bottom and to its top's other bottoms in view.

    One bounded search from the top serves them all; only the slopelines are kept, and the system's own is returned.

    Args:
        ctx: The extension context.
        plan: The station graph; receives the slopelines.
        edge: The system.
        cls: The run class.

    Returns:
        The system's own slopeline from top to bottom, or None when the class cannot ski there.
    """
    top = int(plan.edges.high.item(edge))
    source = int(plan.stations.cells.item(top))
    near = plan.by_top.systems(top=top).tolist()
    edges = sorted({edge} | {k for k in near if plan.visible.item(k) and (k, cls) not in plan.traces})
    lows = plan.stations.cells[plan.edges.low[np.asarray(edges, dtype=np.intp)]]
    paths = bounded_slopelines(pg=ctx.pg, run_class=cls, source=source, targets=lows, searches=ctx.searches)
    for k, path in zip(edges, paths, strict=True):
        plan.traces[k, cls] = path
    return plan.traces[edge, cls]


def _trace(*, ctx: Ctx, plan: _Plan, edge: int, cls: RunClass) -> NDArray[np.intp] | None:
    """The cheapest slopeline of a class from a system's top cell down to its bottom cell.

    Args:
        ctx: The extension context.
        plan: The station graph.
        edge: The system.
        cls: The run class.

    Returns:
        The slopeline's cells from top to bottom, or None when the class cannot ski there.
    """
    return memoized(table=plan.traces, key=(edge, cls), make=lambda: _trace_top(ctx=ctx, plan=plan, edge=edge, cls=cls))


def _keeps_cap(*, ctx: Ctx, cells: NDArray[np.intp], cls: RunClass) -> bool:
    """Whether a slopeline keeps within its class's 300 m cap on the planning terrain.

    Args:
        ctx: The extension context.
        cells: The slopeline's cells.
        cls: The run class.
    """
    s_along = cumulative_length(xy=ctx.pg.xy(cells=cells))
    return steepest_window(s=s_along, z=ctx.pg.z(cells=cells), w=STEEP_LONG_M) <= ctx.rules.runs[cls].cap300


def _promising(*, ctx: Ctx, plan: _Plan, edge: int) -> list[tuple[RunClass, NDArray[np.intp]]]:
    """The most promising class a system's run can be routed as, with its slopeline; none when no class skis there.

    Blue and red come first and black only where neither skis there (owner rule: a skier crosses a join on blue and
    red, black only a further slope); of blue and red the easiest that keeps within its 300 m cap, else the hardest.

    Args:
        ctx: The extension context.
        plan: The station graph.
        edge: The system.

    Returns:
        The class with its slopeline, or nothing.
    """
    tiers = (
        [c for c in RUN_CLASS_ORDER if not is_black(run_class=c)],
        [c for c in RUN_CLASS_ORDER if is_black(run_class=c)],
    )
    return next((o for tier in tiers if (o := _promising_of(ctx=ctx, plan=plan, edge=edge, classes=tier))), [])


def _promising_of(
    *, ctx: Ctx, plan: _Plan, edge: int, classes: list[RunClass]
) -> list[tuple[RunClass, NDArray[np.intp]]]:
    """Of the given classes the easiest whose slopeline keeps within its 300 m cap, else the hardest that skis there.

    Where none keeps within its cap, the hardest has the loosest cap, so its run needs the least grading to keep it; the
    classes after the first that keeps within its cap are not traced.

    Args:
        ctx: The extension context.
        plan: The station graph.
        edge: The system.
        classes: The classes, easiest first.
    """
    traced = ((cls, t) for cls in classes if (t := _trace(ctx=ctx, plan=plan, edge=edge, cls=cls)) is not None)
    hardest: list[tuple[RunClass, NDArray[np.intp]]] = []
    for cls, t in traced:
        keeps = _keeps_cap(ctx=ctx, cells=t, cls=cls)
        if keeps:
            return [(cls, t)]
        elif not keeps:
            hardest = [(cls, t)]
        else:
            assert_never(keeps)
    return hardest


def _with_others(
    *, ctx: Ctx, plan: _Plan, edge: int, first: list[tuple[RunClass, NDArray[np.intp]]]
) -> list[tuple[RunClass, NDArray[np.intp]]]:
    """The classes a system's run is routed as: the most promising one, and where it failed every other in order.

    Args:
        ctx: The extension context.
        plan: The station graph.
        edge: The system.
        first: The most promising class, already routed.
    """
    passed = any(_system_run(ctx=ctx, plan=plan, edge=edge, trace=(c, t)) is not None for c, t in first)
    if passed:
        return first
    elif not passed:
        tried = {cls for cls, _ in first}
        traced = [(cls, _trace(ctx=ctx, plan=plan, edge=edge, cls=cls)) for cls in RUN_CLASS_ORDER if cls not in tried]
        return [*first, *((cls, t) for cls, t in traced if t is not None)]
    else:
        assert_never(passed)


def _verify(*, ctx: Ctx, plan: _Plan, edges: list[int], progress: Progress) -> Routing:
    """Route the runs of not yet verified systems.

    First each as its most promising class, in one batch; then the other classes of those that failed, in a second;
    a system keeps the first run that passes the gates.

    Args:
        ctx: The extension context.
        plan: The station graph.
        edges: The systems to verify.
        progress: The progress sink.
    """
    todo = [k for k in edges if k not in plan.runs]
    promising = {k: _promising(ctx=ctx, plan=plan, edge=k) for k in todo}

    # The number of verifying rounds is not known in advance: like the build rounds, each fills half of what remains
    # of the bar, its first batch the first half of that and its second batch the second.
    tick = _round_report(plan=plan, progress=progress)

    def first(*, done: int, total: int) -> None:
        tick(done=done, total=2 * total)

    def second(*, done: int, total: int) -> None:
        tick(done=total + done, total=2 * total)

    plan.batches += yield from route_all(
        ctx=ctx, traces=[(t, cls) for o in promising.values() for cls, t in o], report=first
    )
    # The other classes are traced only for the systems whose most promising run failed.
    options = {k: _with_others(ctx=ctx, plan=plan, edge=k, first=o) for k, o in promising.items()}
    rest = [(t, cls) for k, o in options.items() for cls, t in o[len(promising[k]) :]]
    plan.batches += yield from route_all(ctx=ctx, traces=rest, report=second)
    for k, o in options.items():
        plan.runs[k] = next((r for c, t in o if (r := _system_run(ctx=ctx, plan=plan, edge=k, trace=(c, t)))), None)


def _system_run(*, ctx: Ctx, plan: _Plan, edge: int, trace: tuple[RunClass, NDArray[np.intp]]) -> RoutedRun | None:
    """A system's routed run of a class where it passes the run gates on its final line, else None (*Run gates*).

    The router holds a route to the glide rule at the cruising head; the final line has its ends snapped onto the
    system's stations and is entered at rest at its lift's top, exactly as the join builds it.

    Args:
        ctx: The extension context.
        plan: The station graph.
        edge: The system.
        trace: The class and the slopeline the run was routed from.
    """
    cls, cells = trace
    run = ctx.routed[cls, cells.tobytes()]
    if run is None:
        return None
    elif isinstance(run, RoutedRun):
        return _passed(run=run, final=_own_run(ctx=ctx, plan=plan, k=edge, run=run, node_at={})[2])
    else:
        assert_never(run)


def _passed(*, run: RoutedRun, final: GenRun | None) -> RoutedRun | None:
    """The routed run where its final line passed the run gates."""
    if final is None:
        return None
    elif isinstance(final, GenRun):
        return run
    else:
        assert_never(final)


@dataclass(frozen=True, eq=False)
class Chain:
    """A join the search found: the lifts it rides up, the runs it skis alone, how deep it reaches, its cost."""

    systems: list[int]  # the systems whose lift is ridden, each with its own run
    slopes: list[int]  # the systems whose run alone is skied, their lift not built
    skied: list[int]  # the systems whose run is skied across, their lift built or not
    depth: int  # the rank within its groups up to which a system is in view of the chain
    cost: float
    visible: NDArray[np.bool_]  # the systems in view of the chain


@dataclass(frozen=True, eq=False)
class SystemOrder:
    """The systems of a plan by their station pair and ranked within their groups: what every search of it reads."""

    n: int  # the station count
    keys: NDArray[np.intp]  # each system's station pair low * n + high, ascending
    systems: NDArray[np.intp]  # the system of each key
    rankings: tuple[_Ranking, _Ranking]
    deepest: int  # the depth at which every system is in view

    @classmethod
    def of(cls, *, edges: SystemEdges, xy: F64, z: F64) -> "SystemOrder":
        """The order of the systems between stations at the given positions.

        Args:
            edges: The systems.
            xy: Station plane positions.
            z: Station elevations.
        """
        key = edges.low * z.size + edges.high
        systems = np.argsort(key, kind="stable")
        rankings = _rankings(xy=xy, z=z, edges=edges)
        sizes = [np.unique(r.key, return_counts=True)[1] for r in rankings]
        return cls(
            n=z.size,
            keys=key[systems],
            systems=systems,
            rankings=rankings,
            deepest=max(int(np.max(c, initial=1)) - 1 for c in sizes),
        )

    def _at(self, *, low: int, high: int) -> int:
        """Where a station pair's key stands among the keys, or would."""
        return int(np.searchsorted(self.keys, low * self.n + high))

    def holds(self, *, low: int, high: int) -> bool:
        """Whether a system runs from the one station up to the other."""
        at = self._at(low=low, high=high)
        return at < self.keys.size and int(self.keys.item(at)) == low * self.n + high

    def system(self, *, low: int, high: int) -> int:
        """The system from the one station up to the other, which exists."""
        return int(self.systems.item(self._at(low=low, high=high)))


@dataclass(eq=False)
class ChainSearch:
    """The cheapest joins of two station sets that hold no forbidden combination of lifts, cheapest first.

    A join goes up by lifts and down by runs; a lift costs 1, a black or unrouted run across 1/(2n + 1), rarity and
    glide deficit at most 1/(2n + 1)^2 each (n stations); forbidden sets split (Lawler 1972).
    """

    low: NDArray[np.intp]  # each system's bottom station
    high: NDArray[np.intp]  # each system's top station
    liftable: NDArray[np.bool_]  # whether a lift may serve each system; else only its run alone
    rarity: F64  # each system's rarity, -ln C
    deficit: F64  # each system's run's deficit 1 - exp(-push / noise) L / (L + L_e) once routed, before it 1
    hard: F64  # each system's run: 1 while black or not routed yet, 0 once routed blue or red
    starts: NDArray[np.intp]
    ends: NDArray[np.intp]
    order: "SystemOrder"  # the systems by station pair and ranked in their groups, shared by every search of a plan
    forbidden: list[frozenset[int]]  # combinations of lifts no join holds all of
    frontier: list[tuple[int, float, int, frozenset[int]]]  # (depth bound, cost bound, order, excluded systems)
    seen: set[frozenset[int]]  # every excluded set ever on the frontier
    banned: frozenset[int]  # the bans the bounds on the frontier hold for
    liftless: frozenset[int]  # the lifts out of the search the bounds hold for
    views: dict[bytes, NDArray[np.intp]]  # memo: the view ranks of the latest masks of systems out of the search
    masks: tuple[NDArray[np.bool_], NDArray[np.bool_]]  # `banned` and `liftless` as masks

    @classmethod
    def ordered(
        cls, *, edges: SystemEdges, order: "SystemOrder", between: tuple[NDArray[np.intp], NDArray[np.intp]]
    ) -> "ChainSearch":
        """A search over every join of a start station and an end station, on the systems' order of its plan.

        Args:
            edges: The systems.
            order: Their order, the same for every search of the plan.
            between: The start and the end stations.

        Returns:
            The search, nothing forbidden yet.
        """
        root: frozenset[int] = frozenset()
        return cls(
            low=edges.low,
            high=edges.high,
            liftable=edges.liftable,
            rarity=edges.rarity,
            deficit=np.ones(edges.low.size, dtype=np.float64),
            hard=np.ones(edges.low.size, dtype=np.float64),
            starts=between[0],
            ends=between[1],
            order=order,
            forbidden=[],
            frontier=[(0, 0.0, 0, root)],
            seen={root},
            banned=frozenset(),
            liftless=frozenset(),
            views={},
            masks=(np.zeros(edges.low.size, dtype=np.bool_), np.zeros(edges.low.size, dtype=np.bool_)),
        )

    def restart(self) -> None:
        """Every branch's bound back to 0: a cost may have fallen since the bounds were taken."""
        self.frontier = [(0, 0.0, order, excluded) for _, _, order, excluded in self.frontier]
        heapq.heapify(self.frontier)

    def _ranks(self, *, gone: NDArray[np.bool_]) -> NDArray[np.intp]:
        """The view ranks with the given systems out of the search; the searches of one join ask for the same again."""
        key = np.packbits(gone).tobytes()
        if key in self.views:
            self.views[key] = self.views.pop(key)  # the most recently asked for last
        elif key not in self.views:
            ranks = _view_ranks(rankings=self.order.rankings, gone=gone)
            held = sum(r.nbytes for r in self.views.values()) + ranks.nbytes
            while held > PLAN_ARRAY_BYTES and self.views:  # the least recently asked for give way
                held -= self.views.pop(next(iter(self.views))).nbytes
            self.views[key] = ranks
        else:
            msg = "unreachable: the view ranks are held or not"
            raise ValueError(msg)
        return self.views[key]

    def _arcs(self, *, path: list[int]) -> tuple[list[int], list[int]]:
        """The lifts ridden up and the runs skied down along a station path."""
        lifts: list[int] = []
        runs: list[int] = []
        for a, b in pairwise(path):
            upward = self.order.holds(low=a, high=b)
            if upward:
                lifts.append(self.order.system(low=a, high=b))
            elif not upward:
                runs.append(self.order.system(low=b, high=a))
            else:
                assert_never(upward)
        return lifts, runs

    @staticmethod
    def _one_way(
        *, mat: csr_array[np.float64, tuple[int, int]], src: NDArray[np.intp], dst: NDArray[np.intp]
    ) -> list[int] | None:
        """The cheapest station path from a source to a destination station on the weighted arcs."""
        dist, pred, _ = dijkstra(mat, directed=True, indices=src, min_only=True, return_predecessors=True)
        reach = dist[dst]
        reached = bool(np.isfinite(reach).any())
        if not reached:
            return None
        elif reached:
            path = [int(dst.item(int(np.argmin(reach))))]
            while pred.item(path[-1]) >= 0:
                path.append(int(pred.item(path[-1])))
            return path[::-1]
        else:
            assert_never(reached)

    def _both_ways(
        self, *, keep: NDArray[np.bool_], up: NDArray[np.bool_], order: list[tuple[NDArray[np.intp], NDArray[np.intp]]]
    ) -> Chain | None:
        """A join of one path each way in the order given; the lifts the first rode are free for the second."""
        # Only the systems kept carry arcs: their weights alone, in system order, give the same arcs as all of them.
        kept = np.flatnonzero(keep)
        lift_w, run_w, hard_w = self._weights(kept=kept)
        lifts: set[int] = set()
        runs: set[int] = set()
        for src, dst in order:
            free = np.isin(kept, np.asarray(sorted(lifts), dtype=np.intp))
            costs = np.where(free, run_w, lift_w)
            ends = (self.low[kept], self.high[kept])
            mat = _arc_matrix(n=self.order.n, ends=ends, up=up[kept], cost=(costs, run_w + hard_w))
            path = self._one_way(mat=mat, src=src, dst=dst)
            if path is None:
                return None
            elif isinstance(path, list):
                ridden, skied = self._arcs(path=path)
                lifts |= set(ridden)
                runs |= set(skied)
            else:
                assert_never(path)
        only = runs - lifts
        cost = sum(
            float(np.sum(w[np.searchsorted(kept, np.asarray(sorted(of), dtype=np.intp))]))
            for w, of in ((lift_w, lifts), (run_w, only), (hard_w, runs))
        )
        return Chain(systems=sorted(lifts), slopes=sorted(only), skied=sorted(runs), depth=0, cost=cost, visible=keep)

    def _weights(self, *, kept: NDArray[np.intp]) -> tuple[F64, F64, F64]:
        """The lift arc cost, the run arc cost and the black run term of each of the given systems."""
        # A join holds at most 2n arcs: 2n black runs across stay below one lift, and with every other term at most
        # 1/(2n + 1)^2 per arc, all of them together stay below one black run.
        arcs = 2.0 * float(self.order.n) + 1.0
        lift_w = _lift_arc_cost(share=_rarity_share(rarity=self.rarity)[kept], deficit=self.deficit[kept], arcs=arcs)
        return lift_w, (1.0 + self.deficit[kept]) / (2.0 * arcs**2), self.hard[kept] / arcs

    def _path(
        self,
        *,
        gone: NDArray[np.bool_],
        liftless: NDArray[np.bool_],
        ranks: tuple[NDArray[np.intp], NDArray[np.intp]],
        depth: int,
    ) -> Chain | None:
        """The cheapest join of the systems in view at a depth that avoids the systems out of the search.

        Both directions are tried first, and the cheaper union is the join.

        Args:
            gone: The systems out of the search.
            liftless: The systems whose lift is out of the search; their run alone may still be skied.
            ranks: The view ranks with the systems out of the search gone, and with those whose lift is out gone too.
            depth: The rank within its group up to which a system is in view.

        Returns:
            The join, or None when the systems in view join no start to an end both ways.
        """
        # A system whose lift is out exposes the next lift of its groups and keeps its own run where it is in view.
        runs_only = (ranks[0] <= depth) & liftless
        visible = (ranks[1] <= depth) | runs_only
        keep = visible & ~gone
        up = keep & ~liftless
        go, back = (self.starts, self.ends), (self.ends, self.starts)
        tried = [self._both_ways(keep=keep, up=up, order=o) for o in ([go, back], [back, go])]
        joins = [j for j in tried if j is not None]
        if not joins:
            return None
        elif joins:
            return replace(min(joins, key=lambda j: j.cost), depth=depth, visible=visible)
        else:
            msg = "unreachable: a direction joins or none does"
            raise ValueError(msg)

    def mask_of(self, *, systems: set[int] | frozenset[int]) -> NDArray[np.bool_]:
        """Per system whether it is one of the given ones; the sets hold many systems and a mask needs no order."""
        mask = np.zeros(self.low.size, dtype=np.bool_)
        mask[np.fromiter(systems, dtype=np.intp, count=len(systems))] = True
        return mask

    def cheapest_of(self, *, gone: NDArray[np.bool_], no_lift: NDArray[np.bool_]) -> Chain | None:
        """The cheapest join that avoids the systems gone, of lifts with their own runs first, at the least depth.

        The pairs no lift may serve come last: their runs alone join only where the systems a lift may serve leave
        no join at any depth, and such a join ranks after every other, one depth beyond the deepest.

        Args:
            gone: The systems taken out of the search.
            no_lift: The systems whose lift is taken out of the search.

        Returns:
            The join of a start and an end station, or None when none exists even with every system in view.
        """
        if self.low.size == 0 or self.starts.size == 0 or self.ends.size == 0:
            return None
        elif isinstance(found := self._least_depth(gone=gone | ~self.liftable, liftless=no_lift), Chain):
            return found
        elif (last := self._least_depth(gone=gone, liftless=no_lift)) is None:
            return None
        elif isinstance(last, Chain):
            return replace(last, depth=self.order.deepest + 1)
        else:
            assert_never(last)

    def _least_depth(self, *, gone: NDArray[np.bool_], liftless: NDArray[np.bool_]) -> Chain | None:
        """The cheapest join at the least depth that joins the stations at all.

        A deeper view holds every system of a shallower one, so whether a join exists only grows with the depth and
        the least depth is found by bisection between the strongest systems and every system.

        Args:
            gone: The systems out of the search.
            liftless: The systems whose lift is out of the search.

        Returns:
            The join, or None when none exists even with every system in view.
        """
        # The view ranks do not depend on the depth, so every depth the bisection tries reads them.
        ranks = (self._ranks(gone=gone), self._ranks(gone=gone | liftless))
        first = self._path(gone=gone, liftless=liftless, ranks=ranks, depth=0)
        if isinstance(first, Chain):
            return first
        elif (found := self._path(gone=gone, liftless=liftless, ranks=ranks, depth=self.order.deepest)) is None:
            return None
        elif isinstance(found, Chain):
            shallow, deep = 0, self.order.deepest  # no join at `shallow`, `found` at `deep`
            while deep - shallow > 1:
                mid = (shallow + deep) // 2
                at = self._path(gone=gone, liftless=liftless, ranks=ranks, depth=mid)
                if at is None:
                    shallow = mid
                elif isinstance(at, Chain):
                    found, deep = at, mid
                else:
                    assert_never(at)
            return found
        else:
            assert_never(found)

    def next(self, *, banned: set[int], liftless: set[int]) -> tuple[Chain, frozenset[int]] | None:
        """The cheapest join that avoids the banned systems and holds no forbidden combination, least depth first.

        A branch is dropped only when no join is left in view (bans only grow); growing bans may lower bounds, so all
        restart from 0, a stale one is raised, and the join found stays on the frontier until a ban or exclusion.

        Args:
            banned: Systems taken out of the search.
            liftless: Systems whose lift is taken out of the search.

        Returns:
            The join and the systems its branch excludes, or None when no join is left.
        """
        self._rebound(banned=banned, liftless=liftless)
        gone, no_lift = self.masks
        while self.frontier:
            depth, bound, order, excluded = heapq.heappop(self.frontier)
            found = self.cheapest_of(gone=gone, no_lift=no_lift | self.mask_of(systems=excluded))
            if found is None:
                continue
            elif (found.depth, found.cost) > (depth, bound):
                heapq.heappush(self.frontier, (found.depth, found.cost, order, excluded))
            elif (clash := next((f for f in self.forbidden if f <= set(found.systems)), None)) is None:
                heapq.heappush(self.frontier, (found.depth, found.cost, order, excluded))
                return found, excluded
            elif isinstance(clash, frozenset):
                for child in [c for c in (excluded | {k} for k in sorted(clash)) if c not in self.seen]:
                    self.seen.add(child)
                    heapq.heappush(self.frontier, (0, 0.0, len(self.seen), child))
            else:
                assert_never(clash)
        return None

    def _rebound(self, *, banned: set[int], liftless: set[int]) -> None:
        """Every bound back to 0 and the masks taken anew when the bans or the lifts out changed.

        Within one search the bans and the lifts out only grow, so a set of the same size as before is the same set,
        and only the systems new to it enter its mask.
        """
        changed = len(banned) != len(self.banned) or len(liftless) != len(self.liftless)
        if changed:
            self.restart()
            # The bans and the lifts out hold for every branch until they change: their masks once.
            self.masks = (
                self.masks[0] | self.mask_of(systems=banned - self.banned),
                self.masks[1] | self.mask_of(systems=liftless - self.liftless),
            )
            self.banned, self.liftless = frozenset(banned), frozenset(liftless)
        elif not changed:
            pass  # the bounds and masks still hold
        else:
            assert_never(changed)


def _arc_matrix(
    *, n: int, ends: tuple[NDArray[np.intp], NDArray[np.intp]], up: NDArray[np.bool_], cost: tuple[F64, F64]
) -> csr_array[np.float64, tuple[int, int]]:
    """The directed arcs of a search: up by a lift still in the search from its bottom, down by run from its top.

    Args:
        n: The number of stations.
        ends: Each system's bottom and top station.
        up: The systems whose lift is in the search.
        cost: Each system's lift arc cost and run arc cost.
    """
    (low, high), (lift_w, run_w) = ends, cost
    tail, head = np.concatenate((low[up], high)), np.concatenate((high[up], low))
    return csr_array((np.concatenate((lift_w[up], run_w)), (tail, head)), shape=(n, n))


def _station(*, plan: _Plan, k: int, node_at: dict[int, Node]) -> Node:
    """The node at station k: a node of the networks joined, or a new station on the terrain.

    Args:
        plan: The station graph.
        k: The station.
        node_at: The joined networks' nodes by station.
    """
    if k in node_at:
        return node_at[k]
    elif k not in node_at:
        lon, lat = plan.stations.ll[k, :].tolist()
        return Node(id=f"chain:s{k}", lon=lon, lat=lat, z=float(plan.stations.z.item(k)))
    else:
        msg = "unreachable: a station is a joined node or not"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class _Placed:
    """A system's lift line in the plane, with the system's edge."""

    edge: int
    bottom: F64
    top: F64


@dataclass(frozen=True, eq=False)
class _Hop:
    """One system of a chain before its lift is built: its stations, its run back down and its line."""

    bottom: Node
    top: Node
    run: GenRun
    line: _Placed


def _hop(*, ctx: Ctx, plan: _Plan, k: int, node_at: dict[int, Node]) -> _Hop | None:
    """A system's stations, its run snapped onto them and its line; none when the snapped run fails its gates.

    Args:
        ctx: The extension context.
        plan: The station graph.
        k: The system.
        node_at: The joined networks' nodes by station.

    Returns:
        The hop, or None.

    Raises:
        ContractError: The system has no verified run.
    """
    run = plan.runs[k]
    if run is None:
        msg = "a chain was built on a system whose run failed its gates"
        raise ContractError(msg)
    elif isinstance(run, RoutedRun):
        bottom, top, snapped = _own_run(ctx=ctx, plan=plan, k=k, run=run, node_at=node_at)
        return _hop_of(ctx=ctx, k=k, ends=(bottom, top), snapped=snapped)
    else:
        assert_never(run)


def _hop_of(*, ctx: Ctx, k: int, ends: tuple[Node, Node], snapped: GenRun | None) -> _Hop | None:
    """A system's hop from its stations and its run on its final line; none when that run failed its gates."""
    if snapped is None:
        return None
    elif isinstance(snapped, GenRun):
        bottom, top = ends
        pa, pb = (ctx.frame.xy_of(lonlat=n.lonlat[None, :])[0, :] for n in (bottom, top))
        return _Hop(bottom=bottom, top=top, run=snapped, line=_Placed(edge=k, bottom=pa, top=pb))
    else:
        assert_never(snapped)


def _own_run(
    *, ctx: Ctx, plan: _Plan, k: int, run: RoutedRun, node_at: dict[int, Node]
) -> tuple[Node, Node, GenRun | None]:
    """A system's stations and its routed run snapped onto them, entered at rest at its lift's top.

    Args:
        ctx: The extension context.
        plan: The station graph.
        k: The system.
        run: The system's routed run.
        node_at: The joined networks' nodes by station; a station without one stands at its own position.

    Returns:
        The bottom and the top station, and the run on its final line, None where that line fails the run gates.
    """
    bottom = _station(plan=plan, k=int(plan.edges.low.item(k)), node_at=node_at)
    top = _station(plan=plan, k=int(plan.edges.high.item(k)), node_at=node_at)
    return bottom, top, snapped_run(ctx=ctx, run=run, start=top, end=bottom, entry_head=AT_REST)


def _own_line_ok(*, ctx: Ctx, plan: _Plan, line: _Placed) -> bool:
    """Whether a lift's stations lie strictly inside the lasso and its line conflicts with no lift of the design.

    Owner rule: Connect's lasso bounds its nodes, so a lift's straight line between two stations may pass outside it,
    as across the gap of a C-shaped lasso.

    Args:
        ctx: The extension context.
        plan: The station graph.
        line: The line.
    """
    ends = (line.bottom, line.top)
    inside = all(polyline_inside_polygon(line_xy=at[None, :], polygon_xy=ctx.lasso_xy) for at in ends)
    return inside and not lift_conflicts(ctx=ctx, bottom=line.bottom, top=line.top, segs=plan.segs)


def _in_way(*, ctx: Ctx, line: _Placed, lifts: list[_Placed]) -> frozenset[int]:
    """The lifts a line crosses or runs side by side with closer than real lifts ever do.

    Args:
        ctx: The extension context.
        line: The new line.
        lifts: The lifts it must neither cross nor run against.
    """
    return frozenset(
        p.edge
        for p in lifts
        if lift_conflicts(ctx=ctx, bottom=line.bottom, top=line.top, segs=(p.bottom[None, :], p.top[None, :]))
    )


def _system(*, ctx: Ctx, ends: tuple[Node, Node], runs: tuple[GenRun, ...], geo: LiftGeometry) -> System:
    """The lift from bottom to top serving its runs.

    Args:
        ctx: The extension context.
        ends: The bottom and the top station.
        runs: Its own run, or none for a two-way lift skiers ride down.
        geo: The lift's geometry.
    """
    bottom, top = ends
    return System(
        nodes={},
        runs=runs,
        own=len(runs),  # every run of a join's system is its lift's own way down
        lift=GenLift(
            bottom=bottom.id,
            top=top.id,
            geo=geo,
            rides_down=False,
        ),
        score=0.0,
        weight=0.0,  # a join is not ranked either
        fitting=(geo.lift_type,),
        opens=0,  # a join is not ranked: Connect builds the cheapest chain
        near=np.zeros(ctx.pg.n, dtype=np.bool_),
    )


@dataclass(frozen=True, eq=False)
class _Built:
    """A join's systems and runs once every one is built, else why some are not.

    `dead` systems fail their run's gates, `liftless` ones their lift (leaves the lasso, conflicts or is refused),
    `blocked` ones conflict with earlier joins' lifts, and each of `pairs` is two of the join's conflicting lifts.
    """

    systems: list[System]
    slopes: list[GenRun]  # the runs skied without their lift
    shared: dict[str, tuple[int, Node]]  # the join's new stations: id -> (station, node)
    merges: dict[str, Node]  # where a run of the join ends on a run it meets
    placed: list[_Placed]
    dead: frozenset[int]
    liftless: frozenset[int]
    blocked: dict[int, frozenset[int]]  # system -> the earlier joins' lifts (edges) in its way
    pairs: list[frozenset[int]]

    @property
    def failed(self) -> bool:
        """Whether some part of the join cannot be built as found."""
        return bool(self.dead or self.liftless or self.blocked or self.pairs)


def _new_stations(
    *, plan: _Plan, k: int, ends: tuple[Node, Node], node_at: dict[int, Node]
) -> dict[str, tuple[int, Node]]:
    """A system's bottom and top that are no node of the joined networks, by id: (station, node)."""
    stations = (int(plan.edges.low.item(k)), int(plan.edges.high.item(k)))
    return {n.id: (s, n) for s, n in zip(stations, ends, strict=True) if s not in node_at}


def _slopes(
    *, ctx: Ctx, plan: _Plan, chain: Chain, node_at: dict[int, Node]
) -> tuple[list[GenRun], set[int], dict[str, tuple[int, Node]]]:
    """The runs a join skis without their lift, each snapped onto its stations.

    Returns:
        The runs, the systems whose run fails on its stations, and the new stations the runs use.
    """
    out: list[GenRun] = []
    dead: set[int] = set()
    shared: dict[str, tuple[int, Node]] = {}
    for k in chain.slopes:
        hop = _hop(ctx=ctx, plan=plan, k=k, node_at=node_at)
        if hop is None:
            dead.add(k)
        elif isinstance(hop, _Hop):
            out.append(hop.run)
            shared.update(_new_stations(plan=plan, k=k, ends=(hop.bottom, hop.top), node_at=node_at))
        else:
            assert_never(hop)
    return out, dead, shared


def _build(*, ctx: Ctx, plan: _Plan, chain: Chain, node_at: dict[int, Node], earlier: list[_Placed]) -> _Built:
    """The join's lifts, each the joining lift of its line with its own run, and its runs skied alone.

    The join's earlier lifts count in its type mix.

    Args:
        ctx: The extension context.
        plan: The station graph.
        chain: The join.
        node_at: The joined networks' nodes by station.
        earlier: The lifts of the joins before this one.

    Returns:
        The systems and runs, or the reasons some cannot be built.
    """
    systems: list[System] = []
    placed: list[_Placed] = []
    liftless: set[int] = set()
    blocked: dict[int, frozenset[int]] = {}
    pairs: list[frozenset[int]] = []
    extra = dict(_NONE)
    slopes, dead, shared = _slopes(ctx=ctx, plan=plan, chain=chain, node_at=node_at)
    for k in chain.systems:
        hop = _hop(ctx=ctx, plan=plan, k=k, node_at=node_at)
        if hop is None:
            dead.add(k)
        elif not _own_line_ok(ctx=ctx, plan=plan, line=hop.line):
            liftless.add(k)
        elif isinstance(hop, _Hop):
            in_way = _in_way(ctx=ctx, line=hop.line, lifts=earlier)
            clash = _in_way(ctx=ctx, line=hop.line, lifts=placed)
            blocked.update({j: in_way for j in [k] if in_way})
            pairs += [frozenset((j, k)) for j in sorted(clash)]
            if in_way or clash:
                pass  # in the way of a lift: the conflict is noted above
            elif (geo := ranked_lift(ctx=ctx, bottom_ll=hop.bottom.lonlat, top_ll=hop.top.lonlat, extra=extra)) is None:
                liftless.add(k)
            elif isinstance(geo, LiftGeometry):
                systems.append(_system(ctx=ctx, ends=(hop.bottom, hop.top), runs=(hop.run,), geo=geo))
                placed.append(hop.line)
                extra[PLANNED_AS[geo.lift_type]] += 1
                shared.update(_new_stations(plan=plan, k=k, ends=(hop.bottom, hop.top), node_at=node_at))
            else:
                assert_never(geo)
        else:
            assert_never(hop)
    return _Built(
        systems=systems,
        slopes=slopes,
        shared=shared,
        merges={},
        placed=placed,
        dead=frozenset(dead),
        liftless=frozenset(liftless),
        blocked=blocked,
        pairs=pairs,
    )


def _check_lifts(*, ctx: Ctx, plan: _Plan, systems: list[int]) -> bool:
    """The cheap checks of a join's lifts before any of their runs is routed.

    The line lies inside the lasso, clear of the design's lifts, and a type the line admits passes its line checks.

    Args:
        ctx: The extension context.
        plan: The station graph; learns which lifts were checked and which failed.
        systems: The join's lifts.
    """
    ok = True
    # Lazy, so a system the loop checked is skipped again further on.
    for k in (k for k in systems if k not in plan.lift_checked):
        plan.lift_checked.add(k)
        lo, hi = int(plan.edges.low.item(k)), int(plan.edges.high.item(k))
        line = _Placed(edge=k, bottom=plan.stations.xy[lo, :], top=plan.stations.xy[hi, :])
        passed = _own_line_ok(ctx=ctx, plan=plan, line=line) and (
            ranked_lift(ctx=ctx, bottom_ll=plan.stations.ll[lo, :], top_ll=plan.stations.ll[hi, :], extra=dict(_NONE))
            is not None
        )
        if not passed:
            plan.liftless.add(k)
            ok = False
        elif passed:
            pass  # the lift line keeps its arc
        else:
            assert_never(passed)
    return ok


@dataclass(frozen=True, eq=False)
class _Join:
    """One pair of networks to join, the combinations of systems its chain may not hold all of, and earlier lifts."""

    a: set[str]
    b: set[str]
    forbidden: tuple[frozenset[int], ...]
    earlier: list[_Placed]  # the lifts of the joins before this one


@dataclass(frozen=True, eq=False)
class _Outcome:
    """The proposal that joins a pair and its lifts, or none, and the earlier joins' lifts that were in the way."""

    joined: Proposal | None
    placed: list[_Placed]
    in_way: frozenset[int]


def _ends(
    *, model: Model, plan: _Plan, pair: _Join
) -> tuple[dict[int, Node], tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """The stations of both networks: every node of theirs that is a station, each its own.

    A station holding nodes of both networks is a station of the first, so every chain rides at least one system.

    Args:
        model: The working model.
        plan: The station graph.
        pair: The networks to join.

    Returns:
        The networks' nodes by station, and the stations of the first and of the second network.
    """
    node_at: dict[int, Node] = {}
    ends: list[NDArray[np.intp]] = []
    for nodes in (pair.a, pair.b):
        own = {
            plan.stations.of[n]: model.nodes[n]
            for n in sorted(_network_stations(model=model, nodes=nodes))
            if n in plan.stations.of
        }
        node_at.update({k: n for k, n in own.items() if k not in node_at})
        ends.append(np.asarray(sorted(own), dtype=np.intp))
    return node_at, (ends[0], np.setdiff1d(ends[1], ends[0]))


def _alternatives(*, plan: _Plan, search: ChainSearch, chain: Chain, excluded: frozenset[int]) -> list[int]:
    """The join's systems together with those of alternatives that avoid its unverified ones, to verify in one batch.

    One alternative per system the join holds, its lifts and its runs skied alone: each round avoids every system of the
    batch not verified yet, as if all of them failed, so the batch holds what the search would try next.

    Args:
        plan: The station graph.
        search: The pair's search.
        chain: The join.
        excluded: The systems whose lift the join's branch takes out, besides those the search's masks hold.

    Returns:
        Every system of the join and of its alternatives, sorted.
    """
    batch = set(chain.systems) | set(chain.slopes)
    # The search's masks hold the bans and the lifts out of its latest step, the step that found the join.
    gone, no_lift = search.masks[0].copy(), search.masks[1] | search.mask_of(systems=excluded)
    for _ in range(len(batch)):
        gone[np.asarray([k for k in batch if k not in plan.runs], dtype=np.intp)] = True
        alt = search.cheapest_of(gone=gone, no_lift=no_lift)
        if alt is None:
            break
        elif isinstance(alt, Chain):
            batch |= set(alt.systems) | set(alt.slopes)
        else:
            assert_never(alt)
    return sorted(batch)


def _unverified(*, plan: _Plan, search: ChainSearch, chain: Chain, excluded: frozenset[int]) -> list[int]:
    """The systems to verify next: the join's lifts and runs skied alone, with alternatives; none when all are verified.

    Args:
        plan: The station graph.
        search: The pair's search.
        chain: The join.
        excluded: The systems whose lift the join's branch takes out.

    Returns:
        The systems whose runs to route, none when the join's runs are all verified.
    """
    whole = all(k in plan.runs for k in (*chain.systems, *chain.slopes))
    if not whole:
        return _alternatives(plan=plan, search=search, chain=chain, excluded=excluded)
    elif whole:
        return []
    else:
        assert_never(whole)


def _join(
    *, ctx: Ctx, plan: _Plan, pair: _Join, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], _Outcome]:
    """The best join of two networks by lifts with their own runs and runs skied alone; none when none exists.

    Lifts are checked before runs are routed: a failed run removes its system, a failed lift leaves its run, and lifts
    in conflict exclude only joins holding both; the joins `_further` admits are built too, best by `_rank`.

    Args:
        ctx: The extension context.
        plan: The station graph.
        pair: The networks to join.
        progress: The progress sink.

    Returns:
        The joining proposal or none, and the earlier joins' lifts that were in the way.
    """
    spent = _budget_spent(plan=plan)
    if spent:
        # The search budget of the hard time limit is spent: no search runs again, the two-way lifts join.
        return _Outcome(joined=None, placed=[], in_way=frozenset())
    elif not spent:
        return (yield from _searched_join(ctx=ctx, plan=plan, pair=pair, progress=progress))
    else:
        assert_never(spent)


def _order(*, plan: _Plan) -> "SystemOrder":
    """The order of the plan's systems, the same for every search until the transport lines extend them."""
    return memoized(
        table=plan.orders,
        key=plan.edges.low.size,
        make=lambda: SystemOrder.of(edges=plan.edges, xy=plan.stations.xy, z=plan.stations.z),
    )


@dataclass(eq=False)
class _Bans:
    """The systems out of a search of a join and those whose lift is, gathered anew only when one of their parts grew.

    Within one search the bans and the lifts out only grow, so the parts' sizes tell whether they changed.
    """

    plan: _Plan
    dead: set[int]  # the systems the join's builds found dead
    blocked: dict[int, frozenset[int]]  # the systems whose lift an earlier join's lifts are in the way of
    crossed: set[int]  # the runs routed black that a join a skier crosses only on black skis across, left out
    sizes: tuple[int, ...]  # the parts' sizes the sets were gathered at
    banned: set[int]
    liftless: set[int]

    def current(self) -> tuple[set[int], set[int]]:
        """The systems out of the search, and those whose lift is."""
        plan = self.plan
        sizes = (
            len(self.dead),
            len(plan.transport),
            len(plan.runs),
            len(plan.liftless),
            len(self.blocked),
            len(self.crossed),
        )
        grown = sizes != self.sizes
        if grown:
            self.banned = self.dead | plan.transport | self.crossed | {k for k, r in plan.runs.items() if r is None}
            self.liftless = plan.liftless | set(self.blocked)
            self.sizes = sizes
        elif not grown:
            pass  # the bans and the lifts out are those of the step before
        else:
            assert_never(grown)
        return self.banned, self.liftless

    def in_way(self) -> frozenset[int]:
        """The earlier joins' lifts that were in the way of this one's."""
        return frozenset[int]().union(*self.blocked.values())


def _round_report(*, plan: _Plan, progress: Progress) -> Report:
    """The progress of the plan's next routing round, which fills half of what remains of the bar."""
    k = plan.rounds
    plan.rounds += 1

    def report(*, done: int, total: int) -> None:
        progress.advance(stage=Stage.CONNECT, done=round_tick(k=k, done=done, total=total), total=ROUND_TICKS)

    return report


def _budget_spent(*, plan: _Plan) -> bool:
    """Whether a further verifying round would pass the search budget the hard Connect limit implies."""
    return plan.batches + CONNECT_VERIFY_BATCHES > CONNECT_CHAIN_BATCHES


def _searched_join(
    *, ctx: Ctx, plan: _Plan, pair: _Join, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], _Outcome]:
    """The search for the best join of two networks while the search budget lasts, as `_join` describes.

    Args:
        ctx: The extension context.
        plan: The station graph.
        pair: The networks to join.
        progress: The progress sink.

    Returns:
        The joining proposal or none, and the lifts of the joins before that were in the way.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    node_at, between = _ends(model=model, plan=plan, pair=pair)
    search = ChainSearch.ordered(edges=plan.edges, order=_order(plan=plan), between=between)
    # The runs an earlier join routed keep their deficits: they are verified once per lasso, never again.
    _note_deficits(ctx=ctx, plan=plan, search=search, edges=list(plan.runs))
    search.forbidden += pair.forbidden
    joins: list[_Candidate] = []
    bans = _Bans(plan=plan, dead=set(), blocked={}, crossed=set(), sizes=(), banned=set(), liftless=set())
    while True:
        banned, liftless = bans.current()
        found = search.next(banned=banned, liftless=liftless)
        if found is None:
            return _best(joins=joins, in_way=bans.in_way())
        elif isinstance(found, tuple):
            chain = found[0]
            plan.visible = chain.visible
        else:
            assert_never(found)
        # The search stops at the first chain past the joins built so far.
        beyond = bool(joins) and not _further(plan=plan, search=search, chain=chain, joins=joins)
        if beyond:
            return _best(joins=joins, in_way=bans.in_way())
        elif not _check_lifts(ctx=ctx, plan=plan, systems=chain.systems):
            continue  # a chain whose lifts fail
        elif (edges := _unverified(plan=plan, search=search, chain=chain, excluded=found[1])) and _budget_spent(
            plan=plan
        ):
            # The search budget of the hard time limit is spent: the joins built so far decide, else the two-way lifts.
            return _best(joins=joins, in_way=bans.in_way())
        elif edges:
            yield from _verify(ctx=ctx, plan=plan, edges=edges, progress=progress)
            _note_deficits(ctx=ctx, plan=plan, search=search, edges=edges)
        elif not edges:
            built, candidate = yield from _built_join(
                ctx=ctx, plan=plan, search=search, chain=chain, at=(node_at, model, pair, progress)
            )
            joins += candidate
            bans.crossed |= _black_crossing(plan=plan, search=search, chain=chain, joins=candidate)
            bans.dead |= built.dead
            bans.blocked.update(built.blocked)
        else:
            msg = "unreachable: the join's runs are verified or not"
            raise ValueError(msg)


def _design_refuses(*, ctx: Ctx, nodes: dict[str, Node], run: GenRun, missing: list[RouteJob]) -> bool:
    """Whether one piste per run refuses a run of a join merged alone with the design's pistes.

    Args:
        ctx: The extension context.
        nodes: The join's own nodes the run uses.
        run: The run.
        missing: The list that collects the crossings not routed yet.
    """
    fresh = _piste_state(ctx=ctx, nodes=nodes, merges=({}, missing))
    return bool(next(merged_runs(ctx=ctx, fresh=lambda: fresh, runs=[run])).lost)


def _built_join(
    *,
    ctx: Ctx,
    plan: _Plan,
    search: ChainSearch,
    chain: Chain,
    at: tuple[dict[int, Node], Model, _Join, Progress],
) -> "Generator[RouteBatch, list[F64 | None], tuple[_Built, list[_Candidate]]]":
    """Build a join found: what fails leaves the search; a join that builds is a candidate, its lifts excluded after.

    Args:
        ctx: The extension context.
        plan: The station graph; learns the lifts that fail, and counts the crossing batches.
        search: The pair's search; learns the pairs in conflict and the candidate's lifts.
        chain: The join.
        at: The joined networks' nodes by station, the working model, the networks to join and the progress sink.

    Returns:
        The join as first built, with the reasons some part fails, and the candidate it gives, none when it fails.
    """
    node_at, model, pair, progress = at
    built = _build(ctx=ctx, plan=plan, chain=chain, node_at=node_at, earlier=pair.earlier)
    plan.liftless |= built.liftless
    search.forbidden += built.pairs
    if built.failed:
        return built, []
    elif not built.failed:
        shared = _shared(ctx=ctx, plan=plan, chain=chain, at=(node_at, model, pair), built=built)
        (single, lost), batches = yield from with_crossings(
            ctx=ctx,
            make=lambda missing: _one_piste(ctx=ctx, plan=plan, pair=pair, built=(shared, missing)),
            report=_round_report(plan=plan, progress=progress),
        )
        plan.batches += batches
        search.forbidden.append(frozenset(chain.systems))
        # A join with no one run per piste is none, its lifts excluded together like those of every join built; the
        # systems whose runs the design's pistes alone refuse leave the search.
        dead = _lost_edges(built=shared, chain=chain, lost=lost)
        return replace(built, dead=dead), _candidates(ctx=ctx, plan=plan, pair=pair, built=(single, len(chain.systems)))
    else:
        assert_never(built.failed)


def _candidates(*, ctx: Ctx, plan: _Plan, pair: _Join, built: "tuple[_Built | None, int]") -> "list[_Candidate]":
    """The candidate of a join with one run per piste, its stations split where its runs part; none without one.

    Args:
        ctx: The extension context.
        plan: The station graph.
        pair: The networks to join.
        built: The join with one run per piste, None where it has none, and the lift count of its chain.
    """
    single, lifts = built
    if single is None:
        return []
    elif isinstance(single, _Built):
        whole, climbs = _split(ctx=ctx, plan=plan, pair=pair, built=single)
        prop, design = _joined(ctx=ctx, plan=plan, pair=pair, built=whole)
        rank = _rank(ctx=ctx, pair=pair, prop=prop, at=(design, climbs))
        black = is_black(run_class=RUN_CLASS_ORDER[rank[1]])
        return [_Candidate(lifts=lifts, joined=prop, placed=whole.placed, rank=rank, black=black)]
    else:
        assert_never(single)


@dataclass(frozen=True, eq=False)
class _Candidate:
    """A join that builds: the lift count of its chain, its proposal, its lifts as placed and its `_rank`."""

    lifts: int
    joined: Proposal
    placed: list[_Placed]
    rank: tuple[int, int, int, int, float]
    black: bool  # a skier crosses between the networks only on black


def _further(*, plan: _Plan, search: ChainSearch, chain: Chain, joins: list[_Candidate]) -> bool:
    """Whether a chain found after the first join that builds competes with the joins so far.

    It holds no more lifts than they do and its runs are all routed; or every join so far needs black to cross and
    no run it skies across is routed black, whatever its lifts, so its runs are routed for a join a skier crosses on
    blue and red (owner rule: black only as a further slope, never the only way across).
    """
    routed = all(k in plan.runs for k in (*chain.systems, *chain.slopes))
    needs_black = all(c.black for c in joins)
    return (len(chain.systems) <= joins[0].lifts and routed) or (
        needs_black and not _skied_black(search=search, plan=plan, chain=chain)
    )


def _black_crossing(*, plan: _Plan, search: ChainSearch, chain: Chain, joins: list[_Candidate]) -> set[int]:
    """The runs routed black a chain skis across where its join is crossed only on black, left out of the search now.

    Such a join is none (black only as a further slope), and every later chain of as many lifts that skis the same
    black runs is crossed on black too, so the search leaves those runs out at once rather than building each such
    chain and spending its budget on joins that are none.
    """
    black = any(c.black for c in joins)
    return {k for k in chain.skied if black and k in plan.runs and search.hard.item(k) > 0}


def _skied_black(*, search: ChainSearch, plan: _Plan, chain: Chain) -> bool:
    """Whether a chain skis across a run that is routed black."""
    return any(k in plan.runs and search.hard.item(k) > 0 for k in chain.skied)


def _best(*, joins: list[_Candidate], in_way: frozenset[int]) -> _Outcome:
    """The best of the joins that build by `_rank`, the first found of equal rank; none when none builds.

    Owner rule: black is only ever a further slope, never the only way across, so a join a skier crosses only on black
    is none, whatever its lifts.

    Args:
        joins: The joins that build, in the order found.
        in_way: The earlier joins' lifts that were in the way.
    """
    crossed = [c for c in joins if not c.black]
    if not crossed:
        return _Outcome(joined=None, placed=[], in_way=in_way)
    elif crossed:
        best = crossed[min(range(len(crossed)), key=lambda i: crossed[i].rank)]
        return _Outcome(joined=best.joined, placed=best.placed, in_way=in_way)
    else:
        msg = "unreachable: some join builds or none does"
        raise ValueError(msg)


def _rank(*, ctx: Ctx, pair: _Join, prop: Proposal, at: tuple[_Design, int]) -> tuple[int, int, int, int, float]:
    """A join's rank: its lifts, its crossing class, its stations above their split, its rocky tops, its length.

    Owner rules: crossed only on black ranks below blue or red; a station above where its runs part ranks below one
    without; a rocky-crest top ranks below one that is not, never refused; of joins alike, shorter first.

    Args:
        ctx: The extension context.
        pair: The networks joined.
        prop: The join.
        at: The design grown with it, and its stations left above the point where their runs part.
    """
    design, climbs = at
    built = sum(x.geo.length for x in prop.lifts) + sum(float(r.run.m.length) for r in prop.runs)
    crossing = _crossing_index(ctx=ctx, pair=pair, design=design)
    return len(prop.lifts), crossing, climbs, _rocky_tops(ctx=ctx, prop=prop), built


def _crossing_index(*, ctx: Ctx, pair: _Join, design: _Design) -> int:
    """The easiest class at which a skier crosses between the joined networks both ways, as its index in class order."""
    model, graph = design
    classes = {
        s.id: slope_class(
            slope=s, m=measure_slope(slope=s, window=ctx.window, rules=ctx.rules, cache=ctx.cache), rules=ctx.rules
        )
        for s in model.slopes.values()
    }
    return RUN_CLASS_ORDER.index(crossing_class(graph=graph, classes=classes, a=pair.a, b=pair.b))


def _rocky_tops(*, ctx: Ctx, prop: Proposal) -> int:
    """How many new lift tops of a join stand on a rocky crest (*Station sites*), within the height tolerance."""
    tops = sorted({x.top for x in prop.lifts} & set(prop.nodes))
    sites = sites_of(
        ctx=ctx,
        lonlat=np.asarray([prop.nodes[t].lonlat for t in tops], dtype=np.float64).reshape(-1, 2),
        z=np.asarray([prop.nodes[t].z for t in tops], dtype=np.float64),
    )
    return int(np.count_nonzero(sites.rocky_crest(eps=ctx.rules.hubs.level_eps_m)))


def crossing_class(*, graph: SkiGraph, classes: Mapping[str, RunClass], a: set[str], b: set[str]) -> RunClass:
    """The easiest class cap at which a skier crosses between two node sets both ways, riding lifts up, never down.

    Args:
        graph: The resort graph.
        classes: Every slope's class.
        a: The node ids on one side.
        b: The node ids on the other side.

    Raises:
        ContractError: Not even every slope joins them.
    """
    found = next(
        (
            cap
            for cap in RUN_CLASS_ORDER
            if _merged(
                graph=graph,
                labels=skiable_within(graph=graph, usable=usable_at(graph=graph, classes=classes, cap=cap)),
                a=a,
                b=b,
            )
        ),
        None,
    )
    if found is None:
        msg = "no class cap joins the two node sets both ways"
        raise ContractError(msg)
    elif isinstance(found, RunClass):
        return found
    else:
        assert_never(found)


def _station_pairs(*, built: _Built, model: Model) -> list[tuple[Node, frozenset[str]]]:
    """Every lift station of a join and of the design, each with the lifts it serves.

    Returns:
        The stations, the join's own new ones first.
    """
    lifts: dict[str, set[str]] = {}
    nodes: dict[str, Node] = dict(model.nodes) | {n.id: n for _, n in built.shared.values()}
    for k, sys in enumerate(built.systems):
        for ref in (sys.lift.bottom, sys.lift.top):
            lifts.setdefault(ref, set()).add(f"join:{k}")
    for lid, lift in model.lifts.items():
        for ref in (lift.bottom, lift.top):
            lifts.setdefault(ref, set()).add(lid)
    return [(nodes[ref], frozenset(lifts[ref])) for ref in sorted(lifts, key=lambda r: (r not in built.shared, r))]


def _transfer_to(
    *, ctx: Ctx, node: Node, served: frozenset[str], others: list[tuple[Node, frozenset[str]]]
) -> Node | None:
    """The nearest station of other lifts within the link distance a new station shares, as one station complex.

    Sharing a station is no walk: two stations join where known ground between them climbs at most the station-transfer
    height either way.

    Args:
        ctx: The extension context.
        node: The new station.
        served: The lifts it serves.
        others: The other stations, each with the lifts it serves.

    Returns:
        That station, or None when no station of other lifts lies within the link distance on a transfer.
    """
    cands = [o for o, lifts in others if o.id != node.id and not lifts & served]
    at = np.asarray([o.lonlat for o in cands], dtype=np.float64).reshape(-1, 2)
    here = np.broadcast_to(node.lonlat, at.shape)
    d = pair_distance(a=here, b=at)
    near = np.flatnonzero(d <= ctx.rules.hubs.link_m)
    known, up, down = ground_climbs(window=ctx.window, a=here[near], b=at[near])
    dz = ctx.rules.hubs.transfer_dz_m
    both = near[known & (up <= dz) & (down <= dz)]
    best: list[int] = both[np.argsort(d[both], kind="stable")].tolist()
    found = bool(best)
    if found:
        return cands[best[0]]
    elif not found:
        return None
    else:
        assert_never(found)


def _shared(*, ctx: Ctx, plan: _Plan, chain: Chain, at: tuple[dict[int, Node], Model, _Join], built: _Built) -> _Built:
    """The join with each new lift station that is a transfer to another lift's station moved onto that station.

    Owner rule: lifts ending close together share one station. The join is built again on the moved stations, its
    lifts built and its runs gated anew; it keeps them only when it still builds whole and joins the networks.

    Args:
        ctx: The extension context.
        plan: The station graph.
        chain: The join.
        at: The joined networks' nodes by station, the working model, and the networks to join.
        built: The join as built.

    Returns:
        The join on shared stations, or as built.
    """
    node_at, model, pair = at
    moved = _moves(ctx=ctx, built=built, stations=_station_pairs(built=built, model=model))
    any_moved = bool(moved)
    if any_moved:
        grown = _build(ctx=ctx, plan=plan, chain=chain, node_at=node_at | moved, earlier=pair.earlier)
        whole = not grown.failed and len(grown.systems) == len(built.systems)
        keep = whole and _merged_with(ctx=ctx, plan=plan, pair=pair, built=grown)
        if keep:
            return grown
        elif not keep:
            return built
        else:
            assert_never(keep)
    elif not any_moved:
        return built
    else:
        assert_never(any_moved)


def _moves(*, ctx: Ctx, built: _Built, stations: list[tuple[Node, frozenset[str]]]) -> dict[int, Node]:
    """Each new station of a join that a transfer reaches another lift's station from, by plan station, onto that one.

    A station moved or moved onto stays; a moved station is no target, so no chain of moves forms.

    Args:
        ctx: The extension context.
        built: The join as built.
        stations: Every lift station of the join and of the design, each with the lifts it serves, the new ones first.
    """
    moved: dict[int, Node] = {}
    taken: set[str] = set()
    gone: set[str] = set()
    for node, served in stations:
        free = node.id in built.shared and node.id not in taken
        if free:
            target = _transfer_to(
                ctx=ctx, node=node, served=served, others=[x for x in stations if x[0].id not in gone]
            )
            if isinstance(target, Node):
                moved[built.shared[node.id][0]] = target
                taken |= {node.id, target.id}
                gone.add(node.id)
            elif target is None:
                pass  # no transfer reaches another station
            else:
                assert_never(target)
        elif not free:
            pass  # a station of the design, or one already shared, stays where it is
        else:
            assert_never(free)
    return moved


def _joins_pair(*, ctx: Ctx, pair: _Join, prop: Proposal) -> bool:
    """Whether the design with the earlier proposals and a join is one network a skier crosses between the pair."""
    return _crosses(graph=grown_with(ctx=ctx, prop=prop).graph, pair=pair)


def _crosses(*, graph: SkiGraph, pair: _Join) -> bool:
    """Whether a design's graph is one network a skier crosses between the pair."""
    return _merged(graph=graph, labels=skiable_labels(graph=graph), a=pair.a, b=pair.b)


def _merged_with(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> bool:
    """Whether a built join joins its networks."""
    return _joins_pair(ctx=ctx, pair=pair, prop=_to_proposal(ctx=ctx, plan=plan, built=built))


def _holds(*, ctx: Ctx, plan: _Plan, pair: _Join, built: tuple[_Built, int]) -> bool:
    """Whether a built join joins its networks, crossed no harder than a class, and every lift's top reaches its bottom.

    `built` holds the join and the class index it crossed at before its runs were merged one per piste: riding a harder
    piste between a run's pieces never makes the way across harder (owner rule: black never the only way).
    """
    join, cap = built
    design = grown_with(ctx=ctx, prop=_to_proposal(ctx=ctx, plan=plan, built=join))
    graph, model = design.graph, design.model
    skied = ~graph.of_kind(kinds=(EdgeKind.LIFT, EdgeKind.LIFT_DOWN))
    proposed = [x for k, x in model.lifts.items() if k not in ctx.model.lifts]
    reach = dijkstra(
        adjacency(n=graph.n_nodes, u=graph.edge_u[skied], v=graph.edge_v[skied]),
        directed=True,
        indices=[graph.index(node_id=x.top) for x in proposed],
        unweighted=True,
    )
    down = all(np.isfinite(reach[k, graph.index(node_id=x.bottom)]) for k, x in enumerate(proposed))
    joined = down and _merged(graph=graph, labels=skiable_labels(graph=graph), a=pair.a, b=pair.b)
    return joined and _crossing_index(ctx=ctx, pair=pair, design=(model, graph)) <= cap


def _one_piste(
    *, ctx: Ctx, plan: _Plan, pair: _Join, built: tuple[_Built, list[RouteJob]]
) -> tuple[_Built | None, frozenset[int]]:
    """The join with one run per piste: doubled runs removed, braiding and side-by-side runs merged into one.

    Owner rule, strict: no braided or doubled slope stays; a run of which the gates refuse a piece goes, and a join then
    apart or with a lift lacking its own way down is none. `built` holds the join and the unrouted crossings.

    Returns:
        The join, or None, and the identities of its runs that leave the search: those the first order leaves out that
        the design's pistes refuse alone.
    """
    single = _single_runs(ctx=ctx, built=built[0])
    orders = list(_merged_runs(ctx=ctx, built=(single, built[1])))
    # Merged with crossings not routed yet, the join is examined again once they are: nothing to check before.
    pending = bool(built[1])
    if pending:
        return None, orders[0][1]
    elif not pending:
        return _first_holding(ctx=ctx, plan=plan, pair=pair, built=(single, built[1]), orders=orders)
    else:
        assert_never(pending)


def _first_holding(
    *,
    ctx: Ctx,
    plan: _Plan,
    pair: _Join,
    built: tuple[_Built, list[RouteJob]],
    orders: list[tuple[_Built, frozenset[int]]],
) -> tuple[_Built | None, frozenset[int]]:
    """The first merge order of a join that holds, crossed no harder than the join with its doubled runs removed.

    Regression (owner finding): removing a doubled run can leave the join apart, which is none, never a crossing to
    judge, so only a join that still crosses between the pair is asked its crossing class.
    """
    single, missing = built
    design = grown_with(ctx=ctx, prop=_to_proposal(ctx=ctx, plan=plan, built=single))
    crosses = _crosses(graph=design.graph, pair=pair)
    if crosses:
        cap = _crossing_index(ctx=ctx, pair=pair, design=(design.model, design.graph))
        # A merged join that holds loses no run.
        held = next((m[0] for m in orders if _holds(ctx=ctx, plan=plan, pair=pair, built=(m[0], cap))), None)
    elif not crosses:
        held = None
    else:
        assert_never(crosses)
    if held is None:
        return None, _refused_alone(ctx=ctx, built=single, lost=orders[0][1], missing=missing)
    elif isinstance(held, _Built):
        return held, frozenset()
    else:
        assert_never(held)


def _refused_alone(*, ctx: Ctx, built: _Built, lost: frozenset[int], missing: list[RouteJob]) -> frozenset[int]:
    """The identities of the lost runs of a join that one piste per run refuses against the design's pistes alone.

    Such a run is refused in every join, as the design does not change while the pair is searched; a run refused only
    beside another run of the join is a conflict of the two, which excluding the join's lifts together settles, as it
    does for two conflicting lifts.

    Args:
        ctx: The extension context.
        built: The join's systems and runs.
        lost: The identities of the runs one piste per run refused in the join.
        missing: The list that collects the crossings not routed yet.
    """
    nodes = {k: v for k, (_, v) in built.shared.items()}
    return frozenset(
        id(r)
        for r in _join_runs(built=built)
        if id(r) in lost and _design_refuses(ctx=ctx, nodes=nodes, run=r, missing=missing)
    )


def _lost_edges(*, built: _Built, chain: Chain, lost: frozenset[int]) -> frozenset[int]:
    """The systems of a join built whole whose run loses a piece to one piste per run, by the identity of the run.

    A join built whole holds one system per lift of its chain and one run per run it skis alone, in the chain's order.
    """
    lifts = (k for sys, k in zip(built.systems, chain.systems, strict=True) if any(id(r) in lost for r in sys.runs))
    alone = (k for r, k in zip(built.slopes, chain.slopes, strict=True) if id(r) in lost)
    return frozenset((*lifts, *alone))


def _split(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> tuple[_Built, int]:
    """The join with each new lift station where its runs part: a top where they split, a bottom where they meet.

    Owner rule: no lift climbs above the point the join needs. Tops first, then bottoms, each new station moves along
    its trunk to the split point `_descent` finds, else back towards itself by the merge distance (`_split_at`).

    Returns:
        The join, and how many of its stations stay above the point where their runs part because no move holds.
    """
    climbs = 0
    for role in (StationRole.TOP, StationRole.BOTTOM):
        refs = sorted({_station_ref(lift=sys.lift, role=role) for sys in built.systems} & set(built.shared))
        for ref in refs:
            built, stays = _split_at(ctx=ctx, plan=plan, pair=pair, built=built, at=(ref, role))
            climbs += stays
    return built, climbs


def _station_ref(*, lift: GenLift, role: StationRole) -> str:
    """A lift's station of a role."""
    if role == StationRole.TOP:
        return lift.top
    elif role == StationRole.BOTTOM:
        return lift.bottom
    else:
        assert_never(role)


def _run_ref(*, run: GenRun, role: StationRole) -> str:
    """The end of a run at a lift station of a role: a top's run starts there, a bottom's run ends there."""
    if role == StationRole.TOP:
        return run.start
    elif role == StationRole.BOTTOM:
        return run.end
    else:
        assert_never(role)


def _split_at(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built, at: tuple[str, StationRole]) -> tuple[_Built, int]:
    """The join with one new station moved to where its runs part, the stretches beyond it removed.

    It moves to its descent's split point or, failing that, steps back along the trunk by the merge distance until every
    gate, lift, own run and join holds (`_moved_to`); a top also tries the crest before it.

    Args:
        ctx: The extension context.
        plan: The station graph.
        pair: The networks joined.
        built: The join.
        at: The station's id and its role.

    Returns:
        The join, and 1 where the station stays above the point where its runs part, else 0.
    """
    tree = _descent(ctx=ctx, built=built, at=at)
    if tree is None:
        return built, 0
    elif isinstance(tree, _Descent):
        # The arcs to try: the split point, then back by the merge distance while beyond it.
        merge = ctx.rules.hubs.merge_m
        moves = (
            _moved_to(ctx=ctx, plan=plan, built=built, tree=tree, at=(s, ll))
            for s in np.arange(tree.split, merge, -merge).tolist()
            for ll in _station_points(ctx=ctx, built=built, tree=tree, s=s)
        )
        # The design the moves are compared on is the same for each of them, so its belts are built once.
        model = working_model(base=ctx.model, proposals=ctx.proposals)
        design = design_belts(model=model, window=ctx.window, rules=ctx.rules, cache=ctx.cache, frame=ctx.frame)
        shared = _shared_count(ctx=ctx, built=built, design=design)
        found = next(
            (
                m
                for m in moves
                if isinstance(m, _Built)
                and _merged_with(ctx=ctx, plan=plan, pair=pair, built=m)
                and _shared_count(ctx=ctx, built=m, design=design) <= shared
            ),
            None,
        )
        if found is None:
            return built, 1
        elif isinstance(found, _Built):
            return found, 0
        else:
            assert_never(found)
    else:
        assert_never(tree)


def _shared_count(*, ctx: Ctx, built: _Built, design: list[tuple[F64, F64]]) -> int:
    """The pairs of a join's runs, or of one of them and a design slope, that are one piste (*One piste per run*).

    Args:
        ctx: The extension context.
        built: The join.
        design: Every slope of the design the join is planned on, its line in the frame and its built half-widths.
    """
    return shared_pistes(
        belts=run_belts(runs=_join_runs(built=built), rules=ctx.rules, frame=ctx.frame),
        design=design,
        gauge=piste_gauge(ctx=ctx),
    )


@dataclass(frozen=True, eq=False)
class _Path:
    """One way along the join's runs from a station, oriented away from it: its line and belt half-width per vertex."""

    xy: F64
    half: F64


@dataclass(frozen=True, eq=False)
class _Descent:
    """The runs a station's paths follow, the first path as the trunk and the arc along it where the paths part."""

    ref: str
    role: StationRole
    runs: list[GenRun]
    trunk: _Path
    split: float


def _join_runs(*, built: _Built) -> list[GenRun]:
    """Every run of a join: its systems' own runs and the runs skied alone."""
    return [r for sys in built.systems for r in sys.runs] + built.slopes


def _other_role(*, role: StationRole) -> StationRole:
    """The other station role."""
    if role == StationRole.TOP:
        return StationRole.BOTTOM
    elif role == StationRole.BOTTOM:
        return StationRole.TOP
    else:
        assert_never(role)


def _oriented(*, xy: F64, role: StationRole) -> F64:
    """A line oriented away from a station of a role: down from a top, up from a bottom."""
    if role == StationRole.TOP:
        return xy
    elif role == StationRole.BOTTOM:
        return np.ascontiguousarray(xy[::-1])
    else:
        assert_never(role)


def _descent(*, ctx: Ctx, built: _Built, at: tuple[str, StationRole]) -> _Descent | None:
    """A new station's paths and where they part; none where it is a junction already or its runs part at it.

    A station a run of the join reaches at a top (leaves at a bottom), or another lift's station of the other role, is
    where runs meet and part: moving it would move the other lift's station past that point, so it stays.
    """
    ref, role = at
    runs = _join_runs(built=built)
    other = _other_role(role=role)
    blocked = any(_run_ref(run=r, role=other) == ref for r in runs) or any(
        _station_ref(lift=sys.lift, role=other) == ref for sys in built.systems
    )
    if blocked:
        return None
    elif not blocked:
        paths, tree = _paths(ctx=ctx, runs=runs, at=at)
        return _parted(ctx=ctx, built=built, at=at, paths=paths, tree=tree)
    else:
        assert_never(blocked)


def _parted(
    *, ctx: Ctx, built: _Built, at: tuple[str, StationRole], paths: list[_Path], tree: list[GenRun]
) -> _Descent | None:
    """The descent where two paths or more leave the station and part beyond the merge distance.

    The split is the least arc along the trunk, the first path, of its last vertex whose belt still overlaps another
    path's (`_overlap_end`), capped by what the stretch above it must keep (`_foreign_cap`).
    """
    ref, role = at
    several = len(paths) >= _MIN_PATHS
    if several:
        trunk = paths[0]
        split = min(_overlap_end(trunk=trunk, other=p) for p in paths[1:])
        split = min(split, _foreign_cap(ctx=ctx, built=built, at=at, trunk=trunk, tree=tree))
        far = split > ctx.rules.hubs.merge_m  # a split within the merge distance is the station itself
        if far:
            return _Descent(ref=ref, role=role, runs=tree, trunk=trunk, split=split)
        elif not far:
            return None
        else:
            assert_never(far)
    elif not several:
        return None
    else:
        assert_never(several)


# One step of the walk along a station's paths: the path so far, the runs it goes on with and the runs it used.
_Step = tuple[_Path, list[GenRun], frozenset[int]]


def _paths(*, ctx: Ctx, runs: list[GenRun], at: tuple[str, StationRole]) -> tuple[list[_Path], list[GenRun]]:
    """Every way from a station along the join's runs, through runs that continue or branch off them on the way.

    Returns:
        The paths, each ending where its last run ends with no run going on, and the runs they follow.
    """
    ref, role = at
    lines = {
        id(r): _Path(
            xy=_oriented(xy=r.run.xy, role=role),
            half=_oriented(xy=run_half(run=r, rules=ctx.rules), role=role),
        )
        for r in runs
    }
    out: list[_Path] = []
    tree: dict[int, GenRun] = {}
    start = _Path(xy=np.empty((0, 2)), half=np.empty(0))
    stack: list[_Step] = [(start, [r for r in runs if _run_ref(run=r, role=role) == ref], frozenset[int]())]
    while stack:
        pre, nxt, used = stack.pop()
        for r in nxt:
            tree[id(r)] = r
            more, ended = _onward(ctx=ctx, runs=runs, lines=lines, step=(pre, [r], used | {id(r)}), role=role)
            stack += more
            out += ended
    return out, list(tree.values())


def _onward(
    *, ctx: Ctx, runs: list[GenRun], lines: dict[int, _Path], step: _Step, role: StationRole
) -> tuple[list[_Step], list[_Path]]:
    """The walk on from one run: the runs that branch off it and those that go on from its end, or its path ending.

    Args:
        ctx: The extension context.
        runs: Every run of the join.
        lines: Each run's line and belt half-width, oriented away from the station.
        step: The path before the run, the run, and the runs used with it.
        role: The station's role.

    Returns:
        The steps to walk next, and the path when nothing goes on from the run's end.
    """
    pre, (r,), done = step
    own = lines[id(r)]
    path = _Path(xy=np.vstack((pre.xy, own.xy)), half=np.concatenate((pre.half, own.half)))
    tail = _run_ref(run=r, role=_other_role(role=role))
    cont = [x for x in runs if id(x) not in done and _run_ref(run=x, role=role) == tail]
    free = [x for x in runs if id(x) not in done and _run_ref(run=x, role=role) != tail]
    more: list[_Step] = [
        (_head(pre=pre, own=own, at=a), [x], done) for x, a in _branches(ctx=ctx, own=own, free=free, lines=lines)
    ]
    goes_on = bool(cont)
    if goes_on:
        return [*more, (path, cont, done)], []
    elif not goes_on:
        return more, [path]
    else:
        assert_never(goes_on)


def _branches(*, ctx: Ctx, own: _Path, free: list[GenRun], lines: dict[int, _Path]) -> list[tuple[GenRun, float]]:
    """The runs that leave a run's line on the way, within the merge distance of it, with the arc where they leave."""
    if not free:
        return []
    elif free:
        heads = np.asarray([lines[id(x)].xy[0] for x in free], dtype=np.float64)
        d, a = points_to_polyline(points_xy=heads, line_xy=own.xy)
        on = (d <= ctx.rules.hubs.merge_m) & (a > 0.0) & (a < cumulative_length(xy=own.xy).item(-1))
        return [(x, float(a[k])) for k, x in enumerate(free) if bool(on[k])]
    else:
        msg = "unreachable: some runs are free or none"
        raise ValueError(msg)


def _head(*, pre: _Path, own: _Path, at: float) -> _Path:
    """The path so far with a run's line up to where a branch leaves it."""
    keep = cumulative_length(xy=own.xy) < at
    return _Path(xy=np.vstack((pre.xy, own.xy[keep])), half=np.concatenate((pre.half, own.half[keep])))


def _overlap_end(*, trunk: _Path, other: _Path) -> float:
    """The arc along the trunk of its last vertex, from the station on, whose belt still overlaps the other path's."""
    d, _ = points_to_polyline(points_xy=trunk.xy, line_xy=other.xy)
    _, k = cKDTree(other.xy).query(trunk.xy)
    apart = np.flatnonzero(d > trunk.half + other.half[k])
    arc = cumulative_length(xy=trunk.xy)
    parted = bool(apart.size)
    if parted:
        return float(arc[max(int(apart[0]) - 1, 0)])
    elif not parted:
        return float(arc[-1])
    else:
        assert_never(parted)


def _foreign_cap(*, ctx: Ctx, built: _Built, at: tuple[str, StationRole], trunk: _Path, tree: list[GenRun]) -> float:
    """The arc along the trunk of the first point where a run outside the paths, a run's last end or a lift ends.

    The stretch above it carries what the move must keep: a run arriving at a top or leaving a bottom, a run's end
    in the networks, another lift's station.
    """
    ref, role = at
    mine = {id(r) for r in tree}
    runs = _join_runs(built=built)
    heads = {_run_ref(run=r, role=role) for r in runs}
    other = _other_role(role=role)
    ends = [p for r in runs if id(r) not in mine for p in (r.run.xy[0], r.run.xy[-1])]
    ends += [_oriented(xy=r.run.xy, role=role)[-1] for r in tree if _run_ref(run=r, role=other) not in heads]
    ends += [
        p
        for sys, line in zip(built.systems, built.placed, strict=True)
        if _station_ref(lift=sys.lift, role=role) != ref
        for p in (line.bottom, line.top)
    ]
    arc = cumulative_length(xy=trunk.xy)
    pts = np.asarray(ends, dtype=np.float64).reshape(-1, 2)
    d, a = points_to_polyline(points_xy=pts, line_xy=trunk.xy)
    on = a[(d <= ctx.rules.hubs.merge_m) & (a > 0.0)]
    return float(np.min(on, initial=arc.item(-1)))


def _moved_to(*, ctx: Ctx, plan: _Plan, built: _Built, tree: _Descent, at: tuple[float, F64]) -> _Built | None:
    """The join with the station at a point for arc s along its trunk, its runs cut there and its lifts built onto it.

    Args:
        ctx: The extension context.
        plan: The station graph.
        built: The join.
        tree: The station's descent.
        at: The arc s, and the station's point (lon, lat): the trunk's point there or the crest beside it.

    Returns:
        The join, or none when a cut run fails its gates or a lift at the new point is refused.
    """
    s, ll = at
    arc = cumulative_length(xy=tree.trunk.xy)
    x = points_at(xy=tree.trunk.xy, arc=arc, at=np.asarray([s]))
    z = elevation(window=ctx.window, lon=ll[None, 0], lat=ll[None, 1]).item(0)
    node = Node(id=tree.ref, lon=ll.item(0), lat=ll.item(1), z=z)
    known = _own_nodes(built=built)
    shared = dict(built.shared)
    merges = dict(built.merges)
    if tree.ref in shared:
        shared[tree.ref] = (shared[tree.ref][0], node)
    elif tree.ref in merges:
        merges[tree.ref] = node
    else:
        msg = "unreachable: a moved station is a new station or a merge node"
        raise ValueError(msg)
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    cut = {id(r): _cut(ctx=ctx, run=r, tree=tree, at=(x, s, node), ends=(known, model)) for r in tree.runs}
    fates = {id(r): [r] for r in _join_runs(built=built)} | {k: v for k, v in cut.items() if v is not None}
    failed = any(v is None for v in cut.values())
    if failed:
        return None
    elif not failed:
        moved = replace(built, shared=shared, merges=merges)
        return _rebuilt(ctx=ctx, plan=plan, built=moved, fates=fates, at=(tree.ref, tree.role, node))
    else:
        assert_never(failed)


def _station_points(*, ctx: Ctx, built: _Built, tree: _Descent, s: float) -> list[F64]:
    """Where a moved station may stand for arc s: the trunk's point, then for a top the crest just before it.

    A trunk point just past a crest lies behind ground its lifts climb over, so each lift's line moves the top back onto
    that crest (`crest_top`), tried where it lies within the merge distance and is not that point itself.

    Args:
        ctx: The extension context.
        built: The join.
        tree: The station's descent.
        s: The arc along the trunk.
    """
    arc = cumulative_length(xy=tree.trunk.xy)
    at = ctx.frame.lonlat_of(xy=points_at(xy=tree.trunk.xy, arc=arc, at=np.asarray([s])))[0, :]
    if tree.role == StationRole.TOP:
        known = _own_nodes(built=built)
        model = working_model(base=ctx.model, proposals=ctx.proposals)
        top = at
        for lift in [sys.lift for sys in built.systems if sys.lift.top == tree.ref]:
            bottom = node_of(nodes=known, model=model, ref=lift.bottom).lonlat
            top = crest_top(window=ctx.window, bottom_ll=bottom, top_ll=top, rules=ctx.rules)
        d = pair_distance(a=top[None, :], b=at[None, :]).item(0)
        other = bool(0.0 < d <= ctx.rules.hubs.merge_m)
        if other:
            return [at, np.asarray(top, dtype=np.float64)]
        elif not other:
            return [at]
        else:
            assert_never(other)
    elif tree.role == StationRole.BOTTOM:
        return [at]
    else:
        assert_never(tree.role)


def _cut(
    *, ctx: Ctx, run: GenRun, tree: _Descent, at: tuple[F64, float, Node], ends: tuple[dict[str, Node], Model]
) -> list[GenRun] | None:
    """A run of the paths once the station moves: as it is below the point, gone above it, else cut there.

    Args:
        ctx: The extension context.
        run: The run.
        tree: The station's descent.
        at: The new point in the frame (1, 2), its arc along the trunk and its node.
        ends: The join's own nodes and the working model, for the run's other end.

    Returns:
        The runs it becomes, none when it neither lies on one side of the point nor passes it, or its cut fails.
    """
    s = at[1]
    line = _oriented(xy=run.run.xy, role=tree.role)
    d, a = points_to_polyline(points_xy=np.vstack((line[:1], line[-1:])), line_xy=tree.trunk.xy)
    reach = np.interp(a, cumulative_length(xy=tree.trunk.xy), tree.trunk.half) + _own_half(ctx=ctx, run=run)
    from_above = _run_ref(run=run, role=tree.role) == tree.ref or bool(d.item(0) <= reach.item(0) and a.item(0) < s)
    gone = from_above and bool(d.item(1) <= reach.item(1) and a.item(1) <= s)
    if not from_above:
        return [run]
    elif gone:
        return []
    elif not gone:
        return _cut_through(ctx=ctx, run=run, tree=tree, at=at, ends=ends)
    else:
        assert_never(gone)


def _own_half(*, ctx: Ctx, run: GenRun) -> float:
    """A run's widest built half-width, m."""
    return float(np.max(run_half(run=run, rules=ctx.rules)))


def _cut_through(
    *, ctx: Ctx, run: GenRun, tree: _Descent, at: tuple[F64, float, Node], ends: tuple[dict[str, Node], Model]
) -> list[GenRun] | None:
    """A run from above the point that goes on below it, cut at the point; none when it passes too far from it."""
    x, s, node = at
    line = _oriented(xy=run.run.xy, role=tree.role)
    dx, ax = points_to_polyline(points_xy=x, line_xy=line)
    width = np.interp(s, cumulative_length(xy=tree.trunk.xy), tree.trunk.half) + _own_half(ctx=ctx, run=run)
    near = bool(dx.item(0) <= width)
    if near:
        kept = np.vstack((x, line[cumulative_length(xy=line) > ax.item(0)]))
        return _snapped_cut(ctx=ctx, run=run, xy=_oriented(xy=kept, role=tree.role), at=(tree.role, node), ends=ends)
    elif not near:
        return None
    else:
        assert_never(near)


def _snapped_cut(
    *, ctx: Ctx, run: GenRun, xy: F64, at: tuple[StationRole, Node], ends: tuple[dict[str, Node], Model]
) -> list[GenRun] | None:
    """A cut run on its line, from the moved top or to the moved bottom, gated there; none when it fails."""
    role, node = at
    known, model = ends
    if role == StationRole.TOP:
        start, end = node, node_of(nodes=known, model=model, ref=run.end)
    elif role == StationRole.BOTTOM:
        start, end = node_of(nodes=known, model=model, ref=run.start), node
    else:
        assert_never(role)
    out = snapped_run(
        ctx=ctx, run=replace(run.run, xy=xy), start=start, end=end, entry_head=node_entry(ctx=ctx, node_id=start.id)
    )
    if out is None:
        return None
    elif isinstance(out, GenRun):
        return [out]
    else:
        assert_never(out)


def _rebuilt(
    *, ctx: Ctx, plan: _Plan, built: _Built, fates: dict[int, list[GenRun]], at: tuple[str, StationRole, Node]
) -> _Built | None:
    """The join with every run as it becomes and every lift at the moved station built again onto it.

    Returns:
        The join, or none when a lift loses its own run, or is refused, leaves the lasso or conflicts there.
    """
    trial = _with_pieces(built=built, final=fates)
    pairs = [_relifted_system(ctx=ctx, plan=plan, built=trial, k=k, at=at) for k in range(len(trial.systems))]
    kept = [p for p in pairs if p is not None]
    whole = len(kept) == len(pairs) and all(
        sys.runs or not was.runs for sys, was in zip(trial.systems, built.systems, strict=True)
    )
    if not whole:
        return None
    elif whole:
        systems = [sys for sys, _ in kept]
        used = {e for r in [*trial.slopes, *(r for sys in systems for r in sys.runs)] for e in (r.start, r.end)}
        used |= {e for sys in systems for e in (sys.lift.bottom, sys.lift.top)}
        return replace(
            trial,
            systems=systems,
            shared={k: v for k, v in trial.shared.items() if k in used},
            merges={k: v for k, v in trial.merges.items() if k in used},
            placed=[line for _, line in kept],
        )
    else:
        assert_never(whole)


def _relifted_system(
    *, ctx: Ctx, plan: _Plan, built: _Built, k: int, at: tuple[str, StationRole, Node]
) -> tuple[System, _Placed] | None:
    """One system of the join with its lift built onto the new node where its station moves, else as it is."""
    ref, role, node = at
    sys, line = built.systems[k], built.placed[k]
    moves = _station_ref(lift=sys.lift, role=role) == ref
    if not moves:
        return sys, line
    elif moves:
        ends = _lift_ends(ctx=ctx, built=built, lift=sys.lift, at=(role, node))
        pa, pb = (ctx.frame.xy_of(lonlat=n.lonlat[None, :])[0, :] for n in ends)
        moved = _Placed(edge=line.edge, bottom=pa, top=pb)
        extra = dict(_NONE)
        for i, other in enumerate(built.systems):
            extra[PLANNED_AS[other.lift.geo.lift_type]] += int(i != k)
        geo = ranked_lift(ctx=ctx, bottom_ll=ends[0].lonlat, top_ll=ends[1].lonlat, extra=extra)
        return _moved_system(ctx=ctx, plan=plan, sys=sys, at=(ends, moved), geo=geo)
    else:
        assert_never(moves)


def _moved_system(
    *, ctx: Ctx, plan: _Plan, sys: System, at: tuple[tuple[Node, Node], _Placed], geo: LiftGeometry | None
) -> tuple[System, _Placed] | None:
    """A system on its new stations and line where its lift is built and the line is clear, else none.

    Owner rule: an aerial tram serves only where neither a chairlift nor a gondola can, so a move that would turn a
    chairlift or gondola into a tram is no move there; the station then steps back towards where it was.
    """
    ends, line = at
    to_tram = isinstance(geo, LiftGeometry) and geo.lift_type not in PREFERRED_TYPES
    was_tram = sys.lift.geo.lift_type not in PREFERRED_TYPES
    if geo is None or not _own_line_ok(ctx=ctx, plan=plan, line=line) or (to_tram and not was_tram):
        return None
    elif isinstance(geo, LiftGeometry):
        return _system(ctx=ctx, ends=ends, runs=sys.runs, geo=geo), line
    else:
        assert_never(geo)


def _lift_ends(*, ctx: Ctx, built: _Built, lift: GenLift, at: tuple[StationRole, Node]) -> tuple[Node, Node]:
    """A lift's bottom and top nodes with its station of a role on a new node."""
    role, node = at
    known = _own_nodes(built=built)
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    if role == StationRole.TOP:
        return node_of(nodes=known, model=model, ref=lift.bottom), node
    elif role == StationRole.BOTTOM:
        return node, node_of(nodes=known, model=model, ref=lift.top)
    else:
        assert_never(role)


def _single_runs(*, ctx: Ctx, built: _Built) -> _Built:
    """The join without a run that a longer run of the join skis along from the same start to past its end.

    Slopelines from one top share their search, so a shorter one often starts a longer one, closer than the run gap;
    the longer run passes its end within the merge distance, a stop (*Walks*), so the shorter run's way down remains.

    Args:
        ctx: The extension context.
        built: The join's systems and runs.
    """
    gap, merge = ctx.rules.calibration.ext_run_gap_m, ctx.rules.hubs.merge_m
    kept: list[GenRun] = []
    final: dict[int, tuple[GenRun, ...]] = {}
    for short in sorted(_join_runs(built=built), key=lambda r: -r.run.m.length):  # each against the longer runs kept
        along = [
            long
            for long in kept
            if long.start == short.start
            and long.run.m.length > short.run.m.length
            and mean_deviation(line_xy=short.run.xy, ref_xy=long.run.xy) <= gap
            and points_to_polyline(points_xy=short.run.xy[-1:], line_xy=long.run.xy)[0].item(0) <= merge
        ]
        if along:
            final[id(short)] = ()
        elif not along:
            final[id(short)] = (short,)
            kept.append(short)
        else:
            msg = "unreachable: a shorter run doubles a longer one or not"
            raise ValueError(msg)
    return _with_pieces(built=built, final=final)


def _merged_runs(*, ctx: Ctx, built: tuple[_Built, list[RouteJob]]) -> Iterator[tuple[_Built, frozenset[int]]]:
    """The join with each run that braids with or lies beside a kept run riding that run between its pieces.

    A run crossing a kept one twice rides it from the first crossing to the last unless it passes its end within the
    merge distance; a run whose piece fails the gates is left out, in each order `merged_runs` tries.

    Args:
        ctx: The extension context.
        built: The join's systems and runs, and the list that collects the crossings not routed yet.

    Yields:
        The join with each braiding run in its pieces and the nodes where they meet the other runs, without the runs
        left out, and the identities of those runs, per order.
    """
    join, missing = built

    def fresh() -> Merging:
        return _piste_state(
            ctx=ctx, nodes={k: v for k, (_, v) in join.shared.items()}, merges=(dict(join.merges), missing)
        )

    for m in merged_runs(ctx=ctx, fresh=fresh, runs=_join_runs(built=join)):
        yield replace(_with_pieces(built=join, final=m.pieces), merges=m.state.merges), m.lost


def _with_pieces(*, built: _Built, final: Mapping[int, Sequence[GenRun]]) -> _Built:
    """The join with each of its runs replaced by what it becomes, keyed by the run's identity."""
    return replace(
        built,
        systems=[_with_own(sys=sys, runs=tuple(p for r in sys.runs for p in final[id(r)])) for sys in built.systems],
        slopes=[p for r in built.slopes for p in final[id(r)]],
    )


def _with_own(*, sys: System, runs: tuple[GenRun, ...]) -> System:
    """A join's system holding these runs, every one of them its lift's own way down."""
    return replace(sys, runs=runs, own=len(runs))


def _piste_state(*, ctx: Ctx, nodes: dict[str, Node], merges: tuple[dict[str, Node], list[RouteJob]]) -> Merging:
    """The lines and belts of every run of the design and of the joins so far, which a run of a join is compared with.

    Args:
        ctx: The extension context.
        nodes: The join's own nodes.
        merges: The join's merge nodes so far, and the list that collects the crossings not routed yet.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    return Merging(
        model=model,
        nodes=nodes,
        merges=merges[0],
        belts=design_belts(model=model, window=ctx.window, rules=ctx.rules, cache=ctx.cache, frame=ctx.frame),
        gauge=piste_gauge(ctx=ctx),
        prefix=_MERGE_PREFIX,
        refused=[],
        missing=merges[1],
    )


def _note_deficits(*, ctx: Ctx, plan: _Plan, search: ChainSearch, edges: list[int]) -> None:
    """Rank routed runs by how far they fall short of a glide on graded ground: 1 - exp(-push / noise) L / (L + L_e).

    The push a skier at rest adds (*Glide rule*) is measured against the terrain's height noise and L / (L + L_e) is
    the share of normal grading (*Earthwork*); a run routed blue or red drops its black term.

    Args:
        ctx: The extension context.
        plan: The station graph with the routed runs.
        search: The pair's search; receives the deficits and the black terms.
        edges: The systems just verified.
    """
    noise = ctx.rules.hubs.level_eps_m
    routed = [(k, r) for k in edges if isinstance(r := plan.runs[k], RoutedRun)]  # a failed run leaves the search
    for k, run in routed:
        graded = graded_share(runs=[(run.m, run.routed_as)], rules=ctx.rules)
        search.deficit[k] = -math.expm1(-push_head(m=run.m, entry_head=AT_REST) / noise + math.log(graded))
        search.hard[k] = float(is_black(run_class=run.label))
    search.restart()  # a routed run's deficit and black term lie at or below the largest ones they held before


def _joined(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> tuple[Proposal, _Design]:
    """A built join as one proposal, which must join its networks, with the design grown with it.

    The design grown with the whole join is the minimal join's where no system is dropped, so it is grown only once.

    Raises:
        ContractError: The built join does not join the networks.
    """
    prop = _to_proposal(ctx=ctx, plan=plan, built=built)
    whole = grown_with(ctx=ctx, prop=prop)
    merged = _crosses(graph=whole.graph, pair=pair)
    if not merged:
        msg = "a join of lifts with their own runs and of runs skied alone does not join the networks it links"
        raise ContractError(msg)
    elif merged:
        kept = _minimal(ctx=ctx, pair=pair, built=built, prop=prop)
        dropped = len(kept.lifts) < len(prop.lifts)
        if dropped:
            design = grown_with(ctx=ctx, prop=kept)
            return kept, (design.model, design.graph)
        elif not dropped:
            return kept, (whole.model, whole.graph)
        else:
            assert_never(dropped)
    else:
        assert_never(merged)


def _minimal(*, ctx: Ctx, pair: _Join, built: _Built, prop: Proposal) -> Proposal:
    """The join without every system no way of it needs: one whose removal keeps the networks joined is dropped.

    A join is the fewest lifts the search found, but a system can still lie beside every way across, a lift that serves
    nothing of the join; each is tried last first, so the join stays one network both ways and is never lost.
    """
    keep = list(range(len(built.systems)))
    for k in reversed(range(len(built.systems))):
        trial = [i for i in keep if i != k]
        needless = _joins_pair(ctx=ctx, pair=pair, prop=_systems_of(built=built, prop=prop, keep=trial))
        if needless:
            keep = trial
        elif not needless:
            pass  # a way of the join needs the system
        else:
            assert_never(needless)
    kept = _systems_of(built=built, prop=prop, keep=keep)
    return replace(kept, depends_on=depends(ctx=ctx, prop=kept))


def _systems_of(*, built: _Built, prop: Proposal, keep: list[int]) -> Proposal:
    """A join's proposal with only the given systems, each with its lift and own runs, and every run skied alone."""
    ends = np.cumsum([0, *(len(sys.runs) for sys in built.systems)])
    own = [r for i in keep for r in prop.runs[ends[i] : ends[i + 1]]]
    return _used_nodes(
        prop=replace(prop, runs=(*own, *prop.runs[ends[-1] :]), lifts=tuple(prop.lifts[i] for i in keep))
    )


def _count(*, ctx: Ctx, prop: Proposal, by: int) -> None:
    """Count a join's lifts into the generated type mix, or out of it again.

    Args:
        ctx: The extension context.
        prop: The join.
        by: +1 to count the lifts in, -1 to count them out.
    """
    for lift in prop.lifts:
        ctx.n_generated[PLANNED_AS[lift.geo.lift_type]] += by  # the mix counts a lift by its planned type


def _then_rest(
    *, ctx: Ctx, plan: _Plan, prop: Proposal, earlier: list[_Placed], progress: Progress
) -> Generator[RouteBatch, list[F64 | None], frozenset[int] | None]:
    """Admit a join and join the rest; the join is taken back when the rest cannot be joined.

    Args:
        ctx: The extension context.
        plan: The station graph.
        prop: The join.
        earlier: The lifts of every join so far, this one's included.
        progress: The progress sink.

    Returns:
        None once one network remains, else the lifts of the joins so far that were in the way.
    """
    ctx.proposals.append(prop)
    _count(ctx=ctx, prop=prop, by=1)
    below = yield from _join_rest(ctx=ctx, plan=plan, earlier=earlier, progress=progress)
    if isinstance(below, frozenset):
        ctx.proposals.pop()
        _count(ctx=ctx, prop=prop, by=-1)
    elif below is None:
        pass  # the rest joins on this join
    else:
        assert_never(below)
    return below


def _join_rest(
    *, ctx: Ctx, plan: _Plan, earlier: list[_Placed], progress: Progress
) -> Generator[RouteBatch, list[F64 | None], frozenset[int] | None]:
    """Join the networks left pair by pair, the largest pair first, backtracking over the joins.

    When the rest cannot be joined and this join's lifts blocked chains the rest tried, the join is searched again for
    its cheapest chain without all of them; otherwise the next pair goes first. Each repeat excludes the chain before.

    Args:
        ctx: The extension context; its proposals receive the joins.
        plan: The station graph.
        earlier: The lifts of the joins so far.
        progress: The progress sink.

    Returns:
        None once one network remains, else the lifts of the joins so far that were in the way.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    comps = _groups(ctx=ctx, model=model, comps=components(ctx=ctx, model=model), two_way=plan.two_way)
    if len(comps) < MIN_NETWORKS:
        return None
    elif len(comps) >= MIN_NETWORKS:
        return (yield from _join_pairs(ctx=ctx, plan=plan, comps=comps, earlier=earlier, progress=progress))
    else:
        msg = "unreachable: the networks left are one or more"
        raise ValueError(msg)


def _join_pairs(
    *, ctx: Ctx, plan: _Plan, comps: list[set[str]], earlier: list[_Placed], progress: Progress
) -> Generator[RouteBatch, list[F64 | None], frozenset[int] | None]:
    """Join two or more networks pair by pair, the largest pair first, backtracking over the joins of `_join_rest`."""
    in_way: set[int] = set()
    for a, b in combinations(comps, 2):
        found = yield from _join_pair(ctx=ctx, plan=plan, pair=(a, b), earlier=earlier, progress=progress)
        if found is None:
            return None
        elif isinstance(found, tuple):
            chained, blocked = found
            in_way |= blocked
        else:
            assert_never(found)
        below: frozenset[int] | None = frozenset()
        two_way = plan.two_way and not chained
        if two_way:
            below = yield from _two_way_rest(
                ctx=ctx, plan=plan, pair=_Join(a=a, b=b, forbidden=(), earlier=earlier), progress=progress
            )
        elif not two_way:
            pass  # no two-way lifts yet, or a chain of systems was tried
        else:
            assert_never(two_way)
        if below is None:
            return None
        elif isinstance(below, frozenset):
            in_way |= below
        else:
            assert_never(below)
    return frozenset(in_way)


def _join_pair(
    *, ctx: Ctx, plan: _Plan, pair: tuple[set[str], set[str]], earlier: list[_Placed], progress: Progress
) -> Generator[RouteBatch, list[F64 | None], tuple[bool, set[int]] | None]:
    """Join one pair and the rest, repeating without this join's lifts that blocked the rest.

    Returns:
        None once one network remains, else whether some chain of systems joins the pair and the lifts in the way.
    """
    a, b = pair
    in_way: set[int] = set()
    forbidden: list[frozenset[int]] = []
    chained = False  # whether some chain of systems joins the pair
    while True:
        out = yield from _join(
            ctx=ctx, plan=plan, pair=_Join(a=a, b=b, forbidden=tuple(forbidden), earlier=earlier), progress=progress
        )
        in_way |= out.in_way
        if out.joined is None:
            break
        elif isinstance(out.joined, Proposal):
            chained = True
            placed = [*earlier, *out.placed]
            below = yield from _then_rest(ctx=ctx, plan=plan, prop=out.joined, earlier=placed, progress=progress)
        else:
            assert_never(out.joined)
        if below is None:
            return None
        elif isinstance(below, frozenset):
            mine = below & {p.edge for p in out.placed}
            in_way |= below - mine
        else:
            assert_never(below)
        if not mine:
            break
        elif mine:
            forbidden.append(mine)
        else:
            msg = "unreachable: this join's lifts were in the way or not"
            raise ValueError(msg)
    return chained, in_way


def _add_transport(*, ctx: Ctx, plan: _Plan) -> None:
    """Add to the plan the lines whose run cannot glide, which only a two-way lift ridden down may serve.

    They join the systems after every other, so no index the search has used moves, and the search for chains of
    systems never takes them, since none has a run of its own.
    """
    extra = systems_of(ctx=ctx, st=plan.stations, measured=plan.drifts, gliding=False)
    first = plan.edges.low.size
    e = plan.edges
    plan.edges = SystemEdges(
        low=np.concatenate((e.low, extra.low)),
        high=np.concatenate((e.high, extra.high)),
        liftable=np.concatenate((e.liftable, extra.liftable)),
        preferred=np.concatenate((e.preferred, extra.preferred)),
        rarity=np.concatenate((e.rarity, extra.rarity)),
    )
    plan.visible = np.concatenate((plan.visible, np.zeros(extra.low.size, dtype=np.bool_)))
    plan.by_top = _ByTop.of(high=plan.edges.high, stations=plan.stations.z.size)
    no_lift = {first + k for k in np.flatnonzero(~extra.liftable).tolist()}
    plan.lift_checked |= no_lift
    plan.liftless |= no_lift
    plan.transport = frozenset(range(first, plan.edges.low.size))


def _groups(*, ctx: Ctx, model: Model, comps: list[set[str]], two_way: bool) -> list[set[str]]:
    """The groups still to join: the networks, and in the last resort those two-way lifts ridden down already join.

    A join by two-way lifts makes its networks one only with the rides down, so the networks it links are one group.
    """
    if not two_way:
        return comps
    elif two_way:
        graph = build_graph(model=model, window=ctx.window, rules=ctx.rules)
        labels = scc_labels(graph=graph)
        by: dict[int, set[str]] = {}
        for comp in comps:
            by.setdefault(int(labels.item(graph.index(node_id=min(comp)))), set()).update(comp)
        return sorted(by.values(), key=lambda g: (-len(g), min(g)))
    else:
        assert_never(two_way)


def _two_way_rest(
    *, ctx: Ctx, plan: _Plan, pair: _Join, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], frozenset[int] | None]:
    """Join a pair no chain of systems joins by two-way lifts, then the rest, the join taken back when the rest fails.

    Returns:
        None once one network remains, else the lifts of the joins so far that were in the way.
    """
    out = _two_way_join(ctx=ctx, plan=plan, pair=pair)
    if out.joined is None:
        return frozenset()
    elif isinstance(out.joined, Proposal):
        placed = [*pair.earlier, *out.placed]
        return (yield from _then_rest(ctx=ctx, plan=plan, prop=out.joined, earlier=placed, progress=progress))
    else:
        assert_never(out.joined)


def connect_networks(*, ctx: Ctx, progress: Progress) -> Generator[RouteBatch, list[F64 | None], bool]:
    """Join the networks in the lasso into one: by systems and runs, else in part by two-way lifts ridden down.

    Every joining lift counts toward the generated type mix. Where no sequence of joins by systems and runs ends with
    one network, the same search over join orders runs again, a pair no chain of systems joins by two-way lifts.

    Args:
        ctx: The extension context; its proposals receive the joins.
        progress: The progress sink.

    Returns:
        Whether one network remains; false only when not even a two-way lift fits inside the lasso.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    plan = _plan(ctx=ctx, model=model, nets=components(ctx=ctx, model=model))
    below = yield from _join_rest(ctx=ctx, plan=plan, earlier=[], progress=progress)
    if isinstance(below, frozenset):
        # The last resort: the same search over join orders, a pair no chain of systems joins joined by two-way lifts,
        # which may also take the lines whose run cannot glide, measured only now.
        _add_transport(ctx=ctx, plan=plan)
        plan.two_way = True
        below = yield from _join_rest(ctx=ctx, plan=plan, earlier=[], progress=progress)
    elif below is None:
        pass  # every network is joined by chains of systems
    else:
        assert_never(below)
    joined = below is None
    if joined:
        yield from _further_from_tops(ctx=ctx, plan=plan, progress=progress)
    elif not joined:
        pass  # no join is proposed, so no top of one opens runs
    else:
        assert_never(joined)
    progress.advance(stage=Stage.CONNECT, done=1, total=1)
    return joined


# --- further runs from the new tops (owner rule: the fewest lifts, the runs as varied as the terrain offers) --------


# Owner rule: a further run of a join is blue or red; black serves only where a join's own run needs it.
_FURTHER_CLASSES: Final = (RunClass.BLUE, RunClass.RED)
_W = TypeVar("_W")  # what an offered way from a top is
_W_contra = TypeVar("_W_contra", contravariant=True)


class _Holds(Protocol[_W_contra]):
    """Whether an offered way from a top holds as a piste of its own, which it then is."""

    def __call__(self, *, what: _W_contra, ways: list[tuple[F64, float]]) -> bool:
        """Whether the way holds beside the ways kept at the top, each a line and its half-width there."""
        ...


def _every_way(*, what: object, ways: list[tuple[F64, float]]) -> bool:
    """Every offered slopeline holds: whether it is a piste of its own is decided on its final line once routed."""
    del what, ways
    return True


def _further_from_tops(*, ctx: Ctx, plan: _Plan, progress: Progress) -> Routing:
    """Add to every join, from each of its new tops, the blue and red runs the terrain offers in every other direction.

    Each slopeline runs from the top down to where it first meets what its join builds on; all are routed in one
    batch, and each join then keeps those that leave the top apart from its runs, as pistes of their own.

    Args:
        ctx: The extension context; its proposals receive the runs.
        plan: The station graph, counting the routing rounds of the progress bar.
        progress: The progress sink.
    """
    # Owner rule: a join whose lifts skiers ride down, the way-back check finding no way back, has no slope of its own,
    # so its tops open none.
    sloped = [i for i, prop in enumerate(ctx.proposals) if not prop.ridden_down]
    offers = [_offers_of(ctx=ctx, prop=ctx.proposals[i]) for i in sloped]
    report = _round_report(plan=plan, progress=progress)
    yield from route_all(ctx=ctx, traces=[t for tops in offers for _, o in tops for t in o], report=report)
    # A further run is kept only where it braids with nothing, so it needs no crossing.
    state = _piste_state(ctx=ctx, nodes={}, merges=({}, []))
    for i, tops in zip(sloped, offers, strict=True):
        ctx.proposals[i] = _with_further(ctx=ctx, prop=ctx.proposals[i], tops=tops, state=state)


def _built_on(*, ctx: Ctx, prop: Proposal) -> Model:
    """The design with a join and the joins it builds on: a run of the join ends on these, so it needs no other."""
    return working_model(base=ctx.model, proposals=[*(q for q in ctx.proposals if q.id in prop.depends_on), prop])


def _meeting_cells(*, ctx: Ctx, model: Model, top: str) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The planning cells within the merge distance of a design's nodes and runs, where a run ending there meets them.

    A node within the merge distance of a run's interior is a stop of it (*Walks*); the lines are sampled at the
    terrain's cell size, the resolution of every position.

    Args:
        ctx: The extension context.
        model: The design.
        top: The top whose runs are told apart.

    Returns:
        The cells near its nodes and the runs not leaving the top, and the cells near the runs leaving it.
    """
    cell = FrameGround(window=ctx.window, frame=ctx.frame).cell_m
    lines = {sl.id: resample(xy=ctx.frame.xy_of(lonlat=sl.coords[:, :2]), step=cell) for sl in model.slopes.values()}
    leaving = {sl.id for sl in model.slopes.values() if sl.nodes[0] == top}
    nodes = ctx.frame.xy_of(lonlat=model.lonlats(ids=sorted(model.nodes)))
    rest = [nodes, *(xy for k, xy in lines.items() if k not in leaving)]
    own = [np.zeros((0, 2)), *(xy for k, xy in lines.items() if k in leaving)]
    merge = ctx.rules.hubs.merge_m
    return cells_near(pg=ctx.pg, xy=np.vstack(rest), radius=merge), cells_near(
        pg=ctx.pg, xy=np.vstack(own), radius=merge
    )


def _first_meeting(*, path: NDArray[np.intp], meets: NDArray[np.bool_]) -> NDArray[np.intp] | None:
    """A slopeline up to the first cell where it meets the design again after leaving it, or None where it never does.

    A slopeline from a top that never leaves the design runs along a piste; once it has left, the first place it meets
    the design again is where its run joins it, since a run that meets another one merges with it.
    """
    on = meets[path]
    met = np.flatnonzero(on & np.maximum.accumulate(~on))
    if not met.size:
        return None
    elif met.size:
        return path[: met.item(0) + 1]
    else:
        msg = "unreachable: a slopeline meets the design again or not"
        raise ValueError(msg)


def _heading(*, xy: F64) -> F64:
    """The unit direction in which a line leaves its start: towards its point the short window down it, or its end."""
    arc = cumulative_length(xy=xy)
    d = points_at(xy=xy, arc=arc, at=np.asarray([min(STEEP_SHORT_M, arc.item(-1))]))[0, :] - xy[0, :]
    return np.asarray(d / np.hypot(d[0], d[1]), dtype=np.float64)


def _apart(*, heading: F64, others: list[F64]) -> float:
    """How far apart a heading is from the nearest of others, at least one: |u - v| = 2 sin(angle / 2)."""
    return min(float(np.hypot(*(heading - o))) for o in others)


def _farthest(*, lines: list[F64], heads: list[F64]) -> int:
    """The line whose heading lies farthest from every heading of `heads`; the first line where there are none yet."""
    if not heads:
        return 0
    elif heads:
        return max(range(len(lines)), key=lambda j: _apart(heading=_heading(xy=lines[j]), others=heads))
    else:
        msg = "unreachable: some headings are kept or none"
        raise ValueError(msg)


def _parts_from(*, run: tuple[F64, float], other: tuple[F64, float]) -> bool:
    """Whether two runs from one top leave it apart: their straight belts part within the short window.

    Two lines leaving one point at the angle a lie 2 s sin(a / 2) apart s down them, so belts of half-widths h and h'
    part within the short window W where 2 sin(a / 2) > (h + h') / W (*One piste per run*): a genuinely other way.

    Args:
        run: The run's line and its built half-width at the top, m.
        other: The same for the other run.
    """
    ways = _apart(heading=_heading(xy=run[0]), others=[_heading(xy=other[0])])
    return ways > (run[1] + other[1]) / STEEP_SHORT_M


def _offers_of(*, ctx: Ctx, prop: Proposal) -> list[tuple[GenLift, list[Trace]]]:
    """Each new top of a join with the slopelines it offers, on the run fields of what the join builds on.

    The fields lead to what the join builds on but the top's own runs, which would end every way beside them at once;
    a way that runs into one of them lower down is that run's piste, which the one-piste rule tells on its final line.

    Args:
        ctx: The extension context.
        prop: The join.
    """
    model = _built_on(ctx=ctx, prop=prop)
    out: list[tuple[GenLift, list[Trace]]] = []
    # One lift per new top station of the join: a top that is a node of the join itself, not of the design.
    for x in {x.top: x for x in prop.lifts if x.top in prop.nodes}.values():
        meets = _meeting_cells(ctx=ctx, model=model, top=x.top)
        sources = np.flatnonzero(meets[0])
        fields = {c: run_field(pg=ctx.pg, sources=sources, run_class=c, reverse=True) for c in _FURTHER_CLASSES}
        out.append((x, _offered(ctx=ctx, prop=prop, lift=x, at=(*meets, fields))))
    return out


def _offered(
    *,
    ctx: Ctx,
    prop: Proposal,
    lift: GenLift,
    at: tuple[NDArray[np.bool_], NDArray[np.bool_], dict[RunClass, RunField]],
) -> list[Trace]:
    """The blue and red slopelines from a join's new top, one per way a skier of the class leaves it.

    Per class and kind of `_class_lines` the farthest way from the top's runs comes first, each kept by `_apart_first`
    with the class's narrowest belt, so a line one piste with a kept way is never routed.

    Args:
        ctx: The extension context.
        prop: The join.
        lift: The lift whose top it is.
        at: The planning cells where a run meets what the join builds on but the top's runs, those where it meets
            the top's runs, and the run field of each class to the first.
    """
    pg = ctx.pg
    top = prop.nodes[lift.top]
    source = pg.cells_of(xy=ctx.frame.xy_of(lonlat=top.lonlat[None, :])).item(0)
    kept = [_belt_at_top(ctx=ctx, run=r) for r in prop.runs if r.start == lift.top]
    out: list[Trace] = []
    for cls in _FURTHER_CLASSES:
        narrowest = belt_half(cross_slope=np.zeros(1), run_class=cls, runs=ctx.rules.runs).item(0)
        for paths in _class_lines(ctx=ctx, top=(source, top.z), cls=cls, at=at):
            unique = {p.tobytes(): p for p in paths}
            out += _apart_first(
                offers=[(pg.xy(cells=p), narrowest, (p, cls)) for p in unique.values()],
                kept=kept,
                holds=_every_way,
            )
    return out


def _class_lines(
    *,
    ctx: Ctx,
    top: tuple[int, float],
    cls: RunClass,
    at: tuple[NDArray[np.bool_], NDArray[np.bool_], dict[RunClass, RunField]],
) -> tuple[list[NDArray[np.intp]], list[NDArray[np.intp]]]:
    """The slopelines of a class from a top, of two kinds: one per way off it, one per place below that a run meets.

    A way off is one step onto a king neighbour, then the class's field down to where it meets what the join builds on;
    a place below lies on the top's least-cost slopeline, cut where it first meets the design again.

    Args:
        ctx: The extension context.
        top: The top's planning cell and height.
        cls: The class.
        at: The meeting cells but the top's runs, those of the top's runs, and the run field of each class.
    """
    pg = ctx.pg
    meets, own, fields = at
    source, z = top
    anywhere = meets | own
    graph = pg.ski[cls][0]
    off = graph.indices[graph.indptr[source] : graph.indptr[source + 1]]
    ways = off[~anywhere[off] & np.isfinite(fields[cls].dist[off])]
    fan = [np.concatenate(([source], path)) for path in fields[cls].traces(cells=ways.astype(np.intp))]
    lower = np.flatnonzero(anywhere & (pg.z(cells=np.arange(pg.n)) < z))
    tree = [
        _first_meeting(path=path, meets=anywhere)
        for path, _ in slopelines_below(ctx=ctx, source=source, targets=lower, classes=(cls,))
    ]
    return fan, [t for t in tree if t is not None]


def _belt_at_top(*, ctx: Ctx, run: GenRun) -> tuple[F64, float]:
    """A run's line and its built half-width at its start, m."""
    return run.run.xy, run_half(run=run, rules=ctx.rules).item(0)


def _apart_first(*, offers: list[tuple[F64, float, _W]], kept: list[tuple[F64, float]], holds: _Holds[_W]) -> list[_W]:
    """The offered ways from one top that are ways of their own, the one leaving farthest from the ways kept first.

    Other faces first: each time the offer whose heading lies farthest from every way kept is taken, and kept when it
    leaves the top apart from each of them and holds; a way kept counts for the next.

    Args:
        offers: Each offer's line from the top, its built half-width there and what it is.
        kept: The top's ways so far, line and half-width at the top.
        holds: Whether an offer holds as a piste of its own, which it then is.

    Returns:
        What the kept offers are, in the order kept.
    """
    ways = list(kept)
    left = list(offers)
    out: list[_W] = []
    while left:
        heads = [_heading(xy=w) for w, _ in ways]
        xy, half, what = left.pop(_farthest(lines=[o[0] for o in left], heads=heads))
        own = all(_parts_from(run=(xy, half), other=w) for w in ways)
        fits = own and holds(what=what, ways=ways)
        if fits:
            ways.append((xy, half))
            out.append(what)
        elif not fits:
            pass  # one piste with a way kept, or that way again: the kept way carries the skier
        else:
            assert_never(fits)
    return out


def _with_further(*, ctx: Ctx, prop: Proposal, tops: list[tuple[GenLift, list[Trace]]], state: Merging) -> Proposal:
    """A join with the further runs of its new tops that are pistes of their own, each blue or red.

    `_apart_first` keeps the routed runs that are ways of their own and braid with no run of the design or the joins,
    each counting for the next, so no two kept runs are one piste and none is left in pieces.

    Args:
        ctx: The extension context.
        prop: The join.
        tops: Each new top's lift with its offered slopelines, all routed.
        state: The lines and belts of every run so far; receives the kept runs.
    """
    model = _built_on(ctx=ctx, prop=prop)
    fresh: dict[str, Node] = {}
    added: list[GenRun] = []

    def holds(*, what: GenRun, ways: list[tuple[F64, float]]) -> bool:
        gap = ctx.rules.calibration.ext_run_gap_m
        distinct = all(mean_deviation(line_xy=what.run.xy, ref_xy=w) > gap for w, _ in ways)
        half, braid = braid_of(ctx=ctx, state=state, run=what)
        alone = distinct and braid is None
        if alone:
            state.belts.append((what.run.xy, half))
        elif not alone:
            pass  # the way of a run at the top again, or one piste with a run of the design or of the joins
        else:
            assert_never(alone)
        return alone

    for lift, offered in tops:
        stations = SystemStations(pattern=Pattern.NEW_TOP, fresh=lift.top, near=lift.bottom)
        routed = [route_trace(ctx=ctx, cells=cells, run_class=cls) for cells, cls in offered]
        made = [
            g
            for r in routed
            if isinstance(r, RoutedRun)
            for g in further_runs(ctx=ctx, model=model, nodes=fresh, runs_in=[r], stations=stations)
            if not is_black(run_class=g.run.label)
        ]
        added += _apart_first(
            offers=[(*_belt_at_top(ctx=ctx, run=g), g) for g in made],
            kept=[_belt_at_top(ctx=ctx, run=r) for r in prop.runs if r.start == lift.top],
            holds=holds,
        )
    return _with_runs(prop=prop, runs=added, fresh=fresh)


def _with_runs(*, prop: Proposal, runs: list[GenRun], fresh: dict[str, Node]) -> Proposal:
    """A join with further runs added, the new nodes they end at moved into it under ids no system of it uses."""
    pid = f"{prop.id}:{len(prop.lifts)}"  # its systems' nodes are named by their index, below the lift count
    names = {r.end: r.end for r in runs} | {k: proposal_ref(pid=pid, ref=k) for k in fresh}
    ends = {names[r.end] for r in runs}
    nodes = {names[k]: replace(v, id=names[k]) for k, v in fresh.items() if names[k] in ends}
    moved = [GenRun(start=r.start, end=names[r.end], lonlat=r.lonlat, run=r.run) for r in runs]
    return replace(prop, nodes=prop.nodes | nodes, runs=(*prop.runs, *moved))


def _two_way_path(
    *, plan: _Plan, ends: tuple[NDArray[np.intp], NDArray[np.intp]], failed: set[int]
) -> tuple[float, list[int]] | None:
    """The fewest two-way lifts from a station of one group to one of the other, ridden either way.

    A lift arc costs as in the chain search, one per lift and less than one lift in rarity over the whole path.

    Args:
        plan: The station graph.
        ends: The stations of the first and of the second group.
        failed: Systems the path may not use.

    Returns:
        The path's cost and its systems in order, or None when the stations are not linked by liftable lines.
    """
    src, dst = ends
    if not src.size or not dst.size:
        return None
    elif src.size and dst.size:
        graph, arcs = _two_way_arcs(plan=plan, failed=failed)
        dist, pred, _ = dijkstra(graph, indices=src, min_only=True, return_predecessors=True)
        best = int(dst[np.argmin(dist[dst])])
        reached = bool(np.isfinite(dist[best]))
        if not reached:
            return None
        elif reached:
            stations = [best]
            while int(pred[stations[-1]]) >= 0:
                stations.append(int(pred[stations[-1]]))
            return float(dist[best]), [_two_way_system(arcs=arcs, ends=(a, b)) for a, b in pairwise(stations)]
        else:
            assert_never(reached)
    else:
        msg = "unreachable: both groups have stations or not"
        raise ValueError(msg)


def _two_way_arcs(
    *, plan: _Plan, failed: set[int]
) -> tuple[csr_array[np.float64, tuple[int, int]], tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]]:
    """The undirected graph of the liftable systems left, and those systems with their bottom and top stations.

    Args:
        plan: The station graph.
        failed: Systems whose lift cannot be built as a two-way lift.

    Returns:
        The graph over the stations, and the systems, their bottoms and their tops.
    """
    edges = plan.edges
    n = plan.stations.z.size
    out = plan.liftless | failed
    gone = np.zeros(edges.low.size, dtype=np.bool_)
    gone[np.fromiter(out, dtype=np.intp, count=len(out))] = True
    ks = np.flatnonzero(edges.liftable & ~gone)
    # The chain search's lift arc cost; a two-way lift has no run of its own, so no run deficit.
    w = _lift_arc_cost(
        share=_rarity_share(rarity=edges.rarity)[ks], deficit=np.zeros(ks.size, dtype=np.float64), arcs=2.0 * n + 1.0
    )
    lo, hi = edges.low[ks], edges.high[ks]
    graph = csr_array((np.concatenate((w, w)), (np.concatenate((lo, hi)), np.concatenate((hi, lo)))), shape=(n, n))
    return graph, (ks, lo, hi)


def _two_way_system(*, arcs: tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]], ends: tuple[int, int]) -> int:
    """The one system of the two-way graph between two stations, whichever way round the path rides it."""
    ks, lo, hi = arcs
    a, b = ends
    return int(ks[np.flatnonzero(((lo == a) & (hi == b)) | ((lo == b) & (hi == a))).item(0)])


def _two_way_join(*, ctx: Ctx, plan: _Plan, pair: _Join) -> _Outcome:
    """The join of two groups by the fewest two-way lifts that skiers ride up and down, without runs of their own.

    The last resort where no chain of systems joins: each lift is a generatable two-way type its line admits, its
    stations inside the lasso and in conflict with no lift of an earlier join or of its own path; where no such path
    exists, the two-way lifts a user could place (`_placed_join`).

    Args:
        ctx: The extension context.
        plan: The station graph.
        pair: The groups to join.

    Returns:
        The joining proposal, or none only where not even a placed lift fits.

    Raises:
        ContractError: The built lifts do not join the groups.
    """
    built = _two_way_lifts(ctx=ctx, plan=plan, pair=pair)
    if built is None:
        return _Outcome(joined=None, placed=[], in_way=frozenset())
    elif isinstance(built, _Built):
        # Owner rule: its lifts ride down where the way-back check finds no way back, as every lift a lasso tool builds.
        drafted = _to_proposal(ctx=ctx, plan=plan, built=built)
        raw = with_ways_back(ctx=ctx, prop=drafted, on=ctx.proposals)
        prop = replace(raw, depends_on=depends(ctx=ctx, prop=raw))
        joined = working_model(base=ctx.model, proposals=[*ctx.proposals, prop])
        graph = build_graph(model=joined, window=ctx.window, rules=ctx.rules)
        merged = _merged(graph=graph, labels=scc_labels(graph=graph), a=pair.a, b=pair.b)
        if not merged:
            msg = "a chain of two-way lifts does not join the networks it links"
            raise ContractError(msg)
        elif merged:
            return _Outcome(joined=prop, placed=built.placed, in_way=frozenset())
        else:
            assert_never(merged)
    else:
        assert_never(built)


def _two_way_lifts(*, ctx: Ctx, plan: _Plan, pair: _Join) -> _Built | None:
    """The cheapest path of two-way lifts the planner proposes between two groups, else the lifts a user could place."""
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    node_at, ends = _ends(model=model, plan=plan, pair=pair)
    built = _two_way_search(ctx=ctx, plan=plan, ends=ends, node_at=node_at, earlier=pair.earlier)
    if built is None:
        return _placed_join(ctx=ctx, plan=plan, pair=pair)
    elif isinstance(built, _Built):
        return built
    else:
        assert_never(built)


def _two_way_search(
    *,
    ctx: Ctx,
    plan: _Plan,
    ends: tuple[NDArray[np.intp], NDArray[np.intp]],
    node_at: dict[int, Node],
    earlier: list[_Placed],
) -> _Built | None:
    """The cheapest path of two-way lifts that can all be built, or None when none can.

    A lift no two-way lift serves leaves every path. Two lifts of one path in conflict leave neither for good: every
    path keeps at most one of them, so the search branches, each branch without one of them, cheapest branch first.

    Args:
        ctx: The extension context.
        plan: The station graph.
        ends: The stations of the first and of the second group.
        node_at: The joined groups' nodes by station.
        earlier: The lifts of the joins before this one.
    """
    failed: set[int] = set()  # systems no two-way lift serves, on whatever path
    order = count()
    queue: list[tuple[float, int, frozenset[int]]] = [(0.0, next(order), frozenset())]
    seen: set[frozenset[int]] = {frozenset()}
    while queue:
        cost, _, banned = heapq.heappop(queue)
        found = _two_way_path(plan=plan, ends=ends, failed=failed | banned)
        if found is None:
            continue
        elif found[0] > cost:  # dearer than the bound it was queued at: back in line at its cost
            heapq.heappush(queue, (found[0], next(order), banned))
        elif found[0] <= cost:
            attempt = _two_way_built(ctx=ctx, plan=plan, path=found[1], node_at=node_at, earlier=earlier)
            if not attempt.failed:
                return attempt
            elif attempt.failed:
                failed |= attempt.liftless
                again = bool(attempt.liftless)
                if again:  # the same branch again, without the lifts no path can hold
                    heapq.heappush(queue, (cost, next(order), banned))
                elif not again:
                    pass  # no lift failed its line
                else:
                    assert_never(again)
                _branch(queue=queue, seen=seen, banned=banned, pairs=attempt.pairs, at=(cost, order))
            else:
                assert_never(attempt.failed)
        else:
            msg = "unreachable: a path is found within its bound, beyond it or not at all"
            raise ValueError(msg)
    return None


def _branch(
    *,
    queue: list[tuple[float, int, frozenset[int]]],
    seen: set[frozenset[int]],
    banned: frozenset[int],
    pairs: list[frozenset[int]],
    at: tuple[float, "count[int]"],
) -> None:
    """Queue one branch per lift of the first conflicting pair, each without that lift, at the cost bound `at`."""
    cost, order = at
    for child in [c for c in (banned | {k} for k in sorted(frozenset[int]().union(*pairs[:1]))) if c not in seen]:
        seen.add(child)
        heapq.heappush(queue, (cost, next(order), child))


def _two_way_lift(
    *, ctx: Ctx, plan: _Plan, ends: tuple[Node, Node], line: _Placed, lifts: list[_Placed]
) -> LiftGeometry | None:
    """The two-way lift of a line: inside the lasso, clear of every lift, of a two-way type its line admits.

    Returns:
        The lift, or None when the line cannot carry one.
    """
    clear = _own_line_ok(ctx=ctx, plan=plan, line=line) and not _in_way(ctx=ctx, line=line, lifts=lifts)
    if not clear:
        return None
    elif clear:
        bottom, top = ends
        fit = preferred_types(ctx=ctx, bottom_ll=bottom.lonlat, top_ll=top.lonlat)
        return first_admitted(
            ctx=ctx, bottom_ll=bottom.lonlat, top_ll=top.lonlat, types=[t for t in fit if t in TWO_WAY_JOIN]
        )
    else:
        assert_never(clear)


def _two_way_built(
    *, ctx: Ctx, plan: _Plan, path: list[int], node_at: dict[int, Node], earlier: list[_Placed]
) -> _Built:
    """The two-way lifts of a path, or the ones that cannot be built as such in `liftless`.

    Args:
        ctx: The extension context.
        plan: The station graph.
        path: The systems whose lifts the path rides.
        node_at: The joined groups' nodes by station.
        earlier: The lifts of the joins before this one.

    Returns:
        The systems, without runs, and the path's new stations.
    """
    systems: list[System] = []
    placed: list[_Placed] = []
    liftless: set[int] = set()
    pairs: list[frozenset[int]] = []
    shared: dict[str, tuple[int, Node]] = {}
    for k in path:
        lo, hi = int(plan.edges.low.item(k)), int(plan.edges.high.item(k))
        bottom, top = (_station(plan=plan, k=s, node_at=node_at) for s in (lo, hi))
        line = _Placed(edge=k, bottom=plan.stations.xy[lo, :], top=plan.stations.xy[hi, :])
        geo = _two_way_lift(ctx=ctx, plan=plan, ends=(bottom, top), line=line, lifts=earlier)
        clash = _in_way(ctx=ctx, line=line, lifts=placed)
        if geo is None:
            liftless.add(k)
        elif clash:  # in the way of a lift of this path only: another path may hold either
            pairs.extend(frozenset({k, j}) for j in sorted(clash))
        elif isinstance(geo, LiftGeometry):
            systems.append(_system(ctx=ctx, ends=(bottom, top), runs=(), geo=geo))
            placed.append(line)
            shared.update(_new_stations(plan=plan, k=k, ends=(bottom, top), node_at=node_at))
        else:
            assert_never(geo)
    return _Built(
        systems=systems,
        slopes=[],
        shared=shared,
        merges={},
        placed=placed,
        dead=frozenset(),
        liftless=frozenset(liftless),
        blocked={},
        pairs=pairs,
    )


# --- the placed lifts (owner rule: a lasso over several resorts always joins them, refused only where none fits) ----


@dataclass(frozen=True, eq=False)
class _PlacedTry:
    """A placed join to try: each lift's two stations, its new station by id, and the lifts' plane length together."""

    legs: tuple[tuple[Node, Node], ...]
    shared: dict[str, tuple[int, Node]]
    length: float


def _placed_join(*, ctx: Ctx, plan: _Plan, pair: _Join) -> _Built | None:
    """The two-way lifts a user could place joining two groups, where no line the planner proposes fits.

    One lift between nodes of the two groups inside the lasso, else two through a plan station that holds no node; of
    equally many, those in conflict with no lift first, then the shortest. Each takes the two-way type of highest
    posterior and is refused only as a placed lift is, off the known terrain or too short for its type.

    Args:
        ctx: The extension context.
        plan: The station graph, whose stations that hold no node may stand between two lifts.
        pair: The groups to join.

    Returns:
        The lifts, without runs, and their new station; None where not even a placed lift fits.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    ends = (_lasso_nodes(ctx=ctx, model=model, nodes=pair.a), _lasso_nodes(ctx=ctx, model=model, nodes=pair.b))
    segs = lift_segments(ctx=ctx, model=model)
    levels = (_first_placed(ctx=ctx, tries=tries, segs=segs) for tries in _placed_tries(ctx=ctx, plan=plan, ends=ends))
    return next((built for built in levels if built is not None), None)


def _lasso_nodes(*, ctx: Ctx, model: Model, nodes: set[str]) -> list[Node]:
    """The nodes of a group inside the lasso, by id."""
    ids = sorted(nodes)
    inside: list[bool] = points_in_polygon(
        points_xy=ctx.frame.xy_of(lonlat=model.lonlats(ids=ids)), polygon_xy=ctx.lasso_xy
    ).tolist()
    return [model.nodes[n] for n, k in zip(ids, inside, strict=True) if k]


def _plane(*, ctx: Ctx, nodes: list[Node]) -> F64:
    """The positions of nodes in the frame, (n, 2)."""
    return ctx.frame.xy_of(lonlat=np.asarray([n.lonlat for n in nodes], dtype=np.float64).reshape(-1, 2))


def _placed_tries(*, ctx: Ctx, plan: _Plan, ends: tuple[list[Node], list[Node]]) -> Iterator[list[_PlacedTry]]:
    """The placed joins to try: by one lift between the nodes of the groups, then by two through a free station."""
    a, b = ends
    shortest = min(min_length(lift_type=t) for t in TWO_WAY_JOIN)
    xa, xb = _plane(ctx=ctx, nodes=a), _plane(ctx=ctx, nodes=b)
    d = np.hypot(xa[:, None, 0] - xb[None, :, 0], xa[:, None, 1] - xb[None, :, 1])
    i, j = np.nonzero(d >= shortest)
    yield [
        _PlacedTry(legs=((a[p], b[q]),), shared={}, length=float(d[p, q]))
        for p, q in zip(i.tolist(), j.tolist(), strict=True)
    ]
    yield _via_tries(ctx=ctx, plan=plan, ends=ends, shortest=shortest)


def _via_tries(*, ctx: Ctx, plan: _Plan, ends: tuple[list[Node], list[Node]], shortest: float) -> list[_PlacedTry]:
    """The joins by two placed lifts through a plan station holding no node, each from the nearest node far enough.

    Args:
        ctx: The extension context.
        plan: The station graph.
        ends: The nodes of both groups inside the lasso.
        shortest: The shortest lift of a two-way type, m.
    """
    st = plan.stations
    free = np.setdiff1d(np.arange(st.z.size), np.fromiter(st.of.values(), dtype=np.intp, count=len(st.of)))
    xs = st.xy[free]
    near: list[tuple[NDArray[np.intp], F64]] = []
    for nodes in ends:
        xn = _plane(ctx=ctx, nodes=nodes)
        d = np.hypot(xn[:, None, 0] - xs[None, :, 0], xn[:, None, 1] - xs[None, :, 1])
        far = np.where(d >= shortest, d, np.inf)
        nearest = np.argmin(far, axis=0)
        near.append((nearest, far[nearest, np.arange(free.size)]))
    (ia, la), (ib, lb) = near
    out: list[_PlacedTry] = []
    for k in np.flatnonzero(np.isfinite(la) & np.isfinite(lb)).tolist():
        s = _station(plan=plan, k=int(free[k]), node_at={})
        legs = ((ends[0][int(ia[k])], s), (s, ends[1][int(ib[k])]))
        out.append(_PlacedTry(legs=legs, shared={s.id: (int(free[k]), s)}, length=float(la[k] + lb[k])))
    return out


def _first_placed(*, ctx: Ctx, tries: list[_PlacedTry], segs: tuple[F64, F64]) -> _Built | None:
    """The first try whose lifts all build: those in conflict with no lift first, each set shortest first."""
    oriented = [tuple(_bottom_up(ctx=ctx, ends=leg) for leg in t.legs) for t in tries]
    clash = [
        any(
            lift_conflicts(ctx=ctx, bottom=xy[0], top=xy[1], segs=segs)
            for xy in (_plane(ctx=ctx, nodes=list(leg)) for leg in legs)
        )
        for legs in oriented
    ]
    order = sorted(range(len(tries)), key=lambda k: (clash[k], tries[k].length))
    built = (_placed_lifts(ctx=ctx, legs=oriented[k], shared=tries[k].shared) for k in order)
    return next((b for b in built if b is not None), None)


def _bottom_up(*, ctx: Ctx, ends: tuple[Node, Node]) -> tuple[Node, Node]:
    """The two stations of a placed lift, bottom first by the one lift rule on the terrain under them."""
    p, q = ends
    z = elevation(window=ctx.window, lon=np.asarray([p.lon, q.lon]), lat=np.asarray([p.lat, q.lat]))
    first = bottom_first(z=z, eps=ctx.rules.hubs.level_eps_m)
    if first:
        return p, q
    elif not first:
        return q, p
    else:
        assert_never(first)


def _placed_lifts(
    *, ctx: Ctx, legs: tuple[tuple[Node, Node], ...], shared: dict[str, tuple[int, Node]]
) -> _Built | None:
    """The lifts of a placed join, without runs, or None when one of them cannot be built."""
    systems = [
        _system(ctx=ctx, ends=leg, runs=(), geo=geo)
        for leg in legs
        if (geo := _placed_lift(ctx=ctx, ends=leg)) is not None
    ]
    whole = len(systems) == len(legs)
    if not whole:
        return None
    elif whole:
        return _Built(
            systems=systems,
            slopes=[],
            shared=dict(shared),
            merges={},
            placed=[],  # no system edge serves a placed lift, so no later search bans an edge for it
            dead=frozenset(),
            liftless=frozenset(),
            blocked={},
            pairs=[],
        )
    else:
        assert_never(whole)


def _placed_lift(*, ctx: Ctx, ends: tuple[Node, Node]) -> LiftGeometry | None:
    """The placed lift of a line, of the two-way type of highest posterior that builds there, else None.

    Owner rule: it stands as a lift the user places would, so only the known terrain and the shortest length of its
    type refuse it, never the climb rules of the planner.
    """
    bottom, top = ends
    length = pair_distance(a=bottom.lonlat[None, :], b=top.lonlat[None, :])
    rise = np.asarray([top.z - bottom.z], dtype=np.float64)
    types = types_by_posterior(types=list(TWO_WAY_JOIN), length=length, vertical=rise, rules=ctx.rules)
    lines = (LiftLine(a=bottom.lonlat, b=top.lonlat, lift_type=t, origin=LiftOrigin.PLACED) for t in types)
    return next((geo for geo in (straight_lift(ctx=ctx, line=line) for line in lines) if geo is not None), None)
