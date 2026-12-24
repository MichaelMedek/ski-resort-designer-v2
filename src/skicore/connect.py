# Copyright (c) 2026 Michael Medek
"""Joining the networks inside the lasso into one by slopes.

A join is systems (a lift with its own run down) and runs alone that a skier crosses both ways, on a lattice of the
learned station separation, peaks and network nodes; the cheapest is built, a failing piece leaves the search, rerun.
"""

import heapq
import math
from collections.abc import Generator, Mapping
from dataclasses import dataclass, replace
from itertools import combinations, count, pairwise
from typing import Final, Protocol, TypeVar, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from skicore.commonness import line_log_commonness, log_type_posterior
from skicore.constants import PLAN_ARRAY_BYTES, STEEP_LONG_M, STEEP_SHORT_M
from skicore.derive import measure_slope, slope_class
from skicore.earthwork import graded_share
from skicore.errors import ContractError
from skicore.fields import PLAN_VALUES, RunField, bounded_slopelines, cells_near, local_maxima, run_field
from skicore.geo import (
    F64,
    Arr,
    bearing_of,
    compass_sector,
    pair_distance,
    points_in_polygon,
    segment_inside_polygon,
)
from skicore.glide import AT_REST, can_glide, push_head
from skicore.graph import EdgeKind, SkiGraph, adjacency, build_graph, scc_labels, skiable_labels, skiable_within
from skicore.kinds import (
    BIDIRECTIONAL,
    COMPASS_ORDER,
    GENERATABLE,
    RUN_CLASS_ORDER,
    LiftType,
    Pattern,
    RunClass,
    Stage,
    StationRole,
)
from skicore.lifts import (
    LiftGeometry,
    Lines,
    Profiles,
    line_measures,
    line_profiles,
    measure_lines,
    profile_steps,
)
from skicore.model import Model, Node
from skicore.patterns import is_black
from skicore.pistes import FrameGround, design_belts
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
    RouteBatch,
    Routing,
    System,
    SystemStations,
    Trace,
    braid_of,
    depends,
    first_layout,
    further_runs,
    generated_capacity,
    grown_design,
    grown_labels,
    horizon,
    lift_conflicts,
    lift_segments,
    next_proposal_id,
    node_entry,
    node_of,
    piste_gauge,
    preferred_masks,
    preferred_types,
    proposal_ref,
    ranked_lift,
    rename_system,
    round_tick,
    route_all,
    route_trace,
    slopelines_below,
    snapped_run,
    unbraided,
    working_model,
)
from skicore.route_plan import usable_at
from skicore.router import RoutedRun
from skicore.rules import Rules
from skicore.sites import site_feasible, site_log_commonness, site_measures
from skicore.terrain import elevation
from skicore.walks import Pairs, walk_directions
from skicore.width import belt_half

_NONE = dict.fromkeys(GENERATABLE, 0)  # no lifts pending in the current step
MIN_NETWORKS: Final = 2  # a join needs two networks
_MIN_PATHS: Final = 2  # runs part at a station only where two ways leave it
_MERGE_PREFIX: Final = "chain:m"  # the join-local nodes where a run meets a run it braids with
_SECTORS = len(COMPASS_ORDER)  # the compass sectors around a station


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
    lonlat: F64 = np.asarray([(model.nodes[n].lon, model.nodes[n].lat) for n in ids], dtype=np.float64)
    inside: Arr = points_in_polygon(points_xy=ctx.frame.xy_of(lonlat=lonlat.reshape(-1, 2)), polygon_xy=ctx.lasso_xy)
    in_lasso: list[int] = np.flatnonzero(inside).tolist()
    grown &= {int(labels.item(i)) for i in in_lasso}
    comps = [{n for i, n in enumerate(ids) if int(labels.item(i)) == lab} for lab in grown]
    return sorted(comps, key=lambda c: (-len(c), min(c)))


def _merged(*, graph: SkiGraph, labels: NDArray[np.int32], a: set[str], b: set[str]) -> bool:
    """Whether two node sets share a component of the given labels, the skiable ones or those within a class cap."""
    return bool(
        {int(labels.item(graph.index(node_id=n))) for n in a} & {int(labels.item(graph.index(node_id=n))) for n in b}
    )


def _to_proposal(*, ctx: Ctx, plan: "_Plan", built: "_Built", ridden_down: bool) -> Proposal:
    """The systems of one join as one proposal.

    The chain's stations keep one id across its systems and stay known as stations to the later joins; every other
    proposal-local node is renamed per system. Its dependencies are set where it is kept, as trials only test it.

    Args:
        ctx: The extension context.
        plan: The station graph; learns the chain's stations under their proposal ids.
        built: The chain's systems, bottom first, and its stations.
        ridden_down: Whether its lifts are two-way lifts skiers also ride down, without runs of their own.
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

    plan.station_of.update({keep(ref=k): station for k, (station, _) in shared.items()})
    own = {k: v for k, (_, v) in shared.items()} | built.merges
    nodes: dict[str, Node] = {keep(ref=k): Node(id=keep(ref=k), lon=v.lon, lat=v.lat, z=v.z) for k, v in own.items()}
    runs: list[GenRun] = []
    lifts: list[GenLift] = []
    for k, sys in enumerate(systems):
        sys_nodes, sys_runs, sys_lift = rename_system(sys=sys, pid=f"{pid}:{k}")
        nodes.update(sys_nodes)
        runs += [GenRun(start=keep(ref=r.start), end=keep(ref=r.end), lonlat=r.lonlat, run=r.run) for r in sys_runs]
        lifts.append(
            GenLift(
                bottom=keep(ref=sys_lift.bottom),
                top=keep(ref=sys_lift.top),
                geo=sys_lift.geo,
                capacity=sys_lift.capacity,
            )
        )
    runs += [GenRun(start=keep(ref=r.start), end=keep(ref=r.end), lonlat=r.lonlat, run=r.run) for r in built.slopes]
    return _used_nodes(
        prop=Proposal(
            id=pid, depends_on=(), nodes=nodes, runs=tuple(runs), lifts=tuple(lifts), score=0.0, ridden_down=ridden_down
        )
    )


def _used_nodes(*, prop: Proposal) -> Proposal:
    """A join's proposal holding only the nodes its runs and lifts use: a node nothing reaches is no part of it."""
    used = {e for r in prop.runs for e in (r.start, r.end)} | {e for x in prop.lifts for e in (x.bottom, x.top)}
    return replace(prop, nodes={k: v for k, v in prop.nodes.items() if k in used})


def _inside_nodes(*, ctx: Ctx, model: Model, nodes: set[str]) -> tuple[list[str], F64]:
    """The nodes of a network inside the lasso polygon and on its planning cells.

    Args:
        ctx: The extension context.
        model: The working model.
        nodes: The network's node ids.

    Returns:
        The kept node ids, sorted, and their plane coordinates.
    """
    ids = sorted(nodes)
    lonlat: F64 = np.asarray([(model.nodes[n].lon, model.nodes[n].lat) for n in ids], dtype=np.float64)
    xy = ctx.frame.xy_of(lonlat=lonlat)
    cells: NDArray[np.intp] = ctx.pg.cells_of(xy=xy)
    keep: Arr = points_in_polygon(points_xy=xy, polygon_xy=ctx.lasso_xy) & (cells >= 0)
    kept: list[bool] = keep.tolist()
    return [n for n, k in zip(ids, kept, strict=True) if k], xy[keep]


@dataclass(frozen=True, eq=False)
class SystemEdges:
    """Candidate systems between stations: lift bottoms and tops (station indices), verticals, preferred types.

    `liftable` tells whether a generated lift of some type may serve a system at all; a system no lift serves still
    offers its run down. `preferred` tells whether a chairlift or a gondola may serve it; else only an aerial tram may.
    """

    low: NDArray[np.intp]
    high: NDArray[np.intp]
    rise: F64
    liftable: NDArray[np.bool_]
    preferred: NDArray[np.bool_]
    rarity: F64  # -ln C of the type of highest posterior: how unusual a real lift of that type the line would be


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

    Yields:
        The lower and the higher station of each pair of a chunk.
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


def _system_edges(*, ctx: Ctx, ll: F64, pairs: tuple[NDArray[np.intp], NDArray[np.intp]], gliding: bool) -> SystemEdges:
    """Every station pair close enough for a lift whose run down could glide, which lift type may take its line.

    A pair's run is a candidate whether a lift may serve it or not; it needs only the glide rule's energy bound, and a
    lift's own run is that run. Lift lines are measured by the lift builder's own checks at the stations' positions.
    The pairs whose run cannot glide serve only a two-way lift ridden down, the last resort, and are kept apart.

    Args:
        ctx: The extension context.
        ll: Station positions (lon, lat).
        pairs: The lower and the higher station of every pair close enough for a lift.
        gliding: Whether the pairs kept are those whose run could glide, or those whose run cannot.
    """
    lo, hi = pairs
    lines = measure_lines(window=ctx.window, frame=ctx.frame, bottom_ll=ll[lo], top_ll=ll[hi], rules=ctx.rules)
    glide = can_glide(drop=lines.rise, horizontal=lines.length, rules=ctx.rules) == gliding
    lo, hi = lo[glide], hi[glide]
    lines = _subset(lines=lines, mask=glide)
    liftable, preferred, rarity = _lift_fit(ctx=ctx, ll=ll, pairs=(lo, hi), lines=lines)
    return SystemEdges(low=lo, high=hi, rise=lines.rise, liftable=liftable, preferred=preferred, rarity=rarity)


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
    best = _best_types(lines=kept, serves=serves, rules=rules)
    common = np.stack(
        [
            line_log_commonness(lift_type=t, measures=line_measures(lines=kept, sag=prof.sag), rules=rules)
            for t in GENERATABLE
        ]
    )
    at = np.flatnonzero(some)[fit]
    liftable = np.zeros(lo.size, dtype=np.bool_)
    liftable[at] = True
    preferred = np.zeros(lo.size, dtype=np.bool_)
    preferred[at] = np.logical_or.reduce(tuple(serves[t] for t in PREFERRED_TYPES))[fit]
    rarity = np.zeros(lo.size, dtype=np.float64)
    rarity[at] = -common[best[fit], np.flatnonzero(fit)]
    return liftable, preferred, rarity


def _best_types(*, lines: Lines, serves: dict[LiftType, Arr], rules: Rules) -> NDArray[np.intp]:
    """Per line, the index in GENERATABLE of its type of the highest posterior among the types that serve it.

    The joint density is evaluated only where two or more types serve a line; a type that serves alone is its best.

    Args:
        lines: The measured lines.
        serves: Per type, which lines it serves.
        rules: The planner parameters.

    Returns:
        The type index per line.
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
    sites = site_measures(
        window=ctx.window,
        lonlat=st.ll[new],
        z=st.z[new],
        radius=ctx.rules.hubs.link_m,
        rock_grade=ctx.rules.sites.rock_grade,
    )
    ok[new] = site_feasible(sites=sites, role=role, rules=ctx.rules)
    with np.errstate(invalid="ignore"):
        log_c[new] = np.where(ok[new], site_log_commonness(sites=sites, role=role, rules=ctx.rules), 0.0)
    return ok, log_c


def all_system_edges(*, ctx: Ctx, st: "Stations", r: float, gliding: bool) -> SystemEdges:
    """The candidate systems of every chunk of station pairs within `r`, in one set.

    Args:
        ctx: The extension context.
        st: The stations.
        r: The longest line a lift may serve.
        gliding: Whether the systems are those whose run could glide, or the lines only a two-way lift may serve.
    """
    parts = [
        _system_edges(ctx=ctx, ll=st.ll, pairs=pairs, gliding=gliding)
        for pairs in _uphill_pairs(tree=cKDTree(st.xy), xy=st.xy, z=st.z, r=r)
    ]
    low = np.concatenate([p.low for p in parts])
    high = np.concatenate([p.high for p in parts])
    (bottom_ok, bottom_c), (top_ok, top_c) = (
        _site_terms(ctx=ctx, st=st, role=role) for role in (StationRole.BOTTOM, StationRole.TOP)
    )
    return SystemEdges(
        low=low,
        high=high,
        rise=np.concatenate([p.rise for p in parts]),
        liftable=np.concatenate([p.liftable for p in parts]) & bottom_ok[low] & top_ok[high],
        preferred=np.concatenate([p.preferred for p in parts]) & bottom_ok[low] & top_ok[high],
        # The line's rarity and its stations' sites, -ln C each: an unusual station site ranks a system down.
        rarity=np.concatenate([p.rarity for p in parts]) - bottom_c[low] - top_c[high],
    )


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

    Returns:
        The ranking per top station and the ranking per bottom station.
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


# CHOICE architecture: the most bytes the view-rank memo of one search holds, one planning array.
VIEW_MEMO_BYTES: Final = PLAN_ARRAY_BYTES


def _view_ranks(*, rankings: tuple[_Ranking, _Ranking], gone: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Per system its best rank within its groups among the systems still in the search; a system out of it has none.

    The systems in view at a depth are those ranked within it: of every group the first `depth` + 1 systems still in
    the search. A system out of the search exposes the next of its groups, so a shorter line stands in for an extreme
    one whose run or layout fails; the groups are ranked once, so the exposure is deterministic, and the ranks serve
    every depth.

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


@dataclass(eq=False)
class _Plan:
    """The station graph of one lasso, built once and searched for every pair of networks.

    Distinct stations may share a routing cell: a network node is its own station wherever it lies. A system's run back
    down is routed when a searched chain first needs it, and kept.
    """

    cells: NDArray[np.intp]  # each station's routing cell
    ll: F64  # station positions (lon, lat)
    xy: F64  # station plane positions
    z: F64  # station elevations
    station_of: dict[str, int]  # network and chain nodes -> their station
    edges: SystemEdges  # every candidate system
    visible: NDArray[np.bool_]  # the systems in view of the chain the current search found
    by_top: dict[int, list[int]]  # top station -> the edges it is the top of
    segs: tuple[F64, F64]  # the design's lifts when the tool started, (bottoms, tops)
    traces: dict[tuple[int, RunClass], NDArray[np.intp] | None]  # (edge, class) -> slopeline, None when unskiable
    runs: dict[int, RoutedRun | None]  # verified edges: the run, or None when no admitted class passes the gates
    lift_checked: set[int]  # systems whose lift line went through the cheap checks
    liftless: set[int]  # of those, the ones whose lift fails them: their run alone may still serve
    rounds: int  # verifying rounds so far, for the progress bar
    two_way: bool  # whether a pair no chain of systems joins may be joined by two-way lifts, the last resort
    stations: "Stations"  # the stations the systems join
    transport: frozenset[int]  # the systems whose run cannot glide, added for the two-way lifts alone


def _lattice(*, ctx: Ctx) -> NDArray[np.intp]:
    """The lattice stations: every point of the lasso lies within half the station separation of one.

    Args:
        ctx: The extension context.

    Returns:
        The active cells on the lattice.
    """
    pg = ctx.pg
    stride = max(1, round(ctx.rules.calibration.ext_station_sep_m / float(np.sqrt(2.0)) / pg.terrain.step))
    cy: NDArray[np.intp] = pg.cy
    cx: NDArray[np.intp] = pg.cx
    row: NDArray[np.intp] = cy % stride
    col: NDArray[np.intp] = cx % stride
    on_row: Arr = row == 0
    on_col: Arr = col == 0
    return np.flatnonzero(on_row & on_col)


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

    Returns:
        The active cells that are peaks.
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
        ids += _inside_nodes(ctx=ctx, model=model, nodes=n)[0]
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
    edges = all_system_edges(ctx=ctx, st=st, r=horizon(rules=ctx.rules), gliding=True)
    no_lift: set[int] = set(np.flatnonzero(~edges.liftable).tolist())
    by_top: dict[int, list[int]] = {}
    for k, hi in enumerate(edges.high.tolist()):
        by_top.setdefault(hi, []).append(k)
    return _Plan(
        cells=st.cells,
        ll=st.ll,
        xy=st.xy,
        z=st.z,
        station_of=st.of,
        edges=edges,
        visible=np.zeros(edges.low.size, dtype=np.bool_),
        by_top=by_top,
        segs=lift_segments(ctx=ctx, model=model),
        traces={},
        runs={},
        lift_checked=set(no_lift),
        liftless=no_lift,
        rounds=0,
        two_way=False,
        stations=st,
        transport=frozenset(),
    )


def _trace_top(*, ctx: Ctx, plan: _Plan, edge: int, cls: RunClass) -> None:
    """The cheapest slopelines of a class from a system's top down to its bottom and to its top's other bottoms in view.

    One bounded search from the top serves them all; only the slopelines are kept.

    Args:
        ctx: The extension context.
        plan: The station graph; receives the slopelines.
        edge: The system.
        cls: The run class.
    """
    top = int(plan.edges.high.item(edge))
    source = int(plan.cells.item(top))
    edges = sorted({edge} | {k for k in plan.by_top[top] if plan.visible.item(k) and (k, cls) not in plan.traces})
    lows = plan.cells[plan.edges.low[np.asarray(edges, dtype=np.intp)]]
    paths = bounded_slopelines(pg=ctx.pg, run_class=cls, source=source, targets=lows, searches=ctx.searches)
    for k, path in zip(edges, paths, strict=True):
        plan.traces[k, cls] = path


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
    traced = (edge, cls) in plan.traces
    if not traced:
        _trace_top(ctx=ctx, plan=plan, edge=edge, cls=cls)
    elif traced:
        pass  # traced with the other systems of its top
    else:
        assert_never(traced)
    return plan.traces[edge, cls]


def _keeps_cap(*, ctx: Ctx, cells: NDArray[np.intp], cls: RunClass) -> bool:
    """Whether a slopeline keeps within its class's 300 m cap on the planning terrain.

    Args:
        ctx: The extension context.
        cells: The slopeline's cells.
        cls: The run class.

    Returns:
        Whether its steepest 300 m keep within the cap.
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
    passed = any(ctx.routed[c, t.tobytes()] is not None for c, t in first)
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

    Yields:
        The route batches.
    """
    todo = [k for k in edges if k not in plan.runs]
    promising = {k: _promising(ctx=ctx, plan=plan, edge=k) for k in todo}

    # The number of verifying rounds is not known in advance: like the build rounds, each fills half of what remains
    # of the bar, its first batch the first half of that and its second batch the second.
    k = plan.rounds
    plan.rounds += 1

    def first(*, done: int, total: int) -> None:
        progress.advance(stage=Stage.CONNECT, done=round_tick(k=k, done=done, total=2 * total), total=ROUND_TICKS)

    def second(*, done: int, total: int) -> None:
        progress.advance(
            stage=Stage.CONNECT,
            done=round_tick(k=k, done=total + done, total=2 * total),
            total=ROUND_TICKS,
        )

    yield from route_all(ctx=ctx, traces=[(t, cls) for o in promising.values() for cls, t in o], report=first)
    # The other classes are traced only for the systems whose most promising run failed.
    options = {k: _with_others(ctx=ctx, plan=plan, edge=k, first=o) for k, o in promising.items()}
    rest = [(t, cls) for k, o in options.items() for cls, t in o[len(promising[k]) :]]
    yield from route_all(ctx=ctx, traces=rest, report=second)
    for k, o in options.items():
        plan.runs[k] = next((r for c, t in o if (r := ctx.routed[c, t.tobytes()]) is not None), None)


@dataclass(frozen=True, eq=False)
class Chain:
    """A join the search found: the lifts it rides up, the runs it skis alone, how deep it reaches, its cost."""

    systems: list[int]  # the systems whose lift is ridden, each with its own run
    slopes: list[int]  # the systems whose run alone is skied, their lift not built
    skied: list[int]  # the systems whose run is skied across, their lift built or not
    depth: int  # the rank within its groups up to which a system is in view of the chain
    cost: float
    visible: NDArray[np.bool_]  # the systems in view of the chain


@dataclass(eq=False)
class ChainSearch:
    """The cheapest joins of two station sets that hold no forbidden combination of lifts, cheapest first.

    A join goes there and back, up by lifts (each with its run), down by runs; a lift costs 1, a run skied across that
    is black or not routed yet 1/(2n + 1), and rarity and glide deficit at most 1/(2n + 1)^2 per lift or run alone
    (n stations): fewer lifts, then fewer black runs across, make a join cheaper; forbidden sets split (Lawler 1972).
    """

    low: NDArray[np.intp]  # each system's bottom station
    high: NDArray[np.intp]  # each system's top station
    liftable: NDArray[np.bool_]  # whether a lift may serve each system; else only its run alone
    rarity: F64  # each system's rarity, -ln C
    deficit: F64  # each system's run's deficit 1 - exp(-push / noise) L / (L + L_e) once routed, before it 1
    hard: F64  # each system's run: 1 while black or not routed yet, 0 once routed blue or red
    n: int  # the station count
    starts: NDArray[np.intp]
    ends: NDArray[np.intp]
    index: dict[tuple[int, int], int]  # (low, high) station pair -> system
    rankings: tuple[_Ranking, _Ranking]
    deepest: int  # the depth at which every system still in the search is in view
    forbidden: list[frozenset[int]]  # combinations of lifts no join holds all of
    frontier: list[tuple[int, float, int, frozenset[int]]]  # (depth bound, cost bound, order, excluded systems)
    seen: set[frozenset[int]]  # every excluded set ever on the frontier
    banned: frozenset[int]  # the bans the bounds on the frontier hold for
    liftless: frozenset[int]  # the lifts out of the search the bounds hold for
    views: dict[bytes, NDArray[np.intp]]  # memo: the view ranks of the latest masks of systems out of the search
    masks: tuple[NDArray[np.bool_], NDArray[np.bool_]]  # `banned` and `liftless` as masks

    @classmethod
    def of(
        cls,
        *,
        edges: SystemEdges,
        xy: F64,
        z: F64,
        between: tuple[NDArray[np.intp], NDArray[np.intp]],
    ) -> "ChainSearch":
        """A search over every join of a start station and an end station.

        Args:
            edges: The systems.
            xy: Station plane positions.
            z: Station elevations.
            between: The start and the end stations.

        Returns:
            The search, nothing forbidden yet.
        """
        lows: list[int] = edges.low.tolist()
        highs: list[int] = edges.high.tolist()
        index = {(lo, hi): k for k, (lo, hi) in enumerate(zip(lows, highs, strict=True))}
        rankings = _rankings(xy=xy, z=z, edges=edges)
        sizes = [np.unique(r.key, return_counts=True)[1] for r in rankings]
        root: frozenset[int] = frozenset()
        return cls(
            low=edges.low,
            high=edges.high,
            liftable=edges.liftable,
            rarity=edges.rarity,
            deficit=np.ones(edges.low.size, dtype=np.float64),
            hard=np.ones(edges.low.size, dtype=np.float64),
            n=z.size,
            starts=between[0],
            ends=between[1],
            index=index,
            rankings=rankings,
            deepest=max(int(np.max(c, initial=1)) - 1 for c in sizes),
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
            ranks = _view_ranks(rankings=self.rankings, gone=gone)
            held = sum(r.nbytes for r in self.views.values()) + ranks.nbytes
            while held > VIEW_MEMO_BYTES and self.views:  # the least recently asked for give way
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
            upward = (a, b) in self.index
            if upward:
                lifts.append(self.index[a, b])
            elif not upward:
                runs.append(self.index[b, a])
            else:
                assert_never(upward)
        return lifts, runs

    def _one_way(self, *, w: "_Weights", src: NDArray[np.intp], dst: NDArray[np.intp]) -> list[int] | None:
        """The cheapest station path from a source to a destination station on the weighted arcs."""
        mat = csr_array((w.cost, (w.tail, w.head)), shape=(self.n, self.n))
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
        built: set[int] = set()
        lifts: set[int] = set()
        runs: set[int] = set()
        for src, dst in order:
            free = np.isin(kept, np.asarray(sorted(built), dtype=np.intp))
            costs = np.where(free, run_w, lift_w)
            w = _Weights.of(
                ends=(self.low[kept], self.high[kept]),
                keep=np.ones(kept.size, dtype=np.bool_),
                up=up[kept],
                cost=(costs, run_w + hard_w),
            )
            path = self._one_way(w=w, src=src, dst=dst)
            if path is None:
                return None
            elif isinstance(path, list):
                ridden, skied = self._arcs(path=path)
                lifts |= set(ridden)
                built |= set(ridden)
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
        arcs = 2.0 * float(self.n) + 1.0
        top = max(float(np.max(self.rarity, initial=0.0)), np.finfo(np.float64).tiny)
        lift_w = 1.0 + (self.rarity[kept] / top + self.deficit[kept]) / (2.0 * arcs**2)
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
            best = min(joins, key=lambda j: j.cost)
            return Chain(
                systems=best.systems,
                slopes=best.slopes,
                skied=best.skied,
                depth=depth,
                cost=best.cost,
                visible=visible,
            )
        else:
            msg = "unreachable: a direction joins or none does"
            raise ValueError(msg)

    def cheapest(self, *, banned: set[int], liftless: set[int]) -> Chain | None:
        """The cheapest join that avoids the banned systems, of lifts with their own runs first, at the least depth.

        The pairs no lift may serve come last: their runs alone join only where the systems a lift may serve leave
        no join at any depth, and such a join ranks after every other, one depth beyond the deepest.

        Args:
            banned: Systems taken out of the search.
            liftless: Systems whose lift is taken out of the search.

        Returns:
            The join of a start and an end station, or None when none exists even with every system in view.
        """
        return self.cheapest_of(gone=self.mask_of(systems=banned), no_lift=self.mask_of(systems=liftless))

    def mask_of(self, *, systems: set[int] | frozenset[int]) -> NDArray[np.bool_]:
        """Per system whether it is one of the given ones; the sets hold many systems and a mask needs no order."""
        mask = np.zeros(self.low.size, dtype=np.bool_)
        mask[np.fromiter(systems, dtype=np.intp, count=len(systems))] = True
        return mask

    def cheapest_of(self, *, gone: NDArray[np.bool_], no_lift: NDArray[np.bool_]) -> Chain | None:
        """The cheapest join as `cheapest` finds it, the banned systems and those whose lift is out given as masks."""
        if self.low.size == 0 or self.starts.size == 0 or self.ends.size == 0:
            return None
        elif isinstance(found := self._least_depth(gone=gone | ~self.liftable, liftless=no_lift), Chain):
            return found
        elif (last := self._least_depth(gone=gone, liftless=no_lift)) is None:
            return None
        elif isinstance(last, Chain):
            return Chain(
                systems=last.systems,
                slopes=last.slopes,
                skied=last.skied,
                depth=self.deepest + 1,
                cost=last.cost,
                visible=last.visible,
            )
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
        elif (found := self._path(gone=gone, liftless=liftless, ranks=ranks, depth=self.deepest)) is None:
            return None
        elif isinstance(found, Chain):
            shallow, deep = 0, self.deepest  # no join at `shallow`, `found` at `deep`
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

    def forbid(self, *, systems: frozenset[int]) -> None:
        """No join holds all of these lifts from now on.

        Args:
            systems: The combination.
        """
        self.forbidden.append(systems)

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
            elif (clash := _first_within(sets=self.forbidden, held=set(found.systems))) is None:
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
        """Every bound back to 0 and the masks taken anew when the bans or the lifts out changed."""
        changed = banned != self.banned or liftless != self.liftless
        if changed:
            self.restart()
            self.banned, self.liftless = frozenset(banned), frozenset(liftless)
            # The bans and the lifts out hold for every branch until they change: their masks once.
            self.masks = (self.mask_of(systems=banned), self.mask_of(systems=liftless))
        elif not changed:
            pass  # the bounds and masks still hold
        else:
            assert_never(changed)


@dataclass(frozen=True, eq=False)
class _Weights:
    """The directed arcs of a search: up by lift from a system's bottom, down by run alone from its top."""

    tail: NDArray[np.intp]
    head: NDArray[np.intp]
    cost: F64

    @classmethod
    def of(
        cls,
        *,
        ends: tuple[NDArray[np.intp], NDArray[np.intp]],
        keep: NDArray[np.bool_],
        up: NDArray[np.bool_],
        cost: tuple[F64, F64],
    ) -> "_Weights":
        """The arcs of the systems kept: a lift arc where the lift is still in the search, a run arc always.

        Args:
            ends: Each system's bottom and top station.
            keep: The systems in the search.
            up: Those whose lift is in the search too.
            cost: Each system's lift arc cost and run arc cost.
        """
        low, high = ends
        lift_w, run_w = cost
        return cls(
            tail=np.concatenate((low[up], high[keep])),
            head=np.concatenate((high[up], low[keep])),
            cost=np.concatenate((lift_w[up], run_w[keep])),
        )


def _first_within(*, sets: list[frozenset[int]], held: set[int]) -> frozenset[int] | None:
    """The first of the sets that the held systems hold all of, or None."""
    return next((f for f in sets if f <= held), None)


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
        lon, lat = plan.ll[k, :].tolist()
        return Node(id=f"chain:s{k}", lon=lon, lat=lat, z=float(plan.z.item(k)))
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
    """One system of a chain before its lift is laid out: its stations, its run back down and its line."""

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
    bottom = _station(plan=plan, k=int(plan.edges.low.item(k)), node_at=node_at)
    top = _station(plan=plan, k=int(plan.edges.high.item(k)), node_at=node_at)
    run = plan.runs[k]
    if run is None:
        msg = "a chain was built on a system whose run failed its gates"
        raise ContractError(msg)
    # left at rest at its top
    elif (snapped := snapped_run(ctx=ctx, run=run, start=top, end=bottom, entry_head=AT_REST)) is None:
        return None
    elif isinstance(snapped, GenRun):
        pa = ctx.frame.xy_of(lonlat=bottom.lonlat[None, :])[0, :]
        pb = ctx.frame.xy_of(lonlat=top.lonlat[None, :])[0, :]
        return _Hop(bottom=bottom, top=top, run=snapped, line=_Placed(edge=k, bottom=pa, top=pb))
    else:
        assert_never(snapped)


def _own_line_ok(*, ctx: Ctx, plan: _Plan, line: _Placed) -> bool:
    """Whether a lift line stays inside the lasso and conflicts with no lift of the design.

    Args:
        ctx: The extension context.
        plan: The station graph.
        line: The line.
    """
    inside = segment_inside_polygon(a=line.bottom, b=line.top, polygon_xy=ctx.lasso_xy)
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


def _system(*, ctx: Ctx, ends: tuple[Node, Node], line: _Placed, runs: tuple[GenRun, ...], geo: LiftGeometry) -> System:
    """The lift from bottom to top serving its runs, at its type's generated capacity.

    Args:
        ctx: The extension context.
        ends: The bottom and the top station.
        line: The lift's line.
        runs: Its own run, or none for a two-way lift skiers ride down.
        geo: The lift's layout.
    """
    bottom, top = ends
    return System(
        fresh_xy=line.top,
        network_xy=line.bottom,
        nodes={},
        runs=runs,
        lift=GenLift(bottom=bottom.id, top=top.id, geo=geo, capacity=generated_capacity(geo=geo, rules=ctx.rules)),
        score=0.0,
        weight=0.0,  # a join is not ranked either
        fitting=(geo.lift_type,),
        opens=0,  # a join is not ranked: Connect builds the cheapest chain
        near=np.zeros(ctx.pg.n, dtype=np.bool_),
    )


@dataclass(frozen=True, eq=False)
class _Built:
    """A join's systems and runs once every one is built, else why some are not.

    `dead` systems fail their run's gates, `liftless` ones their lift (leaves the lasso, conflicts or has no layout),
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
            stations = (int(plan.edges.low.item(k)), int(plan.edges.high.item(k)))
            shared.update(
                {n.id: (s, n) for s, n in zip(stations, (hop.bottom, hop.top), strict=True) if s not in node_at}
            )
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
            continue
        elif not _own_line_ok(ctx=ctx, plan=plan, line=hop.line):
            liftless.add(k)
            continue
        elif isinstance(hop, _Hop):
            in_way = _in_way(ctx=ctx, line=hop.line, lifts=earlier)
            clash = _in_way(ctx=ctx, line=hop.line, lifts=placed)
        else:
            assert_never(hop)
        blocked.update({j: in_way for j in [k] if in_way})
        pairs += [frozenset((j, k)) for j in sorted(clash)]
        if in_way or clash:
            continue
        elif (geo := ranked_lift(ctx=ctx, bottom_ll=hop.bottom.lonlat, top_ll=hop.top.lonlat, extra=extra)) is None:
            liftless.add(k)
        elif isinstance(geo, LiftGeometry):
            systems.append(_system(ctx=ctx, ends=(hop.bottom, hop.top), line=hop.line, runs=(hop.run,), geo=geo))
            placed.append(hop.line)
            extra[geo.lift_type] += 1
            stations = (int(plan.edges.low.item(k)), int(plan.edges.high.item(k)))
            shared.update(
                {n.id: (s, n) for s, n in zip(stations, (hop.bottom, hop.top), strict=True) if s not in node_at}
            )
        else:
            assert_never(geo)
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

    The line lies inside the lasso, clear of the design's lifts, with a strict layout of a type its line admits.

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
        line = _Placed(edge=k, bottom=plan.xy[lo, :], top=plan.xy[hi, :])
        passed = _own_line_ok(ctx=ctx, plan=plan, line=line) and (
            ranked_lift(ctx=ctx, bottom_ll=plan.ll[lo, :], top_ll=plan.ll[hi, :], extra=dict(_NONE)) is not None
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
        own = {plan.station_of[n]: model.nodes[n] for n in sorted(nodes) if n in plan.station_of}
        node_at.update({k: n for k, n in own.items() if k not in node_at})
        ends.append(np.asarray(sorted(own), dtype=np.intp))
    return node_at, (ends[0], np.setdiff1d(ends[1], ends[0]))


def _alternatives(*, plan: _Plan, search: ChainSearch, chain: Chain, banned: set[int], liftless: set[int]) -> list[int]:
    """The join's systems together with those of alternatives that avoid its unverified ones, to verify in one batch.

    One alternative per system the join holds, its lifts and its runs skied alone: each round avoids every system of the
    batch not verified yet, as if all of them failed, so the batch holds what the search would try next.

    Args:
        plan: The station graph.
        search: The pair's search.
        chain: The join.
        banned: Systems taken out of the search.
        liftless: Systems whose lift is taken out of the search.

    Returns:
        Every system of the join and of its alternatives, sorted.
    """
    batch = set(chain.systems) | set(chain.slopes)
    gone, no_lift = search.mask_of(systems=banned), search.mask_of(systems=liftless)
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


def _unverified(*, plan: _Plan, search: ChainSearch, chain: Chain, bans: tuple[set[int], set[int]]) -> list[int]:
    """The systems to verify next: the join's lifts and runs skied alone, with alternatives; none when all are verified.

    Args:
        plan: The station graph.
        search: The pair's search.
        chain: The join.
        bans: The systems taken out of the search, and those whose lift is.

    Returns:
        The systems whose runs to route, none when the join's runs are all verified.
    """
    whole = all(k in plan.runs for k in (*chain.systems, *chain.slopes))
    if not whole:
        return _alternatives(plan=plan, search=search, chain=chain, banned=bans[0], liftless=bans[1])
    elif whole:
        return []
    else:
        assert_never(whole)


def _forbid(*, search: ChainSearch, pairs: list[frozenset[int]]) -> None:
    """No join holds both lifts of any of these pairs from now on."""
    for f in pairs:
        search.forbid(systems=f)


def _join(
    *, ctx: Ctx, plan: _Plan, pair: _Join, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], _Outcome]:
    """The best join of two networks by lifts with their own runs and runs skied alone; none when none exists.

    Lifts are checked before runs are routed: a failed run removes its system, a failed lift leaves its run, and two
    lifts in mutual conflict exclude only joins holding both; each step bans part of the last join, so the search ends.
    After the first join that builds, the further joins of as many lifts that `_further` admits are built too, their
    runs routed first, each excluded once built, and the best of them by `_rank` is the join (owner rules: blue and
    red across before black, no longer join that brings nothing).

    Args:
        ctx: The extension context.
        plan: The station graph.
        pair: The networks to join.
        progress: The progress sink.

    Returns:
        The joining proposal or none, and the earlier joins' lifts that were in the way.

    Yields:
        The route batches.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    node_at, between = _ends(model=model, plan=plan, pair=pair)
    search = ChainSearch.of(edges=plan.edges, xy=plan.xy, z=plan.z, between=between)
    # The runs an earlier join routed keep their deficits: they are verified once per lasso, never again.
    _note_deficits(ctx=ctx, plan=plan, search=search, edges=list(plan.runs))
    for f in pair.forbidden:
        search.forbid(systems=f)
    dead: set[int] = set()
    blocked: dict[int, frozenset[int]] = {}
    joins: list[_Candidate] = []
    while True:
        banned = dead | plan.transport | {k for k, r in plan.runs.items() if r is None}
        liftless = plan.liftless | set(blocked)
        found = search.next(banned=banned, liftless=liftless)
        if found is None:
            return _best(joins=joins, in_way=frozenset[int]().union(*blocked.values()))
        elif isinstance(found, tuple):
            chain = found[0]
            plan.visible = chain.visible
        else:
            assert_never(found)
        if joins and not _further(plan=plan, search=search, chain=chain, joins=joins):
            return _best(joins=joins, in_way=frozenset[int]().union(*blocked.values()))
        elif not _check_lifts(ctx=ctx, plan=plan, systems=chain.systems):
            continue
        elif edges := _unverified(plan=plan, search=search, chain=chain, bans=(banned, liftless | found[1])):
            yield from _verify(ctx=ctx, plan=plan, edges=edges, progress=progress)
            _note_deficits(ctx=ctx, plan=plan, search=search, edges=edges)
        elif not edges:
            built, candidate = _built_join(ctx=ctx, plan=plan, search=search, chain=chain, at=(node_at, model, pair))
            joins += candidate
            dead |= built.dead
            blocked.update(built.blocked)
        else:
            msg = "unreachable: the join's runs are verified or not"
            raise ValueError(msg)


def _built_join(
    *,
    ctx: Ctx,
    plan: _Plan,
    search: ChainSearch,
    chain: Chain,
    at: tuple[dict[int, Node], Model, _Join],
) -> "tuple[_Built, list[_Candidate]]":
    """Build a join found: what fails leaves the search; a join that builds is a candidate, its lifts excluded after.

    Args:
        ctx: The extension context.
        plan: The station graph; learns the lifts that fail.
        search: The pair's search; learns the pairs in conflict and the candidate's lifts.
        chain: The join.
        at: The joined networks' nodes by station, the working model, and the networks to join.

    Returns:
        The join as first built, with the reasons some part fails, and the candidate it gives, none when it fails.
    """
    node_at, _, pair = at
    built = _build(ctx=ctx, plan=plan, chain=chain, node_at=node_at, earlier=pair.earlier)
    plan.liftless |= built.liftless
    _forbid(search=search, pairs=built.pairs)
    if built.failed:
        return built, []
    elif not built.failed:
        shared = _shared(ctx=ctx, plan=plan, chain=chain, at=at, built=built)
        whole, climbs = _split(
            ctx=ctx, plan=plan, pair=pair, built=_one_piste(ctx=ctx, plan=plan, pair=pair, built=shared)
        )
        prop = _joined(ctx=ctx, plan=plan, pair=pair, built=whole)
        search.forbid(systems=frozenset(chain.systems))
        rank = _rank(ctx=ctx, pair=pair, prop=prop, climbs=climbs)
        return built, [_Candidate(lifts=len(chain.systems), joined=prop, placed=whole.placed, rank=rank)]
    else:
        assert_never(built.failed)


@dataclass(frozen=True, eq=False)
class _Candidate:
    """A join that builds: the lift count of its chain, its proposal, its lifts as placed and its `_rank`."""

    lifts: int
    joined: Proposal
    placed: list[_Placed]
    rank: tuple[int, int, int, float]


def _further(*, plan: _Plan, search: ChainSearch, chain: Chain, joins: list[_Candidate]) -> bool:
    """Whether a chain found after the first join that builds competes with the joins so far: no more lifts than it.

    Its runs are all routed, or every join so far needs black to cross and no run it skies across is routed black, so
    its runs are routed for a join a skier crosses on blue and red (owner rule: black only as a further slope).
    """
    routed = all(k in plan.runs for k in (*chain.systems, *chain.slopes))
    needs_black = all(is_black(run_class=RUN_CLASS_ORDER[c.rank[1]]) for c in joins)
    skied_black = any(k in plan.runs and search.hard.item(k) > 0 for k in chain.skied)
    return len(chain.systems) <= joins[0].lifts and (routed or (needs_black and not skied_black))


def _best(*, joins: list[_Candidate], in_way: frozenset[int]) -> _Outcome:
    """The best of the joins that build by `_rank`, the first found of equal rank; none when none builds.

    Args:
        joins: The joins that build, in the order found.
        in_way: The earlier joins' lifts that were in the way.
    """
    if not joins:
        return _Outcome(joined=None, placed=[], in_way=in_way)
    elif joins:
        best = joins[min(range(len(joins)), key=lambda i: joins[i].rank)]
        return _Outcome(joined=best.joined, placed=best.placed, in_way=in_way)
    else:
        msg = "unreachable: some join builds or none does"
        raise ValueError(msg)


def _rank(*, ctx: Ctx, pair: _Join, prop: Proposal, climbs: int) -> tuple[int, int, int, float]:
    """A join's rank: its lifts, the hardest class to cross it both ways, its stations above their split, its length.

    Owner rules: a join a skier crosses only on black ranks below every one crossed on red or blue, black then serving
    only as a further slope; a lift climbs no higher than the point the join needs, so a join with a station left
    above the point where its runs part, its lift having no layout there, ranks below one without; of joins alike, a
    longer one joins the same networks and brings nothing.

    Args:
        ctx: The extension context.
        pair: The networks joined.
        prop: The join.
        climbs: Its stations left above the point where their runs part.
    """
    design = grown_design(ctx=ctx, proposals=[*ctx.proposals, prop])
    model, graph = design.model, design.graph
    classes = {
        s.id: slope_class(
            slope=s, m=measure_slope(slope=s, window=ctx.window, rules=ctx.rules, cache=ctx.cache), rules=ctx.rules
        )
        for s in model.slopes.values()
    }
    crossing = crossing_class(graph=graph, classes=classes, a=pair.a, b=pair.b)
    built = sum(x.geo.length for x in prop.lifts) + sum(float(r.run.m.length) for r in prop.runs)
    return len(prop.lifts), RUN_CLASS_ORDER.index(crossing), climbs, built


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
    """The nearest station of other lifts a new station is a transfer to, both ways, as the walk rules admit one.

    Args:
        ctx: The extension context.
        node: The new station.
        served: The lifts it serves.
        others: The other stations, each with the lifts it serves.

    Returns:
        That station, or None when no station of other lifts lies within the link distance on a transfer.
    """
    cands = [o for o, lifts in others if o.id != node.id and not lifts & served]
    ll = np.asarray([o.lonlat for o in cands], dtype=np.float64).reshape(-1, 2)
    d = pair_distance(a=ll, b=np.broadcast_to(node.lonlat, ll.shape))
    near = np.flatnonzero(d <= ctx.rules.hubs.link_m)
    pairs = Pairs(
        i=np.zeros(near.size, dtype=np.intp),
        j=np.arange(1, near.size + 1, dtype=np.intp),
        d=d[near],
        transfer=np.ones(near.size, dtype=np.bool_),
    )
    walks = walk_directions(
        pairs=pairs,
        lonlat=np.vstack((node.lonlat[None, :], ll[near])),
        z=np.concatenate(([node.z], np.asarray([cands[k].z for k in near.tolist()], dtype=np.float64))),
        window=ctx.window,
        rules=ctx.rules,
    )
    both = np.flatnonzero(walks.ij & walks.ji)
    best = [near.item(k) for k in both[np.argsort(pairs.d[both], kind="stable")].tolist()]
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
    lifts laid out and its runs gated anew; it keeps them only when it still builds whole and joins the networks.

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

    Returns:
        The moved stations' plan station and the node each moves onto.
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


def _merged_with(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> bool:
    """Whether a built join joins its networks."""
    graph, _ = _join_graph(ctx=ctx, plan=plan, built=built)
    return _merged(graph=graph, labels=skiable_labels(graph=graph), a=pair.a, b=pair.b)


def _join_graph(*, ctx: Ctx, plan: _Plan, built: _Built) -> tuple[SkiGraph, Model]:
    """The graph of the design with the earlier proposals and a built join, and that design."""
    prop = _to_proposal(ctx=ctx, plan=plan, built=built, ridden_down=False)
    design = grown_design(ctx=ctx, proposals=[*ctx.proposals, prop])
    return design.graph, design.model


def _holds(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> bool:
    """Whether a built join joins its networks and every proposed lift's top reaches its bottom on skis."""
    graph, model = _join_graph(ctx=ctx, plan=plan, built=built)
    skied = np.asarray([k not in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN} for k in graph.edge_kind], dtype=np.bool_)
    proposed = [x for k, x in model.lifts.items() if k not in ctx.model.lifts]
    reach = dijkstra(
        adjacency(n=graph.n_nodes, u=graph.edge_u[skied], v=graph.edge_v[skied]),
        directed=True,
        indices=[graph.index(node_id=x.top) for x in proposed],
        unweighted=True,
    )
    down = all(np.isfinite(reach[k, graph.index(node_id=x.bottom)]) for k, x in enumerate(proposed))
    return down and _merged(graph=graph, labels=skiable_labels(graph=graph), a=pair.a, b=pair.b)


def _one_piste(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> _Built:
    """The join with one run per piste: doubled runs removed, braiding and side-by-side runs merged into one.

    A run one piste with a kept line of which the run gates refuse a piece goes, unless the join needs it, to join its
    networks or for a lift's own way down, then as unbraided, then whole. A merge never costs the join: where the
    merged runs leave the networks apart, the join keeps its runs as built.
    """
    single = _single_runs(ctx=ctx, built=built)
    return next(
        (b for b in _merged_runs(ctx=ctx, built=single) if _holds(ctx=ctx, plan=plan, pair=pair, built=b)), single
    )


def _split(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> tuple[_Built, int]:
    """The join with each new lift station where its runs part: a top where they split, a bottom where they meet.

    Owner rule: no lift climbs above the point the join needs. A new station left (top) or reached (bottom) by one run
    of the join, on which another run of the join leaves or ends at a merge node, moves to the merge node nearest along
    it, and the stretch of the run between the two belongs to no lift and goes; tops first, then bottoms.

    Returns:
        The join, and how many of its stations stay above the point where their runs part because a move fails.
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

    The split point is geometric: along the runs that leave a top (or reach a bottom), followed through the runs that
    branch off them, the last point where every one's belt still overlaps the others'. The station moves there or, where
    no lift has a valid layout there, to the nearest point back along the shared stretch that has one.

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
        moves = (_moved_to(ctx=ctx, plan=plan, built=built, tree=tree, s=s) for s in _split_arcs(ctx=ctx, tree=tree))
        found = next(
            (m for m in moves if isinstance(m, _Built) and _merged_with(ctx=ctx, plan=plan, pair=pair, built=m)), None
        )
        if found is None:
            return built, 1
        elif isinstance(found, _Built):
            return found, 0
        else:
            assert_never(found)
    else:
        assert_never(tree)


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
    """A new station's paths and where they part; none where a run passes it, a lift also leaves it, or none part."""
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
    """The descent where at least two paths leave the station, its split capped where another run or lift meets it."""
    ref, role = at
    several = len(paths) >= _MIN_PATHS
    if several:
        trunk = paths[0]
        split = min(_overlap_end(trunk=trunk, other=p) for p in paths[1:])
        split = min(split, _foreign_cap(ctx=ctx, built=built, at=at, trunk=trunk, tree=tree))
        return _far_enough(ctx=ctx, tree=_Descent(ref=ref, role=role, runs=tree, trunk=trunk, split=split))
    elif not several:
        return None
    else:
        assert_never(several)


def _far_enough(*, ctx: Ctx, tree: _Descent) -> _Descent | None:
    """The descent where its runs part farther from the station than the merge distance; a nearer split is it."""
    far = tree.split > ctx.rules.hubs.merge_m
    if far:
        return tree
    elif not far:
        return None
    else:
        assert_never(far)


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
            half=_oriented(
                xy=belt_half(cross_slope=r.run.m.cross, run_class=r.run.label, runs=ctx.rules.runs), role=role
            ),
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


def _split_arcs(*, ctx: Ctx, tree: _Descent) -> list[float]:
    """The arcs to try for the moved station: the split point, then back toward the station by the merge distance."""
    merge = ctx.rules.hubs.merge_m
    return [float(a) for a in np.arange(tree.split, merge, -merge)]


def _moved_to(*, ctx: Ctx, plan: _Plan, built: _Built, tree: _Descent, s: float) -> _Built | None:
    """The join with the station at arc s along its trunk, its runs cut there and its lifts laid out onto it.

    Returns:
        The join, or none when a cut run fails its gates or a lift at the new point has no valid layout.
    """
    arc = cumulative_length(xy=tree.trunk.xy)
    x = points_at(xy=tree.trunk.xy, arc=arc, at=np.asarray([s]))
    ll = ctx.frame.lonlat_of(xy=x)
    z = elevation(window=ctx.window, lon=ll[:, 0], lat=ll[:, 1]).item(0)
    node = Node(id=tree.ref, lon=ll.item(0, 0), lat=ll.item(0, 1), z=z)
    known = {k: v for k, (_, v) in built.shared.items()} | built.merges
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
    return float(np.max(belt_half(cross_slope=run.run.m.cross, run_class=run.run.label, runs=ctx.rules.runs)))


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
    """The join with every run as it becomes and every lift at the moved station laid out again onto it.

    Returns:
        The join, or none when a lift loses its own run, or has no layout, leaves the lasso or conflicts there.
    """
    systems = [replace(sys, runs=tuple(p for r in sys.runs for p in fates[id(r)])) for sys in built.systems]
    slopes = [p for r in built.slopes for p in fates[id(r)]]
    trial = replace(built, systems=systems, slopes=slopes)
    pairs = [_relifted_system(ctx=ctx, plan=plan, built=trial, k=k, at=at) for k in range(len(systems))]
    kept = [p for p in pairs if p is not None]
    whole = len(kept) == len(pairs) and all(
        sys.runs or not was.runs for sys, was in zip(systems, built.systems, strict=True)
    )
    if not whole:
        return None
    elif whole:
        systems = [sys for sys, _ in kept]
        used = {e for r in [*slopes, *(r for sys in systems for r in sys.runs)] for e in (r.start, r.end)}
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
    """One system of the join with its lift laid out onto the new node where its station moves, else as it is."""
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
            extra[other.lift.geo.lift_type] += int(i != k)
        geo = ranked_lift(ctx=ctx, bottom_ll=ends[0].lonlat, top_ll=ends[1].lonlat, extra=extra)
        return _laid_out(ctx=ctx, plan=plan, sys=sys, at=(ends, moved), geo=geo)
    else:
        assert_never(moves)


def _laid_out(
    *, ctx: Ctx, plan: _Plan, sys: System, at: tuple[tuple[Node, Node], _Placed], geo: LiftGeometry | None
) -> tuple[System, _Placed] | None:
    """A system on its new stations and line where its lift has a layout and the line is clear, else none.

    Owner rule: an aerial tram serves only where neither a chairlift nor a gondola can, so a move that would turn a
    chairlift or gondola into a tram is no move there; the station then steps back towards where it was.
    """
    ends, line = at
    to_tram = isinstance(geo, LiftGeometry) and geo.lift_type not in PREFERRED_TYPES
    was_tram = sys.lift.geo.lift_type not in PREFERRED_TYPES
    if geo is None or not _own_line_ok(ctx=ctx, plan=plan, line=line) or (to_tram and not was_tram):
        return None
    elif isinstance(geo, LiftGeometry):
        return _system(ctx=ctx, ends=ends, line=line, runs=sys.runs, geo=geo), line
    else:
        assert_never(geo)


def _lift_ends(*, ctx: Ctx, built: _Built, lift: GenLift, at: tuple[StationRole, Node]) -> tuple[Node, Node]:
    """A lift's bottom and top nodes with its station of a role on a new node."""
    role, node = at
    known = {k: v for k, (_, v) in built.shared.items()} | built.merges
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

    Returns:
        The join with each such shorter run removed.
    """
    runs = [r for sys in built.systems for r in sys.runs] + built.slopes
    gap, merge = ctx.rules.calibration.ext_run_gap_m, ctx.rules.hubs.merge_m
    kept: list[GenRun] = []
    doubled: set[int] = set()
    for short in sorted(runs, key=lambda r: -r.run.m.length):  # each against the longer runs kept
        along = [
            long
            for long in kept
            if long.start == short.start
            and long.run.m.length > short.run.m.length
            and mean_deviation(line_xy=short.run.xy, ref_xy=long.run.xy) <= gap
            and points_to_polyline(points_xy=short.run.xy[-1:], line_xy=long.run.xy)[0].item(0) <= merge
        ]
        if along:
            doubled.add(id(short))
        elif not along:
            kept.append(short)
        else:
            msg = "unreachable: a shorter run doubles a longer one or not"
            raise ValueError(msg)
    return replace(
        built,
        systems=[replace(sys, runs=tuple(r for r in sys.runs if id(r) not in doubled)) for sys in built.systems],
        slopes=[r for r in built.slopes if id(r) not in doubled],
    )


def _merged_runs(*, ctx: Ctx, built: _Built) -> tuple[_Built, ...]:
    """The join with each run that braids with a kept run skiing that run between their first and last crossing.

    Real runs that meet merge, so a run crossing a kept one twice rides it from the first crossing (*Walks*) to the
    last, unless it passes its end within the merge distance; a run whose piece fails the gates is refused.

    Args:
        ctx: The extension context.
        built: The join's systems and runs.

    Returns:
        The join with each braiding run in its pieces and the nodes where they meet the other runs: without the runs
        of which the gates refuse a piece, with them as unbraided, and with each run that holds one whole.
    """
    state = _piste_state(ctx=ctx, nodes={k: v for k, (_, v) in built.shared.items()}, merges=dict(built.merges))
    final: dict[int, tuple[GenRun, ...]] = {}
    whole: dict[int, tuple[GenRun, ...]] = {}
    # Easier runs first, longer first within a class: a run that is one piste with a kept run keeps the easier class.
    runs = [r for sys in built.systems for r in sys.runs] + built.slopes
    for run in sorted(runs, key=lambda r: (RUN_CLASS_ORDER.index(r.run.label), -r.run.m.length)):
        before = len(state.refused)
        final[id(run)] = unbraided(ctx=ctx, state=state, run=run)
        touched = len(state.refused) > before
        if touched:
            whole[id(run)] = (run,)
        elif not touched:
            whole[id(run)] = final[id(run)]
        else:
            assert_never(touched)
    refused = {id(r) for r in state.refused}
    dropped = {k: tuple(p for p in v if id(p) not in refused) for k, v in final.items()}
    return tuple(_with_pieces(built=built, final=f, merges=state.merges) for f in (dropped, final, whole))


def _with_pieces(*, built: _Built, final: dict[int, tuple[GenRun, ...]], merges: dict[str, Node]) -> _Built:
    """The join with each of its runs replaced by its pieces, keyed by the run's identity, and the merge nodes."""
    return replace(
        built,
        systems=[replace(sys, runs=tuple(p for r in sys.runs for p in final[id(r)])) for sys in built.systems],
        slopes=[p for r in built.slopes for p in final[id(r)]],
        merges=merges,
    )


def _piste_state(*, ctx: Ctx, nodes: dict[str, Node], merges: dict[str, Node]) -> Merging:
    """The lines and belts of every run of the design and of the joins so far, which a run of a join is compared with.

    Args:
        ctx: The extension context.
        nodes: The join's own nodes.
        merges: The join's merge nodes so far.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    return Merging(
        model=model,
        lines=[ctx.frame.xy_of(lonlat=sl.coords[:, :2]) for sl in model.slopes.values()],
        nodes=nodes,
        merges=merges,
        belts=design_belts(model=model, window=ctx.window, rules=ctx.rules, cache=ctx.cache, frame=ctx.frame),
        gauge=piste_gauge(ctx=ctx),
        prefix=_MERGE_PREFIX,
        refused=[],
    )


def _note_deficits(*, ctx: Ctx, plan: _Plan, search: ChainSearch, edges: list[int]) -> None:
    """Rank routed runs by how far they fall short of a glide on graded ground: 1 - exp(-push / noise) L / (L + L_e).

    The push a skier at rest adds to keep moving (*Glide rule*) is measured against the terrain's height noise, the
    tolerance of the glide rule itself, so a run within it still ranks below one a skier glides down without pushing;
    L / (L + L_e) is the share of its building that is normal grading (*Earthwork*), 0 deficit for a run with both.
    A run routed blue or red drops its black term: the search then crosses on it before any black run.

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


def _joined(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> Proposal:
    """A built join as one proposal, which must join its networks.

    Raises:
        ContractError: The built join does not join the networks.
    """
    prop = _to_proposal(ctx=ctx, plan=plan, built=built, ridden_down=False)
    graph = grown_design(ctx=ctx, proposals=[*ctx.proposals, prop]).graph
    merged = _merged(graph=graph, labels=skiable_labels(graph=graph), a=pair.a, b=pair.b)
    if not merged:
        msg = "a join of lifts with their own runs and of runs skied alone does not join the networks it links"
        raise ContractError(msg)
    elif merged:
        return _minimal(ctx=ctx, pair=pair, built=built, prop=prop)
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
        graph = grown_design(ctx=ctx, proposals=[*ctx.proposals, _systems_of(built=built, prop=prop, keep=trial)]).graph
        needless = _merged(graph=graph, labels=skiable_labels(graph=graph), a=pair.a, b=pair.b)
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
        ctx.n_generated[lift.geo.lift_type] += by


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

    Yields:
        The route batches.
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

    Yields:
        The route batches.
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

    Yields:
        The route batches.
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
    extra = all_system_edges(ctx=ctx, st=plan.stations, r=horizon(rules=ctx.rules), gliding=False)
    first = plan.edges.low.size
    e = plan.edges
    plan.edges = SystemEdges(
        low=np.concatenate((e.low, extra.low)),
        high=np.concatenate((e.high, extra.high)),
        rise=np.concatenate((e.rise, extra.rise)),
        liftable=np.concatenate((e.liftable, extra.liftable)),
        preferred=np.concatenate((e.preferred, extra.preferred)),
        rarity=np.concatenate((e.rarity, extra.rarity)),
    )
    plan.visible = np.concatenate((plan.visible, np.zeros(extra.low.size, dtype=np.bool_)))
    for k, hi in enumerate(extra.high.tolist(), start=first):
        plan.by_top.setdefault(hi, []).append(k)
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

    Yields:
        The route batches.
    """
    out = _two_way_join(ctx=ctx, plan=plan, pair=pair)
    if out.joined is None:
        return frozenset()
    elif isinstance(out.joined, Proposal):
        placed = [*pair.earlier, *out.placed]
        below = yield from _then_rest(ctx=ctx, plan=plan, prop=out.joined, earlier=placed, progress=progress)
        return below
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

    Yields:
        The route batches.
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
_FURTHER_CLASSES: Final = (RunClass.EASY, RunClass.INTERMEDIATE)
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

    Yields:
        The one route batch.
    """
    # Owner rule: a join of two-way lifts skiers ride down has no slope of its own, so its tops open none.
    sloped = [i for i, prop in enumerate(ctx.proposals) if not prop.ridden_down]
    offers = [_offers_of(ctx=ctx, prop=ctx.proposals[i]) for i in sloped]
    k = plan.rounds
    plan.rounds += 1

    def report(*, done: int, total: int) -> None:
        progress.advance(stage=Stage.CONNECT, done=round_tick(k=k, done=done, total=total), total=ROUND_TICKS)

    yield from route_all(ctx=ctx, traces=[t for tops in offers for _, o in tops for t in o], report=report)
    state = _piste_state(ctx=ctx, nodes={}, merges={})
    for i, tops in zip(sloped, offers, strict=True):
        ctx.proposals[i] = _with_further(ctx=ctx, prop=ctx.proposals[i], tops=tops, state=state)


def _new_tops(*, prop: Proposal) -> list[GenLift]:
    """One lift per new top station of a join: a top that is a node of the join itself, not of the design."""
    return list({x.top: x for x in prop.lifts if x.top in prop.nodes}.values())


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
    """How far apart a heading is from the nearest of others: |u - v| = 2 sin(angle / 2), 2 where there are none."""
    return min((float(np.hypot(*(heading - o))) for o in others), default=2.0)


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
    for x in _new_tops(prop=prop):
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

    Two kinds of slopeline are offered. One per way off the top: one step of the class's skiing graph onto a king
    neighbour, then the least-cost way of the class's field down to where it first meets what the join builds on but
    the top's runs (*Run fields*), so every way off the top offers its own line, also onto a face whose cheapest way
    down follows a run of the top. And one per place below the top that a run meets: the top's least-cost slopeline
    there, cut where it first meets the design again after leaving it, so a way that rejoins the top's runs lower
    down ends where it meets them. Per class and kind they are taken the farthest way from the top's runs first, each
    kept as a way of its own by `_apart_first` with the class's narrowest belt, so a slopeline that could only be one
    piste with a way kept is never routed, and a way one class or kind cannot route stays open to the other.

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
    """The slopelines of a class from a top of both kinds `_offered` names: one per way off it, one per place below.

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
    fan = [np.concatenate(([source], fields[cls].trace(cell=v))) for v in ways.tolist()]
    lower = np.flatnonzero(anywhere & (pg.z(cells=np.arange(pg.n)) < z))
    tree = [
        _first_meeting(path=path, meets=anywhere)
        for path, _ in slopelines_below(ctx=ctx, source=source, targets=lower, classes=(cls,))
    ]
    return fan, [t for t in tree if t is not None]


def _belt_at_top(*, ctx: Ctx, run: GenRun) -> tuple[F64, float]:
    """A run's line and its built half-width at its start, m."""
    return run.run.xy, belt_half(cross_slope=run.run.m.cross, run_class=run.run.label, runs=ctx.rules.runs).item(0)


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
        xy, half, what = left.pop(
            max(range(len(left)), key=lambda j: _apart(heading=_heading(xy=left[j][0]), others=heads))
        )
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

    Of a top's routed runs on their final lines, `_apart_first` keeps those that are ways of their own and braid with
    and lie beside no run of the design or of the joins (*One piste per run*), each kept counting for the next: no two
    kept runs are one piste and none is left in pieces.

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
            state.lines.append(what.run.xy)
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
        return _two_way_systems(plan=plan, ends=ends, failed=failed)
    else:
        msg = "unreachable: both groups have stations or not"
        raise ValueError(msg)


def _two_way_systems(
    *, plan: _Plan, ends: tuple[NDArray[np.intp], NDArray[np.intp]], failed: set[int]
) -> tuple[float, list[int]] | None:
    """The cost and systems of the fewest two-way lifts between two groups that both have stations, or None."""
    src, dst = ends
    graph, arc = _two_way_arcs(plan=plan, failed=failed)
    dist, pred, _ = dijkstra(graph, indices=src, min_only=True, return_predecessors=True)
    best = int(dst[np.argmin(dist[dst])])
    reached = bool(np.isfinite(dist[best]))
    if not reached:
        return None
    elif reached:
        stations = [best]
        while int(pred[stations[-1]]) >= 0:
            stations.append(int(pred[stations[-1]]))
        return float(dist[best]), [arc[a, b] for a, b in pairwise(stations)]
    else:
        assert_never(reached)


def _two_way_arcs(
    *, plan: _Plan, failed: set[int]
) -> tuple[csr_array[np.float64, tuple[int, int]], dict[tuple[int, int], int]]:
    """The undirected graph of the liftable systems left, and each one's system by its two stations, either way round.

    Args:
        plan: The station graph.
        failed: Systems whose lift cannot be built as a two-way lift.

    Returns:
        The graph over the stations and the system of each station pair.
    """
    edges = plan.edges
    n = plan.xy.shape[0]
    usable = edges.liftable.copy()
    usable[sorted(plan.liftless | failed)] = False
    ks = np.flatnonzero(usable)
    rho_max = max(float(np.max(edges.rarity, initial=0.0)), float(np.finfo(np.float64).tiny))
    w = 1.0 + edges.rarity[ks] / (2.0 * (n + 1) * rho_max)
    lo, hi = edges.low[ks], edges.high[ks]
    graph = csr_array((np.concatenate((w, w)), (np.concatenate((lo, hi)), np.concatenate((hi, lo)))), shape=(n, n))
    arc = {(int(a), int(b)): int(k) for a, b, k in zip(lo.tolist(), hi.tolist(), ks.tolist(), strict=True)}
    arc.update({(b, a): k for (a, b), k in list(arc.items())})
    return graph, arc


def _two_way_join(*, ctx: Ctx, plan: _Plan, pair: _Join) -> _Outcome:
    """The join of two groups by the fewest two-way lifts that skiers ride up and down, without runs of their own.

    The last resort where no chain of systems joins: each lift is a generatable two-way type its line admits, inside the
    lasso, strictly laid out and in conflict with no lift of an earlier join or of its own path.

    Args:
        ctx: The extension context.
        plan: The station graph.
        pair: The groups to join.

    Returns:
        The joining proposal or none.

    Raises:
        ContractError: The built lifts do not join the groups.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    node_at, ends = _ends(model=model, plan=plan, pair=pair)
    built = _two_way_search(ctx=ctx, plan=plan, ends=ends, node_at=node_at, earlier=pair.earlier)
    if built is None:
        return _Outcome(joined=None, placed=[], in_way=frozenset())
    elif isinstance(built, _Built):
        raw = _to_proposal(ctx=ctx, plan=plan, built=built, ridden_down=True)
        prop = replace(raw, depends_on=depends(ctx=ctx, prop=raw))
        joined = working_model(base=ctx.model, proposals=[*ctx.proposals, prop])
        graph = build_graph(model=joined, window=ctx.window, rules=ctx.rules)
        labels = scc_labels(graph=graph)
        a = {int(labels.item(graph.index(node_id=n))) for n in pair.a}
        b = {int(labels.item(graph.index(node_id=n))) for n in pair.b}
        if not a & b:
            msg = "a chain of two-way lifts does not join the networks it links"
            raise ContractError(msg)
        elif a & b:
            return _Outcome(joined=prop, placed=built.placed, in_way=frozenset())
        else:
            msg = "unreachable: the groups share a component or not"
            raise ValueError(msg)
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
        return first_layout(
            ctx=ctx, bottom_ll=bottom.lonlat, top_ll=top.lonlat, types=[t for t in fit if t in BIDIRECTIONAL]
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
        stations = (int(plan.edges.low.item(k)), int(plan.edges.high.item(k)))
        bottom, top = (_station(plan=plan, k=s, node_at=node_at) for s in stations)
        line = _Placed(edge=k, bottom=plan.xy[stations[0], :], top=plan.xy[stations[1], :])
        geo = _two_way_lift(ctx=ctx, plan=plan, ends=(bottom, top), line=line, lifts=earlier)
        clash = _in_way(ctx=ctx, line=line, lifts=placed)
        if geo is None:
            liftless.add(k)
        elif clash:  # in the way of a lift of this path only: another path may hold either
            pairs.extend(frozenset({k, j}) for j in sorted(clash))
        elif isinstance(geo, LiftGeometry):
            systems.append(_system(ctx=ctx, ends=(bottom, top), line=line, runs=(), geo=geo))
            placed.append(line)
            shared.update({n.id: (s, n) for s, n in zip(stations, (bottom, top), strict=True) if s not in node_at})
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
