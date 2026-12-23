# Copyright (c) 2026 Michael Medek
"""Joining the networks inside the lasso into one by slopes.

A join is systems (a lift with its own run down) and runs alone that a skier crosses both ways, on a lattice of the
learned station separation, peaks and network nodes; the cheapest is built, a failing piece leaves the search, rerun.
"""

import heapq
import math
from collections.abc import Generator
from dataclasses import dataclass, replace
from itertools import combinations, count, pairwise
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from skicore.classify import classify
from skicore.commonness import line_log_commonness, log_type_posterior
from skicore.constants import PLAN_ARRAY_BYTES, STEEP_LONG_M, STEEP_SHORT_M
from skicore.derive import DeriveCache, measure_slope
from skicore.earthwork import graded_share
from skicore.errors import ContractError
from skicore.fields import PLAN_VALUES, bounded_slopelines, local_maxima
from skicore.geo import (
    F64,
    Arr,
    LocalFrame,
    compass_sector,
    crossing_pairs,
    frame_for,
    pair_distance,
    points_in_polygon,
    segment_inside_polygon,
)
from skicore.glide import AT_REST, can_glide, push_head
from skicore.graph import SkiGraph, build_graph, scc_labels, skiable_labels
from skicore.kinds import (
    BIDIRECTIONAL,
    COMPASS_ORDER,
    GENERATABLE,
    RUN_CLASS_ORDER,
    LiftType,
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
from skicore.polyline import cumulative_length, mean_deviation, points_to_polyline, steepest_window
from skicore.progress import Progress
from skicore.propose import (
    PREFERRED_TYPES,
    ROUND_TICKS,
    Ctx,
    GenLift,
    GenRun,
    Proposal,
    RouteBatch,
    Routing,
    System,
    depends,
    first_layout,
    generated_capacity,
    grown_labels,
    horizon,
    lift_conflicts,
    lift_segments,
    next_proposal_id,
    node_entry,
    node_of,
    preferred_masks,
    preferred_types,
    proposal_ref,
    ranked_lift,
    rename_system,
    round_tick,
    route_all,
    snapped_run,
    working_model,
)
from skicore.router import RoutedRun
from skicore.rules import Rules
from skicore.sites import site_feasible, site_log_commonness, site_measures
from skicore.terrain import DemWindow, elevation
from skicore.walks import Pairs, walk_directions
from skicore.width import belt_half

_NONE = dict.fromkeys(GENERATABLE, 0)  # no lifts pending in the current step
MIN_NETWORKS: Final = 2  # a join needs two networks
_BRAID_CROSSINGS: Final = 2  # a line crossed a second time is crossed again: the least braid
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


def _merged(*, graph: SkiGraph, a: set[str], b: set[str]) -> bool:
    labels = skiable_labels(graph=graph)
    return bool(
        {int(labels.item(graph.index(node_id=n))) for n in a} & {int(labels.item(graph.index(node_id=n))) for n in b}
    )


def _to_proposal(*, ctx: Ctx, plan: "_Plan", built: "_Built", ridden_down: bool) -> Proposal:
    """The systems of one join as one proposal.

    The chain's stations keep one id across its systems and stay known as stations to the later joins; every other
    proposal-local node is renamed per system.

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
    prop = Proposal(
        id=pid, depends_on=(), nodes=nodes, runs=tuple(runs), lifts=tuple(lifts), score=0.0, ridden_down=ridden_down
    )
    return replace(prop, depends_on=depends(ctx=ctx, prop=prop))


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
    sector = compass_sector(bearing=np.degrees(np.arctan2(d[:, 0], d[:, 1])))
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
    if (edge, cls) not in plan.traces:
        _trace_top(ctx=ctx, plan=plan, edge=edge, cls=cls)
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

    It is the easiest class whose slopeline keeps within its 300 m cap, else the easiest that skis there at all; the
    classes after the first that keeps within its cap are not traced.

    Args:
        ctx: The extension context.
        plan: The station graph.
        edge: The system.

    Returns:
        The class with its slopeline, or nothing.
    """
    first: list[tuple[RunClass, NDArray[np.intp]]] = []
    for cls in RUN_CLASS_ORDER:
        t = _trace(ctx=ctx, plan=plan, edge=edge, cls=cls)
        if t is None:
            continue
        elif _keeps_cap(ctx=ctx, cells=t, cls=cls):
            return [(cls, t)]
        elif first:
            continue
        elif not first:
            first = [(cls, t)]
        else:
            msg = "unreachable: a class was traced first or not"
            raise ValueError(msg)
    return first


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
    depth: int  # the rank within its groups up to which a system is in view of the chain
    cost: float
    visible: NDArray[np.bool_]  # the systems in view of the chain


@dataclass(eq=False)
class ChainSearch:
    """The cheapest joins of two station sets that hold no forbidden combination of lifts, cheapest first.

    A join goes there and back, up by lifts (each with its run), down by runs alone; for rarity and glide deficit a lift
    costs 1 + at most 1/(2(n + 1)), a run alone 1/(4(n + 1)) + as much (n stations); forbidden sets split (Lawler 1972).
    """

    low: NDArray[np.intp]  # each system's bottom station
    high: NDArray[np.intp]  # each system's top station
    liftable: NDArray[np.bool_]  # whether a lift may serve each system; else only its run alone
    rarity: F64  # each system's rarity, -ln C
    deficit: F64  # each system's run's deficit 1 - exp(-push / noise) L / (L + L_e) once routed, before it 1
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
        lift_w, run_w = self._weights(kept=kept)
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
                cost=(costs, run_w),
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
        cost = float(np.sum(lift_w[np.searchsorted(kept, np.asarray(sorted(lifts), dtype=np.intp))])) + float(
            np.sum(run_w[np.searchsorted(kept, np.asarray(sorted(only), dtype=np.intp))])
        )
        return Chain(systems=sorted(lifts), slopes=sorted(only), depth=0, cost=cost, visible=keep)

    def _weights(self, *, kept: NDArray[np.intp]) -> tuple[F64, F64]:
        """The lift arc and the run arc cost of each of the given systems."""
        # A join holds at most 2n arcs, so with every extra term below 1/(2(n + 1)) they sum to less than one lift.
        scale = 2.0 * float(self.n + 1)
        top = max(float(np.max(self.rarity, initial=0.0)), np.finfo(np.float64).tiny)
        lift_w = 1.0 + (self.rarity[kept] / top + self.deficit[kept]) / (2.0 * scale)
        return lift_w, (1.0 + self.deficit[kept]) / (2.0 * scale)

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
            return Chain(systems=best.systems, slopes=best.slopes, depth=depth, cost=best.cost, visible=visible)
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
                systems=last.systems, slopes=last.slopes, depth=self.deepest + 1, cost=last.cost, visible=last.visible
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
        if banned != self.banned or liftless != self.liftless:
            self.restart()
            self.banned, self.liftless = frozenset(banned), frozenset(liftless)
            # The bans and the lifts out hold for every branch until they change: their masks once.
            self.masks = (self.mask_of(systems=banned), self.mask_of(systems=liftless))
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
                for k in sorted(clash):
                    child = excluded | {k}
                    if child not in self.seen:
                        self.seen.add(child)
                        heapq.heappush(self.frontier, (0, 0.0, len(self.seen), child))
            else:
                assert_never(clash)
        return None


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
        if in_way:
            blocked[k] = in_way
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
    """The cheapest join of two networks by lifts with their own runs and runs skied alone; none when none exists.

    Lifts are checked before runs are routed: a failed run removes its system, a failed lift leaves its run, and two
    lifts in mutual conflict exclude only joins holding both; each step bans part of the last join, so the search ends.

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
    while True:
        banned = dead | plan.transport | {k for k, r in plan.runs.items() if r is None}
        liftless = plan.liftless | set(blocked)
        found = search.next(banned=banned, liftless=liftless)
        if found is None:
            return _Outcome(joined=None, placed=[], in_way=frozenset[int]().union(*blocked.values()))
        elif isinstance(found, tuple):
            chain = found[0]
            plan.visible = chain.visible
        else:
            assert_never(found)
        if not _check_lifts(ctx=ctx, plan=plan, systems=chain.systems):
            continue
        elif edges := _unverified(plan=plan, search=search, chain=chain, bans=(banned, liftless | found[1])):
            yield from _verify(ctx=ctx, plan=plan, edges=edges, progress=progress)
            _note_deficits(ctx=ctx, plan=plan, search=search, edges=edges)
        elif not edges:
            built = _build(ctx=ctx, plan=plan, chain=chain, node_at=node_at, earlier=pair.earlier)
            dead |= built.dead
            plan.liftless |= built.liftless
            blocked.update(built.blocked)
            _forbid(search=search, pairs=built.pairs)
            if built.failed:
                continue
            elif not built.failed:
                built = _shared(ctx=ctx, plan=plan, chain=chain, at=(node_at, model, pair), built=built)
                prop = _joined(
                    ctx=ctx, plan=plan, pair=pair, built=_one_piste(ctx=ctx, plan=plan, pair=pair, built=built)
                )
                return _Outcome(joined=prop, placed=built.placed, in_way=frozenset[int]().union(*blocked.values()))
            else:
                assert_never(built.failed)
        else:
            msg = "unreachable: the join's runs are verified or not"
            raise ValueError(msg)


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
    prop = _to_proposal(ctx=ctx, plan=plan, built=built, ridden_down=False)
    graph = build_graph(
        model=working_model(base=ctx.model, proposals=[*ctx.proposals, prop]), window=ctx.window, rules=ctx.rules
    )
    return _merged(graph=graph, a=pair.a, b=pair.b)


def _one_piste(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> _Built:
    """The join with one run per piste: doubled runs removed, braiding and side-by-side runs merged into one.

    A merge never costs the join: where the merged runs leave the networks apart, the join keeps its runs as built.
    """
    single = _single_runs(ctx=ctx, built=built)
    merged = _merged_runs(ctx=ctx, built=single)
    joins = _merged_with(ctx=ctx, plan=plan, pair=pair, built=merged)
    if joins:
        return merged
    elif not joins:
        return single
    else:
        assert_never(joins)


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


@dataclass(frozen=True, eq=False)
class _Braid:
    """Where a run braids with another line: the first and the last of its crossings, as arc lengths and points."""

    first: tuple[float, F64]
    last: tuple[float, F64]
    leaves: bool  # the other line passes the run's start within the merge distance above the first crossing
    rejoins: bool  # the other line passes the run's end within the merge distance below the last crossing


def _merged_runs(*, ctx: Ctx, built: _Built) -> _Built:
    """The join with each run that braids with a longer run skiing that run between their first and last crossing.

    Real runs that meet merge, so a run crossing a longer one twice rides it from the first crossing (*Walks*) to the
    last, unless it passes its end within the merge distance; longest first, a piece failing the gates keeps it whole.

    Args:
        ctx: The extension context.
        built: The join's systems and runs.

    Returns:
        The join with each braiding run in its pieces, and the nodes where they meet the other runs.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    state = _Merging(
        model=model,
        lines=[ctx.frame.xy_of(lonlat=sl.coords[:, :2]) for sl in model.slopes.values()],
        nodes={k: v for k, (_, v) in built.shared.items()},
        merges=dict(built.merges),
        belts=design_belts(model=model, window=ctx.window, rules=ctx.rules, cache=ctx.cache, frame=ctx.frame),
    )
    final: dict[int, tuple[GenRun, ...]] = {}
    for run in sorted([r for sys in built.systems for r in sys.runs] + built.slopes, key=lambda r: -r.run.m.length):
        final[id(run)] = _unbraided(ctx=ctx, state=state, run=run)
    return replace(
        built,
        systems=[replace(sys, runs=tuple(p for r in sys.runs for p in final[id(r)])) for sys in built.systems],
        slopes=[p for r in built.slopes for p in final[id(r)]],
        merges=state.merges,
    )


@dataclass(eq=False)
class _Merging:
    """The lines a join's runs are compared with so far, the nodes they end at, and the merge nodes made."""

    model: Model
    lines: list[F64]
    nodes: dict[str, Node]
    merges: dict[str, Node]
    belts: list[tuple[F64, F64]]  # the design's runs and the join's kept so far: line and built half-width, m


def _unbraided(*, ctx: Ctx, state: _Merging, run: GenRun) -> tuple[GenRun, ...]:
    """A run as the pieces that braid with no line kept before, each piece examined again, and kept for the next.

    Args:
        ctx: The extension context.
        state: The lines and nodes so far; receives the kept pieces and the new merge nodes.
        run: The run.

    Returns:
        Its pieces, the run itself where it braids with nothing or a piece fails the run gates.
    """
    half = belt_half(cross_slope=run.run.m.cross, run_class=run.run.label, runs=ctx.rules.runs)
    braid = _braid(line=run.run.xy, others=state.lines, merge=ctx.rules.hubs.merge_m)
    if braid is None:
        braid = _beside(line=run.run.xy, half=half, belts=state.belts, merge=ctx.rules.hubs.merge_m)
    pieces: list[GenRun | None] = []
    spec: list[tuple[Node, Node, tuple[float, F64], tuple[float, F64]]] = []
    if braid is not None:
        known = state.nodes | state.merges
        ends = (
            node_of(nodes=known, model=state.model, ref=run.start),
            node_of(nodes=known, model=state.model, ref=run.end),
        )
        spec = _pieces(ctx=ctx, run=run, braid=braid, ends=ends, k=len(state.merges))
        pieces = [
            snapped_run(
                ctx=ctx,
                run=replace(run.run, xy=_piece(xy=run.run.xy, lo=lo, hi=hi)),
                start=a,
                end=b,
                entry_head=node_entry(ctx=ctx, node_id=a.id),
            )
            for a, b, lo, hi in spec
        ]
        spec, pieces = _without_short_branch(braid=braid, spec=spec, pieces=pieces)
    whole = [p for p in pieces if p is not None]
    if braid is None or len(whole) < len(pieces):
        state.lines.append(run.run.xy)
        state.belts.append((run.run.xy, half))
        return (run,)
    elif len(whole) >= len(pieces):
        state.merges.update({n.id: n for a, b, _, _ in spec for n in (a, b) if n.id.startswith(_MERGE_PREFIX)})
        return tuple(q for p in whole for q in _unbraided(ctx=ctx, state=state, run=p))
    else:
        msg = "unreachable: a run braids into whole pieces or not"
        raise ValueError(msg)


def _without_short_branch(
    *,
    braid: _Braid,
    spec: list[tuple[Node, Node, tuple[float, F64], tuple[float, F64]]],
    pieces: list[GenRun | None],
) -> tuple[list[tuple[Node, Node, tuple[float, F64], tuple[float, F64]]], list[GenRun | None]]:
    """The pieces without a last branch the run gates refuse: the run then ends where it meets the other line.

    A branch back to the run's end that cannot be built leaves the skier on the other line, as a run that rejoins it.
    """
    refused = not braid.rejoins and bool(pieces) and pieces[-1] is None
    if refused:
        return spec[:-1], pieces[:-1]
    elif not refused:
        return spec, pieces
    else:
        assert_never(refused)


def _pieces(
    *, ctx: Ctx, run: GenRun, braid: _Braid, ends: tuple[Node, Node], k: int
) -> list[tuple[Node, Node, tuple[float, F64], tuple[float, F64]]]:
    """The pieces a braiding run keeps, each with its nodes and its ends along the run.

    From its start to the first crossing unless the other line leaves from there, and from the last crossing to its
    end unless the other line passes that end.

    Args:
        ctx: The extension context.
        run: The run.
        braid: How it braids.
        ends: Its start and end nodes.
        k: The first free number of the merge nodes, which names the new ones.

    Returns:
        Per piece its start and end node and its ends along the run (arc length and point).
    """
    xy = run.run.xy
    out: list[tuple[Node, Node, tuple[float, F64], tuple[float, F64]]] = []
    if not braid.leaves:
        out.append((ends[0], _merge_node(ctx=ctx, at=braid.first[1], k=k), (0.0, xy[0, :]), braid.first))
    if not braid.rejoins:
        out.append(
            (_merge_node(ctx=ctx, at=braid.last[1], k=k + len(out)), ends[1], braid.last, (run.run.m.length, xy[-1, :]))
        )
    return out


def _merge_node(*, ctx: Ctx, at: F64, k: int) -> Node:
    """A node where a run meets a run it braids with, at a point of the frame."""
    ll = ctx.frame.lonlat_of(xy=at[None, :])
    z = elevation(window=ctx.window, lon=ll[:, 0], lat=ll[:, 1]).item(0)
    return Node(id=f"{_MERGE_PREFIX}{k}", lon=ll.item(0, 0), lat=ll.item(0, 1), z=z)


def _piece(*, xy: F64, lo: tuple[float, F64], hi: tuple[float, F64]) -> F64:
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
    r, w, d = a[i + 1] - a[i], b[j + 1] - b[j], b[j] - a[i]
    den = r[:, 0] * w[:, 1] - r[:, 1] * w[:, 0]  # a proper crossing is of segments that are not parallel
    t = (d[:, 0] * w[:, 1] - d[:, 1] * w[:, 0]) / den
    u = (d[:, 0] * r[:, 1] - d[:, 1] * r[:, 0]) / den
    sa, sb = cumulative_length(xy=a), cumulative_length(xy=b)
    arc_a = sa[i] + t * (sa[i + 1] - sa[i])
    order = np.argsort(arc_a, kind="stable")
    arc_b = sb[j] + u * (sb[j + 1] - sb[j])
    return arc_a[order], arc_b[order], np.asarray((a[i] + t[:, None] * r)[order], dtype=np.float64)


def _braid(*, line: F64, others: list[F64], merge: float) -> _Braid | None:
    """How a line braids with the first line it braids with along it, if any.

    It braids with a line it crosses twice or more beyond the merge distance from its start, each crossing farther
    down both lines.

    Args:
        line: The run's line, (n, 2) in the frame.
        others: The lines it is compared with.
        merge: The merge distance, m.

    Returns:
        The braid whose first crossing comes first along the line, or None.
    """
    lo, hi = np.min(line, axis=0), np.max(line, axis=0)
    best: _Braid | None = None
    boxed = (o for o in others if not (np.any(np.max(o, axis=0) < lo) or np.any(np.min(o, axis=0) > hi)))
    for other in boxed:
        braid = _braid_with(line=line, other=other, merge=merge)
        if braid is not None and (best is None or braid.first[0] < best.first[0]):
            best = braid
    return best


def _braid_with(*, line: F64, other: F64, merge: float) -> _Braid | None:
    """How a line braids with one other line: two or more crossings beyond the merge distance, farther down both."""
    arc_a, arc_b, points = _crossings(a=line, b=other)
    beyond = np.flatnonzero(arc_a > merge)
    braids = beyond.size >= _BRAID_CROSSINGS and not arc_b.item(beyond.item(-1)) <= arc_b.item(beyond.item(0))
    if not braids:
        return None
    elif braids:
        i, j = beyond.item(0), beyond.item(-1)
        d, s = points_to_polyline(points_xy=line[[0, -1], :], line_xy=other)
        leaves = bool(d.item(0) <= merge and s.item(0) < arc_b.item(i))
        rejoins = bool(d.item(1) <= merge and s.item(1) > arc_b.item(j))
        return _Braid(first=(arc_a.item(i), points[i]), last=(arc_a.item(j), points[j]), leaves=leaves, rejoins=rejoins)
    else:
        assert_never(braids)


def shared_pistes(*, belts: list[tuple[F64, F64]], design: list[tuple[F64, F64]], merge: float) -> int:
    """The pairs of runs that lie side by side as one piste: a generated run beside another or beside a design slope.

    The emitted runs of a join hold none: a run that would ends where it meets the other one and leaves it again as a
    branch where they part, so the shared part exists once.

    Args:
        belts: Each generated run's line in one frame and its built half-width per vertex, m.
        design: The same for every slope of the design the runs were planned on.
        merge: The merge distance, m.

    Returns:
        The number of such pairs, of two generated runs the shorter one first.
    """
    order = sorted(range(len(belts)), key=lambda k: -cumulative_length(xy=belts[k][0]).item(-1))
    pairs = [(belts[a], belts[b]) for i, a in enumerate(order) for b in order[:i]]
    pairs += [(run, slope) for run in belts for slope in design]
    return sum(
        _shared_with(line=run[0], half=run[1], other=other[0], other_half=other[1], merge=merge) is not None
        for run, other in pairs
        if _within_reach(a=run, b=other)
    )


def run_belts(*, runs: list[GenRun], rules: Rules, frame: LocalFrame) -> list[tuple[F64, F64]]:
    """Each generated run as its line in the frame and its built half-width per vertex."""
    return [
        (frame.xy_of(lonlat=r.lonlat), belt_half(cross_slope=r.run.m.cross, run_class=r.run.label, runs=rules.runs))
        for r in runs
    ]


def _within_reach(*, a: tuple[F64, F64], b: tuple[F64, F64]) -> bool:
    """Whether two belts' boxes, each grown by its widest half, meet: belts whose boxes do not can never overlap."""
    reach = np.max(a[1]) + np.max(b[1])
    lo, hi = np.min(a[0], axis=0) - reach, np.max(a[0], axis=0) + reach
    return not bool(np.any(np.max(b[0], axis=0) < lo) or np.any(np.min(b[0], axis=0) > hi))


def design_belts(
    *, model: Model, window: DemWindow, rules: Rules, cache: DeriveCache, frame: LocalFrame
) -> list[tuple[F64, F64]]:
    """Every slope of a design as its line in the frame and its built half-width per vertex.

    Args:
        model: The design.
        window: The terrain window.
        rules: The planner rules.
        cache: The derive cache of the slopes' measures.
        frame: The frame the lines are given in.
    """
    out: list[tuple[F64, F64]] = []
    for sl in model.slopes.values():
        m = measure_slope(slope=sl, window=window, rules=rules, cache=cache)
        run_class = sl.run_class(terrain=classify(steep300=m.steep300, rules=rules))
        half = belt_half(cross_slope=m.cross, run_class=run_class, runs=rules.runs)
        out.append((frame.xy_of(lonlat=frame_for(lonlat=sl.coords[:, :2]).lonlat_of(xy=m.xy)), half))
    return out


def _beside(*, line: F64, half: F64, belts: list[tuple[F64, F64]], merge: float) -> _Braid | None:
    """The first stretch along a run on which it lies beside another run as one piste, if any.

    A run that does ends where it meets the other one and leaves it again where they part, a branch of it, so the
    shared part exists once: one piste that splits into branches, never two pistes side by side.

    Args:
        line: The run's line, (n, 2) in the frame.
        half: Its built half-width per vertex, m.
        belts: The design's runs and the join's runs kept so far, longer ones first, each line and its half-widths.
        merge: The merge distance, m.

    Returns:
        The shared stretch as a braid from where the run meets the other one to where it parts from it, or None.
    """
    found = [
        _shared_with(line=line, half=half, other=o, other_half=h, merge=merge)
        for o, h in belts
        if _within_reach(a=(line, half), b=(o, h))
    ]
    shared = [f for f in found if f is not None]
    return min(shared, key=lambda f: (f.first[0], -f.last[0]), default=None)


def _shared_with(*, line: F64, half: F64, other: F64, other_half: F64, merge: float) -> _Braid | None:
    """The first stretch along a run on which its belt overlaps one other run's belt longer than the short window.

    Belts overlap where the centrelines lie closer than the sum of the built half-widths, measured from each line's
    vertices to the other's segments, so neither line's vertex spacing hides an overlap; a run end within the merge
    distance of the other line is a junction of the two, whose merge distance the stretch does not count.
    """
    arc = cumulative_length(xy=line)
    lo, hi, d = _overlaps(line=line, half=half, other=other, other_half=other_half)
    leaves = (lo <= merge) & (d.item(0) <= merge)
    rejoins = (arc.item(-1) - hi <= merge) & (d.item(-1) <= merge)
    span = hi - lo - merge * (leaves.astype(np.float64) + rejoins.astype(np.float64))
    feet = [
        (_foot(line=line, arc=arc, at=a, other=other), _foot(line=line, arc=arc, at=b, other=other))
        for a, b in zip(lo.tolist(), hi.tolist(), strict=True)
    ]
    # Two pistes side by side descend the same way: the stretch runs down both lines.
    down = np.asarray([b[0] > a[0] for a, b in feet], dtype=np.bool_).reshape(-1)
    shared = np.flatnonzero((span > STEEP_SHORT_M) & down)
    if not shared.size:
        return None
    elif shared.size:
        k = shared.item(0)
        (_, met), (_, parted) = feet[k]
        return _Braid(
            first=(lo.item(k), met), last=(hi.item(k), parted), leaves=bool(leaves[k]), rejoins=bool(rejoins[k])
        )
    else:
        msg = "unreachable: a run lies beside the other run somewhere or nowhere"
        raise ValueError(msg)


def _overlaps(*, line: F64, half: F64, other: F64, other_half: F64) -> tuple[F64, F64, F64]:
    """Each stretch along a run on which its belt overlaps the other's, and its vertices' distances to the other line.

    Returns:
        The first and the last arc length of each stretch, and the distance of each vertex of the run, m.
    """
    arc, other_arc = cumulative_length(xy=line), cumulative_length(xy=other)
    d, s = points_to_polyline(points_xy=line, line_xy=other)
    back, t = points_to_polyline(points_xy=other, line_xy=line)
    # The other's vertices beside the run fill in between its own vertices; only the run's own vertices part the belts,
    # since a far vertex of the other line also has a nearest point on the run.
    beside = (back < other_half + np.interp(t, arc, half)) & (t > 0.0) & (t < arc.item(-1))
    own = d < half + np.interp(s, other_arc, other_half)
    at = np.concatenate((arc, t[beside]))
    order = np.argsort(at, kind="stable")
    near = np.concatenate((own, np.ones(int(np.count_nonzero(beside)), dtype=np.bool_)))[order]
    edges = np.diff(np.concatenate(([0], near.astype(np.int8), [0])))
    return at[order][np.flatnonzero(edges > 0)], at[order][np.flatnonzero(edges < 0) - 1], d


def _foot(*, line: F64, arc: F64, at: float, other: F64) -> tuple[float, F64]:
    """The point of the other line nearest the run's point at an arc length along it, and its arc on the other line."""
    point = np.asarray([[np.interp(at, arc, line[:, 0]), np.interp(at, arc, line[:, 1])]], dtype=np.float64)
    _, s = points_to_polyline(points_xy=point, line_xy=other)
    other_arc = cumulative_length(xy=other)
    on = np.asarray([np.interp(s.item(0), other_arc, other[:, c]) for c in (0, 1)], dtype=np.float64)
    return s.item(0), on


def _note_deficits(*, ctx: Ctx, plan: _Plan, search: ChainSearch, edges: list[int]) -> None:
    """Rank routed runs by how far they fall short of a glide on graded ground: 1 - exp(-push / noise) L / (L + L_e).

    The push a skier at rest adds to keep moving (*Glide rule*) is measured against the terrain's height noise, the
    tolerance of the glide rule itself, so a run within it still ranks below one a skier glides down without pushing;
    L / (L + L_e) is the share of its building that is normal grading (*Earthwork*), 0 deficit for a run with both.

    Args:
        ctx: The extension context.
        plan: The station graph with the routed runs.
        search: The pair's search; receives the deficits.
        edges: The systems just verified.
    """
    noise = ctx.rules.hubs.level_eps_m
    for k in edges:
        run = plan.runs[k]
        if run is not None:
            graded = graded_share(runs=[(run.m, run.routed_as)], rules=ctx.rules)
            search.deficit[k] = -math.expm1(-push_head(m=run.m, entry_head=AT_REST) / noise + math.log(graded))
    search.restart()  # a routed run's deficit lies below the largest one it held before


def _joined(*, ctx: Ctx, plan: _Plan, pair: _Join, built: _Built) -> Proposal:
    """A built join as one proposal, which must join its networks.

    Raises:
        ContractError: The built join does not join the networks.
    """
    prop = _to_proposal(ctx=ctx, plan=plan, built=built, ridden_down=False)
    joined = working_model(base=ctx.model, proposals=[*ctx.proposals, prop])
    graph = build_graph(model=joined, window=ctx.window, rules=ctx.rules)
    merged = _merged(graph=graph, a=pair.a, b=pair.b)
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
        joined = working_model(
            base=ctx.model, proposals=[*ctx.proposals, _systems_of(built=built, prop=prop, keep=trial)]
        )
        if _merged(graph=build_graph(model=joined, window=ctx.window, rules=ctx.rules), a=pair.a, b=pair.b):
            keep = trial
    kept = _systems_of(built=built, prop=prop, keep=keep)
    return replace(kept, depends_on=depends(ctx=ctx, prop=kept))


def _systems_of(*, built: _Built, prop: Proposal, keep: list[int]) -> Proposal:
    """A join's proposal with only the given systems, each with its lift and own runs, and every run skied alone."""
    ends = np.cumsum([0, *(len(sys.runs) for sys in built.systems)])
    own = [r for i in keep for r in prop.runs[ends[i] : ends[i + 1]]]
    return replace(prop, runs=(*own, *prop.runs[ends[-1] :]), lifts=tuple(prop.lifts[i] for i in keep))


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
    if below is not None:
        ctx.proposals.pop()
        _count(ctx=ctx, prop=prop, by=-1)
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
        if plan.two_way and not chained:
            below = yield from _two_way_rest(
                ctx=ctx, plan=plan, pair=_Join(a=a, b=b, forbidden=(), earlier=earlier), progress=progress
            )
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
    if below is not None:
        # The last resort: the same search over join orders, a pair no chain of systems joins joined by two-way lifts,
        # which may also take the lines whose run cannot glide, measured only now.
        _add_transport(ctx=ctx, plan=plan)
        plan.two_way = True
        below = yield from _join_rest(ctx=ctx, plan=plan, earlier=[], progress=progress)
    progress.advance(stage=Stage.CONNECT, done=1, total=1)
    return below is None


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
        prop = _to_proposal(ctx=ctx, plan=plan, built=built, ridden_down=True)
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
                if attempt.liftless:  # the same branch again, without the lifts no path can hold
                    heapq.heappush(queue, (cost, next(order), banned))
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
    for k in sorted(frozenset[int]().union(*pairs[:1])):
        if banned | {k} not in seen:
            seen.add(banned | {k})
            heapq.heappush(queue, (cost, next(order), banned | {k}))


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
