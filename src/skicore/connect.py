# Copyright (c) 2026 Michael Medek
"""Joining the networks inside the lasso into one by slopes.

The join is a chain of systems, each a lift up from one station to the next with its own run back down, so a skier
crosses the join both ways by skiing and riding lifts up.

Stations are a lattice of the learned station separation over the lasso plus the networks' own nodes, each node its
own station. A system edge joins two stations when a lift between them passes every learned rule of a generated lift
and its run back down can be skied; the cheapest chain (the fewest systems, then the most vertical) is built, and a
piece that cannot be built is taken out of the search, which then runs again.
"""

import heapq
from collections.abc import Generator
from dataclasses import dataclass, replace
from itertools import combinations, pairwise
from typing import TYPE_CHECKING, Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from skicore.constants import STEEP_LONG_M
from skicore.errors import ContractError
from skicore.fields import PLAN_VALUES
from skicore.geo import F64, Arr, compass_sector, points_in_polygon, segment_inside_polygon
from skicore.graph import SkiGraph, build_graph, skiable_labels
from skicore.kinds import COMPASS_ORDER, EXTENSION_CLASSES, GENERATABLE, RunClass, Stage
from skicore.lifts import LiftGeometry, line_profiles, measure_lines, profile_steps
from skicore.model import Model, Node
from skicore.polyline import steepest_window
from skicore.progress import Progress
from skicore.propose import (
    LAST_RESORT_TYPE,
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
    generated_capacity,
    grown_labels,
    joining_lift,
    lift_conflicts,
    lift_segments,
    next_proposal_id,
    preferred_masks,
    proposal_ref,
    rename_system,
    round_tick,
    route_all,
    snapped_run,
    working_model,
)
from skicore.router import RoutedRun

if TYPE_CHECKING:
    from collections.abc import Mapping

_NONE = dict.fromkeys(GENERATABLE, 0)  # no lifts pending in the current step
MIN_NETWORKS: Final = 2  # a join needs two networks
_SECTORS = len(COMPASS_ORDER)  # the compass sectors around a station


def components(*, ctx: Ctx, model: Model) -> list[set[str]]:
    """The networks to join, largest first.

    A network is a part of the grown networks a skier gets around by skiing and riding lifts up (never down) that
    holds a whole lift and at least one node inside the lasso; a part beyond the lasso (reachable only by riding a
    lift down) is not a network to join.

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


def _to_proposal(*, ctx: Ctx, plan: "_Plan", built: "_Built") -> Proposal:
    """The systems of one join as one proposal.

    The chain's stations keep one id across its systems and stay known as stations to the later joins; every other
    proposal-local node is renamed per system.

    Args:
        ctx: The extension context.
        plan: The station graph; learns the chain's stations under their proposal ids.
        built: The chain's systems, bottom first, and its stations.

    Returns:
        The proposal.
    """
    pid = next_proposal_id(ctx=ctx)
    systems, shared = built.systems, built.shared

    def keep(ref: str) -> str:
        station = ref in shared
        if station:
            return proposal_ref(pid=pid, ref=ref)
        elif not station:
            return ref
        else:
            assert_never(station)

    plan.station_of.update({keep(k): station for k, (station, _) in shared.items()})
    nodes: dict[str, Node] = {keep(k): Node(id=keep(k), lon=v.lon, lat=v.lat, z=v.z) for k, (_, v) in shared.items()}
    runs: list[GenRun] = []
    lifts: list[GenLift] = []
    for k, sys in enumerate(systems):
        sys_nodes, sys_runs, sys_lift = rename_system(sys=sys, pid=f"{pid}:{k}")
        nodes.update(sys_nodes)
        runs += [GenRun(start=keep(r.start), end=keep(r.end), lonlat=r.lonlat, run=r.run) for r in sys_runs]
        lifts.append(
            GenLift(bottom=keep(sys_lift.bottom), top=keep(sys_lift.top), geo=sys_lift.geo, capacity=sys_lift.capacity)
        )
    prop = Proposal(id=pid, depends_on=(), nodes=nodes, runs=tuple(runs), lifts=tuple(lifts), score=0.0)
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

    `preferred` tells whether a chairlift or a gondola may serve a system; else only an aerial tram may.
    """

    low: NDArray[np.intp]
    high: NDArray[np.intp]
    rise: F64
    preferred: NDArray[np.bool_]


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


def _profiles(*, ctx: Ctx, bottom_ll: F64, top_ll: F64) -> tuple[F64, F64]:
    """The overshoot and counter-descent of every line, in chunks whose sampled profiles fit the memory budget.

    Args:
        ctx: The extension context.
        bottom_ll: Bottom stations (lon, lat), (m, 2).
        top_ll: Top stations (lon, lat), (m, 2).

    Returns:
        The overshoot and the counter-descent of each line, m.
    """
    samples = int(np.max(profile_steps(a=bottom_ll, b=top_ll, rules=ctx.rules), initial=0)) + 1
    per_chunk = max(PLAN_VALUES // samples, 1)
    chunks = np.array_split(np.arange(len(bottom_ll)), max(-(-len(bottom_ll) // per_chunk), 1))
    out = [line_profiles(window=ctx.window, bottom_ll=bottom_ll[c], top_ll=top_ll[c], rules=ctx.rules) for c in chunks]
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def _system_edges(*, ctx: Ctx, ll: F64, pairs: tuple[NDArray[np.intp], NDArray[np.intp]]) -> SystemEdges:
    """Every uphill line between two stations that a generated lift of some type may take.

    The lines are measured by the same checks the lift builder applies, at the stations' own positions: the length,
    inclination and vertical a preferred type allows (a chairlift or gondola within its extremes, an aerial tram only
    where neither may serve), station slopes and top elevation, and ground that climbs as under real lifts.

    Args:
        ctx: The extension context.
        ll: Station positions (lon, lat).
        pairs: The lower and the higher station of every pair close enough for a lift.

    Returns:
        The candidate systems.
    """
    rules = ctx.rules
    lo, hi = pairs
    lines = measure_lines(window=ctx.window, frame=ctx.frame, bottom_ll=ll[lo], top_ll=ll[hi], rules=rules)
    allowed = preferred_masks(lines=lines, rules=rules)
    some: Arr = np.logical_or.reduce(tuple(allowed.values()))
    lo, hi = lo[some], hi[some]
    overshoot, counter = _profiles(ctx=ctx, bottom_ll=ll[lo], top_ll=ll[hi])
    serves = {
        t: allowed[t][some] & (overshoot <= rules.lifts[t].overshoot_max) & (counter <= rules.lifts[t].counter_max)
        for t in GENERATABLE
    }
    fit: Arr = np.logical_or.reduce(tuple(serves.values()))
    preferred: Arr = np.logical_or.reduce(tuple(serves[t] for t in PREFERRED_TYPES))
    return SystemEdges(low=lo[fit], high=hi[fit], rise=lines.rise[some][fit], preferred=preferred[fit])


def _all_system_edges(*, ctx: Ctx, st: "Stations", r: float) -> SystemEdges:
    """The candidate systems of every chunk of station pairs within `r`, in one set.

    Args:
        ctx: The extension context.
        st: The stations.
        r: The longest line a lift may serve.

    Returns:
        The candidate systems.
    """
    parts = [
        _system_edges(ctx=ctx, ll=st.ll, pairs=pairs)
        for pairs in _uphill_pairs(tree=cKDTree(st.xy), xy=st.xy, z=st.z, r=r)
    ]
    return SystemEdges(
        low=np.concatenate([p.low for p in parts]),
        high=np.concatenate([p.high for p in parts]),
        rise=np.concatenate([p.rise for p in parts]),
        preferred=np.concatenate([p.preferred for p in parts]),
    )


@dataclass(frozen=True, eq=False)
class _Ranking:
    """Systems grouped by one of their stations and the compass sector between their stations, each group best first."""

    order: NDArray[np.intp]  # the systems, group after group, best first within a group
    key: NDArray[np.intp]  # the group of each entry of `order`


def _rankings(*, xy: F64, z: F64, edges: SystemEdges) -> tuple[_Ranking, _Ranking]:
    """Per top station and sector the systems from the lowest bottom up, per bottom station from the highest top down.

    Runs end as low and lifts reach as high as the terrain allows, but in every group the systems a chairlift or a
    gondola may serve come before those only an aerial tram may; ties keep the systems' order.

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
    out: list[_Ranking] = []
    for station, height in ((high, z[low]), (low, -z[high])):
        order = np.lexsort((height, tram_only, sector, station))
        out.append(_Ranking(order=order, key=station[order] * _SECTORS + sector[order]))
    return out[0], out[1]


def _in_view(*, rankings: tuple[_Ranking, _Ranking], gone: NDArray[np.bool_], depth: int) -> NDArray[np.bool_]:
    """The systems in view: of every group the first `depth` + 1 systems still in the search.

    A system out of the search exposes the next of its groups, so a shorter line stands in for an extreme one whose
    run or layout fails; the groups are ranked once, so the exposure is deterministic.

    Args:
        rankings: The groups, best first.
        gone: The systems out of the search.
        depth: The rank within its group up to which a system is in view.

    Returns:
        A mask over the systems.
    """
    seen = np.zeros(gone.size, dtype=np.bool_)
    for r in rankings:
        alive = ~gone[r.order]
        key = r.key[alive]
        pos = np.arange(key.size)
        first = np.maximum.accumulate(np.where(np.diff(key, prepend=-1) != 0, pos, 0))
        seen[r.order[alive][pos - first <= depth]] = True
    return seen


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
    ski: dict[RunClass, csr_array[np.float64, tuple[int, int]]]  # each admitted class's ski edges, to trace a run on
    heaviest: dict[RunClass, float]  # each class's costliest ski edge, the step that proves a search exhausted
    segs: tuple[F64, F64]  # the design's lifts when the tool started, (bottoms, tops)
    traces: dict[tuple[int, RunClass], NDArray[np.intp] | None]  # (edge, class) -> slopeline, None when unskiable
    runs: dict[int, RoutedRun | None]  # verified edges: the run, or None when no admitted class passes the gates
    rounds: int  # verifying rounds so far, for the progress bar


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


def stations(*, ctx: Ctx, model: Model, nets: list[set[str]]) -> Stations:
    """Every network node inside the lasso as its own station, and every lattice cell no node lies on.

    Args:
        ctx: The extension context.
        model: The working model.
        nets: The networks to join.

    Returns:
        The stations.
    """
    pg = ctx.pg
    ids: list[str] = []
    for n in nets:
        ids += _inside_nodes(ctx=ctx, model=model, nodes=n)[0]
    node_ll: F64 = np.asarray([model.nodes[n].lonlat for n in ids], dtype=np.float64).reshape(-1, 2)
    node_xy = ctx.frame.xy_of(lonlat=node_ll)
    node_cells = pg.cells_of(xy=node_xy)
    lattice = np.setdiff1d(_lattice(ctx=ctx), node_cells)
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

    Returns:
        The station graph.
    """
    st = stations(ctx=ctx, model=model, nets=nets)
    # The longest line a type may serve: a preferred type's extreme length, the last resort's typical one.
    longest = max(
        ctx.rules.lifts[LAST_RESORT_TYPE].length[1], *(ctx.rules.lifts[t].extreme.length[1] for t in PREFERRED_TYPES)
    )
    edges = _all_system_edges(ctx=ctx, st=st, r=longest)
    graphs: Mapping[RunClass, tuple[csr_array[np.float64, tuple[int, int]], ...]] = ctx.pg.ski
    ski = {cls: graphs[cls][0] for cls in EXTENSION_CLASSES}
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
        ski=ski,
        heaviest={cls: float(np.max(m.data, initial=0.0)) for cls, m in ski.items()},
        segs=lift_segments(ctx=ctx, model=model),
        traces={},
        runs={},
        rounds=0,
    )


def _trace_top(*, ctx: Ctx, plan: _Plan, edge: int, cls: RunClass) -> None:
    """The cheapest slopelines of a class from a system's top down to its bottom and to its top's other bottoms in view.

    The search is limited to a cost that starts at the farthest bottom's distance, a slopeline costing at least its
    plane length, and doubles until every bottom is reached or the search stops growing over a span of at least the
    costliest step, so nothing beyond the bottoms is searched. Only the slopelines are kept.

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
    graph = plan.ski[cls]
    span = ctx.pg.xy(cells=lows) - ctx.pg.xy(cells=np.asarray([source], dtype=np.intp))
    limit = max(float(np.max(np.hypot(span[:, 0], span[:, 1]))), ctx.pg.terrain.step)
    reached = -1
    while True:
        dist, pred = dijkstra(graph, directed=True, indices=source, limit=limit, return_predecessors=True)
        settled = int(np.count_nonzero(np.isfinite(dist)))
        if np.isfinite(dist[lows]).all() or (settled == reached and limit / 2.0 >= plan.heaviest[cls]):
            break
        reached = settled
        limit *= 2.0
    pred_ix: NDArray[np.int32] = np.asarray(pred)
    for k, low in zip(edges, lows.tolist(), strict=True):
        if pred_ix.item(low) < 0:
            plan.traces[k, cls] = None
            continue
        path = [int(low)]
        while path[-1] != source:
            path.append(int(pred_ix.item(path[-1])))
        plan.traces[k, cls] = np.asarray(path[::-1], dtype=np.intp)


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
    xy, z = ctx.pg.xy(cells=cells), ctx.pg.z(cells=cells)
    step = np.diff(xy, axis=0)
    seg: F64 = np.hypot(step[:, 0], step[:, 1])
    s_along = np.concatenate((np.zeros(1), np.cumsum(seg)))
    return steepest_window(s=s_along, z=z, w=STEEP_LONG_M) <= ctx.rules.runs[cls].cap300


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
    for cls in EXTENSION_CLASSES:
        t = _trace(ctx=ctx, plan=plan, edge=edge, cls=cls)
        if t is None:
            continue
        if _keeps_cap(ctx=ctx, cells=t, cls=cls):
            return [(cls, t)]
        first = first or [(cls, t)]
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

    Returns:
        The classes with their slopelines.
    """
    passed = any(ctx.routed[c, t.tobytes()] is not None for c, t in first)
    if passed:
        return first
    elif not passed:
        tried = {cls for cls, _ in first}
        traced = [
            (cls, _trace(ctx=ctx, plan=plan, edge=edge, cls=cls)) for cls in EXTENSION_CLASSES if cls not in tried
        ]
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

    def first(done: int, total: int) -> None:
        progress.advance(stage=Stage.CONNECT, done=round_tick(k=k, done=done, total=2 * total), total=ROUND_TICKS)

    def second(done: int, total: int) -> None:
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
    """A chain of systems the search found: its systems, how deep into their groups it reaches, and its cost."""

    systems: list[int]
    depth: int  # the rank within its groups up to which a system is in view of the chain
    cost: float
    visible: NDArray[np.bool_]  # the systems in view of the chain


@dataclass(eq=False)
class ChainSearch:
    """The cheapest chains of systems between two station sets that hold no forbidden combination, cheapest first.

    A chain costs its systems, 1 each, plus less than 1/n for each one's missing vertical (n the station count), so
    the fewest systems come first and the most vertical decides between equally many. Systems work both ways, up by
    lift and down by run, so the station graph is undirected. A chain that holds every system of a forbidden
    combination splits into the chains without one of them (Lawler 1972), so a conflict between systems excludes
    only the chains that hold all of them. A chain sees the first systems of every group still in its search, as few
    as join the stations, so a weaker system serves only where the stronger ones leave no chain.
    """

    low: NDArray[np.intp]  # each system's bottom station
    high: NDArray[np.intp]  # each system's top station
    rise: F64  # each system's vertical
    n: int  # the station count
    starts: NDArray[np.intp]
    ends: NDArray[np.intp]
    index: dict[tuple[int, int], int]  # (low, high) station pair -> system
    rankings: tuple[_Ranking, _Ranking]
    deepest: int  # the depth at which every system still in the search is in view
    forbidden: list[frozenset[int]]  # combinations of systems no chain holds all of
    frontier: list[tuple[int, float, int, frozenset[int]]]  # (depth bound, cost bound, order, excluded systems)
    seen: set[frozenset[int]]  # every excluded set ever on the frontier
    banned: frozenset[int]  # the bans the bounds on the frontier hold for

    @classmethod
    def of(
        cls,
        *,
        edges: SystemEdges,
        xy: F64,
        z: F64,
        between: tuple[NDArray[np.intp], NDArray[np.intp]],
    ) -> "ChainSearch":
        """A search over every chain from a start station to an end station.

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
            rise=edges.rise,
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
        )

    def _system(self, *, a: int, b: int) -> int:
        """The system between two stations, either way round."""
        upward = (a, b) in self.index
        if upward:
            return self.index[a, b]
        elif not upward:
            return self.index[b, a]
        else:
            assert_never(upward)

    def _path(self, *, gone: NDArray[np.bool_], depth: int) -> Chain | None:
        """The cheapest chain of the systems in view at a depth that avoids the systems out of the search.

        Args:
            gone: The systems out of the search.
            depth: The rank within its group up to which a system is in view.

        Returns:
            The chain, or None when the systems in view join no start to an end.
        """
        visible = _in_view(rankings=self.rankings, gone=gone, depth=depth)
        keep = visible & ~gone
        w = 1.0 + (1.0 - self.rise[keep] / max(float(np.max(self.rise)), 1.0)) / (self.n + 1)
        lo, hi = self.low[keep], self.high[keep]
        shape = (self.n, self.n)
        mat = csr_array((np.concatenate((w, w)), (np.concatenate((lo, hi)), np.concatenate((hi, lo)))), shape=shape)
        dist, pred, _ = dijkstra(mat, directed=True, indices=self.starts, min_only=True, return_predecessors=True)
        reach = dist[self.ends]
        if not np.isfinite(reach).any():
            return None
        k = int(np.argmin(reach))
        path = [int(self.ends.item(k))]
        while pred.item(path[-1]) >= 0:
            path.append(int(pred.item(path[-1])))
        chain = [self._system(a=a, b=b) for a, b in pairwise(path[::-1])]
        return Chain(systems=chain, depth=depth, cost=float(reach.item(k)), visible=visible)

    def cheapest(self, *, banned: set[int]) -> Chain | None:
        """The cheapest chain that avoids the banned systems at the least depth that joins the stations at all.

        A deeper view holds every system of a shallower one, so whether a chain exists only grows with the depth and
        the least depth is found by bisection between the strongest systems and every system.

        Args:
            banned: Systems taken out of the search.

        Returns:
            The chain from a start to an end station, or None when no chain exists even with every system in view.
        """
        if self.low.size == 0 or self.starts.size == 0 or self.ends.size == 0:
            return None
        gone = np.zeros(self.low.size, dtype=np.bool_)
        gone[np.asarray(sorted(banned), dtype=np.intp)] = True
        found = self._path(gone=gone, depth=0)
        if found is not None:
            return found
        found = self._path(gone=gone, depth=self.deepest)
        if found is None:
            return None
        shallow, deep = 0, self.deepest  # no chain at `shallow`, `found` at `deep`
        while deep - shallow > 1:
            mid = (shallow + deep) // 2
            at = self._path(gone=gone, depth=mid)
            if at is None:
                shallow = mid
            elif isinstance(at, Chain):
                found, deep = at, mid
            else:
                assert_never(at)
        return found

    def forbid(self, *, systems: frozenset[int]) -> None:
        """No chain holds all of these systems from now on.

        Args:
            systems: The combination.
        """
        self.forbidden.append(systems)

    def next(self, *, banned: set[int]) -> tuple[Chain, frozenset[int]] | None:
        """The cheapest chain that avoids the banned systems and holds no forbidden combination, least depth first.

        A branch is dropped only when no chain is left with every system in view; bans and exclusions only grow, so
        none ever is again. A ban or an exclusion brings systems into view that may lower a branch's depth or cost, so
        every bound restarts from 0 when the bans grow and a new branch starts at 0; a bound is raised when it is
        stale, and the chain found stays on the frontier until a ban or a forbidden combination excludes it.

        Args:
            banned: Systems taken out of the search.

        Returns:
            The chain and the systems its branch excludes, or None when no chain is left.
        """
        if banned != self.banned:
            self.frontier = [(0, 0.0, order, excluded) for _, _, order, excluded in self.frontier]
            heapq.heapify(self.frontier)
            self.banned = frozenset(banned)
        while self.frontier:
            depth, bound, order, excluded = heapq.heappop(self.frontier)
            found = self.cheapest(banned=banned | excluded)
            if found is None:
                continue
            if (found.depth, found.cost) > (depth, bound):
                heapq.heappush(self.frontier, (found.depth, found.cost, order, excluded))
                continue
            held = set(found.systems)
            clash = next((f for f in self.forbidden if f <= held), None)
            if clash is None:
                heapq.heappush(self.frontier, (found.depth, found.cost, order, excluded))
                return found, excluded
            for k in sorted(clash):
                child = excluded | {k}
                if child not in self.seen:
                    self.seen.add(child)
                    heapq.heappush(self.frontier, (0, 0.0, len(self.seen), child))
        return None


def _station(*, plan: _Plan, k: int, node_at: dict[int, Node]) -> Node:
    """The node at station k: a node of the networks joined, or a new station on the terrain.

    Args:
        plan: The station graph.
        k: The station.
        node_at: The joined networks' nodes by station.

    Returns:
        The station's node.
    """
    if k in node_at:
        return node_at[k]
    lon, lat = plan.ll[k, :].tolist()
    return Node(id=f"chain:s{k}", lon=lon, lat=lat, z=float(plan.z.item(k)))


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
    snapped = snapped_run(ctx=ctx, run=run, start=top, end=bottom)
    if snapped is None:
        return None
    pa = ctx.frame.xy_of(lonlat=bottom.lonlat[None, :])[0, :]
    pb = ctx.frame.xy_of(lonlat=top.lonlat[None, :])[0, :]
    return _Hop(bottom=bottom, top=top, run=snapped, line=_Placed(edge=k, bottom=pa, top=pb))


def _own_line_ok(*, ctx: Ctx, plan: _Plan, line: _Placed) -> bool:
    """Whether a lift line stays inside the lasso and conflicts with no lift of the design.

    Args:
        ctx: The extension context.
        plan: The station graph.
        line: The line.

    Returns:
        Whether the line passes.
    """
    inside = segment_inside_polygon(a=line.bottom, b=line.top, polygon_xy=ctx.lasso_xy)
    return inside and not lift_conflicts(ctx=ctx, bottom=line.bottom, top=line.top, segs=plan.segs)


def _in_way(*, ctx: Ctx, line: _Placed, lifts: list[_Placed]) -> frozenset[int]:
    """The lifts a line crosses or runs side by side with closer than real lifts ever do.

    Args:
        ctx: The extension context.
        line: The new line.
        lifts: The lifts it must neither cross nor run against.

    Returns:
        Their edges.
    """
    return frozenset(
        p.edge
        for p in lifts
        if lift_conflicts(ctx=ctx, bottom=line.bottom, top=line.top, segs=(p.bottom[None, :], p.top[None, :]))
    )


def _system(*, ctx: Ctx, hop: _Hop, geo: LiftGeometry) -> System:
    """The lift from bottom to top serving its own run, at its type's generated capacity.

    Args:
        ctx: The extension context.
        hop: The system's stations, run and line.
        geo: The lift's layout.

    Returns:
        The system.
    """
    return System(
        fresh_xy=hop.line.top,
        network_xy=hop.line.bottom,
        nodes={},
        runs=(hop.run,),
        lift=GenLift(
            bottom=hop.bottom.id, top=hop.top.id, geo=geo, capacity=generated_capacity(geo=geo, rules=ctx.rules)
        ),
        score=0.0,
        fitting=(geo.lift_type,),
    )


@dataclass(frozen=True, eq=False)
class _Built:
    """A chain's systems once every one is built, else why some are not.

    `dead` systems fail on their own (their run snapped onto the stations fails its gates, or their line leaves the
    lasso, conflicts with a lift of the design or has no layout), `blocked` ones conflict with lifts of earlier joins,
    and each of `pairs` is two of the chain's systems whose lines conflict with each other.
    """

    systems: list[System]
    shared: dict[str, tuple[int, Node]]  # the chain's new stations: id -> (station, node)
    placed: list[_Placed]
    dead: frozenset[int]
    blocked: dict[int, frozenset[int]]  # system -> the earlier joins' lifts (edges) in its way
    pairs: list[frozenset[int]]


def _build(*, ctx: Ctx, plan: _Plan, chain: list[int], node_at: dict[int, Node], earlier: list[_Placed]) -> _Built:
    """The chain's systems, each lift the joining lift of its line; the chain's earlier lifts count in its mix.

    Args:
        ctx: The extension context.
        plan: The station graph.
        chain: The chain's systems.
        node_at: The joined networks' nodes by station.
        earlier: The lifts of the joins before this one.

    Returns:
        The systems, or the reasons some cannot be built.
    """
    systems: list[System] = []
    shared: dict[str, tuple[int, Node]] = {}
    placed: list[_Placed] = []
    dead: set[int] = set()
    blocked: dict[int, frozenset[int]] = {}
    pairs: list[frozenset[int]] = []
    extra = dict(_NONE)
    for k in chain:
        hop = _hop(ctx=ctx, plan=plan, k=k, node_at=node_at)
        if hop is None or not _own_line_ok(ctx=ctx, plan=plan, line=hop.line):
            dead.add(k)
            continue
        in_way = _in_way(ctx=ctx, line=hop.line, lifts=earlier)
        clash = _in_way(ctx=ctx, line=hop.line, lifts=placed)
        if in_way:
            blocked[k] = in_way
        pairs += [frozenset((j, k)) for j in sorted(clash)]
        if in_way or clash:
            continue
        geo = joining_lift(ctx=ctx, bottom_ll=hop.bottom.lonlat, top_ll=hop.top.lonlat, extra=extra)
        if geo is None:
            dead.add(k)
            continue
        systems.append(_system(ctx=ctx, hop=hop, geo=geo))
        placed.append(hop.line)
        extra[geo.lift_type] += 1
        stations = (int(plan.edges.low.item(k)), int(plan.edges.high.item(k)))
        shared.update({n.id: (s, n) for s, n in zip(stations, (hop.bottom, hop.top), strict=True) if s not in node_at})
    return _Built(systems=systems, shared=shared, placed=placed, dead=frozenset(dead), blocked=blocked, pairs=pairs)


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


def _alternatives(*, plan: _Plan, search: ChainSearch, chain: list[int], banned: set[int]) -> list[int]:
    """The chain together with alternatives that avoid its unverified systems, to verify in one batch.

    Args:
        plan: The station graph.
        search: The pair's chain search.
        chain: The chain's systems.
        banned: Systems taken out of the search.

    Returns:
        Every system of the chain and its alternatives, sorted.
    """
    batch = set(chain)
    avoid = set(banned)
    for _ in range(len(chain)):  # one alternative per system the chain rides
        avoid |= {k for k in batch if k not in plan.runs}
        alt = search.cheapest(banned=avoid)
        if alt is None:
            break
        batch |= set(alt.systems)
    return sorted(batch)


def _join(
    *, ctx: Ctx, plan: _Plan, pair: _Join, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], _Outcome]:
    """The cheapest chain of systems between two networks; none when the station graph holds none.

    A system whose run or line fails on its own leaves the search; one whose line conflicts with an earlier join's
    lift leaves this join's search; either way the next systems of its groups come into view. Two systems whose lines
    conflict with each other only exclude the chains that hold both. Each step bans or forbids part of the chain
    before it, so the search ends.

    Args:
        ctx: The extension context.
        plan: The station graph.
        pair: The networks to join.
        progress: The progress sink.

    Returns:
        The joining proposal or none, and the earlier joins' lifts that were in the way.

    Yields:
        The route batches.

    Raises:
        ContractError: The built chain does not join the networks.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    node_at, between = _ends(model=model, plan=plan, pair=pair)
    search = ChainSearch.of(edges=plan.edges, xy=plan.xy, z=plan.z, between=between)
    for f in pair.forbidden:
        search.forbid(systems=f)
    dead: set[int] = set()
    blocked: dict[int, frozenset[int]] = {}
    while True:
        banned = dead | set(blocked) | {k for k, r in plan.runs.items() if r is None}
        found = search.next(banned=banned)
        if found is None:
            return _Outcome(joined=None, placed=[], in_way=frozenset[int]().union(*blocked.values()))
        chain = found[0].systems
        plan.visible = found[0].visible
        if any(k not in plan.runs for k in chain):
            batch = _alternatives(plan=plan, search=search, chain=chain, banned=banned | found[1])
            yield from _verify(ctx=ctx, plan=plan, edges=batch, progress=progress)
            continue
        built = _build(ctx=ctx, plan=plan, chain=chain, node_at=node_at, earlier=pair.earlier)
        dead |= built.dead
        blocked.update(built.blocked)
        for f in built.pairs:
            search.forbid(systems=f)
        if built.dead or built.blocked or built.pairs:
            continue
        prop = _to_proposal(ctx=ctx, plan=plan, built=built)
        joined = working_model(base=ctx.model, proposals=[*ctx.proposals, prop])
        graph = build_graph(model=joined, window=ctx.window, rules=ctx.rules)
        if not _merged(graph=graph, a=pair.a, b=pair.b):
            msg = "a chain of systems with their own runs does not join the networks it links"
            raise ContractError(msg)
        return _Outcome(joined=prop, placed=built.placed, in_way=frozenset[int]().union(*blocked.values()))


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

    When the rest cannot be joined after a join and lifts of that join were in the way of chains the rest tried, the
    join is searched again for its cheapest chain that does not hold all of them; otherwise the next pair is joined
    first. Each repeat excludes the chain before it, so the search ends.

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
    comps = components(ctx=ctx, model=working_model(base=ctx.model, proposals=ctx.proposals))
    if len(comps) < MIN_NETWORKS:
        return None
    in_way: set[int] = set()
    for a, b in combinations(comps, 2):
        forbidden: list[frozenset[int]] = []
        while True:
            pair = _Join(a=a, b=b, forbidden=tuple(forbidden), earlier=earlier)
            out = yield from _join(ctx=ctx, plan=plan, pair=pair, progress=progress)
            in_way |= out.in_way
            if out.joined is None:
                break
            placed = [*earlier, *out.placed]
            below = yield from _then_rest(ctx=ctx, plan=plan, prop=out.joined, earlier=placed, progress=progress)
            if below is None:
                return None
            mine = below & {p.edge for p in out.placed}
            in_way |= below - mine
            if not mine:
                break
            forbidden.append(mine)
    return frozenset(in_way)


def connect_networks(*, ctx: Ctx, progress: Progress) -> Generator[RouteBatch, list[F64 | None], None]:
    """Join the networks in the lasso into one; when they cannot be, no join is admitted.

    Every joining lift counts toward the generated type mix.

    Args:
        ctx: The extension context.
        progress: The progress sink.

    Yields:
        The route batches.
    """
    model = working_model(base=ctx.model, proposals=ctx.proposals)
    plan = _plan(ctx=ctx, model=model, nets=components(ctx=ctx, model=model))
    yield from _join_rest(ctx=ctx, plan=plan, earlier=[], progress=progress)
    progress.advance(stage=Stage.CONNECT, done=1, total=1)
