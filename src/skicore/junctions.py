# Copyright (c) 2026 Michael Medek
"""Where the lines of the network meet, decided on the lines themselves, in three separate mechanisms.

A node beside a run's interior is its stop, runs crossing on the ground share a node, each node joins every run within
walking distance, and lifts meet nothing; local frames keep junctions fixed when terrain or resorts load elsewhere.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import assert_never
from weakref import WeakKeyDictionary

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from skicore.constants import COORD_STEP_M
from skicore.errors import ContractError
from skicore.geo import (
    F64,
    Arr,
    LocalFrame,
    ball_pairs,
    frame_for,
    line_shares,
    lon_scale,
    orient,
    pair_distance,
    project_onto_segments,
)
from skicore.model import Model, Slope
from skicore.polyline import cumulative_length
from skicore.terrain import DemWindow, elevation

Ints = NDArray[np.intp]


def starts(*, counts: Ints) -> Ints:
    """The offset of each group in a concatenation of groups of the given sizes.

    Args:
        counts: The group sizes.
    """
    return np.asarray(np.cumsum(counts) - counts, dtype=np.intp)


def ranks(*, counts: Ints) -> Ints:
    """The position of every element within its group, for groups of the given sizes laid one after the other.

    Args:
        counts: The group sizes.

    Returns:
        0, 1, ... within each group, groups one after the other.
    """
    total = int(np.sum(counts))
    return np.asarray(np.arange(total, dtype=np.intp) - np.repeat(starts(counts=counts), counts), dtype=np.intp)


# A slope is immutable and every graph build measures each slope again, so its arc lengths are computed once.
_ARCS: "WeakKeyDictionary[Slope, F64]" = WeakKeyDictionary()


def slope_arc(*, slope: Slope) -> F64:
    """The arc length at each vertex of a slope in its own frame: the measure of every place along it.

    Args:
        slope: The slope.

    Returns:
        The arc length per vertex, m, read-only.
    """
    known = slope in _ARCS
    if not known:
        ll = slope.coords[:, :2]
        arc = cumulative_length(xy=frame_for(lonlat=ll).xy_of(lonlat=ll))
        arc.flags.writeable = False
        _ARCS[slope] = arc
    elif known:
        pass  # measured once per slope
    else:
        assert_never(known)
    return _ARCS[slope]


@dataclass(frozen=True, eq=False)
class Runs:
    """Every slope's line, concatenated run after run, with its chain nodes; a place is a segment and a share of it."""

    ids: tuple[str, ...]
    lonlat: F64  # (V, 2)
    z: F64  # (V,) the run's own heights
    arc: F64  # (V,) arc length from the run's start in its own frame
    length: F64  # (R,)
    seg_run: Ints  # (S,) the run of each segment
    seg_v: Ints  # (S,) its start vertex
    brk_run: Ints  # (B,) the run of each chain node
    brk_vertex: Ints  # (B,) its vertex
    brk_node: Ints  # (B,) its graph node

    def along(self, *, values: F64, seg: Ints, t: F64) -> F64:
        """Per-vertex values (V, c) at a share t of each segment, linear along it.

        A place at a segment's end is exactly that vertex, so it is recognised as the vertex it is.

        Args:
            values: (V, c) values per vertex.
            seg: The segments.
            t: The shares along them.

        Returns:
            (n, c) values at the places.
        """
        lo, hi = values[self.seg_v[seg]], values[self.seg_v[seg] + 1]
        return np.asarray(np.where((t == 1)[:, None], hi, lo + t[:, None] * (hi - lo)))

    def key_span(self, *, within: float) -> float:
        """A length longer than any run plus twice the distance given: keys run * span + arc of two runs never meet.

        Args:
            within: The farthest a key is compared beyond its run, m.
        """
        return float(np.max(self.length, initial=0.0)) + 2.0 * within + 1.0

    def at_break(self, *, run: Ints, arc: F64) -> Arr:
        """Whether each place lies at a chain node of its run, within the coordinate step the data resolves.

        A shared node two crossing runs were split at is a meeting of both lines that rounding puts a hair off it.

        Args:
            run: The run of each place.
            arc: Its arc length.
        """
        span = self.key_span(within=COORD_STEP_M)
        keys = np.concatenate(([-np.inf], np.sort(self.brk_run * span + self.arc[self.brk_vertex]), [np.inf]))
        q = run * span + arc
        i = np.searchsorted(keys, q)
        return np.asarray(np.minimum(q - keys[i - 1], keys[i] - q) <= COORD_STEP_M)


def runs_of(*, model: Model, index: Mapping[str, int]) -> Runs:
    """The model's slopes as one concatenation.

    Args:
        model: The design model.
        index: The graph index of every model node.
    """
    slopes = list(model.slopes.values())
    n_vert = np.asarray([len(s.coords) for s in slopes], dtype=np.intp)
    first = starts(counts=n_vert)
    seg_run = np.repeat(np.arange(len(slopes), dtype=np.intp), n_vert - 1)
    seg_v = np.asarray(first[seg_run] + ranks(counts=n_vert - 1), dtype=np.intp)
    coords = np.concatenate([np.zeros((0, 3)), *(s.coords for s in slopes)])
    arc = np.concatenate([np.zeros(0), *(slope_arc(slope=s) for s in slopes)])
    n_brk = np.asarray([len(s.breaks) for s in slopes], dtype=np.intp)
    brk_run = np.repeat(np.arange(len(slopes), dtype=np.intp), n_brk)
    brk_local = np.asarray([b for s in slopes for b in s.breaks], dtype=np.intp)
    return Runs(
        ids=tuple(s.id for s in slopes),
        lonlat=coords[:, :2],
        z=coords[:, 2],
        arc=arc,
        length=arc[first + n_vert - 1],
        seg_run=seg_run,
        seg_v=seg_v,
        brk_run=brk_run,
        brk_vertex=np.asarray(first[brk_run] + brk_local, dtype=np.intp),
        brk_node=np.asarray([index[n] for s in slopes for n in s.nodes], dtype=np.intp),
    )


@dataclass(frozen=True, eq=False)
class Places:
    """Places on runs: the run, the segment, the share along it, and there the arc length, lon/lat and run height."""

    run: Ints
    seg: Ints
    t: F64
    arc: F64
    lonlat: F64
    z: F64

    def take(self, *, keep: Ints | Arr) -> "Places":
        """The places at the given indices or mask.

        Args:
            keep: Indices or a mask.
        """
        return Places(
            run=self.run[keep],
            seg=self.seg[keep],
            t=self.t[keep],
            arc=self.arc[keep],
            lonlat=self.lonlat[keep],
            z=self.z[keep],
        )


def _places(*, runs: Runs, seg: Ints, t: F64) -> Places:
    at = runs.along(values=np.column_stack((runs.arc, runs.lonlat, runs.z)), seg=seg, t=t)
    return Places(run=runs.seg_run[seg], seg=seg, t=t, arc=at[:, 0], lonlat=at[:, 1:3], z=at[:, 3])


def frame_pad(*, frame: LocalFrame, lonlat: F64) -> float:
    """How much longer a distance can be in the frame than at the latitude of its points: a search-radius factor.

    Args:
        frame: The search frame.
        lonlat: Every point searched, (n, 2).

    Returns:
        The factor, at least 1.
    """
    poleward = np.asarray([np.amax(np.abs(lonlat[:, 1]), initial=0.0)])
    return max(1.0, frame.kx / lon_scale(lat=poleward).item(0))


@dataclass(frozen=True, eq=False)
class Search:
    """The runs searched, in one frame around them and the nodes, with the frame's search-radius factor."""

    runs: Runs
    frame: LocalFrame
    pad: float
    nodes: F64  # (n, 2) the nodes' lon/lat


def search_of(*, runs: Runs, nodes: F64) -> Search:
    """The search over the runs and the nodes, in the frame of their bounding box.

    Args:
        runs: The runs.
        nodes: (n, 2) lon/lat of the nodes.

    Returns:
        The search; an empty design measures nothing, so any frame serves it.
    """
    every = np.vstack((nodes, runs.lonlat))
    if every.shape[0] > 0:
        frame = frame_for(lonlat=every)
    elif every.shape[0] == 0:
        frame = LocalFrame(lon0=0.0, lat0=0.0)
    else:
        msg = "unreachable: a point count is never negative"
        raise ValueError(msg)
    return Search(runs=runs, frame=frame, pad=frame_pad(frame=frame, lonlat=every), nodes=nodes)


def _segment_samples(*, search: Search, spacing: float) -> tuple[F64, Ints]:
    """The centres of the equal pieces, at most `spacing` long, of every segment in the frame, with their segment.

    Every place on a segment lies within half a spacing of a sample; a segment shorter than the spacing is one sample,
    so neighbouring segments share no sample and a search finds each segment near a point about once.

    Args:
        search: The runs and their frame.
        spacing: The longest piece, m.
    """
    runs, frame = search.runs, search.frame
    a = frame.xy_of(lonlat=runs.lonlat[runs.seg_v])
    b = frame.xy_of(lonlat=runs.lonlat[runs.seg_v + 1])
    n = np.maximum(np.asarray(np.ceil(np.hypot(*(b - a).T) / spacing), dtype=np.intp), 1)
    seg = np.repeat(np.arange(n.size, dtype=np.intp), n)
    share = (ranks(counts=n) + 0.5) / n[seg]
    return a[seg] + share[:, None] * (b - a)[seg], seg


def _distinct_pairs(*, point: Ints, seg: Ints, n_seg: int) -> tuple[Ints, Ints]:
    """The distinct (point, segment) pairs, point-major and then by segment.

    One integer key per pair keeps the row order of a row-wise unique, at the cost of a plain sort instead of a
    structured one.

    Args:
        point: The point of each pair.
        seg: The segment of each pair.
        n_seg: The number of segments.
    """
    key = np.unique(point.astype(np.int64) * n_seg + seg.astype(np.int64))
    return (key // n_seg).astype(np.intp), (key % n_seg).astype(np.intp)


@dataclass(frozen=True, eq=False)
class Near:
    """(point, segment) pairs, point-major and then by segment: the distance and the share of the nearest place."""

    p: Ints
    g: Ints
    d: F64
    t: F64


def near_segments(*, search: Search, points: F64, radius: float) -> Near:
    """Every (point, segment) pair at most `radius` apart, measured at the point's latitude.

    Args:
        search: The runs, their frame and its search-radius factor.
        points: (n, 2) lon/lat.
        radius: The distance, m.
    """
    runs, frame = search.runs, search.frame
    spacing = radius
    xy, sample_seg = _segment_samples(search=search, spacing=spacing)
    # Every place on a segment lies within half a spacing of a sample, so by the triangle inequality a point within the
    # radius of a segment lies within radius + spacing / 2 of one of its samples (ENG derived, exact).
    reach = radius + 0.5 * spacing
    near = cKDTree(frame.xy_of(lonlat=points)).sparse_distance_matrix(
        cKDTree(xy), max_distance=reach * search.pad, output_type="ndarray"
    )
    p, g = _distinct_pairs(point=near["i"], seg=sample_seg[near["j"]], n_seg=runs.seg_v.size)
    # Measured in the frame at the point's own latitude: x shrinks by the cosine ratio.
    stretch = np.column_stack((lon_scale(lat=points[p, 1]) / frame.kx, np.ones(p.size)))
    d, t, _ = project_onto_segments(
        points_xy=frame.xy_of(lonlat=points[p]) * stretch,
        a=frame.xy_of(lonlat=runs.lonlat[runs.seg_v[g]]) * stretch,
        b=frame.xy_of(lonlat=runs.lonlat[runs.seg_v[g] + 1]) * stretch,
    )
    ok = d <= radius
    return Near(p=p[ok], g=g[ok], d=d[ok], t=t[ok])


def nearest_places(*, search: Search, near: Near, stops: NDArray[np.int64]) -> tuple[Ints, Places, F64]:
    """Each point's nearest place on every run near it that it is no stop of, strictly between chain nodes.

    A place at one of the run's chain nodes, its two ends among them, is that node itself, so it does not count.

    Args:
        search: The runs, their frame and its search-radius factor.
        near: The point and segment pairs within the radius.
        stops: The keys point * number of runs + run of the runs each point already is a stop of.

    Returns:
        Per (point, run) pair, point-major: the point, the place and its distance.
    """
    runs = search.runs
    p, g, d, t = near.p, near.g, near.d, near.t
    key = p.astype(np.int64) * len(runs.ids) + runs.seg_run[g]
    free = ~np.isin(key, stops)
    p, g, d, t, key = p[free], g[free], d[free], t[free], key[free]
    order = np.lexsort((g, d, key))  # per pair the nearest, the first segment on a tie
    best = order[np.unique(key[order], return_index=True)[1]]
    on = _places(runs=runs, seg=g[best], t=t[best])
    inner = ~runs.at_break(run=on.run, arc=on.arc)
    return p[best][inner], on.take(keep=inner), d[best][inner]


@dataclass(frozen=True, eq=False)
class NodeStops:
    """Every node beside a run's interior as a stop of it: the node and its nearest place on the run."""

    node: Ints
    on: Places


def node_stops(*, search: Search, merge_m: float) -> NodeStops:
    """Every node's stop on each run within the merge distance that it is no chain node of, at its nearest place.

    Owner rule: runs that meet join only by a shared node; a node within the merge distance of a run is a stop of it.

    Args:
        search: The runs, the nodes and their frame.
        merge_m: The learned merge distance, m.
    """
    runs = search.runs
    chain = runs.brk_node.astype(np.int64) * len(runs.ids) + runs.brk_run
    near = near_segments(search=search, points=search.nodes, radius=merge_m)
    node, on, _ = nearest_places(search=search, near=near, stops=chain)
    return NodeStops(node=node, on=on)


@dataclass(frozen=True, eq=False)
class Crossings:
    """Where two runs cross on the ground between their chain nodes: the place on each run."""

    on_a: Places
    on_b: Places


def _segment_pairs(*, search: Search, spacing: float) -> tuple[Ints, Ints]:
    """Every pair of segments of two different runs that may meet, the first on the earlier run.

    Two segments that meet share a point within half a spacing of a sample on each, so their samples lie within one
    spacing of each other.
    """
    runs = search.runs
    xy, seg = _segment_samples(search=search, spacing=spacing)
    near = cKDTree(xy).query_pairs(r=spacing, output_type="ndarray")
    g, h = seg[near[:, 0]], seg[near[:, 1]]
    other = runs.seg_run[g] != runs.seg_run[h]
    g, h = g[other], h[other]
    swap = runs.seg_run[g] > runs.seg_run[h]
    pair = np.unique(np.column_stack((np.where(swap, h, g), np.where(swap, g, h))).astype(np.int64), axis=0)
    pair = pair.reshape(-1, 2)
    return pair[:, 0].astype(np.intp), pair[:, 1].astype(np.intp)


def _meetings(*, search: Search, g: Ints, h: Ints) -> tuple[Ints, Ints, F64, F64]:
    """The segment pairs that cross or touch, with the share along each where they meet.

    A collinear overlap has no single meeting point and is left to the touches at its ends; where an end of one segment
    lies on the other, its share is exact. The orientation test is affine invariant, so the frame decides nothing.
    """
    xy = search.frame.xy_of(lonlat=search.runs.lonlat)
    a0, a1 = xy[search.runs.seg_v[g]], xy[search.runs.seg_v[g] + 1]
    b0, b1 = xy[search.runs.seg_v[h]], xy[search.runs.seg_v[h] + 1]
    d1, d2 = orient(p=b0, q=b1, r=a0), orient(p=b0, q=b1, r=a1)
    d3, d4 = orient(p=a0, q=a1, r=b0), orient(p=a0, q=a1, r=b1)
    meet = (d1 * d2 <= 0) & (d3 * d4 <= 0) & ~((d1 == 0) & (d2 == 0))
    t, u = line_shares(p=a0, r=a1 - a0, q=b0, w=b1 - b0)
    t = np.where(d1 == 0, 0.0, np.where(d2 == 0, 1.0, t))
    u = np.where(d3 == 0, 0.0, np.where(d4 == 0, 1.0, u))
    return g[meet], h[meet], np.clip(t[meet], 0.0, 1.0), np.clip(u[meet], 0.0, 1.0)


def _collinear_cover(*, a: tuple[F64, F64], b: tuple[F64, F64]) -> tuple[Arr, F64, F64]:
    """Per segment pair whether both lie on one line, and the shares of the first that the second covers there.

    The same exact zero orientation that leaves a collinear overlap out of the meetings finds it, so two lines carried
    or led along the same vertices coincide exactly there.

    Args:
        a: The first segments' start and end points, (n, 2) each.
        b: The second segments' start and end points.
    """
    (a0, a1), (b0, b1) = a, b
    r = a1 - a0
    rr = np.einsum("ij,ij->i", r, r)
    line = (orient(p=b0, q=b1, r=a0) == 0) & (orient(p=b0, q=b1, r=a1) == 0) & (rr > 0)
    s0, s1 = (np.einsum("ij,ij->i", p - a0, r) / np.where(line, rr, 1.0) for p in (b0, b1))
    return line, np.clip(np.minimum(s0, s1), 0.0, 1.0), np.clip(np.maximum(s0, s1), 0.0, 1.0)


def _overlaps(*, search: Search, g: Ints, h: Ints) -> tuple[Ints, F64, F64]:
    """Where a segment pair lies on one line and overlaps: its run pair and the overlap's arc span on the first run.

    Returns:
        The pair key (first run * number of runs + second run), and the overlap's lowest and highest arc length.
    """
    runs = search.runs
    xy = search.frame.xy_of(lonlat=runs.lonlat)
    line, lo, hi = _collinear_cover(
        a=(xy[runs.seg_v[g]], xy[runs.seg_v[g] + 1]), b=(xy[runs.seg_v[h]], xy[runs.seg_v[h] + 1])
    )
    keep = line & (hi > lo)
    g, h = g[keep], h[keep]
    arc = runs.arc[:, None]
    return (
        np.asarray(runs.seg_run[g] * len(runs.ids) + runs.seg_run[h], dtype=np.intp),
        runs.along(values=arc, seg=g, t=lo[keep])[:, 0],
        runs.along(values=arc, seg=g, t=hi[keep])[:, 0],
    )


def _continued(*, runs: Runs, together: tuple[Ints, F64, F64], on_a: Places, on_b: Places) -> Arr:
    """Per meeting whether its two runs coincide right above it along the first: it continues a meeting above.

    Args:
        runs: The runs.
        together: Every overlap's pair key and arc span on the first run.
        on_a: Each meeting's place on the first run.
        on_b: Its place on the second run.
    """
    pair, lo, hi = together
    span = runs.key_span(within=COORD_STEP_M)
    start = pair * span + lo
    order = np.argsort(start, kind="stable")
    # The farthest an overlap of the pair reaches among those starting above the meeting: one pair's keys stay apart.
    keys = np.concatenate(([-np.inf], start[order]))
    reach = np.concatenate(([-np.inf], np.maximum.accumulate((pair * span + hi)[order])))
    q = (on_a.run * len(runs.ids) + on_b.run) * span + on_a.arc
    i = np.searchsorted(keys, q - COORD_STEP_M) - 1
    return np.asarray(q <= reach[i] + COORD_STEP_M)


def crossings(*, search: Search, spacing: float, stops: NodeStops, merge_m: float) -> Crossings:
    """Every place where two runs meet between their chain nodes and beside no node joining both, once per place.

    A meeting at a chain node of either run is that node, and so is one within the merge distance of a node that is a
    chain node or a stop of each run but not a node both hold, as a node closer than it is the same node: no second node
    arises beside it, so no later landing moves a station or an end onto one. A stretch where two lines coincide is one
    place where they meet, at its upper end along the first run: the touches along it and at its lower end continue
    that meeting, so no node splits the piste the two share.

    Args:
        search: The runs, the nodes and their frame.
        spacing: The sample spacing of the segment search, m.
        stops: The nodes beside the runs' interiors.
        merge_m: The learned merge distance, m.

    Returns:
        The crossings, ordered by run pair and place.
    """
    runs = search.runs
    g, h = _segment_pairs(search=search, spacing=spacing)
    together = _overlaps(search=search, g=g, h=h)
    g, h, t, u = _meetings(search=search, g=g, h=h)
    on_a, on_b = _places(runs=runs, seg=g, t=t), _places(runs=runs, seg=h, t=u)
    inner = ~runs.at_break(run=on_a.run, arc=on_a.arc) & ~runs.at_break(run=on_b.run, arc=on_b.arc)
    inner &= ~_beside_node(search=search, places=(on_a, on_b), stops=stops, merge_m=merge_m)
    inner &= ~_continued(runs=runs, together=together, on_a=on_a, on_b=on_b)
    order = np.flatnonzero(inner)[np.lexsort((on_b.arc[inner], on_a.arc[inner], on_b.run[inner], on_a.run[inner]))]
    on_a, on_b = on_a.take(keep=order), on_b.take(keep=order)
    # One place shows once: a meeting at a vertex appears in both segments beside it, and the coordinates resolve no
    # finer than one coordinate step.
    same = np.zeros(on_a.run.size, dtype=np.bool_)
    same[1:] = (
        (on_a.run[1:] == on_a.run[:-1])
        & (on_b.run[1:] == on_b.run[:-1])
        & (np.diff(on_a.arc) <= COORD_STEP_M)
        & (np.abs(np.diff(on_b.arc)) <= COORD_STEP_M)
    )
    return Crossings(on_a=on_a.take(keep=~same), on_b=on_b.take(keep=~same))


def _beside_node(*, search: Search, places: tuple[Places, Places], stops: NodeStops, merge_m: float) -> Arr:
    """Per meeting whether a node within the merge distance of it, measured at their latitude, joins both runs there.

    A node lies on a run as one of its chain nodes or as a stop beside its interior; one both runs hold as a chain node
    joins them already, and no landing moves it along either, so a meeting beside it is a meeting of its own.
    """
    on_a, on_b = places
    runs, frame = search.runs, search.frame
    n_runs = len(runs.ids)
    chain = runs.brk_node.astype(np.int64) * n_runs + runs.brk_run
    joined = np.concatenate((chain, stops.node.astype(np.int64) * n_runs + stops.on.run))
    rows, cols = ball_pairs(
        tree=cKDTree(frame.xy_of(lonlat=search.nodes)), points=frame.xy_of(lonlat=on_a.lonlat), r=merge_m * search.pad
    )
    near = pair_distance(a=on_a.lonlat[rows], b=search.nodes[cols]) <= merge_m
    rows, cols = rows[near], cols[near].astype(np.int64)
    key_a, key_b = cols * n_runs + on_a.run[rows], cols * n_runs + on_b.run[rows]
    shared = np.isin(key_a, chain) & np.isin(key_b, chain)
    both = np.isin(key_a, joined) & np.isin(key_b, joined) & ~shared
    out = np.zeros(on_a.run.size, dtype=np.bool_)
    out[rows[both]] = True
    return out


def terrain_height(*, window: DemWindow, lonlat: F64, what: str) -> F64:
    """The terrain height of places where the terrain must exist.

    Args:
        window: The loaded DEM window.
        lonlat: (n, 2) places.
        what: The object the places belong to, for the crash message.

    Raises:
        ContractError: The terrain is unknown at a place.
    """
    z = elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1])
    known = bool(np.all(np.isfinite(z)))
    if not known:
        msg = f"terrain is missing under {what}"
        raise ContractError(msg)
    elif known:
        return z
    else:
        assert_never(known)
