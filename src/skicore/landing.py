# Copyright (c) 2026 Michael Medek
"""Where a point lands on the design: the terrain under it, and the node a slope line splits at beside it.

Drags, placed stations, sketch ends and imported ends land alike: within the merge distance of a slope's line on that
line, split there by a shared node.
"""

from dataclasses import dataclass, replace
from typing import assert_never

import numpy as np

from skicore.errors import ContractError
from skicore.geo import F64, frame_for, project_onto_segments
from skicore.junctions import crossings, runs_of, search_of
from skicore.model import Builder, Model, Slope
from skicore.polyline import cumulative_length, points_to_polyline
from skicore.terrain import DemWindow, elevation


@dataclass(frozen=True, eq=False)
class EditResult:
    """The edited model and the object or node the edit created or moved."""

    model: Model
    new_id: str  # the created or moved object or node
    detached: tuple[str, ...]  # slopes that could not follow a node move and kept their geometry


def points_z(*, window: DemWindow, lonlat: F64) -> F64 | None:
    """The elevations of user points, or None where the terrain has no value under any of them.

    Args:
        window: The loaded DEM window.
        lonlat: (n, 2) lon, lat.
    """
    z = elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1])
    known = bool(np.isfinite(z).all())
    if known:
        return z
    elif not known:
        return None
    else:
        assert_never(known)


def point_z(*, window: DemWindow, lonlat: F64) -> float | None:
    """The elevation of one user point, or None where the terrain has no value there (no-data or beyond coverage)."""
    z = points_z(window=window, lonlat=lonlat[None, :])
    if z is None:
        return None
    elif isinstance(z, np.ndarray):
        return z.item(0)
    else:
        assert_never(z)


def _landing(*, slope: Slope, at: F64) -> tuple[F64, float]:
    """The point of the slope's line a point beside it lands on, its projection onto the nearest segment, lon and lat.

    Returns:
        The landing point and its arc length along the line, m.
    """
    frame = frame_for(lonlat=slope.coords[:, :2])
    line = frame.xy_of(lonlat=slope.coords[:, :2])
    p = frame.xy_of(lonlat=at[None, :])
    _, s_proj = points_to_polyline(points_xy=p, line_xy=line)
    cum = cumulative_length(xy=line)
    foot = np.column_stack([np.interp(s_proj, cum, line[:, 0]), np.interp(s_proj, cum, line[:, 1])])
    return frame.lonlat_of(xy=foot)[0], float(s_proj[0])


def nearest_slope(*, model: Model, lonlat: F64, within: float, besides: frozenset[str]) -> str | None:
    """The slope whose line passes nearest a point within the distance, other than those through given nodes.

    The distance is to the nearest point of the line's segments, the point a node dropped there lands on, so a node
    that lands on the slope never moves farther than the distance from where it was dropped.

    Args:
        model: The design.
        lonlat: The point, lon and lat.
        within: The largest distance, m.
        besides: Nodes whose slopes are never returned (the one being moved runs along its own slopes).

    Returns:
        The slope, of equal distances the first by id; None when no other slope passes within the distance.
    """
    others = [s for _, s in sorted(model.slopes.items()) if not besides & set(s.nodes)]
    if not others:
        return None
    elif others:
        frame = frame_for(lonlat=lonlat[None, :])
        p = frame.xy_of(lonlat=lonlat[None, :])
        # Every line's segments in one projection, then each line's nearest: one pass however many slopes there are.
        xy = frame.xy_of(lonlat=np.vstack([s.coords[:, :2] for s in others]))
        segs = np.asarray([len(s.coords) - 1 for s in others], dtype=np.intp)
        inner = np.ones(len(xy) - 1, dtype=np.bool_)
        inner[np.cumsum(segs + 1)[:-1] - 1] = False  # no segment joins one line's last vertex to the next one's first
        d, _, _ = project_onto_segments(points_xy=p, a=xy[:-1][inner], b=xy[1:][inner])
        gaps = np.minimum.reduceat(d, np.cumsum(segs) - segs)
        k = int(np.argmin(gaps))
        near = gaps.item(k) <= within
        if near:
            return others[k].id
        elif not near:
            return None
        else:
            assert_never(near)
    else:
        msg = "unreachable: there are other slopes or none"
        raise ValueError(msg)


def insert_node(*, model: Model, slope_id: str, at: F64, merge_m: float, window: DemWindow) -> EditResult:
    """Project the point onto the slope's nearest segment and split there by a new node, or land on a chain node.

    A node closer than the merge distance to another is the same node, so a landing point within it along the line of
    a chain node is that node and the design stays as it is. Elsewhere the landing point becomes a vertex of the line,
    on the terrain, unless it is one already.

    Args:
        model: The design.
        slope_id: The slope to split.
        at: The clicked or dropped point, lon/lat.
        merge_m: The learned merge distance: a node closer to another is the same node.
        window: The loaded DEM window the new vertex stands on.
    """
    s = model.slopes[slope_id]
    cum = cumulative_length(xy=frame_for(lonlat=s.coords[:, :2]).xy_of(lonlat=s.coords[:, :2]))
    foot, s_at = _landing(slope=s, at=at)
    gaps = np.abs(cum[list(s.breaks)] - s_at)
    nearest = int(np.argmin(gaps))
    on_node = gaps.item(nearest) <= merge_m
    if on_node:
        return EditResult(model=model, new_id=s.nodes[nearest], detached=())
    elif not on_node:
        return _split_at(model=model, slope=_with_vertex(slope=s, foot=foot, s_at=s_at, cum=cum, window=window))
    else:
        assert_never(on_node)


def _with_vertex(*, slope: Slope, foot: F64, s_at: float, cum: F64, window: DemWindow) -> tuple[Slope, int]:
    """The slope with its landing point as a line vertex, and that vertex's index; a vertex already there is kept.

    Raises:
        ContractError: The terrain under the slope's own line is missing.
    """
    k = int(np.searchsorted(cum, s_at))
    at_vertex = bool(cum.item(k) == s_at)
    if at_vertex:
        return slope, k
    elif not at_vertex:
        z = point_z(window=window, lonlat=foot)
        if z is None:
            msg = f"slope {slope.id}: no terrain under its own line at {foot.tolist()}"
            raise ContractError(msg)
        elif isinstance(z, float):
            row = np.asarray([[foot.item(0), foot.item(1), z]], dtype=np.float64)
            coords = np.vstack([slope.coords[:k], row, slope.coords[k:]])
            breaks = tuple(b + int(b >= k) for b in slope.breaks)
            return replace(slope, coords=coords, breaks=breaks), k
        else:
            assert_never(z)
    else:
        assert_never(at_vertex)


def _split_at(*, model: Model, slope: tuple[Slope, int]) -> EditResult:
    """The slope split at its line vertex k by a new node there."""
    s, k = slope
    b = Builder.of(model=model)
    nid = b.new_node(lon=float(s.coords[k, 0]), lat=float(s.coords[k, 1]), z=float(s.coords[k, 2]))
    return _split_by(b=b, slope=slope, nid=nid)


def shared_crossings(*, model: Model, window: DemWindow, spacing: float) -> Model:
    """Every place where two slopes cross between their chain nodes made one node both slopes share.

    Owner rule: slopes that cross share a node there, as the resort graph joins them; lifts pass above and share none.

    Args:
        model: The design.
        window: The loaded DEM window the crossing nodes stand on.
        spacing: The sample spacing of the crossing search, the routing step, m.

    Returns:
        The design with a shared node at each crossing.
    """
    ids = sorted(model.nodes)
    runs = runs_of(model=model, index={n: k for k, n in enumerate(ids)})
    cross = crossings(search=search_of(runs=runs, nodes=model.lonlats(ids=ids)), spacing=spacing)
    out = model
    for k in range(cross.on_a.run.size):
        pair = (runs.ids[cross.on_a.run.item(k)], runs.ids[cross.on_b.run.item(k)])
        out = _crossed(model=out, slopes=pair, at=cross.on_a.lonlat[k, :], window=window)
    return out


def _crossed(*, model: Model, slopes: tuple[str, str], at: F64, window: DemWindow) -> Model:
    """Two slopes split at their crossing by one new node there."""
    a, b = (model.slopes[sid] for sid in slopes)
    first = _split_at(model=model, slope=_vertex_at(slope=a, at=at, window=window))
    node = first.model.nodes[first.new_id]
    line, k = _vertex_at(slope=b, at=node.lonlat, window=window)
    coords = line.coords.copy()
    coords[k, :] = (node.lon, node.lat, node.z)  # the vertex is the shared node itself, not its foot a hair off
    second = (replace(line, coords=coords), k)
    return _split_by(b=Builder.of(model=first.model), slope=second, nid=first.new_id).model


def _vertex_at(*, slope: Slope, at: F64, window: DemWindow) -> tuple[Slope, int]:
    """The slope with the foot of a point on its line as a vertex, and that vertex's index."""
    cum = cumulative_length(xy=frame_for(lonlat=slope.coords[:, :2]).xy_of(lonlat=slope.coords[:, :2]))
    foot, s_at = _landing(slope=slope, at=at)
    return _with_vertex(slope=slope, foot=foot, s_at=s_at, cum=cum, window=window)


def _split_by(*, b: Builder, slope: tuple[Slope, int], nid: str) -> EditResult:
    """The slope split at its line vertex k by a node of the builder."""
    s, k = slope
    j = int(np.searchsorted(np.asarray(s.breaks), k))
    b.slopes[s.id] = Slope(
        id=s.id,
        name=s.name,
        source=s.source,
        nodes=(*s.nodes[:j], nid, *s.nodes[j:]),
        breaks=tuple(sorted([*s.breaks, k])),
        coords=s.coords,
        sketch=s.sketch,
        difficulty=s.difficulty,  # a node on the line changes no geometry
    )
    return EditResult(model=b.done(), new_id=nid, detached=())
