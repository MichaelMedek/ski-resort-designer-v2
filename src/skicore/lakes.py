# Copyright (c) 2026 Michael Medek
"""Lakes: every mapped lake on the loaded terrain as one flat sheet of water at the lowest point of its shore there.

A lake is a 4-connected set of the water mask's pixels, of which only those whose centre the loaded terrain holds count.
Its shore runs at the half level between a marked and an unmarked pixel centre, through the midpoints of the pixel edges
between them, rounded by the Catmull-Rom spline through those midpoints, each span inside its square of four pixel
centres; where the loaded terrain ends inside the lake its water ends too, with no shore there. Its level is the lowest
natural terrain on its shore on the loaded terrain; a lake with no shore there has none. Its water is that region less
every slope's belt and every station's platform, which override it.
"""

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import cKDTree

from skicore.constants import LAKE_RUN_SQUARES, ROPE_LONLAT_DECIMALS, ROPE_Z_DECIMALS, SHORE_SPAN_POINTS
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.jsonvalue import Json, json_keys, json_str
from skicore.junctions import ranks
from skicore.landscape import MASK_SIDE, ROW_KEYS, Cell, MaskLayer, need, parse_cell_key, validate_cell
from skicore.terrain import ARCSEC_PER_DEG, DemWindow, elevation

# The corners of a square of four pixel centres anticlockwise from its south-west one, as column and row steps, and the
# midpoint of the edge from each corner to the next in doubled steps.
_CORNERS: Final = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.intp)
_MIDPOINTS: Final = np.array([[1, 0], [2, 1], [1, 2], [0, 1]], dtype=np.intp)
_SIDES: Final = 4
_INTERIOR: Final = 2**_SIDES - 1  # all four corners marked
_TRIANGLE: Final = 3
# The kinds of earthwork piece whose belt the water gives way to: a surface lift's track, a slope's belt and a
# tunnel portal's or a station's platform, never a notch.
_BELT_KINDS: Final = frozenset({"track", "slope", "portal_platform", "bottom_platform", "top_platform"})


@dataclass(frozen=True)
class _Run:
    """The marked corners of a square that one piece of water joins, anticlockwise, and the edges its shore crosses.

    The shore leaves the square's boundary on the edge after the last corner and comes back on the edge before the
    first, with the water on its left; a square whose marked corners meet only diagonally holds two pieces.
    """

    corners: tuple[int, ...]
    leave: int
    enter: int


def _run(*, wet: Sequence[bool], start: int) -> _Run:
    """The run of marked corners anticlockwise from a marked corner whose predecessor is unmarked."""
    size = next(n for n in range(1, _SIDES) if not wet[(start + n) % _SIDES])
    return _Run(
        corners=tuple((start + n) % _SIDES for n in range(size)),
        leave=(start + size - 1) % _SIDES,
        enter=(start - 1) % _SIDES,
    )


def _runs(*, case: int) -> tuple[_Run, ...]:
    """Every run of a square whose marked corners are the case's bits, a corner per bit anticlockwise."""
    wet = [bool(case >> k & 1) for k in range(_SIDES)]
    return tuple(_run(wet=wet, start=k) for k in range(_SIDES) if wet[k] and not wet[k - 1])


# Each case of a square on the shore, some but not all of its corners marked, and its runs.
_CASES: Final[Mapping[int, tuple[_Run, ...]]] = {case: _runs(case=case) for case in range(1, _INTERIOR)}
assert all(sum(len(r.corners) for r in runs) == case.bit_count() for case, runs in _CASES.items())


@dataclass(frozen=True)
class Lakes:
    """The lakes on the loaded terrain, in lon and lat.

    Attributes:
        level: Per lake its level, the lowest natural terrain on its shore on the loaded terrain, m; inf where it has
            no shore there.
        spans: Per span of the shore of every lake with a level its points, (spans, SHORE_SPAN_POINTS, 2), from one
            pixel edge to the next; none where the loaded terrain ends inside the lake.
        span_lake: The lake of each span.
        pieces: The held water's pieces, each a fan of triangles from its first point, grouped by their number of
            points: the lake of each piece and its points, (pieces, points, 2).
    """

    level: F64
    spans: F64
    span_lake: NDArray[np.intp]
    pieces: tuple[tuple[NDArray[np.intp], F64], ...]


def water_masks(*, docs: Sequence[Json]) -> list[tuple[Cell, NDArray[np.bool_]]]:
    """The water mask of every landscape cell under the loaded terrain, each checked whole as the contract defines it.

    Args:
        docs: Per cell its name, its box and its water mask exactly as the cell file holds them.

    Returns:
        Each cell and its mask, rows north to south.
    """
    cells: list[Cell] = []
    masks = []
    for k, doc in enumerate(docs):
        named = json_keys(value=doc, keys=ROW_KEYS | {MaskLayer.WATER.value}, where=f"water[{k}]")
        cell = parse_cell_key(key=json_str(value=named["cell"], where=f"water[{k}] cell"))
        need(ok=cell not in cells, where=f"water[{k}]", rule="each cell once")
        cells.append(cell)
        masks.append((cell, validate_cell(doc=doc, cell=cell, layers=(MaskLayer.WATER,))[MaskLayer.WATER]))
    return masks


def _grid(*, masks: Sequence[tuple[Cell, NDArray[np.bool_]]]) -> tuple[NDArray[np.bool_], NDArray[np.intp]]:
    """Every mask in one grid of pixel centres, rows south to north, with an unmarked pixel round it; none for no cell.

    Returns:
        The grid and the global pixel column and row of its first pixel, counted in arc seconds east and north.
    """
    if len(masks) == 0:
        return np.zeros((2, 2), dtype=np.bool_), np.zeros(2, dtype=np.intp)
    elif len(masks) > 0:
        columns = [c for (c, _), _ in masks]
        rows = [r for (_, r), _ in masks]
        c0, r0 = min(columns), min(rows)
        grid = np.zeros(((max(rows) - r0 + 1) * MASK_SIDE + 2, (max(columns) - c0 + 1) * MASK_SIDE + 2), dtype=np.bool_)
        for (c, r), mask in masks:
            j, i = 1 + (r - r0) * MASK_SIDE, 1 + (c - c0) * MASK_SIDE
            grid[j : j + MASK_SIDE, i : i + MASK_SIDE] = mask[::-1]
        return grid, np.array([c0 * MASK_SIDE - 1, r0 * MASK_SIDE - 1], dtype=np.intp)
    else:
        msg = "unreachable: some cell lies under the terrain or none does"
        raise ValueError(msg)


@dataclass(frozen=True)
class _Squares:
    """The squares of four pixel centres on a shore of one case and run: each one's corner and the keys of its span.

    A key names the midpoint of a pixel edge: its doubled row times the grid's stride plus its doubled column.
    """

    run: _Run
    at: NDArray[np.intp]  # (n, 2) the column and row of each square's south-west corner in the grid
    leave: NDArray[np.int64]  # (n,) the midpoint its shore leaves the square's boundary at
    enter: NDArray[np.int64]  # (n,) the midpoint it comes back at
    cut: NDArray[np.bool_]  # (n,) whether a corner of the square is water off the loaded terrain, so no shore


def _key(*, at: NDArray[np.intp], edge: int, stride: int) -> NDArray[np.int64]:
    """The key of each square's midpoint of an edge."""
    doubled = (2 * at + _MIDPOINTS[edge]).astype(np.int64)
    return np.asarray(doubled[:, 1] * stride + doubled[:, 0], dtype=np.int64)


def _squares(
    *, grid: NDArray[np.bool_], lost: NDArray[np.bool_], stride: int
) -> tuple[list[_Squares], NDArray[np.bool_]]:
    """Every square of four pixel centres on a shore, by case and run, and which squares lie inside a lake.

    Args:
        grid: The water on the loaded terrain, rows south to north.
        lost: The water off it.
        stride: The keys' row stride.
    """
    code = (
        grid[:-1, :-1].astype(np.uint8)
        | grid[:-1, 1:].astype(np.uint8) << 1
        | grid[1:, 1:].astype(np.uint8) << 2
        | grid[1:, :-1].astype(np.uint8) << 3
    )
    cut = lost[:-1, :-1] | lost[:-1, 1:] | lost[1:, 1:] | lost[1:, :-1]
    rows, columns = np.nonzero(code)
    cases = code[rows, columns]
    at = np.column_stack((columns, rows))
    groups = [
        _Squares(
            run=run,
            at=at[cases == case],
            leave=_key(at=at[cases == case], edge=run.leave, stride=stride),
            enter=_key(at=at[cases == case], edge=run.enter, stride=stride),
            cut=cut[rows[cases == case], columns[cases == case]],
        )
        for case, runs in _CASES.items()
        for run in runs
    ]
    return groups, code == _INTERIOR


def _interior(*, inside: NDArray[np.bool_]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """The squares inside a lake joined west to east along each row into runs of at most LAKE_RUN_SQUARES squares.

    One rectangle per run instead of a quadrilateral per square keeps a large lake's water small for the protocol.

    Returns:
        Each run's first square's south-west corner as column and row in the grid, (runs, 2), and its squares.
    """
    rows, columns = np.nonzero(inside)  # row by row, west to east
    k = np.arange(rows.size)
    joined = np.zeros(rows.size, dtype=np.bool_)
    joined[1:] = (rows[1:] == rows[:-1]) & (columns[1:] == columns[:-1] + 1)
    first = np.maximum.accumulate(np.where(joined, 0, k))  # the first square of each square's unbroken stretch
    starts = np.flatnonzero((k - first) % LAKE_RUN_SQUARES == 0)
    return np.column_stack((columns[starts], rows[starts])), np.diff(np.append(starts, rows.size))


def _spline(*, p0: F64, p1: F64, p2: F64, p3: F64) -> F64:
    """The Catmull-Rom spline from p1 to p2 between their neighbours, at SHORE_SPAN_POINTS points with both ends."""
    t = np.linspace(0.0, 1.0, SHORE_SPAN_POINTS)[None, :, None]
    a, b, c, d = (p[:, None, :] for p in (p0, p1, p2, p3))
    return np.asarray(
        0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t**2 + (3.0 * (b - c) + d - a) * t**3)
    )


def _shore(*, groups: Sequence[_Squares], stride: int, origin: NDArray[np.intp]) -> list[F64]:
    """Every square's shore span, in arc seconds east and north, per group.

    Each midpoint is left by one span and entered by one, so its neighbours along the shore are known without tracing.
    """
    leave = np.concatenate([g.leave for g in groups])
    enter = np.concatenate([g.enter for g in groups])
    keys, ends = np.unique(np.concatenate((leave, enter)), return_inverse=True)
    u, v = ends[: leave.size], ends[leave.size :]
    once = bool(np.all(np.bincount(u, minlength=keys.size) == 1) and np.all(np.bincount(v, minlength=keys.size) == 1))
    if not once:
        msg = "a shore midpoint is not left and entered exactly once"
        raise ContractError(msg)
    elif once:
        after = np.empty(keys.size, dtype=np.intp)
        after[u] = v
        before = np.empty(keys.size, dtype=np.intp)
        before[v] = u
        xy = np.column_stack((keys % stride, keys // stride)) / 2.0 + origin + 0.5
        spans = _spline(p0=xy[before[u]], p1=xy[u], p2=xy[v], p3=xy[after[v]])
        bounds = np.cumsum([0, *(g.leave.size for g in groups)])
        return [spans[bounds[k] : bounds[k + 1]] for k in range(len(groups))]
    else:
        assert_never(once)


def _pieces(
    *, groups: Sequence[_Squares], spans: Sequence[F64], labels: NDArray[np.intp], origin: NDArray[np.intp]
) -> list[tuple[NDArray[np.intp], F64]]:
    """The water each square on a shore holds of each run, as a fan from its middle corner, and each lake's index.

    A run's piece runs in from the shore, along its corners, out to the shore and back along its span.
    """
    centre = origin + 0.5
    pieces = []
    for g, span in zip(groups, spans, strict=True):
        corner = g.at[:, None, :] + _CORNERS[list(g.run.corners)]
        ring = np.concatenate((span[:, -1:], corner + centre, span[:, :-1]), axis=1)
        pieces.append(
            (labels[corner[:, 0, 1], corner[:, 0, 0]] - 1, np.roll(ring, -1 - len(g.run.corners) // 2, axis=1))
        )
    return pieces


def _on_terrain(*, grid: NDArray[np.bool_], origin: NDArray[np.intp], window: DemWindow) -> NDArray[np.bool_]:
    """The water whose pixel centre the loaded terrain holds."""
    rows, columns = np.nonzero(grid)
    held = np.zeros_like(grid)
    z = elevation(
        window=window, lon=(columns + origin[0] + 0.5) / ARCSEC_PER_DEG, lat=(rows + origin[1] + 0.5) / ARCSEC_PER_DEG
    )
    held[rows, columns] = np.isfinite(z)
    return held


def _interior_piece(
    *, inside: NDArray[np.bool_], labels: NDArray[np.intp], origin: NDArray[np.intp]
) -> tuple[NDArray[np.intp], F64]:
    """The lake of each interior square and its four corners, in arc seconds east and north.

    Args:
        inside: The squares whose four corners are all marked.
        labels: The lake label of every pixel, 0 off every lake.
        origin: The global pixel column and row of the grid's first pixel.
    """
    at, size = _interior(inside=inside)
    corners = at[:, None, :] + _CORNERS * np.column_stack((size, np.ones_like(size)))[:, None, :]
    return labels[at[:, 1], at[:, 0]] - 1, np.asarray(corners + origin + 0.5, dtype=np.float64)


def _real_spans(
    *, groups: Sequence[_Squares], spans: Sequence[F64], pieces: Sequence[tuple[NDArray[np.intp], F64]]
) -> tuple[F64, NDArray[np.intp]]:
    """The shore spans that are real shore, none cut where the water leaves the loaded terrain, and their lakes.

    Args:
        groups: The shore squares of each run.
        spans: Each run's shore spans in arc seconds.
        pieces: The water pieces, the shore runs' first and in their order.
    """
    real = np.concatenate([~g.cut for g in groups])
    shore = np.concatenate(spans)[real] / ARCSEC_PER_DEG
    return shore, np.concatenate([lake for lake, _ in pieces[: len(groups)]])[real]


def _levels(*, count: int, lakes: NDArray[np.intp], shore: F64, window: DemWindow) -> F64:
    """Each lake's level, the lowest of its shore's points on the loaded terrain; infinite where none lies on it.

    Args:
        count: The number of lakes.
        lakes: The lake of each shore span.
        shore: The shore spans' points in lon and lat.
        window: The loaded terrain.
    """
    level = np.full(count, np.inf)
    # The shore's points off the loaded terrain hold no height, so the lowest of the rest is its level.
    np.fmin.at(level, lakes, np.fmin.reduce(elevation(window=window, lon=shore[..., 0], lat=shore[..., 1]), axis=1))
    return level


def trace(*, masks: Sequence[tuple[Cell, NDArray[np.bool_]]], window: DemWindow) -> Lakes:
    """The lakes of the water masks on the loaded terrain, at their levels, their water ending where the terrain does.

    A lake is labelled over its whole mask, so its parts on the loaded terrain share one level.

    Args:
        masks: Each landscape cell under the loaded terrain and its water mask, rows north to south.
        window: The loaded terrain.
    """
    wet, origin = _grid(masks=masks)
    marked, count = ndimage.label(wet)
    labels = np.asarray(marked, dtype=np.intp)
    grid = _on_terrain(grid=wet, origin=origin, window=window)
    stride = 2 * grid.shape[1] + 1
    groups, inside = _squares(grid=grid, lost=wet & ~grid, stride=stride)
    spans = _shore(groups=groups, stride=stride, origin=origin)
    pieces = _pieces(groups=groups, spans=spans, labels=labels, origin=origin)
    pieces.append(_interior_piece(inside=inside, labels=labels, origin=origin))
    shore, lakes = _real_spans(groups=groups, spans=spans, pieces=pieces)
    level = _levels(count=count, lakes=lakes, shore=shore, window=window)
    held = np.isfinite(level)
    return Lakes(
        level=level,
        spans=shore[held[lakes]],
        span_lake=lakes[held[lakes]],
        pieces=tuple((lake[held[lake]], points[held[lake]] / ARCSEC_PER_DEG) for lake, points in pieces),
    )


# --- the water less the belts ----------------------------------------------------------------------------------------


def belts_of(*, earthwork: Sequence[Mapping[str, object]]) -> F64:
    """Every slope's belt and every station's platform as anticlockwise triangles in lon and lat, (n, 3, 2).

    A piece's belt lies between two of its vertex rows from its one belt edge to the other; its end banks hold none.

    Args:
        earthwork: The graded pieces as the protocol sends them: each one's kind and rows of four points.
    """
    rows = [np.asarray(p["rows"], dtype=np.float64)[..., :2] for p in earthwork if p["kind"] in _BELT_KINDS]
    quads = np.concatenate(
        [np.zeros((0, _SIDES, 2)), *(np.stack((r[1:-2, 1], r[1:-2, 2], r[2:-1, 2], r[2:-1, 1]), axis=1) for r in rows)]
    )
    triangles = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    e1, e2 = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    clockwise = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] < 0.0
    triangles[clockwise] = triangles[clockwise][:, ::-1]
    return triangles


def _edges(*, triangles: F64) -> F64:
    """Each corner's edge to the next corner of its triangle, along the second last axis."""
    return np.concatenate((triangles[..., 1:, :], triangles[..., :1, :]), axis=-2) - triangles


def _left(*, points: F64, triangle: F64) -> F64:
    """Per point and per edge of an anticlockwise triangle how far it lies left of the edge, (points, 3)."""
    e = _edges(triangles=triangle)
    d = points[:, None, :] - triangle[None, :, :]
    return np.asarray(e[None, :, 0] * d[..., 1] - e[None, :, 1] * d[..., 0])


@dataclass(frozen=True, eq=False)
class _Rings:
    """Convex pieces of water in one array, each padded with zeros to the widest: its vertices, their count, its fan."""

    xy: F64  # (pieces, width, 2) lon and lat; every slot past a piece's count holds 0
    count: NDArray[np.intp]  # (pieces,) each piece's number of vertices
    fan: NDArray[np.intp]  # (pieces,) the fan each piece is water of

    def take(self, *, at: NDArray[np.intp] | NDArray[np.bool_]) -> "_Rings":
        """The pieces at the given indices or flags, in order."""
        return _Rings(xy=self.xy[at], count=self.count[at], fan=self.fan[at])


def _successor(*, count: NDArray[np.intp], width: int) -> NDArray[np.intp]:
    """Per piece and vertex slot the slot of the next vertex round the piece's own ring; slot 0 past its count."""
    slot = np.arange(1, width + 1)[None, :]
    return np.asarray(np.where(slot < count[:, None], slot, 0), dtype=np.intp)


def _packed(*, points: F64, keep: NDArray[np.bool_], fan: NDArray[np.intp]) -> _Rings:
    """Each piece of the kept vertices of its row, in their order."""
    count = np.asarray(np.sum(keep, axis=1), dtype=np.intp)
    rows, cols = np.nonzero(keep)
    xy = np.zeros((count.size, int(count.max(initial=0)), 2))
    xy[rows, (np.cumsum(keep, axis=1) - 1)[rows, cols]] = points[rows, cols]
    return _Rings(xy=xy, count=count, fan=fan)


def _halves(*, rings: _Rings, left: F64) -> _Rings:
    """Each piece's part where a line's left distance, given per vertex slot, is not negative.

    Each vertex is followed by its edge's crossing of the line, and of both the kept ones stay, in that order.
    """
    pieces, width = rings.xy.shape[:2]
    after = _successor(count=rings.count, width=width)
    real = np.arange(width)[None, :] < rings.count[:, None]
    kept = (left >= 0.0) & real
    crosses = (kept != np.take_along_axis(kept, after, axis=1)) & real
    share = np.divide(left, left - np.take_along_axis(left, after, axis=1), out=np.zeros(left.shape), where=crosses)
    cross = rings.xy + (np.take_along_axis(rings.xy, after[..., None], axis=1) - rings.xy) * share[..., None]
    keep = np.concatenate((kept[..., None], crosses[..., None]), axis=2).reshape(pieces, 2 * width)
    both = np.concatenate((rings.xy, cross), axis=2).reshape(pieces, 2 * width, 2)
    return _packed(points=both, keep=keep, fan=rings.fan)


def _areas(*, rings: _Rings) -> F64:
    """Twice each piece's signed area, positive anticlockwise; 0 for a piece of fewer than three vertices.

    Summed along rows of one length at a time: a row sum then adds each row exactly as the sum of that row alone does.
    """
    x, y = rings.xy[..., 0], rings.xy[..., 1]
    after = _successor(count=rings.count, width=rings.xy.shape[1])
    terms = x * np.take_along_axis(y, after, axis=1) - np.take_along_axis(x, after, axis=1) * y
    area = np.zeros(rings.count.size)
    for n in np.unique(rings.count[rings.count >= _TRIANGLE]).tolist():
        rows = np.flatnonzero(rings.count == n)
        area[rows] = np.sum(np.ascontiguousarray(terms[rows, :n]), axis=1)
    return area


def _widened(*, rings: _Rings, width: int) -> F64:
    """The pieces' vertices padded with zeros to a width."""
    return np.pad(rings.xy, ((0, 0), (0, width - rings.xy.shape[1]), (0, 0)))


def _outside(*, rings: _Rings, triangles: F64) -> _Rings:
    """Each piece's convex pieces outside its own anticlockwise triangle, beyond each of the triangle's edges in turn.

    Of each piece's three, in edge order, those of at least three vertices and a positive area stay.

    Args:
        rings: The pieces.
        triangles: Per piece its triangle, (pieces, 3, 2).
    """
    edge = _edges(triangles=triangles)
    parts = []
    rest = rings
    for k in range(_TRIANGLE):
        x, y = rest.xy[..., 0], rest.xy[..., 1]
        dx, dy = x - triangles[:, k, 0, None], y - triangles[:, k, 1, None]
        left = edge[:, k, 0, None] * dy - edge[:, k, 1, None] * dx
        parts.append(_halves(rings=rest, left=-left))
        rest = _halves(rings=rest, left=left)
    width = max(part.xy.shape[1] for part in parts)
    xy = np.stack([_widened(rings=part, width=width) for part in parts], axis=1)
    cut = _Rings(
        xy=xy.reshape(rings.count.size * _TRIANGLE, width, 2),
        count=np.column_stack([part.count for part in parts]).reshape(-1),
        fan=np.repeat(rings.fan, _TRIANGLE),
    )
    return cut.take(at=(cut.count >= _TRIANGLE) & (_areas(rings=cut) > 0.0))


def _merged(*, parts: Sequence[_Rings]) -> _Rings:
    """The pieces of every part in one, by fan; a fan's pieces, all in one part, keep their order."""
    width = max((part.xy.shape[1] for part in parts), default=0)
    fan = np.concatenate([part.fan for part in parts])
    order = np.argsort(fan, kind="stable")
    return _Rings(
        xy=np.concatenate([_widened(rings=part, width=width) for part in parts])[order],
        count=np.concatenate([part.count for part in parts])[order],
        fan=fan[order],
    )


def _water_off(*, fans: F64, near: list[list[int]], belts: F64) -> _Rings:
    """The fans' water off their near belt triangles, every fan's pieces cut by its next belt in one turn.

    A fan no belt meets stays whole; every other is cut into its triangles, which its belts cut in their order.

    Args:
        fans: The fans, each a convex polygon of the same number of points, (fans, points, 2).
        near: Per fan the belts that may meet it, ascending.
        belts: Every belt triangle, anticlockwise, (belts, 3, 2).
    """
    reach = np.asarray([len(x) for x in near], dtype=np.intp)
    belt_of = np.zeros((reach.size, int(reach.max(initial=0))), dtype=np.intp)
    belt_of[np.repeat(np.arange(reach.size), reach), ranks(counts=reach)] = np.fromiter(
        itertools.chain.from_iterable(near), dtype=np.intp, count=int(np.sum(reach))
    )
    whole = np.flatnonzero(reach == 0)
    cut = np.flatnonzero(reach > 0)
    corners = fans.shape[1] - 2  # the triangles of a fan from its first point
    sel = fans[cut]
    first = np.broadcast_to(sel[:, :1], (cut.size, corners, 2))
    triangles = np.stack((first, sel[:, 1:-1], sel[:, 2:]), axis=2).reshape(cut.size * corners, _TRIANGLE, 2)
    done = [_Rings(xy=fans[whole], count=np.full(whole.size, fans.shape[1], dtype=np.intp), fan=whole)]
    live = _Rings(
        xy=triangles, count=np.full(triangles.shape[0], _TRIANGLE, dtype=np.intp), fan=np.repeat(cut, corners)
    )
    for turn in range(belt_of.shape[1]):
        ends = reach[live.fan] == turn  # every belt of these fans has cut them
        done.append(live.take(at=ends))
        live = live.take(at=~ends)
        live = _outside(rings=live, triangles=belts[belt_of[live.fan, turn]])
    done.append(live)
    return _merged(parts=done)


def _flats(*, rings: _Rings) -> list[list[float]]:
    """Each piece's points as one flat list of lon and lat, to a centimetre."""
    real = np.arange(rings.xy.shape[1])[None, :] < rings.count[:, None]
    values: list[float] = np.round(rings.xy, ROPE_LONLAT_DECIMALS)[real].ravel().tolist()
    ends = np.cumsum(2 * rings.count)
    return [values[a:b] for a, b in zip((ends - 2 * rings.count).tolist(), ends.tolist(), strict=True)]


def _near(*, items: F64, belts: F64) -> list[list[int]]:
    """Per item, a polygon or a polyline of the same number of points, the belt triangles near enough to meet it.

    Near is where their bounding circles about their mean points meet.
    """
    middle = items.mean(axis=1)
    radius = np.linalg.norm(items - middle[:, None, :], axis=2).max(initial=0.0)
    centres = belts.mean(axis=1)
    reach = np.linalg.norm(belts - centres[:, None, :], axis=2).max(axis=1, initial=0.0) + radius
    near: list[list[int]] = [[] for _ in range(items.shape[0])]
    for b, found in enumerate(cKDTree(middle).query_ball_point(centres, r=reach)):
        for item in found:
            near[item].append(b)
    return near


def _inside(*, a: F64, b: F64, triangle: F64) -> tuple[float, float]:
    """The stretch of a segment inside an anticlockwise triangle, as shares along it from a; none unless start < end."""
    fa, fb = _left(points=np.stack((a, b)), triangle=triangle)
    cross = np.divide(fa, fa - fb, out=np.zeros_like(fa), where=fa != fb)
    start = float(np.max(cross[(fa < 0.0) & (fb >= 0.0)], initial=0.0))
    end = float(np.min(cross[(fa >= 0.0) & (fb < 0.0)], initial=1.0))
    missed = bool(np.any((fa < 0.0) & (fb < 0.0)))
    return start, end - float(missed)


def _minus(*, kept: list[tuple[float, float]], start: float, end: float) -> list[tuple[float, float]]:
    """Stretches of a segment, as shares along it, less one stretch."""
    hits = start < end
    if hits:
        return [(lo, hi) for s, e in kept for lo, hi in ((s, min(e, start)), (max(s, end), e)) if hi > lo]
    elif not hits:
        return kept
    else:
        assert_never(hits)


def _line_off(*, line: F64, belts: F64) -> list[F64]:
    """A shore span off some belt triangles: the span whole where none meets it, else the stretches of its segments."""
    if belts.shape[0] == 0:
        return [line]
    elif belts.shape[0] > 0:
        stretches: list[F64] = []
        for a, b in itertools.pairwise(line):
            kept = [(0.0, 1.0)]
            for belt in belts:
                start, end = _inside(a=a, b=b, triangle=belt)
                kept = _minus(kept=kept, start=start, end=end)
            stretches.extend(np.stack((a + (b - a) * lo, a + (b - a) * hi)) for lo, hi in kept)
        return stretches
    else:
        msg = "unreachable: a belt meets the span or none does"
        raise ValueError(msg)


def _flat(*, points: F64) -> list[float]:
    """A polygon's or a polyline's points as one flat list of lon and lat, to a centimetre."""
    flat: list[float] = np.round(points, ROPE_LONLAT_DECIMALS).ravel().tolist()
    return flat


def lakes_json(*, lakes: Lakes, earthwork: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Every held lake as the protocol sends it: its level, and its water and its edge off every belt and platform.

    Args:
        lakes: The lakes.
        earthwork: The graded pieces as the protocol sends them.

    Returns:
        [{"level": m, "water": [[lon, lat, ...]] fans of triangles from their first point, "edge": [[lon, lat, ...]]
        polylines of its shore}].
    """
    belts = belts_of(earthwork=earthwork)
    held = np.flatnonzero(np.isfinite(lakes.level))
    water: dict[int, list[list[float]]] = {int(lake): [] for lake in held}
    edge: dict[int, list[list[float]]] = {int(lake): [] for lake in held}
    for of, group in lakes.pieces:
        rings = _water_off(fans=group, near=_near(items=group, belts=belts), belts=belts)
        for fan, flat in zip(rings.fan.tolist(), _flats(rings=rings), strict=True):
            water[int(of[fan])].append(flat)
    for lake, span, near in zip(lakes.span_lake, lakes.spans, _near(items=lakes.spans, belts=belts), strict=True):
        edge[int(lake)].extend(_flat(points=line) for line in _line_off(line=span, belts=belts[near]))
    return [
        {"level": round(float(lakes.level[lake]), ROPE_Z_DECIMALS), "water": water[lake], "edge": edge[lake]}
        for lake in map(int, held)
    ]
