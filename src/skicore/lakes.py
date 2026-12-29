# Copyright (c) 2026 Michael Medek
"""Lakes: every mapped lake under the loaded terrain as one flat sheet of water at the lowest point of its shore.

A lake is a 4-connected set of the water mask's pixels. Its shore runs at the half level between a marked and an
unmarked pixel centre, through the midpoints of the pixel edges between them, rounded by the Catmull-Rom spline through
those midpoints, each span inside its square of four pixel centres. Its level is the lowest natural terrain on that
shore; a lake whose shore leaves the loaded terrain has none. Its water is that region less every slope's belt and every
station's platform, which override it.
"""

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import cKDTree

from skicore.constants import ROPE_LONLAT_DECIMALS, ROPE_Z_DECIMALS, SHORE_SPAN_POINTS
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.jsonvalue import Json, json_keys, json_str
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
    """The lakes under the loaded terrain whose shore it holds whole, in lon and lat.

    Attributes:
        level: Per lake its level, the lowest natural terrain on its shore, m; NaN where the shore leaves the terrain.
        spans: Per span of every held shore its points, (spans, SHORE_SPAN_POINTS, 2), from one pixel edge to the next.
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


def _key(*, at: NDArray[np.intp], edge: int, stride: int) -> NDArray[np.int64]:
    """The key of each square's midpoint of an edge."""
    doubled = (2 * at + _MIDPOINTS[edge]).astype(np.int64)
    return np.asarray(doubled[:, 1] * stride + doubled[:, 0], dtype=np.int64)


def _squares(*, grid: NDArray[np.bool_], stride: int) -> tuple[list[_Squares], NDArray[np.intp]]:
    """Every square of four pixel centres on a shore, by case and run, and the corner of every square inside a lake."""
    code = (
        grid[:-1, :-1].astype(np.uint8)
        | grid[:-1, 1:].astype(np.uint8) << 1
        | grid[1:, 1:].astype(np.uint8) << 2
        | grid[1:, :-1].astype(np.uint8) << 3
    )
    rows, columns = np.nonzero(code)
    cases = code[rows, columns]
    at = np.column_stack((columns, rows))
    groups = [
        _Squares(
            run=run,
            at=at[cases == case],
            leave=_key(at=at[cases == case], edge=run.leave, stride=stride),
            enter=_key(at=at[cases == case], edge=run.enter, stride=stride),
        )
        for case, runs in _CASES.items()
        for run in runs
    ]
    return groups, at[cases == _INTERIOR]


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


def trace(*, masks: Sequence[tuple[Cell, NDArray[np.bool_]]], window: DemWindow) -> Lakes:
    """The lakes of the water masks whose shore lies whole on the loaded terrain, at their levels.

    Args:
        masks: Each landscape cell under the loaded terrain and its water mask, rows north to south.
        window: The loaded terrain.
    """
    grid, origin = _grid(masks=masks)
    marked, count = ndimage.label(grid)
    labels = np.asarray(marked, dtype=np.intp)
    stride = 2 * grid.shape[1] + 1
    groups, inside = _squares(grid=grid, stride=stride)
    spans = _shore(groups=groups, stride=stride, origin=origin)
    pieces = _pieces(groups=groups, spans=spans, labels=labels, origin=origin)
    pieces.append((labels[inside[:, 1], inside[:, 0]] - 1, inside[:, None, :] + _CORNERS + origin + 0.5))
    shore = np.concatenate(spans) / ARCSEC_PER_DEG
    lakes = np.concatenate([lake for lake, _ in pieces[: len(groups)]])
    level = np.full(count, np.inf)
    np.minimum.at(level, lakes, np.min(elevation(window=window, lon=shore[..., 0], lat=shore[..., 1]), axis=1))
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


def _area(*, points: F64) -> float:
    """Twice the signed area of a polygon, positive anticlockwise."""
    x, y = points[:, 0], points[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _left(*, points: F64, triangle: F64) -> F64:
    """Per point and per edge of an anticlockwise triangle how far it lies left of the edge, (points, 3)."""
    e = np.roll(triangle, -1, axis=0) - triangle
    d = points[:, None, :] - triangle[None, :, :]
    return np.asarray(e[None, :, 0] * d[..., 1] - e[None, :, 1] * d[..., 0])


def _half(*, polygon: F64, left: F64) -> F64:
    """The part of a convex polygon where a line's left distance, given per point, is not negative."""
    kept = left >= 0.0
    crosses = kept != np.roll(kept, -1)
    share = np.divide(left, left - np.roll(left, -1), out=np.zeros_like(left), where=crosses)
    cross = polygon + (np.roll(polygon, -1, axis=0) - polygon) * share[:, None]
    return np.stack((polygon, cross), axis=1).reshape(-1, 2)[np.stack((kept, crosses), axis=1).reshape(-1)]


def _without(*, polygon: F64, triangle: F64) -> list[F64]:
    """The convex pieces of a convex polygon outside an anticlockwise triangle, beyond each of its edges in turn."""
    pieces = []
    rest = polygon
    for k in range(_TRIANGLE):
        left = _left(points=rest, triangle=triangle)[:, k]
        pieces.append(_half(polygon=rest, left=-left))
        rest = _half(polygon=rest, left=left)
    return [p for p in pieces if p.shape[0] >= _TRIANGLE and _area(points=p) > 0.0]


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


def _fan_off(*, fan: F64, belts: F64) -> list[F64]:
    """A fan's water off some belt triangles: the fan whole where none meets it, else its triangles' convex pieces."""
    if belts.shape[0] == 0:
        return [fan]
    elif belts.shape[0] > 0:
        pieces = [np.stack((fan[0], fan[m], fan[m + 1])) for m in range(1, fan.shape[0] - 1)]
        for belt in belts:
            pieces = [piece for p in pieces for piece in _without(polygon=p, triangle=belt)]
        return pieces
    else:
        msg = "unreachable: a belt meets the fan or none does"
        raise ValueError(msg)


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
        for lake, fan, near in zip(of, group, _near(items=group, belts=belts), strict=True):
            water[int(lake)].extend(_flat(points=piece) for piece in _fan_off(fan=fan, belts=belts[near]))
    for lake, span, near in zip(lakes.span_lake, lakes.spans, _near(items=lakes.spans, belts=belts), strict=True):
        edge[int(lake)].extend(_flat(points=line) for line in _line_off(line=span, belts=belts[near]))
    return [
        {"level": round(float(lakes.level[lake]), ROPE_Z_DECIMALS), "water": water[lake], "edge": edge[lake]}
        for lake in map(int, held)
    ]
