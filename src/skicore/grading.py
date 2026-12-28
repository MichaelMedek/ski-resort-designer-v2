# Copyright (c) 2026 Michael Medek
"""The graded rows of every surface lift's track, slope and station platform: what the ski view draws, cables clear.

A slope lies level across its line, flush with the station platforms at its nodes, and graded on every stretch on the
surface, a tunnel taking none; a platform lies level at its station's level under its plan. The notch under a rope
only digs, so it is no part of the ground a cable must clear.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from skicore.constants import STATION_PLAN
from skicore.earthwork import graded_rows
from skicore.geo import F64, frame_for
from skicore.kinds import LiftType
from skicore.lifts import LiftGeometry
from skicore.loading import same_object_tol
from skicore.model import Model, Slope
from skicore.rules import Rules
from skicore.stations import station_axis
from skicore.terrain import DemWindow, elevation
from skicore.tunnels import Tunnel, inside_tunnels


def node_levels(*, model: Model, levels: Mapping[str, tuple[float, float]]) -> dict[tuple[str, bool], float]:
    """The level of every station's platform by its node and whether it is a top station, m.

    Lifts sharing a node stand their stations apart there, one lift's top and another's bottom each on its own level.

    Args:
        model: The design.
        levels: Per lift id its bottom and its top platform's level, m.
    """
    return {
        (node, top): levels[lift_id][int(top)]
        for lift_id, lift in model.lifts.items()
        for node, top in ((lift.bottom, False), (lift.top, True))
    }


def flush_line(*, slope: Slope, levels: Mapping[tuple[str, bool], float]) -> F64:
    """A slope's line with every vertex at a station node at that station's platform level, so it meets it flush.

    A skier leaves a slope's first node out of a top station and reaches its other nodes into a bottom station, so
    where a node holds both, the first vertex takes the top's level and every other vertex the bottom's.
    """
    line = slope.coords.copy()
    at = [
        (k, levels[node, top])
        for j, (k, node) in enumerate(zip(slope.breaks, slope.nodes, strict=True))
        for top in _met(node=node, leaves=j == 0, levels=levels)
    ]
    line[[k for k, _level in at], 2] = [level for _k, level in at]
    return line


def _met(*, node: str, leaves: bool, levels: Mapping[tuple[str, bool], float]) -> list[bool]:
    """Whether the station a slope vertex at a node meets is a top: the role it meets first, none without a station."""
    return [top for top in (leaves, not leaves) if (node, top) in levels][:1]


def under_rock(*, slope: Slope, tunnels: tuple[Tunnel, ...], rules: Rules) -> NDArray[np.bool_]:
    """Per vertex of a slope's line, whether it lies inside one of the tunnels the slope passes through.

    Args:
        slope: The slope.
        tunnels: The tunnels its line passes through.
        rules: The learned rules, for the tolerance of one object.
    """
    frame = frame_for(lonlat=slope.coords[:, :2])
    return inside_tunnels(
        xy=frame.xy_of(lonlat=slope.coords[:, :2]), frame=frame, tunnels=tunnels, tol=same_object_tol(rules=rules)
    )


def runs_of(*, flags: NDArray[np.bool_]) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """The first and last index of every run of set flags."""
    edges = np.diff(np.concatenate(([0], flags.astype(np.int8), [0])))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1


def surface_runs(*, under: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """The first and last vertex of every stretch of a line on the surface that holds a segment."""
    first, last = runs_of(flags=~under)
    return [(int(a), int(b)) for a, b in zip(first, last, strict=True) if b > a]


def slope_rows(
    *,
    slope: Slope,
    half: F64,
    levels: Mapping[tuple[str, bool], float],
    under: NDArray[np.bool_],
    on: tuple[DemWindow, float],
) -> list[F64]:
    """The graded rows of every stretch of a slope on the surface: level across its line, flush with its platforms.

    A tunnel's stretch runs through the rock and takes no earthwork.

    Args:
        slope: The slope.
        half: Its half width at each vertex, m.
        levels: Every station platform's level by its node and whether it is a top station, m.
        under: Per vertex whether it lies inside a tunnel.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    line = flush_line(slope=slope, levels=levels)
    window, step = on
    return [
        graded_rows(window=window, line=line[a : b + 1], half=half[a : b + 1], fills=True, step=step)
        for a, b in surface_runs(under=under)
    ]


def platform_rows(*, geo: LiftGeometry, top: bool, level: float, on: tuple[DemWindow, float]) -> F64:
    """The graded rows of a station's platform: level at its level from the plan's back to its front.

    Args:
        geo: The lift.
        top: Whether the station is the top one.
        level: The platform's level, m.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    plan = STATION_PLAN[geo.lift_type]
    frame = frame_for(lonlat=geo.cable[:, :2])
    station, d = station_axis(geo=geo, top=top, frame=frame)
    ends = frame.lonlat_of(xy=np.vstack((station - plan.back * d, station + plan.front * d)))
    window, step = on
    return graded_rows(
        window=window,
        line=np.column_stack((ends, np.full(2, level))),
        half=np.full(2, plan.half),
        fills=True,
        step=step,
    )


def track_rows(*, geo: LiftGeometry, on: tuple[DemWindow, float]) -> F64:
    """The graded rows of a surface lift's track: a belt as wide as its station along its straight line.

    It runs from station to station on the terrain, sampled at the bank step, so its riders ride up on groomed snow.

    Args:
        geo: The surface lift.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    window, step = on
    share = np.linspace(0.0, 1.0, math.ceil(geo.length / step) + 1)
    lonlat = geo.bottom[:2] + share[:, None] * (geo.top[:2] - geo.bottom[:2])
    z = elevation(window=window, lon=lonlat[:, 0], lat=lonlat[:, 1])
    return graded_rows(
        window=window,
        line=np.column_stack((lonlat, z)),
        half=np.full(share.size, STATION_PLAN[geo.lift_type].half),
        fills=True,
        step=step,
    )


def surface_tracks(*, geos: Mapping[str, LiftGeometry], on: tuple[DemWindow, float]) -> dict[str, F64]:
    """The graded rows of every surface lift's track, by lift id; a chairlift, gondola or tram has none.

    Args:
        geos: Every lift built where its stations stand, by lift id.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    return {k: track_rows(geo=geo, on=on) for k, geo in geos.items() if geo.lift_type == LiftType.SURFACE_LIFT}


def graded_triangles(*, rows: Sequence[F64]) -> F64:
    """Every quad between two neighbouring rows of every graded piece, as two triangles, each its corners' lon, lat, z.

    Between its corners the drawing interpolates a triangle linearly, so each is exactly the surface it paints there.

    Args:
        rows: Each piece's graded rows, (n, 4, 3).

    Returns:
        (k, 9) the three corners of every triangle.
    """
    quads = [np.stack((r[:-1, :-1], r[:-1, 1:], r[1:, 1:], r[1:, :-1]), axis=2).reshape(-1, 4, 3) for r in rows]
    q = np.concatenate([np.zeros((0, 4, 3)), *quads])
    return np.concatenate((q[:, [0, 1, 2]], q[:, [0, 2, 3]])).reshape(-1, 9)
