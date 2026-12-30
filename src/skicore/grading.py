# Copyright (c) 2026 Michael Medek
"""The graded rows of every surface lift's track, slope and platform: what the ski view draws and cables clear.

A slope lies level across its line, flush with the station platforms at its nodes, and graded on every stretch on the
surface, a tunnel taking none; a platform lies level at its station's level under its plan, and before every tunnel
portal at the portal's height, where the run reaches it. The notch under a rope only digs, so it is no part of the
ground a cable must clear.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple, assert_never

import numpy as np
from numpy.typing import NDArray

from skicore.constants import STATION_PLAN
from skicore.earthwork import graded_rows
from skicore.geo import F64, TINY, content_key, frame_for, memoized
from skicore.kinds import LiftType
from skicore.lifts import LiftGeometry
from skicore.loading import same_object_tol
from skicore.model import Model, Slope
from skicore.rules import Rules
from skicore.stations import station_axis
from skicore.terrain import DemWindow, elevation
from skicore.tunnels import Tunnel, inside_tunnels
from skicore.width import HALVES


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


class Portal(NamedTuple):
    """A tunnel's portal on a slope's line: the vertex beside the tunnel's inside and the way out of the tunnel.

    Attributes:
        vertex: The slope's vertex at the portal.
        way: The way along the line out of the tunnel: -1 back at its entry, +1 on at its exit.
    """

    vertex: int
    way: int


@dataclass(frozen=True)
class Rock:
    """Where a slope's line runs through the rock: inside its tunnels, at their portals, and at its ends.

    Attributes:
        under: Per vertex whether it lies inside one of the tunnels.
        portals: The entry and the exit portal of each tunnel, in the order of the tunnels.
        ends: Whether its first and its last vertex stand at a node where a tunnel's portal stands, its own or another
            run's that meets it there.
    """

    under: NDArray[np.bool_]
    portals: list[tuple[Portal, Portal]]
    ends: tuple[bool, bool]


def tunnel_portals(*, slope: Slope, tunnels: tuple[Tunnel, ...], rules: Rules) -> list[tuple[Portal, Portal]]:
    """The entry and the exit portal on a slope's line of each tunnel it passes through: the vertices beside its inside.

    Args:
        slope: The slope.
        tunnels: The tunnels its line passes through, each with a vertex inside.
        rules: The learned rules, for the tolerance of one object.
    """
    last = len(slope.coords) - 1
    portals: list[tuple[Portal, Portal]] = []
    for t in tunnels:
        inside = np.flatnonzero(under_rock(slope=slope, tunnels=(t,), rules=rules))
        portals.append(
            (
                Portal(vertex=max(int(inside[0]) - 1, 0), way=-1),
                Portal(vertex=min(int(inside[-1]) + 1, last), way=1),
            )
        )
    return portals


def portal_nodes(*, model: Model, tunnels: Mapping[str, tuple[Tunnel, ...]], rules: Rules) -> frozenset[str]:
    """Every node of the design a tunnel's portal stands at, where other runs meet the tunnel's run at its portal.

    Args:
        model: The design.
        tunnels: Every slope's tunnels its line passes through, by slope id.
        rules: The learned rules, for the tolerance of one object.
    """
    return frozenset(
        slope.nodes[slope.breaks.index(portal.vertex)]
        for sid, slope in model.slopes.items()
        for pair in tunnel_portals(slope=slope, tunnels=tunnels[sid], rules=rules)
        for portal in pair
        if portal.vertex in slope.breaks
    )


def rock_of(*, slope: Slope, tunnels: tuple[Tunnel, ...], rules: Rules, nodes: frozenset[str]) -> Rock:
    """Where a slope's line runs through the tunnels it passes through, each tunnel's two portals, and its ends' rock.

    Args:
        slope: The slope.
        tunnels: The tunnels its line passes through, each with a vertex inside.
        rules: The learned rules, for the tolerance of one object.
        nodes: Every node of the design a tunnel's portal stands at.
    """
    return Rock(
        under=under_rock(slope=slope, tunnels=tunnels, rules=rules),
        portals=tunnel_portals(slope=slope, tunnels=tunnels, rules=rules),
        ends=(slope.nodes[0] in nodes, slope.nodes[-1] in nodes),
    )


def outward(*, n: int, portal: Portal) -> tuple[int, int]:
    """The two vertices of a line of n vertices whose segment points out of a tunnel at its portal along the line.

    From the portal to the next vertex on the way out, or from the vertex before it where the line ends at it.
    """
    onward = portal.vertex + portal.way
    ahead = 0 <= onward < n
    if ahead:
        return portal.vertex, onward
    elif not ahead:
        return portal.vertex - portal.way, portal.vertex
    else:
        assert_never(ahead)


def _runs_on(*, n: int, portal: Portal) -> bool:
    """Whether a line of n vertices goes on out of a tunnel at its portal, rather than ending there."""
    return outward(n=n, portal=portal)[0] == portal.vertex


@dataclass(frozen=True)
class SlopeRows:
    """The graded rows of a slope: of every stretch of it on the surface, and of the platform before every portal."""

    belts: list[F64]
    portals: list[F64]


def slope_rows(*, line: F64, half: F64, rock: Rock, on: tuple[DemWindow, float]) -> SlopeRows:
    """The graded rows of every stretch of a slope on the surface and of every tunnel portal's level platform.

    A tunnel's stretch runs through the rock and takes no earthwork. A portal stands on a level platform before it,
    and a stretch that comes out of a tunnel or goes into one there ends at the platform's front at the portal's
    height; neither has a bank there, the platform running on from the stretch and the tunnel on under the ground, nor
    has the slope at its own end where it meets a tunnel's run at that run's portal.

    Args:
        line: The slope's line, flush with the station platforms at its nodes.
        half: Its half width at each vertex, m.
        rock: Where its line runs through the rock, and the portals.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    xy = frame_for(lonlat=line[:, :2]).xy_of(lonlat=line[:, :2])
    platforms = {
        portal: _portal_line(line=line, xy=xy, half=half, portal=portal)
        for pair in rock.portals
        for portal in pair
        if _on_surface(under=rock.under, portal=portal)
    }
    belts: list[F64] = []
    for a, b in surface_runs(under=rock.under):
        ends = [(p, k) for p, k in ((Portal(vertex=a, way=1), 0), (Portal(vertex=b, way=-1), -1)) if p in platforms]
        stretch = line[a : b + 1].copy()
        for portal, k in ends:
            stretch[k] = platforms[portal][1]
        at_rock = (a == 0 and rock.ends[0], b == len(line) - 1 and rock.ends[1])
        flush = {k for _portal, k in ends}
        belts.append(
            graded_rows(
                line=stretch,
                half=half[a : b + 1],
                fills=True,
                end_banks=(0 not in flush and not at_rock[0], -1 not in flush and not at_rock[1]),
                on=on,
            )
        )
    return SlopeRows(
        belts=belts,
        portals=[
            _portal_rows(line=c, half=float(half[portal.vertex]), runs_on=_runs_on(n=len(line), portal=portal), on=on)
            for portal, c in platforms.items()
        ],
    )


def _on_surface(*, under: NDArray[np.bool_], portal: Portal) -> bool:
    """Whether a portal stands on the surface with no tunnel's rock along the line out of it: a platform's place.

    A portal between two tunnels that share it, the run going from the one straight into the other, has none.
    """
    onward = portal.vertex + portal.way
    return not bool(under[portal.vertex]) and not (0 <= onward < len(under) and bool(under[onward]))


def _portal_line(*, line: F64, xy: F64, half: F64, portal: Portal) -> F64:
    """The centre line of the level platform before a portal, (2, 3) lon, lat, z.

    It runs from the portal out of the tunnel along the line's segment out of it, both ends at the portal's height. It
    reaches the run's half width out, at most half the segment where the slope runs on out of the portal, so the
    platforms at a segment's two ends never meet; where the slope ends at the portal it runs on along that segment.
    """
    a, b = outward(n=len(xy), portal=portal)
    length = float(np.hypot(*(xy[b] - xy[a])))
    runs_on = _runs_on(n=len(xy), portal=portal)
    if runs_on:
        reach = min(float(half[portal.vertex]), length / HALVES)
    elif not runs_on:
        reach = float(half[portal.vertex])
    else:
        assert_never(runs_on)
    at = line[portal.vertex]
    front = at[:2] + reach * (line[b, :2] - line[a, :2]) / max(length, TINY)
    return np.array([at, [*front, at[2]]])


def _portal_rows(*, line: F64, half: float, runs_on: bool, on: tuple[DemWindow, float]) -> F64:
    """The graded rows of a portal's platform, level as a station's, with no end bank behind the portal.

    Behind its back edge at the portal the tunnel runs on under the ground, so no earthwork reaches over its line, and
    where the run goes on from its front, neither has an end bank there.

    Args:
        line: The platform's centre line from the portal to its front, (2, 3) lon, lat, z.
        half: Its half width, the run's at the portal, m.
        runs_on: Whether the run goes on from the platform's front.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    return _level_rows(ends=line[:, :2], level=float(line[0, 2]), half=half, end_banks=(False, not runs_on), on=on)


def _level_rows(
    *, ends: F64, level: float, half: float, end_banks: tuple[bool, bool], on: tuple[DemWindow, float]
) -> F64:
    """The graded rows of a level platform, a station's or a portal's: a belt between two ends at one level.

    Args:
        ends: Its centre line's two ends, (2, 2) lon, lat.
        level: Its level, m.
        half: Its half width, m.
        end_banks: Whether a bank runs out from its first and from its second end.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    return graded_rows(
        line=np.column_stack((ends, np.full(2, level))), half=np.full(2, half), fills=True, end_banks=end_banks, on=on
    )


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
    return _level_rows(ends=ends, level=level, half=plan.half, end_banks=(True, True), on=on)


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
        line=np.column_stack((lonlat, z)),
        half=np.full(share.size, STATION_PLAN[geo.lift_type].half),
        fills=True,
        end_banks=(True, True),
        on=on,
    )


def surface_tracks(*, geos: Mapping[str, LiftGeometry], on: tuple[DemWindow, float]) -> dict[str, F64]:
    """The graded rows of every surface lift's track, by lift id; a chairlift, gondola or tram has none.

    Args:
        geos: Every lift built where its stations stand, by lift id.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    return {k: track_rows(geo=geo, on=on) for k, geo in geos.items() if geo.lift_type == LiftType.SURFACE_LIFT}


@dataclass(frozen=True, eq=False)
class SlopeGrading:
    """What grading every slope takes from its derivation: its width per vertex and the tunnels it passes through."""

    widths: Mapping[str, F64]
    tunnels: Mapping[str, tuple[Tunnel, ...]]


@dataclass(frozen=True, eq=False)
class StoodLifts:
    """Every lift built where its stations stand and its bottom and top platform's level, m, by lift id."""

    geos: Mapping[str, LiftGeometry]
    levels: Mapping[str, tuple[float, float]]


@dataclass(frozen=True, eq=False)
class GradedMemo:
    """Every slope's and platform's graded rows by everything they are graded from, across derivations.

    A derivation grades anew only the pieces an edit changed; the memo keeps what the last derivation used, as the next
    one repeats it wherever the design stayed.
    """

    slopes: dict[bytes, SlopeRows]
    platforms: dict[bytes, F64]
    used: set[bytes]


def new_graded_memo() -> GradedMemo:
    """An empty memo, one per derive cache."""
    return GradedMemo(slopes={}, platforms={}, used=set())


def prune_graded(*, memo: GradedMemo) -> None:
    """Keep only the graded rows the last derivation used."""
    for key in [k for k in memo.slopes if k not in memo.used]:
        del memo.slopes[key]
    for key in [k for k in memo.platforms if k not in memo.used]:
        del memo.platforms[key]
    memo.used.clear()


def _graded_key(*, on: tuple[DemWindow, float], arrays: tuple[F64, ...]) -> bytes:
    """Everything a graded piece is graded from: its own values, the loaded terrain's placement and the bank step.

    A bank runs out over the loaded terrain only, so a grown window grades a piece anew.
    """
    window, step = on
    placement = np.asarray([[r.row0, r.col0, r.rows, r.cols] for r in window.rects], dtype=np.float64)
    return content_key(arrays=(placement, np.asarray([step], dtype=np.float64), *arrays))


def _memo_slope_rows(*, line: F64, half: F64, rock: Rock, on: tuple[DemWindow, float], memo: GradedMemo) -> SlopeRows:
    """A slope's graded rows, graded once per exact line, half width, rock and terrain."""
    portals = np.asarray([p for pair in rock.portals for p in pair], dtype=np.float64)
    arrays = (line, half, rock.under.astype(np.float64), portals, np.asarray(rock.ends, dtype=np.float64))
    key = _graded_key(on=on, arrays=arrays)
    memo.used.add(key)
    return memoized(table=memo.slopes, key=key, make=lambda: slope_rows(line=line, half=half, rock=rock, on=on))


def _memo_platform_rows(
    *, geo: LiftGeometry, top: bool, level: float, on: tuple[DemWindow, float], memo: GradedMemo
) -> F64:
    """A station's platform rows, graded once per exact station line, plan, level and terrain."""
    plan = STATION_PLAN[geo.lift_type]
    fixed = np.asarray([plan.back, plan.front, plan.half, geo.length, level, float(top)], dtype=np.float64)
    key = _graded_key(on=on, arrays=(geo.cable[:, :2], geo.along, fixed))
    memo.used.add(key)
    return memoized(table=memo.platforms, key=key, make=lambda: platform_rows(geo=geo, top=top, level=level, on=on))


@dataclass(frozen=True, eq=False)
class Graded:
    """A design's graded pieces in grading order: every surface lift's track, every slope, every station's platform.

    The one grading of the final shown surface, which the planner's cables clear and the ski view draws.
    """

    tracks: dict[str, F64]  # by surface lift id
    slopes: dict[str, SlopeRows]  # by slope id, its stretches on the surface and its portals' platforms
    platforms: dict[tuple[str, bool], F64]  # by lift id and whether it is the top station

    def rows(self) -> list[F64]:
        """Every piece's rows in grading order."""
        slopes = [r for s in self.slopes.values() for r in (*s.belts, *s.portals)]
        return [*self.tracks.values(), *slopes, *self.platforms.values()]


def graded_design(
    *, model: Model, lifts: StoodLifts, slopes: SlopeGrading, on: tuple[DemWindow, Rules], memo: GradedMemo
) -> Graded:
    """Every surface lift's track, every slope's and portal's rows and every station's platform, graded as built.

    Args:
        model: The design.
        lifts: Every lift built where its stations stand, and its platforms' levels.
        slopes: Every slope's width and tunnels.
        on: The loaded terrain, and the learned rules for the bank step and the tolerance of one object.
        memo: The graded rows kept across derivations.
    """
    window, rules = on
    banks = (window, rules.calibration.learn_gradient_m)
    at = node_levels(model=model, levels=lifts.levels)
    nodes = portal_nodes(model=model, tunnels=slopes.tunnels, rules=rules)
    return Graded(
        tracks=surface_tracks(geos=lifts.geos, on=banks),
        slopes={
            sid: _memo_slope_rows(
                line=flush_line(slope=s, levels=at),
                half=slopes.widths[sid] / HALVES,
                rock=rock_of(slope=s, tunnels=slopes.tunnels[sid], rules=rules, nodes=nodes),
                on=banks,
                memo=memo,
            )
            for sid, s in model.slopes.items()
        },
        platforms={
            (k, top): _memo_platform_rows(geo=g, top=top, level=lifts.levels[k][int(top)], on=banks, memo=memo)
            for k, g in lifts.geos.items()
            for top in (False, True)
        },
    )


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
