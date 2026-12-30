# Copyright (c) 2026 Michael Medek
"""The guest's view of the resort graph: per node the ways a skier leaves it, and a sign at every fork that matters.

A way is a run sub-edge, a lift ride up or a two-way lift's ride down. A sign stands in the fork where the slopes
leaving a node part into a left and a right side, each listing the nearest lifts its slopes reach on skis and on foot,
wherever that choice matters (*signposts*). Ropes, carriers, speeds, dwell and the glide constants come along.
"""

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.csgraph import dijkstra

from skicore.capacity import carrier_headway
from skicore.constants import (
    CARRIER_HANG_M,
    DETACHABLE,
    DETACHED_SPEED_M_S,
    GLIDE_FRICTION,
    GRAVITY_M_S2,
    HOOD_PILLAR_HALVES,
    HOOD_PLAN,
    KMH_PER_M_S,
    LEVEL_EXIT,
    LIFT_PARAMS,
    LINE_SPEED_M_S,
    MARKER_BEND_M,
    MARKER_CHUNK,
    MARKER_STEP_M,
    PERCENT,
    ROPE_ALONG_DECIMALS,
    ROPE_LONLAT_DECIMALS,
    ROPE_SLOPE_STEP_M,
    ROPE_STEP_M,
    ROPE_Z_DECIMALS,
    SIGN_CHUNK,
    SIGN_LIFTS,
    SIGN_STEP_M,
    STATION_PLAN,
    TRAM_DWELL_S,
    TUCK_TOP_BLUE_KMH,
    TUCK_TOP_RED_BLACK_KMH,
    StationPlan,
)
from skicore.derive import Derived, LiftInfo
from skicore.earthwork import graded_rows
from skicore.errors import ContractError
from skicore.geo import F64, LocalFrame, frame_for
from skicore.glide import DRAG_PER_M
from skicore.grading import (
    Graded,
    Portal,
    SlopeGrading,
    StoodLifts,
    flush_line,
    graded_design,
    new_graded_memo,
    node_levels,
    outward,
    runs_of,
    tunnel_portals,
    under_rock,
)
from skicore.graph import EdgeKind, SkiGraph
from skicore.junctions import ranks, slope_arc
from skicore.kinds import LiftType, RunClass, Stage
from skicore.lakes import lakes_json, trace
from skicore.landscape import Cell
from skicore.lifts import LiftGeometry, cable_heights
from skicore.model import Model, Slope
from skicore.polyline import cumulative_length, points_at, points_to_polyline
from skicore.progress import Progress
from skicore.pylons import PylonSolution
from skicore.route_plan import pair_matrix, walk_leg
from skicore.rules import HubRules, Rules
from skicore.signposts import GROUND, RIDES, Choice, arrival_heading, ground_of, matters
from skicore.state import ll
from skicore.stations import station_end, station_plan
from skicore.terrain import DemWindow, elevation
from skicore.width import HALVES

# The edges a guest takes: skied, ridden up and ridden down a lift that runs both ways; where a walk joins a station the
# guest skis or poles there itself.
_GUEST = frozenset({EdgeKind.SLOPE, EdgeKind.LIFT, EdgeKind.LIFT_DOWN})


def edge_line(*, model: Model, derived: Derived, edge: int) -> list[list[float]]:
    """The 3D line of one graph edge in its direction of travel, as JSON rows.

    Args:
        model: The design.
        derived: Its derivation, whose graph holds the edge.
        edge: The graph edge.
    """
    g = derived.graph
    kind = g.edge_kind[edge]
    if kind == EdgeKind.SLOPE:
        s = model.slopes[g.edge_entity[edge]]
        cum = slope_arc(slope=s)
        return ll(a=points_at(xy=s.coords, arc=cum, at=_stretch(derived=derived, edge=edge, cum=cum)))
    elif kind == EdgeKind.LIFT:
        return ll(a=derived.lifts[g.edge_entity[edge]].geo.cable)
    elif kind == EdgeKind.LIFT_DOWN:
        return _down_line(derived=derived, lift_id=g.edge_entity[edge])
    elif kind == EdgeKind.WALK:
        return ll(a=walk_leg(graph=g, edge=edge))
    else:
        assert_never(kind)


def _down_line(*, derived: Derived, lift_id: str) -> list[list[float]]:
    """The 3D line of a lift's ride down, its cable from the top station to the bottom one, as JSON rows."""
    return ll(a=derived.lifts[lift_id].geo.cable[::-1])


def _stretch(*, derived: Derived, edge: int, cum: F64) -> F64:
    """Where along its slope a run sub-edge passes each of its points, from its exact ends.

    An attachment point lies between vertices, so the stretch starts and ends there and keeps the vertices between.
    """
    g = derived.graph
    s0, s1 = g.edge_s0.item(edge), g.edge_s1.item(edge)
    return np.concatenate(([s0], cum[(cum > s0) & (cum < s1)], [s1]))


def _widths(*, model: Model, derived: Derived, edge: int, n: int) -> list[float]:
    """The piste width at each point of a way: the slope's width along a run sub-edge, none on a ride."""
    g = derived.graph
    kind = g.edge_kind[edge]
    if kind == EdgeKind.SLOPE:
        sid = g.edge_entity[edge]
        cum = slope_arc(slope=model.slopes[sid])
        widths = np.interp(_stretch(derived=derived, edge=edge, cum=cum), cum, derived.slopes[sid].width)
        rows: list[float] = np.round(widths, 1).tolist()
        return rows
    elif kind in {EdgeKind.LIFT, EdgeKind.LIFT_DOWN, EdgeKind.WALK}:
        return [0.0] * n
    else:
        assert_never(kind)


def exit_towers(*, geo: LiftGeometry) -> F64:
    """The distances from the bottom station of a lift's two exit towers, m; none for a tram or a straight cable.

    None either for a line too short to hold them before its first pylons. Each stands at its layout's exit, where the
    rope leaves its station level and its first or last span starts.

    Args:
        geo: The built lift, its ends where its stations stand.
    """
    sol = geo.solution
    if sol is None:
        return np.zeros(0)
    elif isinstance(sol, PylonSolution):
        return _layout_towers(geo=geo, sol=sol)
    else:
        assert_never(sol)


def _layout_towers(*, geo: LiftGeometry, sol: PylonSolution) -> F64:
    """A laid-out lift's exit towers at its layout's exits; none for a tram's straight track ropes."""
    towers = np.asarray([sol.attach_s.item(0), sol.attach_s.item(-1)])
    inner = sol.s
    fits = bool(towers[0] < np.append(inner, towers[1])[0] and np.insert(inner, 0, towers[0])[-1] < towers[1])
    levelled = geo.lift_type in LEVEL_EXIT and fits
    if levelled:
        return towers
    elif not levelled:
        return np.zeros(0)
    else:
        assert_never(levelled)


def rope_heights(*, geo: LiftGeometry, at: F64, levels: tuple[float, float]) -> F64:
    """The drawn rope's heights: the station height above each platform's level, then the planner's cable.

    A levelled rope runs level out to its exit tower; from there, or from a station where it runs on its cable, the
    cable runs on with its station end moved onto that height: the offset fades linearly to nothing at the next pylon,
    or at the other station where none stands, so every pylon of the planner's layout keeps its head on the rope.

    Args:
        geo: The built lift.
        at: Horizontal distances from the bottom station, m, within the line.
        levels: Its bottom and top platform's level, m.
    """
    z = cable_heights(geo=geo, at=at)
    towers = exit_towers(geo=geo)
    levelled = towers.size > 0
    if levelled:
        return _level_exits(geo=geo, at=at, z=z, towers=towers, levels=levels)
    elif not levelled:
        return _raised_ends(geo=geo, at=at, z=z, levels=levels)
    else:
        assert_never(levelled)


def _raised_ends(*, geo: LiftGeometry, at: F64, z: F64, levels: tuple[float, float]) -> F64:
    """The cable heights z with each station's end moved by its platform's rise over its terrain.

    Each rise fades linearly to nothing at the next pylon, or at the other station where none stands.

    Args:
        geo: The built lift.
        at: Horizontal distances from the bottom station, m.
        z: The cable's heights at them, m.
        levels: The bottom and the top station's platform level, m.
    """
    inner = geo.pylon_s
    after, before = np.append(inner, geo.length)[0], np.insert(inner, 0, 0.0)[-1]
    out = z + (levels[0] - geo.bottom.item(2)) * np.clip((after - at) / after, 0.0, 1.0)
    out += (levels[1] - geo.top.item(2)) * np.clip((at - before) / (geo.length - before), 0.0, 1.0)
    return np.asarray(out)


def _level_exits(*, geo: LiftGeometry, at: F64, z: F64, towers: F64, levels: tuple[float, float]) -> F64:
    """The cable heights z with both station exits level at their rope heights out to the exit towers.

    Args:
        geo: The built lift.
        at: Horizontal distances from the bottom station, m.
        z: The cable's heights at them, m.
        towers: The two exit towers' distances from the bottom station, m.
        levels: The bottom and the top station's platform level, m.
    """
    height = LIFT_PARAMS[geo.lift_type].station_height
    low, high = levels[0] + height, levels[1] + height
    sb, st = towers.item(0), towers.item(1)
    inner = geo.pylon_s
    after, before = np.append(inner, st)[0], np.insert(inner, 0, sb)[-1]
    zb, zt = cable_heights(geo=geo, at=towers)
    out = z + (low - zb) * np.clip((after - at) / (after - sb), 0.0, 1.0) * (at > sb)
    out += (high - zt) * np.clip((at - before) / (st - before), 0.0, 1.0) * (at < st)
    out[at <= sb] = low
    out[at >= st] = high
    return np.asarray(out)


class TowerHold(StrEnum):
    """How a tower's head holds its rope: under it, over it, or both."""

    SUPPORT = "support"  # the rope bends down over the head and rests on its sheaves
    COMPRESSION = "compression"  # the rope bends up under the head, whose sheaves hold it down from above
    COMBINED = "combined"  # the rope runs straight on, held from below and above


def _hold(*, bend: float) -> TowerHold:
    """A tower's hold by the sign of its rope's bend over its head, the rise of its slope across the head."""
    if bend < 0.0:
        return TowerHold.SUPPORT
    elif bend > 0.0:
        return TowerHold.COMPRESSION
    elif math.isfinite(bend):
        # Neither below nor above zero: the rope runs straight on.
        return TowerHold.COMBINED
    else:
        msg = f"unreachable: a rope's bend over a tower is a number, not {bend}"
        raise ValueError(msg)


def tower_holds(*, geo: LiftGeometry, at: F64, levels: tuple[float, float]) -> list[TowerHold]:
    """How each tower at distances along a lift holds its drawn rope, by the sign of the rope's bend over its head.

    The bend is the rope's slope just after the head less its slope just before it, each read one-sided to second
    order, so a span's own sag never tips a tower with a straight rope over it.

    Args:
        geo: The built lift.
        at: The towers' horizontal distances from the bottom station, m.
        levels: Its bottom and top platform's level, m.
    """
    h = ROPE_SLOPE_STEP_M
    z = rope_heights(geo=geo, at=np.concatenate([at + k * h for k in (-2, -1, 0, 1, 2)]), levels=levels)
    before2, before1, head, after1, after2 = z.reshape(5, at.size)
    bend = (4.0 * (after1 + before1) - (after2 + before2) - 6.0 * head) / (2.0 * h)
    return [_hold(bend=b) for b in bend.tolist()]


def station_motion(*, lift_type: LiftType, speed: float, length: float) -> tuple[float, tuple[float, float]]:
    """How a lift's carriers pass through its stations: their station speed, m/s, and where they change speed.

    A detached carrier runs at the one station speed from the line's end to its hood's round pillar and changes
    uniformly to the line speed from there to the station's front, the stretch given in m from each station's line
    end, both ends at the line's middle on a lift shorter than its two stations; a surface lift's hangers and a tram's
    cabins run at the line speed throughout, with no stretch.

    Args:
        lift_type: The lift's type.
        speed: Its line speed, m/s.
        length: Its length in plan, m.
    """
    detaches = lift_type in DETACHABLE
    if detaches:
        plan, middle = HOOD_PLAN[lift_type], length / 2.0
        pillar = plan.front - HOOD_PILLAR_HALVES * plan.half
        return DETACHED_SPEED_M_S, (min(pillar, middle), min(plan.front, middle))
    elif not detaches:
        return speed, (0.0, 0.0)
    else:
        assert_never(detaches)


def _rope(*, info: LiftInfo, window: DemWindow, dwell: float | None) -> dict[str, object]:
    """A lift's line sampled densely on the curve of its cable: its points, their distances and the ground under them.

    The ground is the terrain, and inside each station's plan its platform's level. Also its line speed, the speed its
    carriers pass through a station at and where they change between the two, from a hood's round pillar, which the
    simulator draws there, to its front, the time between its carriers, a shuttle's dwell, its stations' plan, which the
    simulator draws each station over and the earthwork levels, how far its carriers hang below the rope, how each of
    its towers holds the rope, and its type's clearance h_min, which its lane keeps clear of trees beyond its carriers
    either side.

    Args:
        info: The lift's derived facts.
        window: The loaded terrain.
        dwell: The time a shuttle's cabin stands in each station, s, None for circulating carriers.
    """
    geo = info.geo
    station = STATION_PLAN[geo.lift_type]
    s = geo.along
    # The exit towers stand at the layout's exits, which are cable vertices already.
    towers = exit_towers(geo=geo)
    at = _rope_points(s=s)
    lon, lat = np.interp(at, s, geo.cable[:, 0]), np.interp(at, s, geo.cable[:, 1])
    plan: list[list[float]] = np.round(np.column_stack((lon, lat)), ROPE_LONLAT_DECIMALS).tolist()
    heights: list[float] = np.round(rope_heights(geo=geo, at=at, levels=info.levels), ROPE_Z_DECIMALS).tolist()
    ground: list[float] = np.round(
        _on_platforms(geo=geo, at=at, terrain=elevation(window=window, lon=lon, lat=lat), levels=info.levels),
        ROPE_Z_DECIMALS,
    ).tolist()
    along: list[float] = np.round(at, ROPE_ALONG_DECIMALS).tolist()
    motion = station_motion(lift_type=geo.lift_type, speed=info.speed, length=geo.length)
    return {
        "cable": [[*p, z] for p, z in zip(plan, heights, strict=True)],
        "along": along,
        "ground": ground,
        "persons": info.persons,
        "speed": info.speed,
        "station_speed": motion[0],
        "speed_change": list(motion[1]),
        "headway": carrier_headway(lift_type=geo.lift_type, spacing=info.carrier_spacing),
        "dwell": dwell,
        "plan": _plan_json(plan=station),
        "hood": _hood_json(lift_type=geo.lift_type),
        "hang": CARRIER_HANG_M[geo.lift_type],
        "exit_towers": _towers(geo=geo, window=window, levels=info.levels),
        "exit_along": np.round(towers, ROPE_ALONG_DECIMALS).tolist(),
        "pylon_holds": [h.value for h in tower_holds(geo=geo, at=geo.pylon_s, levels=info.levels)],
        "exit_holds": [h.value for h in tower_holds(geo=geo, at=towers, levels=info.levels)],
        "boxes": np.round(np.asarray(geo.boxes), ROPE_ALONG_DECIMALS).tolist(),
        "clearance": LIFT_PARAMS[geo.lift_type].clearance,
    }


def _plan_json(*, plan: StationPlan) -> dict[str, float]:
    """A station's or a hood's plan as the simulator draws it over: behind and along the line, half across and up, m.

    Args:
        plan: The plan.
    """
    return {"back": plan.back, "front": plan.front, "half": plan.half, "top": plan.top}


def _hood_json(*, lift_type: LiftType) -> dict[str, float] | None:
    """The plan of the hood a lift's carriers detach under in its stations, which the simulator draws; none without one.

    Args:
        lift_type: The lift's type.
    """
    detaches = lift_type in DETACHABLE
    if detaches:
        return _plan_json(plan=HOOD_PLAN[lift_type])
    elif not detaches:
        return None
    else:
        assert_never(detaches)


def _rope_points(*, s: F64) -> F64:
    """Where a rope is sampled: every cable vertex and, between two, evenly spaced points at most the rope step apart.

    A stretch longer than the step holds points at least half the step apart, so no point lies near a vertex and no
    segment has no length.

    Args:
        s: The cable vertices' distances from the bottom station, ascending, m.
    """
    gaps = np.diff(s)
    parts = np.maximum(np.ceil(gaps / ROPE_STEP_M).astype(np.intp), 1)
    piece = np.repeat(np.arange(gaps.size, dtype=np.intp), parts - 1)
    inner = s[:-1][piece] + gaps[piece] * (ranks(counts=parts - 1) + 1) / parts[piece]
    return np.unique(np.concatenate((s, inner)))


def _on_platforms(*, geo: LiftGeometry, at: F64, terrain: F64, levels: tuple[float, float]) -> F64:
    """The ground under a lift's line: its terrain, and inside each station's plan that platform's level, m.

    Args:
        geo: The built lift.
        at: Horizontal distances from the bottom station, m, the ends among them.
        terrain: The terrain at them, m.
        levels: Its bottom and top platform's level, m.
    """
    front = STATION_PLAN[geo.lift_type].front
    out = terrain.copy()
    out[at <= front] = levels[0]
    out[at >= geo.length - front] = levels[1]
    return out


def _towers(*, geo: LiftGeometry, window: DemWindow, levels: tuple[float, float]) -> list[list[float]]:
    """Each exit tower as [lon, lat, foot, head]: on its line, from the graded ground up to the level rope it holds.

    Where its station's rope leaves through a notch, the tower stands on the notch's floor wherever the cut digs.
    """
    towers = exit_towers(geo=geo)
    lon, lat = np.interp(towers, geo.along, geo.cable[:, 0]), np.interp(towers, geo.along, geo.cable[:, 1])
    terrain = elevation(window=window, lon=lon, lat=lat)
    head = rope_heights(geo=geo, at=towers, levels=levels)
    notch = STATION_PLAN[geo.lift_type].notch
    if notch:
        foot = np.minimum(terrain, head - LIFT_PARAMS[geo.lift_type].station_height)
    elif not notch:
        foot = terrain
    else:
        assert_never(notch)
    rows: list[list[float]] = np.column_stack(
        (
            np.round(np.column_stack((lon, lat)), ROPE_LONLAT_DECIMALS),
            np.round(np.column_stack((foot, head)), ROPE_Z_DECIMALS),
        )
    ).tolist()
    return rows


def _dwell(*, info: LiftInfo) -> float | None:
    """How long a shuttle's cabin stands in each station: the tram's design dwell; None for circulating carriers."""
    spacing = info.carrier_spacing
    if spacing is None:
        return TRAM_DWELL_S
    elif isinstance(spacing, float):
        return None
    else:
        assert_never(spacing)


def _tuck_drag(*, rules: Rules) -> float:
    """A tucked skier's drag decay per metre, fitted to the owner's top speeds at the typical grades of the classes.

    At the top speed g (sin θ - μ cos θ) = β v² / 2; the typical grade is the class target, red or black their mean, and
    the geometric mean of the two β fits both top speeds alike in log speed.
    """
    steep = (rules.runs[RunClass.RED].target + rules.runs[RunClass.BLACK].target) / 2.0
    tops = ((rules.runs[RunClass.BLUE].target, TUCK_TOP_BLUE_KMH), (steep, TUCK_TOP_RED_BLACK_KMH))
    angles = [(math.atan(grade / PERCENT), top / KMH_PER_M_S) for grade, top in tops]
    needs = [2.0 * GRAVITY_M_S2 * (math.sin(a) - GLIDE_FRICTION * math.cos(a)) / v**2 for a, v in angles]
    return math.exp(sum(math.log(b) for b in needs) / len(needs))


def _glide(*, rules: Rules) -> dict[str, float]:
    """The constants the guest skis the terrain by: the glide model's, a tuck's drag and the speed it poles up to.

    On level ground a guest poles along at a surface lift's line speed, the slowest lift's, and never faster.
    """
    return {
        "gravity": GRAVITY_M_S2,
        "friction": GLIDE_FRICTION,
        "drag": DRAG_PER_M,
        "tuck": _tuck_drag(rules=rules),
        "push": LINE_SPEED_M_S[LiftType.SURFACE_LIFT],
    }


def ski_signs(
    *,
    model: Model,
    derived: Derived,
    land: tuple[DemWindow, Sequence[tuple[Cell, NDArray[np.bool_]]]],
    rules: Rules,
    progress: Progress,
) -> dict[str, object]:
    """Per graph node that a guest leaves, its position and its ways, and a sign at every fork whose choice matters.

    The signs report their progress fork by fork and then one step per further part, so the loading bar moves.

    Args:
        model: The design.
        derived: Its derivation.
        land: The loaded terrain, under the lifts' ropes, and the water mask of every landscape cell under it, rows
            north to south.
        rules: The learned parameters, for the glide and the merge distance.
        progress: Receives the signs' progress.

    Returns:
        {"nodes": {node id: {"at": [lon, lat, z], "ways": [{kind, id, to, coords, width}], "against": [way]}}, the ways
        the design allows out of each node and, at the top of every lift it rides up only, that lift's ride down,
        "signs": {node id: {"at": [lon, lat, z], "heading": degrees, "left": side, "right": side}}, each side
        {"lifts": [lift id], "runs": [slope id]},
        "ropes": {lift id: {"cable": [[lon, lat, z]], "along": [m], "ground": [m], "persons": per carrier,
        "speed": m/s, "station_speed": m/s, "speed_change": [from, to] m from each station's line end, where a
        carrier changes uniformly between the two, from a hood's round pillar to its front, "headway": s between two
        circulating carriers, which leave its bottom station that often and so run its carrier spacing apart along
        the rope, None for a shuttle, "dwell": s, None for circulating,
        "plan": {"back", "front", "half", "top"} m, "hood": the plan of the hood its carriers detach under, None
        without one, "hang": m its carriers hang below the rope,
        "exit_towers": [[lon, lat, foot, head]] of a level rope's exit towers, "exit_along": [m],
        "pylon_holds", "exit_holds": ["support" | "compression" | "combined"] per line pylon and exit tower,
        "boxes": [bottom, top] how far each station's protected box reaches along the line, m,
        "clearance": h_min of its type, m}},
        "glide": {"gravity": m/s², "friction", "drag": 1/m, "tuck": 1/m, "push": m/s},
        "board_m": m}, how near a station in plan the guest boards there: the learned merge distance, within which a
        place is the station's own,
        "earthwork": [{"kind": "track" | "slope" | "portal_platform" | "bottom_platform" | "top_platform" | "notch",
        "id": slope or lift id, "rows": graded rows}], the graded surface of every surface lift's track, of every
        slope, of the level platform before every tunnel portal, of every station's platform and of the cut its rope
        leaves a station through, the tracks first,
        "lakes": [{"level": m, "water": [[lon, lat, ...]], "edge": [[lon, lat, ...]]}], every lake on the terrain, its
        water ending where the terrain ends: its level at its lowest shore there, its water as fans of triangles from
        their first point and its shore's polylines, both off every track, every slope's belt and every portal's and
        station's platform,
        "markers": {slope id: {"left": [[from, to]], "right": [[from, to]]}}, the stretches of each edge, looking
        downhill, off every other slope's belt and outside its tunnels, where its piste markers stand, m along its line,
        "tunnels": [{"slope": slope id, "portals": [[lon, lat, z]] entry and exit, "headings": [degrees] out of each
        portal, "length": m}], every tunnel a slope passes through, each portal at the run's vertex beside it at the
        level of the platform it stands on and facing along the run away from the tunnel, along that platform.
    """
    g = derived.graph
    leaving = _leaving(model=model, derived=derived)
    at = ll(a=np.column_stack((g.lonlat, g.z)))
    window, masks = land
    forks = _forks(graph=g)
    later: tuple[Callable[[], dict[str, object]], ...] = (
        lambda: {
            "ropes": {
                lift_id: _rope(info=info, window=window, dwell=_dwell(info=info))
                for lift_id, info in derived.lifts.items()
            }
        },
        lambda: _ground(model=model, derived=derived, window=window, rules=rules, masks=masks),
        lambda: {"markers": _markers(model=model, derived=derived, rules=rules)},
        lambda: {"tunnels": _tunnels(model=model, derived=derived, rules=rules)},
    )
    steps = _Steps(progress=progress, total=len(forks) + len(later), done=0)
    signs: dict[str, object] = {
        "nodes": {name: {"at": at[g.index(node_id=name)], **out.json()} for name, out in leaving.items()},
        "signs": _signs(model=model, derived=derived, hubs=rules.hubs, forks=forks, steps=steps),
        "glide": _glide(rules=rules),
        "board_m": rules.hubs.merge_m,
    }
    for part in later:
        signs |= part()
        steps.advance()
    return signs


@dataclass
class _Steps:
    """The signs' progress: one step per fork whose sign stands, then one per further part of the signs.

    Attributes:
        progress: Receives each step.
        total: Every step, at least one per further part.
        done: The steps done so far.
    """

    progress: Progress
    total: int
    done: int

    def advance(self) -> None:
        """Count one more step done."""
        self.done += 1
        self.progress.advance(stage=Stage.SIGNS, done=self.done, total=self.total)


def _piece(*, kind: str, piece_id: str, rows: F64) -> dict[str, object]:
    """One graded piece as the protocol sends it: its kind, its object and its rows, to a centimetre."""
    out = np.round(rows, ROPE_LONLAT_DECIMALS)
    out[..., 2] = np.round(rows[..., 2], ROPE_Z_DECIMALS)
    listed: list[object] = out.tolist()
    return {"kind": kind, "id": piece_id, "rows": listed}


def _ground(
    *, model: Model, derived: Derived, window: DemWindow, rules: Rules, masks: Sequence[tuple[Cell, NDArray[np.bool_]]]
) -> dict[str, object]:
    """The graded ground: every slope's and station's earthwork, and every lake, whose water gives way to its belts."""
    earthwork = _earthwork(model=model, derived=derived, window=window, rules=rules)
    return {"earthwork": earthwork, "lakes": lakes_json(lakes=trace(masks=masks, window=window), earthwork=earthwork)}


def _earthwork(*, model: Model, derived: Derived, window: DemWindow, rules: Rules) -> list[dict[str, object]]:
    """The graded surface of every surface lift's track, of every slope and portal platform, then of every station.

    A track is graded first, so every slope that crosses it overrides it. Every slope lies on loaded terrain, so a
    slope vertex on unknown terrain is a broken contract.

    Raises:
        ContractError: Where the terrain under a slope's vertex is not loaded.
    """
    unknown = [
        sid
        for sid, slope in model.slopes.items()
        if not np.all(np.isfinite(elevation(window=window, lon=slope.coords[:, 0], lat=slope.coords[:, 1])))
    ]
    if unknown:
        msg = f"the terrain under slopes {unknown} is not loaded"
        raise ContractError(msg)
    elif not unknown:
        graded = graded_design(
            model=model,
            lifts=StoodLifts(
                geos={lift_id: info.geo for lift_id, info in derived.lifts.items()},
                levels={lift_id: info.levels for lift_id, info in derived.lifts.items()},
            ),
            slopes=SlopeGrading(
                widths={sid: info.width for sid, info in derived.slopes.items()},
                tunnels={sid: info.tunnels for sid, info in derived.slopes.items()},
            ),
            on=(window, rules),
            memo=new_graded_memo(),
        )
        return _pieces(graded=graded, derived=derived, on=(window, rules.calibration.learn_gradient_m))
    else:
        msg = f"unreachable: the terrain under slopes {unknown} is loaded or not"
        raise ValueError(msg)


def _pieces(*, graded: Graded, derived: Derived, on: tuple[DemWindow, float]) -> list[dict[str, object]]:
    """The graded pieces as the protocol sends them, each station's platform followed by its rope's notch, if any.

    Args:
        graded: The design's graded pieces.
        derived: Its derivation, for each lift's rope and platform levels.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    pieces = [_piece(kind="track", piece_id=lift_id, rows=rows) for lift_id, rows in graded.tracks.items()]
    for sid, slope in graded.slopes.items():
        pieces.extend(_piece(kind="slope", piece_id=sid, rows=belt) for belt in slope.belts)
        pieces.extend(_piece(kind="portal_platform", piece_id=sid, rows=portal) for portal in slope.portals)
    for (lift_id, top), platform in graded.platforms.items():
        pieces.append(_piece(kind=_PLATFORM_KIND[top], piece_id=lift_id, rows=platform))
        pieces.extend(
            _piece(kind="notch", piece_id=lift_id, rows=notch)
            for notch in _notches(info=derived.lifts[lift_id], top=top, on=on)
        )
    return pieces


def platform_levels(*, model: Model, derived: Derived) -> dict[tuple[str, bool], float]:
    """The level of every station's platform by its node and whether it is a top station, m."""
    return node_levels(model=model, levels={lift_id: info.levels for lift_id, info in derived.lifts.items()})


def _notches(*, info: LiftInfo, top: bool, on: tuple[DemWindow, float]) -> list[F64]:
    """The notch a station's rope leaves it through, where its plan has one: none for every other station.

    The rope runs level through the station over its platform and leaves it down or up its line through the notch, so
    the platform never sinks into a pit under a rope falling away from a top station.

    Args:
        info: The lift's derived facts.
        top: Whether the station is the top one.
        on: The loaded terrain and the distance between two samples of a bank, m.
    """
    geo = info.geo
    notch = STATION_PLAN[geo.lift_type].notch
    if notch:
        window, step = on
        return [_notch(geo=geo, top=top, levels=info.levels, window=window, step=step)]
    elif not notch:
        return []
    else:
        assert_never(notch)


# The earthwork kind of a bottom and a top station's platform; the drawing lays the platforms over the slopes.
_PLATFORM_KIND: dict[bool, str] = {False: "bottom_platform", True: "top_platform"}


def _notch(*, geo: LiftGeometry, top: bool, levels: tuple[float, float], window: DemWindow, step: float) -> F64:
    """The graded rows of the cut a rope leaves its station through: a floor the station height under the rope.

    It runs from the station to the end of its box, where the rope first keeps the clearance, at most half the line,
    as wide as the platform, and only digs, so the rope never runs below the ground it rises out of the station over.

    Args:
        geo: The lift.
        top: Whether the station is the top one.
        levels: Its bottom and top platform's level, m.
        window: The loaded terrain.
        step: The distance between two samples of a bank, m.
    """
    s0, inward, _ = station_end(geo=geo, top=top)
    # The cut reaches to the end of the station's protected box, its floor the station height under the rope.
    reach = min(geo.boxes[int(top)], geo.length / HALVES)
    at = s0 + inward * np.linspace(0.0, reach, math.ceil(reach / ROPE_STEP_M) + 1)
    floor = rope_heights(geo=geo, at=at, levels=levels) - LIFT_PARAMS[geo.lift_type].station_height
    line = np.column_stack([np.interp(at, geo.along, geo.cable[:, k]) for k in (0, 1)] + [floor])
    return graded_rows(
        line=line,
        half=np.full(at.size, STATION_PLAN[geo.lift_type].half),
        fills=False,
        end_banks=(True, True),
        on=(window, step),
    )


@dataclass(frozen=True)
class _Way:
    """One way out of a node: its edge kind, slope or lift id, end node, line and piste widths."""

    kind: EdgeKind
    id: str
    to: str
    coords: list[list[float]]
    width: list[float]  # the piste width at each point, 0 on a ride

    def json(self) -> dict[str, object]:
        """The way as the protocol sends it."""
        return {"kind": self.kind.value, "id": self.id, "to": self.to, "coords": self.coords, "width": self.width}


@dataclass(frozen=True)
class _Leaving:
    """The ways a guest leaves a node by: those the design allows, and the rides down of lifts it rides up only."""

    ways: list[_Way]
    against: list[_Way]

    def json(self) -> dict[str, object]:
        """Both lists as the protocol sends them."""
        return {"ways": [w.json() for w in self.ways], "against": [w.json() for w in self.against]}


def _leaving(*, model: Model, derived: Derived) -> dict[str, _Leaving]:
    """Per node a guest leaves, the ways the design allows out of it and the rides down apart that leave it.

    A guest may ride any lift down, so the top of every lift the design rides up only offers its ride down apart.
    """
    g = derived.graph
    leaving: dict[str, _Leaving] = {}
    for e in np.flatnonzero(g.of_kind(kinds=_GUEST)).tolist():
        coords = edge_line(model=model, derived=derived, edge=e)
        way = _Way(
            kind=g.edge_kind[e],
            id=g.edge_entity[e],
            to=g.node_ids[g.edge_v.item(e)],
            coords=coords,
            width=_widths(model=model, derived=derived, edge=e, n=len(coords)),
        )
        leaving.setdefault(g.node_ids[g.edge_u.item(e)], _Leaving(ways=[], against=[])).ways.append(way)
    for lift in (x for x in model.lifts.values() if not x.rides_down):
        coords = _down_line(derived=derived, lift_id=lift.id)
        down = _Way(kind=EdgeKind.LIFT_DOWN, id=lift.id, to=lift.bottom, coords=coords, width=[0.0] * len(coords))
        leaving.setdefault(lift.top, _Leaving(ways=[], against=[])).against.append(down)
    return leaving


@dataclass(frozen=True)
class _Reach:
    """What a sign reads of the network: the edges skied or walked, and per boarding edge its station and lift.

    Attributes:
        ground: Per graph edge whether a skier takes it on skis or on foot, a slope or a walk.
        stations: The node each boarding edge leaves, where the guest boards.
        lifts: The lift id of each boarding edge.
        titles: The lift name of each boarding edge.
    """

    ground: NDArray[np.bool_]
    stations: NDArray[np.int64]
    lifts: list[str]
    titles: list[str]


def _reach_of(*, derived: Derived) -> _Reach:
    """What the signs read of the network: the boardings the design allows and the edges skied or walked.

    A lift's boardings are its bottom and, for a lift that also rides down, its top.
    """
    g = derived.graph
    boards = np.flatnonzero(g.of_kind(kinds=RIDES))
    names = [g.edge_entity[x] for x in boards]
    return _Reach(
        ground=g.of_kind(kinds=GROUND),
        stations=g.edge_u[boards],
        lifts=names,
        titles=[derived.lifts[x].name for x in names],
    )


@dataclass(frozen=True)
class _Branch:
    """A slope leaving a junction, from the junction on to the slope's end, in the frame of the design's nodes.

    Attributes:
        edge: Its graph edge out of the junction.
        xy: Its points, m.
        z: Their heights, m.
        arc: Their distances along it from the junction, m.
        width: The piste width at each, m.
    """

    edge: int
    xy: F64
    z: F64
    arc: F64
    width: F64


@dataclass(frozen=True)
class _Fork:
    """Where a junction's sign stands and faces.

    Attributes:
        at: Its foot, [x, y, z] in the frame of the design's nodes, m.
        heading: The direction it faces, degrees from north.
        width: The wider of its two pistes' widths there, m.
    """

    at: F64
    heading: float
    width: float


@dataclass(frozen=True)
class _Belts:
    """Every slope's belt as the segments of its centre line, in the frame of the design's nodes.

    Attributes:
        start: Each segment's start, (n, 2), m.
        step: Its run from its start to its end, (n, 2), m.
        half: Its belt's half width at its start and at its end, (n, 2), m; between them it runs linearly.
        box: Its box with its belt, [west, south, east, north], (n, 4), m.
        owner: The slope each segment belongs to, its index in the design's order, (n,).
    """

    start: F64
    step: F64
    half: F64
    box: F64
    owner: NDArray[np.int64]


def _belts(*, model: Model, derived: Derived, frame: LocalFrame) -> _Belts:
    """Every slope's belt at the width the planner derives for it, as segments of its line."""
    lines = [(frame.xy_of(lonlat=s.coords), derived.slopes[sid].width) for sid, s in model.slopes.items()]
    start = np.concatenate([np.zeros((0, 2))] + [xy[:-1] for xy, _w in lines])
    step = np.concatenate([np.zeros((0, 2))] + [np.diff(xy, axis=0) for xy, _w in lines])
    half = np.concatenate([np.zeros((0, 2))] + [np.column_stack((w[:-1], w[1:])) / HALVES for _xy, w in lines])
    owner = np.concatenate(
        [np.zeros(0, dtype=np.int64)] + [np.full(len(xy) - 1, k) for k, (xy, _w) in enumerate(lines)]
    )
    low = np.minimum(start, start + step) - half.max(axis=1)[:, None]
    high = np.maximum(start, start + step) + half.max(axis=1)[:, None]
    return _Belts(start=start, step=step, half=half, box=np.column_stack((low, high)), owner=owner)


def _belts_where(*, belts: _Belts, keep: NDArray[np.bool_]) -> _Belts:
    """The segments of the belts that are kept."""
    return _Belts(
        start=belts.start[keep],
        step=belts.step[keep],
        half=belts.half[keep],
        box=belts.box[keep],
        owner=belts.owner[keep],
    )


def _rock_at(*, at: F64, arc: F64, under: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Whether each place along a line lies in a tunnel: between the vertices either side of a run inside one."""
    first, last = runs_of(flags=under)
    lo = arc[np.maximum(first - 1, 0)]
    hi = arc[np.minimum(last + 1, len(arc) - 1)]
    return np.asarray(np.any((at[:, None] > lo[None, :]) & (at[:, None] < hi[None, :]), axis=1))


def _tunnels(*, model: Model, derived: Derived, rules: Rules) -> list[dict[str, object]]:
    """Every tunnel a slope passes through: at each portal the run's vertex beside it, facing along the run away.

    Each entry also holds the tunnel's length. Regression: the portals stood at the tunnel's mapped ends, facing along
    its axis, so a guest passing through came out on the run's line but skied straight on off its belt where the run
    turns; it now arrives on the first vertex of the run's graded surface past the portal, facing down the run, or up
    it at the entry. Each portal stands at the level of its platform, the run's height there flush with its stations.
    """
    levels = platform_levels(model=model, derived=derived)
    out: list[dict[str, object]] = []
    for sid, info in derived.slopes.items():
        slope = model.slopes[sid]
        line = flush_line(slope=slope, levels=levels)
        xy = frame_for(lonlat=line[:, :2]).xy_of(lonlat=line[:, :2])
        out.extend(
            {
                "slope": sid,
                "portals": ll(a=line[[portal.vertex for portal in pair]]),
                "headings": [_away(xy=xy, portal=portal) for portal in pair],
                "length": round(t.length),
            }
            for t, pair in zip(
                info.tunnels, tunnel_portals(slope=slope, tunnels=info.tunnels, rules=rules), strict=True
            )
        )
    return out


def _away(*, xy: F64, portal: Portal) -> float:
    """The heading out of a tunnel at its portal along the line's segment out of it, the platform's axis, degrees."""
    return round(math.degrees(_heading(xy=xy[list(outward(n=len(xy), portal=portal))])), 1)


def _markers(*, model: Model, derived: Derived, rules: Rules) -> dict[str, dict[str, list[list[float]]]]:
    """Per slope the stretches of its left and right edge, looking downhill, that lie on no other slope's belt.

    Owner rule: a piste marker stands at the edges of the groomed area only, so where slopes merge or run side by side
    the merged piste carries markers at its own outer edges and never inside. Each edge is judged every MARKER_STEP_M
    along its slope, at the half width the planner derives there, against the belt of every other slope.

    Returns:
        {slope id: {"left": [[from, to]], "right": [[from, to]]}}, each stretch in metres along the slope's line.
    """
    frame = frame_for(lonlat=derived.graph.lonlat)
    belts = _belts(model=model, derived=derived, frame=frame)
    return {
        sid: _edge_stretches(
            slope=slope,
            width=derived.slopes[sid].width,
            frame=frame,
            others=_belts_where(belts=belts, keep=belts.owner != k),
            under=under_rock(slope=slope, tunnels=derived.slopes[sid].tunnels, rules=rules),
        )
        for k, (sid, slope) in enumerate(model.slopes.items())
    }


def _edge_stretches(
    *, slope: Slope, width: F64, frame: LocalFrame, others: _Belts, under: NDArray[np.bool_]
) -> dict[str, list[list[float]]]:
    """The stretches of a slope's two edges off the other slopes' belts and out of its tunnels, along its line.

    Args:
        slope: The slope.
        width: Its piste width at each vertex, m.
        frame: The frame of the design's nodes, the belts' own.
        others: The belt of every other slope.
        under: Per vertex, whether it lies inside a tunnel.
    """
    arc = slope_arc(slope=slope)
    # Every vertex is judged on both its segments too, as the edge swings round it at a bend.
    steps = np.linspace(0.0, arc.item(-1), math.ceil(arc.item(-1) / MARKER_STEP_M) + 1)
    at = np.unique(np.concatenate((steps, arc, np.maximum(arc[1:] - MARKER_BEND_M, 0.0))))
    xy = frame.xy_of(lonlat=slope.coords[:, :2])
    centre = points_at(xy=xy, arc=arc, at=at)
    segment = np.clip(np.searchsorted(arc, at, side="right") - 1, 0, len(arc) - 2)
    ahead = xy[segment + 1] - xy[segment]
    # A quarter turn to the right of the line, looking downhill: east by its north and south by its east.
    right = np.column_stack((ahead[:, 1], -ahead[:, 0])) / np.hypot(ahead[:, 0], ahead[:, 1])[:, None]
    half = (np.interp(at, arc, width) / HALVES)[:, None]
    open_air = ~_rock_at(at=at, arc=arc, under=under)
    return {
        side: _stretches(at=at, free=open_air & _off_others(points=centre + sense * half * right, others=others))
        for side, sense in (("left", -1.0), ("right", 1.0))
    }


def _off_others(*, points: F64, others: _Belts) -> NDArray[np.bool_]:
    """Whether each point lies off every belt of the others, judged MARKER_CHUNK places at a time."""
    near = _belts_where(belts=others, keep=_reaches(box=others.box, points=points))
    chunks = np.array_split(points, max(1, math.ceil(len(points) / MARKER_CHUNK)))
    return np.concatenate([_off_belts(points=chunk, belts=near) for chunk in chunks])


def _reaches(*, box: F64, points: F64) -> NDArray[np.bool_]:
    """Whether each belt segment's box reaches the box of the points."""
    low, high = points.min(axis=0), points.max(axis=0)
    return np.asarray((box[:, 0] <= high[0]) & (box[:, 2] >= low[0]) & (box[:, 1] <= high[1]) & (box[:, 3] >= low[1]))


def _stretches(*, at: F64, free: NDArray[np.bool_]) -> list[list[float]]:
    """The runs of free places along a line as [from, to], from the first free place of each run to its last, m.

    A run shorter than the judging step is no stretch: where a sharp bend swings the edge across another belt, it is a
    sliver of it.
    """
    first, last = runs_of(flags=free)
    runs = at[last] - at[first] >= MARKER_STEP_M
    rows: list[list[float]] = np.round(np.column_stack((at[first[runs]], at[last[runs]])), ROPE_ALONG_DECIMALS).tolist()
    return rows


def _off_belts(*, points: F64, belts: _Belts) -> NDArray[np.bool_]:
    """Whether each point lies off every slope's belt: farther from each segment than its half width there.

    Only the segments whose belt's box reaches the points' box are measured.

    Args:
        points: The points, (n, 2), m, at least one.
        belts: Every slope's belt.
    """
    near = _reaches(box=belts.box, points=points)
    start, step, half = belts.start[near], belts.step[near], belts.half[near]
    rel = points[:, None, :] - start[None]
    length2 = np.einsum("sc,sc->s", step, step)
    t = np.clip(
        np.divide(np.einsum("psc,sc->ps", rel, step), length2, out=np.zeros(rel.shape[:2]), where=length2 > 0.0),
        0.0,
        1.0,
    )
    gap = np.hypot(*np.moveaxis(rel - t[..., None] * step, -1, 0))
    there = half[None, :, 0] + t * (half[None, :, 1] - half[None, :, 0])
    return np.asarray(np.all(gap > there, axis=1))


@dataclass(frozen=True)
class _Sign:
    """A junction's sign: its fork, its sides, the slope edges its top boards name and how many slopes leave it."""

    fork: _Fork
    left: dict[str, list[str]]
    right: dict[str, list[str]]
    ways: tuple[int, int]
    runs: int


def _forks(*, graph: SkiGraph) -> dict[int, list[int]]:
    """The slope edges leaving every node where slopes leave towards different nodes, by node index."""
    leaving: dict[int, list[int]] = {}
    for e in np.flatnonzero(graph.of_kind(kinds=(EdgeKind.SLOPE,))).tolist():
        leaving.setdefault(graph.edge_u.item(e), []).append(e)
    return {u: edges for u, edges in leaving.items() if len({graph.edge_v.item(e) for e in edges}) > 1}


def _signs(
    *, model: Model, derived: Derived, hubs: HubRules, forks: dict[int, list[int]], steps: _Steps
) -> dict[str, object]:
    """Every junction's sign, one per fork: where slopes leave a node towards different nodes, in the fork they part.

    Owner rule (Ischgl): a sign stands at every fork whose choice matters and at no other (*signposts*). Junctions
    mapped close together part at the same fork, which keeps the sign of the junction with more slopes; no sign stands
    on any slope's belt or in a station's plan, so a fork whose branches never part off every belt has its sign at the
    nearest such place beside the pistes. Each faces the skiers who arrive at its fork.

    Args:
        model: The design.
        derived: Its derivation.
        hubs: The learned merge, link and walk distances a fork's choice is judged by.
        forks: The slope edges leaving every fork, by node index.
        steps: Counts one step per fork judged.

    Returns:
        {node id: {"at": [lon, lat, z], "heading": degrees, "left": side, "right": side}}, each side {"lifts": [lift
        id], "runs": [slope id]}.
    """
    g = derived.graph
    frame = frame_for(lonlat=g.lonlat)
    stations = _station_plans(derived=derived, frame=frame)
    belts = _belts(model=model, derived=derived, frame=frame)
    runs = _runs(graph=g)
    reach = _reach_of(derived=derived)
    ground = ground_of(derived=derived, frame=frame)
    signs: dict[str, _Sign] = {}
    for u, edges in forks.items():
        sign = _sign(
            branches=[_branch(model=model, derived=derived, edge=e, on=(runs, frame)) for e in edges],
            graph=g,
            reach=reach,
            clear=_Clear(belts=belts, stations=stations),
        )
        choice = Choice(junction=u, ways=sign.ways, lifts=(sign.left["lifts"], sign.right["lifts"]))
        signs |= {name: sign for name in [g.node_ids[u]] if matters(choice=choice, ground=ground, hubs=hubs)}
        steps.advance()
    return {
        node: {
            "at": [
                *np.round(frame.lonlat_of(xy=sign.fork.at[None, :2])[0], ROPE_LONLAT_DECIMALS).tolist(),
                round(sign.fork.at.item(2), ROPE_Z_DECIMALS),
            ],
            "heading": round(
                arrival_heading(
                    model=model,
                    derived=derived,
                    junction=g.index(node_id=node),
                    frame=frame,
                    fallback=sign.fork.heading,
                ),
                ROPE_Z_DECIMALS,
            ),
            "left": sign.left,
            "right": sign.right,
        }
        for node, sign in _one_per_fork(signs=signs).items()
    }


def _one_per_fork(*, signs: dict[str, _Sign]) -> dict[str, _Sign]:
    """The signs left where a sign whose foot lies on the snow of a sign of more slopes, within its piste width, goes.

    Args:
        signs: Every junction's sign by node id, in node order, which breaks ties.
    """
    kept: dict[str, _Sign] = {}
    for node in sorted(signs, key=lambda n: -signs[n].runs):
        foot = signs[node].fork.at[:2]
        apart = [math.dist(foot, k.fork.at[:2]) > k.fork.width for k in kept.values()]
        kept |= {n: signs[n] for n in [node] if all(apart)}
    return {node: kept[node] for node in signs if node in kept}


def _station_plans(*, derived: Derived, frame: LocalFrame) -> F64:
    """The four corners of every station's plan, (stations, 4, 2) in a frame, m."""
    plans = [np.zeros((0, 4, 2))]
    plans.extend(
        station_plan(geo=info.geo, top=top, frame=frame)[None]
        for info in derived.lifts.values()
        for top in (False, True)
    )
    return np.concatenate(plans)


@dataclass(frozen=True)
class _Runs:
    """The slope network a branch runs on: the node each slope ends at, and the slope edges leaving each node.

    Attributes:
        ends: The graph node at each slope's end, by slope id.
        leaving: The slope edges out of each graph node, by node index.
    """

    ends: dict[str, int]
    leaving: dict[int, list[int]]


def _runs(*, graph: SkiGraph) -> _Runs:
    """Where every slope ends and which slope edges leave every node."""
    slopes: list[int] = np.flatnonzero(graph.of_kind(kinds=(EdgeKind.SLOPE,))).tolist()
    last: dict[str, int] = {}
    for e in sorted(slopes, key=graph.edge_s1.item):
        last[graph.edge_entity[e]] = e
    leaving: dict[int, list[int]] = {u: [] for u in range(graph.n_nodes)}
    for e in slopes:
        leaving[graph.edge_u.item(e)].append(e)
    return _Runs(ends={sid: graph.edge_v.item(e) for sid, e in last.items()}, leaving=leaving)


def _rest(*, model: Model, derived: Derived, edge: int) -> tuple[F64, F64]:
    """A slope's line from a slope edge's start on to the slope's end, [lon, lat, z], and its piste width there."""
    g = derived.graph
    sid = g.edge_entity[edge]
    slope = model.slopes[sid]
    cum = slope_arc(slope=slope)
    s0 = g.edge_s0.item(edge)
    at = np.concatenate(([s0], cum[cum > s0]))
    return points_at(xy=slope.coords, arc=cum, at=at), np.interp(at, cum, derived.slopes[sid].width)


def _heading(*, xy: F64) -> float:
    """The direction a line's first segment points in, radians from north."""
    east, north = xy[1] - xy[0]
    return math.atan2(east, north)


def _onward(*, model: Model, derived: Derived, chain: list[int], on: tuple[_Runs, LocalFrame]) -> list[int]:
    """The straightest slope edge on from the end of a chain's last slope that is not in the chain yet, none at the end.

    Args:
        model: The design.
        derived: Its derivation.
        chain: The slope edges so far, from the junction on.
        on: The slope network and the frame of the design's nodes.
    """
    g = derived.graph
    runs, frame = on
    seen = {g.edge_entity[e] for e in chain}
    end = runs.ends[g.edge_entity[chain[-1]]]
    tail = frame.xy_of(lonlat=_rest(model=model, derived=derived, edge=chain[-1])[0][-2:])
    candidates = [e for e in runs.leaving[end] if g.edge_entity[e] not in seen]
    turns = [
        abs(
            (
                _heading(xy=frame.xy_of(lonlat=_rest(model=model, derived=derived, edge=e)[0][:2]))
                - _heading(xy=tail)
                + math.pi
            )
            % (2.0 * math.pi)
            - math.pi
        )
        for e in candidates
    ]
    return [candidates[k] for k in np.argsort(turns, kind="stable")[:1].tolist()]


def _chain(*, model: Model, derived: Derived, chain: list[int], on: tuple[_Runs, LocalFrame]) -> list[int]:
    """A branch's slope edges: its own, then from each slope's end the straightest slope on, until none leads on."""
    onward = _onward(model=model, derived=derived, chain=chain, on=on)
    leads_on = bool(onward)
    if leads_on:
        return _chain(model=model, derived=derived, chain=[*chain, *onward], on=on)
    elif not leads_on:
        return chain
    else:
        assert_never(leads_on)


def _branch(*, model: Model, derived: Derived, edge: int, on: tuple[_Runs, LocalFrame]) -> _Branch:
    """A slope's line from a junction's way out on to the slope's end, with its piste width.

    From the slope's end it runs on along the straightest slope that leads on, and on from that one's end, so a fork
    whose runs part only beyond the end of the slope they leave the junction on still finds where they part.
    """
    parts = [
        _rest(model=model, derived=derived, edge=e) for e in _chain(model=model, derived=derived, chain=[edge], on=on)
    ]
    points = np.concatenate([parts[0][0], *(pts[1:] for pts, _w in parts[1:])])
    width = np.concatenate([parts[0][1], *(w[1:] for _pts, w in parts[1:])])
    xy = on[1].xy_of(lonlat=points)
    return _Branch(edge=edge, xy=xy, z=points[:, 2], arc=cumulative_length(xy=xy), width=width)


@dataclass(frozen=True)
class _Clear:
    """What a sign's foot stays off: every slope's belt and every station's plan, (stations, 4, 2), m."""

    belts: _Belts
    stations: F64


def _sign(*, branches: list[_Branch], graph: SkiGraph, reach: _Reach, clear: _Clear) -> _Sign:
    """A junction's sign where its two sides part off every piste and every station, else beside the pistes.

    A skier facing the branches looks against the widest gap between their directions; the branches, left to right,
    split into a left and a right side at the widest gap between neighbours that lead on to different nodes, as
    slopes leading on to the same node still run together, and the sign stands where the sides' innermost branches
    first lie apart, clear of every piste.

    Args:
        branches: The slopes leaving the junction.
        graph: The ski graph.
        reach: The edges skied or walked and the boarding stations.
        clear: Every slope's belt and every station's plan, which the foot stays off.
    """
    turns = _turns(bearings=np.asarray([_bearing(branch=b) for b in branches]))
    across = np.argsort(turns, kind="stable").tolist()
    onto = np.asarray([graph.edge_v.item(branches[k].edge) for k in across])
    gaps = np.where(onto[1:] != onto[:-1], np.diff(turns[across]), -np.inf)
    split = int(np.argmax(gaps)) + 1
    left, right = [branches[k] for k in across[:split]], [branches[k] for k in across[split:]]
    return _Sign(
        fork=_fork(a=left[-1], b=right[0], off=clear),
        left=_side(branches=left, onto=left[-1], graph=graph, reach=reach),
        right=_side(branches=right, onto=right[0], graph=graph, reach=reach),
        ways=(left[-1].edge, right[0].edge),
        runs=len(branches),
    )


def _bearing(*, branch: _Branch) -> float:
    """The direction a branch leaves its junction in, degrees from north: towards its point one piste width along."""
    ahead = points_at(xy=branch.xy, arc=branch.arc, at=np.asarray([min(branch.width.item(0), branch.arc.item(-1))]))
    east, north = ahead[0] - branch.xy[0]
    return math.degrees(math.atan2(east, north))


def _turns(*, bearings: F64) -> F64:
    """How far each branch turns from a skier facing them all, degrees, negative to the left.

    The skier looks against the middle of the widest gap between the branches' directions, where it comes from.
    """
    ordered = np.sort(bearings)
    gaps = np.diff(np.append(ordered, ordered[0] + 360.0))
    widest = int(np.argmax(gaps))
    heading = ordered[widest] + gaps[widest] / 2.0 + 180.0
    return np.asarray((bearings - heading + 180.0) % 360.0 - 180.0)


def _fork(*, a: _Branch, b: _Branch, off: _Clear) -> _Fork:
    """Where the sign of two neighbouring branches stands: where they part, else beside the pistes.

    Owner rule (Ischgl): every fork has a sign; where the branches never part, as Alp Bella and Spatlaskopf, or the
    snow between them always lies on another slope, as under the Samnaun runs, it stands on no slope next to the
    junction.

    Args:
        a: The innermost branch of the left side.
        b: The innermost branch of the right side.
        off: Every slope's belt and every station's plan, which the foot stays off.
    """
    parted = _parted(a=a, b=b, off=off)
    parts = bool(parted)
    if parts:
        return parted[0]
    elif not parts:
        return _beside(a=a, b=b, off=off)
    else:
        assert_never(parts)


def _parted(*, a: _Branch, b: _Branch, off: _Clear) -> list[_Fork]:
    """Where two neighbouring branches first lie apart, off every slope's belt and every station.

    None where they never do. The sign stands in the middle of the snow between the two pistes' edges and faces the
    bisector of their directions there, so a skier reading it stands just before the split; nearer the junction the
    snow between them may still be another slope's, which the sign stays off too.

    Args:
        a: The innermost branch of the left side.
        b: The innermost branch of the right side.
        off: Every slope's belt and every station's plan, which the foot stays off.
    """
    s = np.arange(SIGN_STEP_M, min(a.arc.item(-1), b.arc.item(-1)), SIGN_STEP_M)
    pa, pb = points_at(xy=a.xy, arc=a.arc, at=s), points_at(xy=b.xy, arc=b.arc, at=s)
    wa, wb = np.interp(s, a.arc, a.width), np.interp(s, b.arc, b.width)
    apart = pb - pa
    gap = np.hypot(apart[:, 0], apart[:, 1])
    clear = gap - (wa + wb) / 2.0
    share = np.divide(wa + clear, 2.0 * gap, out=np.zeros_like(gap), where=gap > 0.0)
    foot = pa + apart * share[:, None]
    # Regression (Ischgl, Greitspitz): judged only against the junction's own runs, signs stood up to 19 m inside
    # another slope's belt; the places in the fork are judged against every belt a chunk at a time, nearest first.
    # Both judgements are per place, so a chunk after the first free place is never judged at all.
    apart_places = np.flatnonzero((clear > 0.0) & ~_in_plans(points=foot, plans=off.stations))
    chunks = np.array_split(apart_places, max(1, math.ceil(apart_places.size / SIGN_CHUNK)))
    forked = (chunk[_in_fork(a=a, b=b, feet=foot[chunk])] for chunk in chunks if chunk.size > 0)
    hits = (chunk[_off_belts(points=foot[chunk], belts=off.belts)][:1] for chunk in forked if chunk.size > 0)
    free = next((hit for hit in hits if hit.size > 0), np.zeros(0, dtype=np.intp))
    return [_facing(a=a, b=b, at=s.item(k), foot=foot[k]) for k in free.tolist()]


def _in_fork(*, a: _Branch, b: _Branch, feet: F64) -> NDArray[np.bool_]:
    """Whether each place lies in the fork: to the right of the left branch and to the left of the right one.

    Regression (Hochzeiger): where the two branches turn apart by more than half a turn, the line between their places
    at one distance runs behind the junction, and the sign stood there, on the left run's left; each branch judges a
    place by its nearest point and the branch's direction there.

    Args:
        a: The innermost branch of the left side.
        b: The innermost branch of the right side.
        feet: The places, (n, 2), m.
    """
    return np.asarray((_side_of(branch=a, points=feet) < 0.0) & (_side_of(branch=b, points=feet) > 0.0))


def _side_of(*, branch: _Branch, points: F64) -> F64:
    """Per point the cross product of the branch's direction at its nearest point with the way to the point there.

    Positive where the point lies to the branch's left, negative to its right.
    """
    _gap, arc = points_to_polyline(points_xy=points, line_xy=branch.xy)
    end = branch.arc.item(-1)
    ahead = points_at(xy=branch.xy, arc=branch.arc, at=np.minimum(arc + SIGN_STEP_M, end))
    back = points_at(xy=branch.xy, arc=branch.arc, at=np.maximum(arc - SIGN_STEP_M, 0.0))
    near = points_at(xy=branch.xy, arc=branch.arc, at=arc)
    step, out = ahead - back, points - near
    return np.asarray(step[:, 0] * out[:, 1] - step[:, 1] * out[:, 0])


def _facing(*, a: _Branch, b: _Branch, at: float, foot: F64) -> _Fork:
    """A sign at a foot between two branches, at their mean height, facing the bisector of their directions there.

    Args:
        a: The innermost branch of the left side.
        b: The innermost branch of the right side.
        at: The distance along both from the junction where the foot lies, m.
        foot: The foot, [x, y], m.
    """
    s = np.asarray([at - SIGN_STEP_M, at])
    ta, tb = (np.diff(points_at(xy=x.xy, arc=x.arc, at=s), axis=0)[0] for x in (a, b))
    east, north = ta / np.hypot(*ta) + tb / np.hypot(*tb)
    z = (np.interp(at, a.arc, a.z) + np.interp(at, b.arc, b.z)) / 2.0
    width = max(np.interp(at, a.arc, a.width), np.interp(at, b.arc, b.width))
    return _Fork(at=np.append(foot, z), heading=math.degrees(math.atan2(east, north)), width=float(width))


def _beside(*, a: _Branch, b: _Branch, off: _Clear) -> _Fork:
    """The sign of two branches that never part off every belt: at the nearest place to their junction on no slope.

    Places are sought on rings round the junction SIGN_STEP_M apart, each ring's places as far apart from the bisector
    of the branches' directions out both ways, so of equally near places the one most in the fork stands. Regression
    (Hochzeiger): where both pistes cover the fork near the junction, the nearest free place lay behind it, on the
    left run's left; the rings out to the farther branch's end are searched within the fork's angle first, and only
    where no place there lies free all round, where every belt and plan is bounded, so some ring lies free. The sign
    faces that bisector, at the junction's height.

    Args:
        a: The innermost branch of the left side.
        b: The innermost branch of the right side.
        off: Every slope's belt and every station's plan, which the foot stays off.
    """
    bearings = (_bearing(branch=a), _bearing(branch=b))
    heading = _bisector(bearings=bearings)
    within = abs((bearings[1] - bearings[0] + 180.0) % 360.0 - 180.0) / 2.0
    reach = math.ceil(max(a.arc.item(-1), b.arc.item(-1)) / SIGN_STEP_M)
    forked = (
        _ring(centre=a.xy[0], radius=k * SIGN_STEP_M, towards=heading, within=within) for k in range(1, reach + 1)
    )
    around = (_ring(centre=a.xy[0], radius=k * SIGN_STEP_M, towards=heading, within=180.0) for k in itertools.count(1))
    free = (ring[_free(points=ring, off=off)] for ring in itertools.chain(forked, around))
    foot = next(places for places in free if places.shape[0] > 0)[0]
    z = (a.z.item(0) + b.z.item(0)) / 2.0
    return _Fork(at=np.append(foot, z), heading=heading, width=max(a.width.item(0), b.width.item(0)))


def _bisector(*, bearings: tuple[float, float]) -> float:
    """The direction halfway between two directions, degrees from north."""
    east = sum(math.sin(math.radians(x)) for x in bearings)
    north = sum(math.cos(math.radians(x)) for x in bearings)
    return math.degrees(math.atan2(east, north))


def _ring(*, centre: F64, radius: float, towards: float, within: float) -> F64:
    """Places on a circle round a point, SIGN_STEP_M apart, from one direction out both ways in turn, (n, 2), m.

    Args:
        centre: The circle's centre, [x, y], m.
        radius: Its radius, m.
        towards: The direction its first place lies in, degrees from north.
        within: How far from that direction its places lie at most, degrees; half a turn for the whole circle.
    """
    count = math.ceil(2.0 * math.pi * radius / SIGN_STEP_M)
    offsets = (np.arange(count) - count // 2) * (2.0 * math.pi / count)
    offsets = offsets[np.abs(offsets) <= math.radians(within)]
    angles = math.radians(towards) + offsets[np.argsort(np.abs(offsets), kind="stable")]
    return np.asarray(centre + radius * np.column_stack((np.sin(angles), np.cos(angles))))


def _free(*, points: F64, off: _Clear) -> NDArray[np.bool_]:
    """Whether each point lies off every slope's belt and outside every station's plan."""
    return np.asarray(~_in_plans(points=points, plans=off.stations) & _off_belts(points=points, belts=off.belts))


def _in_plans(*, points: F64, plans: F64) -> NDArray[np.bool_]:
    """Whether each point lies inside some station's plan, each plan's corners as station_footprint orders them."""
    rel = points[:, None, :] - plans[None, :, 0]
    inside = np.ones(rel.shape[:2], dtype=np.bool_)
    for corner in (1, 2):
        axis = plans[:, corner] - plans[:, 0]
        t = np.einsum("pkc,kc->pk", rel, axis) / np.einsum("kc,kc->k", axis, axis)
        inside &= (t >= 0.0) & (t <= 1.0)
    return np.asarray(inside.any(axis=1))


def _side(*, branches: list[_Branch], onto: _Branch, graph: SkiGraph, reach: _Reach) -> dict[str, list[str]]:
    """One side of a sign: the nearest distinct lifts the run its top board names leads to, and the side's runs.

    Owner rule (Ischgl, Pardatschgrat): the lifts under a run's board are those that run leads to, never those of the
    side's outer runs, which part from it elsewhere. A lift's distance is the least slope and walk length from the
    run's end node on to its station that never passes the junction again, as a way back through it leads along no
    run of the side; equal distances go by the lifts' names.

    Args:
        branches: The side's branches, left to right.
        onto: The branch its top board names, its innermost one.
        graph: The ski graph.
        reach: The edges skied or walked and the boarding stations.

    Returns:
        {"lifts": the first SIGN_LIFTS lift ids, "runs": the slope ids of its branches, left to right}.
    """
    junction = graph.edge_u.item(onto.edge)
    away = reach.ground & (graph.edge_u != junction) & (graph.edge_v != junction)
    ways = pair_matrix(graph=graph, on=away, weight=graph.edge_length)[0]
    dist = np.asarray(dijkstra(ways, directed=True, indices=graph.edge_v.item(onto.edge)), dtype=np.float64)
    dist = dist[reach.stations]
    order = np.lexsort((np.asarray(reach.titles, dtype=np.str_), dist))
    reached = order[np.isfinite(dist[order])]
    lifts = list(dict.fromkeys(reach.lifts[k] for k in reached.tolist()))[:SIGN_LIFTS]
    return {"lifts": lifts, "runs": [graph.edge_entity[b.edge] for b in branches]}
