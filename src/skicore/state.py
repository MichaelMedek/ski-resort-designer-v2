# Copyright (c) 2026 Michael Medek
"""The one state message the main thread renders: built from the model and its derivation only."""

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from typing import Final, assert_never

import numpy as np

from skicore.capacity import CapacityRange, carriers, held_carriers
from skicore.constants import (
    CHAIR_SEATS,
    COORD_DECIMALS,
    LIFT_PARAMS,
    LINE_SPEED_M_S,
    M_PER_KM,
    PERCENT,
    TRACK_GAUGE_M,
)
from skicore.cores import CoreGroup
from skicore.derive import Derived
from skicore.earthwork import SideCut
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.kinds import RUN_CLASS_ORDER, LiftType, Reach
from skicore.model import Model
from skicore.terrain import DemWindow
from skicore.tunnels import Tunnel

DECIMALS_Z: Final = 1
# Coordinate rows: (lon, lat) for points, (lon, lat, z) for lines, (lon, lat, z_ground, z_top) for pylons.
_COLS_LONLAT: Final = 2
_COLS_LINE: Final = 3
_COLS_PYLON: Final = 4
_HALF: Final = 0.5
# Far above the relative error of one float product (2**-53), so every product near a half takes the exact round.
_HALF_GUARD: Final = 2.0**-40
# From 2**52 on a float holds no fraction, so the scaled product is no longer exact.
_FLOAT_INTEGERS: Final = 2.0**52


@dataclass(frozen=True)
class StateMeta:
    """The session's own part of the state message, beside the model and its derivation."""

    version: int
    undo_depth: int
    area_ids: list[str]
    proposals: list[dict[str, object]]
    core_names: tuple[str, ...]  # one per core area of the derivation, in its order


def r(*, x: float, nd: int) -> float:
    """A number for JSON, rounded to the given decimals."""
    return round(float(x), nd)


def rounded(*, a: F64, nd: int) -> list[float]:
    """Every value of an array for JSON, rounded exactly as `r` rounds one.

    The scaled rint picks the decimal Python's correctly rounded `round` picks, except where the one product
    x * 10**nd lies at a half or beyond the integers a float holds exactly; only those few take `round` itself.

    Args:
        a: The values.
        nd: The decimals.
    """
    x = np.asarray(a, dtype=np.float64)
    scale = 10.0**nd
    y = x * scale
    exact = np.abs(y) < _FLOAT_INTEGERS  # False for a NaN or an infinity too, which `round` takes as they are
    held = np.where(exact, y, 0.0)
    out = np.rint(held) / scale
    at_half = np.abs(held - np.floor(held) - _HALF) <= _HALF_GUARD * (1.0 + np.abs(held))
    for i in np.flatnonzero(at_half | ~exact).tolist():
        out[i] = round(float(x[i]), nd)
    rows: list[float] = out.tolist()
    return rows


def ll(*, a: F64) -> list[list[float]]:
    """Coordinates for JSON: lon/lat at the dataset precision, heights to a decimetre.

    Args:
        a: (n, 2) lon, lat; (n, 3) lon, lat, z for lines; or (n, 4) lon, lat, z_ground, z_top for pylons.
    """
    out = np.round(np.asarray(a, dtype=np.float64), COORD_DECIMALS)
    cols: int = out.shape[1]
    if cols == _COLS_LONLAT:
        pass
    elif cols in {_COLS_LINE, _COLS_PYLON}:
        out[:, 2:] = np.round(out[:, 2:], DECIMALS_Z)
    else:
        msg = f"unreachable: coordinate rows of {cols} columns"
        raise ValueError(msg)
    rows: list[list[float]] = out.tolist()
    return rows


def slope_json(*, sid: str, model: Model, d: Derived) -> dict[str, object]:
    """One slope as the main thread draws and inspects it."""
    s = model.slopes[sid]
    info = d.slopes[sid]
    m = info.m
    cross: float = np.median(m.cross)
    width: float = np.median(info.width)
    return {
        "id": sid,
        "name": info.name,
        "source_id": s.source_id,
        "class": info.run_class.value,
        "class_set": s.difficulty is not None,  # published or set by the user; else the terrain's
        "coords": ll(a=s.coords),
        "along": rounded(a=m.s, nd=1),
        "heights": rounded(a=m.z, nd=1),  # as skied: the terrain's, a tunnel's floor inside one
        "grade": rounded(a=m.grade, nd=2),
        "width": rounded(a=info.width, nd=1),
        "sketch": ll(a=s.sketch),
        "stats": {
            "top_z": r(x=m.z.item(0), nd=0),
            "bottom_z": r(x=m.z.item(-1), nd=0),
            "length": r(x=m.length, nd=0),
            "drop": r(x=m.drop, nd=0),
            "mean_grade": r(x=PERCENT * m.drop / m.length, nd=1),
            "steep300": r(x=m.steep300, nd=1),
            "cross_slope": r(x=cross, nd=1),
            "width": r(x=width, nd=0),
            "tunnel": _tunnel_length(tunnels=info.tunnels),
        },
        "reach": info.reach,
        "push": _optional(x=info.push, nd=0),  # none where it glides
        "earthwork": _side_cut(cut=info.earthwork),
        "segments": [
            {
                "length": r(x=g.m.length, nd=0),
                "drop": r(x=g.m.drop, nd=0),
                "mean_grade": r(x=PERCENT * g.m.drop / g.m.length, nd=1),
                "steep100": r(x=g.m.steep100, nd=1),
                "class": g.terrain_class.value,
                "push": _optional(x=g.push, nd=0),
                "earthwork": _side_cut(cut=g.earthwork),
            }
            for g in info.segments
        ],
    }


def _tunnel_length(*, tunnels: tuple[Tunnel, ...]) -> float | None:
    """The length of the tunnels a slope passes through, to the metre; none for a slope on the surface."""
    through = bool(tunnels)
    if through:
        return r(x=sum(t.length for t in tunnels), nd=0)
    elif not through:
        return None
    else:
        assert_never(through)


def _side_cut(*, cut: SideCut | None) -> dict[str, float] | None:
    """A slope's heavy-earthwork side cut: its deepest cut to the decimetre and its length to the metre; else none."""
    if cut is None:
        return None
    elif isinstance(cut, SideCut):
        return {"height": r(x=cut.height, nd=1), "length": r(x=cut.length, nd=0)}
    else:
        assert_never(cut)


def _optional(*, x: float | None, nd: int) -> float | None:
    """A number that may be absent for JSON, rounded to the given decimals: a slope or segment push."""
    if x is None:
        return None
    elif isinstance(x, float):
        return r(x=x, nd=nd)
    else:
        assert_never(x)


def _capacity_range(*, span: CapacityRange | None) -> dict[str, float] | None:
    """The least, greatest and step of the capacity an edit sets on a lift; none for an aerial tram."""
    if span is None:
        return None
    elif isinstance(span, CapacityRange):
        return {"least": span.least, "greatest": span.greatest, "step": span.step}
    else:
        assert_never(span)


def _seat_sizes(*, lift_type: LiftType) -> list[int]:
    """The seats per chair an edit sets on a chairlift, the chair sizes; none for every other type."""
    chair = lift_type == LiftType.CHAIRLIFT
    if chair:
        return list(CHAIR_SEATS)
    elif not chair:
        return []
    else:
        assert_never(chair)


def lift_json(*, lid: str, model: Model, d: Derived) -> dict[str, object]:
    """One lift as the main thread draws and inspects it, its capacity, persons, spacing and speed held together."""
    x = model.lifts[lid]
    info = d.lifts[lid]
    g = info.geo
    persons = carriers(lift_type=x.lift_type, seats=x.seats)
    held_carriers(lift_type=x.lift_type, capacity=info.capacity, persons=persons, spacing=info.carrier_spacing)
    return {
        "id": lid,
        "name": info.name,
        "source_id": x.source_id,
        "type": x.lift_type.value,
        "rides_down": x.rides_down,
        "capacity_range": _capacity_range(span=info.capacity_range),  # none for an aerial tram
        "seat_sizes": _seat_sizes(lift_type=x.lift_type),  # the chair sizes of a chairlift, none for another type
        "bottom": x.bottom,
        "top": x.top,
        "cable": ll(a=g.cable),
        "along": rounded(a=g.along, nd=1),
        "ground": rounded(a=g.ground, nd=1),
        "pylon_along": rounded(a=g.pylon_s, nd=1),
        "pylons": ll(a=g.pylons),  # (0, 4) without a cable layout
        "stats": {
            "bottom_z": r(x=g.bottom.item(2), nd=0),
            "top_z": r(x=g.top.item(2), nd=0),
            "length": r(x=g.length, nd=0),
            "inclined_length": r(x=g.inclined_length, nd=0),
            "rise": r(x=g.rise, nd=0),
            "inclination": r(x=PERCENT * g.rise / g.length, nd=1),
            "n_pylons": g.n_pylons,
            "ride_time": r(x=g.ride_time, nd=0),
            "capacity": float(info.capacity),  # a published or set value unchanged, a default or a tram's rounded
            "persons": persons,  # per chair, cabin, hanger
            "carrier_spacing": info.carrier_spacing,  # whole m along the rope, as the carriers run; none for a shuttle
            "line_speed": LINE_SPEED_M_S[x.lift_type],  # m/s along the rope
            "gauge": TRACK_GAUGE_M[x.lift_type],
        },
        "notes": info.notes,
        "warnings": info.warnings,
        "strict": g.strict,
        "reach": info.reach,
    }


def _z_range(*, model: Model, nodes: set[str]) -> dict[str, float | None]:
    """The lowest and highest of the given nodes; none for no node."""
    empty = not nodes
    if empty:
        return {"z_min": None, "z_max": None}
    elif not empty:
        zs = [model.nodes[n].z for n in nodes]
        return {"z_min": r(x=min(zs), nd=0), "z_max": r(x=max(zs), nd=0)}
    else:
        assert_never(empty)


def _figures(*, model: Model, d: Derived, slopes: Collection[str], lifts: Collection[str]) -> dict[str, object]:
    """The summary figures of the given slopes and lifts."""
    km: dict[str, float] = {c.value: 0.0 for c in RUN_CLASS_ORDER}
    for sid in slopes:
        km[d.slopes[sid].run_class.value] += d.slopes[sid].m.length / M_PER_KM
    by_type = Counter(model.lifts[lid].lift_type.value for lid in lifts)
    nodes = {n for sid in slopes for n in model.slopes[sid].nodes}
    nodes |= {n for lid in lifts for n in (model.lifts[lid].bottom, model.lifts[lid].top)}
    return {
        "n_slopes": len(slopes),
        "n_lifts": len(lifts),
        **_z_range(model=model, nodes=nodes),
        "km_by_class": {c.value: r(x=km[c.value], nd=2) for c in RUN_CLASS_ORDER},
        "total_drop": r(x=sum(d.slopes[sid].m.drop for sid in slopes), nd=0),
        "total_slope_length": r(x=sum(d.slopes[sid].m.length for sid in slopes), nd=0),
        "lifts_by_type": {t.value: by_type[t.value] for t in LiftType},
        "total_lift_length": r(x=sum(d.lifts[lid].geo.length for lid in lifts), nd=0),
        "total_rise": r(x=sum(d.lifts[lid].geo.rise for lid in lifts), nd=0),
    }


def _flags(*, d: Derived, slopes: Collection[str], lifts: Collection[str]) -> dict[str, int]:
    """How many of the given objects are disconnected, and how many are dead ends; none while no core exists."""
    reach = [d.slopes[k].reach for k in slopes] + [d.lifts[k].reach for k in lifts]
    return {
        "n_disconnected": sum(1 for x in reach if x == Reach.DISCONNECTED),
        "n_dead_end": sum(1 for x in reach if x == Reach.DEAD_END),
    }


def _loose_list(*, model: Model, d: Derived, group: CoreGroup, reach: Reach) -> dict[str, object]:
    """A core's loose objects of one kind of reach, as the summary lists them: figures, kind, id, name, lift type."""
    slopes = [k for k in group.loose_slopes if d.slopes[k].reach == reach]
    lifts = [k for k in group.loose_lifts if d.lifts[k].reach == reach]
    objects: list[dict[str, object]] = [
        {"kind": "slope", "id": k, "name": d.slopes[k].name, "lift_type": None} for k in slopes
    ]
    objects += [
        {"kind": "lift", "id": k, "name": d.lifts[k].name, "lift_type": str(model.lifts[k].lift_type)} for k in lifts
    ]
    return {**_figures(model=model, d=d, slopes=slopes, lifts=lifts), "objects": objects}


def core_json(*, model: Model, d: Derived, group: CoreGroup, name: str) -> dict[str, object]:
    """One core of the summary: its own figures, and the figures and list of the loose objects nearest it."""
    return {
        "id": group.id,
        "name": name,
        "figures": _figures(model=model, d=d, slopes=group.slopes, lifts=group.lifts),
        "loose": {
            **_flags(d=d, slopes=group.loose_slopes, lifts=group.loose_lifts),
            **_figures(model=model, d=d, slopes=group.loose_slopes, lifts=group.loose_lifts),
            "disconnected": _loose_list(model=model, d=d, group=group, reach=Reach.DISCONNECTED),
            "dead_ends": _loose_list(model=model, d=d, group=group, reach=Reach.DEAD_END),
        },
    }


def summary_json(*, model: Model, d: Derived, core_names: tuple[str, ...]) -> dict[str, object]:
    """The design's summary: its whole figures, and every core area with its own and its loose objects.

    Once a core exists, every object counts toward exactly one core, so the cores' figures add up to the whole.
    """
    if len(core_names) != len(d.cores):
        msg = f"{len(core_names)} names for {len(d.cores)} core areas"
        raise ContractError(msg)
    elif len(core_names) == len(d.cores):
        return {
            "whole": {
                **_figures(model=model, d=d, slopes=list(model.slopes), lifts=list(model.lifts)),
                **_flags(d=d, slopes=list(model.slopes), lifts=list(model.lifts)),
            },
            "cores": [core_json(model=model, d=d, group=g, name=n) for g, n in zip(d.cores, core_names, strict=True)],
        }
    else:
        msg = "unreachable: the names match the core areas or not"
        raise ValueError(msg)


def nodes_json(*, model: Model) -> list[dict[str, object]]:
    """Every node with its degree and whether a lift station sits on it."""
    degree: Counter[str] = Counter()
    stations: set[str] = set()
    for s in model.slopes.values():
        degree.update(s.nodes)
    for x in model.lifts.values():
        degree.update([x.bottom, x.top])
        stations |= {x.bottom, x.top}
    return [
        {
            "id": n.id,
            "lon": r(x=n.lon, nd=COORD_DECIMALS),
            "lat": r(x=n.lat, nd=COORD_DECIMALS),
            "z": r(x=n.z, nd=DECIMALS_Z),
            "degree": degree[n.id],
            "is_station": n.id in stations,
        }
        for n in (model.nodes[k] for k in sorted(model.nodes))
    ]


def hub_json(*, d: Derived) -> list[dict[str, object]]:
    """Every walk connection, a lift station and a node it is walked to or from, with its two ends."""
    g = d.graph
    return [
        {
            "a": g.node_ids[a],
            "b": g.node_ids[b],
            "a_lonlat": ll(a=g.frame.lonlat_of(xy=g.xy[[a]]))[0],  # one [lon, lat] position per end
            "b_lonlat": ll(a=g.frame.lonlat_of(xy=g.xy[[b]]))[0],
            "both_ways": both,
        }
        for a, b, both in g.hub_links
    ]


def state_json(
    *, model: Model, derived: Derived | None, window: DemWindow | None, meta: StateMeta
) -> dict[str, object]:
    """The whole state message; before any terrain is loaded, the design is empty and has no derivation or window."""
    return {
        "version": meta.version,
        "resort_ids": list(model.resort_ids),
        "nodes": nodes_json(model=model),
        **_derived_json(model=model, derived=derived, core_names=meta.core_names),
        "proposals": meta.proposals,
        "dem_window": _bounds_json(window=window),
        "undo_depth": meta.undo_depth,
        "area_ids": meta.area_ids,  # every loaded resort area, which the main thread fetches only once
        # Each type's station height over the terrain, which a proposal's straight lift line keeps, so the main thread
        # draws the lift a completing click builds as a proposal until the planner has built it.
        "station_heights": {t.value: LIFT_PARAMS[t].station_height for t in LiftType},
    }


def _derived_json(*, model: Model, derived: Derived | None, core_names: tuple[str, ...]) -> dict[str, object]:
    """The derived part of the state message; empty before any terrain is loaded."""
    if derived is None and model.nodes:
        msg = "a design with objects is shown only once derived"
        raise ContractError(msg)
    elif derived is None:
        return {"slopes": [], "lifts": [], "hub_links": [], "summary": None}
    elif isinstance(derived, Derived):
        return {
            "slopes": [slope_json(sid=sid, model=model, d=derived) for sid in sorted(model.slopes)],
            "lifts": [lift_json(lid=lid, model=model, d=derived) for lid in sorted(model.lifts)],
            "hub_links": hub_json(d=derived),
            "summary": summary_json(model=model, d=derived, core_names=core_names),
        }
    else:
        assert_never(derived)


def _bounds_json(*, window: DemWindow | None) -> dict[str, list[dict[str, int]]] | None:
    """The loaded terrain's rectangles as the worker sent them; none before any terrain is loaded."""
    if window is None:
        return None
    elif isinstance(window, DemWindow):
        return window.meta()
    else:
        assert_never(window)
