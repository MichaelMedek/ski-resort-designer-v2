# Copyright (c) 2026 Michael Medek
"""The one state message the main thread renders: built from the model and its derivation only."""

from collections import Counter
from dataclasses import dataclass
from typing import Final

import numpy as np

from skicore.derive import Derived
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.kinds import RUN_CLASS_ORDER, LiftType
from skicore.model import Model
from skicore.terrain import DemWindow

DECIMALS_LL: Final = 6
DECIMALS_Z: Final = 1
# Coordinate rows: (lon, lat, z) for lines, (lon, lat, z_ground, z_top) for pylons.
_COLS_LINE: Final = 3
_COLS_PYLON: Final = 4


@dataclass(frozen=True)
class StateMeta:
    """The session's own part of the state message, beside the model and its derivation."""

    version: int
    undo_depth: int
    area_ids: list[str]
    proposals: list[dict[str, object]]


def r(x: float, nd: int) -> float:
    """A number for JSON, rounded to the given decimals."""
    return round(float(x), nd)


def _rounded(*, a: F64, nd: int) -> list[float]:
    xs: list[float] = a.tolist()
    return [r(x, nd) for x in xs]


def ll(a: F64) -> list[list[float]]:
    """Coordinates for JSON: lon/lat at the dataset precision, heights to a decimetre."""
    out = np.round(np.asarray(a, dtype=np.float64), DECIMALS_LL)
    cols: int = out.shape[1]
    if cols == _COLS_LINE:
        out[:, 2] = np.round(out[:, 2], DECIMALS_Z)
    if cols == _COLS_PYLON:
        out[:, 2:] = np.round(out[:, 2:], DECIMALS_Z)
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
        "coords": ll(s.coords),
        "along": _rounded(a=m.s, nd=1),
        "grade": _rounded(a=m.grade, nd=2),
        "width": _rounded(a=info.width, nd=1),
        "sketch": ll(s.sketch),
        "stats": {
            "top_z": r(m.z.item(0), 0),
            "bottom_z": r(m.z.item(-1), 0),
            "length": r(m.length, 0),
            "drop": r(m.drop, 0),
            "mean_grade": r(100.0 * m.drop / m.length, 1),
            "steep300": r(m.steep300, 1),
            "cross_slope": r(cross, 1),
            "width": r(width, 0),
        },
        "in_core": info.in_core,
        "one_way": info.one_way,
    }


def lift_json(*, lid: str, model: Model, d: Derived) -> dict[str, object]:
    """One lift as the main thread draws and inspects it."""
    x = model.lifts[lid]
    info = d.lifts[lid]
    g = info.geo
    return {
        "id": lid,
        "name": info.name,
        "source_id": x.source_id,
        "type": x.lift_type.value,
        "capacity_basis": info.capacity.basis.value,  # set (published or edited), carriers or type
        "bottom": x.bottom,
        "top": x.top,
        "cable": ll(g.cable),
        "along": _rounded(a=g.along, nd=1),
        "ground": _rounded(a=g.ground, nd=1),
        "pylon_along": _rounded(a=g.solution.s, nd=1) if g.solution is not None else [],
        "pylons": ll(g.pylons) if len(g.pylons) else [],
        "stats": {
            "bottom_z": r(g.bottom.item(2), 0),
            "top_z": r(g.top.item(2), 0),
            "length": r(g.length, 0),
            "inclined_length": r(g.inclined_length, 0),
            "rise": r(g.rise, 0),
            "inclination": r(100.0 * g.rise / g.length, 1),
            "n_pylons": g.n_pylons,
            "ride_time": r(g.ride_time, 0),
            "capacity": r(info.capacity.capacity, 0),
            "cabin": info.capacity.cabin,
        },
        "notes": info.notes,
        "warnings": info.warnings,
        "strict": g.strict,
        "in_core": info.in_core,
        "one_way": info.one_way,
    }


def summary_json(*, model: Model, d: Derived) -> dict[str, object]:
    """The design's totals for the summary panel."""
    zs = [n.z for n in model.nodes.values()]
    km: dict[str, float] = {c.value: 0.0 for c in RUN_CLASS_ORDER}
    for sid in model.slopes:
        km[d.slopes[sid].run_class.value] += d.slopes[sid].m.length / 1000.0
    by_type = Counter(x.lift_type.value for x in model.lifts.values())
    flags = [(v.in_core, v.one_way) for v in d.slopes.values()] + [(v.in_core, v.one_way) for v in d.lifts.values()]
    return {
        "n_slopes": len(model.slopes),
        "n_lifts": len(model.lifts),
        "n_disconnected": sum(1 for f in flags if f[0] is False),
        "n_one_way": sum(1 for f in flags if f[1] is True),
        "z_min": r(min(zs), 0) if zs else None,
        "z_max": r(max(zs), 0) if zs else None,
        "km_by_class": {c.value: r(km[c.value], 2) for c in RUN_CLASS_ORDER},
        "total_drop": r(sum(v.m.drop for v in d.slopes.values()), 0),
        "total_slope_length": r(sum(v.m.length for v in d.slopes.values()), 0),
        "greatest_descent": r(max((v.m.drop for v in d.slopes.values()), default=0.0), 0),
        "lifts_by_type": {t.value: by_type[t.value] for t in LiftType},
        "total_lift_length": r(sum(v.geo.length for v in d.lifts.values()), 0),
        "total_rise": r(sum(v.geo.rise for v in d.lifts.values()), 0),
    }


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
            "lon": r(n.lon, DECIMALS_LL),
            "lat": r(n.lat, DECIMALS_LL),
            "z": r(n.z, DECIMALS_Z),
            "degree": degree[n.id],
            "is_station": n.id in stations,
        }
        for n in (model.nodes[k] for k in sorted(model.nodes))
    ]


def hub_json(*, d: Derived) -> list[dict[str, object]]:
    """Every hub link (a short walk between nodes) with its two ends."""
    g = d.graph
    return [
        {
            "a": g.node_ids[a],
            "b": g.node_ids[b],
            "a_lonlat": ll(g.frame.lonlat_of(xy=g.xy[[a]])),
            "b_lonlat": ll(g.frame.lonlat_of(xy=g.xy[[b]])),
            "both_ways": both,
        }
        for a, b, both in g.hub_links
    ]


def state_json(
    *, model: Model, derived: Derived | None, window: DemWindow | None, meta: StateMeta
) -> dict[str, object]:
    """The whole state message; before any terrain is loaded, the design is empty and has no derivation or window."""
    if derived is None and model.nodes:
        msg = "a design with objects is shown only once derived"
        raise ContractError(msg)
    return {
        "version": meta.version,
        "resort_ids": list(model.resort_ids),
        "nodes": nodes_json(model=model),
        "slopes": []
        if derived is None
        else [slope_json(sid=sid, model=model, d=derived) for sid in sorted(model.slopes)],
        "lifts": [] if derived is None else [lift_json(lid=lid, model=model, d=derived) for lid in sorted(model.lifts)],
        "hub_links": [] if derived is None else hub_json(d=derived),
        "proposals": meta.proposals,
        "summary": None if derived is None else summary_json(model=model, d=derived),
        "dem_window": None if window is None else _bounds_json(window=window),
        "undo_depth": meta.undo_depth,
        "area_ids": meta.area_ids,  # every loaded area and unassigned cell, which the main thread fetches only once
    }


def _bounds_json(*, window: DemWindow) -> dict[str, float]:
    b = window.bounds()
    return {"west": b.west, "south": b.south, "east": b.east, "north": b.north}
