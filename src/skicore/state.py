# Copyright (c) 2026 Michael Medek
"""The one state message the main thread renders: built from the model and its derivation only."""

from collections import Counter
from dataclasses import dataclass
from typing import Final, assert_never

import numpy as np

from skicore.derive import Derived
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.kinds import RUN_CLASS_ORDER, LiftType
from skicore.model import Model
from skicore.pylons import PylonSolution
from skicore.terrain import DemWindow

DECIMALS_LL: Final = 6
DECIMALS_Z: Final = 1
# Coordinate rows: (lon, lat) for points, (lon, lat, z) for lines, (lon, lat, z_ground, z_top) for pylons.
_COLS_LONLAT: Final = 2
_COLS_LINE: Final = 3
_COLS_PYLON: Final = 4


@dataclass(frozen=True)
class StateMeta:
    """The session's own part of the state message, beside the model and its derivation."""

    version: int
    undo_depth: int
    area_ids: list[str]
    proposals: list[dict[str, object]]


def r(*, x: float, nd: int) -> float:
    """A number for JSON, rounded to the given decimals."""
    return round(float(x), nd)


def _rounded(*, a: F64, nd: int) -> list[float]:
    xs: list[float] = a.tolist()
    return [r(x=x, nd=nd) for x in xs]


def ll(*, a: F64) -> list[list[float]]:
    """Coordinates for JSON: lon/lat at the dataset precision, heights to a decimetre.

    Args:
        a: (n, 2) lon, lat; (n, 3) lon, lat, z for lines; or (n, 4) lon, lat, z_ground, z_top for pylons.
    """
    out = np.round(np.asarray(a, dtype=np.float64), DECIMALS_LL)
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
        "along": _rounded(a=m.s, nd=1),
        "grade": _rounded(a=m.grade, nd=2),
        "width": _rounded(a=info.width, nd=1),
        "sketch": ll(a=s.sketch),
        "stats": {
            "top_z": r(x=m.z.item(0), nd=0),
            "bottom_z": r(x=m.z.item(-1), nd=0),
            "length": r(x=m.length, nd=0),
            "drop": r(x=m.drop, nd=0),
            "mean_grade": r(x=100.0 * m.drop / m.length, nd=1),
            "steep300": r(x=m.steep300, nd=1),
            "cross_slope": r(x=cross, nd=1),
            "width": r(x=width, nd=0),
        },
        "in_core": info.in_core,
        "one_way": info.one_way,
    }


def _pylon_along(*, solution: PylonSolution | None) -> list[float]:
    """Where along the line each pylon stands; none for a lift without a cable layout."""
    if solution is None:
        return []
    elif isinstance(solution, PylonSolution):
        return _rounded(a=solution.s, nd=1)
    else:
        assert_never(solution)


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
        "cable": ll(a=g.cable),
        "along": _rounded(a=g.along, nd=1),
        "ground": _rounded(a=g.ground, nd=1),
        "pylon_along": _pylon_along(solution=g.solution),
        "pylons": ll(a=g.pylons),  # (0, 4) without a cable layout
        "stats": {
            "bottom_z": r(x=g.bottom.item(2), nd=0),
            "top_z": r(x=g.top.item(2), nd=0),
            "length": r(x=g.length, nd=0),
            "inclined_length": r(x=g.inclined_length, nd=0),
            "rise": r(x=g.rise, nd=0),
            "inclination": r(x=100.0 * g.rise / g.length, nd=1),
            "n_pylons": g.n_pylons,
            "ride_time": r(x=g.ride_time, nd=0),
            "capacity": r(x=info.capacity.capacity, nd=0),
            "cabin": info.capacity.cabin,
        },
        "notes": info.notes,
        "warnings": info.warnings,
        "strict": g.strict,
        "in_core": info.in_core,
        "one_way": info.one_way,
    }


def _z_range(*, model: Model) -> dict[str, float | None]:
    """The lowest and highest node of the design; none for an empty design."""
    empty = not model.nodes
    if empty:
        return {"z_min": None, "z_max": None}
    elif not empty:
        zs = [n.z for n in model.nodes.values()]
        return {"z_min": r(x=min(zs), nd=0), "z_max": r(x=max(zs), nd=0)}
    else:
        assert_never(empty)


def summary_json(*, model: Model, d: Derived) -> dict[str, object]:
    """The design's totals for the summary panel."""
    km: dict[str, float] = {c.value: 0.0 for c in RUN_CLASS_ORDER}
    for sid in model.slopes:
        km[d.slopes[sid].run_class.value] += d.slopes[sid].m.length / 1000.0
    by_type = Counter(x.lift_type.value for x in model.lifts.values())
    flags = [(v.in_core, v.one_way) for v in d.slopes.values()] + [(v.in_core, v.one_way) for v in d.lifts.values()]
    return {
        "n_slopes": len(model.slopes),
        "n_lifts": len(model.lifts),
        "n_disconnected": sum(1 for in_core, _ in flags if in_core is False),  # None: no core area to judge by
        "n_one_way": sum(1 for _, one_way in flags if one_way is True),
        **_z_range(model=model),
        "km_by_class": {c.value: r(x=km[c.value], nd=2) for c in RUN_CLASS_ORDER},
        "total_drop": r(x=sum(v.m.drop for v in d.slopes.values()), nd=0),
        "total_slope_length": r(x=sum(v.m.length for v in d.slopes.values()), nd=0),
        "greatest_descent": r(x=max((v.m.drop for v in d.slopes.values()), default=0.0), nd=0),
        "lifts_by_type": {t.value: by_type[t.value] for t in LiftType},
        "total_lift_length": r(x=sum(v.geo.length for v in d.lifts.values()), nd=0),
        "total_rise": r(x=sum(v.geo.rise for v in d.lifts.values()), nd=0),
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
            "lon": r(x=n.lon, nd=DECIMALS_LL),
            "lat": r(x=n.lat, nd=DECIMALS_LL),
            "z": r(x=n.z, nd=DECIMALS_Z),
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
        **_derived_json(model=model, derived=derived),
        "proposals": meta.proposals,
        "dem_window": _bounds_json(window=window),
        "undo_depth": meta.undo_depth,
        "area_ids": meta.area_ids,  # every loaded area and unassigned cell, which the main thread fetches only once
    }


def _derived_json(*, model: Model, derived: Derived | None) -> dict[str, object]:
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
            "summary": summary_json(model=model, d=derived),
        }
    else:
        assert_never(derived)


def _bounds_json(*, window: DemWindow | None) -> dict[str, float] | None:
    """The loaded DEM window's bounds; none before any terrain is loaded."""
    if window is None:
        return None
    elif isinstance(window, DemWindow):
        b = window.bounds()
        return {"west": b.west, "south": b.south, "east": b.east, "north": b.north}
    else:
        assert_never(window)
