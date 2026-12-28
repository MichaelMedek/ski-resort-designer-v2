# Copyright (c) 2026 Michael Medek
"""Project files: only primary facts, every derived quantity recomputed on load.

The facts are geometry, sketches, names, types, stations, sources and deletions. A real object's sources hold, per
feature it was imported from, its id and imported line, by which it is re-matched to fresh data, never by id or by the
geometry an edit gave it.
"""

import json
from dataclasses import replace
from typing import Final, assert_never

import numpy as np

from skicore.areas import AreaData
from skicore.capacity import published_valid
from skicore.constants import PROJECT_FORMAT, PROJECT_VERSION
from skicore.errors import ContractError
from skicore.geo import F64, pair_distance
from skicore.jsonvalue import (
    JSON_VALUE,
    Json,
    json_arr,
    json_bool,
    json_int,
    json_keys,
    json_line,
    json_num,
    json_obj,
    json_opt_bool,
    json_opt_run_class,
    json_opt_str,
    json_str,
    json_strs,
    load_json,
)
from skicore.kinds import NEVER_DOWN, SHUTTLES, Kind, LiftType, RunClass
from skicore.loading import match_sources, renamed, same_object_tol, source_lines, unique_features
from skicore.model import (
    ID_PREFIX,
    SLOPE_MIN_NODES,
    Deleted,
    Lift,
    Model,
    Node,
    Slope,
    Source,
    frozen_map,
)
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation

TOP_KEYS = frozenset(
    {
        "format",
        "version",
        "alpinfans_version",
        "resort_ids",
        "nodes",
        "slopes",
        "lifts",
        "deleted_sources",
        "counters",
    }
)
NODE_KEYS = frozenset({"lon", "lat", "z"})
SLOPE_KEYS = frozenset({"name", "placeholder", "sources", "nodes", "coords", "sketch", "difficulty"})
LIFT_KEYS = frozenset(
    {"name", "placeholder", "sources", "type", "bottom", "top", "capacity", "occupancy", "rides_down"}
)
SOURCE_KEYS = frozenset({"id", "line"})
DELETED_KEYS = frozenset({"kind", "source"})
COUNTER_KEYS = frozenset(kind.value for kind in ID_PREFIX)
KINDS: Final = (Kind.SLOPE, Kind.LIFT)  # the kinds a real object has


def _rows(*, a: F64) -> list[list[float]]:
    rows: list[list[float]] = a.tolist()
    return rows


def _source_doc(*, source: Source) -> dict[str, object]:
    return {"id": source.id, "line": _rows(a=source.line)}


def _sources_doc(*, sources: tuple[Source, ...]) -> list[dict[str, object]]:
    return [_source_doc(source=x) for x in sources]


def _opt_class_doc(*, difficulty: RunClass | None) -> str | None:
    if difficulty is None:
        return None
    elif isinstance(difficulty, RunClass):
        return difficulty.value
    else:
        assert_never(difficulty)


def save(*, model: Model) -> str:
    """The project file of a model: its primary facts only, at full precision."""
    doc: dict[str, object] = {
        "format": PROJECT_FORMAT,
        "version": PROJECT_VERSION,
        "alpinfans_version": model.alpinfans_version,
        "resort_ids": list(model.resort_ids),
        "nodes": {k: {"lon": n.lon, "lat": n.lat, "z": n.z} for k, n in sorted(model.nodes.items())},
        "slopes": {
            k: {
                "name": s.name,
                "placeholder": s.placeholder,
                "sources": _sources_doc(sources=s.sources),
                "nodes": list(s.nodes),
                "coords": _rows(a=s.coords),
                "sketch": _rows(a=s.sketch),
                "difficulty": _opt_class_doc(difficulty=s.difficulty),
            }
            for k, s in sorted(model.slopes.items())
        },
        "lifts": {
            k: {
                "name": x.name,
                "placeholder": x.placeholder,
                "sources": _sources_doc(sources=x.sources),
                "type": x.lift_type.value,
                "bottom": x.bottom,
                "top": x.top,
                "capacity": x.capacity,
                "occupancy": x.occupancy,
                "rides_down": x.rides_down,
            }
            for k, x in sorted(model.lifts.items())
        },
        "deleted_sources": [{"kind": d.kind.value, "source": _source_doc(source=d.source)} for d in model.deleted],
        "counters": dict(model.counters),
    }
    return json.dumps(doc, ensure_ascii=False)


def _at(*, where: str) -> str:
    return f"project file {where}"


def _opt_published(*, v: Json, where: str) -> float | None:
    """A published or set capacity or occupancy: null or a finite positive number."""
    if v is None:
        return None
    elif isinstance(v, JSON_VALUE):
        return _published(v=v, where=where)
    else:
        assert_never(v)


def _published(*, v: Json, where: str) -> float:
    """A published or set capacity or occupancy that is not null: a finite positive number."""
    value = json_num(value=v, where=_at(where=where))
    valid = published_valid(value=value)
    if not valid:
        msg = f"{_at(where=where)}: expected a finite positive number or null"
        raise ContractError(msg)
    elif valid:
        return value
    else:
        assert_never(valid)


def _source(*, v: Json, where: str) -> Source:
    s = json_keys(value=v, keys=SOURCE_KEYS, where=_at(where=where))
    return Source(
        id=json_str(value=s["id"], where=_at(where=f"{where}.id")),
        line=json_line(value=s["line"], cols=2, where=_at(where=f"{where}.line")),
    )


def _sources(*, v: Json, where: str) -> tuple[Source, ...]:
    """A real object's sources, one per feature it was imported from; none for a drawn, placed or proposed one."""
    return tuple(_source(v=e, where=f"{where}[{i}]") for i, e in enumerate(json_arr(value=v, where=_at(where=where))))


def _slope(*, sid: str, raw: Json, nodes: dict[str, Node]) -> Slope:
    s = json_keys(value=raw, keys=SLOPE_KEYS, where=_at(where=f"slopes.{sid}"))
    coords = json_line(value=s["coords"], cols=3, where=_at(where=f"slopes.{sid}.coords"))
    chain = json_strs(value=s["nodes"], where=_at(where=f"slopes.{sid}.nodes"))
    known = len(chain) >= SLOPE_MIN_NODES and all(n in nodes for n in chain)
    if not known:
        msg = f"project file slopes.{sid}: unknown or too few chain nodes"
        raise ContractError(msg)
    elif known:
        return _chained_slope(sid=sid, s=s, coords=coords, chain=chain, nodes=nodes)
    else:
        assert_never(known)


def _breaks(*, sid: str, coords: F64, chain: list[str], nodes: dict[str, Node]) -> list[int]:
    """The vertex of every chain node: ends are the first and last vertex, an interior node lies exactly on one."""
    breaks = [0]
    for nid in chain[1:-1]:
        hit = np.nonzero((coords[:, 0] == nodes[nid].lon) & (coords[:, 1] == nodes[nid].lat))[0]
        hit = hit[hit > breaks[-1]]
        if hit.size == 0:
            msg = f"project file slopes.{sid}: node {nid} is not on the slope in chain order"
            raise ContractError(msg)
        elif hit.size:
            breaks.append(int(hit.item(0)))
        else:
            msg = "unreachable: the node lies on a later vertex or none"
            raise ValueError(msg)
    breaks.append(len(coords) - 1)
    return breaks


def _chained_slope(*, sid: str, s: dict[str, Json], coords: F64, chain: list[str], nodes: dict[str, Node]) -> Slope:
    """A stored slope whose chain nodes are all known."""
    # Ends are the first and last vertex; an interior chain node lies exactly on a vertex (it was inserted there).
    breaks = _breaks(sid=sid, coords=coords, chain=chain, nodes=nodes)
    return Slope(
        id=sid,
        name=json_opt_str(value=s["name"], where=_at(where=f"slopes.{sid}.name")),
        placeholder=json_bool(value=s["placeholder"], where=_at(where=f"slopes.{sid}.placeholder")),
        sources=_sources(v=s["sources"], where=f"slopes.{sid}.sources"),
        nodes=tuple(chain),
        breaks=tuple(breaks),
        coords=coords,
        sketch=json_line(value=s["sketch"], cols=2, where=_at(where=f"slopes.{sid}.sketch")),
        difficulty=json_opt_run_class(value=s["difficulty"], where=_at(where=f"slopes.{sid}.difficulty")),
    )


def _lift(*, lid: str, raw: Json, nodes: dict[str, Node]) -> Lift:
    where = _at(where=f"lifts.{lid}")
    x = json_keys(value=raw, keys=LIFT_KEYS, where=where)
    lift_type = json_str(value=x["type"], where=f"{where}.type")
    bottom = json_str(value=x["bottom"], where=f"{where}.bottom")
    top = json_str(value=x["top"], where=f"{where}.top")
    known = lift_type in {t.value for t in LiftType} and bottom in nodes and top in nodes and bottom != top
    if not known:
        msg = f"{where}: bad type or station"
        raise ContractError(msg)
    elif known:
        return _typed_lift(lid=lid, x=x, lift_type=lift_type, bottom=bottom, top=top)
    else:
        assert_never(known)


def _typed_lift(*, lid: str, x: dict[str, Json], lift_type: str, bottom: str, top: str) -> Lift:
    """A stored lift of a known type between known stations."""
    where = _at(where=f"lifts.{lid}")
    sources = _sources(v=x["sources"], where=f"lifts.{lid}.sources")
    capacity = _opt_published(v=x["capacity"], where=f"lifts.{lid}.capacity")
    _no_set_tram_capacity(lift_type=LiftType(lift_type), real=bool(sources), capacity=capacity, where=where)
    return Lift(
        id=lid,
        name=json_opt_str(value=x["name"], where=f"{where}.name"),
        placeholder=json_bool(value=x["placeholder"], where=f"{where}.placeholder"),
        sources=sources,
        lift_type=LiftType(lift_type),
        bottom=bottom,
        top=top,
        capacity=capacity,
        occupancy=_opt_published(v=x["occupancy"], where=f"lifts.{lid}.occupancy"),
        rides_down=_rides_down(v=x["rides_down"], lift_type=LiftType(lift_type), where=f"{where}.rides_down"),
    )


def _no_set_tram_capacity(*, lift_type: LiftType, real: bool, capacity: float | None, where: str) -> None:
    """Only a real aerial tram holds a capacity, the one it publishes; a placed tram that holds one breaks the file.

    No edit sets a tram's capacity, which follows from its length.
    """
    set_on_tram = lift_type in SHUTTLES and not real and capacity is not None
    if set_on_tram:
        msg = f"{where}: an aerial tram's capacity follows from its length, so a placed one holds none"
        raise ContractError(msg)
    elif not set_on_tram:
        return
    else:
        assert_never(set_on_tram)


def _rides_down(*, v: Json, lift_type: LiftType, where: str) -> bool | None:
    """A set riding down, or null where none is set; a surface lift never rides down, so it holds none."""
    rides_down = json_opt_bool(value=v, where=where)
    fixed = lift_type in NEVER_DOWN and rides_down is not None
    if fixed:
        msg = f"{where}: a {lift_type.value} never rides down, so it holds no set riding down"
        raise ContractError(msg)
    elif not fixed:
        return rides_down
    else:
        assert_never(fixed)


def parse(*, text: str) -> Model:
    """The stored model exactly as saved; any unknown or missing key is a ContractError."""
    try:
        doc = load_json(text=text)
    except json.JSONDecodeError as e:
        msg = f"project file is not JSON: {e}"
        raise ContractError(msg) from e
    d = json_keys(value=doc, keys=TOP_KEYS, where=_at(where="$"))
    known = d["format"] == PROJECT_FORMAT and d["version"] == PROJECT_VERSION
    if not known:
        msg = "project file: unknown format or version"
        raise ContractError(msg)
    elif known:
        return _model(d=d)
    else:
        assert_never(known)


def _model(*, d: dict[str, Json]) -> Model:
    """The stored model of a project file of the known format and version."""
    version = json_str(value=d["alpinfans_version"], where=_at(where="alpinfans_version"))
    nodes: dict[str, Node] = {}
    for nid, raw in json_obj(value=d["nodes"], where=_at(where="nodes")).items():
        where = _at(where=f"nodes.{nid}")
        n = json_keys(value=raw, keys=NODE_KEYS, where=where)
        nodes[nid] = Node(
            id=nid,
            lon=json_num(value=n["lon"], where=where),
            lat=json_num(value=n["lat"], where=where),
            z=json_num(value=n["z"], where=where),
        )
    slopes = {
        sid: _slope(sid=sid, raw=raw, nodes=nodes)
        for sid, raw in json_obj(value=d["slopes"], where=_at(where="slopes")).items()
    }
    lifts = {
        lid: _lift(lid=lid, raw=raw, nodes=nodes)
        for lid, raw in json_obj(value=d["lifts"], where=_at(where="lifts")).items()
    }
    deleted = _deleted(v=d["deleted_sources"])
    counters = _counters(v=d["counters"], ids={Kind.NODE: set(nodes), Kind.SLOPE: set(slopes), Kind.LIFT: set(lifts)})
    used = {n for s in slopes.values() for n in s.nodes} | {n for x in lifts.values() for n in (x.bottom, x.top)}
    if used != set(nodes):
        msg = "project file: nodes and references disagree"
        raise ContractError(msg)
    elif used == set(nodes):
        return Model(
            alpinfans_version=version,
            resort_ids=tuple(json_strs(value=d["resort_ids"], where=_at(where="resort_ids"))),
            nodes=frozen_map(d=nodes),
            slopes=frozen_map(d=slopes),
            lifts=frozen_map(d=lifts),
            deleted=tuple(deleted),
            counters=frozen_map(d=counters),
        )
    else:
        msg = "unreachable: the nodes and references agree or not"
        raise ValueError(msg)


def _deleted(*, v: Json) -> list[Deleted]:
    out = []
    for i, raw in enumerate(json_arr(value=v, where=_at(where="deleted_sources"))):
        where = _at(where=f"deleted_sources[{i}]")
        e = json_keys(value=raw, keys=DELETED_KEYS, where=where)
        kind = json_str(value=e["kind"], where=f"{where}.kind")
        if kind not in {k.value for k in KINDS}:
            msg = f"{where}: bad kind"
            raise ContractError(msg)
        elif kind in {k.value for k in KINDS}:
            out.append(Deleted(kind=Kind(kind), source=_source(v=e["source"], where=f"deleted_sources[{i}].source")))
        else:
            msg = f"unreachable: kind {kind!r} is known or not"
            raise ValueError(msg)
    return out


def _beyond_counter(*, ids: set[str], prefix: str, counter: int) -> bool:
    """Whether an id lacks its prefix and number, or numbers beyond its counter."""
    numbers = [k.removeprefix(prefix) for k in ids]
    prefixed = all(k.startswith(prefix) for k in ids)
    # isdigit alone admits non-ASCII digits such as "²" that int() rejects; ids carry ASCII numbers only.
    return not prefixed or any(not (n.isascii() and n.isdigit()) or int(n) > counter for n in numbers)


def _counters(*, v: Json, ids: dict[Kind, set[str]]) -> dict[str, int]:
    """The id counters; a counter below an existing id would let the next edit overwrite that object."""
    counters = json_keys(value=v, keys=COUNTER_KEYS, where=_at(where="counters"))
    out: dict[str, int] = {}
    for kind, prefix in ID_PREFIX.items():
        c = json_int(value=counters[kind.value], where=_at(where=f"counters.{kind}"))
        if c < 0:
            msg = f"project file counters.{kind}: negative"
            raise ContractError(msg)
        elif bad := _beyond_counter(ids=ids[kind], prefix=prefix, counter=c):
            msg = f"project file counters.{kind}: below an existing id, or an id without its prefix and number"
            raise ContractError(msg)
        elif not bad:
            out[kind.value] = c
        else:
            assert_never(bad)
    return out


def stored_lines(*, model: Model) -> list[F64]:
    """Every stored (n, 2) lon/lat line, the extent whose terrain the design needs before it loads.

    Each node is a one-point line; a lift adds its current station line, as a moved or placed lift has no imported one.
    """
    nodes = [np.asarray([[n.lon, n.lat]]) for n in model.nodes.values()]
    slopes = [line for s in model.slopes.values() for line in (s.coords[:, :2], s.sketch, *(x.line for x in s.sources))]
    lifts = [
        line
        for x in model.lifts.values()
        for line in (model.lonlats(ids=(x.bottom, x.top)), *(src.line for src in x.sources))
    ]
    return [*nodes, *slopes, *lifts, *(d.source.line for d in model.deleted)]


def check_heights(*, model: Model, window: DemWindow) -> None:
    """Every stored height of a loaded design is the EuroDEM's at its point, the one terrain every design is built on.

    Each height was read from the EuroDEM's float32 cells, so a stored one agrees with the loaded terrain to within the
    cells' own precision; a height from another terrain, an edited file or a point without terrain does not.

    Raises:
        ContractError: A node or slope vertex height differs from the loaded EuroDEM at its point.
    """
    rows = [np.asarray([[n.lon, n.lat, n.z] for n in model.nodes.values()], dtype=np.float64).reshape(-1, 3)]
    rows += [s.coords for s in model.slopes.values()]
    points = np.vstack(rows)
    fresh = elevation(window=window, lon=points[:, 0], lat=points[:, 1])
    agrees = np.isclose(fresh, points[:, 2], rtol=float(np.finfo(np.float32).eps), atol=0.0)
    if not bool(np.all(agrees)):
        k = int(np.flatnonzero(~agrees)[0])
        msg = f"project file: the height {points[k, 2]} at {points[k, :2].tolist()} is not the EuroDEM's {fresh[k]}"
        raise ContractError(msg)
    elif bool(np.all(agrees)):
        return
    else:
        msg = "unreachable: the heights agree or not"
        raise ValueError(msg)


def check_ends(*, model: Model, rules: Rules) -> None:
    """Every slope of a loaded design ends at its end nodes: each end vertex within the merge distance of its node.

    The import clusters ends onto shared nodes within the merge distance and every edit ends a slope on its nodes, so a
    stored end farther from its node is a file the planner never wrote.

    Raises:
        ContractError: A slope end lies farther than the merge distance from its end node.
    """
    slopes = list(model.slopes.values())
    ends = np.asarray([x.coords[k, :2] for x in slopes for k in (0, -1)], dtype=np.float64).reshape(-1, 2)
    nodes = model.lonlats(ids=[x.nodes[k] for x in slopes for k in (0, -1)])
    gap = pair_distance(a=ends, b=nodes)
    apart = bool(np.any(gap > rules.hubs.merge_m))
    if apart:
        k = int(np.argmax(gap))
        msg = f"project file slopes.{slopes[k // 2].id}: an end lies {gap[k]:.1f} m from its node"
        raise ContractError(msg)
    elif not apart:
        return
    else:
        assert_never(apart)


def rematch(*, stored: Model, areas: list[AreaData], rules: Rules, alpinfans_version: str) -> Model:
    """Refresh the source ids of real objects, live and deleted, from the fresh data by their imported lines.

    A one-to-one assignment per kind keeps neighbours and edit targets from taking an identity, each source of a slope
    joined at pass-through nodes matched on its own; an unmatched source stays as stored, its object real and unmoved,
    and is never imported twice, as its feature's area is loaded.
    """
    runs, lifts = unique_features(areas=areas)
    fresh = source_lines(runs=runs, lifts=lifts)
    real: dict[Kind, list[tuple[str, Source]]] = {
        Kind.SLOPE: [(k, src) for k, s in stored.slopes.items() for src in s.sources],
        Kind.LIFT: [(k, src) for k, x in stored.lifts.items() for src in x.sources],
    }
    sources = {
        kind: [src for _, src in real[kind]] + [d.source for d in stored.deleted if d.kind == kind] for kind in KINDS
    }
    match = match_sources(stored=sources, fresh=fresh, tol=same_object_tol(rules=rules))
    current = {
        kind: iter(
            [renamed(source=src, fresh=fresh[kind], at=at) for src, at in zip(sources[kind], match[kind], strict=True)]
        )
        for kind in KINDS
    }
    # The live sources come first per kind, in the order of real, then the deleted ones in their stored order.
    live: dict[Kind, dict[str, list[Source]]] = {kind: {} for kind in KINDS}
    for kind in KINDS:
        for k, _ in real[kind]:
            live[kind].setdefault(k, []).append(next(current[kind]))
    deleted = tuple(Deleted(kind=d.kind, source=next(current[d.kind])) for d in stored.deleted)
    slopes = {**stored.slopes, **{k: replace(stored.slopes[k], sources=tuple(v)) for k, v in live[Kind.SLOPE].items()}}
    lifts_out = {**stored.lifts, **{k: replace(stored.lifts[k], sources=tuple(v)) for k, v in live[Kind.LIFT].items()}}
    return Model(
        alpinfans_version=alpinfans_version,
        resort_ids=stored.resort_ids,
        nodes=stored.nodes,
        slopes=frozen_map(d=slopes),
        lifts=frozen_map(d=lifts_out),
        deleted=deleted,
        counters=stored.counters,
    )
