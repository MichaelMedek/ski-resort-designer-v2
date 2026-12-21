# Copyright (c) 2026 Michael Medek
"""Project files: only primary facts, every derived quantity recomputed on load.

The facts are geometry, sketches, names, types, stations, sources and deletions. A real object's source holds its id and
the line it was imported with, apart from its design geometry; real objects are re-matched to the fresh data by that
line, never by id and never by the geometry an edit gave them.
"""

import json
from dataclasses import replace
from typing import Final, assert_never

import numpy as np

from skicore.areas import AreaData
from skicore.capacity import published_valid
from skicore.constants import PROJECT_FORMAT, PROJECT_VERSION
from skicore.errors import ContractError
from skicore.geo import F64
from skicore.jsonvalue import (
    Json,
    json_arr,
    json_int,
    json_keys,
    json_num,
    json_obj,
    json_opt_str,
    json_rows,
    json_str,
    json_strs,
    load_json,
)
from skicore.kinds import Kind, LiftOrigin, LiftType, RunClass
from skicore.loading import match_sources, renamed, same_object_tol, source_lines, unique_features
from skicore.model import Deleted, Lift, Model, Node, Slope, Source, frozen_map
from skicore.rules import Rules

TOP_KEYS = frozenset(
    {"format", "version", "alpinfans_version", "resort_ids", "nodes", "slopes", "lifts", "deleted_sources", "counters"}
)
NODE_KEYS = frozenset({"lon", "lat", "z"})
SLOPE_KEYS = frozenset({"name", "source", "nodes", "coords", "sketch", "difficulty"})
LIFT_KEYS = frozenset({"name", "source", "type", "bottom", "top", "capacity", "occupancy"})
SOURCE_KEYS = frozenset({"id", "line"})
DELETED_KEYS = frozenset({"kind", "source"})
# Id prefix of each counted kind: a node id is "n<number>", and so on.
COUNTER_PREFIX: Final = (("node", "n"), ("slope", "s"), ("lift", "l"))
COUNTER_KEYS = frozenset(kind for kind, _ in COUNTER_PREFIX)
# A stored line has at least its two ends; a chain at least its two end nodes.
_MIN_POINTS: Final = 2
KINDS: Final = (Kind.SLOPE, Kind.LIFT)  # the kinds a real object has


def _rows(*, a: F64) -> list[list[float]]:
    rows: list[list[float]] = a.tolist()
    return rows


def _source_doc(*, source: Source) -> dict[str, object]:
    return {"id": source.id, "line": _rows(a=source.line)}


def _opt_source_doc(*, source: Source | None) -> dict[str, object] | None:
    if source is None:
        return None
    elif isinstance(source, Source):
        return _source_doc(source=source)
    else:
        assert_never(source)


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
                "source": _opt_source_doc(source=s.source),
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
                "source": _opt_source_doc(source=x.source),
                "type": x.lift_type.value,
                "bottom": x.bottom,
                "top": x.top,
                "capacity": x.capacity,
                "occupancy": x.occupancy,
            }
            for k, x in sorted(model.lifts.items())
        },
        "deleted_sources": [{"kind": d.kind.value, "source": _source_doc(source=d.source)} for d in model.deleted],
        "counters": dict(model.counters),
    }
    return json.dumps(doc, ensure_ascii=False)


def _at(*, where: str) -> str:
    return f"project file {where}"


def json_opt_run_class(*, value: Json, where: str) -> RunClass | None:
    """A run class name or null, as a project file or a worker message carries it; any other value breaks the contract.

    Args:
        value: The JSON value.
        where: The value's place, for errors.
    """
    name = json_opt_str(value=value, where=where)
    if name is None:
        return None
    elif isinstance(name, str):
        if name not in {c.value for c in RunClass}:
            msg = f"{where}: expected a run class or null"
            raise ContractError(msg)
        return RunClass(name)
    else:
        assert_never(name)


def _opt_published(*, v: Json, where: str) -> float | None:
    """A published or set capacity or occupancy: null or a finite positive number."""
    if v is None:
        return None
    value = json_num(value=v, where=_at(where=where))
    if not published_valid(value=value):
        msg = f"{_at(where=where)}: expected a finite positive number or null"
        raise ContractError(msg)
    return value


def _array(*, v: Json, cols: int, where: str) -> F64:
    rows = json_rows(value=v, where=_at(where=where))
    if len(rows) < _MIN_POINTS or any(len(p) != cols for p in rows):
        msg = f"{_at(where=where)}: expected at least two [{cols} numbers]"
        raise ContractError(msg)
    return np.asarray(rows, dtype=np.float64)


def _source(*, v: Json, where: str) -> Source:
    s = json_keys(value=v, keys=SOURCE_KEYS, where=_at(where=where))
    return Source(
        id=json_str(value=s["id"], where=_at(where=f"{where}.id")),
        line=_array(v=s["line"], cols=2, where=f"{where}.line"),
    )


def _opt_source(*, v: Json, where: str) -> Source | None:
    if v is None:
        return None
    return _source(v=v, where=where)


def _origin(*, source: Source | None) -> LiftOrigin:
    """A lift with a source is real; every other stored lift was placed (an accepted proposal included)."""
    if source is None:
        return LiftOrigin.PLACED
    elif isinstance(source, Source):
        return LiftOrigin.REAL
    else:
        assert_never(source)


def _slope(*, sid: str, raw: Json, nodes: dict[str, Node]) -> Slope:
    s = json_keys(value=raw, keys=SLOPE_KEYS, where=_at(where=f"slopes.{sid}"))
    coords = _array(v=s["coords"], cols=3, where=f"slopes.{sid}.coords")
    chain = json_strs(value=s["nodes"], where=_at(where=f"slopes.{sid}.nodes"))
    if len(chain) < _MIN_POINTS or any(n not in nodes for n in chain):
        msg = f"project file slopes.{sid}: unknown or too few chain nodes"
        raise ContractError(msg)
    # Ends are the first and last vertex; an interior chain node lies exactly on a vertex (it was inserted there).
    breaks = [0]
    for nid in chain[1:-1]:
        hit = np.nonzero((coords[:, 0] == nodes[nid].lon) & (coords[:, 1] == nodes[nid].lat))[0]
        hit = hit[hit > breaks[-1]]
        if hit.size == 0:
            msg = f"project file slopes.{sid}: node {nid} is not on the slope in chain order"
            raise ContractError(msg)
        breaks.append(int(hit.item(0)))
    breaks.append(len(coords) - 1)
    return Slope(
        id=sid,
        name=json_opt_str(value=s["name"], where=_at(where=f"slopes.{sid}.name")),
        source=_opt_source(v=s["source"], where=f"slopes.{sid}.source"),
        nodes=tuple(chain),
        breaks=tuple(breaks),
        coords=coords,
        sketch=_array(v=s["sketch"], cols=2, where=f"slopes.{sid}.sketch"),
        difficulty=json_opt_run_class(value=s["difficulty"], where=_at(where=f"slopes.{sid}.difficulty")),
    )


def _lift(*, lid: str, raw: Json, nodes: dict[str, Node]) -> Lift:
    where = _at(where=f"lifts.{lid}")
    x = json_keys(value=raw, keys=LIFT_KEYS, where=where)
    lift_type = json_str(value=x["type"], where=f"{where}.type")
    bottom = json_str(value=x["bottom"], where=f"{where}.bottom")
    top = json_str(value=x["top"], where=f"{where}.top")
    if lift_type not in {t.value for t in LiftType} or bottom not in nodes or top not in nodes:
        msg = f"{where}: bad type or station"
        raise ContractError(msg)
    src = _opt_source(v=x["source"], where=f"lifts.{lid}.source")
    return Lift(
        id=lid,
        name=json_opt_str(value=x["name"], where=f"{where}.name"),
        source=src,
        lift_type=LiftType(lift_type),
        origin=_origin(source=src),
        bottom=bottom,
        top=top,
        capacity=_opt_published(v=x["capacity"], where=f"lifts.{lid}.capacity"),
        occupancy=_opt_published(v=x["occupancy"], where=f"lifts.{lid}.occupancy"),
    )


def parse(*, text: str) -> Model:
    """The stored model exactly as saved; any unknown or missing key is a ContractError."""
    try:
        doc = load_json(text=text)
    except json.JSONDecodeError as e:
        msg = f"project file is not JSON: {e}"
        raise ContractError(msg) from e
    d = json_keys(value=doc, keys=TOP_KEYS, where=_at(where="$"))
    if d["format"] != PROJECT_FORMAT or d["version"] != PROJECT_VERSION:
        msg = "project file: unknown format or version"
        raise ContractError(msg)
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
    counters = _counters(v=d["counters"], ids={"node": set(nodes), "slope": set(slopes), "lift": set(lifts)})
    used = {n for s in slopes.values() for n in s.nodes} | {n for x in lifts.values() for n in (x.bottom, x.top)}
    if used != set(nodes):
        msg = "project file: nodes and references disagree"
        raise ContractError(msg)
    return Model(
        alpinfans_version=version,
        resort_ids=tuple(json_strs(value=d["resort_ids"], where=_at(where="resort_ids"))),
        nodes=frozen_map(d=nodes),
        slopes=frozen_map(d=slopes),
        lifts=frozen_map(d=lifts),
        deleted=tuple(deleted),
        counters=frozen_map(d=counters),
    )


def _deleted(*, v: Json) -> list[Deleted]:
    out = []
    for i, raw in enumerate(json_arr(value=v, where=_at(where="deleted_sources"))):
        where = _at(where=f"deleted_sources[{i}]")
        e = json_keys(value=raw, keys=DELETED_KEYS, where=where)
        kind = json_str(value=e["kind"], where=f"{where}.kind")
        if kind not in {k.value for k in KINDS}:
            msg = f"{where}: bad kind"
            raise ContractError(msg)
        out.append(Deleted(kind=Kind(kind), source=_source(v=e["source"], where=f"deleted_sources[{i}].source")))
    return out


def _counters(*, v: Json, ids: dict[str, set[str]]) -> dict[str, int]:
    """The id counters; a counter below an existing id would let the next edit overwrite that object."""
    counters = json_keys(value=v, keys=COUNTER_KEYS, where=_at(where="counters"))
    out: dict[str, int] = {}
    for kind, prefix in COUNTER_PREFIX:
        c = json_int(value=counters[kind], where=_at(where=f"counters.{kind}"))
        numbers = [k.removeprefix(prefix) for k in ids[kind] if k.startswith(prefix)]
        if any(not n.isdigit() or int(n) > c for n in numbers):
            msg = f"project file counters.{kind}: below an existing id, or an id without its number"
            raise ContractError(msg)
        out[kind] = c
    return out


def rematch(*, stored: Model, areas: list[AreaData], rules: Rules, alpinfans_version: str) -> Model:
    """Refresh the source ids of real objects, live and deleted, from the fresh data by their imported lines.

    One assignment per kind pairs every stored source with at most one fresh feature and the other way round, so a
    nearby parallel object never takes the identity of its neighbour, and an edited object never takes the identity
    of a feature its edit moved it onto. An object that no longer matches keeps its stored source: it stays real (a
    real lift is never refused), is never moved, and its feature belongs to a loaded area, so it is never imported
    twice.
    """
    runs, lifts = unique_features(areas=areas)
    fresh = source_lines(runs=runs, lifts=lifts)
    real: dict[Kind, list[tuple[str, Source]]] = {
        Kind.SLOPE: [(k, s.source) for k, s in stored.slopes.items() if s.source is not None],
        Kind.LIFT: [(k, x.source) for k, x in stored.lifts.items() if x.source is not None],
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
    live = {kind: {k: next(current[kind]) for k, _ in real[kind]} for kind in KINDS}
    deleted = tuple(Deleted(kind=d.kind, source=next(current[d.kind])) for d in stored.deleted)
    slopes = {**stored.slopes, **{k: replace(stored.slopes[k], source=src) for k, src in live[Kind.SLOPE].items()}}
    lifts_out = {**stored.lifts, **{k: replace(stored.lifts[k], source=src) for k, src in live[Kind.LIFT].items()}}
    return Model(
        alpinfans_version=alpinfans_version,
        resort_ids=stored.resort_ids,
        nodes=stored.nodes,
        slopes=frozen_map(d=slopes),
        lifts=frozen_map(d=lifts_out),
        deleted=deleted,
        counters=stored.counters,
    )
