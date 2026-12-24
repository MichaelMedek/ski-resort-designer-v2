# Copyright (c) 2026 Michael Medek
"""The glide rule: a skier on a run never has to push more than the terrain can resolve.

The energy head h = v^2 / 2g follows the run with friction and drag, capped at the cruising speed; a run enters with the
head carried in from arriving runs (at rest at a lift top), and glides when its pushes where h < 0 stay within noise.
"""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import assert_never

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

from skicore.constants import (
    GLIDE_AIR_DENSITY_KG_M3,
    GLIDE_CRUISE_KMH,
    GLIDE_DRAG_AREA_M2,
    GLIDE_FRICTION,
    GLIDE_MASS_KG,
    GRAVITY_M_S2,
    KMH_PER_M_S,
)
from skicore.geo import F64
from skicore.graph import EdgeKind, SkiGraph
from skicore.junctions import slope_arc
from skicore.model import Model, Slope
from skicore.polyline import LineMeasure
from skicore.rules import Rules

# The drag decay of the head per metre travelled, rho cDA / m, and the head of the cruising speed, m.
DRAG_PER_M = GLIDE_AIR_DENSITY_KG_M3 * GLIDE_DRAG_AREA_M2 / GLIDE_MASS_KG
CRUISE_HEAD_M = (GLIDE_CRUISE_KMH / KMH_PER_M_S) ** 2 / (2.0 * GRAVITY_M_S2)
AT_REST = 0.0  # the head at a lift top, or where no run arrives


@dataclass(frozen=True, eq=False)
class Glide:
    """A skier's way down one line: the summed push, and per vertex the head and the push so far."""

    push: float  # m of head
    heads: F64  # per vertex, m
    pushed: F64  # per vertex, the push from the line's start to it, m of head
    joined: F64  # per join, the head the skier carries on past it, m


@dataclass(frozen=True, eq=False)
class Joins:
    """Where a line passes nodes other runs reach, and the best head they bring there.

    A skier passing such a node carries on with the larger of its own head and the arriving one, so momentum that
    reaches a run in its middle is never lost.
    """

    at: F64  # per join, its distance along the measured line, m, ascending
    heads: F64  # per join, the head arriving there, m


NO_JOINS = Joins(at=np.zeros(0), heads=np.zeros(0))


def _segments(*, s: F64, z: F64) -> tuple[F64, F64, F64]:
    """Per segment its exact head update h -> k + (h - k) e, and its slope length.

    Along the slope length L the head follows dh/dl = a - beta h with a = (drop - mu ds) / L, so k = a / beta is the
    head the segment tends to and e = exp(-beta L); a segment of zero length leaves the head as it is.

    Returns:
        k, e and the slope length L per segment.
    """
    ds = np.diff(s)
    dz = np.diff(z)
    slope_len = np.hypot(ds, dz)
    a = np.divide(-dz - GLIDE_FRICTION * ds, slope_len, out=np.zeros_like(slope_len), where=slope_len > 0.0)
    return a / DRAG_PER_M, np.exp(-DRAG_PER_M * slope_len), slope_len


def _walk(*, s: F64, z: F64, entry_head: float, boost: F64) -> tuple[F64, F64]:
    """The head and the push so far at every vertex of a profile, a vertex's boost raising the head arriving there.

    Only the clamps between 0 and the cruising head chain the vectorised segment updates, one scalar step each. A
    head falling below zero reaches it after l0 = ln((k - h) / k) / beta; the skier pushes beta k per metre after.
    """
    k_arr, e_arr, len_arr = _segments(s=s, z=z)
    beta = DRAG_PER_M
    h = min(max(entry_head, float(boost[0])), CRUISE_HEAD_M)
    heads, pushed = [h], [0.0]
    push = 0.0
    for k, e, slope_len, lift in zip(k_arr.tolist(), e_arr.tolist(), len_arr.tolist(), boost[1:].tolist(), strict=True):
        h_end = k + (h - k) * e
        stalls = h_end < 0.0
        if stalls:
            push += -beta * k * (slope_len - float(np.log((k - h) / k)) / beta)
            h = min(lift, CRUISE_HEAD_M)
        elif not stalls:
            h = min(max(h_end, lift), CRUISE_HEAD_M)
        else:
            msg = "unreachable: a segment stalls or not"
            raise ValueError(msg)
        heads.append(h)
        pushed.append(push)
    return np.asarray(heads, dtype=np.float64), np.asarray(pushed, dtype=np.float64)


def glide(*, m: LineMeasure, entry_head: float, joins: Joins) -> Glide:
    """A skier's way down the line, entering it with a head and carrying on past every join with the better head.

    Each join becomes a vertex of the profile at its distance along the line, its height interpolated between the two
    vertices around it, so a join on a vertex adds a step of no length and the line's own vertices keep their heads.

    Args:
        m: The measured line.
        entry_head: The head the skier enters with, m, at most the cruising head.
        joins: The nodes the line passes that other runs reach, with their heads.

    Returns:
        The push, the head and the push so far at every vertex, and the head carried past every join.
    """
    n = m.s.size
    s_all = np.concatenate((m.s, joins.at))
    z_all = np.concatenate((m.z, np.interp(joins.at, m.s, m.z)))
    order = np.argsort(s_all, kind="stable")  # a join at a vertex's distance follows it
    rank = np.empty(order.size, dtype=np.intp)
    rank[order] = np.arange(order.size)
    boost = np.zeros(order.size)
    boost[rank[n:]] = joins.heads
    heads, pushed = _walk(s=s_all[order], z=z_all[order], entry_head=entry_head, boost=boost)
    return Glide(push=float(pushed[-1]), heads=heads[rank[:n]], pushed=pushed[rank[:n]], joined=heads[rank[n:]])


@dataclass
class GlideMemo:
    """Glides by the exact profile glide reads and the exact entry head, across derivations.

    The recurrence is sequential, so a derivation re-walks only the lines whose profile or entry head changed; the
    table keeps what the last derivation used, as the next one repeats it wherever the design stayed.
    """

    table: dict[tuple[bytes, bytes, float], Glide]
    used: set[tuple[bytes, bytes, float]]


def new_glide_memo() -> GlideMemo:
    """An empty memo, one per derive cache."""
    return GlideMemo(table={}, used=set())


def profile_key(*, m: LineMeasure) -> bytes:
    """The identity of a measured line for the glide: its distances and heights, the only inputs glide reads."""
    return np.ascontiguousarray(np.stack([m.s, m.z])).tobytes()


def memo_glide(*, m: LineMeasure, line: bytes, entry_head: float, joins: Joins, memo: GlideMemo) -> Glide:
    """The glide of a measured line entered with a head, computed once per exact profile, head and joins.

    Args:
        m: The measured line.
        line: Its profile key.
        entry_head: The head the skier enters with, m.
        joins: The nodes the line passes that other runs reach, with their heads.
        memo: The memo it is kept in.
    """
    key = (line, np.stack((joins.at, joins.heads)).tobytes(), entry_head)
    memo.used.add(key)
    known = key in memo.table
    if known:
        return memo.table[key]
    elif not known:
        memo.table[key] = glide(m=m, entry_head=entry_head, joins=joins)
        return memo.table[key]
    else:
        assert_never(known)


def prune_glides(*, memo: GlideMemo) -> None:
    """Keep only the glides the last derivation used."""
    for key in [k for k in memo.table if k not in memo.used]:
        del memo.table[key]
    memo.used.clear()


def push_head(*, m: LineMeasure, entry_head: float) -> float:
    """The head a skier entering the line with `entry_head` must add by pushing so as never to stop on it.

    Args:
        m: The measured line.
        entry_head: The head the skier enters with, m.

    Returns:
        The summed push, m of head (0 when the line glides).
    """
    return glide(m=m, entry_head=entry_head, joins=NO_JOINS).push


def glides(*, m: LineMeasure, entry_head: float, rules: Rules) -> bool:
    """Whether a skier keeps moving on the line: its push stays within the terrain's height noise.

    A push within the height noise cannot be told apart from a glide on terrain known only to that height; beyond it
    the skier certainly has to pole or skate, which a generated run never asks for.

    Args:
        m: The measured line.
        entry_head: The head the skier enters with, m.
        rules: The planner rules.
    """
    return push_head(m=m, entry_head=entry_head) <= rules.hubs.level_eps_m


def node_head(*, heads: Mapping[str, float], node: str) -> float:
    """A node's entry head so far: at rest until a run reaches it."""
    if node in heads:
        return heads[node]
    elif node not in heads:
        return AT_REST
    else:
        msg = "unreachable: a node has a head or not"
        raise ValueError(msg)


def entry_heads(
    *, model: Model, graph: SkiGraph, measures: Mapping[str, LineMeasure], memo: GlideMemo
) -> dict[str, float]:
    """The head a skier carries into each node of the design: the best over the runs that pass or end there.

    A run passes every node the resort graph puts on it, its chain nodes and the stops the graph makes of nodes beside
    it, so a run starting at a stop is entered with the head of the run it lies on, and a run passing a node another
    run reaches carries on with the better head. A lift top is left at rest; heads are re-walked until none grows, at
    most once per run of the runs that share nodes with it: a chain repeating no run is no longer, and a mapped cycle
    can gain every lap, so the bound is the run's own group, never the whole design.

    Args:
        model: The design.
        graph: Its resort graph, whose sub-edges hold every node a run passes.
        measures: Every slope's line measure, by slope id.
        memo: The glides kept across derivations, so only a line whose profile or heads changed is re-walked.

    Returns:
        The entry head per node that some run passes or a lift top holds; every other node is at rest.
    """
    tops = {x.top for x in model.lifts.values()}
    heads: dict[str, float] = dict.fromkeys(tops, AT_REST)
    slopes = sorted(model.slopes.values(), key=lambda s: -model.nodes[s.nodes[0]].z)
    lines = {s.id: profile_key(m=measures[s.id]) for s in slopes}
    passes = slope_passes(graph=graph, slopes=slopes, measures=measures)
    for chain in _chains(slopes=slopes, passes=passes):
        readers = _readers(chain=chain, passes=passes)
        # Heads only grow, so a run none of whose nodes gained since its last walk gains nothing walked again.
        stale = {s.id for s in chain}
        rounds = 0
        while stale and rounds < len(chain):
            for s in (s for s in chain if s.id in stale):
                stale.discard(s.id)
                at = passes[s.id]
                g = memo_glide(
                    m=measures[s.id],
                    line=lines[s.id],
                    entry_head=node_head(heads=heads, node=s.nodes[0]),
                    joins=joins_of(passes=at, heads=heads),
                    memo=memo,
                )
                carried = zip(at.nodes, g.joined.tolist(), strict=True)
                gains = {n: h for n, h in carried if n not in tops and h > node_head(heads=heads, node=n)}
                heads.update(gains)
                stale.update(r for n in gains for r in readers[n])
            rounds += 1
    return heads


def _readers(*, chain: list[Slope], passes: Mapping[str, "Passes"]) -> defaultdict[str, set[str]]:
    """Per node, the runs of a group whose walk reads its head: those starting at it and those passing it."""
    readers: defaultdict[str, set[str]] = defaultdict(set)
    for s in chain:
        for n in (s.nodes[0], *passes[s.id].nodes):
            readers[n].add(s.id)
    return readers


@dataclass(frozen=True, eq=False)
class Passes:
    """The nodes a run passes after its start, in order, each with its distance along the run's measured line."""

    nodes: tuple[str, ...]
    at: F64  # m, ascending


def slope_passes(*, graph: SkiGraph, slopes: list[Slope], measures: Mapping[str, LineMeasure]) -> dict[str, Passes]:
    """Per run the graph nodes at the lower ends of its sub-edges, and where along its measured line each lies.

    Args:
        graph: The resort graph.
        slopes: The runs.
        measures: Every run's line measure, by slope id.
    """
    on: dict[str, list[tuple[float, str]]] = {s.id: [] for s in slopes}
    edges = zip(graph.edge_kind, graph.edge_entity, graph.edge_s1.tolist(), graph.edge_v.tolist(), strict=True)
    for entity, s1, v in ((e, s1, v) for kind, e, s1, v in edges if kind == EdgeKind.SLOPE):
        on[entity].append((s1, graph.node_ids[v]))
    out: dict[str, Passes] = {}
    for s in slopes:
        at = sorted(on[s.id])
        pos = np.asarray([x for x, _ in at], dtype=np.float64)
        out[s.id] = Passes(nodes=tuple(n for _, n in at), at=np.interp(pos, slope_arc(slope=s), measures[s.id].s))
    return out


def joins_of(*, passes: Passes, heads: Mapping[str, float]) -> Joins:
    """The joins of a run: the nodes it passes, each with the head the design brings there so far.

    Args:
        passes: The nodes the run passes.
        heads: The entry head per node so far.
    """
    return Joins(
        at=passes.at, heads=np.asarray([node_head(heads=heads, node=n) for n in passes.nodes], dtype=np.float64)
    )


def _chains(*, slopes: list[Slope], passes: Mapping[str, Passes]) -> list[list[Slope]]:
    """The slopes grouped by the nodes they start at or pass, each group in the given order.

    A head travels only along slopes that share nodes, so each group is walked on its own, at most once per slope of
    it: a mapped cycle gains the same laps whatever else the design holds.
    """
    held = [(s.nodes[0], *passes[s.id].nodes) for s in slopes]
    ids = sorted({n for nodes in held for n in nodes})
    at = {n: k for k, n in enumerate(ids)}
    rows = np.repeat(np.arange(len(slopes)), [len(nodes) for nodes in held])
    cols = len(slopes) + np.asarray([at[n] for nodes in held for n in nodes], dtype=np.intp)
    size = len(slopes) + len(ids)
    adj = csr_array((np.ones(rows.size), (rows, cols)), shape=(size, size))
    _, label = connected_components(adj, directed=False)
    groups: dict[int, list[Slope]] = {}
    for s, g in zip(slopes, label[: len(slopes)].tolist(), strict=True):
        groups.setdefault(g, []).append(s)
    return list(groups.values())


def can_glide(*, drop: F64, horizontal: F64, rules: Rules) -> NDArray[np.bool_]:
    """Whether any run between two points could glide: the energy bound of the glide rule, for many pairs at once.

    Friction takes mu of head per horizontal metre (drag and braking more), a run is no shorter than the straight line
    and enters with at most the cruising head, so it glides only on a drop of mu times the distance less noise and head.

    Args:
        drop: The height the run would descend, m.
        horizontal: The horizontal straight-line distance of its ends, m.
        rules: The planner rules.

    Returns:
        Per pair whether a gliding run is possible.
    """
    return np.asarray(drop + rules.hubs.level_eps_m + CRUISE_HEAD_M >= GLIDE_FRICTION * horizontal, dtype=np.bool_)
