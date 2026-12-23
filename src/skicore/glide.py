# Copyright (c) 2026 Michael Medek
"""The glide rule: a skier on a run never has to push more than the terrain can resolve.

The energy head h = v^2 / 2g follows the run with friction and drag, capped at the cruising speed; a run enters with the
head carried in from arriving runs (at rest at a lift top), and glides when its pushes where h < 0 stay within noise.
"""

from collections.abc import Mapping
from dataclasses import dataclass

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
    """A skier's way down one line: the summed push and the head at every vertex."""

    push: float  # m of head
    heads: F64  # per vertex, m


def _segments(*, m: LineMeasure) -> tuple[F64, F64, F64]:
    """Per segment its exact head update h -> k + (h - k) e, and its slope length.

    Along the slope length L the head follows dh/dl = a - beta h with a = (drop - mu ds) / L, so k = a / beta is the
    head the segment tends to and e = exp(-beta L); a segment of zero length leaves the head as it is.

    Returns:
        k, e and the slope length L per segment.
    """
    ds = np.diff(m.s)
    dz = np.diff(m.z)
    slope_len = np.hypot(ds, dz)
    a = np.divide(-dz - GLIDE_FRICTION * ds, slope_len, out=np.zeros_like(slope_len), where=slope_len > 0.0)
    return a / DRAG_PER_M, np.exp(-DRAG_PER_M * slope_len), slope_len


def glide(*, m: LineMeasure, entry_head: float) -> Glide:
    """A skier's way down the line, entering it with a head.

    Only the clamps between 0 and the cruising head chain the vectorised segment updates, one scalar step each. A
    head falling below zero reaches it after l0 = ln((k - h) / k) / beta; the skier pushes beta k per metre after.

    Args:
        m: The measured line.
        entry_head: The head the skier enters with, m, at most the cruising head.

    Returns:
        The push and the head at every vertex.
    """
    k_arr, e_arr, len_arr = _segments(m=m)
    beta = DRAG_PER_M
    h = min(entry_head, CRUISE_HEAD_M)
    heads = [h]
    push = 0.0
    for k, e, slope_len in zip(k_arr.tolist(), e_arr.tolist(), len_arr.tolist(), strict=True):
        h_end = k + (h - k) * e
        stalls = h_end < 0.0
        if stalls:
            push += -beta * k * (slope_len - float(np.log((k - h) / k)) / beta)
            h = 0.0
        elif not stalls:
            h = min(h_end, CRUISE_HEAD_M)
        else:
            msg = "unreachable: a segment stalls or not"
            raise ValueError(msg)
        heads.append(h)
    return Glide(push=push, heads=np.asarray(heads, dtype=np.float64))


@dataclass
class GlideMemo:
    """Glides by the exact profile glide reads and the exact entry head, across derivations.

    The recurrence is sequential, so a derivation re-walks only the lines whose profile or entry head changed; the
    table keeps what the last derivation used, as the next one repeats it wherever the design stayed.
    """

    table: dict[tuple[bytes, float], Glide]
    used: set[tuple[bytes, float]]


def new_glide_memo() -> GlideMemo:
    """An empty memo, one per derive cache."""
    return GlideMemo(table={}, used=set())


def profile_key(*, m: LineMeasure) -> bytes:
    """The identity of a measured line for the glide: its distances and heights, the only inputs glide reads."""
    return np.ascontiguousarray(np.stack([m.s, m.z])).tobytes()


def memo_glide(*, m: LineMeasure, line: bytes, entry_head: float, memo: GlideMemo) -> Glide:
    """The glide of a measured line entered with a head, computed once per exact profile and head.

    Args:
        m: The measured line.
        line: Its profile key.
        entry_head: The head the skier enters with, m.
        memo: The memo it is kept in.
    """
    key = (line, entry_head)
    memo.used.add(key)
    if key not in memo.table:
        memo.table[key] = glide(m=m, entry_head=entry_head)
    return memo.table[key]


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
    return glide(m=m, entry_head=entry_head).push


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
    it, so a run starting at a stop is entered with the head of the run it lies on. A lift top is left at rest; heads
    are re-walked until none grows, at most once per run of the runs that share nodes with it: a chain repeating no run
    is no longer, and a mapped cycle can gain every lap, so the bound is the run's own group, never the whole design.

    Args:
        model: The design.
        graph: Its resort graph, whose sub-edges hold every node a run passes.
        measures: Every slope's line measure, by slope id.
        memo: The glides kept across derivations, so only a line whose profile or entry head changed is re-walked.

    Returns:
        The entry head per node that some run passes or a lift top holds; every other node is at rest.
    """
    tops = {x.top for x in model.lifts.values()}
    heads: dict[str, float] = dict.fromkeys(tops, AT_REST)
    slopes = sorted(model.slopes.values(), key=lambda s: -model.nodes[s.nodes[0]].z)
    lines = {s.id: profile_key(m=measures[s.id]) for s in slopes}
    passes = _passes(graph=graph, slopes=slopes)
    for chain in _chains(slopes=slopes, passes=passes):
        grew, rounds = True, 0
        while grew and rounds < len(chain):
            grew = False
            for s in chain:
                entry = node_head(heads=heads, node=s.nodes[0])
                along = memo_glide(m=measures[s.id], line=lines[s.id], entry_head=entry, memo=memo).heads
                for node, h in zip(passes[s.id].nodes, _heads_at(along=along, at=passes[s.id]), strict=True):
                    if node not in tops and h > node_head(heads=heads, node=node):
                        heads[node] = h
                        grew = True
            rounds += 1
    return heads


@dataclass(frozen=True, eq=False)
class _Passes:
    """The nodes a run passes after its start, in order, each with the vertices of the run's line around it."""

    nodes: tuple[str, ...]
    below: NDArray[np.intp]  # the last vertex at or before each node
    exact: NDArray[np.bool_]  # whether the node lies on that vertex


def _passes(*, graph: SkiGraph, slopes: list[Slope]) -> dict[str, _Passes]:
    """Per run the graph nodes at the lower ends of its sub-edges, and where along its line each lies."""
    on: dict[str, list[tuple[float, str]]] = {s.id: [] for s in slopes}
    for kind, entity, s1, v in zip(
        graph.edge_kind, graph.edge_entity, graph.edge_s1.tolist(), graph.edge_v.tolist(), strict=True
    ):
        if kind == EdgeKind.SLOPE:
            on[entity].append((s1, graph.node_ids[v]))
    out: dict[str, _Passes] = {}
    for s in slopes:
        arc = slope_arc(slope=s)
        at = sorted(on[s.id])
        pos = np.asarray([x for x, _ in at], dtype=np.float64)
        below = np.clip(np.searchsorted(arc, pos, side="right") - 1, 0, arc.size - 1).astype(np.intp)
        out[s.id] = _Passes(nodes=tuple(n for _, n in at), below=below, exact=arc[below] == pos)
    return out


def _heads_at(*, along: F64, at: _Passes) -> list[float]:
    """The head a run carries at each node it passes: at a vertex its head there, between two vertices the lower.

    Along one step the head changes monotonically, so the lower of its two ends is a bound it never falls below.
    """
    upper = np.minimum(at.below + 1, along.size - 1)
    out: list[float] = np.where(at.exact, along[at.below], np.minimum(along[at.below], along[upper])).tolist()
    return out


def _chains(*, slopes: list[Slope], passes: Mapping[str, _Passes]) -> list[list[Slope]]:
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
