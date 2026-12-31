# Copyright (c) 2026 Michael Medek
"""The network a junction's signs read: the slopes and walks a skier takes between lifts, and every boarding.

A sign's boards list the lifts each of its runs leads to by the route planner's cost of a slope and of a walk, so a
walk weighs on a sign as it weighs on a route.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from skicore.derive import Derived
from skicore.geo import F64
from skicore.graph import EdgeKind, SkiGraph
from skicore.route_plan import walk_cost

# The edges a skier moves on to the next lift without riding one, and the rides a guest boards.
GROUND = frozenset({EdgeKind.SLOPE, EdgeKind.WALK})
RIDES = frozenset({EdgeKind.LIFT, EdgeKind.LIFT_DOWN})


@dataclass(frozen=True)
class Ground:
    """The network a sign reads: the ski graph, every edge's cost and every boarding the design allows.

    Attributes:
        graph: The ski graph.
        cost: Every edge's cost as the route planner weighs a slope and a walk, m; a ride's is its length.
        boards: The lift id of each boarding edge: a ride up from a bottom, or down from the top of a two-way lift.
        nodes: The node each boarding edge leaves, (b,).
    """

    graph: SkiGraph
    cost: F64
    boards: NDArray[np.str_]
    nodes: NDArray[np.int64]


def ground_of(*, derived: Derived) -> Ground:
    """The network the signs read, from the design's derivation.

    Args:
        derived: The design's derivation.
    """
    g = derived.graph
    rides = np.flatnonzero(g.of_kind(kinds=RIDES))
    return Ground(
        graph=g,
        cost=np.where(g.of_kind(kinds=(EdgeKind.WALK,)), walk_cost(length=g.edge_length), g.edge_length),
        boards=np.asarray([g.edge_entity[e] for e in rides.tolist()], dtype=np.str_),
        nodes=g.edge_u[rides],
    )
