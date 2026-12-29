# Copyright (c) 2026 Michael Medek
"""The two lasso tools, which both hand out route batches.

🤝 Connect joins the resorts the lasso touches into one network by slopes and uphill lifts; 🪄 Extend fills the lasso
with every valid system that grows the networks it touches.
"""

from collections.abc import Generator
from dataclasses import dataclass
from typing import assert_never

import numpy as np

from skicore.connect import MIN_NETWORKS, components, connect_networks, ride_design_pistes
from skicore.derive import DeriveCache, measure_slope, slope_class
from skicore.errors import Done, Refusal
from skicore.fields import PlanGrid, lasso_fits, plan_grid
from skicore.geo import F64, LocalFrame, frame_for
from skicore.kinds import GENERATABLE, Outcome, RefusalReason, RunClass
from skicore.landing import points_z
from skicore.model import Model
from skicore.patterns import is_black
from skicore.polyline import distinct_points
from skicore.progress import Progress
from skicore.propose import (
    Ctx,
    Proposal,
    RouteBatch,
    build_loop,
    design_networks,
    lasso_networks,
    on_their_nodes,
    runs_serve,
    ways_back,
)
from skicore.rules import Rules
from skicore.terrain import DemWindow

# A polygon needs three distinct vertices; a closing vertex repeats the first, so two vertices can be closed.
_MIN_POLYGON_VERTICES = 3
_MIN_CLOSABLE_VERTICES = 2


@dataclass(frozen=True, eq=False)
class Lasso:
    """An admitted lasso: a polygon in its own frame, an Extend lasso one whose planning grid fits the memory budget."""

    ll: F64  # distinct vertices as (lon, lat) rows, without a closing vertex
    frame: LocalFrame
    xy: F64  # the vertices in the frame


@dataclass(frozen=True, eq=False)
class LassoInputs:
    """What both lasso tools plan from: the design, the admitted lasso and the session's terrain, rules and cache."""

    model: Model  # the current design
    lasso: Lasso
    window: DemWindow  # the terrain window holding the lasso
    rules: Rules
    cache: DeriveCache


def empty_reason(*, connecting: bool) -> RefusalReason:
    """The refusal of a lasso tool itself for a lasso with nothing to work on."""
    if connecting:
        return RefusalReason.NOTHING_TO_CONNECT
    elif not connecting:
        return RefusalReason.NO_VALID_EXTENSION
    else:
        assert_never(connecting)


def admit_lasso(*, model: Model, lasso: F64, rules: Rules, connecting: bool) -> Done[Lasso] | Refusal:
    """Admit a lasso on what needs no terrain: its shape, a design with lifts and its planning grid's size.

    Args:
        model: The current design.
        lasso: Lasso vertices as (lon, lat) rows.
        rules: The planner rules.
        connecting: Whether the lasso is for Connect rather than Extend.

    Returns:
        The lasso, or the refusal of one that is no polygon, of a design without lifts, or of an Extend lasso whose
        planning grid exceeds the memory budget.
    """
    ll = distinct_points(lonlat=lasso)
    if len(ll) >= _MIN_CLOSABLE_VERTICES and np.array_equal(ll[0], ll[-1]):
        ll = ll[:-1]
    elif not (len(ll) >= _MIN_CLOSABLE_VERTICES and np.array_equal(ll[0], ll[-1])):
        pass  # the other case leaves everything as it is
    else:
        msg = "unreachable: the condition holds or not"
        raise ValueError(msg)
    polygon = len(ll) >= _MIN_POLYGON_VERTICES and bool(model.lifts)
    if not polygon:
        return Refusal(reason=empty_reason(connecting=connecting), detail={})
    elif polygon:
        return _fitting(ll=ll, rules=rules, connecting=connecting)
    else:
        assert_never(polygon)


def _fitting(*, ll: F64, rules: Rules, connecting: bool) -> Done[Lasso] | Refusal:
    """The lasso of a polygon, or the refusal of an Extend lasso whose planning grid exceeds the memory budget.

    Owner rule: Connect refuses a lasso only where it holds nodes of fewer than two resorts or not even a placed lift
    fits, so a Connect lasso beyond the budget plans on no cell and joins by its placed lifts alone.
    """
    frame = frame_for(lonlat=ll)
    lasso_xy = frame.xy_of(lonlat=ll)
    admitted = connecting or lasso_fits(lasso_xy=lasso_xy, rules=rules)
    if not admitted:
        return Refusal(reason=RefusalReason.LASSO_TOO_LARGE, detail={})
    elif admitted:
        return Done(value=Lasso(ll=ll, frame=frame, xy=lasso_xy))
    else:
        assert_never(admitted)


def _context(*, inputs: LassoInputs, connecting: bool) -> Done[Ctx] | Refusal:
    """The planning context of an admitted lasso.

    Args:
        inputs: The design, the admitted lasso and the session's terrain, rules and cache.
        connecting: Whether the lasso is for Connect rather than Extend.

    Returns:
        The context, or the refusal of a lasso that touches no network, or of an Extend lasso that leaves the terrain
        or holds no planning cell.
    """
    empty = empty_reason(connecting=connecting)
    if connecting:
        # Owner rule: Connect plans a lasso partly off the terrain on its known cells, and one without a planning cell
        # by its placed lifts alone, so it refuses only a lasso with nothing to connect or room for no placed lift.
        return _anchored(inputs=inputs, pg=_grid_of(inputs=inputs), empty=empty)
    elif not connecting:
        return _extending(inputs=inputs, empty=empty)
    else:
        assert_never(connecting)


def _grid_of(*, inputs: LassoInputs) -> PlanGrid:
    """The planning grid of an admitted lasso."""
    return plan_grid(window=inputs.window, frame=inputs.lasso.frame, lasso_xy=inputs.lasso.xy, rules=inputs.rules)


def _extending(*, inputs: LassoInputs, empty: RefusalReason) -> Done[Ctx] | Refusal:
    """The planning context of an Extend lasso, or the refusal of one that leaves the terrain or holds no cell."""
    if points_z(window=inputs.window, lonlat=inputs.lasso.ll) is None:
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    elif (pg := _grid_of(inputs=inputs)).n == 0:
        return Refusal(reason=empty, detail={})
    elif pg.n != 0:
        return _anchored(inputs=inputs, pg=pg, empty=empty)
    else:
        msg = "unreachable: the planning grid holds cells or none"
        raise ValueError(msg)


def _anchored(*, inputs: LassoInputs, pg: PlanGrid, empty: RefusalReason) -> Done[Ctx] | Refusal:
    """The planning context of a lasso, or the refusal of one touching no network."""
    model, window, rules = inputs.model, inputs.window, inputs.rules
    frame, lasso_xy = inputs.lasso.frame, inputs.lasso.xy
    networks = design_networks(model=model, window=window, rules=rules)
    anchors = lasso_networks(model=model, networks=networks, frame=frame, lasso_xy=lasso_xy)
    if not anchors:
        return Refusal(reason=empty, detail={})
    elif anchors:
        return _ctx(inputs=inputs, pg=pg, networks=networks, anchors=anchors)
    else:
        msg = "unreachable: the lasso touches networks or none"
        raise ValueError(msg)


def _ctx(
    *, inputs: LassoInputs, pg: PlanGrid, networks: tuple[frozenset[str], ...], anchors: frozenset[str]
) -> Done[Ctx]:
    """The planning context of a lasso that touches networks."""
    model, window, rules = inputs.model, inputs.window, inputs.rules
    frame, lasso_xy = inputs.lasso.frame, inputs.lasso.xy
    return Done(
        value=Ctx(
            model=model,
            window=window,
            rules=rules,
            frame=frame,
            lasso_xy=lasso_xy,
            pg=pg,
            cache=inputs.cache,
            proposals=[],
            n_generated=dict.fromkeys(GENERATABLE, 0),
            routed={},
            searches={},
            snapped={},
            lifts={},
            types={},
            gates={},
            entries={},
            grown={},
            connectors={},
            pistes={},
            braids={},
            served_before=runs_serve(pg=pg, frame=frame, model=model, rules=rules),
            anchors=anchors,
            networks=networks,
            black=design_black(model=model, window=window, rules=rules, cache=inputs.cache),
        )
    )


def design_classes(*, model: Model, window: DemWindow, rules: Rules, cache: DeriveCache) -> dict[str, RunClass]:
    """Every run's class as the design reads it: its published or set difficulty, otherwise its terrain's class.

    Args:
        model: The design.
        window: The terrain window.
        rules: The planner rules.
        cache: The session's derivation cache, which holds every slope's measure.

    Returns:
        The class of every slope, by id.
    """
    return {
        s.id: slope_class(slope=s, m=measure_slope(slope=s, window=window, rules=rules, cache=cache), rules=rules)
        for s in model.slopes.values()
    }


def design_black(*, model: Model, window: DemWindow, rules: Rules, cache: DeriveCache) -> frozenset[str]:
    """The design's black runs: their class as the design reads it is black.

    Args:
        model: The design.
        window: The terrain window.
        rules: The planner rules.
        cache: The session's derivation cache, which holds every slope's measure.
    """
    classes = design_classes(model=model, window=window, rules=rules, cache=cache)
    return frozenset(s for s, c in classes.items() if is_black(run_class=c))


def extend(
    *, inputs: LassoInputs, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], Done[list[Proposal]] | Refusal]:
    """The best-ranked valid systems in the lasso, admitted until it is served as real domains are.

    Args:
        inputs: The design, the lasso and the session's terrain, rules and cache.
        progress: The progress reporter.

    Returns:
        The proposals, or the refusal when no valid extension exists.

    Yields:
        Route batches, answered with the routed lines.
    """
    made = _context(inputs=inputs, connecting=False)
    if made.kind == Outcome.REFUSED:
        return made
    elif made.kind == Outcome.DONE:
        ctx = made.value
        yield from build_loop(ctx=ctx, progress=progress)
        if not ctx.proposals:
            return Refusal(reason=empty_reason(connecting=False), detail={})
        elif ctx.proposals:
            return Done(value=ways_back(ctx=ctx, proposals=on_their_nodes(model=ctx.model, proposals=ctx.proposals)))
        else:
            msg = "unreachable: the extension proposes systems or none"
            raise ValueError(msg)
    else:
        assert_never(made)


def connect(
    *, inputs: LassoInputs, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], Done[list[Proposal]] | Refusal]:
    """The joining of the networks the lasso touches into one, as proposals.

    Args:
        inputs: The design, the lasso and the session's terrain, rules and cache.
        progress: The progress reporter.

    Returns:
        The proposals, or the refusal when the lasso touches fewer than two networks or not even two-way lifts fit
        inside it between them.

    Yields:
        Route batches, answered with the routed lines.
    """
    made = _context(inputs=inputs, connecting=True)
    if made.kind == Outcome.REFUSED:
        return made
    elif made.kind == Outcome.DONE:
        joined = yield from _join(ctx=made.value, model=inputs.model, progress=progress)
        return joined
    else:
        assert_never(made)


def _join(
    *, ctx: Ctx, model: Model, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], Done[list[Proposal]] | Refusal]:
    """The joining of the networks of a planning context, refused when it touches fewer than two."""
    few = len(components(ctx=ctx, model=model)) < MIN_NETWORKS
    if few:
        return Refusal(reason=empty_reason(connecting=True), detail={})
    elif not few:
        joined = yield from connect_networks(ctx=ctx, progress=progress)
        if joined:
            ridden = ride_design_pistes(ctx=ctx, proposals=ctx.proposals)
            return Done(value=ways_back(ctx=ctx, proposals=on_their_nodes(model=ctx.model, proposals=ridden)))
        elif not joined:
            return Refusal(reason=RefusalReason.NO_LIFT_FITS, detail={})
        else:
            assert_never(joined)
    else:
        assert_never(few)
