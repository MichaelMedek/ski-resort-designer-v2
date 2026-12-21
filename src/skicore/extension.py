# Copyright (c) 2026 Michael Medek
"""The two lasso tools, which both hand out route batches.

🤝 Connect joins the resorts the lasso touches into one network by slopes and uphill lifts; 🪄 Extend fills the lasso
with every valid system that grows the networks it touches.
"""

from collections.abc import Generator
from dataclasses import dataclass

import numpy as np

from skicore.connect import MIN_NETWORKS, components, connect_networks
from skicore.derive import DeriveCache
from skicore.errors import Refusal
from skicore.fields import lasso_fits, plan_grid
from skicore.geo import F64, frame_for
from skicore.kinds import GENERATABLE, RefusalReason
from skicore.model import Model
from skicore.progress import Progress
from skicore.propose import Ctx, Proposal, RouteBatch, build_loop, design_networks, lasso_networks, working_model
from skicore.rules import Rules
from skicore.terrain import DemWindow, elevation

# A polygon needs three distinct vertices; a closing vertex repeats the first, so two vertices can be closed.
_MIN_POLYGON_VERTICES = 3
_MIN_CLOSABLE_VERTICES = 2


@dataclass(frozen=True, eq=False)
class LassoInputs:
    """What both lasso tools plan from: the design, the lasso and the session's terrain, rules and cache."""

    model: Model  # the current design
    lasso: F64  # lasso vertices as (lon, lat) rows
    window: DemWindow  # the terrain window holding the lasso
    rules: Rules
    cache: DeriveCache


def _context(*, inputs: LassoInputs, empty: RefusalReason) -> Ctx | Refusal:
    """The planning context of a lasso.

    Args:
        inputs: The design, the lasso and the session's terrain, rules and cache.
        empty: The refusal of the tool itself for a lasso with nothing to work on.

    Returns:
        The context, or the refusal of a lasso that is no polygon, leaves the terrain, exceeds the planning memory
        budget, or touches no network.
    """
    model, window, rules = inputs.model, inputs.window, inputs.rules
    ll = np.asarray(inputs.lasso, dtype=np.float64).reshape(-1, 2)
    ll = ll[np.concatenate([[True], np.any(np.diff(ll, axis=0) != 0, axis=1)])]
    if len(ll) >= _MIN_CLOSABLE_VERTICES and np.array_equal(ll[0], ll[-1]):
        ll = ll[:-1]
    if len(ll) < _MIN_POLYGON_VERTICES or not model.lifts:
        return Refusal(reason=empty, detail={})
    if not np.isfinite(elevation(window=window, lon=ll[:, 0], lat=ll[:, 1])).all():
        return Refusal(reason=RefusalReason.OUTSIDE_TERRAIN, detail={})
    frame = frame_for(lonlat=ll)
    lasso_xy = frame.xy_of(lonlat=ll)
    if not lasso_fits(lasso_xy=lasso_xy, rules=rules):
        return Refusal(reason=RefusalReason.LASSO_TOO_LARGE, detail={})
    pg = plan_grid(window=window, frame=frame, lasso_xy=lasso_xy, rules=rules)
    if pg.n == 0:
        return Refusal(reason=empty, detail={})
    networks = design_networks(model=model, window=window, rules=rules)
    anchors = lasso_networks(model=model, networks=networks, frame=frame, lasso_xy=lasso_xy)
    if not anchors:
        return Refusal(reason=empty, detail={})
    return Ctx(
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
        anchors=anchors,
        networks=networks,
    )


def extend(
    *, inputs: LassoInputs, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], list[Proposal] | Refusal]:
    """Every valid system in the lasso, ranked.

    Args:
        inputs: The design, the lasso and the session's terrain, rules and cache.
        progress: The progress reporter.

    Returns:
        The proposals, or the refusal when no valid extension exists.

    Yields:
        Route batches, answered with the routed lines.
    """
    ctx = _context(inputs=inputs, empty=RefusalReason.NO_VALID_EXTENSION)
    if isinstance(ctx, Refusal):
        return ctx
    yield from build_loop(ctx=ctx, progress=progress)
    if not ctx.proposals:
        return Refusal(reason=RefusalReason.NO_VALID_EXTENSION, detail={})
    return ctx.proposals


def connect(
    *, inputs: LassoInputs, progress: Progress
) -> Generator[RouteBatch, list[F64 | None], list[Proposal] | Refusal]:
    """The joining of the networks the lasso touches into one, as proposals.

    Args:
        inputs: The design, the lasso and the session's terrain, rules and cache.
        progress: The progress reporter.

    Returns:
        The proposals, or the refusal when the lasso touches fewer than two networks, is too large to plan, or no
        chain of systems inside it joins them.

    Yields:
        Route batches, answered with the routed lines.
    """
    ctx = _context(inputs=inputs, empty=RefusalReason.NOTHING_TO_CONNECT)
    if isinstance(ctx, Refusal):
        return ctx
    model = inputs.model
    if len(components(ctx=ctx, model=model)) < MIN_NETWORKS:
        return Refusal(reason=RefusalReason.NOTHING_TO_CONNECT, detail={})
    yield from connect_networks(ctx=ctx, progress=progress)
    if len(components(ctx=ctx, model=working_model(base=model, proposals=ctx.proposals))) > 1:
        return Refusal(reason=RefusalReason.NO_CONNECTION, detail={})
    return ctx.proposals
