# Copyright (c) 2026 Michael Medek
"""How common a generated lift line is among real lifts of its type: tail probabilities and the joint density.

Every factor is the share of real lifts at least as unusual in one measure, so their product has no weight to set; it
ranks designs and never rejects one.
"""

import math

import numpy as np

from skicore.constants import COMMON_EXTREME_PCT, COMMON_PERCENTILES, COMMON_TAIL_PCT, JOINT_MEASURES
from skicore.geo import F64, row_blocks
from skicore.kinds import GENERATABLE, RANGE_MEASURES, LiftMeasure, LiftType
from skicore.rules import LineSample, Quantiles, Rules, generated_share, joint_points

_TOP = COMMON_PERCENTILES - 1  # the p100 entry of a table
_LOG_DECAY = math.log((_TOP - COMMON_TAIL_PCT) / (_TOP - COMMON_EXTREME_PCT))  # the tail mass ratio tail / extreme
_LOW, _LOW_TAIL = _TOP - COMMON_EXTREME_PCT, _TOP - COMMON_TAIL_PCT  # the lower extreme and tail percentiles
_LN2 = math.log(2.0)


def _interior_cdf(*, x: F64, q: Quantiles) -> F64:
    """The distribution function between the percentiles: linear, a run of equal percentiles at its middle share."""
    support, mid = q.cdf_knots
    return np.asarray(np.interp(x, support, mid), dtype=np.float64)


def _log_tail(*, beyond: F64, spread: float, anchor: float) -> F64:
    """The log mass of a tail `beyond` its extreme percentile, from the mass `anchor` the interior leaves there.

    It decays as from the tail to the extreme percentile, joining the interior where it starts and only falling, also
    where tied percentiles end it at another share; with no spread (rejected by the loader for a ranking tail): ln 0.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(math.log(anchor) - beyond / spread * _LOG_DECAY, dtype=np.float64)


def log_lower(*, x: F64, q: Quantiles) -> F64:
    """The log of F(x); below the lower extreme percentile the mass decays as from the tail to the extreme one."""
    v = q.values
    edge = np.asarray([v[_LOW]], dtype=np.float64)
    anchor = _interior_cdf(x=edge, q=q).item(0)
    tail = _log_tail(beyond=v[_LOW] - x, spread=v[_LOW_TAIL] - v[_LOW], anchor=anchor)
    with np.errstate(divide="ignore"):
        inside = np.log(_interior_cdf(x=x, q=q))
    return np.asarray(np.where(x < v[_LOW], tail, inside), dtype=np.float64)


def log_upper(*, x: F64, q: Quantiles) -> F64:
    """The log of S(x) = 1 - F(x); beyond the extreme percentile the mass decays as from the tail to the extreme."""
    v = q.values
    edge = np.asarray([v[COMMON_EXTREME_PCT]], dtype=np.float64)
    anchor = 1.0 - _interior_cdf(x=edge, q=q).item(0)
    spread = v[COMMON_EXTREME_PCT] - v[COMMON_TAIL_PCT]
    tail = _log_tail(beyond=x - v[COMMON_EXTREME_PCT], spread=spread, anchor=anchor)
    with np.errstate(divide="ignore"):
        inside = np.log1p(-_interior_cdf(x=x, q=q))
    return np.asarray(np.where(x > v[COMMON_EXTREME_PCT], tail, inside), dtype=np.float64)


def log_two_sided(*, x: F64, q: Quantiles) -> F64:
    """The log of the two-sided tail probability min(1, 2 min(F, S))."""
    return np.asarray(np.minimum(0.0, _LN2 + np.minimum(log_lower(x=x, q=q), log_upper(x=x, q=q))), dtype=np.float64)


def line_log_commonness(*, lift_type: LiftType, measures: dict[LiftMeasure, F64], rules: Rules) -> F64:
    """The log commonness ln C of lines served by one type.

    The least common of length, inclination and vertical (two of them fix the third, so they count once) times the
    one-sided tails of the station slopes, the top elevation and the sag.

    Args:
        lift_type: A generatable type.
        measures: Every line measure, one array each.
        rules: The learned rules.

    Returns:
        ln C per line, at most 0.
    """
    table = rules.commonness.lifts[lift_type]
    ranges = np.minimum.reduce([log_two_sided(x=measures[m], q=table[m]) for m in RANGE_MEASURES])
    rest = [log_upper(x=measures[m], q=table[m]) for m in LiftMeasure if m not in RANGE_MEASURES]
    return np.asarray(ranges + np.sum(rest, axis=0), dtype=np.float64)


def log_joint_density(*, sample: LineSample, length: F64, vertical: F64) -> F64:
    """Ln of the joint density of the log length and the vertical among a type's real lifts, at each line.

    A Gaussian kernel estimate whose kernel covariance is the sample covariance by Scott's rule; the two measures are
    dependent (long lines rise more), so they enter jointly, never as separate tails.

    Args:
        sample: The type's real lines.
        length: The lines' horizontal lengths, m, each > 0.
        vertical: Their verticals, m.
    """
    chol, white = sample.chol, sample.white
    n = len(white)
    query = np.linalg.solve(chol, joint_points(length=length, vertical=vertical).T).T
    log_norm = -math.log(n) - JOINT_MEASURES / 2 * math.log(2 * math.pi) - float(np.sum(np.log(np.diag(chol))))
    out = np.empty(len(query), dtype=np.float64)
    for block in row_blocks(rows=len(query), values_per_row=JOINT_MEASURES * n):
        # The two whitened coordinates' squared differences, added as the sum over them adds a pair.
        e = -0.5 * ((query[block, 0, None] - white[None, :, 0]) ** 2 + (query[block, 1, None] - white[None, :, 1]) ** 2)
        top = np.max(e, axis=1)
        out[block] = top + np.log(np.sum(np.exp(e - top[:, None]), axis=1))
    return out + log_norm


def log_type_posterior(*, lift_type: LiftType, length: F64, vertical: F64, rules: Rules) -> F64:
    """ln(pi f) of lines served by one type: its learned share times the joint density of its real lifts there.

    Args:
        lift_type: A generatable type.
        length: The lines' horizontal lengths, m, each > 0.
        vertical: Their verticals, m.
        rules: The learned rules.

    Returns:
        The log posterior per line, up to a constant shared by every type.
    """
    density = log_joint_density(sample=rules.commonness.joint[lift_type], length=length, vertical=vertical)
    return np.asarray(math.log(generated_share(rules=rules, lift_type=lift_type)) + density, dtype=np.float64)


def types_by_posterior(*, types: list[LiftType], length: F64, vertical: F64, rules: Rules) -> dict[LiftType, float]:
    """Types of one line, best first, with their log posteriors; of equal ones the earlier generatable type first.

    Args:
        types: Generatable types.
        length: The line's horizontal length, (1,) m, > 0.
        vertical: Its vertical, (1,) m.
        rules: The learned rules.
    """
    post = {t: log_type_posterior(lift_type=t, length=length, vertical=vertical, rules=rules).item(0) for t in types}
    return {t: post[t] for t in sorted(types, key=lambda t: (-post[t], GENERATABLE.index(t)))}


def log_low(*, x: F64, q: Quantiles) -> F64:
    """The log of the lower half of the two-sided tail probability, min(1, 2 F): rare only where small."""
    return np.asarray(np.minimum(0.0, _LN2 + log_lower(x=x, q=q)), dtype=np.float64)
