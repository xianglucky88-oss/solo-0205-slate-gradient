from math import exp, fsum, isfinite

from .listwise import listwise
from .ordering import ideal
from .result import Objective
from .tied_core import group_dp

MAX_TIE_GROUP = 16


def _level_groups(ordered):
    groups = []
    for row in ordered:
        if groups and groups[-1][0] == row.relevance:
            groups[-1][1].append(row)
        else:
            groups.append((row.relevance, [row]))
    return groups


def _check_groups(groups):
    for _, members in groups:
        if len(members) > MAX_TIE_GROUP:
            raise ValueError('tie group exceeds 16 items')


def _solve(ordered, groups, us):
    """Assemble the tied likelihood, its gradient and its directional rates.

    ``us`` is None or one score-direction value per row of ``ordered``.
    Returns ``(mass, loss, gradient, hvp)`` with dictionaries keyed by
    item; ``hvp`` is None when no direction is given. Gradients build on
    positive posterior expectations only, so no cancellation can blow
    up: for each candidate the score gradient is ``-(weight - t)/mass``
    where ``t`` is the posterior expected weighted inverse remaining
    mass over the stages up to its own selection.
    """
    mass = fsum(row.weight for _, members in groups[:-1] for row in members)
    if not mass:
        zero = {row.item: 0.0 for row in ordered}
        return 0.0, 0.0, zero, (dict(zero) if us is not None else None)
    gmax = [max(row.score for row in members) for _, members in groups]
    peaks = [0.0] * len(groups)
    peak = gmax[-1]
    for k in range(len(groups) - 1, -1, -1):
        peak = gmax[k] if gmax[k] > peak else peak
        peaks[k] = peak
    flat_scores = [row.score for _, members in groups for row in members]
    log_fs, lqnots, lqnot_dots, lqsums, lqsum_dots = [], [], [], [], []
    start = 0
    for k, (_, members) in enumerate(groups):
        stop = start + len(members)
        later_scores = flat_scores[stop:]
        later_us = us[stop:] if us is not None else None
        shift = peaks[k]
        rnext = fsum(exp(score - shift) for score in later_scores)
        if us is None:
            rnext_dot = 0.0
        else:
            rnext_dot = fsum(exp(score - shift) * u for score, u in zip(later_scores, later_us))
        log_f, log_f_dot, lqnot, lqnot_dot, lqsum, lqsum_dot = group_dp(
            [row.score for row in members],
            [row.weight for row in members],
            us[start:stop] if us is not None else None,
            rnext,
            rnext_dot,
            shift,
            later_scores,
            later_us,
        )
        log_fs.append(log_f)
        lqnots.append(lqnot)
        lqnot_dots.append(lqnot_dot)
        lqsums.append(lqsum)
        lqsum_dots.append(lqsum_dot)
        start = stop
    loss = -fsum(log_fs) / mass
    gradient = {}
    hvp = {} if us is not None else None
    start = 0
    for k, (_, members) in enumerate(groups):
        peak = peaks[k]
        for i, row in enumerate(members):
            t = exp(row.score - peak + lqnots[k][i])
            t += fsum(exp(row.score - peaks[kp] + lqsums[kp]) for kp in range(k))
            gradient[row.item] = -(row.weight - t) / mass
            if us is not None:
                u = us[start + i]
                td = t * u
                td += exp(row.score - peak + lqnots[k][i]) * lqnot_dots[k][i]
                td += fsum(
                    exp(row.score - peaks[kp] + lqsums[kp]) * lqsum_dots[kp] for kp in range(k)
                )
                hvp[row.item] = td / mass
        start += len(members)
    if not isfinite(loss) or any(not isfinite(value) for value in gradient.values()):
        raise ValueError('score difference exceeds numerical range')
    if us is not None and any(not isfinite(value) for value in hvp.values()):
        raise ValueError('curvature exceeds numerical range')
    return mass, loss, gradient, hvp


def tied(rows):
    """Weighted tied-ranking listwise objective.

    All complete orderings that respect the relevance levels count as
    one event; the loss is the negative log of its weighted
    Plackett-Luce likelihood, normalized like the plain listwise
    objective, which is used directly when no relevance level ties.
    """
    ordered = ideal(rows)
    groups = _level_groups(ordered)
    if all(len(members) == 1 for _, members in groups):
        return listwise(rows)
    _check_groups(groups)
    mass, loss, gradient, _ = _solve(ordered, groups, None)
    return Objective(loss, gradient, mass)
