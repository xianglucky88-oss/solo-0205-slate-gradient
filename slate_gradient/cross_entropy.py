from math import fsum, isfinite
from .logspace import log_partition
from .point_target import relevance_distribution
from .result import Objective

def cross_entropy(rows):
    target = relevance_distribution(rows)
    if not any(target):
        return Objective(0.0, {row.item: 0.0 for row in rows}, 0.0)
    peak, residual, probs = log_partition([row.score for row in rows])
    loss = fsum(t * (peak - row.score + residual) for t, row in zip(target, rows) if t)
    if not isfinite(loss):
        raise ValueError('score difference exceeds numerical range')
    return Objective(loss, {row.item: p - t for row, p, t in zip(rows, probs, target)}, 1.0)
