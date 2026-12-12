from math import fsum, isfinite
from .logspace import log_partition
from .point_target import relevance_distribution
from .result import Objective

def _terms(rows, target, peak, residual, scale):
    for t, row in zip(target, rows):
        if not t:
            continue
        factor = t * scale
        gap = peak - row.score
        if isfinite(gap):
            yield factor * (gap + residual)
        else:
            # The score gap overflowed: scale the scores before subtracting.
            yield (peak * factor - row.score * factor) + residual * factor

def cross_entropy(rows):
    target = relevance_distribution(rows)
    if not any(target):
        return Objective(0.0, {row.item: 0.0 for row in rows}, 0.0)
    peak, residual, probs = log_partition([row.score for row in rows])
    try:
        loss = fsum(_terms(rows, target, peak, residual, 1.0))
    except OverflowError:
        loss = float('inf')
    return Objective(loss, {row.item: p - t for row, p, t in zip(rows, probs, target)}, 1.0)

def scaled_loss(rows, scale):
    """Cross-entropy query loss multiplied by ``scale``, without intermediate overflow."""
    target = relevance_distribution(rows)
    if not any(target):
        return 0.0
    peak, residual, _ = log_partition([row.score for row in rows])
    try:
        return fsum(_terms(rows, target, peak, residual, scale))
    except OverflowError:
        return float('inf')
