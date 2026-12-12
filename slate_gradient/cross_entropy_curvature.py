from math import fsum, isfinite

from .logspace import log_partition
from .point_target import relevance_distribution


def cross_entropy_curvature(rows, direction):
    """Apply the softmax cross-entropy score Hessian to a direction keyed by item."""
    keys = [row.item for row in rows]
    if len(set(keys)) != len(keys) or set(keys) != direction.keys():
        raise ValueError('direction must cover each unique item exactly once')
    if any(not isfinite(direction[key]) for key in keys):
        raise ValueError('direction must be finite')
    target = relevance_distribution(rows)
    if not any(target):
        return dict.fromkeys(keys, 0.0)
    _, _, probs = log_partition([row.score for row in rows])
    mean = fsum(p * direction[row.item] for row, p in zip(rows, probs))
    return {row.item: p * (direction[row.item] - mean) for row, p in zip(rows, probs)}
