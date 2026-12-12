from math import exp, fsum, isfinite

from .gradient import Accumulator
from .pair_cases import preferences


def pairwise_curvature(rows, direction):
    """Apply the pairwise logistic score Hessian to a direction keyed by item."""
    keys = [row.item for row in rows]
    if len(set(keys)) != len(keys) or set(keys) != direction.keys():
        raise ValueError('direction must cover each unique item exactly once')
    if any(not isfinite(direction[key]) for key in keys):
        raise ValueError('direction must be finite')
    grad = Accumulator(keys)
    cases = []
    for preferred, other in preferences(rows):
        gap = preferred.score - other.score
        tail = exp(-abs(gap))
        cases.append((preferred.item, other.item, preferred.weight * other.weight, tail / (1 + tail) ** 2))
    mass = fsum(case[2] for case in cases)
    if mass:
        for above, below, weight, kappa in cases:
            rate = weight / mass * kappa * (direction[above] - direction[below])
            grad.add(above, rate)
            grad.add(below, -rate)
    return grad.finish()
