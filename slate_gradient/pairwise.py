from math import fsum

from .gradient import Accumulator
from .pair_cases import preferences
from .pair_loss import loss_slope
from .result import Objective


def pairwise(rows):
    grad = Accumulator(row.item for row in rows)
    comparisons = [
        (preferred, other, preferred.weight * other.weight)
        for preferred, other in preferences(rows)
    ]
    mass = fsum(weight for _, _, weight in comparisons)
    expectation = []
    if mass:
        for preferred, other, weight in comparisons:
            share = weight / mass
            loss, slope = loss_slope(preferred.score, other.score, share)
            expectation.append(loss)
            grad.add(preferred.item, slope * share)
            grad.add(other.item, -slope * share)
    try:
        loss = fsum(expectation)
    except OverflowError:
        loss = float('inf')
    return Objective(loss, grad.finish(), mass)


def scaled_loss(rows, scale):
    """Pairwise query loss multiplied by ``scale``, without intermediate overflow."""
    comparisons = [
        (preferred, other, preferred.weight * other.weight)
        for preferred, other in preferences(rows)
    ]
    mass = fsum(weight for _, _, weight in comparisons)
    if not mass:
        return 0.0
    try:
        return fsum(
            loss_slope(preferred.score, other.score, weight / mass * scale)[0]
            for preferred, other, weight in comparisons
        )
    except OverflowError:
        return float('inf')
