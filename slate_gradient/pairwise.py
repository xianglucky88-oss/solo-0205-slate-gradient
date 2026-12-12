from math import fsum, isfinite

from .gradient import Accumulator
from .pair_cases import preferences
from .pair_loss import loss_slope
from .result import Objective


def pairwise(rows):
    grad = Accumulator(row.item for row in rows)
    comparisons = []
    for preferred, other in preferences(rows):
        loss, slope = loss_slope(preferred.score, other.score)
        if not isfinite(loss):
            raise ValueError('score difference exceeds numerical range')
        comparisons.append((preferred.item, other.item, loss, slope, preferred.weight * other.weight))
    mass = fsum(case[4] for case in comparisons)
    expectation = []
    if mass:
        for above, below, loss, slope, weight in comparisons:
            share = weight / mass
            expectation.append(loss * share)
            grad.add(above, slope * share)
            grad.add(below, -slope * share)
    return Objective(fsum(expectation), grad.finish(), mass)
