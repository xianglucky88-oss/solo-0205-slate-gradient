from math import fsum
from .gradient import Accumulator
from .pair_cases import preferences
from .pair_loss import loss_slope
from .result import Objective

def pairwise(rows):
    grad = Accumulator(row.item for row in rows)
    losses, weights = [], []
    for preferred, other in preferences(rows):
        weight = preferred.weight * other.weight
        loss, slope = loss_slope(preferred.score, other.score)
        if not (loss < float('inf')):
            raise ValueError('score difference exceeds numerical range')
        weights.append(weight)
        losses.append((loss, weight))
        grad.add(preferred.item, weight * slope)
        grad.add(other.item, -weight * slope)
    mass = fsum(weights)
    if mass == 0.0:
        return Objective(0.0, grad.finish(), 0.0)
    return Objective(fsum(loss * (weight / mass) for loss, weight in losses), grad.finish(1 / mass), mass)
