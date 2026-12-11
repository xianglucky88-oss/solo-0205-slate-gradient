from math import fsum, isfinite
from .gradient import Accumulator
from .list_choice import choice_sets
from .logspace import log_partition
from .result import Objective

def listwise(rows):
    grad = Accumulator(row.item for row in rows)
    losses, weights = [], []
    for selected, available in choice_sets(rows):
        peak, remainder, probabilities = log_partition([row.score for row in available])
        delta = peak - selected.score
        if not isfinite(delta):
            raise ValueError('score difference exceeds numerical range')
        weights.append(selected.weight)
        losses.append((delta + remainder, selected.weight))
        grad.add(selected.item, -selected.weight)
        for row, prob in zip(available, probabilities):
            grad.add(row.item, prob * selected.weight)
    mass = fsum(weights)
    if mass == 0.0:
        return Objective(0.0, grad.finish(), 0.0)
    return Objective(fsum(loss * (weight / mass) for loss, weight in losses), grad.finish(1 / mass), mass)
