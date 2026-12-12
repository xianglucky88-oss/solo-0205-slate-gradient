from math import fsum

from .ordering import ideal
from .result import Objective
from .suffix_mass import suffix_mass


def listwise(rows):
    ordered = ideal(rows)
    weights = [row.weight for row in ordered[:-1]]
    mass = fsum(weights)
    if not mass:
        return Objective(0.0, dict.fromkeys((row.item for row in ordered), 0.0), 0.0)
    shares = [weight / mass for weight in (*weights, 0.0)]
    stages = list(suffix_mass(ordered, shares))
    carried = 0.0
    losses, gradient = [], {}
    for row, share, (own, tail, loss) in zip(ordered, shares, reversed(stages), strict=True):
        losses.append(loss)
        gradient[row.item] = fsum((carried * own, -share * tail))
        carried = (carried + share) * tail
    try:
        loss = fsum(losses)
    except OverflowError:
        loss = float('inf')
    return Objective(loss, gradient, mass)


def scaled_loss(rows, scale):
    """Listwise query loss multiplied by ``scale``, without intermediate overflow."""
    ordered = ideal(rows)
    weights = [row.weight for row in ordered[:-1]]
    mass = fsum(weights)
    if not mass:
        return 0.0
    factors = [weight / mass * scale for weight in (*weights, 0.0)]
    try:
        return fsum(loss for _, _, loss in suffix_mass(ordered, factors))
    except OverflowError:
        return float('inf')
