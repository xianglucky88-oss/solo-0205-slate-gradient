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
    stages = list(suffix_mass(ordered))
    carried = 0.0
    losses, gradient = [], {}
    for row, weight, (own, tail, loss) in zip(
        ordered, (*weights, 0.0), reversed(stages), strict=True
    ):
        share = weight / mass
        losses.append(share * loss)
        gradient[row.item] = fsum((carried * own, -share * tail))
        carried = (carried + share) * tail
    return Objective(fsum(losses), gradient, mass)
