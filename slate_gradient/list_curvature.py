from math import fsum, isfinite

from .ordering import ideal
from .suffix_mass import suffix_mass


def listwise_curvature(rows, direction):
    """Apply the weighted ListMLE score Hessian to a direction keyed by item."""
    ordered = ideal(rows)
    keys = [row.item for row in ordered]
    if len(set(keys)) != len(keys) or set(keys) != direction.keys():
        raise ValueError('direction must cover each unique item exactly once')
    values = [direction[key] for key in keys]
    if any(not isfinite(value) for value in values):
        raise ValueError('direction must be finite')
    scale = max(map(abs, values), default=0.0)
    mass = fsum(row.weight for row in ordered[:-1])
    if not scale or not mass:
        return dict.fromkeys(keys, 0.0)
    unit = [value / scale for value in values]
    stages, mean = [], 0.0
    for value, (own, tail, _) in zip(reversed(unit), suffix_mass(ordered), strict=True):
        # The selected item's centered value is tail * (value - next_mean).
        stages.append((own, tail, mean, tail * (value - mean)))
        mean = fsum((own * value, tail * mean))
    inherited_mass = inherited_mean = 0.0
    result = {}
    for i, (row, value, stage) in enumerate(zip(ordered, unit, reversed(stages), strict=True)):
        own, tail, next_mean, centered = stage
        share = row.weight / mass if i + 1 < len(keys) else 0.0
        inherited = fsum((inherited_mass * value, -inherited_mean))
        product = own * fsum((inherited, share * centered)) * scale
        if not isfinite(product):
            raise ValueError('curvature exceeds numerical range')
        result[row.item] = product
        inherited_mass = (inherited_mass + share) * tail
        stage_mean = fsum((own * value, tail * next_mean))
        inherited_mean = fsum((inherited_mean, share * stage_mean)) * tail
    return result
