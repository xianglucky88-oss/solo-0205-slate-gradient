from math import isfinite

from .list_curvature import listwise_curvature
from .ordering import ideal
from .tied import _check_groups, _level_groups, _solve


def tied_curvature(rows, direction):
    """Apply the tied-likelihood score Hessian to a direction keyed by item."""
    ordered = ideal(rows)
    keys = [row.item for row in ordered]
    if len(set(keys)) != len(keys) or set(keys) != direction.keys():
        raise ValueError('direction must cover each unique item exactly once')
    values = [direction[key] for key in keys]
    if any(not isfinite(value) for value in values):
        raise ValueError('direction must be finite')
    groups = _level_groups(ordered)
    if all(len(members) == 1 for _, members in groups):
        return listwise_curvature(rows, direction)
    _check_groups(groups)
    scale = max(map(abs, values), default=0.0)
    if not scale:
        return dict.fromkeys(keys, 0.0)
    unit = [value / scale for value in values]
    mass, _, _, hvp = _solve(ordered, groups, unit)
    if not mass:
        return dict.fromkeys(keys, 0.0)
    result = {item: value * scale for item, value in hvp.items()}
    if any(not isfinite(value) for value in result.values()):
        raise ValueError('curvature exceeds numerical range')
    return result
