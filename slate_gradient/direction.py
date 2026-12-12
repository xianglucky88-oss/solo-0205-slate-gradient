from dataclasses import dataclass
from math import fsum, isfinite

from .feature_pullback import parameter_gradient
from .gather import gather
from .grouping import group_rows
from .linear import score
from .objectives import select_curvature
from .sample import Row
from .shard import Shard


@dataclass(frozen=True)
class DirectionResult:
    """Directional feedback along a parameter direction.

    ``score_rates`` maps each worker to the rate of change of its
    candidates' scores, aligned with that worker's input order;
    per-sample results stay with their owning worker. ``gradient_rates``
    is the rate of change of the whole batch's parameter gradient.
    """

    score_rates: dict
    gradient_rates: tuple


def train_direction(shards, parameters, direction, objective='tied'):
    """Follow a parameter direction through scores and the batch gradient.

    Computes, along ``direction``, every candidate's score rate of
    change and the whole batch's parameter-gradient rate of change (the
    Hessian-vector product of the training objective). The whole batch
    is rejected when the direction dimension disagrees with the
    parameters or when candidates are duplicated.
    """
    params = tuple(parameters)
    vector = tuple(direction)
    if len(vector) != len(params):
        raise ValueError('direction must match parameter dimension')
    if not all(isfinite(value) for value in vector):
        raise ValueError('direction must be finite')
    ranked, features, rates = [], {}, {}
    for worker, examples in shards:
        rows = []
        for entry in examples:
            feature = tuple(entry.features)
            key = (entry.query, entry.item)
            features[key] = feature
            rates[key] = fsum(x * v for x, v in zip(feature, vector))
            rows.append(Row(entry.query, entry.item, score(feature, params), entry.relevance, entry.weight))
        ranked.append(Shard(worker, tuple(rows)))
    groups = group_rows(gather(ranked))
    curvature = select_curvature(objective)
    normalizer = max(1, len(groups))
    item_rates = {}
    for query, rows in groups.items():
        product = curvature(rows, {row.item: rates[query, row.item] for row in rows})
        for item, value in product.items():
            item_rates[query, item] = value / normalizer
    gradient_rates = parameter_gradient(features, item_rates, len(params))
    score_rates = {shard.key: tuple(rates[row.query, row.item] for row in shard.rows) for shard in ranked}
    return DirectionResult(score_rates, gradient_rates)
