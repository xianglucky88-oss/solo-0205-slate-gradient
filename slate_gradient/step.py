from dataclasses import dataclass
from math import isfinite
from .batch import evaluate
from .feature_pullback import parameter_gradient
from .linear import score
from .sample import Row
from .shard import Shard

@dataclass(frozen=True)
class Example:
    query: str
    item: str
    features: tuple[float, ...]
    relevance: int
    weight: float = 1.0

def train_step(shards, parameters, rate, objective='pairwise'):
    if not isfinite(rate) or rate <= 0:
        raise ValueError('invalid learning rate')
    ranked, features = [], {}
    for worker, examples in shards:
        rows = []
        for entry in examples:
            feature = tuple(entry.features)
            features[entry.query, entry.item] = feature
            rows.append(Row(entry.query, entry.item, score(feature, parameters), entry.relevance, entry.weight))
        ranked.append(Shard(worker, tuple(rows)))
    result = evaluate(ranked, objective)
    if not isfinite(result.loss):
        raise ValueError('loss overflow')
    try:
        grad = parameter_gradient(features, result.gradients, len(parameters))
    except OverflowError:
        raise ValueError('step overflow')
    updated = tuple(p - rate * g for p, g in zip(parameters, grad))
    if not all(isfinite(p) for p in updated):
        raise ValueError('step overflow')
    return updated, result
