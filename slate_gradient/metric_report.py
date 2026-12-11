from dataclasses import dataclass
from .dcg import ndcg
from .precision import precision_recall
from .reciprocal import reciprocal_rank

@dataclass(frozen=True, slots=True)
class Metrics:
    ndcg: float
    mrr: float
    precision: float
    recall: float

def measure(rows, k):
    if k < 1:
        raise ValueError('cutoff must be positive')
    return Metrics(ndcg(rows, k), reciprocal_rank(rows, k), *precision_recall(rows, k))
