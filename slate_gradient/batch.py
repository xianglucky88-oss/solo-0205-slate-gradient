from math import fsum
from .batch_result import BatchResult
from .gather import gather
from .grouping import group_rows
from .macro_average import macro_average
from .metric_report import measure
from .objectives import select_objective

def evaluate(shards, objective='pairwise', k=10):
    if k < 1:
        raise ValueError('cutoff must be positive')
    groups = group_rows(gather(shards))
    fn = select_objective(objective)
    results = {key: fn(rows) for key, rows in groups.items()}
    normalizer = max(1, len(results))
    if len(results) == 1:
        loss = next(iter(results.values())).loss
    else:
        loss = fsum(result.loss / normalizer for result in results.values())
    return BatchResult(
        loss,
        {(query, item): value / normalizer for query, r in results.items() for item, value in r.gradient.items()},
        {query: r.loss for query, r in results.items()},
        macro_average(measure(rows, k) for rows in groups.values()),
    )
