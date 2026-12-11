from dataclasses import dataclass
from .metric_report import Metrics

@dataclass(frozen=True)
class BatchResult:
    loss: float
    gradients: dict[tuple[str, str], float]
    per_query_loss: dict[str, float]
    metrics: Metrics
