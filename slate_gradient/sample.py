from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True, slots=True)
class Row:
    query: str
    item: str
    score: float
    relevance: int
    weight: float = 1.0

    def __post_init__(self):
        if not self.query or not self.item or not isfinite(self.score):
            raise ValueError('invalid ranking row')
        if not isinstance(self.relevance, int) or not 0 <= self.relevance <= 31:
            raise ValueError('relevance must be an integer in [0,31]')
        if not isfinite(self.weight) or not 0 < self.weight <= 1e100:
            raise ValueError('weight outside supported range')
