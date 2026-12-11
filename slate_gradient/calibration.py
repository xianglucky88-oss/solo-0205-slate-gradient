from math import fsum
from .scores import scores_to_probabilities

def top_calibration(rows):
    if not rows:
        return None
    probs = scores_to_probabilities(rows)
    first = min(rows, key=lambda row: (-row.score, row.item))
    return probs[first.item], first.relevance > 0

def brier(observations):
    pairs = tuple(observations)
    return fsum((p - y) ** 2 for p, y in pairs) / len(pairs) if pairs else 0.0
