from .logspace import log_partition

def scores_to_probabilities(rows):
    if not rows:
        return {}
    _, _, probs = log_partition([row.score for row in rows])
    return {row.item: prob for row, prob in zip(rows, probs)}
