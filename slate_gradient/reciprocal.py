from .ordering import predicted

def reciprocal_rank(rows, k):
    for rank, row in enumerate(predicted(rows)[:k], 1):
        if row.relevance > 0:
            return 1.0 / rank
    return 0.0
