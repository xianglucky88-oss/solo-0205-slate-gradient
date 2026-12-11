from .ordering import predicted

def precision_recall(rows, k):
    top = predicted(rows)[:k]
    positive = sum(row.relevance > 0 for row in rows)
    hits = sum(row.relevance > 0 for row in top)
    return (hits / len(top) if top else 0.0, hits / positive if positive else 0.0)
