from math import fsum
from .gains import discount, gain
from .ordering import ideal, predicted

def dcg(rows, k):
    return fsum(discount(i) * gain(row.relevance) for i, row in enumerate(rows[:k]))

def ndcg(rows, k):
    best = dcg(ideal(rows), k)
    return dcg(predicted(rows), k) / best if best else 0.0
