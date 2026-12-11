from collections import defaultdict
from math import fsum
from .gains import discount
from .ordering import predicted

def exposure(rows, categories, k):
    bins = defaultdict(list)
    for at, row in enumerate(predicted(rows)[:k]):
        bins[categories[row.item]].append(discount(at))
    return {category: fsum(values) for category, values in sorted(bins.items())}
