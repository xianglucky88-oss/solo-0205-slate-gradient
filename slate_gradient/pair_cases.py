from itertools import combinations

def preferences(rows):
    for a, b in combinations(rows, 2):
        if a.relevance != b.relevance:
            yield (a, b) if a.relevance > b.relevance else (b, a)
