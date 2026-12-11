from .gains import gain

def relevance_distribution(rows):
    weights = [gain(row.relevance) * row.weight for row in rows]
    mass = sum(weights)
    return tuple(value / mass for value in weights) if mass else (0.0,) * len(weights)
