from math import fsum, isfinite

def score(features, parameters):
    if len(features) != len(parameters) or not all(isfinite(x) for x in (*features, *parameters)):
        raise ValueError('invalid linear model coordinates')
    result = fsum(x * p for x, p in zip(features, parameters))
    if not isfinite(result):
        raise ValueError('linear score overflow')
    return result
