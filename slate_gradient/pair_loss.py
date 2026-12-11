from math import exp, log1p

def loss_slope(preferred_score, other_score):
    gap = preferred_score - other_score
    if gap >= 0:
        tail = exp(-gap)
        return log1p(tail), -tail / (1 + tail)
    tail = exp(gap)
    return -gap + log1p(tail), -1 / (1 + tail)
