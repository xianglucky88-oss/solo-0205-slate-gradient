from math import exp, isfinite, log1p

def loss_slope(preferred_score, other_score, scale=1.0):
    gap = preferred_score - other_score
    if gap >= 0:
        tail = exp(-gap)
        return log1p(tail) * scale, -tail / (1 + tail)
    tail = exp(gap)
    if isfinite(gap):
        return (-gap + log1p(tail)) * scale, -1 / (1 + tail)
    # The score difference overflowed to -inf: the true loss is
    # (other_score - preferred_score) + log1p(exp(gap)) with exp(gap)
    # underflowing to zero, so scale the difference before it can overflow.
    return other_score * scale - preferred_score * scale + log1p(tail) * scale, -1 / (1 + tail)
