from math import exp, isfinite, log, log1p


def suffix_mass(rows, factors=None):
    """Yield suffix probabilities and stage losses in reverse rank order.

    ``factors`` optionally multiplies each stage loss (one factor per row,
    in rank order; default 1.0). When a score gap overflows, the stage loss
    is formed from the factored scores so it stays finite whenever the
    factored value itself is representable.
    """
    if not rows:
        return
    if factors is None:
        factors = (1.0,) * len(rows)
    peak, mass = rows[-1].score, 1.0
    yield 1.0, 0.0, 0.0
    for i in range(len(rows) - 2, -1, -1):
        score = rows[i].score
        factor = factors[i]
        if score >= peak:
            prefix, tail = 1.0, mass * exp(peak - score)
            peak = score
            loss = log1p(tail) * factor
        else:
            gap = peak - score
            prefix, tail = exp(-gap), mass
            rest = log(prefix + tail)
            if isfinite(gap):
                loss = (gap + rest) * factor
            else:
                loss = (peak * factor - score * factor) + rest * factor
        mass = prefix + tail
        yield prefix / mass, tail / mass, loss
