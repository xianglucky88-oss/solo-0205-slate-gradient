from math import exp, isfinite, log, log1p


def suffix_mass(rows):
    """Yield suffix probabilities and stage losses in reverse rank order."""
    if not rows:
        return
    peak, mass = rows[-1].score, 1.0
    yield 1.0, 0.0, 0.0
    for i in range(len(rows) - 2, -1, -1):
        score = rows[i].score
        if score >= peak:
            prefix, tail = 1.0, mass * exp(peak - score)
            peak = score
            loss = log1p(tail)
        else:
            gap = peak - score
            if not isfinite(gap):
                raise ValueError('score difference exceeds numerical range')
            prefix, tail = exp(-gap), mass
            loss = gap + log(prefix + tail)
        mass = prefix + tail
        yield prefix / mass, tail / mass, loss
