"""Subset dynamic programs for tied Plackett-Luce likelihoods.

A tied ranking treats every complete ordering that respects the
relevance levels as one event. Under Plackett-Luce the event
likelihood factors over relevance levels, and each level's factor is a
subset DP over its members. Levels never exceed 16 items, so a level
needs at most 2**16 states -- a few MiB of workspace, well inside the
32 MiB budget.

Everything runs in log space: factors are ratios of exponentiated
scores and can underflow long before the log-likelihood itself leaves
the representable range. Score gradients assemble from positive
posterior expectations only (the stages up to each candidate's own
selection), so no cancellation can blow up either.
"""
from array import array
from math import exp, fsum, isfinite, log


def _bit_indices(mask):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


def _logsumexp(terms):
    peak = max(terms)
    return peak + log(fsum(exp(term - peak) for term in terms))


def _log_remaining(shat, us):
    """Log-sum-exp of shifted scores, plus the exp-weighted mean of us."""
    peak = max(shat)
    terms = [exp(value - peak) for value in shat]
    total = fsum(terms)
    if us is None:
        return peak + log(total), 0.0
    mean = fsum(term * u for term, u in zip(terms, us)) / total
    return peak + log(total), mean


class _LogAcc:
    """Streaming log-sum-exp that also tracks the directional derivative."""

    __slots__ = ('peak', 'mass', 'rate')

    def __init__(self):
        self.peak = float('-inf')
        self.mass = 0.0
        self.rate = 0.0

    def add(self, value, dot):
        if value == float('-inf'):
            return
        if value >= self.peak:
            if self.mass:
                scale = exp(self.peak - value)
                self.mass = self.mass * scale + 1.0
                self.rate = self.rate * scale + dot
            else:
                self.mass, self.rate = 1.0, dot
            self.peak = value
        else:
            scale = exp(value - self.peak)
            self.mass += scale
            self.rate += dot * scale

    def result(self):
        if not self.mass:
            return float('-inf'), 0.0
        return self.peak + log(self.mass), self.rate / self.mass


def group_dp(scores, weights, us, rnext, rnext_dot, peak, later_scores, later_us):
    """Likelihood factor of one relevance level and its derivatives.

    ``scores``/``weights`` are the level's candidates in canonical
    order, ``us`` an optional score direction, ``rnext`` the remaining
    exponentiated mass of lower levels relative to ``peak`` (the maximum
    score of this and all lower levels). Returns ``(log_f, log_f_dot,
    lqnot, lqnot_dot, lqsum, lqsum_dot)``: the log factor, the log of
    the posterior expectation over stages up to each candidate's own
    selection (relative to the factor), the log of the same expectation
    summed over the whole level, and their directional rates of change.
    """
    g = len(scores)
    size = 1 << g
    full = size - 1
    shat = [score - peak for score in scores]
    a = [exp(value) for value in shat]
    sums = array('d', [0.0]) * size
    for state in range(1, size):
        lsb = state & -state
        sums[state] = sums[state ^ lsb] + a[lsb.bit_length() - 1]
    if us is None:
        sums_dot = lden_dot = lfwd_dot = lbwd_dot = None
    else:
        adot = [av * u for av, u in zip(a, us)]
        sums_dot = array('d', [0.0]) * size
        for state in range(1, size):
            lsb = state & -state
            sums_dot[state] = sums_dot[state ^ lsb] + adot[lsb.bit_length() - 1]
        lden_dot = array('d', [0.0]) * size
        lfwd_dot = array('d', [0.0]) * size
        lbwd_dot = array('d', [0.0]) * size
    later_shat = [score - peak for score in later_scores]
    lden = array('d', [0.0]) * size
    for state in range(full):
        comp = full ^ state
        remaining = rnext + sums[comp]
        if remaining > 0.0:
            lden[state] = log(remaining)
            if us is not None:
                lden_dot[state] = (rnext_dot + sums_dot[comp]) / remaining
        else:
            # Every remaining mass underflowed; rebuild in log space.
            picked = [shat[i] for i in _bit_indices(comp)]
            picked_us = [us[i] for i in _bit_indices(comp)] if us is not None else None
            ld, ldd = _log_remaining(picked + later_shat, None if us is None else picked_us + later_us)
            lden[state] = ld
            if us is not None:
                lden_dot[state] = ldd
    # Forward pass: log likelihood of each selected prefix subset.
    lfwd = array('d', [0.0]) * size
    for state in range(1, size):
        terms = []
        dots = [] if us is not None else None
        m = state
        while m:
            lsb = m & -m
            i = lsb.bit_length() - 1
            prev = state ^ lsb
            terms.append(lfwd[prev] + weights[i] * (shat[i] - lden[prev]))
            if us is not None:
                dots.append(lfwd_dot[prev] + weights[i] * (us[i] - lden_dot[prev]))
            m ^= lsb
        lfwd[state] = _logsumexp(terms)
        if us is not None:
            total = fsum(exp(term - lfwd[state]) for term in terms)
            lfwd_dot[state] = fsum(exp(term - lfwd[state]) * dot for term, dot in zip(terms, dots)) / total
    # Backward pass: suffix likelihoods and per-state stage expectations.
    lbwd = array('d', [0.0]) * size
    logw = [log(weight) for weight in weights]
    qsum = _LogAcc()
    qnot = [_LogAcc() for _ in range(g)]
    for state in range(full - 1, -1, -1):
        ld = lden[state]
        terms, wterms = [], []
        dots = [] if us is not None else None
        cm = full ^ state
        while cm:
            lsb = cm & -cm
            i = lsb.bit_length() - 1
            cm ^= lsb
            base = lbwd[state | lsb] + weights[i] * (shat[i] - ld)
            terms.append(base)
            wterms.append(logw[i] + base)
            if us is not None:
                dots.append(lbwd_dot[state | lsb] + weights[i] * (us[i] - lden_dot[state]))
        lbwd[state] = _logsumexp(terms)
        lw = _logsumexp(wterms)
        lq = lfwd[state] + lw - ld
        if us is not None:
            total = fsum(exp(term - lbwd[state]) for term in terms)
            lbwd_dot[state] = fsum(exp(term - lbwd[state]) * dot for term, dot in zip(terms, dots)) / total
            total = fsum(exp(term - lw) for term in wterms)
            lw_dot = fsum(exp(term - lw) * dot for term, dot in zip(wterms, dots)) / total
            lq_dot = lfwd_dot[state] + lw_dot - lden_dot[state]
        else:
            lq_dot = 0.0
        qsum.add(lq, lq_dot)
        cm = full ^ state
        while cm:
            lsb = cm & -cm
            qnot[lsb.bit_length() - 1].add(lq, lq_dot)
            cm ^= lsb
    log_f = lfwd[full]
    if not isfinite(log_f):
        raise ValueError('score difference exceeds numerical range')
    log_qsum, log_qsum_dot = qsum.result()
    lqnot, lqnot_dot = [], []
    for i in range(g):
        lq_i, lq_i_dot = qnot[i].result()
        lqnot.append(lq_i - log_f)
        if us is not None:
            lqnot_dot.append(lq_i_dot - lfwd_dot[full])
    if us is None:
        return log_f, None, lqnot, None, log_qsum - log_f, None
    return log_f, lfwd_dot[full], lqnot, lqnot_dot, log_qsum - log_f, log_qsum_dot - lfwd_dot[full]
