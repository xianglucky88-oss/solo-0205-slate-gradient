from math import exp, fsum, log

def log_partition(values):
    peak = max(values)
    offsets = [exp(value - peak) for value in values]
    total = fsum(offsets)
    return peak, log(total), tuple(offset / total for offset in offsets)
