from math import log2

def gain(relevance):
    return (1 << relevance) - 1

def discount(position):
    return 1.0 / log2(position + 2)
