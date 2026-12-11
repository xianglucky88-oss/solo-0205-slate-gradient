from math import fsum

class Accumulator:
    def __init__(self, keys):
        self.terms = {key: [] for key in keys}

    def add(self, key, value):
        self.terms[key].append(value)

    def finish(self, scale=1.0):
        return {key: fsum(value * scale for value in terms) for key, terms in self.terms.items()}
