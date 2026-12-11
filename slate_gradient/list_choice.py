from .ordering import ideal

def choice_sets(rows):
    ordered = ideal(rows)
    for at in range(len(ordered) - 1):
        yield ordered[at], ordered[at:]
