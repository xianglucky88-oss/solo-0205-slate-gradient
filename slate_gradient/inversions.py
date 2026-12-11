from .pair_cases import preferences

def inversions(rows):
    wins = ties = losses = 0
    for preferred, other in preferences(rows):
        if preferred.score > other.score:
            wins += 1
        elif preferred.score == other.score:
            ties += 1
        else:
            losses += 1
    return wins, ties, losses
