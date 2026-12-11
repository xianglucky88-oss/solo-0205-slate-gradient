def predicted(rows):
    return sorted(rows, key=lambda row: (-row.score, row.item))

def ideal(rows):
    return sorted(rows, key=lambda row: (-row.relevance, row.item))
