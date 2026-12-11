from math import fsum

def center_scores(rows):
    if not rows:
        return {}
    mid = fsum(row.score / len(rows) for row in rows)
    return {row.item: row.score - mid for row in rows}
