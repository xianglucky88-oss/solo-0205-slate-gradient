from itertools import groupby

def group_rows(rows):
    ordered = sorted(rows, key=lambda row: (row.query, row.item))
    return {query: tuple(group) for query, group in groupby(ordered, key=lambda row: row.query)}
