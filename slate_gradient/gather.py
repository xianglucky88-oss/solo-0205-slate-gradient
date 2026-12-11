def gather(shards):
    keys, seen = set(), set()
    rows = []
    for shard in shards:
        if shard.key in keys:
            raise ValueError(f'duplicate shard: {shard.key}')
        keys.add(shard.key)
        for row in shard.rows:
            key = row.query, row.item
            if key in seen:
                raise ValueError(f'duplicate item: {key}')
            seen.add(key)
            rows.append(row)
    return sorted(rows, key=lambda row: (row.query, row.item))
