def return_gradients(shards, gradients):
    return {shard.key: tuple(gradients[row.query, row.item] for row in shard.rows) for shard in shards}
