denominator = H.extract(sums[g], 0)
inverse = H.broadcast(H.select_scalar(denominator == 0, 0.0, 1.0 / denominator), "float32", shape=(128,))
H.store_vector(output[head + g, :128], H.load_vector(cache.accumulator[tid, g, :128]) * inverse)
