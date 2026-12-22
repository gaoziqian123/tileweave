maximum = H.vector(shape=(8, 32), dtype="float32", init=-10000.0)
sums = H.vector(shape=(8, 32), dtype="float32", init=0)
H.fill(cache.accumulator[tid, :group, :], 0)
H.fill(cache.k[tid], 0)
