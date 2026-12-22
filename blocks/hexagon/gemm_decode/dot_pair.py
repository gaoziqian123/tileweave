acc0 = H.vector(shape=(64,), dtype="float32", init=0)
acc1 = H.vector(shape=(64,), dtype="float32", init=0)
for k in H.serial(0, K, 64):
    valid = H.min(64, K - k)
    x = H.load_vector(X[k:k + valid], shape=(64,), fill=0)
    w0 = H.load_vector(weight_cache[tid, crow, k:k + valid], shape=(64,), fill=0)
    acc0 = H.mpyacc(acc0, w0, x, accumulate_dtype="float32")
    if row + 1 < last:
        w1 = H.load_vector(weight_cache[tid, crow + 1, k:k + valid], shape=(64,), fill=0)
        acc1 = H.mpyacc(acc1, w1, x, accumulate_dtype="float32")
