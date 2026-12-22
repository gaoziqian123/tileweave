o = cache.accumulator[tid, g]
# 一整行128个逻辑FP32值；分成几个寄存器由lowering决定。
alpha_scalar = H.extract(alpha, 0)
accumulator = H.load_vector(o[:128]) * alpha_scalar
for j in H.serial(0, valid):
    p = H.broadcast(probabilities[j], "float16", shape=(128,))
    values = H.load_vector(cache.v[tid, slot, j, :128])
    accumulator = H.mpyacc(accumulator, values, p, accumulate_dtype="float32")
H.store_vector(o[:128], accumulator)
