s0 = qk32(cache.q[tid, g], cache.k[tid, slot, :32], scale)
s1 = H.vector(shape=(32,), dtype="float32", init=0)
if valid > 32:
    s1 = qk32(cache.q[tid, g], cache.k[tid, slot, 32:64], scale)
# concat连接逻辑元素；cast保留shape=(64,)，不返回物理Pair。
scores = H.cast(H.concat((s0, s1), axis=0), "float16", numeric="qf32_convert")
