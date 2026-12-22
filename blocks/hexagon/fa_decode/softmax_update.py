blockmax = H.broadcast(H.cast(H.reduce_max(scores, axis=0, keepdims=True), "float32"), "float32", shape=(32,))
next_max = H.max(maximum[g], blockmax)
log2e = H.broadcast_bits(0x3DC5, "float16", shape=(1,))
diff = maximum[g] - next_max
alpha16 = H.exp2(H.cast(diff, "float16") * log2e, numeric="hvx_f16")
alpha = H.cast(alpha16, "float32")
maximum[g] = next_max
next_max_scalar = H.extract(next_max, 0)
probabilities = H.exp2((scores - H.cast(next_max_scalar, "float16")) * log2e, numeric="hvx_f16")
probabilities = H.keep(probabilities, valid, fill=0)
pf = H.cast(probabilities, "float32")  # 64个逻辑元素仍是64个。
ps = H.reduce_sum(pf, axis=0, numeric="halves_fp32_ascending", keepdims=True)
sums[g] = sums[g] * alpha + H.broadcast(ps, "float32", shape=(32,))
