qk = dot128(q, k)
sk = H.vector(shape=(128,), dtype="float32", init=0)
oq = H.vector(shape=(128,), dtype="float32", init=0)
for dk in H.serial(128):
    kk = H.broadcast(k[dk], "float32", shape=(128,))
    qq = H.broadcast(q[dk], "float32", shape=(128,))
    sv = H.load_vector(S[dk, :128])
    sk = H.add(sk, kk * sv, numeric="fp32_mul_then_add")
    oq = H.add(oq, qq * sv, numeric="fp32_mul_then_add")
