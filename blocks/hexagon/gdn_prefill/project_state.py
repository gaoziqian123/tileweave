for i in H.serial(32):
    wa = H.vector(shape=(128,), dtype="float32", init=0)
    oa = H.vector(shape=(128,), dtype="float32", init=0)
    for dk in H.serial(128):
        vk = H.broadcast(kf[i, dk], "float32", shape=(128,))
        vq = H.broadcast(qf[i, dk], "float32", shape=(128,))
        sv = H.load_vector(S[dk, :128])
        wa = H.add(wa, vk * sv, numeric="fp32_mul_then_add")
        oa = H.add(oa, vq * sv, numeric="fp32_mul_then_add")
    H.store_vector(W[i, :128], wa)
    H.store_vector(O[i, :128], oa)
