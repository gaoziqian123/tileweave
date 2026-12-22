for i in H.serial(32):
    vd = H.broadcast(eGC * inv[i], "float32", shape=(128,))
    H.store_vector(kf[i, :128], H.load_vector(kf[i, :128]) * vd)
for dk in H.serial(128):
    sv = H.load_vector(S[dk, :128]) * H.broadcast(eGC, "float32", shape=(128,))
    for i in H.serial(32):
        vk = H.broadcast(kf[i, dk], "float32", shape=(128,))
        sv = H.add(sv, vk * H.load_vector(W[i, :128]), numeric="fp32_mul_then_add")
    H.store_vector(S[dk, :128], sv)
