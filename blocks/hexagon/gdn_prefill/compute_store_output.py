for i in H.serial(32):
    ve = H.broadcast(eG[i], "float32", shape=(128,))
    H.store_vector(O[i, :128], H.load_vector(O[i, :128]) * ve)
    for j in H.serial(0, i + 1):
        vp = H.broadcast(P[i, j], "float32", shape=(128,))
        H.store_vector(O[i, :128], H.load_vector(O[i, :128]) + vp * H.load_vector(W[j, :128]))
    H.copy(dst=output[hv, t0 + i], src=O[i], cast="float16", numeric="vcvt")
