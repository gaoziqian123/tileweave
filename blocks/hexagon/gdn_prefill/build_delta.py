for i in H.serial(32):
    vb = H.broadcast(beta[i], "float32", shape=(128,))
    vbe = H.broadcast(beta[i] * eG[i], "float32", shape=(128,))
    H.store_vector(W[i, :128], vb * H.load_vector(vf[i, :128]) - vbe * H.load_vector(W[i, :128]))
