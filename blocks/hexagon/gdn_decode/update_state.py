for dk in H.serial(128):
    kk = H.broadcast(k[dk], "float32", shape=(128,))
    H.store_vector(S[dk, :128], aa * H.load_vector(S[dk, :128]) + kk * H.load_vector(u[:128]))
