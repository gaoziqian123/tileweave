for i in H.serial(32):
    for j in H.serial(0, i + 1):
        dkk, dqk = dot_pair(kf[i], kf[j], qf[i], kf[j])
        decay = eG[i] * inv[j]
        if j < i:
            A[i, j] = beta[i] * decay * dkk
        P[i, j] = decay * dqk
