H.copy(dst=qf[i], src=Q[hk, t0 + i], cast="float32", numeric="rebias_compat")
H.copy(dst=kf[i], src=K[hk, t0 + i], cast="float32", numeric="rebias_compat")
H.copy(dst=vf[i], src=V[hv, t0 + i], cast="float32", numeric="rebias_compat")
