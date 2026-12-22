done[slot] = H.hmx_submit(dst=C[slot, :, :], lhs=A, rhs=B[slot, :, :], transpose_rhs=True,
                        scale=1.0, valid_k=K)
