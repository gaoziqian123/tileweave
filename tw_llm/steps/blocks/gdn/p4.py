@H.inline
def p4(tid, b, g):
    """state-update operand (decay_last * delta)^T (upstream gdn_hvx_phase4_range): delta tile vectors of a row pair
    dealt into two rows, scaled (zero scale -> +0), the 32 x 64 block transposed straight into the dt tiles."""
    decay_last = H.load_vector(b.decay_a[g, tid, 63, :64])
    zero = H.broadcast_bits(0, "float16", shape=(64,))
    for yb in H.serial(2):
        for xh in H.serial(2):
            for q in H.serial(4):
                rows = H.local_vector_array(shape=(8, 64), dtype="float16")
                for r in H.unroll(4):
                    row = yb * 32 + q * 8 + 2 * r
                    dz = H.local_vector_array(shape=(2, 64), dtype="float16")
                    dr = H.local_vector_array(shape=(2, 64), dtype="float16")
                    H.tile_load(dz[0:2, :], b.delta[g, tid, yb * 32 + q * 8 + 2 * r:yb * 32 + q * 8 + 2 * r + 2, xh * 64:xh * 64 + 64])
                    H.unzip_rows(dr[0, :], dr[1, :], dz[0:2, :])
                    s0 = H.broadcast(decay_last[row], "float16", shape=(64,))
                    s1 = H.broadcast(decay_last[row + 1], "float16", shape=(64,))
                    H.store_vector(rows[2 * r, :64], H.select_bits_zero(s0, zero, H.load_vector(dr[0, :64]) * s0))
                    H.store_vector(rows[2 * r + 1, :64], H.select_bits_zero(s1, zero, H.load_vector(dr[1, :64]) * s1))
                H.convert_layout(rows.transpose(1, 0), b.dt[g, tid, xh * 64:xh * 64 + 64, yb * 32 + q * 8:yb * 32 + q * 8 + 8],
                                 shuffle_stage="open", group=q)
            H.convert_layout(b.dt[g, tid, xh * 64:xh * 64 + 64, yb * 32:yb * 32 + 32],
                             b.dt[g, tid, xh * 64:xh * 64 + 64, yb * 32:yb * 32 + 32], shuffle_stage="finish")
