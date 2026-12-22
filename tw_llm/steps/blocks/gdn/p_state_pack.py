@H.inline
def p_state_half(tid, b, g, raw, yo):
    """State rows yo * 64 .. yo * 64 + 63, staged by DMA in raw[g, 1, tid]: FP16 column tiles into b.state and
    the FP32 rows into b.sr (p6 updates them there)."""
    for yy in H.serial(2):
        yb = yo * 2 + yy
        for xh in H.serial(2):
            for q in H.serial(4):
                rows = H.local_vector_array(shape=(8, 64), dtype="float16")
                for k in H.unroll(8):
                    x = H.load_vector(raw[g, 1, tid, yy * 32 + q * 8 + k, xh * 64:xh * 64 + 64])
                    H.store_vector(b.sr[g, tid, yb * 32 + q * 8 + k, xh * 64:xh * 64 + 64], x)
                    H.store_vector(rows[k, :64], half(x))
                H.convert_layout(rows.transpose(1, 0), b.state[g, tid, xh * 64:xh * 64 + 64, yb * 32 + q * 8:yb * 32 + q * 8 + 8],
                                 shuffle_stage="open", group=q)
            H.convert_layout(b.state[g, tid, xh * 64:xh * 64 + 64, yb * 32:yb * 32 + 32],
                             b.state[g, tid, xh * 64:xh * 64 + 64, yb * 32:yb * 32 + 32], shuffle_stage="finish")


@H.inline
def p_state_pack(tid, b, g):
    p_state_half(tid, b, g, b.qr, 0)
    p_state_half(tid, b, g, b.kr, 1)
