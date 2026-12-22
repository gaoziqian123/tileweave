@H.inline
def p_state_half(tid, b, g, raw, yo):
    """State rows yo * 64 .. yo * 64 + 63, staged by DMA in raw[g, 1, tid]: the float32 rows into b.sr and float16 rows (DERIVED gdn_sp nRb1u1t),
    transposed into the state tiles (DERIVED tr_rt16 tr32ts) (derive-allops3)"""
    for yy in H.serial(2):
        yb = yo * 2 + yy
        gdn_sp_w1(0, 1, raw[g, 1, tid, yy * 32:yy * 32 + 32, :], b.sr[g, tid, yb * 32:yb * 32 + 32, :], b.hx[tid, 0:32, :])
        tr_rt16_w1(0, 1, b.hx[tid, 0:32, :], b.state[g, tid, :, yb * 32:yb * 32 + 32], 128, 32)


@H.inline
def p_state_pack(tid, b, g):
    p_state_half(tid, b, g, b.qr, 0)
    p_state_half(tid, b, g, b.kr, 1)
