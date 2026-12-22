@H.inline
def p4(tid, b, g):
    """state-update operand (decay_last * delta)^T: DERIVED gdn_d4 nRb2u1t (0 where the decay is 0) into float16 rows, then DERIVED tr_rt16 tr32ts
    into the dt tiles, per 64 columns of delta (derive-allops3)"""
    for xh in H.serial(2):
        gdn_d4_w1(0, 1, b.delta[g, tid, :, xh * 64:xh * 64 + 64], b.decay_a[g, tid, 63, :], b.hx[tid, 0:64, 0:64])
        tr_rt16_w1(0, 1, b.hx[tid, 0:64, 0:64], b.dt[g, tid, xh * 64:xh * 64 + 64, :], 64, 64)
