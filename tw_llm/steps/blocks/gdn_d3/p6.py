@H.inline
def p6(tid, b, g, lp, has_next, skip):
    """S <- lam_63 S + U (DERIVED gdn_s6 nRb2u1tw), its float16 rows transposed into the next chunk's state tiles (DERIVED tr_rt16 tr32ts),
    per 32-row block of S (derive-allops3)"""
    for rb in H.serial(4):
        gdn_s6_w1(0, 1, b.sr[g, tid, rb * 32:rb * 32 + 32, :], b.lam[lp, g, tid], b.su[g, tid, rb * 32:rb * 32 + 32, :], b.hx[tid, 0:32, :])
        if has_next:
            tr_rt16_w1(0, 1, b.hx[tid, 0:32, :], b.state[g, tid, :, rb * 32:rb * 32 + 32], 128, 32)
