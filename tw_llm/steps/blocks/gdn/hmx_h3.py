@H.inline
def hmx_h3(b, g, n, lp, nkk):
    with H.hmx_sequence():
        for h in H.serial(n):
            H.hmx_product(dst=b.su[g, h], lhs=b.dt[g, h], rhs=b.kc[g, lp, h], scales=b.scales[0:128])
        for h in H.serial(nkk):
            H.hmx_product(dst=b.kk[g, h], lhs=b.k[g, h], rhs=b.ktw[g, h], scales=b.scales[0:128])
