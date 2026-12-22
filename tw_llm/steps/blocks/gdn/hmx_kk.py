@H.inline
def hmx_kk(b, g, n):
    with H.hmx_sequence():
        for h in H.serial(n):
            H.hmx_product(dst=b.kk[g, h], lhs=b.k[g, h], rhs=b.ktw[g, h], scales=b.scales[0:128])
