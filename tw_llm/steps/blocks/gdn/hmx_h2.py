@H.inline
def hmx_h2(b, g, n):
    with H.hmx_sequence():
        for h in H.serial(n):
            H.hmx_product(dst=b.prod[g, h], lhs=b.l10[g, h], rhs=b.inv[g, h, 0:32, 0:32], scales=b.scales[0:128])
        for h in H.serial(n):
            H.hmx_product(dst=b.inv[g, h, 32:64, 0:32], lhs=b.neg[g, h], rhs=b.prod[g, h], scales=b.scales[0:128])
        for h in H.serial(n):
            H.hmx_product(dst=b.delta[g, h], lhs=b.inv[g, h], rhs=b.vp[g, h], scales=b.scales[0:128])
        for h in H.serial(n):
            H.hmx_product(dst=b.oa[g, h], lhs=b.a[g, h], rhs=b.delta[g, h], scales=b.scales[0:128])
        for h in H.serial(n):
            H.hmx_product(dst=b.oi[g, h, :, 32:128], lhs=b.qp[g, h], rhs=b.state[g, h, :, 32:128], scales=b.scales[0:128])
