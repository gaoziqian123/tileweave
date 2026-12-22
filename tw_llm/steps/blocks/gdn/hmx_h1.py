@H.inline
def hmx_h1(b, g, n):
    with H.hmx_sequence():
        for h in H.serial(n):
            H.hmx_product(dst=b.vi[g, h], lhs=b.kp[g, h], rhs=b.state[g, h], scales=b.scales[0:128])
        for h in H.serial(n):
            H.hmx_product(dst=b.qk[g, h], lhs=b.q[g, h], rhs=b.ktw[g, h], scales=b.scales[0:128])
        for h in H.serial(n):
            H.hmx_product(dst=b.oi[g, h, :, 0:32], lhs=b.qp[g, h], rhs=b.state[g, h, :, 0:32], scales=b.scales[0:128])
