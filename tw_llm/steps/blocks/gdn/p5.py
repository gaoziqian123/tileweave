@H.inline
def p5(tid, b, g):
    """o = (o_inter + o_intra) * D^-1/2 into the f32 output staging (upstream gdn_hvx_phase5, f32 destination):
    row pairs widened to qf32, qf32 add rounded to f32, times the scale rounded to f32."""
    scale = H.broadcast(0.08838834764831845, "float32", shape=(128,))
    for p in H.serial(32):
        oil = H.local_vector_array(shape=(8, 32), dtype="float32")
        oi = oil.reshape(2, 128)
        oal = H.local_vector_array(shape=(8, 32), dtype="float32")
        oa = oal.reshape(2, 128)
        H.copy(dst=oi[0:2, :], src=b.oi[g, tid, 2 * p:2 * p + 2, :], cast="float32", numeric="widen_pair_qf32")
        H.copy(dst=oa[0:2, :], src=b.oa[g, tid, 2 * p:2 * p + 2, :], cast="float32", numeric="widen_pair_qf32")
        s0 = H.qf32_round(H.qf32_add(H.load_vector(oi[0, :128]), H.load_vector(oa[0, :128])))
        s1 = H.qf32_round(H.qf32_add(H.load_vector(oi[1, :128]), H.load_vector(oa[1, :128])))
        H.store_vector(b.out[g, tid, 2 * p, :128], H.qf32_round(H.qf32_mul(s0, scale)))
        H.store_vector(b.out[g, tid, 2 * p + 1, :128], H.qf32_round(H.qf32_mul(s1, scale)))
