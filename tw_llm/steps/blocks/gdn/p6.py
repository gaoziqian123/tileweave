@H.inline
def p6(tid, b, g, lp, has_next, skip):
    """S <- lam_last S + update in qf32 (one rounding), FP16 rows of each 32 x 64 block transposed
    straight into the next chunk's state tiles (upstream gdn_hvx_phase6)."""
    lam_vector = H.load_vector(b.lam[lp, g, tid, :64])
    for rb in H.serial(4):
        for ch in H.serial(2):
            rows = H.local_vector_array(shape=(32, 64), dtype="float16")
            for r in H.serial(16):
                updl = H.local_vector_array(shape=(4, 32), dtype="float32")
                upd = updl.reshape(2, 64)
                H.copy(dst=upd[0:2, :], src=b.su[g, tid, rb * 32 + 2 * r:rb * 32 + 2 * r + 2, ch * 64:ch * 64 + 64],
                       cast="float32", numeric="widen_pair_qf32")
                q0 = H.qf32_add(H.qf32_mul(H.load_vector(b.sr[g, tid, rb * 32 + 2 * r, ch * 64:ch * 64 + 64]), lam_vector[63]),
                                H.load_vector(upd[0, :64]))
                q1 = H.qf32_add(H.qf32_mul(H.load_vector(b.sr[g, tid, rb * 32 + 2 * r + 1, ch * 64:ch * 64 + 64]), lam_vector[63]),
                                H.load_vector(upd[1, :64]))
                H.store_vector(b.sr[g, tid, rb * 32 + 2 * r, ch * 64:ch * 64 + 64], H.qf32_round(q0))
                H.store_vector(b.sr[g, tid, rb * 32 + 2 * r + 1, ch * 64:ch * 64 + 64], H.qf32_round(q1))
                H.store_vector(rows[2 * r, :64], H.qf32_half(q0, accumulate_dtype="float16"))
                H.store_vector(rows[2 * r + 1, :64], H.qf32_half(q1, accumulate_dtype="float16"))
            if has_next:
                H.convert_layout(rows.transpose(1, 0), b.state[g, tid, ch * 64:ch * 64 + 64, rb * 32:rb * 32 + 32],
                                 network="word_shuffle")
