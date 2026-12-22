@H.inline
def p1a(tid, b, g, lp, bf):
    """gates/betas of the chunk, decay scan, k tiles (row, scaled, K^T, column)."""
    H.gather_vector(b.graw[g, bf, :, tid], b.gv[g, tid], check="static", complete=False)
    H.gather_vector(b.braw[g, bf, :, tid], b.beta[g, tid], check="static")
    g0 = prefix(H.load_vector(b.gv[g, tid, :32]), H.broadcast(0.0, "float32", shape=(32,)))
    g1 = prefix(H.load_vector(b.gv[g, tid, 32:64]), H.broadcast_lane(g0, 31))
    H.store_vector(b.scan[g, tid, :32], g0)
    H.store_vector(b.scan[g, tid, 32:64], g1)
    H.store_vector(b.gamma[g, tid, :64], half(H.load_vector(b.scan[g, tid, :64])))
    # N2 (v8b): scan / lambda stay in registers (upstream gdn_hvx_phase1a: v_gamma0/1 -> v_l0/1 -> lambda_init_f16)
    H.store_vector(b.lam[lp, g, tid, :32], H.exp(H.clamp(g0, -20.0, 0.0), numeric="hvx_f32"))
    H.store_vector(b.lam[lp, g, tid, 32:64], H.exp(H.clamp(g1, -20.0, 0.0), numeric="hvx_f32"))
    lamh_value = half(H.load_vector(b.lam[lp, g, tid, :64]))
    H.store_vector(b.lamh[g, tid, :64], lamh_value)
    lamh_local = H.local_vector_array(shape=(1, 64), dtype="float16")
    H.store_vector(lamh_local[0, :64], lamh_value)
    H.pack_f32_row_tiles(b.kr[g, bf, tid], b.k[g, tid], b.kp[g, tid], b.kh[tid], lamh_local[0], b.kc[g, lp, tid], form="tile_streams")
    H.convert_layout(b.kh[tid].transpose(1, 0), b.ktw[g, tid], network="word_shuffle")
