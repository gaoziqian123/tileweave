@H.inline
def p1b(tid, b, g, bf):
    """q tiles (row, scaled) and the decay matrices of the chunk."""
    gamma_vector = H.load_vector(b.gamma[g, tid, :64])
    zero_vector = H.broadcast_bits(0, "float16", shape=(64,))
    neg20_vector = H.broadcast_bits(53047, "float16", shape=(64,))   # -20 * log2(e)
    log2e_vector = H.broadcast_bits(15813, "float16", shape=(64,))
    lamh_local = H.local_vector_array(shape=(1, 64), dtype="float16")
    H.store_vector(lamh_local[0, :64], H.load_vector(b.lamh[g, tid, :64]))
    H.pack_f32_row_tiles(b.qr[g, bf, tid], b.q[g, tid], b.qp[g, tid], None, lamh_local[0], form="tile_streams")
    gdn_dc_w1(0, 1, b.gamma[g, tid], b.decay_a[g, tid])   # DERIVED gdn_dc nRb1u1nt: the decay matrix (R31 triangle)
