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
    one_vector = H.broadcast_bits(15360, "float16", shape=(64,))
    # row 0 of a unit lower-triangular matrix: lane 0 = 1, the rest 0
    H.store_vector(b.decay_a[g, tid, 0, :64], H.insert_lanes(zero_vector, one_vector, 0, 1))
    for t in H.serial(1, 64, unroll=False):
        # upstream gdn_hvx_phase1b: (gamma_t - gamma) * log2e clamped to [-20 log2e, 0], fixed-point 2^x,
        # lanes < t kept, lane t = 1, lanes > t = 0 (only decay_a is stored).  K2 (v7b): the loop form the
        # target compiler pipelines (rules serial_nounroll, clamp_minmax, prefix_unit).
        scaled = hf_sub(H.broadcast(gamma_vector[t], "float16", shape=(64,)), gamma_vector) * log2e_vector
        scaled = H.clamp(scaled, neg20_vector, zero_vector, numeric="hvx_minmax")
        H.store_vector(b.decay_a[g, tid, t, :64], H.keep_insert(H.exp2(scaled, numeric="hvx_f16_neg_fixed"), one_vector, t))
