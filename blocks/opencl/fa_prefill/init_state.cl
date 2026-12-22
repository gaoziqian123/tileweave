    // phase 3 layout: work-item owns rows [r0, r0+4) and dims [d8, d8+8). Surplus lanes get
    // r0 clamped to 0 rather than left past the end of la / ll.
#if FA_WG_SIZE > FA_P3_UNITS
    const bool p3_active = lid < FA_P3_UNITS;
    const int r0 = p3_active ? ((lid / FA_DIM_GROUPS) << 2) : 0;
    const int d8 = p3_active ? ((lid % FA_DIM_GROUPS) << 3) : 0;
#else
    const bool p3_active = true;
    const int r0 = (lid / FA_DIM_GROUPS) << 2;
    const int d8 = (lid % FA_DIM_GROUPS) << 3;
#endif
#if (FA_HEAD_DIM % 8) == 0
    const int p3_dims = 8;
#else
    const int p3_dims = min(8, FA_HEAD_DIM - d8);
#endif
    COMPUTE_FLOAT8 out0 = 0, out1 = 0, out2 = 0, out3 = 0;

    // phase 1 layout: work-item owns rows [qr0, qr0+4) and kv [kloc, kloc+4).
    const int num_kv_quad = FA_TILE_KV >> 2;
    const int p1_units = (FA_TILE_Q >> 2) * num_kv_quad;
    // phase 2 layout: FA_TPR work-items per row, FA_KV_PER_THREAD kv entries each.
    const int p2_row = lid % FA_TILE_Q;
    const int p2_sub = lid / FA_TILE_Q;
    const int p2_beg = p2_sub * FA_KV_PER_THREAD;
    // Running row max, kept private: the FA_TPR work-items of a row all reduce the same
    // lred partials, so they derive an identical m_new and never need to exchange it.
    float m_prev = FA_NEG_INF;
    const int key_base = ((b * kv_head_num + kv_hn) * FA_HEAD_DIM) * max_len;
    const int value_base = ((b * kv_head_num + kv_hn) * max_len) * FA_HEAD_DIM + d8;

#if defined(ADD_MASK) || defined(SET_MASK) || defined(NO_MASK)
    // Dense mask or explicitly mask-free (bidirectional / one-shot): every block can
    // hold visible keys, so walk the whole kv axis.
    const int kv_end = kv_seq_len;
#else
    // Causal mask: every kv past the last query row of this tile is masked out for
    // all of the tile's rows, so those blocks can be skipped outright.
    const int kv_end = min(kv_seq_len, kv_seq_len - seq_len + q_start + FA_TILE_Q);
#endif
