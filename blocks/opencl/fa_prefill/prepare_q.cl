    // Q stays local for the whole kv loop, transposed to [dim][row] so phase 1 can
    // grab 4 rows per vload4.
    const int head_dim_4 = FA_HEAD_DIM_4 >> 2;
    for (int idx = lid; idx < FA_TILE_Q * head_dim_4; idx += FA_WG_SIZE) {
        const int r = idx / head_dim_4;
        const int d4 = (idx - r * head_dim_4) << 2;
        const int q = q_start + r;
        const int q_off = ((b * seq_len + q) * head_num + hn) * FA_HEAD_DIM + d4;
#if (FA_HEAD_DIM % 4) == 0
        FLOAT4 qv = (q < seq_len) ? vload4(0, query + q_off) : (FLOAT4)0;
#else
        // Scalar loads for every group, not just the last one: this branch is compiled in for the
        // whole loop. Only the trailing group is short, and a vload4 there would cross into the
        // next head; the lanes past the end stay zero, which is what lq's pad rows want anyway.
        FLOAT4 qv = (FLOAT4)0;
        if (q < seq_len) {
            const int dcount = min(4, FA_HEAD_DIM - d4);
            qv.x = query[q_off];
            if (dcount > 1) {
                qv.y = query[q_off + 1];
            }
            if (dcount > 2) {
                qv.z = query[q_off + 2];
            }
            if (dcount > 3) {
                qv.w = query[q_off + 3];
            }
        }
#endif
        lq[d4 * FA_TILE_Q + r] = qv.x;
        lq[(d4 + 1) * FA_TILE_Q + r] = qv.y;
        lq[(d4 + 2) * FA_TILE_Q + r] = qv.z;
        lq[(d4 + 3) * FA_TILE_Q + r] = qv.w;
    }
    for (int r = lid; r < FA_TILE_Q; r += FA_WG_SIZE) {
        ll[r] = 0.0f;
    }
