    // Unnormalized O for this chunk, one dim quad per unit.
    const int kv_valid = min(FD_CHUNK, kv_seq_len - k0);
    const int base = (hn * num_chunk + chunk);
    // A single chunk already spans the whole kv axis, so (m, l) are global and this lane's acc4
    // is the finished O for its dim quad -- there is nothing for the reduce kernel to merge.
    // Dividing by l here instead saves reduce's round trip for partial_o / partial_ml through
    // global memory, which is a large share of the op at short kv. reduce is still launched --
    // onExecute enqueues a fixed kernel list, and under the record queue it is built once -- but
    // it early-returns.
    const bool fused = (1 == num_chunk);
    const float rl = (l > 0.0f) ? (1.0f / l) : 0.0f;
#if (FD_HEAD_DIM % 4) == 0
    for (int u = lid; u < FD_DIM_QUADS; u += FD_WG_SIZE) {
        const int d4 = u << 2;
        __global const FLOAT* vp = past_value + (kv_hn * max_len) * FD_HEAD_DIM + d4;
        float4 acc4 = 0.0f;
        for (int i = 0; i < kv_valid; ++i) {
            acc4 = mad((float4)lsd[i], convert_float4(vload4(0, vp + (k0 + i) * FD_HEAD_DIM)), acc4);
        }
        if (fused) {
            store_decode_quad(output, hn * FD_HEAD_DIM + d4, acc4 * rl, 4);
        } else {
            vstore4(acc4, 0, partial_o + base * FD_HEAD_DIM + d4);
        }
    }
#else
    // headDim not 4-aligned: the trailing quad is short, so fall back to scalar-safe dim pairs.
    for (int u = lid; u < FD_DIM_QUADS * 2; u += FD_WG_SIZE) {
        const int d2 = u << 1;
        __global const FLOAT* vp = past_value + (kv_hn * max_len) * FD_HEAD_DIM + d2;
        const int dims = min(2, FD_HEAD_DIM - d2);
        float2 acc2 = 0.0f;
        for (int i = 0; i < kv_valid; ++i) {
            __global const FLOAT* vrow = vp + (k0 + i) * FD_HEAD_DIM;
            float2 vv = 0.0f;
            vv.x = (float)vrow[0];
            if (dims > 1) {
                vv.y = (float)vrow[1];
            }
            acc2 = mad((float2)lsd[i], vv, acc2);
        }
        if (fused) {
            store_decode_quad(output, hn * FD_HEAD_DIM + d2, (float4)(acc2.x, acc2.y, 0.0f, 0.0f), dims);
        } else {
            partial_o[base * FD_HEAD_DIM + d2] = acc2.x;
            if (dims > 1) {
                partial_o[base * FD_HEAD_DIM + d2 + 1] = acc2.y;
            }
        }
    }
#endif
    if (0 == lid && !fused) {
        partial_ml[base * 2] = m;
        partial_ml[base * 2 + 1] = l;
    }
