    // ---- normalize and store ----
    // Past the last barrier, so the surplus lanes can leave here.
    if (!p3_active) {
        return;
    }
    const float l0 = ll[r0], l1 = ll[r0 + 1], l2 = ll[r0 + 2], l3 = ll[r0 + 3];
    out0 *= (COMPUTE_FLOAT)((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
    out1 *= (COMPUTE_FLOAT)((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
    out2 *= (COMPUTE_FLOAT)((l2 > 0.0f) ? (1.0f / l2) : 0.0f);
    out3 *= (COMPUTE_FLOAT)((l3 > 0.0f) ? (1.0f / l3) : 0.0f);

    const int q0 = q_start + r0;
#ifdef ATTENTION_C4
    const int channel = hn * FA_HEAD_DIM + d8;
    const int seq_storage = seq_len * batch;
    int token = b * seq_len + q0;
    if (q0 >= seq_len) return;
    store_attention_c4_8(output, CONVERT_FLOAT8(out0), seq_storage, token, channel, p3_dims);
    if (q0 + 1 >= seq_len) return;
    store_attention_c4_8(output, CONVERT_FLOAT8(out1), seq_storage, ++token, channel, p3_dims);
    if (q0 + 2 >= seq_len) return;
    store_attention_c4_8(output, CONVERT_FLOAT8(out2), seq_storage, ++token, channel, p3_dims);
    if (q0 + 3 >= seq_len) return;
    store_attention_c4_8(output, CONVERT_FLOAT8(out3), seq_storage, ++token, channel, p3_dims);
#else
    const int stride = head_num * FA_HEAD_DIM;
    const int offset = ((b * seq_len + q0) * head_num + hn) * FA_HEAD_DIM + d8;
    // A whole vstore8 on the trailing dim group would land on the next head's leading dims.
    if (q0 >= seq_len) return;
    STORE_FA_ROW(output, offset, out0, p3_dims);
    if (q0 + 1 >= seq_len) return;
    STORE_FA_ROW(output, offset + stride, out1, p3_dims);
    if (q0 + 2 >= seq_len) return;
    STORE_FA_ROW(output, offset + 2 * stride, out2, p3_dims);
    if (q0 + 3 >= seq_len) return;
    STORE_FA_ROW(output, offset + 3 * stride, out3, p3_dims);
#endif
