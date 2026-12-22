    const int d4 = get_global_id(0) << 2;
    const int hn = get_global_id(1);
    if (d4 >= FD_HEAD_DIM || hn >= head_num) {
        return;
    }
    // The trailing dim group is partial unless headDim is a multiple of 4, and `d4 < FD_HEAD_DIM`
    // alone does not catch it. A whole float4 there reads past partial_o, and on the output side
    // it would overwrite the leading dims of the next head.
    const int dcount = min(4, FD_HEAD_DIM - d4);
    float m = FA_NEG_INF;
    for (int c = 0; c < num_chunk; ++c) {
        m = fmax(m, partial_ml[(hn * num_chunk + c) * 2]);
    }
    float l = 0.0f;
    float4 acc = 0.0f;
