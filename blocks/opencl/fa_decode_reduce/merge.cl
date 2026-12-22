    for (int c = 0; c < num_chunk; ++c) {
        const int base = hn * num_chunk + c;
        const float mc = partial_ml[base * 2];
        const float w = (mc <= FA_NEG_TEST) ? 0.0f : native_exp(mc - m);
        l += partial_ml[base * 2 + 1] * w;
        const int off = base * FD_HEAD_DIM + d4;
#if (FD_HEAD_DIM % 4) == 0
        acc = mad((float4)w, vload4(0, partial_o + off), acc);
#else
        // Scalar loads, kept behind a compile-time branch so the aligned case has no run-time test
        // inside the chunk loop. This covers every group, not just the short one: dcount is 4 for
        // all but the last. The lanes past dcount stay zero and are never stored.
        float4 po = (float4)0.0f;
        po.x = partial_o[off];
        if (dcount > 1) {
            po.y = partial_o[off + 1];
        }
        if (dcount > 2) {
            po.z = partial_o[off + 2];
        }
        if (dcount > 3) {
            po.w = partial_o[off + 3];
        }
        acc = mad((float4)w, po, acc);
#endif
    }
