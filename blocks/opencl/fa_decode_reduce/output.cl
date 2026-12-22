    acc *= (l > 0.0f) ? (1.0f / l) : 0.0f;
#ifdef ATTENTION_C4
    store_attention_c4_4(output, CONVERT_FLOAT4(acc), 1, 0, hn * FD_HEAD_DIM + d4, dcount);
#else
    if (4 == dcount) {
        vstore4(CONVERT_FLOAT4(acc), 0, output + hn * FD_HEAD_DIM + d4);
    } else {
        store_scalar4(output, hn * FD_HEAD_DIM + d4, CONVERT_FLOAT4(acc), dcount);
    }
#endif
