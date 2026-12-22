    COMPUTE_FLOAT4 out[4];

    #ifdef BIAS
    COMPUTE_FLOAT4 bias = CONVERT_COMPUTE_FLOAT4(vload4(0, input_c + idn));
    #pragma unroll
    for(int i = 0; i < 4; ++i){
        out[i] = bias;
    }
    #else
    #pragma unroll
    for(int i = 0; i < 4; ++i){
        out[i] = (COMPUTE_FLOAT4)0;
    }
    #endif
