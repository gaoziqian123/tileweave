    const int K4 = (K + 3)/4;
    #ifdef K_LEAVE
    const int loop_end = max(K4 - 1, 0);
    const int remain = K - loop_end*4;
    #else
    const int loop_end = K4;
    #endif
    
    #ifdef TRANSPOSE_A
    __global const FLOAT* input_a_offset = input_a + idm; // K x M
    #else
    __global const FLOAT* input_a_offset = input_a + idm * K; // M x K
    #endif
    
    #ifdef TRANSPOSE_B
    __global const FLOAT* input_b_offset = input_b + idn * K; // N x K
    #else
    __global const FLOAT* input_b_offset = input_b + idn; // K x N
    #endif
