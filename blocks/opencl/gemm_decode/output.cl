    const int out_offset = idm * N + idn;
    #ifdef M_LEAVE
    if(idm + 3 >= M){
        #ifdef N_LEAVE
        if(idn + 3 >= N){
            const int remain_n = N - idn;
            for (int vec_m = 0; vec_m < M - idm; ++vec_m){
                const int out_idx = out_offset + vec_m * N;
                output_c[out_idx] = out[vec_m].x;
                if(remain_n > 1) { output_c[out_idx + 1] = out[vec_m].y; }
                if(remain_n > 2) { output_c[out_idx + 2] = out[vec_m].z; }
                if(remain_n > 3) { output_c[out_idx + 3] = out[vec_m].w; }
            }
        } else {
        #endif
            for (int vec_m = 0; vec_m < M - idm; ++vec_m){
                vstore4(CONVERT_FLOAT4(out[vec_m]), 0, output_c + out_offset + vec_m * N);
            }
            
        #ifdef N_LEAVE
        }
        #endif
    } else{
    #endif
        #ifdef N_LEAVE
        if(idn + 3 >= N){
            const int remain_n = N - idn;
            #pragma unroll
            for (int vec_m = 0; vec_m < 4; ++vec_m){
                const int out_idx = out_offset + vec_m * N;
                output_c[out_idx] = out[vec_m].x;
                if(remain_n > 1) { output_c[out_idx + 1] = out[vec_m].y; }
                if(remain_n > 2) { output_c[out_idx + 2] = out[vec_m].z; }
                if(remain_n > 3) { output_c[out_idx + 3] = out[vec_m].w; }
            }
        } else {
        #endif
            #pragma unroll
            for (int vec_m = 0; vec_m < 4; ++vec_m){
                vstore4(CONVERT_FLOAT4(out[vec_m]), 0, output_c + out_offset + vec_m * N);
            }
        #ifdef N_LEAVE
        }
        #endif
    #ifdef M_LEAVE
    }
    #endif
