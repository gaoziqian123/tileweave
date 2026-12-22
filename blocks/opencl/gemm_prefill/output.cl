    // Store the final results in C
    for (int wm=0; wm<OPTM; wm++) {
        int globalRow = offsetM + lidm + wm*TPWM;
        for (int wn=0; wn<OPTN; wn++) {
            int globalCol = offsetN + lidn + wn*TPWN;
            #ifdef BIAS
            sum[wm][wn] += bias[globalCol];
            #endif
            C[globalRow*N + globalCol] = sum[wm][wn];
        }
    }
