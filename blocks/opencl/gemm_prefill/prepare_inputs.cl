    for (int t=0; t<numLoops; t++) {
        // Load one work-group of A and B into local memory
        for (int la=0; la<LPTA; la++) {
            int id = la*TPWN*TPWM + lid;
            int row = id % OPWM;
            int col = id / OPWM;
            int tiledIndex = CPWK*t + col;
            #ifdef TRANSPOSE_A
            // [K, M]
            Alocal[col][row] = A[tiledIndex*M + (offsetM + row)];
            #else
            // [M, K]
            Alocal[col][row] = A[(offsetM + row)*K + tiledIndex];
            #endif
        }

        for (int la=0; la<LPTB; la++) {
            int id = la*TPWN*TPWM + lid;
            int row = id % OPWN;
            int col = id / OPWN;
            int tiledIndex = CPWK*t + col;
            #ifdef TRANSPOSE_B
            // [N, K]
            Blocal[row][col] = B[(offsetN + row)*K + tiledIndex];
            #else
            // [K, N]
            Blocal[row][col] = B[tiledIndex*N + offsetN + row];
            #endif
        }
        
        // Synchronise to make sure the tile is loaded
        barrier(CLK_LOCAL_MEM_FENCE);

