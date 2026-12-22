        // Loop over the values of a single tile
        
        // Perform the computation
        FLOAT4 A_k0, B_k0[OPTN];
        {
            int row = lidm;
            int col = lidn;
            
            A_k0.s0 = Alocal[0][row];
            A_k0.s1 = Alocal[1][row];
            A_k0.s2 = Alocal[2][row];
            A_k0.s3 = Alocal[3][row];
            
            #pragma unroll
            for (int wn=0; wn<OPTN; wn++) {
                B_k0[wn].s0 = Blocal[col][0];
                B_k0[wn].s1 = Blocal[col][1];
                B_k0[wn].s2 = Blocal[col][2];
                B_k0[wn].s3 = Blocal[col][3];
                sum[0][wn] += dot(A_k0, B_k0[wn]);
                col += TPWN;
            }
            
            #pragma unroll
            for(int wm=1; wm<OPTM; wm++) {
                row += TPWM;
                A_k0.s0 = Alocal[0][row];
                A_k0.s1 = Alocal[1][row];
                A_k0.s2 = Alocal[2][row];
                A_k0.s3 = Alocal[3][row];
                for (int wn=0; wn<OPTN; wn++) {
                    sum[wm][wn] += dot(A_k0, B_k0[wn]);
                }
            }
        }

        {
            int col = lidn;
            for (int wn=0; wn<OPTN; wn++) {
                B_k0[wn].s0 = Blocal[col][4];
                B_k0[wn].s1 = Blocal[col][5];
                B_k0[wn].s2 = Blocal[col][6];
                B_k0[wn].s3 = Blocal[col][7];
                col += TPWN;
            }
            int row = lidm;
            for (int wm=0; wm<OPTM; wm++) {
                A_k0.s0 = Alocal[4][row];
                A_k0.s1 = Alocal[5][row];
                A_k0.s2 = Alocal[6][row];
                A_k0.s3 = Alocal[7][row];
                for (int wn=0; wn<OPTN; wn++) {
                    sum[wm][wn] += dot(A_k0, B_k0[wn]);
                }
                row += TPWM;
            }
        }
