        // ---- phase 3: O = O * alpha + P.V ----
        // Guarded, but the barrier below stays outside: it has to be reached by every lane.
        if (p3_active) {
            out0 *= (COMPUTE_FLOAT)la[r0];
            out1 *= (COMPUTE_FLOAT)la[r0 + 1];
            out2 *= (COMPUTE_FLOAT)la[r0 + 2];
            out3 *= (COMPUTE_FLOAT)la[r0 + 3];
            // kv_end, not kv_seq_len: P is zero past it for every row of this tile.
            const int kv_valid = min(FA_TILE_KV, kv_end - k_start);
            __global const FLOAT* vp = past_value + value_base + k_start * FA_HEAD_DIM;
            for (int kk = 0; kk < kv_valid; ++kk) {
                COMPUTE_FLOAT4 p = vload4(0, ls + kk * FA_TILE_Q + r0);
#if (FA_HEAD_DIM % 8) == 0
                COMPUTE_FLOAT8 vv = CONVERT_COMPUTE_FLOAT8(vload8(0, vp + kk * FA_HEAD_DIM));
#else
                // V is [.. ][maxLen][headDim] with no padding on the dim axis, so the trailing
                // group cannot be read as a whole vload8. Compile-time branch, so this covers
                // every group and not just the short one -- p3_dims is 8 for all but the last.
                // The aligned case above keeps its vector load in this hot loop.
                COMPUTE_FLOAT8 vv = 0;
                {
                    __global const FLOAT* vrow = vp + kk * FA_HEAD_DIM;
                    vv.s0 = (COMPUTE_FLOAT)vrow[0];
                    if (p3_dims > 1) { vv.s1 = (COMPUTE_FLOAT)vrow[1]; }
                    if (p3_dims > 2) { vv.s2 = (COMPUTE_FLOAT)vrow[2]; }
                    if (p3_dims > 3) { vv.s3 = (COMPUTE_FLOAT)vrow[3]; }
                    if (p3_dims > 4) { vv.s4 = (COMPUTE_FLOAT)vrow[4]; }
                    if (p3_dims > 5) { vv.s5 = (COMPUTE_FLOAT)vrow[5]; }
                    if (p3_dims > 6) { vv.s6 = (COMPUTE_FLOAT)vrow[6]; }
                    if (p3_dims > 7) { vv.s7 = (COMPUTE_FLOAT)vrow[7]; }
                }
#endif
                out0 = mad((COMPUTE_FLOAT8)p.x, vv, out0);
                out1 = mad((COMPUTE_FLOAT8)p.y, vv, out1);
                out2 = mad((COMPUTE_FLOAT8)p.z, vv, out2);
                out3 = mad((COMPUTE_FLOAT8)p.w, vv, out3);
            }
        }
