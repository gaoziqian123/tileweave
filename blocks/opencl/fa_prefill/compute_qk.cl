        // ---- phase 1: S = scale * Q.K^T ----
        for (int u = lid; u < p1_units; u += FA_WG_SIZE) {
            const int kloc = (u % num_kv_quad) << 2;
            const int qr0 = (u / num_kv_quad) << 2;
            // Clamp, don't branch: phase 2 overwrites out-of-range scores anyway.
            const int kread = min(k_start + kloc, max_len - 4);
            __local const FLOAT* qp = lq + qr0;
            __global const FLOAT* kp = past_key + key_base + kread;
            COMPUTE_FLOAT4 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
            for (int d = 0; d < FA_HEAD_DIM; ++d) {
                COMPUTE_FLOAT4 qv = CONVERT_COMPUTE_FLOAT4(vload4(0, qp + d * FA_TILE_Q));
                COMPUTE_FLOAT4 kv = CONVERT_COMPUTE_FLOAT4(vload4(0, kp + d * max_len));
                acc0 = mad((COMPUTE_FLOAT4)kv.x, qv, acc0);
                acc1 = mad((COMPUTE_FLOAT4)kv.y, qv, acc1);
                acc2 = mad((COMPUTE_FLOAT4)kv.z, qv, acc2);
                acc3 = mad((COMPUTE_FLOAT4)kv.w, qv, acc3);
            }
            const COMPUTE_FLOAT scale_c = (COMPUTE_FLOAT)scale;
            __local COMPUTE_FLOAT* sp = ls + kloc * FA_TILE_Q + qr0;
            vstore4(acc0 * scale_c, 0, sp);
            vstore4(acc1 * scale_c, 0, sp + FA_TILE_Q);
            vstore4(acc2 * scale_c, 0, sp + 2 * FA_TILE_Q);
            vstore4(acc3 * scale_c, 0, sp + 3 * FA_TILE_Q);
        }
