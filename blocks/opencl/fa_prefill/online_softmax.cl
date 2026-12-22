        // ---- phase 2: mask + online softmax, FA_TPR work-items per row ----
        {
            const int q = q_start + p2_row;
            const int kv_valid = kv_seq_len - k_start;
            #if defined(ADD_MASK) || defined(SET_MASK)
            const int mask_clp = k_start + mask_kv_len - kv_seq_len;
            const int mask_row = b * mask_batch_stride + q * mask_kv_len;
            // A plane shorter than the query leaves its trailing rows unmasked, the same way a
            // plane shorter than the kv axis leaves the history columns unmasked. Hoisted out of
            // the kv loop: it only depends on the row.
            const bool mask_on = q < mask_q_len;
            #elif !defined(NO_MASK)
            const int kv_valid_offset = kv_seq_len - seq_len;
            #endif
            float pmax = FA_NEG_INF;
            for (int j = 0; j < FA_KV_PER_THREAD; ++j) {
                const int kk = p2_beg + j;
                float s = (float)ls[kk * FA_TILE_Q + p2_row];
                if (kk >= kv_valid || q >= seq_len) {
                    s = FA_NEG_INF;
                } else {
                    #ifdef ADD_MASK
                    const int kc = mask_clp + kk;
                    if (mask_on && kc >= 0 && kc < mask_kv_len) {
                        s += (float)mask[mask_row + kc];
                    }
                    #elif defined(SET_MASK)
                    const int kc = mask_clp + kk;
                    if (mask_on && (!(kc >= 0 && kc < mask_kv_len) || mask[mask_row + kc] == 0)) {
                        s = FA_NEG_INF;
                    }
                    #elif !defined(NO_MASK)
                    if (k_start + kk > kv_valid_offset + q) {
                        s = FA_NEG_INF;
                    }
                    #endif
                    // Normalize -inf / -FLT_MAX / NaN onto the sentinel.
                    s = fmax(s, FA_NEG_INF);
                }
                ls[kk * FA_TILE_Q + p2_row] = (COMPUTE_FLOAT)s;
                pmax = fmax(pmax, s);
            }
            lred[p2_sub * FA_TILE_Q + p2_row] = pmax;
            barrier(CLK_LOCAL_MEM_FENCE);

            float m_blk = FA_NEG_INF;
            for (int t = 0; t < FA_TPR; ++t) {
                m_blk = fmax(m_blk, lred[t * FA_TILE_Q + p2_row]);
            }
            const float m_new = fmax(m_prev, m_blk);
            const float alpha = native_exp(m_prev - m_new);
            float psum = 0.0f;
            for (int j = 0; j < FA_KV_PER_THREAD; ++j) {
                const int kk = p2_beg + j;
                const float s = (float)ls[kk * FA_TILE_Q + p2_row];
                const float p = (s <= FA_NEG_TEST) ? 0.0f : native_exp(s - m_new);
                ls[kk * FA_TILE_Q + p2_row] = (COMPUTE_FLOAT)p;
                psum += p;
            }
            m_prev = m_new;
            // All reads of lred are done, so it can be reused now.
            barrier(CLK_LOCAL_MEM_FENCE);
            lred[p2_sub * FA_TILE_Q + p2_row] = psum;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (0 == p2_sub) {
                float l_blk = 0.0f;
                for (int t = 0; t < FA_TPR; ++t) {
                    l_blk += lred[t * FA_TILE_Q + p2_row];
                }
                ll[p2_row] = ll[p2_row] * alpha + l_blk;
                la[p2_row] = alpha;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
