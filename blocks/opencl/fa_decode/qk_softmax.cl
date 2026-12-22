#if (FD_CHUNK == 64) && defined(FD_QK_PAIR)
    // Adjacent KV entries are contiguous in K, so one lane can process a pair with vector loads.
    float2 qk2 = (float2)FA_NEG_INF;
    for (int u = lid; u < FD_CHUNK / 2; u += FD_WG_SIZE) {
        const int kg = k0 + (u << 1);
        if (kg + 2 <= kv_seq_len) {
            __global const FLOAT* kp = past_key + (kv_hn * FD_HEAD_DIM) * max_len + kg;
            float2 acc0 = 0.0f, acc1 = 0.0f;
            for (int d2 = 0; d2 < FD_HEAD_DIM; d2 += 2) {
                const float2 q2 = convert_float2(vload2(0, lqd + d2));
                acc0 = mad((float2)q2.x, convert_float2(vload2(0, kp + (d2 + 0) * max_len)), acc0);
                acc1 = mad((float2)q2.y, convert_float2(vload2(0, kp + (d2 + 1) * max_len)), acc1);
            }
            // The two chains split the dims by residue mod 2, each holding the whole 2-kv vector.
            qk2 = (acc0 + acc1) * scale;
            FD_APPLY_MASK(qk2.x, kg);
            FD_APPLY_MASK(qk2.y, kg + 1);
        } else if (kg < kv_seq_len) {
            // Trailing pair: only one valid row, and the float2 load would read the next kv row
            // past kv_seq_len, so do it scalar. At most one lane per workgroup takes this path;
            // lanes whose pair is wholly past kv_seq_len must keep their FA_NEG_INF scores.
            __global const FLOAT* kr = past_key + (kv_hn * FD_HEAD_DIM) * max_len + kg;
            float acc = 0.0f;
            for (int d = 0; d < FD_HEAD_DIM; ++d) {
                acc = mad((float)lqd[d], (float)kr[d * max_len], acc);
            }
            qk2.x = acc * scale;
            FD_APPLY_MASK(qk2.x, kg);
        }
    }
    // The 32 pair lanes cover all 64 slots of lsd; slots past kv_seq_len hold FA_NEG_INF scores,
    // which become 0 in the prob pass below.
    if (lid < FD_CHUNK / 2) {
        vstore2(qk2, lid, lsd);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Every work-item reduces the whole chunk redundantly: all lanes read the same address on
    // each step, so it is a broadcast and needs no barrier, unlike a tree reduction.
    float m = FA_NEG_INF;
    float4 m4 = (float4)FA_NEG_INF;
    for (int i = 0; i < FD_CHUNK; i += 4) {
        m4 = fmax(m4, vload4(0, lsd + i));
    }
    m = fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w));
    float2 p2 = (float2)0.0f;
    p2.x = (qk2.x <= FA_NEG_TEST) ? 0.0f : native_exp(qk2.x - m);
    p2.y = (qk2.y <= FA_NEG_TEST) ? 0.0f : native_exp(qk2.y - m);
    if (lid < FD_CHUNK / 2) {
        vstore2(p2, lid, lsd);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Same broadcast shape as the max; the summation order differs from a scalar loop, so l is
    // not bit-identical -- it is an fp32 accumulator that the reduce kernel divides by.
    float l = 0.0f;
    float4 l4 = (float4)0.0f;
    for (int i = 0; i < FD_CHUNK; i += 4) {
        l4 += vload4(0, lsd + i);
    }
    l = (l4.x + l4.y) + (l4.z + l4.w);
#else
    // K is [.., headDim, maxLen], so consecutive kv of one dim are contiguous and lanes working on
    // neighbouring kv coalesce.
    for (int kk = lid; kk < FD_CHUNK; kk += FD_WG_SIZE) {
        const int kg = k0 + kk;
        float s = FA_NEG_INF;
        if (kg < kv_seq_len) {
            __global const FLOAT* kp = past_key + (kv_hn * FD_HEAD_DIM) * max_len + kg;
            float acc = 0.0f;
            for (int d = 0; d < FD_HEAD_DIM; ++d) {
                acc = mad((float)lqd[d], (float)kp[d * max_len], acc);
            }
            s = acc * scale;
            FD_APPLY_MASK(s, kg);
        }
        lsd[kk] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Every work-item reduces the chunk through broadcast local reads; vector loads shorten the
    // serial dependency chain without a tree-reduction barrier.
    float m = FA_NEG_INF;
#if (FD_CHUNK % 4) == 0
    float4 m4 = (float4)FA_NEG_INF;
    for (int i = 0; i < FD_CHUNK; i += 4) {
        m4 = fmax(m4, vload4(0, lsd + i));
    }
    m = fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w));
#else
    for (int i = 0; i < FD_CHUNK; ++i) {
        m = fmax(m, lsd[i]);
    }
#endif
    // Everyone is done reading the scores before they are overwritten with probabilities. The
    // score is re-read from local rather than kept private, because a lane no longer owns exactly
    // one kv.
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int kk = lid; kk < FD_CHUNK; kk += FD_WG_SIZE) {
        const float s = lsd[kk];
        lsd[kk] = (s <= FA_NEG_TEST) ? 0.0f : native_exp(s - m);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Same shape. The summation order differs from the scalar loop, so l is not bit-identical --
    // it is an fp32 accumulator that the reduce kernel divides by.
    float l = 0.0f;
#if (FD_CHUNK % 4) == 0
    float4 l4 = (float4)0.0f;
    for (int i = 0; i < FD_CHUNK; i += 4) {
        l4 += vload4(0, lsd + i);
    }
    l = (l4.x + l4.y) + (l4.z + l4.w);
#else
    for (int i = 0; i < FD_CHUNK; ++i) {
        l += lsd[i];
    }
#endif
#endif
