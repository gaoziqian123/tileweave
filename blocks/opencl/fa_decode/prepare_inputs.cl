    for (int d = lid; d < FD_HEAD_DIM; d += FD_WG_SIZE) {
        lqd[d] = query[hn * FD_HEAD_DIM + d];
    }
    // The last chunk appends the current KV row before reading it. The input is contiguous for the
    // single-token, single-batch decode shape, including NC4HW4 where the sequence stride is one.
    // Other chunks only need to synchronize local query loading.
#ifdef FD_SKIP_KV_WRITE
    // Shared cache: the owning layer already wrote this row, and key / value here are placeholders.
    barrier(CLK_LOCAL_MEM_FENCE);
#else
    if (chunk == num_chunk - 1) {
        const int past_len = kv_seq_len - 1;
        const int kv_base = kv_hn * FD_HEAD_DIM;
        __global FLOAT* vrow = past_value_out + (kv_hn * max_len + past_len) * FD_HEAD_DIM;
        for (int d = lid; d < FD_HEAD_DIM; d += FD_WG_SIZE) {
            past_key_out[(kv_base + d) * max_len + past_len] = key[kv_base + d];
            vrow[d] = value[kv_base + d];
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    } else {
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#endif
