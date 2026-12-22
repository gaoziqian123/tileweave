    const int lid = get_local_id(0);
    const int chunk = get_group_id(0);
    const int hn = get_global_id(1);
    const int kv_hn = hn / NUMHEAD_GROUP_SIZE;
    const int k0 = chunk * FD_CHUNK;
#ifdef FD_ADD_MASK
    const int mask_start = kv_seq_len - mask_kv_len;
#endif

    __local float lsd[FD_CHUNK];
    __local FLOAT lqd[FD_HEAD_DIM];

