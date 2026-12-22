    const int lid = get_local_id(0);
    const int q_start = get_group_id(0) * FA_TILE_Q;
    const int z = get_global_id(1); // batch * headNum
    const int b = z / head_num;
    const int hn = z % head_num;
    const int kv_hn = hn / NUMHEAD_GROUP_SIZE;

    __local FLOAT lq[FA_HEAD_DIM_4 * FA_TILE_Q]; // Q tile, [headDim rounded to 4][FA_TILE_Q]
    __local COMPUTE_FLOAT ls[FA_TILE_KV * FA_TILE_Q]; // S then P, [FA_TILE_KV][FA_TILE_Q]
    __local float lred[FA_TILE_Q * FA_TPR];    // per-row partials of max / sum
    __local float ll[FA_TILE_Q];               // running row sum
    __local float la[FA_TILE_Q];               // this block's rescale factor
