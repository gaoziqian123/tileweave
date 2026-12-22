@H.inline
def softmax_worker_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC, gqa):
    """v4: the v3 sloop=2 body (score / probability tile vectors as registers, four rows per step, gqa even) written the
    way the blind block set A3 (tileweave/pilot/fa_prefill_v3-20261213/agent/blocks.py) writes it: every row / column
    subscript is spelled inline (blk * 64 + grp * 4, ch * 64) instead of through bound temporaries (base / off / row /
    c / valid), the chunk loops have no 'c < kv_rows' guard (ch < ceildiv(kv_rows, 64) already implies it), and the
    lane sums are accumulated after the probability stores.  The compiler then sees the 64-row block start and the
    4-row group offset as affine in the loop variables, which gives aligned whole-vector loads of maxima / sums and a
    vector replicate for the per-row maximum broadcast.  Per-element arithmetic is the same as v3 (mask add, select,
    row maximum, exponent, lane-sum states in FP32, m / l update, diagonal of the rescale factors).
    """
    neg = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
    log2e = H.broadcast_bits(0x3DC5, "float16", shape=(64,))
    thr = H.broadcast_bits(0xCC00, "float16", shape=(64,))
    nb = H.ceildiv(rows, 64)
    count = H.ceildiv(nb, nworkers)
    for blk in H.serial(H.min(tid * count, nb), H.min((tid + 1) * count, nb)):
        prev32 = H.load_vector(maxima[blk * 64:blk * 64 + 64])
        prev16 = H.cast(prev32, "float16", numeric="qf32_convert")
        rowmax16 = neg
        rowsum32 = H.vector(shape=(64,), dtype="float32", init=0)
        for grp in H.serial(H.ceildiv(H.min(64, rows - blk * 64), 4)):
            # pass 1: masked logits of rows blk*64+grp*4 .. +3 into scratch, running lane maxima
            mx0 = neg
            mx1 = neg
            mx2 = neg
            mx3 = neg
            for ch in H.serial(H.ceildiv(kv_rows, 64)):
                za = H.local_vector_array(shape=(2, 64), dtype="float16")
                zb = H.local_vector_array(shape=(2, 64), dtype="float16")
                xr = H.local_vector_array(shape=(4, 64), dtype="float16")
                H.tile_load(za[0:2, :], scores[blk * 64 + grp * 4:blk * 64 + grp * 4 + 2, ch * 64:ch * 64 + 64])
                H.tile_load(zb[0:2, :], scores[blk * 64 + grp * 4 + 2:blk * 64 + grp * 4 + 4, ch * 64:ch * 64 + 64])
                H.unzip_rows(xr[0, :], xr[1, :], za[0:2, :])
                H.unzip_rows(xr[2, :], xr[3, :], zb[0:2, :])
                x0 = H.load_vector(xr[0, :64])
                x1 = H.load_vector(xr[1, :64])
                x2 = H.load_vector(xr[2, :64])
                x3 = H.load_vector(xr[3, :64])
                if H.present(mask):
                    ma = H.load_vector(mask[(blk * 64 + grp * 4) // gqa, ch * 64:ch * 64 + 64], shape=(64,), fill=neg)
                    mla = ma * log2e
                    x0 = H.select(ma > thr, x0 + mla, neg)
                    x1 = H.select(ma > thr, x1 + mla, neg)
                    if gqa % 4 == 0:
                        x2 = H.select(ma > thr, x2 + mla, neg)
                        x3 = H.select(ma > thr, x3 + mla, neg)
                    else:
                        # gqa even, not a multiple of 4: rows +2, +3 may be the next token (its own mask row; clamped
                        # to the last valid token for the padding rows of an odd token count)
                        mb = H.load_vector(mask[H.min((blk * 64 + grp * 4 + 2) // gqa, (rows - 1) // gqa),
                                                ch * 64:ch * 64 + 64], shape=(64,), fill=neg)
                        mlb = mb * log2e
                        x2 = H.select(mb > thr, x2 + mlb, neg)
                        x3 = H.select(mb > thr, x3 + mlb, neg)
                if kv_rows - ch * 64 < 64:
                    x0 = H.keep(x0, kv_rows - ch * 64, fill=neg)
                    x1 = H.keep(x1, kv_rows - ch * 64, fill=neg)
                    x2 = H.keep(x2, kv_rows - ch * 64, fill=neg)
                    x3 = H.keep(x3, kv_rows - ch * 64, fill=neg)
                H.store_vector(scratch[tid, 0, ch * 64:ch * 64 + 64], x0)
                H.store_vector(scratch[tid, 1, ch * 64:ch * 64 + 64], x1)
                H.store_vector(scratch[tid, 2, ch * 64:ch * 64 + 64], x2)
                H.store_vector(scratch[tid, 3, ch * 64:ch * 64 + 64], x3)
                mx0 = H.max(mx0, x0)
                mx1 = H.max(mx1, x1)
                mx2 = H.max(mx2, x2)
                mx3 = H.max(mx3, x3)
            # lanes grp*4 .. grp*4+3 of m4: new running maxima of the four rows (period-4 result)
            m4 = H.max(H.lane_max_x4(mx0, mx1, mx2, mx3), prev16)
            rowmax16 = H.insert_lanes(rowmax16, m4, grp * 4, 4)
            b0 = H.broadcast(m4[grp * 4], "float16", shape=(64,))
            b1 = H.broadcast(m4[grp * 4 + 1], "float16", shape=(64,))
            b2 = H.broadcast(m4[grp * 4 + 2], "float16", shape=(64,))
            b3 = H.broadcast(m4[grp * 4 + 3], "float16", shape=(64,))
            acc0 = H.vector(shape=(64,), dtype="float32", init=0)
            acc1 = H.vector(shape=(64,), dtype="float32", init=0)
            acc2 = H.vector(shape=(64,), dtype="float32", init=0)
            acc3 = H.vector(shape=(64,), dtype="float32", init=0)
            # pass 2: exponentials into the probability tiles, lane sums
            for ch in H.serial(H.ceildiv(kv_rows, 64)):
                pr = H.local_vector_array(shape=(4, 64), dtype="float16")
                za = H.local_vector_array(shape=(2, 64), dtype="float16")
                zb = H.local_vector_array(shape=(2, 64), dtype="float16")
                p0 = H.exp2(H.load_vector(scratch[tid, 0, ch * 64:ch * 64 + 64]) - b0, numeric="hvx_f16_neg_fixed")
                p1 = H.exp2(H.load_vector(scratch[tid, 1, ch * 64:ch * 64 + 64]) - b1, numeric="hvx_f16_neg_fixed")
                p2 = H.exp2(H.load_vector(scratch[tid, 2, ch * 64:ch * 64 + 64]) - b2, numeric="hvx_f16_neg_fixed")
                p3 = H.exp2(H.load_vector(scratch[tid, 3, ch * 64:ch * 64 + 64]) - b3, numeric="hvx_f16_neg_fixed")
                if ch * 64 + 64 > kv_rows:
                    p0 = H.keep(p0, kv_rows - ch * 64, fill=0)
                    p1 = H.keep(p1, kv_rows - ch * 64, fill=0)
                    p2 = H.keep(p2, kv_rows - ch * 64, fill=0)
                    p3 = H.keep(p3, kv_rows - ch * 64, fill=0)
                H.store_vector(pr[0, :64], p0)
                H.store_vector(pr[1, :64], p1)
                H.store_vector(pr[2, :64], p2)
                H.store_vector(pr[3, :64], p3)
                H.zip_rows(za[0:2, :], pr[0, :], pr[1, :])
                H.zip_rows(zb[0:2, :], pr[2, :], pr[3, :])
                H.tile_store(probabilities[blk * 64 + grp * 4:blk * 64 + grp * 4 + 2, ch * 64:ch * 64 + 64], za[0:2, :])
                H.tile_store(probabilities[blk * 64 + grp * 4 + 2:blk * 64 + grp * 4 + 4, ch * 64:ch * 64 + 64], zb[0:2, :])
                acc0 = H.lane_sum_add(acc0, p0, accumulate_dtype="float32")
                acc1 = H.lane_sum_add(acc1, p1, accumulate_dtype="float32")
                acc2 = H.lane_sum_add(acc2, p2, accumulate_dtype="float32")
                acc3 = H.lane_sum_add(acc3, p3, accumulate_dtype="float32")
            s4 = H.lane_sum_x4(acc0, acc1, acc2, acc3)
            rowsum32 = H.insert_lanes(rowsum32, s4, grp * 4, 4)
        cur32 = H.max(prev32, H.cast(rowmax16, "float32"))
        f16 = H.exp2(H.cast(prev32 - cur32, "float16", numeric="qf32_convert"), numeric="hvx_f16_neg_fixed")
        H.store_vector(sums[blk * 64:blk * 64 + 64],
                       H.load_vector(sums[blk * 64:blk * 64 + 64]) * H.cast(f16, "float32") + rowsum32)
        H.store_vector(maxima[blk * 64:blk * 64 + 64], cur32)
        H.scatter_diagonal(diagonal, first_row=blk * 64, values=f16, valid_rows=H.min(64, rows - blk * 64))


@H.worker
def softmax_worker(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC, gqa):
    H.stack_budget(20480)
    rows = H.scalar_cast(rows, "int32")
    kv_rows = H.scalar_cast(kv_rows, "int32")
    if kv_rows == BC:
        softmax_worker_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, BC, BC, gqa)
    else:
        softmax_worker_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC, gqa)
