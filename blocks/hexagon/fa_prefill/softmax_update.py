@H.worker
def softmax_worker(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows):
    count = H.ceildiv(H.ceildiv(rows, 64), nworkers)
    first, last = H.min(tid * count * 64, rows), H.min((tid + 1) * count * 64, rows)
    neg = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
    log2e = H.broadcast_bits(0x3DC5, "float16", shape=(64,))
    threshold = H.broadcast_bits(0xCC00, "float16", shape=(64,))
    for base in H.serial(first, last, 64):
        previous = H.load_vector(maxima[base:base + 64])
        rowmax = neg
        rowsum = H.vector(shape=(64,), dtype="float16", init=0)
        for off in H.serial(0, H.min(64, last - base), 2):
            row = base + off
            max0, max1 = neg, neg
            for c in H.serial(0, kv_rows, 64):
                valid = H.min(64, kv_rows - c)
                # 逻辑读取两行，得到shape=(2, 64)；不用专门的物理行对API。
                values = H.load_vector(scores[row:row + 2, c:c + valid], shape=(2, 64), fill=neg)
                a, b = values[0], values[1]
                if H.present(mask):
                    ma = H.load_vector(mask[row // 4, c:c + valid], shape=(64,), fill=neg)
                    mb = H.load_vector(mask[(row + 1) // 4, c:c + valid], shape=(64,), fill=neg)
                    a = H.select((ma > threshold), a + ma * log2e, neg)
                    b = H.select((mb > threshold), b + mb * log2e, neg)
                H.store_vector(scratch[tid, 0, c:c + 64], a)
                H.store_vector(scratch[tid, 1, c:c + 64], b)
                max0, max1 = H.max(max0, a), H.max(max1, b)
            seed0 = H.cast(H.broadcast(previous[off], "float32", shape=(1,)), "float16", numeric="qf32_convert")
            seed1 = H.cast(H.broadcast(previous[off + 1], "float32", shape=(1,)), "float16", numeric="qf32_convert")
            m0 = H.max(seed0, H.reduce_max(max0, axis=0, keepdims=True))
            m1 = H.max(seed1, H.reduce_max(max1, axis=0, keepdims=True))
            # insert_pair keeps rowmax register-resident: lanes off/off+1 take the
            # broadcast m0/m1 values, all other lanes keep the running rowmax.
            rowmax = H.insert_pair(rowmax, H.broadcast(m0, "float16", shape=(64,)),
                                   H.broadcast(m1, "float16", shape=(64,)), off)
            # 两条独立qf32累加链，禁止合并成另一种sum实现。
            acc0 = H.vector(shape=(32,), dtype="qf32", init=0)
            acc1 = H.vector(shape=(32,), dtype="qf32", init=0)
            for c in H.serial(0, kv_rows, 64):
                p0 = H.exp2(H.load_vector(scratch[tid, 0, c:c + 64]) - m0, numeric="hvx_f16")
                p1 = H.exp2(H.load_vector(scratch[tid, 1, c:c + 64]) - m1, numeric="hvx_f16")
                acc0 = H.sum_accumulate(acc0, p0, numeric="qf32")
                acc1 = H.sum_accumulate(acc1, p1, numeric="qf32")
                valid = H.min(64, kv_rows - c)
                H.zip_store(probabilities[row:row + 2, c:c + valid], p0, p1)
            s0, s1 = H.sum_finish(acc0), H.sum_finish(acc1)
            rowsum = H.insert_pair(rowsum,
                                   H.cast(H.broadcast(s0, "float32", shape=(64,)), "float16", numeric="qf32_convert"),
                                   H.cast(H.broadcast(s1, "float32", shape=(64,)), "float16", numeric="qf32_convert"), off)
        current = H.max(previous, H.cast(rowmax, "float32"))
        factor16 = H.exp2(H.cast(previous - current, "float16", numeric="qf32_convert"), numeric="hvx_f16")
        factor = H.cast(factor16, "float32")
        row_sums = H.cast(rowsum, "float32")
        H.store_vector(sums[base:base + 64], H.load_vector(sums[base:base + 64]) * factor + row_sums)
        H.store_vector(maxima[base:base + 64], current)
        H.scatter_diagonal(diagonal, first_row=base, values=factor16, valid_rows=H.min(64, rows - base))
