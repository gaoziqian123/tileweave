@H.inline
def softmax_worker_mask(v, m):
    log2e = H.broadcast_bits(0x3DC5, "float16", shape=(64,))
    cutoff = H.broadcast_bits(0xCC00, "float16", shape=(64,))
    lowest = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
    return H.select(m > cutoff, v + m * log2e, lowest)


@H.inline
def softmax_worker_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC, gqa):
    cols = H.ceildiv(kv_rows, 64)
    padded_rows = H.align_up(rows, 32)
    last_token = rows // gqa - 1
    lowest = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
    for g in H.serial(tid, H.ceildiv(rows, 64), nworkers):
        old_max = H.cast(H.load_vector(maxima[g * 64:g * 64 + 64]), "float16", numeric="qf32_convert")
        new_max = H.vector(shape=(64,), dtype="float16", init=0)
        part_sum = H.vector(shape=(64,), dtype="float32", init=0)
        # 最后一组可能只有 32 行的空间，行数按 32 补齐后截住。
        for q in H.serial(H.min(16, (padded_rows - g * 64) // 4)):
            # 填充行的 token 号截到最后一个有效 token，避免越界读 mask。
            ta = H.min((g * 64 + q * 4) // gqa, last_token)
            tb = H.min((g * 64 + q * 4 + 2) // gqa, last_token)

            # 第一遍：加 mask，存临时缓冲，求每行最大值。
            m0 = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
            m1 = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
            m2 = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
            m3 = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
            for j in H.serial(cols):
                za = H.local_vector_array(shape=(2, 64), dtype="float16")
                zb = H.local_vector_array(shape=(2, 64), dtype="float16")
                ra = H.local_vector_array(shape=(2, 64), dtype="float16")
                rb = H.local_vector_array(shape=(2, 64), dtype="float16")
                H.tile_load(za[0:2, :], scores[g * 64 + q * 4:g * 64 + q * 4 + 2, j * 64:j * 64 + 64])
                H.tile_load(zb[0:2, :], scores[g * 64 + q * 4 + 2:g * 64 + q * 4 + 4, j * 64:j * 64 + 64])
                H.unzip_rows(ra[0, :], ra[1, :], za[0:2, :])
                H.unzip_rows(rb[0, :], rb[1, :], zb[0:2, :])
                v0 = H.load_vector(ra[0, :64])
                v1 = H.load_vector(ra[1, :64])
                v2 = H.load_vector(rb[0, :64])
                v3 = H.load_vector(rb[1, :64])
                if H.present(mask):
                    # gqa 是偶数，所以一对行总属于同一个 token。
                    ma = H.load_vector(mask[ta, j * 64:j * 64 + 64])
                    v0 = softmax_worker_mask(v0, ma)
                    v1 = softmax_worker_mask(v1, ma)
                    if gqa % 4 == 0:
                        v2 = softmax_worker_mask(v2, ma)
                        v3 = softmax_worker_mask(v3, ma)
                    else:
                        mb = H.load_vector(mask[tb, j * 64:j * 64 + 64])
                        v2 = softmax_worker_mask(v2, mb)
                        v3 = softmax_worker_mask(v3, mb)
                if kv_rows - j * 64 < 64:
                    v0 = H.keep(v0, kv_rows - j * 64, fill=lowest)
                    v1 = H.keep(v1, kv_rows - j * 64, fill=lowest)
                    v2 = H.keep(v2, kv_rows - j * 64, fill=lowest)
                    v3 = H.keep(v3, kv_rows - j * 64, fill=lowest)
                m0 = H.max(m0, v0)
                m1 = H.max(m1, v1)
                m2 = H.max(m2, v2)
                m3 = H.max(m3, v3)
                H.store_vector(scratch[tid, 0, j * 64:j * 64 + 64], v0)
                H.store_vector(scratch[tid, 1, j * 64:j * 64 + 64], v1)
                H.store_vector(scratch[tid, 2, j * 64:j * 64 + 64], v2)
                H.store_vector(scratch[tid, 3, j * 64:j * 64 + 64], v3)

            # 只有第 q*4 到 q*4+3 个元素有意义，正好对应这 4 行。
            top = H.max(old_max, H.lane_max_x4(m0, m1, m2, m3))
            new_max = H.insert_lanes(new_max, top, q * 4, 4)
            t0 = H.broadcast(top[q * 4], "float16", shape=(64,))
            t1 = H.broadcast(top[q * 4 + 1], "float16", shape=(64,))
            t2 = H.broadcast(top[q * 4 + 2], "float16", shape=(64,))
            t3 = H.broadcast(top[q * 4 + 3], "float16", shape=(64,))

            # 第二遍：减最大值，取指数，累加行和，写回 tile。
            s0 = H.vector(shape=(64,), dtype="float32", init=0)
            s1 = H.vector(shape=(64,), dtype="float32", init=0)
            s2 = H.vector(shape=(64,), dtype="float32", init=0)
            s3 = H.vector(shape=(64,), dtype="float32", init=0)
            for j in H.serial(cols):
                pa = H.local_vector_array(shape=(2, 64), dtype="float16")
                pb = H.local_vector_array(shape=(2, 64), dtype="float16")
                ya = H.local_vector_array(shape=(2, 64), dtype="float16")
                yb = H.local_vector_array(shape=(2, 64), dtype="float16")
                e0 = H.exp2(H.load_vector(scratch[tid, 0, j * 64:j * 64 + 64]) - t0, numeric="hvx_f16_neg_fixed")
                e1 = H.exp2(H.load_vector(scratch[tid, 1, j * 64:j * 64 + 64]) - t1, numeric="hvx_f16_neg_fixed")
                e2 = H.exp2(H.load_vector(scratch[tid, 2, j * 64:j * 64 + 64]) - t2, numeric="hvx_f16_neg_fixed")
                e3 = H.exp2(H.load_vector(scratch[tid, 3, j * 64:j * 64 + 64]) - t3, numeric="hvx_f16_neg_fixed")
                s0 = H.lane_sum_add(s0, e0, accumulate_dtype="float32")
                s1 = H.lane_sum_add(s1, e1, accumulate_dtype="float32")
                s2 = H.lane_sum_add(s2, e2, accumulate_dtype="float32")
                s3 = H.lane_sum_add(s3, e3, accumulate_dtype="float32")
                H.store_vector(pa[0, :64], e0)
                H.store_vector(pa[1, :64], e1)
                H.store_vector(pb[0, :64], e2)
                H.store_vector(pb[1, :64], e3)
                H.zip_rows(ya[0:2, :], pa[0, :], pa[1, :])
                H.zip_rows(yb[0:2, :], pb[0, :], pb[1, :])
                H.tile_store(probabilities[g * 64 + q * 4:g * 64 + q * 4 + 2, j * 64:j * 64 + 64], ya[0:2, :])
                H.tile_store(probabilities[g * 64 + q * 4 + 2:g * 64 + q * 4 + 4, j * 64:j * 64 + 64], yb[0:2, :])
            part_sum = H.insert_lanes(part_sum, H.lane_sum_x4(s0, s1, s2, s3), q * 4, 4)

            # 短块：有效列所在的 64 列之后，整列写 0。
            for j in H.serial(cols, BC // 64):
                zero = H.local_vector_array(shape=(2, 64), dtype="float16")
                H.store_vector(zero[0, :64], H.vector(shape=(64,), dtype="float16", init=0))
                H.store_vector(zero[1, :64], H.vector(shape=(64,), dtype="float16", init=0))
                H.tile_store(probabilities[g * 64 + q * 4:g * 64 + q * 4 + 2, j * 64:j * 64 + 64], zero[0:2, :])
                H.tile_store(probabilities[g * 64 + q * 4 + 2:g * 64 + q * 4 + 4, j * 64:j * 64 + 64], zero[0:2, :])

        # 一组 64 行一起更新；填充行的最大值和系数置 0，保持有限。
        factor = H.exp2(old_max - new_max, numeric="hvx_f16_neg_fixed")
        if rows - g * 64 < 64:
            new_max = H.keep(new_max, rows - g * 64, fill=0)
            factor = H.keep(factor, rows - g * 64, fill=0)
        H.store_vector(maxima[g * 64:g * 64 + 64], H.cast(new_max, "float32"))
        old_sum = H.load_vector(sums[g * 64:g * 64 + 64])
        H.store_vector(sums[g * 64:g * 64 + 64], old_sum * H.cast(factor, "float32") + part_sum)
        H.scatter_diagonal(diagonal, first_row=g * 64, values=factor, valid_rows=rows - g * 64)


@H.worker
def softmax_worker(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC, gqa):
    H.stack_budget(16384)
    rows = H.scalar_cast(rows, "int32")
    kv_rows = H.scalar_cast(kv_rows, "int32")
    if kv_rows == BC:
        softmax_worker_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, BC, BC, gqa)
    else:
        softmax_worker_body(tid, nworkers, scores, probabilities, maxima, sums, diagonal, mask, scratch, rows, kv_rows, BC, gqa)
