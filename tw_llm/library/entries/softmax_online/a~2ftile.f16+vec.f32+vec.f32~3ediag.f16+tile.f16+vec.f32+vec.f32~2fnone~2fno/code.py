@H.inline
def softmax_nomask_body(tid, nworkers, scores, probs, maxima, sums, rescale, rows, kv_rows, BC):
    cols = H.ceildiv(kv_rows, 64)
    padded_rows = H.align_up(rows, 32)
    lowest = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
    for g in H.serial(tid, H.ceildiv(rows, 64), nworkers):
        old_max = H.cast(H.load_vector(maxima[g * 64:g * 64 + 64]), "float16", numeric="qf32_convert")
        new_max = H.vector(shape=(64,), dtype="float16", init=0)
        part_sum = H.vector(shape=(64,), dtype="float32", init=0)
        # 最后一组可能只有 32 行的空间，行数按 32 补齐后截住。
        for q in H.serial(H.min(16, (padded_rows - g * 64) // 4)):
            # 第一遍：直接在 tile 向量上求最大值，偶数位和奇数位各是一行。
            ma = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
            mb = H.broadcast_bits(0xFBFF, "float16", shape=(64,))
            for j in H.serial(cols):
                za = H.local_vector_array(shape=(2, 64), dtype="float16")
                zb = H.local_vector_array(shape=(2, 64), dtype="float16")
                ra = H.local_vector_array(shape=(2, 64), dtype="float16")
                rb = H.local_vector_array(shape=(2, 64), dtype="float16")
                H.tile_load(za[0:2, :], scores[g * 64 + q * 4:g * 64 + q * 4 + 2, j * 64:j * 64 + 64])
                H.tile_load(zb[0:2, :], scores[g * 64 + q * 4 + 2:g * 64 + q * 4 + 4, j * 64:j * 64 + 64])
                if kv_rows - j * 64 < 64:
                    # 尾部的列换成负无穷，要先还原成自然列序。
                    H.unzip_rows(ra[0, :], ra[1, :], za[0:2, :])
                    H.unzip_rows(rb[0, :], rb[1, :], zb[0:2, :])
                    H.store_vector(ra[0, :64], H.keep(H.load_vector(ra[0, :64]), kv_rows - j * 64, fill=lowest))
                    H.store_vector(ra[1, :64], H.keep(H.load_vector(ra[1, :64]), kv_rows - j * 64, fill=lowest))
                    H.store_vector(rb[0, :64], H.keep(H.load_vector(rb[0, :64]), kv_rows - j * 64, fill=lowest))
                    H.store_vector(rb[1, :64], H.keep(H.load_vector(rb[1, :64]), kv_rows - j * 64, fill=lowest))
                    H.zip_rows(za[0:2, :], ra[0, :], ra[1, :])
                    H.zip_rows(zb[0:2, :], rb[0, :], rb[1, :])
                ma = H.max(ma, H.max(H.load_vector(za[0, :64]), H.load_vector(za[1, :64])))
                mb = H.max(mb, H.max(H.load_vector(zb[0, :64]), H.load_vector(zb[1, :64])))

            # 把交错的最大值拆成 4 行，再做行内归约。
            xa = H.local_vector_array(shape=(2, 64), dtype="float16")
            xb = H.local_vector_array(shape=(2, 64), dtype="float16")
            wa = H.local_vector_array(shape=(2, 64), dtype="float16")
            wb = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.store_vector(xa[0, :64], ma)
            H.store_vector(xa[1, :64], ma)
            H.store_vector(xb[0, :64], mb)
            H.store_vector(xb[1, :64], mb)
            H.unzip_rows(wa[0, :], wa[1, :], xa[0:2, :])
            H.unzip_rows(wb[0, :], wb[1, :], xb[0:2, :])
            m0 = H.load_vector(wa[0, :64])
            m1 = H.load_vector(wa[1, :64])
            m2 = H.load_vector(wb[0, :64])
            m3 = H.load_vector(wb[1, :64])

            # 只有第 q*4 到 q*4+3 个元素有意义，正好对应这 4 行。
            top = H.max(old_max, H.lane_max_x4(m0, m1, m2, m3))
            new_max = H.insert_lanes(new_max, top, q * 4, 4)

            # 每对行的最大值交错成 tile 向量的格式，两个 tile 向量内容相同。
            ua = H.local_vector_array(shape=(2, 64), dtype="float16")
            ub = H.local_vector_array(shape=(2, 64), dtype="float16")
            ta = H.local_vector_array(shape=(2, 64), dtype="float16")
            tb = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.store_vector(ua[0, :64], H.broadcast(top[q * 4], "float16", shape=(64,)))
            H.store_vector(ua[1, :64], H.broadcast(top[q * 4 + 1], "float16", shape=(64,)))
            H.store_vector(ub[0, :64], H.broadcast(top[q * 4 + 2], "float16", shape=(64,)))
            H.store_vector(ub[1, :64], H.broadcast(top[q * 4 + 3], "float16", shape=(64,)))
            H.zip_rows(ta[0:2, :], ua[0, :], ua[1, :])
            H.zip_rows(tb[0:2, :], ub[0, :], ub[1, :])
            top_a = H.load_vector(ta[0, :64])
            top_b = H.load_vector(tb[0, :64])

            # 第二遍：减最大值，取指数，写回 tile，拆行后累加行和。
            s0 = H.vector(shape=(64,), dtype="float32", init=0)
            s1 = H.vector(shape=(64,), dtype="float32", init=0)
            s2 = H.vector(shape=(64,), dtype="float32", init=0)
            s3 = H.vector(shape=(64,), dtype="float32", init=0)
            for j in H.serial(cols):
                ya = H.local_vector_array(shape=(2, 64), dtype="float16")
                yb = H.local_vector_array(shape=(2, 64), dtype="float16")
                pa = H.local_vector_array(shape=(2, 64), dtype="float16")
                pb = H.local_vector_array(shape=(2, 64), dtype="float16")
                H.tile_load(ya[0:2, :], scores[g * 64 + q * 4:g * 64 + q * 4 + 2, j * 64:j * 64 + 64])
                H.tile_load(yb[0:2, :], scores[g * 64 + q * 4 + 2:g * 64 + q * 4 + 4, j * 64:j * 64 + 64])
                H.store_vector(ya[0, :64], H.exp2(H.load_vector(ya[0, :64]) - top_a, numeric="hvx_f16_neg_fixed"))
                H.store_vector(ya[1, :64], H.exp2(H.load_vector(ya[1, :64]) - top_a, numeric="hvx_f16_neg_fixed"))
                H.store_vector(yb[0, :64], H.exp2(H.load_vector(yb[0, :64]) - top_b, numeric="hvx_f16_neg_fixed"))
                H.store_vector(yb[1, :64], H.exp2(H.load_vector(yb[1, :64]) - top_b, numeric="hvx_f16_neg_fixed"))
                H.unzip_rows(pa[0, :], pa[1, :], ya[0:2, :])
                H.unzip_rows(pb[0, :], pb[1, :], yb[0:2, :])
                e0 = H.load_vector(pa[0, :64])
                e1 = H.load_vector(pa[1, :64])
                e2 = H.load_vector(pb[0, :64])
                e3 = H.load_vector(pb[1, :64])
                if kv_rows - j * 64 < 64:
                    # 尾部的列概率为 0，也不计入行和。
                    e0 = H.keep(e0, kv_rows - j * 64, fill=0)
                    e1 = H.keep(e1, kv_rows - j * 64, fill=0)
                    e2 = H.keep(e2, kv_rows - j * 64, fill=0)
                    e3 = H.keep(e3, kv_rows - j * 64, fill=0)
                    H.store_vector(pa[0, :64], e0)
                    H.store_vector(pa[1, :64], e1)
                    H.store_vector(pb[0, :64], e2)
                    H.store_vector(pb[1, :64], e3)
                    H.zip_rows(ya[0:2, :], pa[0, :], pa[1, :])
                    H.zip_rows(yb[0:2, :], pb[0, :], pb[1, :])
                s0 = H.lane_sum_add(s0, e0, accumulate_dtype="float32")
                s1 = H.lane_sum_add(s1, e1, accumulate_dtype="float32")
                s2 = H.lane_sum_add(s2, e2, accumulate_dtype="float32")
                s3 = H.lane_sum_add(s3, e3, accumulate_dtype="float32")
                H.tile_store(probs[g * 64 + q * 4:g * 64 + q * 4 + 2, j * 64:j * 64 + 64], ya[0:2, :])
                H.tile_store(probs[g * 64 + q * 4 + 2:g * 64 + q * 4 + 4, j * 64:j * 64 + 64], yb[0:2, :])
            part_sum = H.insert_lanes(part_sum, H.lane_sum_x4(s0, s1, s2, s3), q * 4, 4)

            # 短块：有效列所在的 64 列之后，整列写 0。
            for j in H.serial(cols, BC // 64):
                zero = H.local_vector_array(shape=(2, 64), dtype="float16")
                H.store_vector(zero[0, :64], H.vector(shape=(64,), dtype="float16", init=0))
                H.store_vector(zero[1, :64], H.vector(shape=(64,), dtype="float16", init=0))
                H.tile_store(probs[g * 64 + q * 4:g * 64 + q * 4 + 2, j * 64:j * 64 + 64], zero[0:2, :])
                H.tile_store(probs[g * 64 + q * 4 + 2:g * 64 + q * 4 + 4, j * 64:j * 64 + 64], zero[0:2, :])

        # 一组 64 行一起更新；填充行的最大值和系数置 0，保持有限。
        factor = H.exp2(old_max - new_max, numeric="hvx_f16_neg_fixed")
        if rows - g * 64 < 64:
            new_max = H.keep(new_max, rows - g * 64, fill=0)
            factor = H.keep(factor, rows - g * 64, fill=0)
        H.store_vector(maxima[g * 64:g * 64 + 64], H.cast(new_max, "float32"))
        old_sum = H.load_vector(sums[g * 64:g * 64 + 64])
        H.store_vector(sums[g * 64:g * 64 + 64], old_sum * H.cast(factor, "float32") + part_sum)
        H.scatter_diagonal(rescale, first_row=g * 64, values=factor, valid_rows=rows - g * 64)


@H.worker
def softmax_nomask(tid, nworkers, scores, probs, maxima, sums, rescale, scratch, rows, kv_rows, BC):
    H.stack_budget(16384)
    rows = H.scalar_cast(rows, "int32")
    kv_rows = H.scalar_cast(kv_rows, "int32")
    if kv_rows == BC:
        softmax_nomask_body(tid, nworkers, scores, probs, maxima, sums, rescale, rows, BC, BC)
    else:
        softmax_nomask_body(tid, nworkers, scores, probs, maxima, sums, rescale, rows, kv_rows, BC)
