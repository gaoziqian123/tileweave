@H.inline
def norm_out_rows(acc, sums, output, p, out_row, cols, two):
    # two 是常量：1 表示两行都写，0 表示只写第一行（第二行的值可能无效，算了也不写出）
    inv0 = H.inverse(H.broadcast(sums[p * 2], "float32", shape=(64,)), numeric="hvx_f32")
    inv1 = H.inverse(H.broadcast(sums[p * 2 + 1], "float32", shape=(64,)), numeric="hvx_f32")
    for j in H.serial(cols // 64):
        z = H.local_vector_array(shape=(2, 64), dtype="float16")
        a = H.local_vector_array(shape=(2, 64), dtype="float16")
        H.tile_load(z[0:2, :], acc[p * 2:p * 2 + 2, j * 64:j * 64 + 64])
        H.unzip_rows(a[0, :], a[1, :], z[0:2, :])
        v0 = H.cast(H.load_vector(a[0, :64]), "float32") * inv0
        H.store_vector(output[out_row, j * 64:j * 64 + 64], v0)
        if two == 1:
            v1 = H.cast(H.load_vector(a[1, :64]), "float32") * inv1
            H.store_vector(output[out_row + 1, j * 64:j * 64 + 64], v1)
    if cols % 64 != 0:
        if cols >= 64:
            # 尾部 32 列：重做最后 64 列，重叠部分写入相同的值，不越过 cols
            zt = H.local_vector_array(shape=(2, 64), dtype="float16")
            at = H.local_vector_array(shape=(2, 64), dtype="float16")
            H.tile_load(zt[0:2, :], acc[p * 2:p * 2 + 2, cols - 64:cols - 64 + 64])
            H.unzip_rows(at[0, :], at[1, :], zt[0:2, :])
            t0 = H.cast(H.load_vector(at[0, :64]), "float32") * inv0
            H.store_vector(output[out_row, cols - 64:cols - 64 + 64], t0)
            if two == 1:
                t1 = H.cast(H.load_vector(at[1, :64]), "float32") * inv1
                H.store_vector(output[out_row + 1, cols - 64:cols - 64 + 64], t1)
        else:
            # 问题：语言说明只写了 64 个元素的读写；cols 等于 32 时暂用 32 个 float32（一个寄存器）的读写
            w = H.local_vector_array(shape=(2, 32), dtype="float32")
            H.copy(dst=w[0:2, 0:32], src=acc[p * 2:p * 2 + 2, 0:32], cast="float32", numeric="unpack_pair_f16_f32")
            n0 = H.inverse(H.broadcast(sums[p * 2], "float32", shape=(32,)), numeric="hvx_f32")
            H.store_vector(output[out_row, 0:32], H.load_vector(w[0, 0:32]) * n0)
            if two == 1:
                n1 = H.inverse(H.broadcast(sums[p * 2 + 1], "float32", shape=(32,)), numeric="hvx_f32")
                H.store_vector(output[out_row + 1, 0:32], H.load_vector(w[1, 0:32]) * n1)


@H.worker
def norm_out(tid, nworkers, acc, sums, output, first_row, rows, cols):
    H.stack_budget(16384)
    n = H.scalar_cast(rows, "int32")
    base = H.scalar_cast(first_row, "int32")
    for p in H.serial(tid, H.ceildiv(n, 2), nworkers):
        if p * 2 + 1 < n:
            norm_out_rows(acc, sums, output, p, base + p * 2, cols, 1)
        else:
            norm_out_rows(acc, sums, output, p, base + p * 2, cols, 0)
