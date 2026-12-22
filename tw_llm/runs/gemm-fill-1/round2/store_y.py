@H.inline
def store_y_last_row(acc, Y, slot, first_row, first_col, half, tiles):
    # 只写第 half * 2 行：两行一起转到局部数组，只把第 0 行写到 Y
    for j in H.serial(tiles):
        f = H.local_vector_array(shape=(2, 32), dtype="float32")
        H.copy(
            dst=f[0:2, 0:32],
            src=acc[slot, half * 2:half * 2 + 2, j * 32:j * 32 + 32],
            cast="float32",
            numeric="unpack_pair_f16_f32",
        )
        H.store_vector(
            Y[first_row + half * 2, first_col + j * 32:first_col + j * 32 + 32],
            H.load_vector(f[0, 0:32]),
        )


@H.worker
def store_y(tid, nworkers, acc, Y, slot, first_row, first_col, rows, cols):
    pairs = H.ceildiv(rows, 2)
    share = H.ceildiv(pairs, nworkers)
    lo = H.min(tid * share, pairs)
    hi = H.min(lo + share, pairs)
    if cols == 128:
        for p in H.serial(lo, H.min(hi, rows // 2)):
            H.copy(
                dst=Y[first_row + p * 2:first_row + p * 2 + 2, first_col:first_col + 128],
                src=acc[slot, p * 2:p * 2 + 2, 0:128],
                cast="float32",
                numeric="unpack_pair_f16_f32",
            )
    else:
        # 宽度是运行时的值时，逐个 tile 处理，让每条 copy 的宽度是常量 32
        for p in H.serial(lo, H.min(hi, rows // 2)):
            for j in H.serial(cols // 32):
                H.copy(
                    dst=Y[first_row + p * 2:first_row + p * 2 + 2, first_col + j * 32:first_col + j * 32 + 32],
                    src=acc[slot, p * 2:p * 2 + 2, j * 32:j * 32 + 32],
                    cast="float32",
                    numeric="unpack_pair_f16_f32",
                )
    # rows 是奇数时，分到最后一对的线程单独写最后一行
    if rows % 2 > 0:
        if lo < hi:
            if hi == pairs:
                store_y_last_row(acc, Y, slot, first_row, first_col, rows // 2, cols // 32)
