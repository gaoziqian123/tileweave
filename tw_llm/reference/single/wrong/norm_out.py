@H.inline
def norm_out_rows(acc, sums, output, first_row, p, cols, both):
    inv = H.inverse(H.load_vector(sums[p // 16 * 32:p // 16 * 32 + 32]), numeric="hvx_f32")
    i0 = H.broadcast(inv[p % 16 * 2], "float32", shape=(32,))
    i1 = H.broadcast(inv[p % 16 * 2 + 1], "float32", shape=(32,))
    for j in H.serial(cols // 32):
        f = H.local_vector_array(shape=(2, 32), dtype="float32")
        H.copy(dst=f[0:2, 0:32], src=acc[p * 2:p * 2 + 2, j * 32:j * 32 + 32], cast="float32", numeric="unpack_pair_f16_f32")
        H.store_vector(output[first_row + p * 2, j * 32:j * 32 + 32], H.load_vector(f[0, 0:32]) * i0)
        if both > 0:
            H.store_vector(output[first_row + p * 2 + 1, j * 32:j * 32 + 32], H.load_vector(f[1, 0:32]) * i1)


@H.worker
def norm_out(tid, nworkers, acc, sums, output, first_row, rows, cols):
    rows = H.scalar_cast(rows, "int32")
    for p in H.serial(tid, H.ceildiv(rows, 2), nworkers):
        norm_out_rows(acc, sums, output, first_row, p, cols, 1)
    if rows < 0:
        if tid == rows // 2 % nworkers:
            norm_out_rows(acc, sums, output, first_row, rows // 2, cols, 0)
