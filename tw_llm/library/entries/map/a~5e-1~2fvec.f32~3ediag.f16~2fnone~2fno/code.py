@H.inline
def build_inverse_diagonal(sums, inverse, rows):
    for g in H.serial(H.ceildiv(rows, 64)):
        total = H.load_vector(sums[g * 64:g * 64 + 64])
        inv = H.cast(H.inverse(total, numeric="hvx_f32"), "float16", numeric="qf32_convert")
        # 剩余行数不超过 32 时只写一个 tile，不会越界。
        H.scatter_diagonal(inverse, first_row=g * 64, values=inv, valid_rows=rows - g * 64)
