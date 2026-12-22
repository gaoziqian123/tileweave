@H.inline
def build_inverse_diagonal(sums, inverse, rows):
    for first in H.serial(0, rows, 64):
        valid = H.min(64, rows - first)
        values = H.load_vector(sums[first:first + valid], shape=(64,), fill=0)
        reciprocal = H.broadcast(1.0, "float32", shape=(64,)) * H.inverse(values, numeric="hvx_f32")
        rounded = H.cast(reciprocal, "float16", numeric="qf32_convert")
        H.scatter_diagonal(inverse, first_row=first, values=rounded, valid_rows=valid)
