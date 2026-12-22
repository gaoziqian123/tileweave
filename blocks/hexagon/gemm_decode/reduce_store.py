if row + 1 < last:
    sum0 = H.reduce_sum(acc0, axis=0, numeric="adjacent_qf32_descending", keepdims=True)
    sum1 = H.reduce_sum(acc1, axis=0, numeric="adjacent_qf32_descending", keepdims=True)
    Y[row] = H.extract(sum0, 0)
    Y[row + 1] = H.extract(sum1, 0)
else:
    tail_sum = H.reduce_sum(acc0, axis=0, numeric="adjacent_qf32_ascending", keepdims=True)
    Y[row] = H.extract(tail_sum, 0)
