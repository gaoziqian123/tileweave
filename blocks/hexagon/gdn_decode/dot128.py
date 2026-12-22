@H.inline
def dot128(a, b):
    acc = H.load_vector(a[:32]) * H.load_vector(b[:32])
    for d in H.unroll(32, 128, 32):
        acc = H.add(acc, H.load_vector(a[d:d + 32]) * H.load_vector(b[d:d + 32]), numeric="fp32_mul_then_add")
    return H.extract(H.reduce_sum(acc, axis=0, order="descending_tree", keepdims=True), 0)
