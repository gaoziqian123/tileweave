@H.inline
def dot_pair(a, b, c, d):
    ab = H.load_vector(a[:32]) * H.load_vector(b[:32])
    cd = H.load_vector(c[:32]) * H.load_vector(d[:32])
    for j in H.unroll(32, 128, 32):
        ab = ab + H.load_vector(a[j:j + 32]) * H.load_vector(b[j:j + 32])
        cd = cd + H.load_vector(c[j:j + 32]) * H.load_vector(d[j:j + 32])
    return (H.extract(H.reduce_sum(ab, axis=0, order="descending_tree", keepdims=True), 0),
            H.extract(H.reduce_sum(cd, axis=0, order="descending_tree", keepdims=True), 0))
