@H.inline
def find_range_hit(mask_rows, j, rows, S):
    # is any row of the j-th group of 64 columns not minus infinity; the same comparison as the softmax
    cutoff = H.broadcast_bits(0xCC00, "float16", shape=(64,))
    one = H.broadcast_bits(0x3C00, "float16", shape=(64,))
    hit = H.vector(shape=(64,), dtype="float16", init=0)
    for t in H.serial(rows):
        hit = H.select(H.load_vector(mask_rows[t, j * 64:j * 64 + 64]) > cutoff, one, hit)
    if S - j * 64 < 64:
        hit = H.keep(hit, S - j * 64, fill=0)
    # convert to float32 before taking the value out: a float16 scalar comparison calls a library function, slow
    return H.extract(H.cast(H.reduce_max(hit, axis=0, keepdims=True), "float32"), 0)


@H.inline
def find_range(mask_rows, kv_range, rows, S):
    first = H.scalar("int32", 0)
    last = H.scalar("int32", H.ceildiv(S, 64))
    found = H.scalar("int32", 0)
    # find the last useful group of columns from the right, then the first from the left; stop as soon as the two meet
    while last > 0 and found == 0:
        if find_range_hit(mask_rows, last - 1, rows, S) > 0.0:
            found = 1
        else:
            last = last - 1
    found = 0
    while first < last and found == 0:
        if find_range_hit(mask_rows, first, rows, S) > 0.0:
            found = 1
        else:
            first = first + 1
    kv_range[0] = first * 64
    kv_range[1] = H.min(last * 64, S)
