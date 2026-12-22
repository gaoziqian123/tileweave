@H.inline
def find_range_hit(mask_rows, j, rows, S):
    # 第 j 组 64 列里，有没有哪一行不是负无穷；比较和 softmax 相同
    cutoff = H.broadcast_bits(0xCC00, "float16", shape=(64,))
    one = H.broadcast_bits(0x3C00, "float16", shape=(64,))
    hit = H.vector(shape=(64,), dtype="float16", init=0)
    for t in H.serial(rows):
        hit = H.select(H.load_vector(mask_rows[t, j * 64:j * 64 + 64]) > cutoff, one, hit)
    if S - j * 64 < 64:
        hit = H.keep(hit, S - j * 64, fill=0)
    # 先转成 float32 再取出来比较：float16 标量的比较要调用库函数，慢
    return H.extract(H.cast(H.reduce_max(hit, axis=0, keepdims=True), "float32"), 0)


@H.inline
def find_range(mask_rows, kv_range, rows, S):
    first = H.scalar("int32", 0)
    last = H.scalar("int32", H.ceildiv(S, 64))
    found = H.scalar("int32", 0)
    # 从右往左找最后一组有用的列，再从左往右找第一组；两头一旦碰到就停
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
