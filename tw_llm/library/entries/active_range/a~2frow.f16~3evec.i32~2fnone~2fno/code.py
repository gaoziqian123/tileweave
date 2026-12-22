@H.inline
def find_range_group_used(mask_rows, g, rows, S):
    # 第 g 组（64 列）在前 rows 行里只要有一个元素 > -16，就返回 1.0，否则返回 0.0
    cutoff = H.broadcast_bits(0xCC00, "float16", shape=(64,))
    one = H.broadcast_bits(0x3C00, "float16", shape=(64,))
    zero = H.broadcast_bits(0x0000, "float16", shape=(64,))
    # 从 cutoff 开始逐列取大：某一列的结果 > cutoff，等价于这一列有元素 > cutoff
    acc = H.broadcast_bits(0xCC00, "float16", shape=(64,))
    for t in H.serial(rows):
        acc = H.max(acc, H.load_vector(mask_rows[t, g * 64:g * 64 + 64]))
    # 各列互不影响，S 之后的列（可能是 NaN）在归约之前统一去掉一次就够了
    if S % 64 != 0:
        if g == H.ceildiv(S, 64) - 1:
            acc = H.keep(acc, S - (H.ceildiv(S, 64) - 1) * 64, fill=cutoff)
    used = H.select(acc > cutoff, one, zero)
    top = H.cast(H.lane_max_x4(used, used, used, used), "float32")
    return H.extract(top, 0)


@H.inline
def find_range(mask_rows, kv_range, rows, S):
    # 先从左找第一个有用的组，再从右找最后一个；中间的组不用看
    first = H.scalar("int32", 0)
    last = H.scalar("int32", H.ceildiv(S, 64) - 1)
    found = H.scalar("int32", 0)
    while found == 0 and first <= last:
        if find_range_group_used(mask_rows, first, rows, S) > 0.5:
            found = 1
        else:
            first = first + 1
    if found == 0:
        kv_range[0] = H.scalar_cast(0, "int32")
        kv_range[1] = H.scalar_cast(0, "int32")
    else:
        # first 组已知有用，所以向左最多停在 first
        found = 0
        while found == 0 and last > first:
            if find_range_group_used(mask_rows, last, rows, S) > 0.5:
                found = 1
            else:
                last = last - 1
        kv_range[0] = H.scalar_cast(first * 64, "int32")
        kv_range[1] = H.scalar_cast(H.min(last * 64 + 64, S), "int32")
