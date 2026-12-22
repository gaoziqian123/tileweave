@H.worker
def prepare_k(tid, nworkers, k_raw, k_tiles, kv_rows, layout):
    kv_rows = H.scalar_cast(kv_rows, "int32")
    # 每个 tile 行有 128 // 32 = 4 个 tile，每个线程处理连续的一段 tile。
    total = H.ceildiv(kv_rows, 32) * 4
    share = H.ceildiv(total, nworkers)
    first = H.min(tid * share, total)
    last = H.min(first + share, total)
    if last > first:
        H.convert_layout(
            k_raw,
            k_tiles,
            layout=layout,
            valid_rows=kv_rows,
            fill=0,
            packing="scatter_f16_tiles",
            tiles=H.region(first, last - first),
        )


@H.worker
def prepare_kn(tid, nworkers, k_raw, k_t, BC):
    # 一份工作是 32 个 token，对应目标里一列（4 个）连续的 tile。
    for j in H.serial(tid, BC // 32, nworkers):
        H.convert_layout(
            k_raw[j * 32:j * 32 + 32, 0:128].transpose(1, 0),
            k_t[0:128, j * 32:j * 32 + 32],
            network="word_shuffle",
        )
