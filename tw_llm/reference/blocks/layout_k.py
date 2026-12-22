@H.worker
def prepare_k(tid, nworkers, k_raw, k_tiles, kv_rows, layout):
    total = H.ceildiv(kv_rows, 32) * 4
    chunk = H.ceildiv(total, nworkers)
    first = H.min(tid * chunk, total)
    last = H.min((tid + 1) * chunk, total)
    if first < last:
        H.convert_layout(k_raw, k_tiles, layout=layout, tiles=H.region(first, last - first), valid_rows=kv_rows, fill=0, packing="scatter_f16_tiles")


@H.worker
def prepare_kn(tid, nworkers, k_raw, k_t, BC):
    # kn=1: K rows [KV row, dim] -> K^T tiles [dim, KV row] by the word shuffle network (rule tile_word_transpose),
    # one 32-row KV tile column (4 dim tiles) per step
    for t in H.serial(tid, BC // 32, nworkers):
        H.convert_layout(k_raw[t * 32:t * 32 + 32, :].transpose(1, 0), k_t[:, t * 32:t * 32 + 32], network="word_shuffle")
