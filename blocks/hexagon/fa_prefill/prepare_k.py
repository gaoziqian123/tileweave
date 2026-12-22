@H.worker
def prepare_k(tid, nworkers, k_raw, k_tiles, kv_rows):
    for tile in H.serial(tid, H.ceildiv(kv_rows, 32) * 4, nworkers):
        H.convert_layout(k_raw, k_tiles, layout=K32, tiles=H.region(tile, 1), valid_rows=kv_rows, fill=0)
