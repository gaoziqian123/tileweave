@H.worker
def prepare_v(tid, nworkers, v_raw, v_tiles, kv_rows):
    for pair in H.serial(tid, H.ceildiv(kv_rows, 2), nworkers):
        H.convert_layout(v_raw[2 * pair:2 * pair + 2, :], v_tiles[2 * pair:2 * pair + 2, :], layout=V32,
                         valid_rows=kv_rows - 2 * pair, fill=0)
