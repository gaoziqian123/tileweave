@H.worker
def prepare_v(tid, nworkers, v_raw, v_tiles, kv_rows, layout):
    kv_rows = H.scalar_cast(kv_rows, "int32")
    # 行对一直处理到最后一个 32 行组的末尾，有效行之后写 0。
    for p in H.serial(tid, H.ceildiv(kv_rows, 32) * 16, nworkers):
        if p * 2 + 2 <= kv_rows:
            H.convert_layout(
                v_raw[p * 2:p * 2 + 2, 0:128],
                v_tiles[p * 2:p * 2 + 2, 0:128],
                layout=layout,
            )
        else:
            H.convert_layout(
                v_raw[p * 2:p * 2 + 2, 0:128],
                v_tiles[p * 2:p * 2 + 2, 0:128],
                layout=layout,
                valid_rows=kv_rows - p * 2,
                fill=0,
            )
