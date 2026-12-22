@H.worker
def store_output(tid, nworkers, packed, output, slot, first_row, first_col, rows, cols, BC):
    # 正式实现需保留原版按行/按列两种分工策略。
    for pair in H.serial(tid, rows // 2, nworkers):
        row = pair * 2
        for col in H.serial(0, cols, 32):
            H.copy(
                dst=output[first_row + row:first_row + row + 2, first_col + col:first_col + col + 32],
                src=packed[slot, row:row + 2, col:col + 32], cast="float32",
                numeric="unpack_pair_f16_f32",
            )
