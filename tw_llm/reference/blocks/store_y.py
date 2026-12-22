@H.worker
def store_y(tid, nworkers, acc, Y, slot, first_row, first_col, rows, cols):
    # hand-written: store_output of gemm_prefill_packed_v2
    for pair in H.serial(tid, rows // 2, nworkers):
        row = pair * 2
        for col in H.serial(0, cols, 32):
            H.copy(dst=Y[first_row + row:first_row + row + 2, first_col + col:first_col + col + 32], src=acc[slot, row:row + 2, col:col + 32], cast="float32", numeric="unpack_pair_f16_f32")
    if tid == 0 and rows % 2 != 0:
        for col in H.serial(0, cols, 32):
            H.copy(dst=Y[first_row + rows - 1:first_row + rows, first_col + col:first_col + col + 32], src=acc[slot, rows - 1:rows, col:col + 32], cast="float32", numeric="unpack_pair_f16_f32")
