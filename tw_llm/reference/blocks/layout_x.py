@H.worker
def layout_x(tid, nworkers, X, pair_buf, x_tiles, first_row, rows, K, layout):
    # hand-written: prepare_activation of gemm_prefill_packed_v2 with two buffers per thread
    ready = H.alloc_ticket_array(2, engine="dma")
    first_count = H.max(0, H.min(2, rows - tid * 2))
    if first_count < 2:
        H.fill(pair_buf[tid, 0, :, :], 0)
    if first_count > 0:
        ready[0] = H.dma_submit(dst=pair_buf[tid, 0, :first_count, :K], src=X[first_row + tid * 2:first_row + tid * 2 + first_count, 0:K])
    for task in H.serial(tid * 2, H.ceildiv(rows, 32) * 32, nworkers * 2):
        count = H.max(0, H.min(2, rows - task))
        s = ((task - tid * 2) // (nworkers * 2)) % 2
        if count > 0:
            H.wait_dma(ready[s])
        nxt = task + nworkers * 2
        if nxt < H.ceildiv(rows, 32) * 32:
            ncount = H.max(0, H.min(2, rows - nxt))
            if ncount < 2:
                H.fill(pair_buf[tid, 1 - s, :, :], 0)
            if ncount > 0:
                ready[1 - s] = H.dma_submit(dst=pair_buf[tid, 1 - s, :ncount, :K], src=X[first_row + nxt:first_row + nxt + ncount, 0:K])
        H.convert_layout(src=pair_buf[tid, s, :, :], dst=x_tiles[task:task + 2, :K], layout=layout, valid_rows=2, fill=0)
