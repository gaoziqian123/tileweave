@H.worker
def layout_x(tid, nworkers, X, pair_buf, x_tiles, first_row, rows, K, layout):
    tickets = H.alloc_ticket_array(2, engine="dma")
    pairs = H.ceildiv(rows, 2)
    share = H.ceildiv(pairs, nworkers)
    lo = H.min(tid * share, pairs)
    hi = H.min(lo + share, pairs)
    # 先把前两组送进两份临时缓冲；最后一组可能只有 1 行
    for p in H.serial(lo, H.min(lo + 2, hi)):
        n = H.min(2, rows - p * 2)
        tickets[p - lo] = H.dma_submit(
            dst=pair_buf[tid, p - lo, 0:n, 0:K],
            src=X[first_row + p * 2:first_row + p * 2 + n, 0:K],
        )
    for p in H.serial(lo, hi):
        b = (p - lo) % 2
        H.wait_dma(tickets[b])
        if p * 2 + 1 < rows:
            H.convert_layout(pair_buf[tid, b, 0:2, 0:K], x_tiles[p * 2:p * 2 + 2, 0:K], layout=layout)
        else:
            H.convert_layout(pair_buf[tid, b, 0:2, 0:K], x_tiles[p * 2:p * 2 + 2, 0:K], layout=layout, valid_rows=1, fill=0)
        # 这份缓冲已用完，接着搬第 p + 2 组
        if p + 2 < hi:
            m = H.min(2, rows - (p + 2) * 2)
            tickets[b] = H.dma_submit(
                dst=pair_buf[tid, b, 0:m, 0:K],
                src=X[first_row + (p + 2) * 2:first_row + (p + 2) * 2 + m, 0:K],
            )
    # 最后一个 tile 行里剩下的行对写 0（valid_rows=0：源内容全部视为 0）
    for p in H.serial(pairs + tid, H.ceildiv(rows, 32) * 16, nworkers):
        H.convert_layout(pair_buf[tid, 0, 0:2, 0:K], x_tiles[p * 2:p * 2 + 2, 0:K], layout=layout, valid_rows=0, fill=0)
