@H.inline
def fetch_state(tid, b, S0, g, head):
    # the 128 state rows are staged in the chunk-1 Q and K row buffers (free until the chunk-1 rows are fetched)
    H.dma_submit(dst=b.qr[g, 1, tid], src=S0[head, 0:64])
    ss = H.dma_submit(dst=b.kr[g, 1, tid], src=S0[head, 64:128])
    return ss
