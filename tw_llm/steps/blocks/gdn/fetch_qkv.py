@H.inline
def fetch_qkv(tid, b, Q, K, V, g, bf, hb, start):
    H.dma_submit(dst=b.qr[g, bf, tid], src=Q[start:start + 64, (hb + tid) % 16, :])
    H.dma_submit(dst=b.kr[g, bf, tid], src=K[start:start + 64, (hb + tid) % 16, :])
    sv = H.dma_submit(dst=b.vr[g, bf, tid], src=V[start:start + 64, hb + tid, :])
    return sv
