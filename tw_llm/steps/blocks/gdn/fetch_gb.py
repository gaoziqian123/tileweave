@H.inline
def fetch_gb(b, gates, betas, g, bf, hb, n, start):
    H.dma_submit(dst=b.graw[g, bf], src=gates[start:start + 64, hb:hb + n], src_offset=(start * 32 + hb) * 4,
                 dst_offset=(g * 2 + bf) * 64 * GROUP * 4, rows=64, row_elements=n, src_stride=128, dst_stride=GROUP * 4)
    sb = H.dma_submit(dst=b.braw[g, bf], src=betas[start:start + 64, hb:hb + n], src_offset=(start * 32 + hb) * 4,
                      dst_offset=(g * 2 + bf) * 64 * GROUP * 4, rows=64, row_elements=n, src_stride=128, dst_stride=GROUP * 4)
    return sb
