@H.inline
def prefetch_kv(K, V, mask, b, head, q_start, seq, BR, BC, mask_cache):
    transfers = H.record(k=H.alloc_ticket_array(2, engine="dma"),
                         v=H.alloc_ticket_array(2, engine="dma"),
                         mask=H.alloc_ticket_array(2, engine="dma"),
                         mask_slot=H.alloc_scalar_array(2, "int32"),
                         K=K, V=V, source_mask=mask, buffers=b, head=head,
                         q_start=q_start, seq=seq, BR=BR, BC=BC, cache=mask_cache)
    H.fill(transfers.mask_slot, 0)
    prefetch_next(transfers, block=0, limit=H.ceildiv(seq, BC))
    prefetch_next(transfers, block=1, limit=H.ceildiv(seq, BC))
    return transfers
