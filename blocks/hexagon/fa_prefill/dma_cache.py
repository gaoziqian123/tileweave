@H.inline
def dma_cache(slots):
    cache = H.record(source=H.alloc_scalar_array(slots, "int32"),
                     ready=H.alloc_ticket_array(slots, engine="dma"),
                     next=H.scalar("int32", 0))
    H.fill(cache.source, -1)
    return cache
