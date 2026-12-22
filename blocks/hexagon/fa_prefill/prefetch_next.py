@H.inline
def prefetch_next(transfers, block, limit):
    if block < limit:
        slot = block % 2
        start = block * transfers.BC
        count = H.min(transfers.BC, transfers.seq - start)
        b = transfers.buffers
        transfers.k[slot] = H.dma_submit(dst=b.k_raw[slot, :count, :],
                                       src=transfers.K[transfers.head, start:start + count, :],
                                       slot=slot, rows=count, row_elements=128,
                                       src_offset=(transfers.head * transfers.seq + start) * 256,
                                        dst_offset=slot * transfers.BC * 256, src_stride=256, dst_stride=256,
                                       completion="wait_dma")
        transfers.v[slot] = H.dma_submit(dst=b.v_raw[slot, :count, :],
                                       src=transfers.V[transfers.head, start:start + count, :],
                                       slot=slot, rows=count, row_elements=128,
                                       src_offset=(transfers.head * transfers.seq + start) * 256,
                                        dst_offset=slot * transfers.BC * 256, src_stride=256, dst_stride=256,
                                       completion="wait_dma")
        if H.present(transfers.source_mask):
            cache = transfers.cache
            found = H.scalar("int32", -1)
            for i in H.serial(4):
                if cache.source[i] == start:
                    found = i
            if found < 0:
                found = cache.next % 4
                cache.next += 1
                q_rows = H.min(transfers.BR, transfers.seq - transfers.q_start)
                cache.ready[found] = H.dma_submit(
                    dst=b.mask[found, :q_rows, :count],
                    src=transfers.source_mask[transfers.q_start:transfers.q_start + q_rows, start:start + count],
                    slot=found, rows=q_rows, row_elements=count,
                    src_offset=(transfers.q_start * transfers.seq + start) * 2,
                    dst_offset=found * BR * BC * 2, src_stride=transfers.seq * 2,
                    dst_stride=BC * 2, completion="wait_dma")
                cache.source[found] = start
            transfers.mask[slot] = cache.ready[found]
            transfers.mask_slot[slot] = found
