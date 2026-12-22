@H.worker
def prepare_weight(tid, nworkers, raw, packed, raw_slot, slot, cols, K):
    # raw and packed are deliberately separate storage objects.  The DMA
    # path only moves row-major FP16; this worker performs the required
    # row-major -> B32 conversion after DMA completion.
    count = H.ceildiv((cols // 32) * (K // 32), nworkers)
    first = H.min(tid * count, (cols // 32) * (K // 32))
    last = H.min((tid + 1) * count, (cols // 32) * (K // 32))
    H.convert_layout(src=raw[raw_slot, :, :], dst=packed[slot, :, :], layout=B32,
                     tiles=H.region(first, last - first), packing="scatter_f16_tiles")
