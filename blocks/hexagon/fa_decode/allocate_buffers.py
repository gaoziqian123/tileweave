cache = H.record(
    q=H.alloc_vtcm((workers, 8, 128), "float16"),
    k=H.alloc_vtcm((workers, 2, 64, 128), "float16"),
    v=H.alloc_vtcm((workers, 2, 64, 128), "float16"),
    mask=H.alloc_vtcm((workers, H.align_up(KV, 64)), "float16"),
    accumulator=H.alloc_vtcm((workers, 8, 128), "float32"),
)
H.annotate_layout(cache, ROW)
H.fill(cache.mask, 0)
