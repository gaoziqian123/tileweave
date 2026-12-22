@H.inline
def alloc_fa_buffers(BR, BC, dim, workers, seq):
    rows = H.align_up(BR * 4, 32)
    # Every reusable FA plane follows the two-slot block % 2 generation.
    slots = 2
    return H.record(
        q_raw=H.alloc_vtcm((4, BR, dim), "float16"),
        q=H.alloc_vtcm((rows, dim), "float16"),
        k_raw=H.alloc_vtcm((2, BC, dim), "float16"),
        v_raw=H.alloc_vtcm((2, BC, dim), "float16"),
        k=H.alloc_vtcm((2, BC, dim), "float16"),
        v=H.alloc_vtcm((2, BC, dim), "float16"),
        scores=H.alloc_vtcm((2, rows, BC), "float16"),
        probabilities=H.alloc_vtcm((2, rows, BC), "float16"),
        output=H.alloc_vtcm((2, rows, dim), "float16"),
        output_row=H.alloc_vtcm((rows, dim), "float16"),
        diagonal=H.alloc_vtcm((2, rows // 32, 32, 32), "float16"),
        inverse=H.alloc_vtcm((rows // 32, 32, 32), "float16"),
        maxima=H.alloc_vtcm((H.align_up(rows, 64),), "float32"),
        sums=H.alloc_vtcm((H.align_up(rows, 64),), "float32"),
        scratch=H.alloc_vtcm((workers, 2, H.align_up(BC, 128)), "float16"),
        mask=H.alloc_vtcm((4, BR, BC), "float16"),
    )
