scratch = H.record(
    state=H.alloc_ddr((workers, 128, 128), "float32"),
    q=H.alloc_ddr((workers, 32, 128), "float32"), k=H.alloc_ddr((workers, 32, 128), "float32"),
    v=H.alloc_ddr((workers, 32, 128), "float32"), w=H.alloc_ddr((workers, 32, 128), "float32"),
    o=H.alloc_ddr((workers, 32, 128), "float32"), a=H.alloc_ddr((workers, 32, 32), "float32"),
    p=H.alloc_ddr((workers, 32, 32), "float32"),
)
H.annotate_layout(scratch, ROW)
