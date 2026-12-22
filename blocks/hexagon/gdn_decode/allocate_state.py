# 保留原decode VTCM保留前缀；不是buffer的layout元数据。
H.reserve_vtcm(2 * 1024 * 1024)
state = H.alloc_vtcm((H.min(workers, v_heads), 128, 128), "float32")
H.annotate_layout(state, ROW)
