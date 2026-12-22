pending_pv = H.hmx_submit(dst=b.output[1 - previous], lhs=b.probabilities[1 - slot], rhs=b.v[1 - slot],
                         prefix=(b.diagonal[1 - slot], b.output[previous]), layout=O32,
                         valid_m=rows, valid_n=128, valid_k=BC, slot=1 - slot,
                         m_tiles=rows // 32, n_tiles=4, k_tiles=BC // 32,
                         lhs_row_stride=BC * 64, rhs_col_stride=BC * 64,
                         dst_row_stride=2048, dst_col_stride=PADDED_ROWS * 64,
                         prefix_lhs_row_stride=2048, prefix_rhs_row_stride=2048,
                         prefix_rhs_col_stride=PADDED_ROWS * 64, completion="wait_hmx")
