done = H.hmx_submit(dst=b.output[1 - previous], lhs=b.probabilities[final_slot], rhs=b.v[final_slot],
                         prefix=(b.diagonal[final_slot], b.output[previous]), layout=O32,
                         valid_m=rows, valid_n=128, valid_k=final_rows, slot=final_slot,
                         m_tiles=rows // 32, n_tiles=4, k_tiles=H.ceildiv(final_rows, 32),
                         lhs_row_stride=BC * 64, rhs_col_stride=BC * 64,
                         dst_row_stride=2048, dst_col_stride=PADDED_ROWS * 64,
                        prefix_lhs_row_stride=2048, prefix_rhs_row_stride=2048,
                         prefix_rhs_col_stride=PADDED_ROWS * 64, completion="wait_hmx")
