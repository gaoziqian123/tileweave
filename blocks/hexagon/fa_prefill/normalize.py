build_inverse_diagonal(b.sums, b.inverse, rows=rows)
done = H.hmx_submit(dst=b.output_row, prefix=(b.inverse, b.output[previous]), layout=O_ROW32,
                    valid_m=rows, valid_n=128, valid_k=0, slot=previous,
                    m_tiles=rows // 32, n_tiles=4, k_tiles=0,
                    lhs_row_stride=0, rhs_col_stride=0,
                    dst_row_stride=8192, dst_col_stride=2048,
                    prefix_lhs_row_stride=2048, prefix_rhs_row_stride=2048,
                     prefix_rhs_col_stride=PADDED_ROWS * 64, completion="wait_hmx")
