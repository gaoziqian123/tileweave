qk_tickets[next_slot] = H.hmx_submit(dst=b.scores[next_slot], lhs=b.q, rhs=b.k[next_slot], transpose_rhs=True,
                         valid_m=rows, valid_n=next_rows, valid_k=128, scale=qk_scale,
                         slot=next_slot, m_tiles=rows // 32, n_tiles=H.ceildiv(next_rows, 32),
                         k_tiles=4, lhs_row_stride=8192, rhs_col_stride=8192,
                         dst_row_stride=BC * 64, dst_col_stride=2048, completion="wait_hmx")
