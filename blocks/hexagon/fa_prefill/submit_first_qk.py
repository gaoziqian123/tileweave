qk_tickets[0] = H.hmx_submit(dst=b.scores[0], lhs=b.q, rhs=b.k[0], transpose_rhs=True,
                           valid_m=rows, valid_n=H.min(BC, seq), valid_k=128, scale=qk_scale,
                           slot=0, m_tiles=rows // 32, n_tiles=H.ceildiv(H.min(BC, seq), 32),
                           k_tiles=4, lhs_row_stride=8192, rhs_col_stride=8192,
                           dst_row_stride=BC * 64, dst_col_stride=2048, completion="wait_hmx")
