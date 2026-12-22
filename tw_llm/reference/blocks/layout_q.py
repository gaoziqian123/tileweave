@H.worker
def prepare_q(tid, nworkers, raw, packed, q_rows, layout, gqa):
    # v4 (A3 writing): iterate over row pairs p; pair p = packed rows 2p, 2p+1 = heads h, h+1 of token t with
    # 2p = t * gqa + h (gqa even).  Spelling the row as p * 2 lets the compiler prove the even row start, which
    # selects the two-row 128-byte load + zip path of convert_layout instead of the guarded copy fallback.
    for p in H.serial(tid, q_rows * gqa // 2, nworkers):
        H.convert_layout(raw[(p * 2) % gqa:(p * 2) % gqa + 2, (p * 2) // gqa, :], packed[p * 2:p * 2 + 2, :], layout=layout)
