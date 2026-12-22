@H.inline
def p5(tid, b, g):
    """o = (o_inter + o_intra) / sqrt(128) into the float32 output stage: DERIVED gdn_o5 nRb4u1t (derive-allops3)"""
    gdn_o5_w1(0, 1, b.oi[g, tid], b.oa[g, tid], b.out[g, tid])
