"""Structure notes of examples/fa_prefill.py for the analysis and the solver (tw_llm/common.py parse reads them as the notes of the skeleton).
Literals only, read with ast, not run."""
# The two inner loops (heads and K/V blocks) form one pipeline that does not stop between heads; it drains at the end of every query block.
STREAM = True
# Buffers with a fixed number of slots; the solver chooses the others.  mask_block does not depend on the head: fetched once per query block
# when the K/V blocks of one query block fit in its slots.
FIXED_SLOTS = {"q_raw": 1, "q_tiles": 2, "mask_block": 4, "maxima": 1, "sums": 1, "acc": 2, "inverse": 1, "out_tiles": 1, "out_stage": 2}
# Blocks that run one head ahead: once the Q layout of this head has read q_raw, the Q of the next head is fetched.
AHEAD = ["fetch_q"]
# Blocks in one row start right after each other with the same delay; the order of the rows is chosen by the solver.  The first row starts first.
STEPS = [["fetch_k", "fetch_v", "fetch_mask"], ["layout_q", "fetch_q", "layout_k"], ["multiply_qk"], ["layout_v"], ["softmax"],
         ["multiply_pv", "invert_sums", "normalize"], ["convert_out", "write_out"]]
# Buffers to clear before a short last query block.
CLEAR_ON_SHORT = ["probs", "q_tiles", "mask_block"]
