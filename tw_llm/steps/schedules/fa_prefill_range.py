"""Structure notes of examples/fa_prefill_range.py for the analysis and the solver (tw_llm/common.py parse reads them as the notes of the skeleton).
Literals only, read with ast, not run."""
# The two inner loops (heads and K/V blocks) form one pipeline that does not stop between heads; it drains at the end of every query block.
STREAM = True
# The blocks outside the head loop (fetch the mask, find the range) run in turn at the start of every query block; all heads share their
# results; they are not part of the pipeline and not in STEPS.
# Buffers with a fixed number of slots; the solver chooses the others.
FIXED_SLOTS = {"q_raw": 1, "q_tiles": 2, "maxima": 1, "sums": 1, "acc": 2, "inverse": 1, "out_tiles": 1, "out_stage": 2}
# Blocks that run one head ahead: once the Q layout of this head has read q_raw, the Q of the next head is fetched.
AHEAD = ["fetch_q"]
# Blocks in one row start right after each other with the same delay; the order of the rows is chosen by the solver.  The first row starts first.
STEPS = [["fetch_k", "fetch_v"], ["layout_q", "fetch_q", "layout_k"], ["multiply_qk"], ["layout_v"], ["softmax"],
         ["multiply_pv", "invert_sums", "normalize"], ["convert_out", "write_out"]]
# Buffers to clear before a short last query block.
CLEAR_ON_SHORT = ["probs", "q_tiles"]
# Loads for the solver: the range [start, end) of every query block; they change the choice of the schedule only, not the result.
# q_rows_start is the first index of the block.
LOADS = {"dense": ["0", "S"], "causal": ["0", "q_rows_start + q_rows"]}
