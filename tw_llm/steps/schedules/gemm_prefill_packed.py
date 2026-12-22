"""Structure notes of examples/gemm_prefill_packed.py for the analysis and the solver (tw_llm/common.py parse reads them as the notes of the skeleton).
Literals only, read with ast, not run."""
# The inner loop is one pipeline; it drains at the end of every range of tokens.
STREAM = True
# Buffers with a fixed number of slots; the solver chooses the others, at most MAX_SLOTS.
FIXED_SLOTS = {"x_tiles": 1}
MAX_SLOTS = 3
AHEAD = []
# The order of the rows is chosen by the solver.  The first row starts first.
STEPS = [["fetch_w"], ["layout_x"], ["multiply"], ["store_y"]]
CLEAR_ON_SHORT = []
# The set of calibration coefficients to use; the shapes to solve for.
COEFFICIENTS = "gemm"
SHAPES = [[512, 2048, 2048], [960, 2048, 2048], [256, 4096, 4096], [960, 4096, 4096], [2048, 4096, 4096]]
