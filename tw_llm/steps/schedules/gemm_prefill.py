"""Structure notes of examples/gemm_prefill.py for the analysis and the solver (tw_llm/common.py parse reads them as the notes of the skeleton).
Literals only, read with ast, not run."""
STREAM = True
FIXED_SLOTS = {"x_tiles": 1}
MAX_SLOTS = 3
AHEAD = []
STEPS = [["fetch_w"], ["layout_w"], ["layout_x"], ["multiply"], ["store_y"]]
CLEAR_ON_SHORT = []
COEFFICIENTS = "gemm"
SHAPES = [[512, 2048, 2048], [960, 2048, 2048], [256, 4096, 4096], [960, 4096, 4096], [2048, 4096, 4096]]
