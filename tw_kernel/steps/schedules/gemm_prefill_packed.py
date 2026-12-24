"""Structure notes of examples/gemm_prefill_packed.py for the analysis and the solver (tw_kernel/common.py parse reads them as the notes of the skeleton).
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
# Two pairs of blocks run as one (tw_kernel/common.py fuse): the threads fetch the rows they are about to pack, and write the results straight to Y.
FUSE = {"layout_x": ["fetch_x", "layout_x"], "store_y": ["layout_y", "store_y"]}
# Names of the parameters of the generated functions (tw_front/lang.py with_abi).
BLOCK_ABI = {
    "layout_x": dict(names=dict(x="src", y="dst"), j=dict(multiple=64), pad=dict(y=dict(rows=None))),
    "layout_y": dict(names=dict(x="src", y="dst"), j=dict(multiple=32)),
}
STREAM_DEPTH = {"layout_x": 2}               # groups of rows on the way per thread
# The cost model of the blocks: the turns that the workers share and the work of one turn (operations: calib/blocks.json).
WORK = {
    "layout_x": ("ceildiv(rows, 2)", {"fetch_pack_kib": "2 * K * 2 / 1024"}),
    "store_y":  ("ceildiv(rows, 2)", {"unpack_row_ddr": "2 if cols == 128 else 0", "unpack_kib_ddr": "0 if cols == 128 else 2 * max(cols * 4, 512) / 1024"}),
}
# the shapes for which the variants of the blocks are weighed against each other (tw_pick)
SWEEP = [(128, 2048, 2048), (512, 2048, 2048), (960, 2048, 2048), (2048, 2048, 2048), (128, 4096, 4096), (256, 4096, 4096), (512, 4096, 4096), (960, 4096, 4096), (2048, 4096, 4096),
         (128, 9728, 2560), (512, 9728, 2560), (960, 9728, 2560)]
