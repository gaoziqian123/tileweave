"""Structure notes of examples/fa_prefill_range.py for the analysis and the solver (tw_kernel/common.py parse reads them as the notes of the skeleton).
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
# The kernel functions of the @block equations: names, order, scratch, padding, grain of the axes (tw_front/lang.py).
BLOCK_ABI = {
    "kv_used":     {"names": {"m": "mask_rows", "u": "used"}},
    "layout_q":    {"name": "prepare_q", "names": {"x": "raw", "y": "packed"}, "layout": {"y": "layout"}, "i": {"multiple": 2}, "sizes": {"G": ("gqa", 2)}},
    "tr_kn":       {"names": {"x": "k_raw", "y": "k_t"}, "pad": {"y": {"rows": None}}, "i": {"multiple": 32}, "j": {"multiple": 32}},
    # the rows behind the last token are read by the product with probs: 0
    "layout_v":    {"name": "prepare_v", "names": {"x": "v_raw", "y": "v_tiles"}, "layout": {"y": "layout"}, "pad": {"y": {"rows": 0}}},
    # probs is multiplied with v_tiles over the full block width BC: columns behind the last token are 0; the kernel may pass no mask
    "softmax":     {"name": "softmax_worker", "names": {"p": "probabilities", "r": "diagonal", "m": "maxima", "S": "sums"}, "order": "scores p m S r", "temp": ("scratch", 4),
                    "j": {"pad_to": "BC", "multiple": 64}, "pad": {"p": {"cols": 0}}, "absent": {"mask": 0}, "sizes": {"G": ("gqa", 2)}},
    "invert_sums": {"names": {"s": "sums", "y": "inverse"}},
    "convert_out": {"name": "store_output", "names": {"x": "src", "y": "dst"}, "i": {"multiple": 2}, "sizes": {"q_rows": "tokens", "G": ("gqa", 2)}},
}
# The cost model of the blocks: the turns that the workers share and the work of one turn, operations of calib/blocks.json (calling thread: the work only).
WORK = {
    "find_range":  {"scan_64": "q_rows * ceildiv(S, 64)"},
    "layout_q":    ("ceildiv(q_rows * G, 2)", {"pack_pair_rowmajor": "1"}),
    "layout_k":    ("ceildiv(kv_rows, 32)", {"pack_strip_transposed": "1"}),
    "layout_v":    ("ceildiv(kv_rows, 2)", {"pack_pair_colmajor": "1"}),
    "softmax":     ("ceildiv(q_rows * G, 64)", {"softmax_group": "1", "softmax_cell": "ceildiv(kv_rows, 64)"}),
    "invert_sums": {"invert_row": "align_up(q_rows * G, 32)"},
    "convert_out": ("q_rows", {"unpack_row": "G"}),
}
# hexagon-clang -mllvm options of the package
BUILD = {"v79": ("-disable-handle-qfp",), "v81": ("-disable-handle-qfp",)}
# the shapes for which the variants of the blocks are weighed against each other (tw_pick)
SWEEP = [(256, 32, 8), (512, 16, 8), (512, 32, 8), (960, 32, 8), (1024, 12, 2), (1024, 16, 8), (1024, 32, 8), (2048, 32, 8), (4096, 32, 8)]
