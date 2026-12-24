"""Tool-side data of tests/outer_programs/quadratic.py, as tw_kernel/steps/schedules/fa_prefill_range.py."""
STREAM = True
FIXED_SLOTS = {"x_raw": 1, "x_tiles": 1, "top": 1, "acc": 1, "y_rows": 2}
MAX_SLOTS = 3
AHEAD = []
STEPS = [["fetch_w", "fetch_v"], ["fetch_x", "layout_x", "layout_w"], ["multiply_xw"], ["layout_v"], ["weigh"], ["gather"], ["to_rows", "store"]]
CLEAR_ON_SHORT = ["p", "x_tiles"]
BLOCK_ABI = {
    "layout_x": dict(i=dict(multiple=2)),
    "layout_w": dict(pad=dict(y=dict(rows=None)), i=dict(multiple=32), j=dict(multiple=32)),
    "layout_v": dict(pad=dict(y=dict(rows=0))),
    "weigh":    dict(temp=("scratch", 4), j=dict(pad_to="BC", multiple=64), pad=dict(p=dict(cols=0))),
    "to_rows":  dict(i=dict(multiple=2)),
}
# prices of operations with about the same work; only the order of the plans depends on them
WORK = {
    "layout_x": ("ceildiv(at, 2)", {"pack_pair_rowmajor": "1"}),
    "layout_w": ("ceildiv(on, 32)", {"pack_strip_transposed": "1"}),
    "layout_v": ("ceildiv(on, 2)", {"pack_pair_colmajor": "1"}),
    "weigh":    ("ceildiv(at, 64)", {"softmax_nomask_group": "1", "softmax_nomask_cell": "ceildiv(on, 64)"}),
    "to_rows":  ("at", {"unpack_row": "1"}),
}
