"""DSA indexer for the lag solver and generator (tw_kernel/steps/lag.py, lag_generate.py): shapes, prices, tensors; the program: examples/dsa_indexer.py."""
# data of the kernel functions of the blocks (tw_front/lang.py BLOCK_ABI): names, order, padding, grain; moved out of the example
BLOCK_ABI = {
    "tr_rt16": dict(names=dict(x="src", y="dst"), i=dict(multiple=32), j=dict(multiple=32), pad=dict(y=dict(rows=None))),
    "pack_q":  dict(names=dict(x="src", y="dst"), i=dict(multiple=32), j=dict(multiple=64)),
    # only row 0 of the product is read, so the rows behind the one row of y are not written
    "dsa_w":   dict(names=dict(x="src", y="dst"), j=dict(multiple=32), pad=dict(y=dict(rows=None))),
    "dsa_out": dict(names=dict(m="mask", y="res"), j=dict(multiple=32)),
}
import math
# data of the kernel (lag_generate.py): the tensors, the threads
KERNEL = {
    "tensors": {"q": ("f16", "T", "n_heads", "D"), "k": ("f16", "S", "D"), "w": ("f16", "T", "n_heads"), "mask": ("f16", "T", "S"), "res": ("f32", "T", "S")},
    "workers": 6,
}
SHAPES = [dict(T=t, S=s, n_heads=h, D=d) for t, s, h, d in (
    (33, 160, 96, 192), (64, 320, 64, 128), (64, 512, 64, 128), (64, 96, 64, 128), (7, 32, 32, 64), (960, 4096, 32, 128), (960, 4096, 64, 128), (960, 960, 64, 128),
    (128, 1024, 64, 128), (128, 4096, 64, 128), (128, 8192, 64, 128), (512, 2048, 64, 128), (512, 4096, 64, 128), (512, 8192, 64, 128), (960, 1024, 64, 128),
    (960, 2048, 64, 128), (960, 8192, 64, 128))]
TAG = lambda s: f"T{s['T']}_S{s['S']}_H{s['n_heads']}_D{s['D']}"
CAPACITY = 8 * 1024 * 1024 - 256 * 1024 - 65536           # the compiler's own workspace: less than 64 KiB


def PRICES(s):
    """us per token.  score: tile counts x calib-H x 1.5 (the matrix time per token of the core kernel on the v79 phone); pack_q, dsa_w, finish: estimates (0.03 per 32 rows; 0.04 per KiB of the result); sync (wait for the counters of the other threads): an estimate; matrix_job, matrix_wait, step: as in the
    other lag programs"""
    rows, keys, depth = (math.ceil(s[x] / 32) for x in ("n_heads", "S", "D"))
    return dict(pack_q=rows * 0.03 * s["D"] / 128, dsa_w=0.02, score=1.5 * ((rows * keys * depth + keys * rows) * 0.0024875 + (rows + 1) * keys * 0.000357), finish=s["S"] * 4 / 1024 * 0.04 + 0.05,
                matrix_job=0.34, matrix_wait=0.2, step=2.085, sync=0.3, fetch=0.5 + s["S"] * 2 / 1024 * 0.05, fixed=30 + keys * 0.05)
