"""Mamba2 SSD prefill (chunks of 64) for the lag solver and generator (tw_kernel/steps/lag.py, lag_generate.py): shapes, prices, tensors; the program:
examples/mamba2_prefill.py."""
import math
# data of the kernel functions of the blocks (tw_front/lang.py BLOCK_ABI): names, order, padding, grain
BLOCK_ABI = {
    "m_prep":     dict(names=dict(dt="raw", cum="raw"), j=dict(multiple=32)),
    "m_x":        dict(pad=dict(xc=dict(rows=None), xw=dict(rows=None))),
    "m_s":        dict(names=dict(y="S")),
    "row_tile16": dict(names=dict(x="src", y="dst"), i=dict(multiple=2), j=dict(multiple=64), pad=dict(y=dict(rows=None))),
    "row_half":   dict(names=dict(x="src", y="dst")),
    "gp_stage":   dict(names=dict(x="src", y="dst"), j=dict(multiple=32)),
    "tr_kn":      dict(names=dict(x="k_raw", y="k_t"), i=dict(multiple=32), j=dict(multiple=32), pad=dict(y=dict(rows=None))),
    "tr_rr32":    dict(names=dict(x="src", y="dst"), i=dict(multiple=32), j=dict(multiple=32)),
}
# data of the kernel (lag_generate.py): the tensors, the threads
KERNEL = {
    "tensors": {"X": ("f32", "T", "n_heads", 64), "DT": ("f32", "T", "n_heads"), "A_diag": ("f32", "n_heads"), "Bm": ("f32", "T", "n_groups", 128),
                "Cm": ("f32", "T", "n_groups", 128), "dt_bias": ("f32", "n_heads"), "S0": ("f32", "n_heads", 64, 128), "Y": ("f32", "T", "n_heads", 64),
                "S1": ("f32", "n_heads", 64, 128)},
    "workers": 6,
}
SHAPES = [dict(T=t, n_heads=h, n_groups=g) for t, h, g in (
    (64, 48, 1), (192, 48, 1), (256, 32, 1), (256, 64, 1), (256, 80, 1), (256, 112, 8), (512, 32, 1), (512, 64, 1), (512, 80, 1), (960, 48, 1), (1024, 32, 1), (1024, 48, 1),
    (1024, 64, 1), (1024, 80, 1), (2048, 32, 1), (2048, 48, 1), (2048, 64, 1), (2048, 80, 1), (4096, 32, 1), (4096, 48, 1), (4096, 64, 1), (4096, 80, 1))]
TAG = lambda s: f"T{s['T']}_H{s['n_heads']}_G{s['n_groups']}"
CAPACITY = 8 * 1024 * 1024 - 256 * 1024 - 61410           # the compiler's own workspace needs 61410 bytes
# us per head and chunk (A, B) and per item of the window part.  A, B, window_fixed, fixed: fitted to 22 times of the core table (mean |error| 3.1 %); H, cb_item: tile
# counts x calib-H; step, prep_item, unpack_item: phase profile; fetch: job order [A, B] against [B, A] on the v79 phone, 0.7 .. 1.2 a pair
PRICES = dict(A=2.761, B=3.187, H=0.10536, matrix_job=0.34, matrix_wait=0.2, step=2.085, fetch=1.0, prep_item=8.7, unpack_item=0.35, cb_item=0.04128, window_fixed=42.11, fixed=45.288)


def WINDOW_US(s, plan, chunks, p):
    g = s["n_groups"]
    return (p["window_fixed"] + math.ceil(chunks * (g + 1) / 6) * p["prep_item"] + p["matrix_job"] + chunks * g * p["cb_item"] + math.ceil(chunks * g / 6) * p["unpack_item"])
