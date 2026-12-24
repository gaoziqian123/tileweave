"""KDA prefill for the lag solver and generator (tw_kernel/steps/lag.py, lag_generate.py): shapes, prices, tensors; the program: examples/kda_prefill.py."""
# data of the kernel functions of the blocks (tw_front/lang.py BLOCK_ABI): names, order, padding, grain
BLOCK_ABI = {
    "kda_g":    dict(names=dict(x="gt", y="gt")),
    "kda_a":    dict(names=dict(g="gt", gc="gt", b="beta"), pad=dict(qg=dict(rows=None), bkg=dict(rows=None))),
    "kda_l":    dict(names=dict(x="gt", gr="gt", b="beta"), pad=dict(lq=dict(rows=None), lk=dict(rows=None))),
    "kda_rk":   dict(names=dict(g="gt", gr="gt", y="rk")),
    "kda_diag": dict(temp=("work", 32)),
    "kda_r":    dict(names=dict(p="pin"), pad=dict(y=dict(rows=None))),
    "kda_ct":   dict(names=dict(x="src", y="dst"), pad=dict(y=dict(rows=None))),
    "kda_vr":   dict(names=dict(x="src", y="dst")),
    "kda_s":    dict(names=dict(y="S")),
    "row_half": dict(names=dict(x="src", y="dst")),
    "tr_kn":    dict(names=dict(x="k_raw", y="k_t"), i=dict(multiple=32), j=dict(multiple=32), pad=dict(y=dict(rows=None))),
}
# data of the kernel (lag_generate.py): the tensors, the threads
KERNEL = {
    "tensors": {"Q": ("f32", "T", "n_heads", 128), "K": ("f32", "T", "n_heads", 128), "V": ("f32", "T", "n_heads", 128), "G": ("f32", "T", "n_heads", 128),
                "Beta": ("f32", "T", "n_heads"), "S0": ("f32", "n_heads", 128, 128), "O": ("f32", "T", "n_heads", 128), "S1": ("f32", "n_heads", 128, 128)},
    "workers": 6,
}
SHAPES = [dict(T=t, n_heads=h) for t, h in ((64, 32), (192, 32), (256, 32), (512, 32), (960, 32), (1024, 16), (1024, 32), (1024, 64), (2048, 32), (4096, 32))]
TAG = lambda s: f"T{s['T']}_H{s['n_heads']}"
CAPACITY = 8 * 1024 * 1024 - 256 * 1024 - 174027          # the compiler's own workspace needs up to 174027 bytes
# us per head and chunk.  A, fixed: fitted to 30 times of the v79 phone (mean |error| 0.77 %); B, C, D: their share in a phase profile; H1 .. H3: tile counts x calib-H
# (74 / 16 / 48 tile products); matrix_job, matrix_wait, step: calib-H and the gap between two jobs of a worker
PRICES = dict(A=98.566, B=4.205, C=2.873, D=11.387, H1=0.19, H2=0.045, H3=0.13, matrix_job=0.34, matrix_wait=0.2, step=2.085, batch_fixed=19.17, fixed=80.801)
