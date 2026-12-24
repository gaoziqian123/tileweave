"""Cost model of GEMM decode for the ring solver (tw_kernel/steps/ring.py); the serial program, its blocks and equations: examples/gemm_decode.py.
Runs through serial_front.load() in the namespace of the tables of the serial program (STORES / STORE_FROM_FETCH come from there).
Prices (estimates, not measured): gd_dot 0.012 µs per KiB of weights (HVX fp16 multiply-add + row reduce, ~8 vectors per KiB) + 0.01 µs per row
for the result; per call: coordinator:call + one work_run dispatch (calib-H fa)."""
# data of the kernel functions of the blocks (tw_front/lang.py BLOCK_ABI): names, order, padding, grain; moved out of the example
BLOCK_ABI = {
    "gd_dot": dict(j=dict(pad_to="padded_k", multiple=64), pad=dict(x=dict(cols=0))),
}
# data of the kernel (ring_generate.py): the tensors, the threads, the share of a worker
KERNEL = {
    "tensors": {"X": ("f16", "K"), "W": ("f16", "N", "K"), "Y": ("f32", "N")},
    "workers": 6,
    "shares": {"N": ("N", 2)},
}
import math
SHAPES = [dict(N=n, K=k) for n, k in ((2048, 2048), (6144, 2048), (2048, 6144), (4096, 2560), (9728, 2560), (2560, 9728), (4096, 4096), (12288, 4096), (8960, 1536))]   # GD0..GD8 of the core row
WORKERS = 6
DEPTHS = (1, 2, 3)
PARAMS = {"rows": (4, 8, 16, 32)}
CALL, DISPATCH = 2.152824569816757, 0.30339265738558435
band = lambda s: 2 * math.ceil(math.ceil(s["N"] / WORKERS) / 2)
ITEMS = lambda s, p: math.ceil(band(s) / p["rows"])
STREAMS = lambda s, p: WORKERS
FETCH_KIB = lambda s, p: p["rows"] * s["K"] * 2 / 1024
STORE_KIB = lambda s, p: 0.0
COMPUTE_US = lambda s, p: 0.012 * p["rows"] * s["K"] * 2 / 1024 + 0.01 * p["rows"]
FIXED_US = lambda s, p: CALL + DISPATCH + 0.19646 + s["K"] * 2 / 1024 * 0.012337865442954144
padk = lambda s: 64 * math.ceil(s["K"] / 64)
ONCHIP = lambda s, p: padk(s) * 2 + WORKERS * p["depth"] * p["rows"] * padk(s) * 2 + WORKERS * 64 * 4
CORE = lambda s: dict(depth=2, lead=2, store="sync", rows=8)       # tilelang/examples/hexagon/gemm_decode/kernel.py: 8-row groups, 2 slots, group g+2 after g
