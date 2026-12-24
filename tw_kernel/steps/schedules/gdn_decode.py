"""Cost model of GDN decode for the ring solver (tw_kernel/steps/ring.py); the serial program, its blocks and equations: examples/gdn_decode.py.
Runs through serial_front.load() in the namespace of the tables of the serial program (STORES / STORE_FROM_FETCH come from there).
Prices (estimates, not measured): per token 0.6 µs for the three small FP16 -> FP32 input copies and the scalar gate (synchronous copies), and
0.02 µs per KiB of the float32 state for the vector work (k^T S and q^T S read S once, the update reads and writes it once); fetch / store 64 KiB."""
# data of the kernel functions of the blocks (tw_front/lang.py BLOCK_ABI): names, order, padding, grain; moved out of the example
BLOCK_ABI = {
    "gdd_decay":  dict(names=dict(g="gate", a="decay")),
    "gdd_dot":    dict(names=dict(q="qr", k="kr", qk="dot")),
    "gdd_proj":   dict(names=dict(k="kv", q="qv", sk="skr", oq="oqr")),
    "gdd_out":    dict(names=dict(u="ub")),
    "gdd_update": dict(names=dict(u="ub", y="S")),
}
# data of the kernel (ring_generate.py): the tensors, the threads
KERNEL = {
    "tensors": {"q": ("f16", "HK", "T", 128), "k": ("f16", "HK", "T", 128), "v": ("f16", "HV", "T", 128), "g": ("f16", "HV", "T"), "beta": ("f16", "HV", "T"),
                "S0": ("f32", "HV", 128, 128), "S1": ("f32", "HV", 128, 128), "o": ("f16", "HV", "T", 128)},
    "workers": 6,
}
import math
SHAPES = [dict(T=1, HK=16, HV=32), dict(T=1, HK=8, HV=16), dict(T=1, HK=32, HV=64)]        # GDND0..GDND2 of the core row
WORKERS = 6
DEPTHS = (1, 2, 3)
PARAMS = {}
CALL, DISPATCH = 2.152824569816757, 0.30339265738558435
ITEMS = lambda s, p: math.ceil(s["HV"] / WORKERS)
STREAMS = lambda s, p: min(WORKERS, s["HV"])
FETCH_KIB = lambda s, p: 64.0
STORE_KIB = lambda s, p: 64.0 + s["T"] * 128 * 2 / 1024
COMPUTE_US = lambda s, p: s["T"] * (0.6 + 0.02 * 64)
FIXED_US = lambda s, p: CALL + DISPATCH
ONCHIP = lambda s, p: 2 * 1024 * 1024 + min(WORKERS, s["HV"]) * p["depth"] * 128 * 128 * 4
CORE = lambda s: dict(depth=1, lead=0, store="sync")          # tilelang/examples/hexagon/gdn_decode/kernel.py: H.copy in, compute, H.copy out
