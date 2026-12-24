"""Cost model of FA decode for the ring solver (tw_kernel/steps/ring.py); the serial program, its blocks and equations: examples/fa_decode.py.
Runs through serial_front.load() in the namespace of the tables of the serial program (STORES / STORE_FROM_FETCH come from there).
Prices (estimates, not measured): per block 4 work_run dispatches + 2 HMX submits and waits (calib-H fa coordinator terms); per KV row 0.004 µs of
vector work (K transpose, V layout, column softmax, all workers) and 2 x 4 / 32 HMX tiles (calib-H matrix:hmx_tile); DMA 0.5 KiB per KV row (K and V)
+ the mask row.  On chip: the buffers of the hmx_decode record (kernel.py hmx_decode, mode 5, csm 2), checked against the core artifacts."""
# data of the kernel functions of the blocks (tw_front/lang.py BLOCK_ABI): names, order, padding, grain; moved out of the example
BLOCK_ABI = {
    "layout_v": dict(name="prepare_v", names=dict(x="v_raw", y="v_tiles"), pad=dict(y=dict(rows=0)), layout=dict(y="layout")),
    "tr_kn":    dict(names=dict(x="k_raw", y="k_t"), i=dict(multiple=32), j=dict(multiple=32), pad=dict(y=dict(rows=None))),
    "fad_max":  dict(j=dict(pad_to="width", multiple=64), absent=dict(mask=0), pad=dict(cs=dict(rows="any"))),
    "csm_max":  dict(names=dict(pm="pmax", m="maxima", mc="maxima", S="sums", S2="sums", f="fac"), order="pm m mrow S f"),
    "fad_exp":  dict(j=dict(pad_to="width", multiple=64), pad=dict(p=dict(rows="kept", cols=0))),
    "csm_sum":  dict(names=dict(ps="psum", S="sums", S2="sums")),
    "fac_diag": dict(names=dict(f="fac", y="diagonal")),
}
# data of the kernel (queue_generate.py): the tensors, the threads, prices for the order of the steps (estimates)
KERNEL = {
    "tensors": {"Q": ("f16", "KVH * G", 128), "K": ("f16", "KVH", "KV", 128), "V": ("f16", "KVH", "KV", 128), "mask": ("f16", "KV"), "output": ("f32", "KVH * G", 128)},
    "sizes": {"G": ("H", "KVH")},
    "workers": 6,
    "build": {"v79": ("-disable-handle-qfp",), "v81": ("-disable-handle-qfp",)},      # hexagon-clang -mllvm options of the package
    "off": {"v79": ("lane_sum",), "v81": ("lane_sum",)},      # HexTile rules switched off when the C is written
    "us": {"layout_v": (0.3, 0.001), "tr_kn": (0.3, 0.001), "fad_max": (0.3, 0.001), "fad_exp": (0.3, 0.001), "tile": 0.0024875},
}
import math
SHAPES = [dict(KV=kv, H=h, KVH=kvh) for kv, h, kvh in ((512, 32, 8), (960, 32, 8), (1024, 32, 8), (2048, 32, 8), (4096, 32, 8), (512, 16, 8), (1024, 16, 8),
                                                     (2048, 16, 8), (4096, 16, 8), (1024, 24, 8), (4096, 24, 8), (1024, 12, 2), (4096, 12, 2))]   # FQ0..FQ12
WORKERS = 6
DEPTHS = (1, 2, 3)
PARAMS = {"BC": lambda s: sorted({min(s["KV"], b) for b in (256, 512, 1024, 2048, 4096)})}
CAL = dict(dispatch=0.30339265738558435, hmx_submit=0.38400978910408157, hmx_wait=0.011054755580618508, hmx_tile=0.0024875318464555834, call=2.152824569816757)
ITEMS = lambda s, p: s["KVH"] * math.ceil(s["KV"] / p["BC"])
STREAMS = lambda s, p: 1
FETCH_KIB = lambda s, p: p["BC"] * (128 * 2 * 2 + 2) / 1024
STORE_KIB = lambda s, p: 0.0
COMPUTE_US = lambda s, p: 4 * CAL["dispatch"] + 2 * (CAL["hmx_submit"] + CAL["hmx_wait"]) + p["BC"] * (0.004 + 2 * 4 / 32 * CAL["hmx_tile"])
FIXED_US = lambda s, p: CAL["call"] + s["KVH"] * (CAL["dispatch"] + 0.2)          # per head: the normalising store
a64 = lambda x: 64 * math.ceil(x / 64)
a128 = lambda x: 128 * math.ceil(x / 128)


def ONCHIP(s, p):
    BC, rd = p["BC"], p["depth"]
    fixed = (32 * 128 * 2) * 2 + (2 * 32 * 128 * 2) * 3 + 2 * 32 * 128 * 2 + 2 * 64 * 32 * 2 + 2 * 32 * 64 * 2 + 2 * 32 * 128 * 2 + 32 * 128 * 2 + 2 * 32 * 32 * 2 \
        + 32 * 32 * 2 + 64 * 4 * 2 + 2 * 64 * 4 * 2 + 32 * 128 * 4 + WORKERS * 64 * 2 + WORKERS * 64 * 4 + 64 * 2 * 2
    per = rd * BC * 128 * 2 * 2 + 3 * 2 * BC * 128 * 2 + 2 * 2 * 32 * BC * 2 + WORKERS * 4 * a128(BC) * 2 + rd * BC * 2 + 32 * a64(BC) * 2
    return fixed + per + 131040          # + 131040: buffers outside the record and alignment, measured as the constant difference to all 13 core manifests


CORE = lambda s: dict(depth=2, lead=2, store="sync", BC=min(s["KV"], 2048))      # core row: rd 2, unit u + rd fetched after unit u, BC = min(KV, 2048)
