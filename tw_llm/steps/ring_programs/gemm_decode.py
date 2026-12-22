"""GEMM decode (y = W x, M = 1) as a ring serial program (batch B, 2026-12-21).
Serial meaning, per worker w (a band of ~N/6 weight rows, even):
    for g in groups of `rows` rows of the band:   w_g = fetch(W[g]);  y[g] = gd_dot(w_g, x)      (gd_dot: derived block, dev-derive-allops-20261221)
x is fetched once before the loop (fixed cost).  No DMA store: the results are written by the worker (part of the compute price).
Prices (estimates, not measured): gd_dot 0.012 µs per KiB of weights (HVX fp16 multiply-add + row reduce, ~8 vectors per KiB) + 0.01 µs per row
for the result; per call: coordinator:call + one work_run dispatch (calib-H fa)."""
import math
SHAPES = [dict(N=n, K=k) for n, k in ((2048, 2048), (6144, 2048), (2048, 6144), (4096, 2560), (9728, 2560), (2560, 9728), (4096, 4096), (12288, 4096), (8960, 1536))]   # GD0..GD8 of the core row
WORKERS = 6
DEPTHS = (1, 2, 3)
STORES = ("sync",)                    # no DMA store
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


# ---- code of a plan (lead == depth: the fetch of group g + D goes into the slot that group g has just freed) ----
# The block gd_dot is called on 8-row sub-groups of a DMA group: the derived block keeps the row count its host check covered (8).
WORKER = '''
@H.worker
def gemv_worker(tid, nworkers, X, W, Y, weight_cache, ycache, N, K, padded_k):
    band = H.align_up(H.ceildiv(N, nworkers), 2)
    first, last = H.min(tid * band, N), H.min((tid + 1) * band, N)
    ready = H.alloc_ticket_array({D}, engine="dma")
    for group in H.serial(0, H.min({D}, H.ceildiv(last - first, {R}))):
        start = first + group * {R}
        nrow = H.min({R}, last - start)
        ready[group] = H.dma_submit(
            weight_cache[tid, group * {R}:group * {R} + nrow, :K],
            W[start:start + nrow, :],
        )
    for grp in H.serial(H.ceildiv(last - first, {R})):
        start = first + grp * {R}
        nrow = H.min({R}, last - start)
        slot = grp % {D}
        H.wait_dma(ready[slot])
        for sub in H.serial(H.ceildiv(nrow, 8)):
            gd_dot_w1(0, 1, weight_cache[tid, slot * {R} + sub * 8:slot * {R} + sub * 8 + 8, :], X, ycache[tid, :], H.min(8, nrow - sub * 8), K, padded_k)
            for r in H.serial(H.min(8, nrow - sub * 8)):
                Y[start + sub * 8 + r] = ycache[tid, r]
        nxt = first + (grp + {D}) * {R}
        if nxt < last:
            ncount = H.min({R}, last - nxt)
            ready[slot] = H.dma_submit(
                weight_cache[tid, slot * {R}:slot * {R} + ncount, :K],
                W[nxt:nxt + ncount, :],
            )
'''


def kernel(derived_kernel_text, plan):
    """the derived kernel (dev-derive-allops-20261221 gemm_decode/kernel/kernel.py) with its worker and its weight cache made from the plan"""
    D, R = plan["depth"], plan["rows"]
    assert plan["lead"] == D and plan["store"] == "sync", "this code form has lead == depth"
    t = derived_kernel_text
    a, b = t.index("@H.worker\ndef gemv_worker"), t.index("@H.prim_func")
    t = t[:a] + WORKER.strip().replace("{D}", str(D)).replace("{R}", str(R)) + "\n\n\n" + t[b:]
    old = 'weight_cache = H.alloc_vtcm((workers, 16, padded_k), "float16")'
    assert t.count(old) == 1
    return t.replace(old, f'weight_cache = H.alloc_vtcm((workers, {D * R}, padded_k), "float16")')
