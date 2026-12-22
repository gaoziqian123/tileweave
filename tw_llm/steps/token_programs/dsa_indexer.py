"""DSA lightning indexer as a token-resident program (batch B, 2026-12-21).  Serial meaning, per token t:
    qa, wa = pack(q[t], w[t])            (vector: layout_v + dsa_w, derived)        -> input ring slot t % qr
    X = relu(qa K^T);  R = w X           (matrix, one product sequence)              -> output ring slot t % o_ring
    res[t] = widen(R row 0) + mask[t]    (vector: finish)
before the tokens: K -> weight tiles (tr_kn, derived), split statically over the workers (chunks c = tid, tid + W, ... of K_CHUNK tile columns).
The core kernel claims tokens and K chunks dynamically with atomics; the batch rule asks for a static plan (token t -> worker t % W).
Prices (estimates, not measured): matrix per token = HMX tiles x calib-H matrix:hmx_tile (+ hmx_out); pack = H/32 x 0.03 µs (+ the w row);
finish = S x 4 B written with the mask add, 0.04 µs per KiB (calib-H gemm vector:unpack_ddr per KiB); K packing = S / 32 x 0.009 µs / W."""
import math
RAW = [(33, 160, 96, 192, 8, 32, 5), (64, 320, 64, 128, 8, 32, 10), (64, 512, 64, 128, 8, 32, 16), (64, 96, 64, 128, 8, 32, 3), (7, 32, 32, 64, 8, 32, 1),
       (960, 4096, 32, 128, 8, 27, 32), (960, 4096, 64, 128, 8, 26, 32), (960, 960, 64, 128, 8, 32, 30), (128, 1024, 64, 128, 8, 32, 32), (128, 4096, 64, 128, 8, 26, 32),
       (128, 8192, 64, 128, 8, 11, 32), (512, 2048, 64, 128, 8, 32, 32), (512, 4096, 64, 128, 8, 26, 32), (512, 8192, 64, 128, 8, 11, 32), (960, 1024, 64, 128, 8, 32, 32),
       (960, 2048, 64, 128, 8, 32, 32), (960, 8192, 64, 128, 8, 11, 32)]           # (T, S, H, D, qr, o_ring, group) of test_kernel.plan, the 17 core shapes
SHAPES = [dict(T=t, S=s, H=h, D=d) for t, s, h, d, *_ in RAW]
WORKERS = 6
RINGS = lambda s: next(dict(qr=r[4], o_ring=r[5]) for r in RAW if (r[0], r[1], r[2], r[3]) == (s["T"], s["S"], s["H"], s["D"]))
TILE, OUT = 0.0024875318464555834, 0.0003570137394379821
MATRIX_US = lambda s: (math.ceil(s["H"] / 32) * math.ceil(s["S"] / 32) * math.ceil(s["D"] / 32) + math.ceil(s["S"] / 32) * math.ceil(s["H"] / 32)) * TILE \
    + (math.ceil(s["H"] / 32) + 1) * math.ceil(s["S"] / 32) * OUT
PACK_US = lambda s: math.ceil(s["H"] / 32) * 0.03 + 0.02
FINISH_US = lambda s: s["S"] * 4 / 1024 * 0.04 + 0.05
KPACK_US = lambda s: math.ceil(s["S"] / 32) * 0.009 / WORKERS
FIXED_US = lambda s: 2.152824569816757 + 0.30339265738558435 + 0.38400978910408157


# ---- code of a plan: the derived kernel (dev-derive-allops2-20261221 dsa_indexer/kernel/kernel.py) with its HVX job made static ----
JOB = '''@H.worker
def job_hvx(tid, nworkers, b, st, q, k, w, mask, res, tokens, keys, heads, dim, qr, o_ring):
    # static plan (tileweave/tw_llm/steps/tokens.py): k chunks c = tid, tid + W, ... ; token t -> worker t % W; pack of t at position t - LEAD,
    # finish of t at position t, each worker in position order.  No atomic claiming; the atomics left are hand-over cells and counters.
    nct = keys // 32
    if tid * K_CHUNK < nct:
        H.l2fetch(k[tid * K_CHUNK * 32:H.min(tid * K_CHUNK + K_CHUNK, nct) * 32, :])
    for ci in H.serial(H.ceildiv(H.max(0, H.ceildiv(nct, K_CHUNK) - tid), nworkers)):          # chunks tid, tid + W, ... (workers is a runtime scalar)
        c0 = (tid + ci * nworkers) * K_CHUNK
        c1 = H.min(c0 + K_CHUNK, nct)
        cn = c0 + nworkers * K_CHUNK
        if cn < nct:
            H.l2fetch(k[cn * 32:H.min(cn + K_CHUNK, nct) * 32, :])
        tr_kn_w1(0, 1, k[c0 * 32:c1 * 32, :], b.ktiles[:, c0 * 32:c1 * 32], (c1 - c0) * 32)
        H.atomic_fetch_add(st.ctl[K_DONE], c1 - c0)
    tq = tid
    ab = 0
    for oi in H.serial(H.ceildiv(H.max(0, tokens - tid), nworkers)):                          # own tokens tid, tid + W, ...
        to = tid + oi * nworkers
        more = 1
        while more == 1:
            if ab == 0 and tq < tokens and tq <= to + {LEAD}:
                spin = 1
                while spin == 1:
                    if H.atomic_load(st.ctl[HMX_DONE]) >= tq - qr + 1:
                        spin = 0
                    elif H.atomic_load(st.ctl[ABORT]) != 0:
                        spin = 0
                        ab = 1
                    else:
                        H.pause()
                if ab == 0:
                    qs = tq % qr
                    if tq + nworkers < tokens:
                        H.l2fetch(q[tq + nworkers])
                    if dim == 128:
                        prepare_v_w1(0, 1, q[tq], b.qring[qs], heads, AT)
                    else:
                        for r in H.serial(heads // 32):
                            H.convert_layout(q[tq, r * 32:r * 32 + 32, :], b.qring[qs, r * 32:r * 32 + 32, :])
                    if heads % 64 == 0:
                        dsa_w_w1(0, 1, w[tq], b.wring[qs], heads)
                    else:
                        zero = H.broadcast(0.0, shape=(64,), dtype="float16")
                        for e in H.serial(0, heads, 32):
                            H.zip_store(b.wring[qs, 0:2, e:e + 32], H.load_vector(w[tq, e:e + 32]), zero)
                    H.atomic_store(st.qready[qs], tq + 1)
                    tq = tq + nworkers
            else:
                more = 0
        if ab == 0:
            spin = 1
            while spin == 1:
                if H.atomic_load(st.ctl[HMX_DONE]) >= to + 1:
                    spin = 0
                elif H.atomic_load(st.ctl[ABORT]) != 0:
                    spin = 0
                    ab = 1
                else:
                    H.pause()
            if ab == 0:
                os = to % o_ring
                if to + nworkers < tokens:
                    H.l2fetch(mask[to + nworkers, :])
                H.widen_add(dst=res[to, :], src=b.oring[os, 0, :], addend=mask[to, :])
                H.atomic_store(st.ofree[os], to + 1)
                H.atomic_fetch_add(st.ctl[O_COUNT], 1)
'''


def kernel(derived_kernel_text, plan):
    t = derived_kernel_text
    a, b = t.index("@H.worker\ndef job_hvx("), t.index("@H.prim_func")
    return t[:a] + JOB.replace("{LEAD}", str(int(plan["lead"]))) + "\n\n" + t[b:]
