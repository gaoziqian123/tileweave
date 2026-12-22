"""Host check of the blocks of the other core-table operators (2026-12-21, derive-allops).  Same machinery as check_host.py (HexTile -> C -> gcc, host/run.c:
guards, races between workers, inputs unchanged), but the block inputs come from the operator's own input kinds (normal + stress) and every output is judged
by the pass rule of the operator (ggml test-backend-ops NMSE): no NaN; an Inf of the reference at the same place with the same sign; NMSE over the finite places
<= LIMIT[operator].  A block intermediate that the equations set to -inf is stored as the lowest float16 (R9 LOWEST, as in the kernels): there the check asks
got <= -65504 (named 'lowest' in the report).

Every reference is float64 NumPy written from the block's equations (NOT from the generated code), on the float16 / float32 inputs that the block receives; the
inputs themselves are the operator's inputs (ops_ref.py = dev-fa-v3 ref.py, the generator of the core correctness tables; frozen generators for Mamba2 / DSA)
pushed through the kernel's own preceding steps in float64 and rounded to the buffer type.

The caller patterns are those of the kernels: fad_max / fad_exp are called by every thread on its own range of 64-column chunks (fa_decode_v3 csm_max /
csm_exp: nworkers=1 inside a thread, column slices of the buffers); the other blocks are workers that split rows (their own variants)."""
import json
import os
import sys
import tempfile
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_host as CH  # noqa: E402
import ops_ref as R      # noqa: E402
from problems import P  # noqa: E402

f16, f32 = np.float16, np.float32
LIMIT = {"fa": 5e-4, "gemm": 5e-4, "gdn_decode": 1e-7, "gdn_prefill": 5e-3, "kda": 5e-3, "dsa": 1e-6, "mamba2": 2e-7}
LOWEST = -65504.0
L2E = float(np.frombuffer(np.uint16(0x3DC5).tobytes(), np.float16)[0])      # log2(e) in float16, as the kernels hold it
up = lambda a, m: -(-a // m) * m


def judge(worst, bad, tag, name, got, want, limit, lowest=False):
    """NMSE rule of the operator; lowest: -inf of the reference may be the lowest float16 (R9).  An output buffer of float16 is judged against the reference
    rounded to float16 (the format of the output: the kernel has the same rounding point, e.g. an HMX operand), so a value below the float16 range is not
    counted against the block"""
    g, w = np.asarray(got, np.float64), np.asarray(want, np.float64)
    if np.asarray(got).dtype == np.float16:
        w = w.astype(f16).astype(np.float64)
    key = f"{name}|{tag.split(' ')[0]}"
    if np.isnan(g).any():
        bad.append(f"{tag}: {name} NaN at {int(np.isnan(g).sum())} places")
        worst[key] = float("inf")
        return
    wi = np.isinf(w)
    if lowest:
        lo = np.isneginf(w)
        if (g[lo] > LOWEST).any():
            bad.append(f"{tag}: {name} -inf of the reference not lowest")
        wi = wi & ~lo
        fin = ~np.isinf(w)
    else:
        fin = ~wi
    if (np.isinf(g) != wi).any() or (np.sign(g[wi]) != np.sign(w[wi])).any():
        bad.append(f"{tag}: {name} Inf places / signs differ")
    s = (w[fin] ** 2).sum()
    n = float(((g[fin] - w[fin]) ** 2).sum() / s) if s else float((g[fin] ** 2).sum())
    worst[key] = max(worst.get(key, 0.0), n)
    if n > limit:
        bad.append(f"{tag}: {name} NMSE {n:.2e} > {limit:g}")


# ================================================================ FA decode (fa_decode_v3 mode 5 csm=2 hnorm=1)
FAD_SHAPES = [dict(KV=512, H=32, KVH=8, BC=512), dict(KV=960, H=32, KVH=8, BC=960), dict(KV=1024, H=12, KVH=2, BC=1024), dict(KV=4096, H=24, KVH=8, BC=2048)]
FAD_KINDS = R.KINDS["fa_decode"]
FAD_PROG = '''

@H.worker
def caller(tid, nworkers, xa, xb, xc, xd, rows, kv_rows, width):
    rows = H.scalar_cast(rows, "int32")
    kv_rows = H.scalar_cast(kv_rows, "int32")
    nch = H.ceildiv(kv_rows, 64)
    per = H.ceildiv(nch, nworkers)
    i0 = H.min(tid * per, nch)
    i1 = H.min((tid + 1) * per, nch)
    if i0 < i1:
        @CALL@


@H.prim_func
def program(d: H.Tensor, rows: int, kv_rows: int, BC=512, workers=6, absent=0):
    H.annotate_layout({d: ROW})
    S32 = H.layout.physical_tile32(zip=2, tile_order="row", byte_row_stride=BC * 64, byte_column_stride=2048, slot_plane_stride=32 * BC * 2, slot_bytes=32 * BC * 2, padded_rows=32)
    @ALLOC@
'''
FAD = {
    "fad_max": dict(
        alloc='''scores = H.alloc_vtcm((32, BC), "float16")
    cs = H.alloc_vtcm((32, BC), "float16")
    pm = H.alloc_vtcm((workers, 64), "float16")
    mask = H.alloc_vtcm((1, BC), "float16")
    H.annotate_layout({scores: S32, cs: ROW, pm: ROW, mask: ROW})
    if absent == 1:
        H.work_run(caller, workers, scores, cs, pm, None, rows, kv_rows, BC)
    else:
        H.work_run(caller, workers, scores, cs, pm, mask, rows, kv_rows, BC)''',
        call='''if H.present(xd):
            fad_max_w1(0, 1, xa[:, i0 * 64:i1 * 64], xb[:, i0 * 64:i1 * 64], xc[tid, :], xd[:, i0 * 64:i1 * 64], rows, H.min(kv_rows - i0 * 64, (i1 - i0) * 64), (i1 - i0) * 64)
        else:
            fad_max_absent_w1(0, 1, xa[:, i0 * 64:i1 * 64], xb[:, i0 * 64:i1 * 64], xc[tid, :], xd, rows, H.min(kv_rows - i0 * 64, (i1 - i0) * 64), (i1 - i0) * 64)''',
        types=[f16, f16, f16, f16]),
    "fad_exp": dict(
        alloc='''cs = H.alloc_vtcm((32, BC), "float16")
    m = H.alloc_vtcm((64,), "float16")
    p = H.alloc_vtcm((32, BC), "float16")
    ps = H.alloc_vtcm((workers, 64), "float32")
    H.annotate_layout({p: S32, cs: ROW, m: ROW, ps: ROW})
    H.work_run(caller, workers, cs, m, p, ps, rows, kv_rows, BC)''',
        call='''fad_exp_w1(0, 1, xa[:, i0 * 64:i1 * 64], xb, xc[:, i0 * 64:i1 * 64], xd[tid, :], rows, H.min(kv_rows - i0 * 64, (i1 - i0) * 64), (i1 - i0) * 64)''',
        types=[f16, f16, f16, f32]),
}
FAD_NORM = '''

@H.prim_func
def program(d: H.Tensor, rows: int, unused: int, workers=6):
    H.annotate_layout({d: ROW})
    O32 = H.layout.physical_tile32(zip=2, tile_order="column", byte_row_stride=2048, byte_column_stride=32 * 64, slot_plane_stride=32 * 256, slot_bytes=32 * 256, padded_rows=32)
    a = H.alloc_vtcm((32, 128), "float16")
    s = H.alloc_vtcm((64,), "float32")
    y = H.alloc_vtcm((32, 128), "float32")
    H.annotate_layout({a: O32, s: ROW, y: ROW})
    H.work_run(fad_norm, workers, a, s, y, rows)
'''


def fad_program(problem, text):
    if problem == "fad_norm":
        return text + FAD_NORM
    c = FAD[problem]
    return text + FAD_PROG.replace("@CALL@", c["call"]).replace("@ALLOC@", c["alloc"])


def fad_blocks(sh, kind):
    """block inputs of KV head 0 for every KV block: f16 scores (HMX QK^T, scale * log2e folded as in the kernel), the mask row, and float64 of what
    follows (the online softmax over the blocks, the unnormalised accumulator and the sums of the last block)"""
    a = R.fa_decode_inputs(sh, kind)
    G, KV, BC = sh["H"] // sh["KVH"], sh["KV"], sh["BC"]
    qk = float(np.float16(np.float32(R.SCALE) * np.float32(1.4426950408889634)))
    q, k, v = (a[x].astype(np.float64) for x in ("Q", "K", "V"))
    out = []
    m, l, acc = np.full(G, -1e4), np.zeros(G), np.zeros((G, R.D))
    for b0 in range(0, KV, BC):
        kv = min(BC, KV - b0)
        s = np.zeros((32, BC))
        s[:G, :kv] = q[:G] @ k[0, b0:b0 + kv].T * qk
        s16 = s.astype(f16)
        mask = np.zeros((1, BC), f16)
        mask[0, :kv] = a["mask"][b0:b0 + kv]
        out.append(dict(kv=kv, scores=s16, mask=mask))
        x = s16[:G, :kv].astype(np.float64)
        mm = mask[0, :kv].astype(np.float64)
        x = np.where(mm > -16, x + np.where(mm > -16, mm, 0) * L2E, -np.inf)
        n = np.maximum(m, x.max(1))
        p = np.exp2(x - n[:, None])
        f = np.exp2(m - n)
        l = l * f + p.sum(1)
        acc = acc * f[:, None] + p @ v[0, b0:b0 + kv]
        m = n
    return out, G, acc, l


def fad_run(problem, so, c):
    limit, worst, bad, calls = LIMIT["fa"], {}, [], 0
    sh = c["shape"]
    if problem == "fad_norm":
        r = CH.Run(so, CH.al(64, f32), [f16, f32, f32])
        for kind in FAD_KINDS:
            _, G, acc, l = fad_blocks(sh, kind)
            a = np.zeros((32, 128))
            a[:G] = acc
            a16 = a.astype(f16)
            s = np.zeros(64, f32)
            s[:G] = l
            if kind == "n1_inf":                                        # a row with every column masked (l = 0, acc = 0): ggml gives 0
                a16[G - 1], s[G - 1] = 0, 0
            r.b[1][:], r.b[2][:], r.b[3][:] = CH.tiles(a16, "column"), s, 7.25
            tag = f"{kind} G {G}"
            r.call(G, 0, bad, tag, (1, 2))
            calls += 1
            y = r.b[3].reshape(32, 128)
            ss = s[:G].astype(np.float64)
            want = np.where(ss[:, None] > 0, a16[:G].astype(np.float64) / np.where(ss > 0, ss, 1)[:, None], 0)
            judge(worst, bad, tag, "y", y[:G], want, limit)
            if (y[G:] != 7.25).any():
                bad.append(f"{tag}: rows behind G written")
        return worst, bad, calls
    absent = c.get("absent", 0)
    types = FAD[problem]["types"]
    r = CH.Run(so, CH.al(64, f32), types)
    BC = sh["BC"]
    for kind in FAD_KINDS:
        blocks, G, _, _ = fad_blocks(sh, kind)
        for bi in sorted({0, len(blocks) - 1}):
            b = blocks[bi]
            for kv in sorted({b["kv"], max(1, b["kv"] - 33)}):           # the last chunk partly valid as well
                tag = f"{kind} G {G} block {bi} kv {kv} of {BC}" + (" absent" if absent else "")
                x = b["scores"].astype(np.float64)[:G, :kv]
                mm = b["mask"][0, :kv].astype(np.float64)
                if absent:
                    mm = np.zeros_like(mm)
                s = np.where(mm > -16, x + np.where(mm > -16, mm, 0) * L2E, -np.inf)
                if problem == "fad_max":
                    _, scores, cs, pm, mask = r.b
                    scores[:], mask[:], cs[:], pm[:] = CH.tiles(b["scores"]), b["mask"].reshape(-1), np.nan, np.nan
                    r.call(G, kv, bad, tag, (1, 4))
                    calls += 1
                    judge(worst, bad, tag, "cs", cs.reshape(32, BC)[:G, :kv], s, limit, lowest=True)
                    nch = -(-kv // 64)
                    per = -(-nch // 6)
                    for t in range(6):
                        i0, i1 = min(t * per, nch), min((t + 1) * per, nch)
                        if i0 < i1:
                            judge(worst, bad, tag + f" thread {t}", "pm", pm.reshape(6, 64)[t, :G], s[:, i0 * 64:min(i1 * 64, kv)].max(1), limit, lowest=True)
                else:
                    _, cs, m, p, ps = r.b
                    cs16 = np.full((32, BC), np.nan, f16)
                    cs16[:G, :kv] = np.maximum(s, LOWEST).astype(f16)
                    m16 = np.zeros(64, f16)
                    m16[:G] = np.maximum(cs16[:G, :kv].astype(np.float64).max(1), -1e4 if bi == 0 else cs16[:G, :kv].astype(np.float64).max(1) + 3)
                    kept = P["fad_exp"]["tensors"]["p"].pad_i == "kept"      # pad 'kept': the caller keeps the rows behind finite (fa_decode_v3 fills probabilities with 0 once)
                    cs[:], m[:], p[:], ps[:] = cs16.reshape(-1), m16, np.nan, np.nan
                    if kept:
                        y0 = np.full((32, BC), np.nan, f16)
                        y0[G:, :] = 0
                        p[:] = CH.tiles(y0)
                    r.call(G, kv, bad, tag, (1, 2))
                    calls += 1
                    want = np.exp2(cs16[:G, :kv].astype(np.float64) - m16[:G, None].astype(np.float64))
                    y = CH.untile(p, 32, BC)
                    judge(worst, bad, tag, "p", y[:G, :kv], want, limit)
                    if not np.isfinite(y[:, :-(-kv // 64) * 64].astype(np.float64)).all():          # HMX reads all 32 rows (R11): every row finite after the call
                        bad.append(f"{tag}: p rows behind the valid ones not finite")
                    nch = -(-kv // 64)
                    per = -(-nch // 6)
                    for t in range(6):
                        i0, i1 = min(t * per, nch), min((t + 1) * per, nch)
                        if i0 < i1:
                            judge(worst, bad, tag + f" thread {t}", "ps", ps.reshape(6, 64)[t, :G], want[:, i0 * 64:min(i1 * 64, kv)].sum(1), limit)
                            if (y[:G, kv:i1 * 64] != 0).any() and i1 * 64 > kv:
                                bad.append(f"{tag}: p padding columns not 0")
    return worst, bad, calls


# ================================================================ GDN decode (gdn_decode/kernel.py: one value head, one token, per thread)
GDD_SHAPES = [dict(HK=16, HV=32), dict(HK=8, HV=16), dict(HK=32, HV=64)]
GDD_KINDS = R.KINDS["gdn_decode"]
GDD_PROG = {
    "gdd_update": '''

@H.prim_func
def program(d: H.Tensor, x: int, y: int, workers=6):
    H.annotate_layout({d: ROW})
    S = H.alloc_vtcm((128, 128), "float32")
    a = H.alloc_vtcm((64,), "float32")
    k = H.alloc_vtcm((128,), "float32")
    ub = H.alloc_vtcm((128,), "float32")
    H.annotate_layout({S: ROW, a: ROW, k: ROW, ub: ROW})
    H.work_run(gdd_update, workers, S, a, k, ub)
''',
    "gdd_out": '''

@H.prim_func
def program(d: H.Tensor, x: int, y: int, workers=6):
    H.annotate_layout({d: ROW})
    v = H.alloc_vtcm((128,), "float32")
    sk = H.alloc_vtcm((128,), "float32")
    oq = H.alloc_vtcm((128,), "float32")
    a = H.alloc_vtcm((64,), "float32")
    b = H.alloc_vtcm((64,), "float32")
    qk = H.alloc_vtcm((64,), "float32")
    ub = H.alloc_vtcm((128,), "float32")
    o = H.alloc_vtcm((128,), "float16")
    H.annotate_layout({v: ROW, sk: ROW, oq: ROW, a: ROW, b: ROW, qk: ROW, ub: ROW, o: ROW})
    H.work_run(gdd_out, workers, v, sk, oq, a, b, qk, ub, o)
''',
    "gdd_dot": '''

@H.prim_func
def program(d: H.Tensor, x: int, y: int, workers=6):
    H.annotate_layout({d: ROW})
    qr = H.alloc_vtcm((128,), "float32")
    kr = H.alloc_vtcm((128,), "float32")
    dot = H.alloc_vtcm((64,), "float32")
    H.annotate_layout({qr: ROW, kr: ROW, dot: ROW})
    H.work_run(gdd_dot, workers, qr, kr, dot)
''',
}
GDD_PROG["gdd_proj"] = '''

@H.prim_func
def program(d: H.Tensor, x: int, y: int, workers=6):
    H.annotate_layout({d: ROW})
    S = H.alloc_vtcm((128, 128), "float32")
    kv = H.alloc_vtcm((128,), "float32")
    qv = H.alloc_vtcm((128,), "float32")
    skr = H.alloc_vtcm((128,), "float32")
    oqr = H.alloc_vtcm((128,), "float32")
    H.annotate_layout({S: ROW, kv: ROW, qv: ROW, skr: ROW, oqr: ROW})
    H.work_run(gdd_proj, workers, S, kv, qv, skr, oqr)
'''
GDD_TYPES = {"gdd_update": [f32] * 4, "gdd_out": [f32] * 7 + [f16], "gdd_dot": [f32] * 3, "gdd_proj": [f32] * 5}


def gdd_heads(sh, kind):
    """block inputs of value heads 0, 1, HV-1: what the kernel holds before the blocks (q, k, v widened to float32, decay = exp(gate), beta, qk = q.k,
    sk = k^T S0, oq = q^T S0: float64 rounded to float32, the kernel's buffer type)"""
    a = R.gdn_decode_inputs(sh, kind)
    out = []
    for h in sorted({0, 1, sh["HV"] - 1}):
        hk = h % sh["HK"]
        q, k, v = (a[x][i, 0].astype(f32) for x, i in (("Q", hk), ("K", hk), ("V", h)))
        S = a["S0"][h].astype(f32)
        dec, beta = f32(np.exp(np.float64(f32(a["gates"][h, 0])))), f32(a["betas"][h, 0])
        S64 = S.astype(np.float64)
        sk, oq = (k.astype(np.float64) @ S64).astype(f32), (q.astype(np.float64) @ S64).astype(f32)
        qk = f32(q.astype(np.float64) @ k.astype(np.float64))
        u = (np.float64(beta) * (v.astype(np.float64) - np.float64(dec) * sk.astype(np.float64)))
        out.append(dict(h=h, q=q, k=k, v=v, S=S, dec=dec, beta=beta, sk=sk, oq=oq, qk=qk, u=u))
    return out


def gdd_run(problem, so, c):
    limit, worst, bad, calls = LIMIT["gdn_decode"], {}, [], 0
    r = CH.Run(so, CH.al(64, f32), GDD_TYPES[problem])
    for kind in GDD_KINDS:
        for x in gdd_heads(c["shape"], kind):
            tag = f"{kind} HV {c['shape']['HV']} head {x['h']} workers {c['params']['workers']}"
            if problem == "gdd_update":
                _, S, a, k, ub = r.b
                u32 = x["u"].astype(f32)
                S[:], a[:], k[:], ub[:] = x["S"].reshape(-1), x["dec"], x["k"], u32
                r.call(0, 0, bad, tag, (2, 3, 4))
                want = x["S"].astype(np.float64) * np.float64(x["dec"]) + np.outer(x["k"].astype(np.float64), u32.astype(np.float64))
                judge(worst, bad, tag, "S", S.reshape(128, 128), want, limit)
            elif problem == "gdd_out":
                _, v, sk, oq, a, b, qk, ub, o = r.b
                v[:], sk[:], oq[:], a[:], b[:], qk[:], ub[:], o[:] = x["v"], x["sk"], x["oq"], x["dec"], x["beta"], x["qk"], np.nan, np.nan
                r.call(0, 0, bad, tag, (1, 2, 3, 4, 5, 6))
                d = np.float64
                want_o = d(x["dec"]) * x["oq"].astype(d) + d(x["qk"]) * x["u"]
                judge(worst, bad, tag, "u", ub, x["u"], limit)
                judge(worst, bad, tag, "o", o, want_o, limit)
            elif problem == "gdd_proj":                                     # sk = k^T S, oq = q^T S of the state before the token (float64)
                _, S, kv, qv, skr, oqr = r.b
                S[:], kv[:], qv[:], skr[:], oqr[:] = x["S"].reshape(-1), x["k"], x["q"], np.nan, np.nan
                r.call(0, 0, bad, tag, (1, 2, 3))
                S64 = x["S"].astype(np.float64)
                judge(worst, bad, tag, "sk", skr, x["k"].astype(np.float64) @ S64, limit)
                judge(worst, bad, tag, "oq", oqr, x["q"].astype(np.float64) @ S64, limit)
            else:
                _, qr, kr, dot = r.b
                qr[:], kr[:], dot[:] = x["q"], x["k"], np.nan
                r.call(0, 0, bad, tag, (1, 2))
                judge(worst, bad, tag, "d", dot[:1], [x["q"].astype(np.float64) @ x["k"].astype(np.float64)], limit)
            calls += 1
    return worst, bad, calls


def gdd_program(problem, text):
    return text + GDD_PROG[problem]


# ================================================================ GEMM prefill packed v2 / GEMM decode
# inputs: ops_ref.gemm_inputs of the operator's kinds (small / real / outl) at the core K, with a small N (the draws depend on the shape, the distributions
# do not); K = 1000 (not a multiple of 64) in addition for the decode tail.
GEMM_KINDS = R.KINDS["gemm_prefill"]
GP_ACT = '''

@H.worker
def caller(tid, nworkers, xa, xb, K):
    for t in H.serial(tid, 16, nworkers):
        gp_act_w1(0, 1, xa[t * 2:t * 2 + 2, :], xb[t * 2:t * 2 + 2, :], K)


@H.prim_func
def program(d: H.Tensor, x: int, y: int, K=2048, workers=6):
    H.annotate_layout({d: ROW})
    src = H.alloc_vtcm((32, K), "float16")
    dst = H.alloc_vtcm((32, K), "float16")
    H.annotate_layout({src: ROW, dst: H.layout.tile32(zip=2, tile_order="row")})
    H.work_run(caller, workers, src, dst, K)
'''
GP_STAGE = '''

@H.worker
def caller(tid, nworkers, xa, xb, rows, cols):
    gp_stage_w1(tid, nworkers, xa, xb, rows, cols // 32 * 32)          # the caller states the premise of the axis (cols a multiple of 32)

@H.prim_func
def program(d: H.Tensor, rows: int, cols: int, BR=480, BC=128, workers=6):
    H.annotate_layout({d: ROW})
    src = H.alloc_vtcm((BR, BC), "float16")
    dst = H.alloc_vtcm((BR, BC), "float32")
    H.annotate_layout({src: H.layout.tile32(zip=2, tile_order="row"), dst: ROW})
    H.work_run(caller, workers, src, dst, rows, cols)
'''
GD_DOT = '''

@H.prim_func
def program(d: H.Tensor, rows: int, K: int, padded_k=2048, workers=6):
    H.annotate_layout({d: ROW})
    w = H.alloc_vtcm((8, padded_k), "float16")
    x = H.alloc_vtcm((padded_k,), "float16")
    y = H.alloc_vtcm((64,), "float32")
    H.annotate_layout({w: ROW, x: ROW, y: ROW})
    H.work_run(gd_dot, workers, w, x, y, rows, K, padded_k)
'''


def gemm_program(problem, text):
    return text + dict(gp_act=GP_ACT, gp_stage=GP_STAGE, gd_dot=GD_DOT)[problem]


def gemm_run(problem, so, c):
    limit, worst, bad, calls = LIMIT["gemm"], {}, [], 0
    if problem == "gp_act":
        K = c["params"]["K"]
        r = CH.Run(so, CH.al(64, f32), [f16, f16])
        for kind in GEMM_KINDS:
            X = R.gemm_inputs("gemm_prefill", dict(M=32, N=32, K=K), kind)["X"]
            tag = f"{kind} K {K}"
            r.b[1][:], r.b[2][:] = X.reshape(-1), np.nan
            r.call(0, 0, bad, tag, (1,))
            calls += 1
            judge(worst, bad, tag, "y", CH.untile(r.b[2], 32, K), X.astype(np.float64), limit)
        return worst, bad, calls
    if problem == "gp_stage":
        BR, BC = c["params"]["BR"], c["params"]["BC"]
        r = CH.Run(so, CH.al(64, f32), [f16, f32])
        for kind in GEMM_KINDS:
            a = R.gemm_inputs("gemm_prefill", dict(M=BR, N=BC, K=c["K"]), kind)
            acc = (a["X"].astype(np.float64) @ a["W"].astype(np.float64).T).astype(f16)       # the HMX FP16 accumulator of one chunk
            for rows, cols in c["sizes"]:
                tag = f"{kind} rows {rows} cols {cols}"
                r.b[1][:], r.b[2][:] = CH.tiles(acc), 7.25
                r.call(rows, cols, bad, tag, (1,))
                calls += 1
                y = r.b[2].reshape(BR, BC)
                judge(worst, bad, tag, "y", y[:rows, :cols], acc[:rows, :cols].astype(np.float64), limit)
        return worst, bad, calls
    pk = c["params"]["padded_k"]
    r = CH.Run(so, CH.al(64, f32), [f16, f16, f32])
    for K in c["K"]:
        for kind in GEMM_KINDS:
            a = R.gemm_inputs("gemm_decode", dict(N=8, K=K), kind)
            for rows in (8, 3, 1):
                tag = f"{kind} K {K} rows {rows}"
                w = np.full((8, pk), np.nan, f16)
                w[:, :K] = a["W"]
                x = np.zeros(pk, f16)
                x[:K] = a["X"]
                r.b[1][:], r.b[2][:], r.b[3][:] = w.reshape(-1), x, np.nan
                r.call(rows, K, bad, tag, (1, 2))
                calls += 1
                judge(worst, bad, tag, "y", r.b[3][:rows], a["W"][:rows].astype(np.float64) @ a["X"].astype(np.float64), limit)
    return worst, bad, calls


# ================================================================ KDA prefill / Mamba2 SSD prefill v2 / DSA indexer
# Operator inputs: the frozen generators (hexagon/kernel/*/tests, imported read-only) with the kinds of the core correctness runs (KDA kimi / stress /
# weak and their _v8 forms: v and S0 x8; Mamba2 the 10 frozen variants + real_x8 / cancel_x8: x and S0 x8; DSA the frozen variants except q_x4096,
# invalid by construction).  Block inputs per head and 64-token chunk from the FP64 oracle split at the chunk boundaries: the state at the chunk start,
# the chunk's outputs and end state, and the HMX products the kernel forms (rounded to float16 like an HMX output).
# ref/: copies of those generators and FP64 oracles (kda_inputs / kda_oracle, mamba2_inputs / mamba2_oracle, dsa_indexer_inputs / dsa_indexer_oracle)
REF = Path(__file__).resolve().parent / "ref"
if str(REF) not in sys.path:
    sys.path.append(str(REF))
SCALED = {"kimi_v8": ("kimi", 8), "stress_v8": ("stress", 8), "weak_v8": ("weak", 8), "real_x8": ("real", 8), "cancel_x8": ("cancel", 8)}
KDA_KINDS = ("kimi", "stress", "weak", "kimi_v8", "stress_v8", "weak_v8")
SSD_KINDS = ("real", "dt_big", "a_zero_long", "weak_decay", "dt_switch", "mixed_heads", "dt_tiny", "bc_large", "s0_big", "cancel", "real_x8", "cancel_x8")
DSA_KINDS = ("synth", "all_negative", "masked_rows", "mask_finite", "w_tiny", "q_x16")
KDA_SCALE = 0.0883883461356163
_memo = {}


def kda_chunks(kind):
    """per (head, chunk) of T=128 H=4: dict of the kernel's block operands (float64 before rounding)"""
    if ("kda", kind) in _memo:
        return _memo[("kda", kind)]
    from kda_inputs import make_inputs
    from kda_oracle import kda_oracle
    base, f = SCALED.get(kind, (kind, 1))
    x, _ = make_inputs(128, H=4, gate=base, s0="random")
    x = dict(x)
    if f != 1:
        x["v"], x["S0"] = x["v"] * np.float32(f), x["S0"] * np.float32(f)
    out = []
    for h in (0, 3):
        S = x["S0"][h].astype(np.float64)                                    # [dv][dk]
        for c in range(2):
            sl = slice(c * 64, c * 64 + 64)
            q, k, v, g = (x[n][sl, h:h + 1].astype(np.float64) for n in ("q", "k", "v", "g"))
            beta = x["beta"][sl, h:h + 1].astype(np.float64)
            r = kda_oracle(q, k, v, g, beta, S[None], scale=KDA_SCALE)
            G = np.cumsum(g[:, 0], 0)
            eg = np.exp(np.maximum(G, -20.0))
            P = (beta[:, 0:1] * k[:, 0] * eg) @ S.T
            oi = (q[:, 0] * eg) @ S.T
            O = r["O"][:, 0]
            decay = np.exp(np.maximum(G[63], -87.0)).astype(f32)
            S1 = r["S1"][0]
            g32 = x["g"][sl, h].astype(f32)                                  # 2026-12-21 derive-allops2: G as the kernel holds it (float32 prefix, in order)
            G32 = np.cumsum(g32, 0, dtype=f32)
            out.append(dict(h=h, c=c, S=S.astype(f32), P=P, v=v[:, 0].astype(f32), beta=beta[:, 0].astype(f32), oi=oi, oa=O / KDA_SCALE - oi,
                            decay=decay, dS=S1 - S.astype(f32).astype(np.float64) * decay.astype(np.float64),
                            g=g32, G=G32, q=x["q"][sl, h].astype(f32), k=x["k"][sl, h].astype(f32)))
            S = S1
    _memo[("kda", kind)] = out
    return out


def ssd_chunks(kind):
    if ("ssd", kind) in _memo:
        return _memo[("ssd", kind)]
    from mamba2_inputs import make_inputs
    from mamba2_oracle import mamba2_oracle
    base, f = SCALED.get(kind, (kind, 1))
    x, _ = make_inputs(128, H=8, G=1, variant=base)
    x = dict(x)
    if f != 1:
        x["x"], x["S0"] = x["x"] * np.float32(f), x["S0"] * np.float32(f)
    bias = x.get("dt_bias")
    bias = np.zeros(8) if bias is None else np.asarray(bias, np.float64)
    out = []
    for h in (0, 7):
        S = x["S0"][h].astype(np.float64)                                    # [P][N]
        A = float(x["A"][h])
        for c in range(2):
            sl = slice(c * 64, c * 64 + 64)
            xs, dt = x["x"][sl, h:h + 1].astype(np.float64), x["dt"][sl, h:h + 1].astype(np.float64)
            B, C = x["B"][sl].astype(np.float64), x["C"][sl].astype(np.float64)
            r = mamba2_oracle(xs, dt, np.array([A]), B, C, S[None], dt_bias=bias[h:h + 1])
            dts = np.logaddexp(0.0, dt[:, 0] + bias[h])
            cum = np.cumsum(dts * A)
            yo = C[:, 0] @ S.T                                               # [l][p] = C_l . S_prev (S [P][N])
            ec = np.exp(cum)
            y = r["O"][:, 0]
            ecd = f32(np.exp(cum[-1]))
            St = S.T.astype(f32)                                             # the kernel's state: S^T [N][P]
            S1 = r["S1"][0]
            out.append(dict(h=h, c=c, St=St, yd=y - yo * ec[:, None], yo=yo, ec=ec.astype(f32), ecd=ecd, dSt=S1.T - St.astype(np.float64) * np.float64(ecd),
                            x=xs[:, 0].astype(f32), w=(dts * np.exp(cum[-1] - cum)).astype(f32), C=C[:, 0].astype(f32), B=B[:, 0].astype(f32),
                            CB=C[:, 0] @ B[:, 0].T))
            S = S1
    _memo[("ssd", kind)] = out
    return out


def dsa_tokens(kind):
    from dsa_indexer_inputs import make_variant
    x = make_variant(kind, 4, 256, 64, 128)
    return [dict(t=t, q=np.asarray(x["q"][t], f16), w=np.asarray(x["w"][t], f16)) for t in range(4)]


def prog(alloc, call):
    return "\n\n@H.prim_func\ndef program(d: H.Tensor, rows: int, width: int, workers=6):\n    H.annotate_layout({d: ROW})\n" + "".join(f"    {l}\n" for l in alloc) + f"    {call}\n"


RT, CT = "H.layout.tile32(zip=2, tile_order=\"row\")", "H.layout.tile32(zip=2, tile_order=\"column\")"
NEW_PROG = {
    "kda_r": prog(['pin = H.alloc_vtcm((64, 128), "float16")', 'b = H.alloc_vtcm((64,), "float32")', 'v = H.alloc_vtcm((64, 128), "float32")',
                   'y = H.alloc_vtcm((64, 128), "float16")', f'H.annotate_layout({{pin: {RT}, b: ROW, v: ROW, y: {CT}}})'], "H.work_run(kda_r, workers, pin, b, v, y)"),
    "kda_o": prog(['a = H.alloc_vtcm((64, 128), "float16")', 'c = H.alloc_vtcm((64, 128), "float16")', 's = H.alloc_vtcm((32,), "float32")',
                   'y = H.alloc_vtcm((64, 128), "float32")', f'H.annotate_layout({{a: {RT}, c: {RT}, s: ROW, y: ROW}})'], "H.work_run(kda_o, workers, a, c, s, y)"),
    "kda_s": prog(['S = H.alloc_vtcm((128, 128), "float32")', 'dd = H.alloc_vtcm((128,), "float32")', 'e = H.alloc_vtcm((128, 128), "float16")',
                   f'H.annotate_layout({{S: ROW, dd: ROW, e: {RT}}})'], "H.work_run(kda_s, workers, S, dd, e)"),
    "row_half": prog(['src = H.alloc_vtcm((128, 128), "float32")', 'dst = H.alloc_vtcm((128, 128), "float16")', 'H.annotate_layout({src: ROW, dst: ROW})'],
                     "H.work_run(row_half, workers, src, dst, rows)"),
    "m_x": prog(['x = H.alloc_vtcm((64, 64), "float32")', 'w = H.alloc_vtcm((64,), "float32")', 'xc = H.alloc_vtcm((64, 64), "float16")',
                 'xw = H.alloc_vtcm((64, 64), "float16")', f'H.annotate_layout({{x: ROW, w: ROW, xc: {CT}, xw: {CT}}})'], "H.work_run(m_x, workers, x, w, xc, xw)"),
    "m_y": prog(['a = H.alloc_vtcm((64, 64), "float16")', 'c = H.alloc_vtcm((64, 64), "float16")', 'e = H.alloc_vtcm((64,), "float32")',
                 'y = H.alloc_vtcm((64, 64), "float32")', f'H.annotate_layout({{a: {RT}, c: {RT}, e: ROW, y: ROW}})'], "H.work_run(m_y, workers, a, c, e, y)"),
    "m_s": prog(['S = H.alloc_vtcm((128, 64), "float32")', 'dd = H.alloc_vtcm((32,), "float32")', 'e = H.alloc_vtcm((128, 64), "float16")',
                 f'H.annotate_layout({{S: ROW, dd: ROW, e: {RT}}})'], "H.work_run(m_s, workers, S, dd, e)"),
    "row_tile16": prog(['src = H.alloc_vtcm((128, 128), "float32")', 'dst = H.alloc_vtcm((128, 128), "float16")', f'H.annotate_layout({{src: ROW, dst: {CT}}})'],
                       "H.work_run(row_tile16, workers, src, dst, rows, width)"),
    "dsa_w": prog(['src = H.alloc_vtcm((64,), "float16")', 'dst = H.alloc_vtcm((32, 64), "float16")', f'H.annotate_layout({{src: ROW, dst: {RT}}})'],
                  "H.work_run(dsa_w, workers, src, dst, 64)"),
}
NEW_PROG["dsa_q"] = prog(['v_raw = H.alloc_vtcm((64, 128), "float16")', 'v_tiles = H.alloc_vtcm((64, 128), "float16")', f'H.annotate_layout({{v_raw: ROW, v_tiles: {RT}}})'],
                         "H.work_run(prepare_v, workers, v_raw, v_tiles, 64, " + RT + ")")
NEW_TYPES = {"dsa_q": [f16, f16], "kda_r": [f16, f32, f32, f16], "kda_o": [f16, f16, f32, f32], "kda_s": [f32, f32, f16], "row_half": [f32, f16], "m_x": [f32, f32, f16, f16],
             "m_y": [f16, f16, f32, f32], "m_s": [f32, f32, f16], "row_tile16": [f32, f16], "dsa_w": [f16, f16]}
NEW_OP = {"dsa_q": "dsa", "kda_r": "kda", "kda_o": "kda", "kda_s": "kda", "row_half": "kda", "m_x": "mamba2", "m_y": "mamba2", "m_s": "mamba2", "row_tile16": "mamba2", "dsa_w": "dsa"}


def new_run(problem, so, c, op=None):
    op = op or NEW_OP[problem]
    limit, worst, bad, calls = LIMIT[op], {}, [], 0
    r = CH.Run(so, CH.al(64, f32), NEW_TYPES[problem])
    b, d = r.b, np.float64
    if op == "dsa":
        for kind in DSA_KINDS:
            for t in dsa_tokens(kind):
                tag = f"{kind} token {t['t']}"
                if problem == "dsa_q":                                     # the q pack: layout_v (rows of q[t] -> activation tiles)
                    b[1][:], b[2][:] = t["q"].reshape(-1), np.nan
                    r.call(0, 0, bad, tag, (1,))
                    calls += 1
                    judge(worst, bad, tag, "y", CH.untile(b[2], 64, 128), t["q"].astype(d), limit)
                    continue
                b[1][:], b[2][:] = t["w"], np.nan
                r.call(0, 0, bad, tag, (1,))
                calls += 1
                judge(worst, bad, tag, "y", CH.untile(b[2], 32, 64)[0], t["w"].astype(d), limit)
        return worst, bad, calls
    if problem == "row_half" and c.get("src") == "ssd":
        kinds, chunks = SSD_KINDS, ssd_chunks
    else:
        kinds, chunks = (KDA_KINDS, kda_chunks) if op == "kda" else (SSD_KINDS, ssd_chunks)
    for kind in kinds:
        for x in chunks(kind):
            tag = f"{kind} head {x['h']} chunk {x['c']}"
            if problem == "kda_r":
                p16 = x["P"].astype(f16)
                b[1][:], b[2][:], b[3][:], b[4][:] = CH.tiles(p16), x["beta"], x["v"].reshape(-1), np.nan
                r.call(0, 0, bad, tag, (1, 2, 3))
                judge(worst, bad, tag, "y", CH.untile(b[4], 64, 128, "column"), x["beta"].astype(d)[:, None] * x["v"].astype(d) - p16.astype(d), limit)
            elif problem == "kda_o":
                a16, c16, s32 = x["oi"].astype(f16), x["oa"].astype(f16), f32(KDA_SCALE)
                b[1][:], b[2][:], b[3][:], b[4][:] = CH.tiles(a16), CH.tiles(c16), s32, np.nan
                r.call(0, 0, bad, tag, (1, 2, 3))
                judge(worst, bad, tag, "y", b[4].reshape(64, 128), a16.astype(d) * d(s32) + c16.astype(d) * d(s32), limit)
            elif problem == "kda_s":
                e16 = x["dS"].astype(f16)
                b[1][:], b[2][:], b[3][:] = x["S"].reshape(-1), x["decay"], CH.tiles(e16)
                r.call(0, 0, bad, tag, (2, 3))
                judge(worst, bad, tag, "S", b[1].reshape(128, 128), x["S"].astype(d) * x["decay"].astype(d) + e16.astype(d), limit)
            elif problem == "row_half":
                src = x["S"] if op == "kda" and c.get("src") != "ssd" else np.concatenate([x["B"], x["B"]])
                b[1][:], b[2][:] = src.reshape(-1), np.nan
                r.call(c["rows"], 0, bad, tag, (1,))
                judge(worst, bad, tag, "y", b[2].reshape(128, 128)[:c["rows"]], src[:c["rows"]].astype(d), limit)
            elif problem == "m_x":
                b[1][:], b[2][:], b[3][:], b[4][:] = x["x"].reshape(-1), x["w"], np.nan, np.nan
                r.call(0, 0, bad, tag, (1, 2))
                judge(worst, bad, tag, "xc", CH.untile(b[3], 64, 64, "column"), x["x"].astype(d), limit)
                judge(worst, bad, tag, "xw", CH.untile(b[4], 64, 64, "column"), x["x"].astype(d) * x["w"].astype(d)[:, None], limit)
            elif problem == "m_y":
                a16, c16 = x["yd"].astype(f16), x["yo"].astype(f16)
                b[1][:], b[2][:], b[3][:], b[4][:] = CH.tiles(a16), CH.tiles(c16), x["ec"], np.nan
                r.call(0, 0, bad, tag, (1, 2, 3))
                judge(worst, bad, tag, "y", b[4].reshape(64, 64), a16.astype(d) + c16.astype(d) * x["ec"].astype(d)[:, None], limit)
            elif problem == "m_s":
                e16 = x["dSt"].astype(f16)
                b[1][:], b[2][:], b[3][:] = x["St"].reshape(-1), x["ecd"], CH.tiles(e16)
                r.call(0, 0, bad, tag, (2, 3))
                judge(worst, bad, tag, "S", b[1].reshape(128, 64), x["St"].astype(d) * d(x["ecd"]) + e16.astype(d), limit)
            else:
                rows, width = c["rows"], c["width"]
                src = np.zeros((128, 128), f32)
                v = x["St"] if width == 64 else x["C"]
                src[:v.shape[0], :v.shape[1]] = v
                b[1][:], b[2][:] = src.reshape(-1), np.nan
                r.call(rows, width, bad, tag, (1,))
                got = CH.untile(b[2], 128, 128, "column")
                judge(worst, bad, tag, "y", got[:rows, :width], src[:rows, :width].astype(d), limit)
            calls += 1
    return worst, bad, calls


def cb_stage_run(so, c):
    """gp_stage on the Mamba2 CB tiles (mamba2_prefill_v2 job_unpack: the FP16 HMX product C B^T of one chunk, 64 x 64 -> FP32 rows), Mamba2 limit"""
    limit, worst, bad, calls = LIMIT["mamba2"], {}, [], 0
    BR, BC = c["params"]["BR"], c["params"]["BC"]
    r = CH.Run(so, CH.al(64, f32), [f16, f32])
    for kind in SSD_KINDS:
        for x in ssd_chunks(kind):
            acc = x["CB"].astype(f16)
            for rows, cols in c["sizes"]:
                tag = f"{kind} head {x['h']} chunk {x['c']} rows {rows} cols {cols}"
                r.b[1][:], r.b[2][:] = CH.tiles(acc), 7.25
                r.call(rows, cols, bad, tag, (1,))
                calls += 1
                judge(worst, bad, tag, "y", r.b[2].reshape(BR, BC)[:rows, :cols], acc[:rows, :cols].astype(np.float64), limit)
    return worst, bad, calls


# ================================================================ 2026-12-21 derive-allops2: blocks with exp / log and reductions / scans over i
NEW2_PROG = {
    "kda_g": prog(['gt = H.alloc_vtcm((64, 128), "float32")', 'H.annotate_layout({gt: ROW})'], "H.work_run(kda_g, workers, gt)"),
    "kda_a": prog(['gt = H.alloc_vtcm((64, 128), "float32")', 'q = H.alloc_vtcm((64, 128), "float32")', 'k = H.alloc_vtcm((64, 128), "float32")',
                   'beta = H.alloc_vtcm((64,), "float32")', 'qg = H.alloc_vtcm((64, 128), "float16")', 'bkg = H.alloc_vtcm((64, 128), "float16")',
                   'kd = H.alloc_vtcm((64, 128), "float16")', f'H.annotate_layout({{gt: ROW, q: ROW, k: ROW, beta: ROW, qg: {RT}, bkg: {RT}, kd: ROW}})'],
                  "H.work_run(kda_a, workers, gt, q, k, beta, qg, bkg, kd)"),
    "kda_l": prog(['gt = H.alloc_vtcm((64, 128), "float32")', 'q = H.alloc_vtcm((64, 128), "float32")', 'k = H.alloc_vtcm((64, 128), "float32")',
                   'beta = H.alloc_vtcm((64,), "float32")', 'lq = H.alloc_vtcm((32, 128), "float16")', 'lk = H.alloc_vtcm((32, 128), "float16")',
                   f'H.annotate_layout({{gt: ROW, q: ROW, k: ROW, beta: ROW, lq: {RT}, lk: {RT}}})'], "H.work_run(kda_l, workers, gt, q, k, beta, lq, lk)"),
    "kda_rk": prog(['gt = H.alloc_vtcm((64, 128), "float32")', 'k = H.alloc_vtcm((64, 128), "float32")', 'rk = H.alloc_vtcm((32, 128), "float16")',
                    'H.annotate_layout({gt: ROW, k: ROW, rk: ROW})'], "H.work_run(kda_rk, workers, gt, k, rk)"),
    "m_prep": "\n\n@H.prim_func\ndef program(d: H.Tensor, rows: int, width: int, hp=32, workers=6):\n    H.annotate_layout({d: ROW})\n"
              '    raw = H.alloc_vtcm((64, hp), "float32")\n    hv = H.alloc_vtcm((2, hp), "float32")\n    dts = H.alloc_vtcm((64, hp), "float32")\n'
              "    H.annotate_layout({raw: ROW, hv: ROW, dts: ROW})\n    H.work_run(m_prep, workers, raw, hv, dts, hp)\n",
    "csm_max": "\n\n@H.prim_func\ndef program(d: H.Tensor, nw: int, width: int, workers=6):\n    H.annotate_layout({d: ROW})\n"
               '    pmax = H.alloc_vtcm((6, 64), "float16")\n    maxima = H.alloc_vtcm((64,), "float32")\n    mrow = H.alloc_vtcm((64,), "float16")\n'
               '    sums = H.alloc_vtcm((64,), "float32")\n    fac = H.alloc_vtcm((64,), "float16")\n'
               "    H.annotate_layout({pmax: ROW, maxima: ROW, mrow: ROW, sums: ROW, fac: ROW})\n    H.work_run(csm_max, workers, pmax, maxima, mrow, sums, fac, nw)\n",
    "csm_sum": "\n\n@H.prim_func\ndef program(d: H.Tensor, nw: int, width: int, workers=6):\n    H.annotate_layout({d: ROW})\n"
               '    psum = H.alloc_vtcm((6, 64), "float32")\n    sums = H.alloc_vtcm((64,), "float32")\n'
               "    H.annotate_layout({psum: ROW, sums: ROW})\n    H.work_run(csm_sum, workers, psum, sums, nw)\n",
}
NEW2_TYPES = {"kda_g": [f32], "kda_a": [f32, f32, f32, f32, f16, f16, f16], "kda_l": [f32, f32, f32, f32, f16, f16], "kda_rk": [f32, f32, f16],
              "m_prep": [f32, f32, f32], "csm_max": [f16, f32, f16, f32, f16], "csm_sum": [f32, f32]}
NEW2_OP = {"kda_g": "kda", "kda_a": "kda", "kda_l": "kda", "kda_rk": "kda", "m_prep": "mamba2", "csm_max": "fa", "csm_sum": "fa"}
SSD_PREP_HEADS = {32: 24, 64: 48, 96: 80}                             # hp -> heads (valid columns; the rest kept 0 by the caller, as the kernel)


def new2_run(problem, so, c):
    op = NEW2_OP[problem]
    limit, worst, bad, calls = LIMIT[op], {}, [], 0
    r = CH.Run(so, CH.al(64, f32), NEW2_TYPES[problem])
    b, d = r.b, np.float64
    if op == "kda":
        for kind in KDA_KINDS:
            for x in kda_chunks(kind):
                tag = f"{kind} head {x['h']} chunk {x['c']}"
                G = x["G"].astype(d)
                ex = lambda a: np.exp(np.maximum(a, -20.0))
                if problem == "kda_g":
                    b[1][:] = x["g"].reshape(-1)
                    r.call(0, 0, bad, tag, ())
                    judge(worst, bad, tag, "G", b[1].reshape(64, 128), np.cumsum(x["g"].astype(d), 0), limit)
                elif problem == "kda_a":
                    b[1][:], b[2][:], b[3][:], b[4][:] = x["G"].reshape(-1), x["q"].reshape(-1), x["k"].reshape(-1), x["beta"]
                    b[5][:], b[6][:], b[7][:] = np.nan, np.nan, np.nan
                    r.call(0, 0, bad, tag, (1, 2, 3, 4))
                    eg = ex(G)
                    judge(worst, bad, tag, "qg", CH.untile(b[5], 64, 128), x["q"].astype(d) * eg, limit)
                    judge(worst, bad, tag, "bkg", CH.untile(b[6], 64, 128), x["beta"].astype(d)[:, None] * (x["k"].astype(d) * eg), limit)
                    judge(worst, bad, tag, "kd", b[7].reshape(64, 128), x["k"].astype(d) * ex(G[63][None] - G), limit)
                elif problem == "kda_l":
                    b[1][:], b[2][:], b[3][:], b[4][:] = x["G"].reshape(-1), x["q"].reshape(-1), x["k"].reshape(-1), x["beta"]
                    b[5][:], b[6][:] = np.nan, np.nan
                    r.call(0, 0, bad, tag, (1, 2, 3, 4))
                    f = ex(G[32:] - G[32][None])
                    judge(worst, bad, tag, "lq", CH.untile(b[5], 32, 128), x["q"].astype(d)[32:] * f, limit)
                    judge(worst, bad, tag, "lk", CH.untile(b[6], 32, 128), x["beta"].astype(d)[32:, None] * (x["k"].astype(d)[32:] * f), limit)
                else:
                    b[1][:], b[2][:], b[3][:] = x["G"].reshape(-1), x["k"].reshape(-1), np.nan
                    r.call(0, 0, bad, tag, (1, 2))
                    judge(worst, bad, tag, "rk", b[3].reshape(32, 128), x["k"].astype(d)[:32] * ex(G[32][None] - G[:32]), limit)
                calls += 1
        return worst, bad, calls
    if problem == "m_prep":
        from mamba2_inputs import make_inputs
        hp = c["params"]["hp"]
        heads = SSD_PREP_HEADS[hp]
        for kind in SSD_KINDS:
            base, fct = SCALED.get(kind, (kind, 1))
            x, _ = make_inputs(128, H=heads, G=1, variant=base)
            bias = x.get("dt_bias")
            bias = np.zeros(heads, f32) if bias is None else np.asarray(bias, f32)
            A = np.asarray(x["A"], f32)
            for c0 in (0, 64):
                tag = f"{kind} heads {heads} chunk {c0 // 64}"
                raw = np.zeros((64, hp), f32)
                raw[:, :heads] = x["dt"][c0:c0 + 64]
                hv = np.zeros((2, hp), f32)
                hv[0, :heads], hv[1, :heads] = A, bias
                b[1][:], b[2][:], b[3][:] = raw.reshape(-1), hv.reshape(-1), np.nan
                r.call(0, 0, bad, tag, (2,))
                calls += 1
                v = raw.astype(d) + hv[1].astype(d)[None]
                dts = np.where(v > 20, v, np.log1p(np.exp(np.minimum(v, 700))))
                judge(worst, bad, tag, "dts", b[3].reshape(64, hp)[:, :heads], dts[:, :heads], limit)
                judge(worst, bad, tag, "cum", b[1].reshape(64, hp)[:, :heads], np.cumsum(dts * hv[0].astype(d)[None], 0)[:, :heads], limit)
        return worst, bad, calls
    nw = c["nw"]
    for sh in FAD_SHAPES:
        for kind in FAD_KINDS:
            blocks, G, _, _ = fad_blocks(sh, kind)
            m, l = np.full(64, -1e4), np.zeros(64)
            for bi, blk in enumerate(blocks):
                kv = blk["kv"]
                x = blk["scores"].astype(d)[:G, :kv]
                mm = blk["mask"][0, :kv].astype(d)
                s = np.maximum(np.where(mm > -16, x + np.where(mm > -16, mm, 0) * L2E, -np.inf), LOWEST)
                nch = -(-kv // 64)
                per = -(-nch // nw)
                pm, ps = np.full((6, 64), LOWEST), np.zeros((6, 64))
                for t in range(nw):
                    i0, i1 = min(t * per, nch), min((t + 1) * per, nch)
                    if i0 < i1:
                        pm[t, :G] = s[:, i0 * 64:min(i1 * 64, kv)].max(1)
                pm16 = pm.astype(f16)
                tag = f"{kind} G {G} block {bi} nw {nw}"
                if problem == "csm_max":
                    b[1][:], b[2][:], b[3][:], b[4][:], b[5][:] = pm16.reshape(-1), m.astype(f32), np.nan, l.astype(f32), np.nan
                    m32, l32 = m.astype(f32).astype(d), l.astype(f32).astype(d)
                    r.call(nw, 0, bad, tag, (1,))
                    rm = pm16[:nw].astype(d).max(0)
                    mrow = np.maximum(rm, m32.astype(f16).astype(d))
                    mc = np.maximum(m32, rm)
                    fac = np.exp2((m32 - mc).astype(f16).astype(d))
                    judge(worst, bad, tag, "mrow", b[3][:G], mrow[:G], limit)
                    judge(worst, bad, tag, "m", b[2][:G], mc[:G], limit)
                    judge(worst, bad, tag, "f", b[5][:G], fac[:G], limit)
                    judge(worst, bad, tag, "l", b[4][:G], (l32 * fac.astype(f16).astype(d))[:G], limit)
                    m, l = mc, l32 * fac.astype(f16).astype(d)
                    p = np.exp2(s - m[:G, None])
                    for t in range(nw):
                        i0, i1 = min(t * per, nch), min((t + 1) * per, nch)
                        if i0 < i1:
                            ps[t, :G] = p[:, i0 * 64:min(i1 * 64, kv)].sum(1)
                    l = l + ps[:nw].sum(0)
                else:
                    p = np.exp2(s - np.maximum(m[:G], s.max(1))[:, None])
                    for t in range(nw):
                        i0, i1 = min(t * per, nch), min((t + 1) * per, nch)
                        if i0 < i1:
                            ps[t, :G] = p[:, i0 * 64:min(i1 * 64, kv)].sum(1)
                    ps32 = ps.astype(f32)
                    l32 = (l + bi).astype(f32)
                    b[1][:], b[2][:] = ps32.reshape(-1), l32
                    r.call(nw, 0, bad, tag, (1,))
                    judge(worst, bad, tag, "l", b[2][:G], l32.astype(d)[:G] + ps32[:nw].astype(d).sum(0)[:G], limit)
                calls += 1
    return worst, bad, calls


# ================================================================ registry
CASES = {
    "fad_max": [dict(shape=s, params=dict(BC=s["BC"])) for s in FAD_SHAPES] + [dict(shape=FAD_SHAPES[0], params=dict(BC=512, absent=1), absent=1)],
    "fad_exp": [dict(shape=s, params=dict(BC=s["BC"])) for s in FAD_SHAPES],
    "fad_norm": [dict(shape=s, params={}) for s in FAD_SHAPES],
}
PROGRAM = {"fad_max": fad_program, "fad_exp": fad_program, "fad_norm": fad_program}
RUN = {"fad_max": lambda so, c: fad_run("fad_max", so, c), "fad_exp": lambda so, c: fad_run("fad_exp", so, c), "fad_norm": lambda so, c: fad_run("fad_norm", so, c)}
OPERATOR = {"fad_max": "fa", "fad_exp": "fa", "fad_norm": "fa"}
CASES["gp_act"] = [dict(params=dict(K=K, workers=w)) for K in (2048, 9728) for w in (1, 6)]
CASES["gp_stage"] = [dict(params=dict(BR=480, BC=128, workers=w), K=2048, sizes=[(480, 128), (37, 96), (1, 32), (64, 128)]) for w in (1, 6)]
CASES["gd_dot"] = [dict(params=dict(padded_k=pk, workers=w), K=ks) for pk, ks in ((2048, (2048,)), (9728, (9728,)), (1024, (1000,))) for w in (1, 6)]
for _k in ("gp_act", "gp_stage", "gd_dot"):
    PROGRAM[_k] = gemm_program
    RUN[_k] = (lambda k: lambda so, c: gemm_run(k, so, c))(_k)
    OPERATOR[_k] = "gemm"
for _k in NEW_PROG:
    CASES[_k] = [dict(params=dict(workers=w)) for w in (1, 6)]
    PROGRAM[_k] = (lambda k: lambda problem, text: text + NEW_PROG[k])(_k)
    RUN[_k] = (lambda k: lambda so, c: new_run(k, so, c))(_k)
    OPERATOR[_k] = NEW_OP[_k]
CASES["row_half"] = [dict(params=dict(workers=w), rows=rw, src=sc) for w in (1, 6) for rw, sc in ((128, "kda"), (37, "kda"))]
# 2026-12-21 derive-allops2: a block shared by two operators is judged per operator, with that operator's inputs and NMSE limit.  Key "<block>@<operator>":
# the same rendered source, the cases of that operator (audit note 2 of dev-derive-allops-20261221: Mamba2 row_half / gp_stage at the Mamba2 limit 2e-7)
CASES["row_half@mamba2"] = [dict(params=dict(workers=w), rows=64, src="ssd") for w in (1, 6)]
PROGRAM["row_half@mamba2"], RUN["row_half@mamba2"], OPERATOR["row_half@mamba2"] = PROGRAM["row_half"], (lambda so, c: new_run("row_half", so, c, op="mamba2")), "mamba2"
CASES["gp_stage@mamba2"] = [dict(params=dict(BR=64, BC=64, workers=w), sizes=[(64, 64)]) for w in (1, 6)]
PROGRAM["gp_stage@mamba2"], RUN["gp_stage@mamba2"], OPERATOR["gp_stage@mamba2"] = (lambda problem, text: gemm_program("gp_stage", text)), (lambda so, c: cb_stage_run(so, c)), "mamba2"
CASES["row_tile16"] = [dict(params=dict(workers=w), rows=rw, width=wd) for w in (1, 6) for rw, wd in ((128, 64), (64, 128))]
for _k in NEW2_PROG:
    CASES[_k] = [dict(params=dict(workers=w)) for w in (1, 6)]
    PROGRAM[_k] = (lambda k: lambda problem, text: text + NEW2_PROG[k])(_k)
    RUN[_k] = (lambda k: lambda so, c: new2_run(k, so, c))(_k)
    OPERATOR[_k] = NEW2_OP[_k]
CASES["m_prep"] = [dict(params=dict(workers=w, hp=hp)) for w in (1, 6) for hp in (32, 64, 96)]
CASES["csm_max"] = [dict(params=dict(workers=w), nw=nw) for w in (1, 6) for nw in (6, 3)]
CASES["csm_sum"] = [dict(params=dict(workers=w), nw=nw) for w in (1, 6) for nw in (6, 3)]
for _k in GDD_PROG:
    CASES[_k] = [dict(shape=s, params=dict(workers=w)) for s in GDD_SHAPES for w in (1, 6)]
    PROGRAM[_k] = gdd_program
    RUN[_k] = (lambda k: lambda so, c: gdd_run(k, so, c))(_k)
    OPERATOR[_k] = "gdn_decode"



# ---- transposes as layout maps (tw_derive transpose.py): a pure move of bits, judged EXACT (every element bit-equal to the transposed source, every
# place not covered left untouched).  Inputs: every finite bit pattern of the width at random plus -0, +-inf and subnormals (a move must not touch them).
TR_PROG = {
    "tr_kn": lambda c: ("\n\n@H.prim_func\ndef program(d: H.Tensor, rows: int, width: int, KV=256, workers=6):\n    H.annotate_layout({d: ROW})\n"
                        '    k_raw = H.alloc_vtcm((KV, 128), "float16")\n    k_t = H.alloc_vtcm((128, KV), "float16")\n'
                        f"    H.annotate_layout({{k_raw: ROW, k_t: {RT if c['order'] == 'row' else CT}}})\n    H.work_run(tr_kn, workers, k_raw, k_t, rows)\n"),
    "tr_rr16": lambda c: ("\n\n@H.prim_func\ndef program(d: H.Tensor, rows: int, width: int, R=64, C=128, workers=6):\n    H.annotate_layout({d: ROW})\n"
                          '    src = H.alloc_vtcm((R, C), "float16")\n    dst = H.alloc_vtcm((C, R), "float16")\n'
                          "    H.annotate_layout({src: ROW, dst: ROW})\n    H.work_run(tr_rr16, workers, src, dst, C, R)\n"),
    "tr_rr32": lambda c: ("\n\n@H.prim_func\ndef program(d: H.Tensor, rows: int, width: int, R=64, C=128, workers=6):\n    H.annotate_layout({d: ROW})\n"
                          '    src = H.alloc_vtcm((R, C), "float32")\n    dst = H.alloc_vtcm((C, R), "float32")\n'
                          "    H.annotate_layout({src: ROW, dst: ROW})\n    H.work_run(tr_rr32, workers, src, dst, C, R)\n"),
}
TR_OP = {"tr_kn": "fa", "tr_rr16": "kda", "tr_rr32": "mamba2"}


def tr_bits(g, shape, ty):
    u = np.uint16 if ty == f16 else np.uint32
    x = g.integers(0, np.iinfo(u).max, size=shape, dtype=np.uint64).astype(u).view(ty)
    x = np.where(np.isfinite(x), x, ty(1.5))
    flat = x.reshape(-1)
    flat[:4] = [ty(-0.0), ty(np.inf), ty(-np.inf), np.finfo(ty).smallest_subnormal]
    return x


def tr_run(problem, so, c):
    worst, bad, calls = {}, [], 0
    g = np.random.default_rng(20261221)
    if problem == "tr_kn":
        KV = c["params"]["KV"]
        r = CH.Run(so, CH.al(64, f32), [f16, f16])
        b = r.b
        for kv in sorted({KV, KV - 32, 32, 96} & set(range(32, KV + 1, 32))):
            x = tr_bits(g, (KV, 128), f16)
            b[1][:], b[2][:] = x.reshape(-1), np.nan
            tag = f"kv_rows {kv} of {KV} order {c['order']}"
            r.call(kv, 0, bad, tag, (1,))
            got = CH.untile(b[2].copy(), 128, KV, c["order"])
            if got[:, :kv].tobytes() != np.ascontiguousarray(x[:kv].T).tobytes():
                bad.append(f"{tag}: not the exact transpose")
            if not np.isnan(got[:, kv:]).all():
                bad.append(f"{tag}: columns beyond kv_rows written")
            worst["exact"] = max(worst.get("exact", 0.), 0. if not bad else np.inf)
            calls += 1
        return worst, bad, calls
    R, C = c["params"]["R"], c["params"]["C"]
    ty = f16 if problem == "tr_rr16" else f32
    r = CH.Run(so, CH.al(64, f32), [ty, ty])
    b = r.b
    for rep in range(3):
        x = tr_bits(g, (R, C), ty)
        b[1][:], b[2][:] = x.reshape(-1), np.nan
        tag = f"R {R} C {C} rep {rep}"
        r.call(0, 0, bad, tag, (1,))
        if b[2].reshape(C, R).tobytes() != np.ascontiguousarray(x.T).tobytes():
            bad.append(f"{tag}: not the exact transpose")
        worst["exact"] = max(worst.get("exact", 0.), 0. if not bad else np.inf)
        calls += 1
    return worst, bad, calls


CASES["tr_kn"] = [dict(params=dict(KV=kv, workers=w), order=o) for kv in (256, 512) for w in (1, 6) for o in ("row", "column")]
CASES["tr_rr16"] = [dict(params=dict(R=rr, C=cc, workers=w)) for rr, cc in ((32, 128), (64, 128), (128, 64)) for w in (1, 6)]
CASES["tr_rr32"] = [dict(params=dict(R=rr, C=cc, workers=w)) for rr, cc in ((128, 128), (64, 128), (128, 64)) for w in (1, 6)]
for _k in TR_PROG:
    PROGRAM[_k] = (lambda k: lambda problem, text: text + TR_PROG[k](CASES_NOW[0]))(_k)
    RUN[_k] = (lambda k: lambda so, c: tr_run(k, so, c))(_k)
    OPERATOR[_k] = TR_OP[_k]
CASES_NOW = [None]

def one(problem, text, k):
    c = CASES[problem][k]
    CASES_NOW[0] = c                           # programs that depend on the case beyond its compile parameters (tr_kn: the tile order)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        try:
            f = CH.compile_source(CH.HEAD + PROGRAM[problem](problem, text), c["params"], d, (64,))
        except Exception as x:
            return {}, [f"HexTile: {type(x).__name__}: {str(x)[-300:]}"], 0
        q = subprocess.run(["gcc", "-O2", "-march=native", "-ffp-contract=off", "-w", "-shared", "-fPIC", f"-I{HERE}/host", f'-DGENERATED="{f}"', "-o", d / "k.so",
                            HERE / "host/run.c", "-lm"], capture_output=True, text=True)
        if q.returncode:
            return {}, ["gcc: " + q.stderr[:600]], 0
        return RUN[problem](d / "k.so", c)


def check(problem, text):
    r = dict(ok=True, calls=0, nmse={}, bad=[], limit=LIMIT[OPERATOR[problem]])
    for k in range(len(CASES[problem])):
        w, bad, calls = one(problem, text, k)
        r["calls"] += calls
        r["bad"] += [f"case {k}: {b}" for b in bad[:3]]
        r["ok"] &= not bad and calls > 0
        r["nmse"] = {x: max(w.get(x, 0), r["nmse"].get(x, 0)) for x in {*w, *r["nmse"]}}
    return r


# ---- 2026-12-21 derive-allops3: GDN prefill blocks (check_gdn3.py), judged with the GDN prefill limit on normal + stress kinds
import check_gdn3 as _G3  # noqa: E402
_tr3_prog, _tr3_run = _G3.register(CASES, PROGRAM, RUN, OPERATOR, judge, LIMIT["gdn_prefill"], tr_bits)
PROGRAM["tr_rt16"], RUN["tr_rt16"], OPERATOR["tr_rt16"] = (lambda problem, text: text + _tr3_prog(CASES_NOW[0])), _tr3_run, "gdn_prefill"
PROGRAM["kda_ct"] = lambda problem, text: text + _G3.cp_prog("kda_ct", CASES_NOW[0])
PROGRAM["kda_vr"] = lambda problem, text: text + _G3.cp_prog("kda_vr", CASES_NOW[0])

# ---- 2026-12-22 qwen35-ops-a: Qwen3.5-0.8B small-operator blocks (check_qwen.py), float32, ggml limit 1e-7, normal + stress kinds
import check_qwen as _QW  # noqa: E402
_QW.register(CASES, PROGRAM, RUN, OPERATOR, LIMIT, judge)


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1], Path(sys.argv[2]).read_text()), indent=1))
