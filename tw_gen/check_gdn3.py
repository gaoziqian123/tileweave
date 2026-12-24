"""Host check of the GDN prefill blocks of derive-allops3 (2026-12-21): gdn_o5, gdn_s6, gdn_d4, gdn_sp, gdn_pk, tr_rt16.  Registered into check_ops
(CASES / PROGRAM / RUN / OPERATOR) by the import at the end of check_ops.py; same machinery (HexTile -> C -> gcc, host/run.c: guards, races between workers,
inputs unchanged) and the same pass rule (ggml NMSE of the operator, LIMIT["gdn_prefill"] = 5e-3, no NaN, Inf places equal).

Block operands: the chunk-64 FP16/FP32 path of the kernel (ops_ref.gdn_prefill_emulate, copied below with the operands of every chunk captured) on
  normal kinds: ops_ref KINDS["gdn_prefill"] (small + a..f x z/n, the core correctness tables), T = 128, HK = 16, HV = 32, value heads 0 and 31;
  stress kinds: gdn-stress tool/stress.py KINDS (14: strong / mixed / overflowing decay, long accumulation, large magnitudes, switching).
Every reference is float64 NumPy from the block's EQUATIONS on the float16 / float32 operands the block receives (not from the generated code).
Transposes (tr_rt16) are judged exact (bit-equal, places not covered untouched), as the transposes of check_ops."""
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

import check_host as CH
import ops_ref as R

f16, f32, d64 = np.float16, np.float32, np.float64
STRESS_TOOL = Path(__file__).resolve().parent / "ref"            # gdn_stress.py: the stress input kinds of GDN prefill
NORMAL = R.KINDS["gdn_prefill"]
SHAPE = dict(T=128, HK=16, HV=32)
HEADS = (0, 31)
SCALE = 0.08838834764831845
_memo = {}


def stress_kinds():
    if str(STRESS_TOOL) not in sys.path:
        sys.path.append(str(STRESS_TOOL))
    import gdn_stress as S
    return S


def kinds():
    return [("normal", k) for k in NORMAL] + [("stress", k) for k in stress_kinds().KINDS]


def inputs(src, kind):
    if src == "normal":
        return R.gdn_prefill_inputs(SHAPE, kind)
    return stress_kinds().inputs(SHAPE["T"], kind)


def chunks(src, kind):
    """per (value head, chunk): the operands of the blocks, as the kernel holds them (ops_ref.gdn_prefill_emulate, the same arithmetic)"""
    if (src, kind) in _memo:
        return _memo[src, kind]
    cache = Path(os.environ.get("TW_GDN3_CACHE", tempfile.gettempdir())) / f"tw-gdn3-v2-{src}-{kind}.pkl"     # deterministic operands, shared by the processes
    if cache.exists():
        _memo[src, kind] = pickle.loads(cache.read_bytes())
        return _memo[src, kind]
    a = inputs(src, kind)
    f = R.f16
    HV = a['V'].shape[1]
    hk = np.arange(HV) % a['Q'].shape[1]
    q, k, v = a['Q'].astype(f32), a['K'].astype(f32), a['V'].astype(f32)
    G, B = a['gates'].astype(f32), a['betas'].astype(f32)
    T = v.shape[0]
    St = a['S0'].astype(f32).transpose(0, 2, 1).copy()
    l2e = f32(np.frombuffer(np.uint16(15813).tobytes(), np.float16)[0])
    tri_s = np.tril(np.ones((64, 64), bool), -1)
    out = []
    with np.errstate(over='ignore', invalid='ignore'):
        for c in range(0, T, 64):
            g = G[c:c + 64].T
            beta = B[c:c + 64].T
            scan = np.cumsum(g, axis=1, dtype=f32)
            gamma = f(scan)
            lam = np.exp(np.clip(scan, -20.0, 0.0)).astype(f32)
            lamh = f(lam)
            kraw = k[c:c + 64, hk].transpose(1, 0, 2)
            qraw = q[c:c + 64, hk].transpose(1, 0, 2)
            kc, qc = f(kraw), f(qraw)
            vc = v[c:c + 64].transpose(1, 0, 2)
            kp, qp = f(kc * lamh[:, :, None]), f(qc * lamh[:, :, None])
            st16 = f(St)
            kk = f(kc @ kc.transpose(0, 2, 1))
            vi = f(kp @ st16)
            qk = f(qc @ kc.transpose(0, 2, 1))
            oi = f(qp @ st16)
            diff = np.clip(f(gamma[:, :, None] - gamma[:, None, :]), -20.0, 0.0)
            ev = f(np.exp2(f(diff * l2e)))
            decay_a = np.where(tri_s, ev, 0).astype(f32) + np.eye(64, dtype=f32)
            L = f(f(kk * (decay_a - np.eye(64, dtype=f32))) * f(beta)[:, :, None])
            Tinv = np.zeros((HV, 64, 64), f32)
            for blk in (0, 32):
                for t in range(32):
                    acc = np.zeros((HV, 32), f32)
                    for z in range(t):
                        acc = f(acc - f(L[:, blk + t, blk + z][:, None] * Tinv[:, blk + z, blk:blk + 32]))
                    acc[:, t], acc[:, t + 1:] = 1.0, 0.0
                    Tinv[:, blk + t, blk:blk + 32] = acc
            prod = f(L[:, 32:, :32] @ Tinv[:, :32, :32])
            Tinv[:, 32:, :32] = f(f(-Tinv[:, 32:, 32:]) @ prod)
            prime = f((vc - vi) * beta[:, :, None])
            aa = f(qk * decay_a)
            delta = f(Tinv @ prime)
            dl = decay_a[:, 63, :]
            su = f(kc.transpose(0, 2, 1) @ f(delta * dl[:, :, None]))
            oa = f(aa @ delta)
            for h in HEADS:
                out.append(dict(h=h, c=c // 64, St=St[h].copy(), lam=lam[h].astype(f32), su=su[h].astype(f16), oi=oi[h].astype(f16), oa=oa[h].astype(f16),
                                delta=delta[h].astype(f16), dl=dl[h].astype(f16), k=kraw[h].astype(f32), q=qraw[h].astype(f32), lamh=lamh[h].astype(f16), gamma=gamma[h].astype(f16), g=g[h].astype(f32), beta=beta[h].astype(f32),
                                S0=a['S0'][h].astype(f32)))
            St = (St * lam[:, 63][:, None, None] + su).astype(f32)
    _memo[src, kind] = out
    tmp = cache.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(pickle.dumps(out))
    os.replace(tmp, cache)
    return out


RT, CT = 'H.layout.tile32(zip=2, tile_order="row")', 'H.layout.tile32(zip=2, tile_order="column")'


def prog(alloc, call):
    return "\n\n@H.prim_func\ndef program(d: H.Tensor, rows: int, width: int, workers=6):\n    H.annotate_layout({d: ROW})\n" + "".join(f"    {l}\n" for l in alloc) + f"    {call}\n"


PROG = {
    "gdn_o5": prog(['oi = H.alloc_vtcm((64, 128), "float16")', 'oa = H.alloc_vtcm((64, 128), "float16")', 'out = H.alloc_vtcm((64, 128), "float32")',
                    f'H.annotate_layout({{oi: {RT}, oa: {RT}, out: ROW}})'], "H.work_run(gdn_o5, workers, oi, oa, out)"),
    "gdn_s6": prog(['sr = H.alloc_vtcm((32, 128), "float32")', 'lam = H.alloc_vtcm((64,), "float32")', 'su = H.alloc_vtcm((32, 128), "float16")',
                    'h = H.alloc_vtcm((32, 128), "float16")', f'H.annotate_layout({{sr: ROW, lam: ROW, su: {RT}, h: ROW}})'], "H.work_run(gdn_s6, workers, sr, lam, su, h)"),
    "gdn_d4": prog(['delta = H.alloc_vtcm((64, 64), "float16")', 'dl = H.alloc_vtcm((64,), "float16")', 'h = H.alloc_vtcm((64, 64), "float16")',
                    f'H.annotate_layout({{delta: {RT}, dl: ROW, h: ROW}})'], "H.work_run(gdn_d4, workers, delta, dl, h)"),
    "gdn_sp": prog(['raw = H.alloc_vtcm((32, 128), "float32")', 'sr = H.alloc_vtcm((32, 128), "float32")', 'h = H.alloc_vtcm((32, 128), "float16")',
                    'H.annotate_layout({raw: ROW, sr: ROW, h: ROW})'], "H.work_run(gdn_sp, workers, raw, sr, h)"),
    "gdn_pk": prog(['src = H.alloc_vtcm((64, 128), "float32")', 'tiles = H.alloc_vtcm((64, 128), "float16")', 'scaled = H.alloc_vtcm((64, 128), "float16")',
                    'rows16 = H.alloc_vtcm((64, 128), "float16")', 'lamh = H.alloc_vtcm((64,), "float16")', 'ctiles = H.alloc_vtcm((64, 128), "float16")',
                    f'H.annotate_layout({{src: ROW, tiles: {RT}, scaled: {RT}, rows16: ROW, lamh: ROW, ctiles: {CT}}})'],
                   "H.work_run(gdn_pk, workers, src, tiles, scaled, rows16, lamh, ctiles)"),
    "gdn_dc": prog(['gamma = H.alloc_vtcm((64,), "float16")', 'decay = H.alloc_vtcm((64, 64), "float16")', 'H.annotate_layout({gamma: ROW, decay: ROW})'],
                   "H.work_run(gdn_dc, workers, gamma, decay)"),
    "gdn_pq": prog(['src = H.alloc_vtcm((64, 128), "float32")', 'tiles = H.alloc_vtcm((64, 128), "float16")', 'scaled = H.alloc_vtcm((64, 128), "float16")',
                    'lamh = H.alloc_vtcm((64,), "float16")', f'H.annotate_layout({{src: ROW, tiles: {RT}, scaled: {RT}, lamh: ROW}})'],
                   "H.work_run(gdn_pq, workers, src, tiles, scaled, lamh)"),
}
TYPES = {"gdn_o5": [f16, f16, f32], "gdn_s6": [f32, f32, f16, f16], "gdn_d4": [f16, f16, f16], "gdn_sp": [f32, f32, f16], "gdn_pk": [f32, f16, f16, f16, f16, f16], "gdn_pq": [f32, f16, f16, f16], "gdn_dc": [f16, f16]}


def run(problem, so, c, judge, limit):
    worst, bad, calls = {}, [], 0
    r = CH.Run(so, CH.al(64, f32), TYPES[problem])
    b = r.b
    for src, kind in kinds():
        for x in chunks(src, kind):
            tag = f"{src} {kind} head {x['h']} chunk {x['c']}"
            if problem == "gdn_o5":
                b[1][:], b[2][:], b[3][:] = CH.tiles(x["oi"]), CH.tiles(x["oa"]), np.nan
                r.call(0, 0, bad, tag, (1, 2))
                judge(worst, bad, tag, "y", b[3].reshape(64, 128), (x["oi"].astype(d64) + x["oa"].astype(d64)) * SCALE, limit)
                calls += 1
            elif problem == "gdn_s6":
                for rb in range(4):
                    sl = slice(rb * 32, rb * 32 + 32)
                    S, e = x["St"][sl], x["su"][sl]
                    b[1][:], b[2][:], b[3][:], b[4][:] = S.reshape(-1), x["lam"], CH.tiles(e), np.nan
                    r.call(0, 0, bad, f"{tag} rows {rb * 32}", (2, 3))
                    want = S.astype(d64) * d64(x["lam"][63]) + e.astype(d64)
                    judge(worst, bad, tag, "S", b[1].reshape(32, 128), want, limit)
                    judge(worst, bad, tag, "h", b[4].reshape(32, 128), want, limit)
                    calls += 1
            elif problem == "gdn_d4":
                for xh in range(2):
                    dd = np.ascontiguousarray(x["delta"][:, xh * 64:xh * 64 + 64])
                    b[1][:], b[2][:], b[3][:] = CH.tiles(dd), x["dl"], np.nan
                    r.call(0, 0, bad, f"{tag} cols {xh * 64}", (1, 2))
                    dl = x["dl"].astype(d64)[:, None]
                    judge(worst, bad, tag, "y", b[3].reshape(64, 64), np.where(dl > 0, dd.astype(d64) * dl, 0.0), limit)
                    if (b[3].reshape(64, 64)[np.broadcast_to(dl == 0, (64, 64))].view(np.uint16) != 0).any():
                        bad.append(f"{tag}: a zero decay did not give +0")
                    calls += 1
            elif problem == "gdn_sp":
                for yo in range(4):
                    raw = x["S0"][yo * 32:yo * 32 + 32]
                    b[1][:], b[2][:], b[3][:] = raw.reshape(-1), np.nan, np.nan
                    r.call(0, 0, bad, f"{tag} rows {yo * 32}", (1,))
                    if b[2].tobytes() != raw.tobytes():
                        bad.append(f"{tag}: float32 copy not exact")
                    judge(worst, bad, tag, "h", b[3].reshape(32, 128), raw.astype(d64), limit)
                    calls += 1
            elif problem == "gdn_dc":
                b[1][:], b[2][:] = x["gamma"], np.nan
                r.call(0, 0, bad, tag, (1,))
                gm = x["gamma"].astype(d64)
                e = np.exp2(np.clip((gm[:, None] - gm[None, :]) * 1.4423828125, -28.859375, 0.0))
                ii, jj = np.indices((64, 64))
                judge(worst, bad, tag, "decay", b[2].reshape(64, 64), np.where(jj < ii, e, np.where(jj == ii, 1.0, 0.0)), limit)
                if (b[2].reshape(64, 64)[jj > ii].view(np.uint16) != 0).any():
                    bad.append(f"{tag}: above the diagonal not +0")
                calls += 1
            elif problem == "gdn_pq":
                for which in ("k", "q"):
                    xs = x[which]
                    b[1][:], b[2][:], b[3][:], b[4][:] = xs.reshape(-1), np.nan, np.nan, x["lamh"]
                    r.call(0, 0, bad, f"{tag} {which}", (1, 4))
                    w = xs.astype(d64)
                    judge(worst, bad, tag, "tiles", CH.untile(b[2], 64, 128), w, limit)
                    judge(worst, bad, tag, "scaled", CH.untile(b[3], 64, 128), w * x["lamh"].astype(d64)[:, None], limit)
                    calls += 1
            else:
                for which in ("k", "q"):
                    xs = x[which]
                    b[1][:], b[2][:], b[3][:], b[4][:], b[5][:], b[6][:] = xs.reshape(-1), np.nan, np.nan, np.nan, x["lamh"], np.nan
                    r.call(0, 0, bad, f"{tag} {which}", (1, 5))
                    w = xs.astype(d64)
                    judge(worst, bad, tag, "tiles", CH.untile(b[2], 64, 128), w, limit)
                    judge(worst, bad, tag, "scaled", CH.untile(b[3], 64, 128), w * x["lamh"].astype(d64)[:, None], limit)
                    judge(worst, bad, tag, "rows16", b[4].reshape(64, 128), w, limit)
                    judge(worst, bad, tag, "ctiles", CH.untile(b[6], 64, 128, "column"), w, limit)
                    calls += 1
    return worst, bad, calls


def tr_prog(c):
    return ("\n\n@H.prim_func\ndef program(d: H.Tensor, rows: int, width: int, R=32, C=128, workers=6):\n    H.annotate_layout({d: ROW})\n"
            '    src = H.alloc_vtcm((R, C), "float16")\n    dst = H.alloc_vtcm((C, R), "float16")\n'
            f"    H.annotate_layout({{src: ROW, dst: {RT if c['order'] == 'row' else CT}}})\n    H.work_run(tr_rt16, workers, src, dst, C, R)\n")


def tr_run(so, c, tr_bits):
    worst, bad, calls = {}, [], 0
    g = np.random.default_rng(20261221)
    R_, C_ = c["params"]["R"], c["params"]["C"]
    r = CH.Run(so, CH.al(64, f32), [f16, f16])
    b = r.b
    for rep in range(3):
        x = tr_bits(g, (R_, C_), f16)
        b[1][:], b[2][:] = x.reshape(-1), np.nan
        tag = f"R {R_} C {C_} order {c['order']} rep {rep}"
        r.call(0, 0, bad, tag, (1,))
        got = CH.untile(b[2].copy(), C_, R_, c["order"])
        if got.tobytes() != np.ascontiguousarray(x.T).tobytes():
            bad.append(f"{tag}: not the exact transpose")
        worst["exact"] = max(worst.get("exact", 0.), 0. if not bad else np.inf)
        calls += 1
    return worst, bad, calls


# ---- KDA prefill layout copies (kda_ct: float16 rows -> tiles of the destination's tile order; kda_vr: float16 tiles -> rows), judged EXACT (a move)
def cp_prog(problem, c):
    tl = RT if c["order"] == "row" else CT
    a, bb = ("ROW", tl) if problem == "kda_ct" else (tl, "ROW")
    return ("\n\n@H.prim_func\ndef program(d: H.Tensor, rows: int, width: int, workers=6):\n    H.annotate_layout({d: ROW})\n"
            '    src = H.alloc_vtcm((64, 128), "float16")\n    dst = H.alloc_vtcm((64, 128), "float16")\n'
            f"    H.annotate_layout({{src: {a}, dst: {bb}}})\n    H.work_run({problem}, workers, src, dst)\n")


def cp_run(problem, so, c, tr_bits):
    worst, bad, calls = {}, [], 0
    g = np.random.default_rng(20261221)
    r = CH.Run(so, CH.al(64, f32), [f16, f16])
    b = r.b
    for rep in range(3):
        x = tr_bits(g, (64, 128), f16)
        b[1][:] = x.reshape(-1) if problem == "kda_ct" else CH.tiles(x, c["order"])
        b[2][:] = np.nan
        tag = f"order {c['order']} rep {rep}"
        r.call(0, 0, bad, tag, (1,))
        got = CH.untile(b[2].copy(), 64, 128, c["order"]) if problem == "kda_ct" else b[2].reshape(64, 128)
        if got.tobytes() != x.tobytes():
            bad.append(f"{tag}: not the exact copy")
        worst["exact"] = max(worst.get("exact", 0.), 0. if not bad else np.inf)
        calls += 1
    return worst, bad, calls


def register(CASES, PROGRAM, RUN, OPERATOR, judge, limit, tr_bits):
    for k in PROG:
        CASES[k] = [dict(params=dict(workers=w)) for w in (1, 6)]
        PROGRAM[k] = (lambda k: lambda problem, text: text + PROG[k])(k)
        RUN[k] = (lambda k: lambda so, c: run(k, so, c, judge, limit))(k)
        OPERATOR[k] = "gdn_prefill"
    CASES["tr_rt16"] = [dict(params=dict(R=rr, C=cc, workers=w), order=o) for rr, cc in ((32, 128), (64, 64), (32, 64)) for w in (1, 6) for o in ("row", "column")]
    for k in ("kda_ct", "kda_vr"):
        CASES[k] = [dict(params=dict(workers=w), order=o) for w in (1, 6) for o in ("row", "column")]
        RUN[k] = (lambda k: lambda so, c: cp_run(k, so, c, tr_bits))(k)
        OPERATOR[k] = "kda"
    return tr_prog, (lambda so, c: tr_run(so, c, tr_bits))
